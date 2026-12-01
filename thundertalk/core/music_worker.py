"""Studio ▸ Compose child process: one job (load → every take → exit).

Spawned by ``core/music_process.py``; never imported with torch in the parent.
The vendored ACE-Step code (``third_party/acestep``) runs here and reports
through ``acestep._hooks``. Every event is a tuple sent over the pipe:

    ("phase", "load" | "plan" | "compose" | "render" | "write", take)
    ("tokens", done, total)   ("step", done, total)   ("paused", "dictation")
    ("take", index, wav_path, meta)   ("done",)   ("cancelled",)
    ("error", code, detail)
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

SAMPLE_RATE = 48000
MLX_CACHE_LIMIT = 1 << 30           # Phase 0: an uncapped MLX buffer cache adds 13–17 GB during decode
MLX_VAE_CHUNK = 192
MIN_TIMEOUT_S = 1800
COMMENT = "AI-generated with ACE-Step 1.5 in ThunderTalk"
PLANNER_FOLDER = "acestep-5Hz-lm-1.7B"


class MusicCancelled(BaseException):
    """Raised from a hook. A BaseException so upstream's ``except Exception``
    wrappers (which turn failures into a result object) let it through."""


@dataclass
class MusicRequest:
    project_root: str                   # ~/.thundertalk/models/ace-step (contains checkpoints/)
    model_folder: str                   # e.g. "acestep-v15-turbo"
    job_dir: str
    caption: str
    lyrics: str = ""                    # the sung lyrics (what the model gets)
    shown_lyrics: str = ""              # what the user wrote, kept in the sidecar
    instrumental: bool = False
    vocal_language: str = "unknown"
    duration: int = 30
    bpm: Optional[int] = None
    steps: int = 8
    seeds: list[int] = field(default_factory=lambda: [42])
    planner: bool = False
    dit_backend: str = "mlx"            # "mlx" | "mps"
    estimate_s: float = 0.0             # per take, for the upstream timeout
    artist_warnings: list[str] = field(default_factory=list)
    task_type: str = "text2music"
    src_audio: Optional[str] = None
    repainting_start: float = 0.0
    repainting_end: float = -1.0


def take_seeds(seed: Optional[int], takes: int) -> list[int]:
    """``seed + i`` per take, or one random seed per take when no seed is given."""
    if seed is None:
        return [random.randint(0, 2**32 - 1) for _ in range(takes)]
    return [(seed + i) % 2**32 for i in range(takes)]


def timeout_s(estimate_s: float) -> int:
    return int(max(MIN_TIMEOUT_S, 3 * estimate_s))


def third_party_dir() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
    return base / "third_party"


def make_gate(send, go, cancel):
    """A hook body: wait while ``go`` is clear (dictation or GPU busy), raise on cancel."""
    def gate():
        if cancel.is_set():
            raise MusicCancelled
        if go.is_set():
            return
        send(("paused", "dictation"))
        while not go.wait(0.1):
            if cancel.is_set():
                raise MusicCancelled
        if cancel.is_set():
            raise MusicCancelled
    return gate


def write_wav(path: Path, samples) -> None:
    """``samples`` is [frames, 2] float; written as 16-bit PCM with the AI disclosure."""
    import soundfile as sf
    with sf.SoundFile(str(path), "w", samplerate=SAMPLE_RATE, channels=samples.shape[1],
                      subtype="PCM_16", format="WAV") as f:
        # libsndfile only stores WAV INFO strings set before the first frame.
        f.comment = COMMENT
        f.software = "ThunderTalk"
        f.write(samples)


def _params(request: MusicRequest, seed: int):
    from acestep.inference import GenerationParams
    return GenerationParams(
        task_type=request.task_type, src_audio=request.src_audio,
        repainting_start=request.repainting_start, repainting_end=request.repainting_end,
        repaint_mode="balanced", chunk_mask_mode="explicit" if request.task_type == "repaint" else "auto",
        caption=request.caption,
        lyrics="[Instrumental]" if request.instrumental else request.lyrics,
        instrumental=request.instrumental,
        vocal_language="unknown" if request.instrumental else request.vocal_language,
        duration=request.duration, bpm=request.bpm, inference_steps=request.steps, seed=seed,
        thinking=request.planner, use_cot_metas=request.planner,
        use_cot_caption=False, use_cot_language=False, dcw_enabled=False)


_ALIGN_INPUTS = ("pred_latents", "encoder_hidden_states", "encoder_attention_mask",
                 "context_latents", "lyric_token_idss")


def lyric_timestamps(handler, request: MusicRequest, seed: int, result, duration: float):
    """Sentence timestamps of the sung lyrics from the DiT's cross-attention
    (one extra decoder pass), as [{text, start, end, confidence}]; None when
    there are no lyrics or alignment fails — the lyric check then scans."""
    extra = result.extra_outputs
    if request.instrumental or not request.lyrics.strip() or any(extra.get(k) is None for k in _ALIGN_INPUTS):
        return None
    model = getattr(handler, "model", None)
    if model is not None and getattr(model, "decoder", None) is None:
        # The MLX DiT path frees the torch decoder whose cross-attention this needs.
        return None
    try:
        out = handler.get_lyric_timestamp(
            pred_latent=extra["pred_latents"], encoder_hidden_states=extra["encoder_hidden_states"],
            encoder_attention_mask=extra["encoder_attention_mask"],
            context_latents=extra["context_latents"], lyric_token_ids=extra["lyric_token_idss"],
            total_duration_seconds=duration, vocal_language=request.vocal_language,
            inference_steps=request.steps, seed=seed)
    except Exception:
        traceback.print_exc()
        return None
    if not out or not out.get("success"):
        return None
    return [{"text": s.text, "start": float(s.start), "end": float(s.end),
             "confidence": float(s.confidence)} for s in out.get("sentence_timestamps") or []]


def _save_take(request: MusicRequest, index: int, seed: int, audio: dict, result, wall_s: float,
               timestamps=None):
    import numpy as np
    job = Path(request.job_dir)
    name = f"take-{index + 1}"
    samples = audio["tensor"].detach().cpu().float().numpy().T
    if samples.ndim != 2 or not np.isfinite(samples).all():
        raise RuntimeError("invalid audio from the decoder")
    if audio["sample_rate"] != SAMPLE_RATE:
        raise RuntimeError(f"unexpected sample rate {audio['sample_rate']}")
    wav = job / f"{name}.wav"
    write_wav(wav, np.clip(samples, -1.0, 1.0))
    latents_file = ""
    latents = result.extra_outputs.get("pred_latents")
    if latents is not None:
        # Upstream's repaint cache expects [T, C] float32 beside the sidecar.
        latents_file = f"{name}.latents.npy"
        np.save(job / latents_file, latents[0].detach().cpu().float().numpy())
    meta = {
        "seed": seed,
        "repaint_source_latents_file": latents_file,
        "model": request.model_folder,
        "caption": request.caption,
        "lyrics": "" if request.instrumental else request.lyrics,
        "shown_lyrics": "" if request.instrumental else (request.shown_lyrics or request.lyrics),
        "lyric_timestamps": timestamps,
        "instrumental": request.instrumental,
        "vocal_language": request.vocal_language,
        "duration": len(samples) / SAMPLE_RATE,
        "bpm": request.bpm,
        "steps": request.steps,
        "planner": request.planner,
        "dit_backend": request.dit_backend,
        "artist_warnings": request.artist_warnings,
        "task_type": request.task_type,
        "src_audio": request.src_audio,
        "repainting_start": request.repainting_start,
        "repainting_end": request.repainting_end,
        "lm_metadata": _jsonable(result.extra_outputs.get("lm_metadata")),
        "time_costs": _jsonable(result.extra_outputs.get("time_costs")),
        "wall_seconds": round(wall_s, 2),
        "comment": COMMENT,
    }
    (job / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return wav, meta


def _jsonable(value):
    try:
        return json.loads(json.dumps(value, default=str))
    except (TypeError, ValueError):
        return None


def _load(request: MusicRequest, send, gate):
    import torch
    from acestep.handler import AceStepHandler
    from acestep.llm_inference import LLMHandler

    send(("phase", "load", None))
    handler = AceStepHandler()
    # Use the tile size verified in Phase 0; upstream's 512-frame default
    # exceeds the safe working set during longer songs.
    handler.mlx_vae_chunk_size = MLX_VAE_CHUNK
    status, ok = handler.initialize_service(
        project_root=request.project_root, config_path=request.model_folder, device="mps",
        dtype=torch.bfloat16, use_mlx_dit=request.dit_backend == "mlx", compile_model=False)
    if not ok:
        raise _LoadError(status)
    decode = handler._decode_generate_music_pred_latents

    def gated_decode(*args, **kwargs):
        gate()
        send(("phase", "render", None))
        return decode(*args, **kwargs)

    handler._decode_generate_music_pred_latents = gated_decode
    lm = LLMHandler()
    if request.planner:
        _initialize_planner(request, lm)
    return handler, lm


def _initialize_planner(request, lm):
    status, ok = lm.initialize(str(Path(request.project_root) / "checkpoints"), PLANNER_FOLDER,
                               backend="mlx", device="mps")
    if not ok:
        raise _LoadError(status)


class _LoadError(RuntimeError):
    pass


def _run_sa3(request: MusicRequest, send, go, cancel) -> None:
    """Instrumentals with Stable Audio 3 (core/stable_audio_3, MLX): no torch, no ACE runtime.
    Same events and sidecars as ACE takes, so Compose lists, plays and keeps them the same way."""
    import mlx.core as mx
    import numpy as np
    import soundfile as sf

    from thundertalk.core.sfx_worker import normalize
    from thundertalk.core.stable_audio_3 import load
    gate = make_gate(send, go, cancel)
    send(("phase", "load", None))
    model = load(str(Path(request.project_root) / request.model_folder))
    prompt = request.caption.strip()
    if request.bpm and "bpm" not in prompt.lower():
        prompt = f"{prompt}, {request.bpm} BPM" if prompt else f"{request.bpm} BPM"
    job = Path(request.job_dir)
    for index, seed in enumerate(request.seeds):
        gate()
        send(("phase", "compose", index))
        start = time.monotonic()
        audio = model.generate(prompt, duration=float(request.duration), steps=request.steps, seed=seed)
        send(("step", 1, 1))
        gate()
        send(("phase", "write", index))
        audio = normalize(np.asarray(audio, dtype=np.float32))     # it can overshoot 1.0; level to -1 dBFS
        name = f"take-{index + 1}"
        wav = job / f"{name}.wav"
        sf.write(str(wav), audio, model.sample_rate)
        meta = {
            "seed": seed, "model": request.model_folder, "engine": "stable-audio-3", "caption": request.caption,
            "lyrics": "", "shown_lyrics": "", "lyric_timestamps": None, "instrumental": True,
            "vocal_language": "unknown", "duration": len(audio) / model.sample_rate, "bpm": request.bpm,
            "steps": request.steps, "planner": False, "dit_backend": "mlx", "artist_warnings": request.artist_warnings,
            "task_type": "text2music", "src_audio": None, "repaint_source_latents_file": "",
            "repainting_start": 0.0, "repainting_end": -1.0, "wall_seconds": round(time.monotonic() - start, 2),
            "comment": "AI-generated with Stable Audio 3 in ThunderTalk. Powered by Stability AI.",
        }
        (job / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        send(("take", index, str(wav), meta))
        mx.clear_cache()


def _run(request: MusicRequest, send, go, cancel) -> None:
    if request.model_folder.startswith("stable-audio-3"):
        return _run_sa3(request, send, go, cancel)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["ACESTEP_PROJECT_ROOT"] = request.project_root
    from thundertalk.core import runtime
    runtime.activate("music")
    tp = str(third_party_dir())
    if tp not in sys.path:
        sys.path.insert(0, tp)
    import mlx.core as mx
    mx.set_cache_limit(MLX_CACHE_LIMIT)
    # Upstream's repaint lookup globs os.getcwd()/gradio_outputs.
    os.chdir(request.job_dir)
    send(("phase", "import", None))
    gate = make_gate(send, go, cancel)
    from acestep import _hooks
    # generate_music_execute copies TIMEOUT_S at import time: set it before the handler import.
    _hooks.TIMEOUT_S = timeout_s(request.estimate_s)

    def on_step(done, total):
        nonlocal planner_loaded
        gate()
        if done == 0 and planner_loaded:
            # Codes are complete before diffusion; the planner is no longer used.
            # Release its heap before the DiT/VAE working set grows.
            lm.unload()
            mx.clear_cache()
            planner_loaded = False
        send(("step", done, total))

    def on_tokens(done, total):
        gate()
        send(("tokens", done, total))

    _hooks.on_step = on_step
    _hooks.on_tokens = on_tokens
    _hooks.on_gpu_unit = gate
    handler, lm = _load(request, send, gate)
    planner_loaded = request.planner
    from acestep.inference import GenerationConfig, generate_music
    for index, seed in enumerate(request.seeds):
        gate()
        send(("phase", "plan" if request.planner else "compose", index))
        if request.planner and not planner_loaded:
            _initialize_planner(request, lm)
            planner_loaded = True
        start = time.monotonic()
        result = generate_music(handler, lm, _params(request, seed),
                                GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed],
                                                 audio_format="wav"))
        if not result.success or not result.audios:
            raise RuntimeError(result.error or result.status_message)
        gate()
        audio = result.audios[0]
        stamps = lyric_timestamps(handler, request, seed, result,
                                  audio["tensor"].shape[-1] / audio["sample_rate"])
        send(("phase", "write", index))
        wav, meta = _save_take(request, index, seed, audio, result, time.monotonic() - start, stamps)
        send(("take", index, str(wav), meta))
        del result


class _ParentGone(BaseException):
    pass


def _serve(connection, request: MusicRequest, go, cancel) -> None:
    def send(event):
        try:
            connection.send(event)
        except (BrokenPipeError, EOFError, OSError) as exc:
            raise _ParentGone from exc

    try:
        try:
            _run(request, send, go, cancel)
            send(("done",))
        except MusicCancelled:
            send(("cancelled",))
        except _LoadError as exc:
            send(("error", "music:load_failed", str(exc)))
        except (_ParentGone, KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            send(("error", "music:failed", f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=8)}"))
    except _ParentGone:
        pass
    finally:
        connection.close()
