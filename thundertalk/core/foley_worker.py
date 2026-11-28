"""HunyuanVideo-Foley in a disposable process (``core/foley.py`` spawns it).

The upstream code (Tencent, pinned commit, downloaded as the ``foley`` runtime
component) is used for its model classes, feature encoders and denoising loop.
This module does the rest so that it runs on Apple silicon inside ThunderTalk:

* every checkpoint is read with ``torch.load(weights_only=True)``; the upstream
  loader unpickles with ``weights_only=False``;
* models come from ThunderTalk's own model folders, never from the network;
* the one CUDA-only call on the inference path (Synchformer features) and the
  ``autocast`` around it are replaced by device-aware versions;
* videos longer than the model's 15 s window are done in overlapping windows
  and joined with a crossfade (upstream silently stops at 15 s);
* the denoising loop waits on ``go`` before every step, so dictation keeps the
  GPU, and stops between steps when ``cancel`` is set.

Events sent to the parent (tuples over the pipe): ``("stage", label)``,
``("progress", value)``, ``("done", result)``, ``("cancelled",)``,
``("error", code, detail)``.
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

WINDOW_S = 15.0             # the model's longest clip
OVERLAP_S = 1.0             # windows overlap by this much and crossfade over it
MIN_S = 1.0
SAMPLE_RATE = 48000
SIGLIP_FPS = 8
SYNC_FPS = 25


class _Cancelled(Exception):
    pass


def shims_dir() -> Path:
    return Path(__file__).parent / "foley_shims"


def _prepare_imports() -> None:
    """Runtime packages, the import stand-ins, and two helpers transformers 5 removed."""
    from thundertalk.core import runtime
    runtime.activate("foley")
    shims = str(shims_dir())
    if shims not in sys.path:
        sys.path.insert(0, shims)
    import torch
    from transformers import pytorch_utils as pu
    if not hasattr(pu, "find_pruneable_heads_and_indices"):
        def find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
            mask = torch.ones(n_heads, head_size)
            heads = set(heads) - already_pruned_heads
            for head in heads:
                head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
                mask[head] = 0
            mask = mask.view(-1).contiguous().eq(1)
            index = torch.arange(len(mask))[mask].long()
            return heads, index
        pu.find_pruneable_heads_and_indices = find_pruneable_heads_and_indices
    if not hasattr(pu, "prune_linear_layer"):
        def prune_linear_layer(layer, index, dim=0):
            index = index.to(layer.weight.device)
            w = layer.weight.index_select(dim, index).detach().clone()
            b = None
            if layer.bias is not None:
                b = layer.bias.detach().clone() if dim == 1 else layer.bias[index].detach().clone()
            size = list(layer.weight.size())
            size[dim] = len(index)
            new = torch.nn.Linear(size[1], size[0], bias=layer.bias is not None).to(layer.weight.device)
            new.weight.requires_grad = False
            new.weight.copy_(w.contiguous())
            new.weight.requires_grad = True
            if b is not None:
                new.bias.requires_grad = False
                new.bias.copy_(b.contiguous())
                new.bias.requires_grad = True
            return new
        pu.prune_linear_layer = prune_linear_layer


def _device():
    import torch
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def _plain(weights: Path, name: str):
    import torch
    return torch.load(weights / name, map_location="cpu", weights_only=True, mmap=True)


def load_feature_models(paths: dict, device):
    """Stage 1: the encoders that read the picture (SigLIP2, Synchformer) and the prompt (CLAP).

    ``paths``: ``weights`` (folder with the .pth files and config.yaml), ``siglip2``
    and ``clap`` (folders of the two Hugging Face encoders). Every checkpoint is
    read as plain tensors."""
    import torch
    from torchvision import transforms
    from torchvision.transforms import v2
    from transformers import AutoModel, AutoTokenizer, ClapTextModelWithProjection
    from hunyuanvideo_foley.models.synchformer import Synchformer
    from hunyuanvideo_foley.utils.config_utils import AttributeDict, load_yaml

    weights = Path(paths["weights"])
    cfg = load_yaml(str(weights / "config.yaml"))
    sync = Synchformer()
    sync.load_state_dict(_plain(weights, "synchformer_state_dict.pth"))
    sync = sync.to(device).eval()
    siglip2 = AutoModel.from_pretrained(paths["siglip2"]).to(device).eval()
    clap_tok = AutoTokenizer.from_pretrained(paths["clap"])
    clap = ClapTextModelWithProjection.from_pretrained(paths["clap"]).to(device).eval()
    model = AttributeDict({
        "siglip2_preprocess": transforms.Compose([
            transforms.Resize((512, 512)), transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])]),
        "siglip2_model": _PooledImages(siglip2),
        "clap_tokenizer": clap_tok,
        "clap_model": clap,
        "syncformer_preprocess": v2.Compose([
            v2.Resize(224, interpolation=v2.InterpolationMode.BICUBIC), v2.CenterCrop(224),
            v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])]),
        "syncformer_model": sync,
        "device": device,
    })
    return model, cfg


def load_foley_model(paths: dict, cfg, device):
    """Stage 2: the 10 GB generator, alone on the GPU."""
    import torch
    from hunyuanvideo_foley.models.hifi_foley import HunyuanVideoFoley
    # Built empty ("meta"), then each weight moves from the memory-mapped file to
    # the GPU one tensor at a time and is attached as is. Building on the GPU and
    # copying the checkpoint in held 10 GB of GPU memory plus the 10 GB file at
    # once and drove a 36 GB Mac to critical pressure in seconds; this way the
    # peak is the model alone (~10.6 GB) and loading takes ~6 s.
    with torch.device("meta"):
        foley = HunyuanVideoFoley(cfg, dtype=torch.bfloat16, device=torch.device("meta"))
    weights = _plain(Path(paths["weights"]), "hunyuanvideo_foley.pth")
    for name in list(weights):
        tensor = weights[name]
        weights[name] = tensor.to(device, dtype=torch.bfloat16) if tensor.is_floating_point() else tensor.to(device)
        del tensor
    missing, unexpected = foley.load_state_dict(weights, strict=False, assign=True)
    del weights
    if unexpected:
        raise RuntimeError(f"unexpected weights: {unexpected[:3]}")
    empty = [n for n, t in [*foley.named_parameters(), *foley.named_buffers()] if t.is_meta]
    if missing or empty:
        raise RuntimeError(f"weights missing from the checkpoint: {(missing or empty)[:3]}")
    return foley.eval().requires_grad_(False)


def load_decoder(paths: dict, device):
    """Stage 3: the audio VAE that turns latents into 48 kHz sound."""
    from hunyuanvideo_foley.models.dac_vae.model.dac import DAC
    ckpt = _plain(Path(paths["weights"]), "vae_128d_48k.pth")
    dac = DAC(**ckpt["metadata"]["kwargs"])
    dac.load_state_dict(ckpt["state_dict"])
    return dac.to(device).eval().requires_grad_(False)


def release() -> None:
    """Give the GPU memory of models the caller has dropped back before the next stage loads."""
    import gc
    import torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


class _KeepLatents:
    """Stands in for the audio VAE during denoising: the upstream loop decodes
    at its end; returning the latents untouched lets the 10 GB generator be
    released before the VAE is loaded."""
    sample_rate = SAMPLE_RATE

    def decode(self, latents):
        return latents


def video_seconds(path: str) -> float:
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        if s.duration and s.time_base:
            return float(s.duration * s.time_base)
        if c.duration:
            return c.duration / 1_000_000
    raise ValueError("no video duration")


def frames(path: str, fps: float, start: float, length: float):
    """RGB frames sampled at ``fps`` from ``start`` for ``length`` seconds."""
    import av
    import numpy as np
    out = []
    step, next_t, end = 1.0 / fps, start, start + length
    with av.open(path) as c:
        stream = c.streams.video[0]
        stream.thread_type = "AUTO"
        if start > 0:
            c.seek(int(start / stream.time_base), stream=stream, backward=True, any_frame=False)
        for frame in c.decode(stream):
            t = frame.time
            if t is None or t < 0:
                continue
            if t >= end:
                break
            arr = None
            while t >= next_t and next_t < end:
                if arr is None:
                    arr = frame.to_ndarray(format="rgb24")
                if next_t >= start - 1e-6:
                    out.append(arr)
                next_t += step
    if not out:
        raise ValueError("no frames in window")
    return np.stack(out)


def windows(seconds: float) -> list[tuple[float, float]]:
    """(start, length) windows of at most ``WINDOW_S`` covering ``seconds``, overlapping by ``OVERLAP_S``."""
    if seconds <= WINDOW_S:
        return [(0.0, seconds)]
    import math
    n = math.ceil((seconds - OVERLAP_S) / (WINDOW_S - OVERLAP_S))
    length = (seconds + (n - 1) * OVERLAP_S) / n         # equal windows, none left tiny
    return [(round(k * (length - OVERLAP_S), 3), round(length, 3)) for k in range(n)]


def join(pieces: list, starts: list[float], seconds: float, sr: int = SAMPLE_RATE):
    """Overlap-add windows with an equal-power crossfade over each overlap."""
    import numpy as np
    channels = pieces[0].shape[0]
    total = int(round(seconds * sr))
    out = np.zeros((channels, total), dtype=np.float32)
    for k, (piece, start) in enumerate(zip(pieces, starts)):
        a = int(round(start * sr))
        piece = piece[:, : max(0, total - a)].astype(np.float32).copy()
        n = piece.shape[1]
        fade = int(OVERLAP_S * sr)
        if k > 0:
            f = min(fade, n)
            piece[:, :f] *= np.sin(np.linspace(0, np.pi / 2, f, dtype=np.float32))
        if k < len(pieces) - 1:
            f = min(fade, n)
            piece[:, n - f:] *= np.cos(np.linspace(0, np.pi / 2, f, dtype=np.float32))
        out[:, a:a + n] += piece
    return out


SYNC_BATCH = 8              # 16-frame segments per Synchformer call
SIGLIP_BATCH = 16           # 512 px frames per SigLIP2 call (a 15 s window has 120)


def _sync_features(x, model, batch: int = SYNC_BATCH):
    """Upstream ``encode_video_with_sync`` without the hard-coded ``.cuda()``, a
    few segments per call: all of a 15 s window at once (45 segments of
    space-time attention) took ~10 GB of GPU memory on top of the encoders and
    pushed a 29 s clip past 20 GB. Same features either way."""
    import torch
    from einops import rearrange
    b, t = x.shape[:2]
    seg, hop = 16, 8
    n = (t - seg) // hop + 1
    x = torch.stack([x[:, i * hop:i * hop + seg] for i in range(n)], dim=1)
    x = rearrange(x, "b s t c h w -> (b s) 1 t c h w")
    dev = torch.device(model.device).type
    out = []
    for i in range(0, x.shape[0], batch):
        with torch.autocast(device_type=dev, enabled=dev != "cpu",
                            dtype=torch.half if dev == "cuda" else torch.bfloat16):
            out.append(model.syncformer_model(x[i:i + batch].to(model.device)))
    return rearrange(torch.cat(out), "(b s) 1 t d -> b (s t) d", b=b)


def encode_window(path: str, start: float, length: float, prompt: str, model, cfg):
    import torch
    from PIL import Image
    from hunyuanvideo_foley.constants import DEFAULT_NEGATIVE_PROMPT
    from hunyuanvideo_foley.utils.config_utils import AttributeDict
    from hunyuanvideo_foley.utils.feature_utils import encode_text_feat, encode_video_with_siglip2
    with torch.inference_mode():
        sig = frames(path, SIGLIP_FPS, start, length)
        imgs = torch.stack([model.siglip2_preprocess(Image.fromarray(f).convert("RGB")) for f in sig])
        siglip = encode_video_with_siglip2(imgs.to(model.device).unsqueeze(0), model,
                                          batch_size=SIGLIP_BATCH).to(model.device)
        syn = frames(path, SYNC_FPS, start, length)
        syn = model.syncformer_preprocess(torch.from_numpy(syn).permute(0, 3, 1, 2)).unsqueeze(0)
        sync = _sync_features(syn, model)
        audio_len = syn.shape[1] / SYNC_FPS
        text, _ = encode_text_feat([DEFAULT_NEGATIVE_PROMPT, prompt], model)
        limit = cfg.model_config.model_kwargs.text_length
        visual = AttributeDict({"siglip2_feat": siglip, "syncformer_feat": sync})
        texts = AttributeDict({"text_feat": text[1:, :limit], "uncond_text_feat": text[:1, :limit]})
    return visual, texts, audio_len


class _PooledImages:
    """transformers 5 returns the vision output object from ``get_image_features``;
    the upstream code expects the pooled tensor, as transformers 4 returned."""

    def __init__(self, model) -> None:
        self._model = model

    def __getattr__(self, name):
        return getattr(self._model, name)

    def get_image_features(self, **kwargs):
        import torch
        out = self._model.get_image_features(**kwargs)
        return out if torch.is_tensor(out) else out.pooler_output


class _Stepper:
    """Stands in for the foley model in the denoising loop: waits for ``go``
    (dictation first), honours ``cancel`` and reports each step."""

    def __init__(self, model, go, cancel, on_step) -> None:
        self._model, self._go, self._cancel, self._on_step = model, go, cancel, on_step

    def __getattr__(self, name):
        return getattr(self._model, name)

    def __call__(self, *args, **kwargs):
        while not self._go.wait(0.1):
            if self._cancel.is_set():
                raise _Cancelled()
        if self._cancel.is_set():
            raise _Cancelled()
        out = self._model(*args, **kwargs)
        self._on_step()
        return out


def mux(video_in: str, audio, sr: int, video_out: str) -> bool:
    """Copy the video stream and add ``audio`` (channels × samples) as AAC.
    Returns whether the source had its own sound (which is replaced)."""
    import av
    import numpy as np
    had_audio = False
    audio = np.atleast_2d(audio)
    if audio.shape[0] == 1:
        audio = np.repeat(audio, 2, axis=0)              # the model is mono; players and platforms expect stereo
    with av.open(video_in) as src, av.open(video_out, "w") as dst:
        vin = src.streams.video[0]
        had_audio = bool(src.streams.audio)
        vout = dst.add_stream_from_template(vin)
        aout = dst.add_stream("aac", rate=sr, layout="stereo" if audio.shape[0] > 1 else "mono")
        for packet in src.demux(vin):
            if packet.dts is None:
                continue
            packet.stream = vout
            dst.mux(packet)
        data = np.ascontiguousarray(np.clip(audio, -1, 1).astype(np.float32))
        hop = 1024
        for i in range(0, data.shape[1], hop):
            frame = av.AudioFrame.from_ndarray(data[:, i:i + hop], format="fltp",
                                               layout="stereo" if data.shape[0] > 1 else "mono")
            frame.sample_rate = sr
            frame.pts = i
            for p in aout.encode(frame):
                dst.mux(p)
        for p in aout.encode(None):
            dst.mux(p)
    return had_audio


def footprint_gb() -> float:
    """This process's physical footprint (what Activity Monitor shows as Memory,
    GPU buffers included on Apple silicon); 0.0 where it cannot be read."""
    import ctypes
    import os
    try:
        info = (ctypes.c_uint64 * 40)()
        if ctypes.CDLL("libc.dylib").proc_pid_rusage(os.getpid(), 2, info) != 0:       # RUSAGE_INFO_V2
            return 0.0
        return round(info[9] / 2**30, 2)        # after the 16-byte uuid: ..., resident, phys_footprint
    except (OSError, AttributeError):
        return 0.0


class _Meter:
    """Peak footprint per stage, sampled in the background; each finished stage
    is also logged to stderr so a run that gets stopped still leaves numbers."""

    def __init__(self, every: float = 0.25) -> None:
        import threading
        self.peaks: dict[str, float] = {}
        self.stage = "start"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, args=(every,), daemon=True)
        self._thread.start()

    def _loop(self, every):
        while not self._stop.wait(every):
            self._sample()

    def _sample(self):
        gb = footprint_gb()
        if gb > self.peaks.get(self.stage, 0.0):
            self.peaks[self.stage] = gb

    def enter(self, stage: str) -> None:
        self._sample()
        if self.stage in self.peaks:
            print(f"[foley] {self.stage}: peak {self.peaks[self.stage]} GB", file=sys.stderr, flush=True)
        self.stage = stage

    def close(self) -> dict:
        self.enter("end")
        self._stop.set()
        return {k: v for k, v in self.peaks.items() if k not in ("start", "end")}


def run(job: dict, send, go, cancel) -> dict:
    """Three stages so that at most one large model is on the GPU at a time:
    encoders (~3 GB) → generator (~10 GB) → audio VAE (~1.5 GB). Loading all of
    them at once needed ~15 GB of free memory and stalled on a busy Mac."""
    import soundfile as sf
    import torch
    from hunyuanvideo_foley.utils.config_utils import AttributeDict
    from hunyuanvideo_foley.utils.model_utils import denoise_process

    video = job["video"]
    seconds = video_seconds(video)
    if seconds < MIN_S:
        raise ValueError("too_short")
    spans = windows(seconds)
    steps = int(job.get("steps", 50))
    total_steps = steps * len(spans)
    done_steps = [0]

    def on_step():
        done_steps[0] += 1
        send(("progress", round(done_steps[0] / total_steps, 3)))

    def stop_if_cancelled():
        if cancel.is_set():
            raise _Cancelled()

    device = _device()
    timings = {}
    meter = _Meter()
    plain_send = send

    def send(event):                                        # noqa: F811 - the stage also names the meter's bucket
        if event[0] == "stage":
            meter.enter(event[1])
        plain_send(event)

    send(("stage", "read_video"))
    t = time.monotonic()
    encoders, cfg = load_feature_models(job["paths"], device)
    encoded = []
    for start, length in spans:
        stop_if_cancelled()
        encoded.append(encode_window(video, start, length, job.get("prompt", ""), encoders, cfg))
    encoders = None
    release()
    timings["read_video"] = time.monotonic() - t

    send(("stage", "load_model"))
    t = time.monotonic()
    stop_if_cancelled()
    generator = load_foley_model(job["paths"], cfg, device)
    timings["load_model"] = time.monotonic() - t
    model = AttributeDict({"foley_model": _Stepper(generator, go, cancel, on_step),
                           "dac_model": _KeepLatents(), "device": device})
    if job.get("seed") is not None:
        torch.manual_seed(int(job["seed"]))
    t = time.monotonic()
    latents = []
    for k, (visual, texts, audio_len) in enumerate(encoded):
        send(("stage", f"window {k + 1}/{len(spans)}" if len(spans) > 1 else "generate"))
        lat, _ = denoise_process(visual, texts, audio_len, model, cfg,
                                 guidance_scale=float(job.get("guidance", 4.5)), num_inference_steps=steps)
        latents.append((lat, audio_len))
    timings["generate"] = time.monotonic() - t
    model = generator = None
    release()

    send(("stage", "decode"))
    t = time.monotonic()
    stop_if_cancelled()
    dac = load_decoder(job["paths"], device)
    pieces = []
    with torch.no_grad():
        for lat, audio_len in latents:
            audio = dac.decode(lat.to(device=device, dtype=torch.float32)).float().cpu().numpy()[0]
            pieces.append(audio[..., : int(round(audio_len * SAMPLE_RATE))])
    dac = None
    release()
    timings["decode"] = time.monotonic() - t
    audio = join(pieces, [s for s, _ in spans], seconds, SAMPLE_RATE)

    send(("stage", "write"))
    peaks = meter.close()
    result = {"peak_memory_gb": peaks, "duration": round(seconds, 2), "windows": len(spans), "steps": steps,
              "load_seconds": round(timings["load_model"], 1), "generate_seconds": round(timings["generate"], 1),
              "stage_seconds": {k: round(v, 1) for k, v in timings.items()},
              "device": device.type, "sample_rate": SAMPLE_RATE}
    if job.get("audio_out"):
        sf.write(job["audio_out"], audio.T, SAMPLE_RATE)
        result["audio"] = job["audio_out"]
    if job.get("video_out"):
        result["replaced_audio"] = mux(video, audio, SAMPLE_RATE, job["video_out"])
        result["output"] = job["video_out"]
    else:
        result["output"] = job.get("audio_out", "")
    return result


def _serve(conn, job, go, cancel) -> None:
    """Process entry point (spawned by ``core/foley.py``)."""
    def send(event):
        try:
            conn.send(event)
        except (BrokenPipeError, OSError):
            raise _Cancelled()
    try:
        _prepare_imports()
        send(("done", run(job, send, go, cancel)))
    except _Cancelled:
        try:
            send(("cancelled",))
        except _Cancelled:
            pass
    except Exception as exc:                                # noqa: BLE001 - reported to the parent
        code = str(exc) if str(exc) in ("too_short",) else "foley:failed"
        try:
            send(("error", code, f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}"[-1500:]))
        except _Cancelled:
            pass
    finally:
        conn.close()
