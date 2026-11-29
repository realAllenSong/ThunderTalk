"""HunyuanVideo-Foley in a disposable process (``core/foley.py`` spawns it), all on MLX.

The model code is the open-source MLX port, ``foley_mlx``
(github.com/realAllenSong/hunyuanvideo-foley-mlx, downloaded at a pinned commit
as the ``foley`` runtime component); the weights are the mlx-community 8-bit
package. Three stages, one model family on the GPU at a time:

* read the picture: SigLIP2 (8 fps) and Synchformer (25 fps) frames, preprocessed
  as they are decoded, and CLAP for the prompt;
* generate: the 8-bit XXL generator, one 15 s window at a time; the sampler
  waits on ``go`` before every step, so dictation keeps the GPU, and stops
  between steps when ``cancel`` is set;
* decode: the DAC decoder in 1 s chunks (same audio as one pass, flat memory).

Videos longer than the model's 15 s window are done in overlapping windows and
joined with a crossfade (upstream silently stops at 15 s).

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
FAST = {"solver": "ab2", "steps": 30, "cfg_until": 0.8}   # 54 % of the compute, same scores (sampler study)


class _Cancelled(Exception):
    pass


def _prepare_imports() -> None:
    """Put the foley runtime (foley_mlx and PyAV) on the import path."""
    from thundertalk.core import runtime
    runtime.activate("foley")


MLX_ENCODER_FILES = ("siglip2_vision.safetensors", "synchformer_visual.safetensors", "clap_text.safetensors")
MODEL_FILES = ("foley_mlx.json", "config.yaml", "dac_decoder.safetensors", *MLX_ENCODER_FILES)


def model_dir(paths: dict) -> Path:
    return Path(paths["weights"])


def model_present(folder: Path) -> bool:
    return all((folder / f).is_file() for f in MODEL_FILES) and any(folder.glob("model-*.safetensors")) \
        and (folder / "clap_tokenizer").is_dir()


def video_seconds(path: str) -> float:
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        if s.duration and s.time_base:
            return float(s.duration * s.time_base)
        if c.duration:
            return c.duration / 1_000_000
    raise ValueError("no video duration")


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


def footprint_gb(pid: int | None = None) -> float:
    """A process's physical footprint (what Activity Monitor shows as Memory,
    GPU buffers included on Apple silicon), this one by default; 0.0 where it
    cannot be read."""
    import ctypes
    import os
    try:
        info = (ctypes.c_uint64 * 40)()
        if ctypes.CDLL("libc.dylib").proc_pid_rusage(pid or os.getpid(), 2, info) != 0:       # RUSAGE_INFO_V2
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
        self.child: int | None = None          # a helper process whose footprint counts too
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, args=(every,), daemon=True)
        self._thread.start()

    def _loop(self, every):
        while not self._stop.wait(every):
            self._sample()

    def _sample(self):
        gb = footprint_gb()
        if self.child:
            gb = round(gb + footprint_gb(self.child), 2)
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


def _gate(go, cancel) -> None:
    """Dictation first: wait while ``go`` is cleared, stop when cancelled."""
    while not go.wait(0.1):
        if cancel.is_set():
            raise _Cancelled()
    if cancel.is_set():
        raise _Cancelled()


def encode_mlx(folder: Path, video: str, spans: list, prompt: str, stop_if_cancelled) -> list:
    """Stage 1 on MLX, in this process: SigLIP2 (float32), Synchformer (bf16) and CLAP. A 10.7 s
    1080p clip: 8.9 s and 2.9 GB peak, against ~10 s and ~6 GB for the PyTorch encoders."""
    import mlx.core as mx
    import numpy as np
    from foley_mlx.features import Encoders, encode
    mx.set_cache_limit(512 << 20)           # freed activations go back to macOS, not into a cache
    enc = Encoders.load(folder)
    out = []
    try:
        for start, length in spans:
            stop_if_cancelled()
            f = encode(enc, video, start, length, prompt, siglip_batch=4, sync_batch=2)
            mx.clear_cache()
            out.append(({k: np.array(f[k]).astype(np.float32) for k in ("siglip", "sync", "text", "uncond")},
                        f["audio_len"]))
    finally:
        enc = None
        mx.clear_cache()
    return out


def generate_mlx(folder: Path, encoded: list, job: dict, go, cancel, on_step, send) -> list:
    """Stage 2 on MLX: the generator, one window at a time. Returns [(latents np, audio_len)]."""
    import mlx.core as mx
    from foley_mlx.sample import generate, load_model
    mx.set_cache_limit(512 << 20)          # freed buffers are returned, not hoarded between windows
    model = load_model(folder)
    seed = job.get("seed")
    steps = int(job.get("steps", 50))
    out = []
    try:
        for k, (feats, audio_len) in enumerate(encoded):
            send(("stage", f"window {k + 1}/{len(encoded)}" if len(encoded) > 1 else "generate"))
            a = lambda name: mx.array(feats[name]).astype(mx.bfloat16)   # noqa: E731
            _gate(go, cancel)

            def step(_i):
                on_step()
                _gate(go, cancel)
            lat = generate(model, a("siglip"), a("sync"), a("text"), a("uncond"), audio_len, steps=steps,
                           guidance=float(job.get("guidance", 4.5)),
                           seed=None if seed is None else int(seed) * 1000 + k, on_step=step,
                           solver=job.get("solver", "euler"), cfg_until=float(job.get("cfg_until", 1.0)))
            import numpy as np
            out.append((np.array(lat), audio_len))
            del lat
            mx.clear_cache()
    finally:
        model = None
        mx.clear_cache()
    return out


def decode_mlx(folder: Path, latents: list) -> list:
    import mlx.core as mx
    import numpy as np
    from foley_mlx.dac import load_decoder
    dec = load_decoder(folder)
    pieces = []
    try:
        for lat, audio_len in latents:
            audio = np.array(dec.decode(mx.array(lat)))[0]          # 1 s chunks: same audio, flat memory
            pieces.append(audio[..., : int(round(audio_len * SAMPLE_RATE))])
    finally:
        dec = None
        mx.clear_cache()
    return pieces


def run(job: dict, send, go, cancel) -> dict:
    """Read the picture, generate, decode, write. Returns the result dict."""
    video = job["video"]
    seconds = video_seconds(video)
    if seconds < MIN_S:
        raise ValueError("too_short")
    folder = model_dir(job["paths"])
    if not model_present(folder):
        raise RuntimeError("foley model incomplete: download HunyuanVideo-Foley again")
    spans = windows(seconds)
    if job.get("fast"):
        job = {**job, **FAST}
    steps = int(job.get("steps", 50))
    total_steps = steps * len(spans)
    done_steps = [0]

    def on_step():
        done_steps[0] += 1
        send(("progress", round(done_steps[0] / total_steps, 3)))

    def stop_if_cancelled():
        if cancel.is_set():
            raise _Cancelled()

    timings = {}
    meter = _Meter()
    plain_send = send

    def send(event):                                        # noqa: F811 - the stage also names the meter's bucket
        if event[0] == "stage":
            meter.enter(event[1])
        plain_send(event)

    send(("stage", "read_video"))
    t = time.monotonic()
    encoded = encode_mlx(folder, video, spans, job.get("prompt", ""), stop_if_cancelled)
    timings["read_video"] = time.monotonic() - t

    send(("stage", "load_model"))
    stop_if_cancelled()
    t = time.monotonic()
    latents = generate_mlx(folder, encoded, job, go, cancel, on_step, send)
    timings["generate"] = time.monotonic() - t
    send(("stage", "decode"))
    t = time.monotonic()
    stop_if_cancelled()
    pieces = decode_mlx(folder, latents)
    timings["decode"] = time.monotonic() - t
    audio = join(pieces, [s for s, _ in spans], seconds, SAMPLE_RATE)

    send(("stage", "write"))
    peaks = meter.close()
    result = {"peak_memory_gb": peaks, "duration": round(seconds, 2), "windows": len(spans), "steps": steps,
              "solver": job.get("solver", "euler"), "generate_seconds": round(timings["generate"], 1),
              "stage_seconds": {k: round(v, 1) for k, v in timings.items()},
              "engine": "mlx", "sample_rate": SAMPLE_RATE}
    if job.get("audio_out"):
        write_wav(job["audio_out"], audio, SAMPLE_RATE)
        result["audio"] = job["audio_out"]
    if job.get("video_out"):
        result["replaced_audio"] = mux(video, audio, SAMPLE_RATE, job["video_out"])
        result["output"] = job["video_out"]
    else:
        result["output"] = job.get("audio_out", "")
    return result


def write_wav(path: str, audio, sr: int) -> None:
    """16-bit PCM WAV, channels × samples (mono or stereo)."""
    import wave

    import numpy as np
    a = np.atleast_2d(np.asarray(audio, np.float32))
    pcm = (np.clip(a.T, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(a.shape[0])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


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
