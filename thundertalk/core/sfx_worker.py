"""Sound-effect worker process (spawned by ``core/sfx.py``).

Loads the chosen engine on MLX (Stable Audio 3, or MOSS-SoundEffect), writes one
.wav per take (each take a different seed), and exits so the memory goes back to macOS.
"""
from __future__ import annotations

import time
import traceback


class _Cancelled(Exception):
    pass


PEAK = 10 ** (-1 / 20)                # -1 dBFS: loud enough to hear, never clipped


def normalize(audio):
    """Peak-normalize a take to -1 dBFS. MOSS often comes out near -20 dBFS peak (barely
    audible next to speech) and Stable Audio 3 can overshoot 1.0 (clipped on write)."""
    import numpy as np
    audio = np.asarray(audio, np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    return audio * (PEAK / peak) if peak > 1e-4 else audio


def _gate(go, cancel) -> None:
    """Dictation first: wait while ``go`` is cleared, stop when cancelled."""
    while not go.wait(0.1):
        if cancel.is_set():
            raise _Cancelled()
    if cancel.is_set():
        raise _Cancelled()


def run(job: dict, send, go, cancel) -> dict:
    import random

    import mlx.core as mx
    import numpy as np
    import soundfile as sf

    mx.set_cache_limit(512 << 20)
    send(("stage", "load_model"))
    t = time.monotonic()
    _gate(go, cancel)
    moss = job.get("engine") == "moss-sfx"
    if moss:
        from thundertalk.core.moss_sfx.pipeline_mlx import MossSoundEffectPipeline
        model = MossSoundEffectPipeline.from_pretrained(job["folder"])
        sample_rate, channels = model.sample_rate, 1
    else:
        from thundertalk.core.stable_audio_3 import load
        model = load(job["folder"])
        sample_rate, channels = model.sample_rate, 2
    load_s = time.monotonic() - t
    base = job.get("seed")
    base = random.randrange(1 << 30) if base is None else int(base)
    outputs, seeds, steps = job["outputs"], [], job["steps"]
    total = len(outputs) * (steps if moss else 1)
    done = [0]

    def step(_i):
        done[0] += 1
        send(("progress", round(done[0] / total, 3)))
        _gate(go, cancel)

    send(("stage", "generate"))
    t = time.monotonic()
    for i, path in enumerate(outputs):
        _gate(go, cancel)
        seed = base + i
        if moss:
            # every take shares the prompt's encoding, so the 4 GB text encoder goes after the first
            model.engine.release_text_encoder = True
            audio = np.array(model(prompt=job["prompt"], seconds=job["seconds"], num_inference_steps=steps,
                                   cfg_scale=4.0, seed=seed, progress_bar_cmd=lambda x: x,
                                   on_step=step)).reshape(-1).astype(np.float32)
        else:
            audio = model.generate(job["prompt"], duration=job["seconds"], steps=steps, seed=seed)
            step(0)
        sf.write(path, normalize(audio), sample_rate)
        seeds.append(seed)
        mx.clear_cache()
    gen_s = time.monotonic() - t
    return {"outputs": outputs, "seeds": seeds, "seconds": job["seconds"], "sample_rate": sample_rate,
            "channels": channels, "steps": steps, "load_seconds": round(load_s, 2),
            "generate_seconds": round(gen_s, 2), "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
            "output": outputs[0]}


def _serve(conn, job, go, cancel) -> None:
    def send(event):
        try:
            conn.send(event)
        except (BrokenPipeError, OSError):
            raise _Cancelled()
    try:
        send(("done", run(job, send, go, cancel)))
    except _Cancelled:
        try:
            send(("cancelled",))
        except _Cancelled:
            pass
    except Exception as exc:                                # noqa: BLE001 - reported to the parent
        try:
            send(("error", "sfx:failed", f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}"[-1500:]))
        except _Cancelled:
            pass
    finally:
        conn.close()
