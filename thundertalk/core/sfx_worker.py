"""Sound-effect worker process (spawned by ``core/sfx.py``).

Loads Stable Audio 3 on MLX, writes one .wav per take (each take a different
seed), and exits so the memory goes back to macOS.
"""
from __future__ import annotations

import time
import traceback


class _Cancelled(Exception):
    pass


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
    import soundfile as sf
    from thundertalk.core.stable_audio_3 import load

    send(("stage", "load_model"))
    t = time.monotonic()
    _gate(go, cancel)
    model = load(job["folder"])
    load_s = time.monotonic() - t
    base = job.get("seed")
    base = random.randrange(1 << 30) if base is None else int(base)
    outputs, seeds = job["outputs"], []
    send(("stage", "generate"))
    t = time.monotonic()
    for i, path in enumerate(outputs):
        _gate(go, cancel)
        seed = base + i
        audio = model.generate(job["prompt"], duration=job["seconds"], steps=job["steps"], seed=seed)
        sf.write(path, audio, model.sample_rate)
        seeds.append(seed)
        send(("progress", round((i + 1) / len(outputs), 3)))
    gen_s = time.monotonic() - t
    return {"outputs": outputs, "seeds": seeds, "seconds": job["seconds"], "sample_rate": model.sample_rate,
            "channels": 2, "load_seconds": round(load_s, 2), "generate_seconds": round(gen_s, 2),
            "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2), "output": outputs[0]}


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
