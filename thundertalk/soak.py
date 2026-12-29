"""Do what a day of dictating does, hundreds of times in a row, and measure what only repetition shows.

    ThunderTalk.app/Contents/MacOS/ThunderTalk --selftest soak --seconds 60 [--device NAME]
                                               [--file talk.wav --model ID]

One take is: open the microphone, hold it for a moment (also shorter than the hardware needs to start), stop,
play a silent sound, and with a model recognise the same clip. The release gate runs it on the built app, with
the sound library that ships. It fails on a call that never returns, a microphone that does not open, a stop
that takes too long, a different text for the same clip, or threads, files and memory that keep growing.
Unit tests cannot see these: 1.32.1 passed 2,688 of them and could still lose the microphone when a stop met
CoreAudio's own lock (2026-12-27)."""

from __future__ import annotations

import contextlib
import io
import random
import threading
import time

import numpy as np

HOLDS = (0.0, 0.02, 0.09, 0.13, 0.15, 0.3)     # around the ~130 ms a microphone needs for its first buffer
MAX_STOP_S = 1.5
GROWTH = {"threads": 3, "files": 8, "memory_mb": 200}


def verdict(r: dict) -> list[str]:
    """What is wrong with a finished run; empty when it is fine."""
    bad = []
    if r.get("interrupted"):
        bad.append("stopped for a live dictation")
    if r["stuck"]:
        bad.append("an audio call never returned")
    if r["takes"] < 10:
        bad.append(f"only {r['takes']} takes ran")
    if r["not_opened"]:
        bad.append(f"the microphone did not open {r['not_opened']} times")
    if r["not_played"]:
        bad.append(f"playback did not start {r['not_played']} times")
    if r["slowest_stop_s"] > MAX_STOP_S:
        bad.append(f"a stop took {r['slowest_stop_s']} s")
    if r.get("texts", 1) != 1:
        bad.append(f"the same clip gave {r['texts']} different texts")
    bad += [f"{k} grew by {r['growth'][k]}" for k, most in GROWTH.items() if r["growth"][k] > most]
    return bad


def quiet_microphone() -> str:
    """One that disturbs nobody: a virtual device, else the built-in microphone. Never a Bluetooth headset,
    which would drop the user's music to call quality."""
    from thundertalk.core.audio import AudioRecorder
    from thundertalk.core.input_devices import is_built_in
    names = AudioRecorder.list_devices()
    virtual = [n for n in names if any(v in n for v in ("BlackHole", "Microsoft Teams Audio", "WeMeet Audio"))]
    return next(iter(virtual or [n for n in names if is_built_in(n)]), "")


def _usage() -> dict:
    import psutil
    p = psutil.Process()
    return {"threads": threading.active_count(), "files": p.num_fds() if hasattr(p, "num_fds") else 0,
            "memory_mb": round(p.memory_info().rss / 2 ** 20)}


def run(seconds: float = 60.0, device: str = "", recognise=None) -> dict:
    """*recognise*: ``() -> text`` for the same clip every time, or None."""
    from thundertalk.core.audio import AudioRecorder
    from thundertalk.core.audio_executor import stuck_for
    from thundertalk.core.playback import Player
    from thundertalk.core.priority import DICTATION
    rng, rec, player = random.Random(7), AudioRecorder(), Player()
    device = device or quiet_microphone()
    player.load(np.zeros(4800, np.float32), 24000)
    takes = not_opened = not_played = 0
    slow_open = slow_stop = 0.0
    texts: set[str] = set()
    before, start = None, time.monotonic()
    interrupted = False
    while time.monotonic() - start < seconds and not stuck_for():
        # The installed app and this test can be different processes. Give
        # live dictation priority even if it starts halfway through the run.
        if DICTATION.active or DICTATION.since_end() <= time.monotonic() - start:
            interrupted = True
            break
        with contextlib.redirect_stdout(io.StringIO()):
            t = time.monotonic()
            rec.start(device or None)
            slow_open = max(slow_open, time.monotonic() - t)
            not_opened += not rec.is_recording
            time.sleep(rng.choice(HOLDS))
            t = time.monotonic()
            rec.stop()
            slow_stop = max(slow_stop, time.monotonic() - t)
            if DICTATION.active:
                interrupted = True
                break
            not_played += not player.play(0.0)
            time.sleep(rng.choice(HOLDS[:4]))
            t = time.monotonic()
            player.stop()
            slow_stop = max(slow_stop, time.monotonic() - t)
        if recognise is not None and takes % 3 == 0:
            texts.add(recognise())
        takes += 1
        if before is None and (takes >= 10 or time.monotonic() - start > seconds / 3):
            before = _usage()                  # after the warm-up: caches and the model are in
    time.sleep(0.3)
    after = _usage()
    before = before or after
    out = {"takes": takes, "stuck": bool(stuck_for()), "not_opened": not_opened, "not_played": not_played,
           "slowest_open_s": round(slow_open, 2), "slowest_stop_s": round(slow_stop, 2),
           "growth": {k: after[k] - before[k] for k in after}}
    if interrupted:
        out["interrupted"] = True
    if recognise is not None:
        out["texts"] = len(texts)
    return out
