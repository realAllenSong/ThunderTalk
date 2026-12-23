"""A voiceprint made on the spot: the user reads a short text aloud, once.

For people with no kept dictations (a new user), and for anyone who would rather
record than wait. The audio stays in memory and is dropped when the voiceprint is
made; only the voiceprint is written (thundertalk/core/my_voice.py)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from thundertalk.core import my_voice as mv

TARGET_S = mv.MIN_ENROLL_S + 1.0   # voiced seconds after which the recording ends by itself
MAX_S = 90.0                       # … or after this long, whatever was said
SILENT_PEAK = 1e-3                 # nothing at all came from the microphone
QUIET_RMS = 0.0015                 # speech this faint is mostly the room (-56 dBFS)
OTHER_SHARE = 0.15                 # someone else in this share of the windows spoils a sample
SAME_VOICE = 0.35                  # an earlier print this like the new one is the same person


def voiced_seconds(x: Optional[np.ndarray]) -> float:
    """Seconds of speech so far, counted the way a voiceprint counts them."""
    if x is None or len(x) < mv.SR:
        return 0.0
    n = len(mv._voiced_windows(x))
    return n * mv.HOP_S + (mv.WIN_S - mv.HOP_S) if n else 0.0


@dataclass
class Sample:
    problem: str = ""                       # "" | silent | quiet | short | two_voices
    profile: Optional[mv.Profile] = None


def other_share(E: np.ndarray) -> float:
    """The share of windows that belong to a second voice; 0 when it is all one person.

    Asked of the windows alone: with two people in it, a voiceprint made from the sample is
    a blend that matches both, so comparing against it finds nobody else."""
    unit = lambda v: v / (float(np.linalg.norm(v)) + 1e-9)
    n = len(E)
    for _ in range(mv.PEEL_ROUNDS):
        if len(E) < 6:
            return 0.0
        S = E @ E.T
        a, b = np.unravel_index(int(np.argmin(S)), S.shape)          # start from the two least alike
        ca, cb = E[a], E[b]
        for _ in range(10):
            first = (E @ ca) >= (E @ cb)
            if first.all() or not first.any():
                return 0.0
            ca, cb = unit(E[first].mean(axis=0)), unit(E[~first].mean(axis=0))
        if float(ca @ cb) > mv.SEPARATE:
            return 0.0
        small = first if first.sum() < (~first).sum() else ~first
        if small.sum() >= mv.MIN_OTHER_WINDOWS:
            return float(small.sum()) / n
        E = E[~small]                       # a cough or a bump: set it aside and look again
    return 0.0


def check(x: Optional[np.ndarray], embed: Optional[Callable] = None) -> Sample:
    """A voiceprint from one recording, or the reason it cannot be used."""
    if x is None or not len(x) or float(np.max(np.abs(x))) < SILENT_PEAK:
        return Sample("silent")
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    spans = mv._voiced_windows(x)
    if not spans or voiced_seconds(x) < mv.MIN_ENROLL_S:
        return Sample("short")
    if float(np.median([np.sqrt(np.mean(x[a:b] ** 2)) for a, b in spans])) < QUIET_RMS:
        return Sample("quiet")
    memo: dict = {}
    base = embed or mv._default_embed

    def once(w: np.ndarray) -> np.ndarray:      # the check and the profile look at the same windows
        k = w.tobytes()
        if k not in memo:
            memo[k] = base(w)
        return memo[k]
    prof = mv.make_profile([x], source="recorded", embed=once)
    if prof is None:
        return Sample("short")
    if other_share(mv._embed_all(x, spans, once)) > OTHER_SHARE:
        return Sample("two_voices")
    return Sample(profile=prof)


def adopt(new: mv.Profile, old: Optional[mv.Profile] = None, path=None) -> mv.Profile:
    """Save ``new`` as the voiceprint. What was learned before stays only where it is the
    same person: recording a sample says "this is me", also on a Mac someone else used."""
    prints, seconds = list(new.prints), new.seconds
    if old is not None and old.prints:
        same = (old.matrix @ new.matrix.T).max(axis=1) >= SAME_VOICE
        prints += [p for p, ok in zip(old.prints, same) if ok]
        if same.any():
            seconds += old.seconds * float(same.mean())
    prof = mv.Profile(prints[:mv.MAX_PRINTS], seconds, time.time(), "recorded")
    prof.save(path)
    return prof
