"""Is the app doing something the user would lose by a restart?

An update is installed and the app relaunched, and a popup opens, only while
nothing is going on: no dictation or recording, no transcription, no speech,
music or sound job, no queued job from an agent. The app registers what it
knows (its own recording state, the job service) with ``register``; the
process-wide priorities below are always asked.
"""
from __future__ import annotations

from typing import Callable

_checks: list[Callable[[], bool]] = []


def register(check: Callable[[], bool]) -> None:
    """Add a ``() -> True when busy`` check (the app's recording state, the job service)."""
    _checks.append(check)


def clear() -> None:
    _checks.clear()


def _extra_model_held() -> bool:
    from thundertalk.core.priority import EXTRA_MODEL
    if EXTRA_MODEL.acquire(blocking=False):
        EXTRA_MODEL.release()
        return False
    return True


def reasons() -> list[str]:
    """What is going on right now (empty when idle)."""
    from thundertalk.core.priority import DICTATION, STUDIO
    out = []
    if DICTATION.active:
        out.append("dictation")
    if STUDIO.active:
        out.append("studio")
    try:
        if _extra_model_held():
            out.append("model_job")
    except Exception:            # noqa: BLE001 - an unreadable lock is not a reason to block
        pass
    for check in list(_checks):
        try:
            if check():
                out.append(getattr(check, "__name__", "app"))
        except Exception:        # noqa: BLE001
            pass
    return out


def busy() -> bool:
    return bool(reasons())
