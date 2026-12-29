"""Dedicated worker thread for ALL PortAudio interactions.

Background
----------
macOS's CoreAudio HAL holds internal recursive mutexes during device
state changes (Bluetooth A2DP↔HFP profile switches, hot-unplug, sample-
rate negotiation). PortAudio's ``Pa_StopStream``, ``Pa_Terminate``,
``Pa_OpenStream``, and friends all route through that HAL and can block
on those mutexes for hours when the device gets into a bad state.

When such a call originates from the Qt main thread, the entire GUI
freezes. v1.1.12 patched ``stream.stop()`` specifically with an inline
watchdog; v1.1.13 generalises that pattern: ALL PortAudio calls run on
a single dedicated daemon thread, and callers wait with a bounded
timeout instead of a blocking system call.

If a job hangs, the watchdog releases the caller and the worker stays
inside the wedged PA call. The device's lock is then held for good: the
same microphone cannot be opened again from any thread of this process,
and macOS keeps showing it in use (measured 2026-12-27). Only leaving the
process frees it, so ``stuck_for`` tells the app (ui/mic_recovery.py),
and calls made meanwhile fail at once instead of waiting their timeout.

A call that is only slow (a Bluetooth handshake) still finishes after its
caller has gone. ``late`` then gets the result, so that a microphone
nobody waits for any more is closed again and not left on.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Any, Callable, Optional

# A call still running this long after its own timeout is not coming back.
STUCK_AFTER_S = 4.0


class AudioCallTimeout(Exception):
    """Raised when an enqueued PortAudio call did not finish in time."""


class _Job:
    __slots__ = ("fn", "timeout", "late", "must_run", "result", "exc", "done", "lock", "abandoned", "started", "mic_open")

    def __init__(self, fn: Callable[[], Any], timeout: float, late: Optional[Callable[[Any], None]],
                 must_run: bool) -> None:
        self.fn, self.timeout, self.late, self.must_run = fn, timeout, late, must_run
        self.result: Any = None
        self.exc: Optional[BaseException] = None
        self.done = threading.Event()
        self.lock = threading.Lock()          # "finished" and "given up on" exclude each other
        self.abandoned = False
        self.started = 0.0
        self.mic_open = False


class AudioExecutor:
    """Single-threaded executor that owns every PortAudio interaction.

    Submit work via ``call(fn, timeout=2.0)``. The function runs on the
    worker thread; the caller blocks at most ``timeout`` seconds. On
    timeout, ``AudioCallTimeout`` is raised and the job is abandoned: if it
    had not started it never will, unless ``must_run`` (closing a stream).
    """

    def __init__(self) -> None:
        self._q: "queue.Queue[Optional[_Job]]" = queue.Queue()
        self._current: Optional[_Job] = None
        self._thread = threading.Thread(
            target=self._loop, name="audio-executor", daemon=True
        )
        self._thread.start()

    def _loop(self) -> None:
        while True:
            job = self._q.get()
            if job is None:
                return
            if job.abandoned and not job.must_run:
                continue
            job.started = time.monotonic()
            self._current = job
            try:
                job.result = job.fn()
            except BaseException as exc:
                job.exc = exc
            with job.lock:
                job.done.set()
                late = job.late if job.abandoned and job.exc is None else None
            if late is not None:
                try:
                    late(job.result)
                except Exception as exc:
                    print(f"[Audio] cleaning up a late call failed: {type(exc).__name__}")
            self._current = None

    @property
    def stuck_for(self) -> float:
        """Seconds the running call has been past hope, 0 when all is well."""
        job = self._current
        if job is None:
            return 0.0
        return max(0.0, time.monotonic() - job.started - job.timeout - STUCK_AFTER_S)

    @property
    def pending_mic_open(self) -> bool:
        """A timed-out open still owns the HAL thread. Never queue another take behind it."""
        job = self._current
        return bool(job and job.mic_open and job.abandoned and not job.done.is_set())

    def call(self, fn: Callable[[], Any], timeout: float = 2.0, *,
             late: Optional[Callable[[Any], None]] = None, must_run: bool = False,
             mic_open: bool = False) -> Any:
        job = _Job(fn, timeout, late, must_run)
        job.mic_open = mic_open
        if mic_open and self.pending_mic_open:
            raise AudioCallTimeout("previous microphone open is still pending")
        if self.stuck_for:
            if must_run:                      # should the stuck call return after all
                job.abandoned = True
                self._q.put(job)
            raise AudioCallTimeout("an earlier audio call never returned; the microphone needs a restart of the app")
        self._q.put(job)
        if not job.done.wait(timeout=timeout):
            with job.lock:
                if not job.done.is_set():
                    job.abandoned = True
            if job.abandoned:
                raise AudioCallTimeout(
                    f"audio call did not complete within {timeout:.1f}s "
                    "(CoreAudio HAL likely wedged); job abandoned"
                )
        if job.exc is not None:
            raise job.exc
        return job.result

    def shutdown(self) -> None:
        """Best-effort: ask the worker to exit. Ignored if it's stuck."""
        self._q.put(None)


_default: Optional[AudioExecutor] = None


def get_executor() -> AudioExecutor:
    """Module-level singleton. First call lazily spins up the worker."""
    global _default
    if _default is None:
        _default = AudioExecutor()
    return _default


def stuck_for() -> float:
    """Like ``AudioExecutor.stuck_for``, without starting a worker."""
    return _default.stuck_for if _default is not None else 0.0
