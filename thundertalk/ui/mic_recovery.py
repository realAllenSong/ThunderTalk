"""When CoreAudio never gives the microphone back.

A stalled playback tap can recover in place (see audio._wake_playback). A stop or open call
that never returns holds the device's lock for as long as the process lives: the
microphone stays on and every later dictation fails (audio_executor.py). Only a restart frees it. So
once such a call is past hope, the words of the last dictation are delivered as usual, the user is told,
and the app opens itself again:

- nobody is looking at the window: by itself, as soon as nothing is running
- the window is open (there may be text in it): when the user presses the dictation key
- it already restarted for this a short while ago: it only says so, never a restart loop
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import threading
import time
from typing import Callable, Optional

from PySide6.QtCore import QObject, QTimer, Qt, Signal, Slot

from thundertalk.core import app_activity, updater
from thundertalk.core.audio_executor import get_executor, stuck_for
from thundertalk.core.audio import visualizer_running
from thundertalk.core.audio_diagnostics import audio_diagnostic

AGAIN_S = 600.0            # stuck again this soon after a restart: another one will not help
QUIET_S = 120.0            # a start later than this is not the one we asked for

_REOPEN = """i=0
while kill -0 "$1" 2>/dev/null && [ $i -lt 100 ]; do sleep 0.2; i=$((i+1)); done
[ $i -ge 100 ] && kill -9 "$1" 2>/dev/null
open -g "$2"
"""


def reopen_after_exit(app: pathlib.Path, pid: Optional[int] = None) -> None:
    """A detached helper opens *app* once this process is gone (20 s at most: it is stuck, after all)."""
    subprocess.Popen(["/bin/sh", "-c", _REOPEN, "sh", str(pid or os.getpid()), str(app)], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def restarted_as(settings, now: Optional[float] = None) -> str:
    """Asked once per start: "quiet" or "window" when this start is the one that freed the microphone
    (with the window closed or open before it), else ""."""
    how = str(settings.get("mic_restart_as") or "")
    if how:
        settings.set("mic_restart_as", "")
    since = (now or time.time()) - float(settings.get("mic_restart_at") or 0)
    return how if 0 <= since <= QUIET_S else ""


class MicStartup(QObject):
    """One in-flight dictation open. Only the GUI thread can accept or cancel it."""
    _done = Signal(str)
    ready = Signal(str)
    TIMEOUT = 9.0  # The HAL can come back after 7.5 s. Never wait on the event loop.

    def __init__(self, recorder, parent=None):
        super().__init__(parent)
        self.recorder = recorder
        self.pending = False
        self._cancelled = False
        self._done.connect(self._finish, Qt.QueuedConnection)

    def begin(self, device):
        if self.pending:
            raise RuntimeError("microphone still opening")
        self.pending, self._cancelled = True, False
        audio_diagnostic("microphone_open")
        started = time.monotonic()

        def run():
            error = ""
            try:
                self.recorder.start(device=device, timeout=self.TIMEOUT)
                if not self.recorder.is_recording:
                    error = "timeout"
            except Exception as exc:
                error = type(exc).__name__
            elapsed = round(1000 * (time.monotonic() - started))
            if error:
                audio_diagnostic("microphone_open_failed", error=error, ms=elapsed)
            else:
                audio_diagnostic("microphone_opened", ms=elapsed)
            try:
                self._done.emit(error)
            except RuntimeError:  # Qt already shut down
                self.recorder.stop()

        try:
            threading.Thread(target=run, name="mic-start", daemon=True).start()
        except RuntimeError:
            self._finish("thread")

    def cancel(self):
        # The worker owns the recorder lock until open returns. Don't wait for it here.
        self._cancelled = True

    @Slot(str)
    def _finish(self, error):
        self.pending = False
        if self._cancelled or error:
            try:
                self.recorder.stop()
            except Exception as exc:
                audio_diagnostic("startup_cleanup_failed", error=type(exc).__name__)
        if not self._cancelled:
            self.ready.emit(error)


class MicRecovery(QObject):
    POLL_MS = 1000

    def __init__(self, settings, *, say: Callable[[str], None], window_open: Callable[[], bool],
                 quit_app: Callable[[], None], log: Callable[..., None] = lambda *a, **k: None,
                 stuck: Callable[[], float] = stuck_for, busy: Callable[[], bool] = app_activity.busy,
                 app_path: Callable = updater.installed_app_path, reopen: Callable = reopen_after_exit,
                 now: Callable[[], float] = time.time, parent: Optional[QObject] = None) -> None:
        """*say* gets the end of an ``overlay.mic_stuck.…`` text key."""
        super().__init__(parent)
        self._settings, self._say, self._window_open, self._quit, self._log = settings, say, window_open, quit_app, log
        self._stuck, self._busy, self._app_path, self._reopen, self._now = stuck, busy, app_path, reopen, now
        self._told = ""
        self._visualizer_seen = False
        self._grace_until = 0.0
        self._asked = False                  # the user pressed the key: restart even with the window open
        self._leaving = False
        self._timer = QTimer(self)
        self._timer.setInterval(self.POLL_MS)
        self._timer.timeout.connect(self.check)

    def start(self) -> None:
        self._timer.start()

    def hotkey(self) -> bool:
        """The dictation key was pressed. True when it was used up here: there is no microphone to open."""
        if self._leaving:
            return True
        if not self._stuck():
            return False
        self._asked = True
        self._told = ""                      # say it again, now that somebody is looking
        self.check()
        return True

    def check(self) -> None:
        if self._leaving:
            return
        if not self._stuck():
            self._visualizer_seen = False
            self._grace_until = 0.0
            self._told, self._asked = "", False      # it came back by itself
            return
        # A stalled system playback tap can hold up *every* input, across app restarts.
        # Let CoreAudio unwind when the tap disappears before considering a restart.
        if get_executor().pending_mic_open and visualizer_running():
            self._visualizer_seen = True
            self._tell("visualizer")
            return
        if self._visualizer_seen:
            self._visualizer_seen = False
            self._grace_until = self._now() + 16  # observed CoreAudio retry period is ~14 s
        if self._now() < self._grace_until:
            self._tell("recovering")
            return
        app = self._app_path()
        if app is None:
            self._tell("reopen")
        elif 0 <= self._now() - float(self._settings.get("mic_restart_at") or 0) < AGAIN_S:
            self._tell("again")
        elif self._busy():
            self._tell("waiting")
        elif self._window_open() and not self._asked:
            self._tell("press")
        else:
            self._leaving = True
            self._tell("restarting")
            QTimer.singleShot(1500, lambda: self._restart(app))      # long enough to read it

    def _restart(self, app: pathlib.Path) -> None:
        if not self._stuck() or self._busy():  # the device recovered or a job began
            self._leaving = False
            return
        self._settings.set("mic_restart_at", self._now())
        self._settings.set("mic_restart_as", "window" if self._window_open() else "quiet")
        try:
            self._reopen(app)
        except OSError as exc:
            print(f"[Mic] could not schedule the restart: {exc}")
            self._leaving = False
            self._tell("reopen")
            return
        self._quit()

    def _tell(self, what: str) -> None:
        if what == self._told:
            return
        if not self._told:
            self._log("microphone_stuck", seconds=round(self._stuck(), 1))
        self._told = what
        print(f"[Mic] an audio call never returned; {what}")
        self._say(what)
