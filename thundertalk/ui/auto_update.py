"""Quiet updates, the way ASMO does them.

About 8 s after launch, then every 4 hours, the newest release is looked up
(GitHub, the R2 mirror and ModelScope; the newest wins), downloaded from the
mirror the region prefers, and checked (sha256, our Developer ID team,
notarization). No dialog: a small "Restart to Update" control appears. Clicking
it swaps the app and relaunches; otherwise the update goes in when the app
quits. Nothing is installed or restarted while a dictation, a transcription,
speech, music or an agent's job is running: a click waits for it to finish.
"""
from __future__ import annotations

import pathlib
import threading
from typing import Callable, Optional

from PySide6.QtCore import QObject, QTimer, Signal

from thundertalk.core import app_activity
from thundertalk.core import updater
from thundertalk.core.relocate import being_replaced

IDLE, CHECKING, DOWNLOADING, READY, INSTALLING = "idle", "checking", "downloading", "ready", "installing"


class AutoUpdater(QObject):
    """One per app. Read ``state``, ``version``, ``progress``, ``waiting``,
    ``last_result`` after ``changed``."""

    changed = Signal()
    _checked = Signal(object, bool)          # (UpdateInfo | None, manual) from the worker thread
    _prepared = Signal(object, object)       # (UpdateInfo, new .app path)
    _failed = Signal(str)
    _progress = Signal(int, int)

    FIRST_CHECK_MS = 8_000
    EVERY_MS = 4 * 3600 * 1000
    BUSY_POLL_MS = 2_000

    def __init__(self, current_version: str, *, check: Callable = updater.check_for_update,
                 download: Callable = updater.download_update, prepare: Callable = updater.prepare_update,
                 install: Callable = updater.install_update, app_path: Callable = updater.installed_app_path,
                 busy: Callable[[], bool] = app_activity.busy, quit_app: Optional[Callable] = None,
                 run: Optional[Callable] = None, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.current = current_version
        self._check, self._download, self._prepare = check, download, prepare
        self._install, self._app_path, self._busy = install, app_path, busy
        self._quit = quit_app or _quit_app
        self._run = run or (lambda fn: threading.Thread(target=fn, name="auto-update", daemon=True).start())
        self.state = IDLE
        self.version = ""                    # the version that is downloading or ready
        self.progress = (0, 0)
        self.waiting = False                 # restart clicked, waiting for the app to be idle
        self.last_result = ""                # "up_to_date" | "failed" | "" (manual checks show it)
        self.info: Optional[updater.UpdateInfo] = None
        self._new_app: Optional[pathlib.Path] = None
        self._installed = False
        self._checked.connect(self._on_checked)
        self._prepared.connect(self._on_prepared)
        self._failed.connect(self._on_failed)
        self._progress.connect(self._on_progress)
        self._timer = QTimer(self)
        self._timer.setInterval(self.EVERY_MS)
        self._timer.timeout.connect(lambda: self.check_now(manual=False))
        self._wait_timer = QTimer(self)
        self._wait_timer.setInterval(self.BUSY_POLL_MS)
        self._wait_timer.timeout.connect(self._try_restart)

    # ── public ──
    @property
    def can_update(self) -> bool:
        """False when running from source: nothing to replace."""
        return self._app_path() is not None

    def start(self) -> None:
        if not self.can_update:
            return
        QTimer.singleShot(self.FIRST_CHECK_MS, lambda: self.check_now(manual=False))
        self._timer.start()

    def check_now(self, manual: bool = False) -> None:
        if self.state in (CHECKING, DOWNLOADING, INSTALLING) or not self.can_update:
            return
        self._before_check = self.state
        self.state, self.last_result = CHECKING, ""
        self.changed.emit()
        current = self.current

        def work() -> None:
            try:
                info = self._check(current)
            except Exception as exc:          # noqa: BLE001 - checks never raise, but be sure
                print(f"[AutoUpdate] check failed: {exc}")
                info = None
            self._checked.emit(info, manual)
        self._run(work)

    def restart_now(self) -> None:
        """The "Restart to Update" click: now if the app is idle, else as soon as it is."""
        if self.state != READY:
            return
        self.waiting = True
        self.changed.emit()
        self._try_restart()

    def restart_instead(self) -> bool:
        """The app has to restart anyway (ui/mic_recovery.py): True when a ready update does it."""
        if self.state != READY or self._busy():
            return False
        self.restart_now()
        return self.state == INSTALLING

    def install_on_quit(self) -> None:
        """Connected to aboutToQuit: an update that is ready goes in as the app exits."""
        if self.state != READY or self._installed or self._new_app is None or not self._new_app.is_dir():
            return
        app = self._app_path()
        if app is None or being_replaced(app):   # an installer the user opened is putting its copy there
            return
        try:
            self._install(self._new_app, app, relaunch=False)
            self._installed = True
            print(f"[AutoUpdate] {self.version} installs as the app quits")
        except Exception as exc:              # noqa: BLE001 - quitting must still work
            print(f"[AutoUpdate] install on quit failed: {exc}")

    # ── steps ──
    def _on_checked(self, info, manual: bool) -> None:
        before = getattr(self, "_before_check", IDLE)
        if info is None or (before == READY and info.version == self.version):
            self.state = before if before == READY else IDLE
            self.last_result = "up_to_date" if manual and before != READY else ""
            self.changed.emit()
            return
        if not updater._is_newer(info.version, self.current):
            self.state = IDLE
            self.changed.emit()
            return
        if not manual and info.version == updater.bad_version():
            print(f"[AutoUpdate] {info.version} did not start on this Mac; waiting for the next release")
            self.state = IDLE
            self.changed.emit()
            return
        # A newer release (or newer than the one already prepared): fetch it in the background.
        self.info, self.version, self.progress = info, info.version, (0, 0)
        self.state = DOWNLOADING
        self.changed.emit()

        def work() -> None:
            try:
                zip_path = self._download(info, progress_cb=lambda d, t: self._progress.emit(d, t))
                new_app = self._prepare(zip_path)
            except Exception as exc:          # noqa: BLE001
                self._failed.emit(str(exc))
                return
            self._prepared.emit(info, new_app)
        self._run(work)

    def _on_progress(self, done: int, total: int) -> None:
        self.progress = (done, total)
        self.changed.emit()

    def _on_prepared(self, info, new_app) -> None:
        self.info, self.version = info, info.version
        self._new_app = pathlib.Path(new_app)
        self.state = READY
        print(f"[AutoUpdate] {self.version} downloaded and verified; restart to update")
        self.changed.emit()

    def _on_failed(self, msg: str) -> None:
        print(f"[AutoUpdate] download failed: {msg}")
        self.state, self.version, self.last_result = IDLE, "", "failed"
        self.changed.emit()                   # the next 4-hourly check tries again

    def _try_restart(self) -> None:
        if self.state != READY or not self.waiting:
            self._wait_timer.stop()
            return
        if self._busy():
            if not self._wait_timer.isActive():
                print(f"[AutoUpdate] restart waits: {', '.join(app_activity.reasons()) or 'busy'}")
                self._wait_timer.start()
            return
        self._wait_timer.stop()
        app = self._app_path()
        if app is None or self._new_app is None or not self._new_app.is_dir():
            self.state, self.waiting, self.last_result = IDLE, False, "failed"
            self.changed.emit()
            return
        self.state = INSTALLING
        self.changed.emit()
        try:
            self._install(self._new_app, app, relaunch=True)
        except Exception as exc:              # noqa: BLE001
            print(f"[AutoUpdate] install failed: {exc}")
            self.state, self.waiting, self.last_result = READY, False, "failed"
            self.changed.emit()
            return
        self._installed = True
        self._quit()


def _quit_app() -> None:
    from PySide6.QtWidgets import QApplication
    QApplication.quit()
