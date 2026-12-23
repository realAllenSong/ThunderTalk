"""How this start came about: the Mac opened ThunderTalk at login, or the user did.

Silent launch (Settings) keeps the window away at login only. Someone who double-clicks the icon,
and the installer or an update opening the new version, always get the window.
"""

from __future__ import annotations

import ctypes
import sys
import time

SOON_S = 180.0            # login items can take a while on a busy Mac


def login_time() -> float:
    """When the user logged in on this Mac's screen, or 0."""
    if sys.platform != "darwin":
        return 0.0

    class _Utmpx(ctypes.Structure):
        _fields_ = [("user", ctypes.c_char * 256), ("id", ctypes.c_char * 4), ("line", ctypes.c_char * 32),
                    ("pid", ctypes.c_int32), ("type", ctypes.c_int16), ("sec", ctypes.c_int64),
                    ("usec", ctypes.c_int32), ("host", ctypes.c_char * 256), ("pad", ctypes.c_uint32 * 16)]
    try:
        lib = ctypes.CDLL(None)
        lib.getutxent.restype = ctypes.POINTER(_Utmpx)
        lib.setutxent()
        at = 0.0
        while entry := lib.getutxent():
            e = entry.contents
            if e.type == 7 and e.line == b"console":                 # USER_PROCESS
                at = max(at, float(e.sec))
        lib.endutxent()
        return at
    except (OSError, AttributeError):
        return 0.0


def by_login(marked: bool, now: float, login_at: float, last_start: float, autostart: bool) -> bool:
    """*marked*: macOS said so itself. It does not when it brings back the apps that were open at
    shutdown, so the first start soon after a login counts too, if ThunderTalk is to open at login."""
    if marked:
        return True
    return bool(autostart and login_at and 0 <= now - login_at <= SOON_S and last_start < login_at)


def stays_quiet(settings, login: bool, version: str) -> bool:
    """Only when there is nothing the user has to see: setup is done, a model is chosen, and this is not
    the first start of a new *version* (just installed or updated)."""
    return bool(login and settings.get("silent_launch") and settings.get("onboarding_done")
                and settings.get("active_model_id") and settings.get("last_run_version") == version)


def when_launched(then, wait_ms: int = 3000):
    """Call *then(marked)* once, as soon as macOS has said how the app was opened (the event is there
    only while the app finishes launching). Never later than *wait_ms*. Keep the returned object."""
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    told = []

    def tell(marked: bool) -> None:
        if not told:
            told.append(marked)
            then(marked)

    if sys.platform != "darwin" or QApplication.platformName() != "cocoa":
        QTimer.singleShot(0, lambda: tell(False))
        return None
    QTimer.singleShot(wait_ms, lambda: tell(False))
    try:
        from Foundation import NSNotificationCenter, NSObject
    except ImportError:
        return None

    class _Launched(NSObject):
        def did_(self, _note):
            tell(_marked_as_login_item())

    watcher = _Launched.alloc().init()
    NSNotificationCenter.defaultCenter().addObserver_selector_name_object_(
        watcher, b"did:", "NSApplicationDidFinishLaunchingNotification", None)
    return watcher


def _marked_as_login_item(event=None) -> bool:
    four = lambda code: int.from_bytes(code, "big")                       # noqa: E731
    try:
        from Foundation import NSAppleEventManager
        event = event or NSAppleEventManager.sharedAppleEventManager().currentAppleEvent()
        if event is None or event.eventID() != four(b"oapp"):
            return False
        how = event.paramDescriptorForKeyword_(four(b"prdt"))             # keyAEPropData
        return how is not None and how.enumCodeValue() == four(b"lgit")   # keyAELaunchedAsLogInItem
    except Exception as exc:
        print(f"[Launch] {exc}")
        return False


def now() -> float:
    return time.time()
