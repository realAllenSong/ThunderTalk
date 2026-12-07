"""Native Space policy for the non-activating dictation panel."""
from __future__ import annotations

import logging
import sys

from PySide6.QtGui import QGuiApplication

log = logging.getLogger(__name__)


def configure_overlay(widget) -> None:
    # winId is an NSView only with the Cocoa platform (not offscreen tests).
    if sys.platform != "darwin" or QGuiApplication.platformName() != "cocoa":
        return
    try:
        import AppKit
        import objc

        view = objc.objc_object(c_void_p=int(widget.winId()))
        window = view.window()
        if window is None:
            log.warning("HUD native window unavailable")
            return
        configure_window(window, AppKit)
    except Exception:
        # A visual courtesy must never interrupt recording or text insertion.
        log.warning("HUD native Space configuration failed", exc_info=True)


def configure_window(window, kit) -> None:
    """Keep Qt's panel and level; change only Space and activation policy."""
    before = int(window.collectionBehavior())
    behavior = before & ~(
        kit.NSWindowCollectionBehaviorMoveToActiveSpace
        | kit.NSWindowCollectionBehaviorFullScreenPrimary
        | kit.NSWindowCollectionBehaviorFullScreenNone
    )
    behavior |= (kit.NSWindowCollectionBehaviorCanJoinAllSpaces
                 | kit.NSWindowCollectionBehaviorFullScreenAuxiliary)
    # Qt.Tool creates an NSPanel. Do not replace Qt's native object or delegate.
    if window.isKindOfClass_(kit.NSPanel):
        window.setStyleMask_(window.styleMask() | kit.NSWindowStyleMaskNonactivatingPanel)
        window.setBecomesKeyOnlyIfNeeded_(True)
        window.setHidesOnDeactivate_(False)
    window.setCollectionBehavior_(behavior)
    log.debug("HUD native class=%s behavior=%#x->%#x style=%#x level=%s can_key=%s",
              window.className(), before, int(window.collectionBehavior()),
              int(window.styleMask()), window.level(), window.canBecomeKeyWindow())
