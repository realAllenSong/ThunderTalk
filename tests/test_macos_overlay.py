"""Space policy without needing a WindowServer or changing the user's Space."""
from types import SimpleNamespace

from thundertalk.ui.macos_overlay import configure_window


class Window:
    def __init__(self):
        self.behavior = 2 | 128 | 512 | 16
        self.style = 8
        self.level_value = 8

    def collectionBehavior(self): return self.behavior
    def setCollectionBehavior_(self, value): self.behavior = value
    def styleMask(self): return self.style
    def setStyleMask_(self, value): self.style = value
    def isKindOfClass_(self, cls): return True
    def setBecomesKeyOnlyIfNeeded_(self, value): self.key_if_needed = value
    def setHidesOnDeactivate_(self, value): self.hides = value
    def className(self): return "QNSPanel"
    def level(self): return self.level_value
    def canBecomeKeyWindow(self): return False


def test_space_policy_preserves_level_and_unrelated_bits_and_is_idempotent():
    kit = SimpleNamespace(
        NSWindowCollectionBehaviorCanJoinAllSpaces=1,
        NSWindowCollectionBehaviorMoveToActiveSpace=2,
        NSWindowCollectionBehaviorFullScreenPrimary=128,
        NSWindowCollectionBehaviorFullScreenAuxiliary=256,
        NSWindowCollectionBehaviorFullScreenNone=512,
        NSWindowStyleMaskNonactivatingPanel=128, NSPanel=object,
    )
    window = Window()
    configure_window(window, kit)
    configure_window(window, kit)
    assert window.behavior == 16 | 1 | 256
    assert window.style == 8 | 128
    assert window.level() == 8
    assert window.key_if_needed and not window.hides


def test_hud_reapplies_policy_on_each_show_without_accepting_focus(qapp, monkeypatch):
    from PySide6.QtCore import Qt
    from thundertalk.ui import overlay
    calls = []
    monkeypatch.setattr(overlay, "configure_overlay", lambda widget: calls.append(widget))
    bar = overlay.VoiceOverlay()
    for _ in range(2):
        bar.show_recording()
        assert bar.isVisible()
        assert bar.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus
        assert bar.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        bar.hide_overlay()
        assert not bar.isVisible()
    assert len(calls) == 6  # before show, showEvent, and after native mapping
    bar.close()


def test_cocoa_panel_policy_survives_hide_show(qapp, _isolated_audio_log):
    import sys
    import pytest
    if sys.platform != "darwin" or qapp.platformName() != "cocoa":
        pytest.skip("requires macOS WindowServer: QT_QPA_PLATFORM=cocoa")
    import AppKit
    import objc
    from thundertalk.ui.overlay import VoiceOverlay
    bar = VoiceOverlay()
    native = objc.objc_object(c_void_p=int(bar.winId())).window()
    level = native.level()
    for _ in range(2):
        bar.show_recording()
        qapp.processEvents()
        behavior = native.collectionBehavior()
        assert native.isKindOfClass_(AppKit.NSPanel)
        assert behavior & AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
        assert behavior & AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
        assert not behavior & AppKit.NSWindowCollectionBehaviorMoveToActiveSpace
        assert not behavior & AppKit.NSWindowCollectionBehaviorFullScreenPrimary
        assert native.styleMask() & AppKit.NSWindowStyleMaskNonactivatingPanel
        join_apps = getattr(AppKit, "NSWindowCollectionBehaviorCanJoinAllApplications", 0)
        if join_apps:
            assert behavior & join_apps
            assert not behavior & AppKit.NSWindowCollectionBehaviorPrimary
            assert not behavior & AppKit.NSWindowCollectionBehaviorAuxiliary
        assert native.level() == level
        assert not native.canBecomeKeyWindow() and not native.isKeyWindow()
        bar.hide_overlay()
    bar.close()
    # Quiet when it works: one diagnostic line, and only when it fails.
    assert '"event": "hud_native' not in _isolated_audio_log.getvalue()


def test_other_app_fullscreen_policy_clears_mutually_exclusive_roles():
    kit = SimpleNamespace(
        NSWindowCollectionBehaviorCanJoinAllSpaces=1,
        NSWindowCollectionBehaviorMoveToActiveSpace=2,
        NSWindowCollectionBehaviorFullScreenPrimary=128,
        NSWindowCollectionBehaviorFullScreenAuxiliary=256,
        NSWindowCollectionBehaviorFullScreenNone=512,
        NSWindowCollectionBehaviorPrimary=1 << 16,
        NSWindowCollectionBehaviorAuxiliary=1 << 17,
        NSWindowCollectionBehaviorCanJoinAllApplications=1 << 18,
        NSWindowStyleMaskNonactivatingPanel=128, NSPanel=object,
    )
    window = Window()
    window.behavior |= kit.NSWindowCollectionBehaviorPrimary | kit.NSWindowCollectionBehaviorAuxiliary
    configure_window(window, kit)
    configure_window(window, kit)
    assert window.behavior == 16 | 1 | 256 | (1 << 18)
    assert window.level() == 8
    assert window.style == 8 | 128


def test_bar_follows_the_dictated_window_to_another_display_while_recording(qapp, monkeypatch):
    from PySide6.QtCore import QPoint, QRect
    from thundertalk.ui import overlay
    monkeypatch.setattr(overlay, "configure_overlay", lambda widget: None)
    here = qapp.primaryScreen()
    other = SimpleNamespace(availableGeometry=lambda: QRect(5000, 0, 1600, 900))
    target = [here]
    bar = overlay.VoiceOverlay()
    bar.set_screen_finder(lambda: target[0])
    moves = []
    monkeypatch.setattr(bar, "move", lambda *a: moves.append(a[0] if len(a) == 1 else QPoint(*a)))
    bar.show_recording()
    moves.clear()
    bar._follow_display()
    assert moves == []                                   # same display: stays put
    target[0] = other
    bar._drag_from = QPoint(1, 1)
    bar._follow_display()
    assert moves == []                                   # never under the user's hand
    bar._drag_from = None
    bar._follow_display()
    assert moves == [bar.bar_origin(QRect(5000, 0, 1600, 900))]
    bar.hide_overlay()
    bar.close()
