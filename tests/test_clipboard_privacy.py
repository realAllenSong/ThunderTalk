"""Temporary dictation writes must never fall back to unmarked copying."""
from types import SimpleNamespace

import pytest
from thundertalk.core import text_output as output


@pytest.mark.parametrize("keep", [False, True])
def test_paste_and_retry_use_the_requested_privacy_policy(monkeypatch, keep):
    writes, restored = [], []
    monkeypatch.setattr(output, "_SYSTEM", "Darwin")
    monkeypatch.setattr(output, "_previous_app", "")
    monkeypatch.setattr(output.time, "sleep", lambda _: None)
    monkeypatch.setattr(output, "_save_clipboard", lambda: "original")
    monkeypatch.setattr(output, "_restore_clipboard", restored.append)
    monkeypatch.setattr(output, "_clipboard_write_verified",
                        lambda text, transient=False: writes.append(("verified", transient)) or False)
    monkeypatch.setattr(output, "_write_clipboard",
                        lambda text, transient=False: writes.append(("retry", transient)))
    monkeypatch.setattr(output, "_send_cmd_v_darwin", lambda: None)
    output._do_paste("synthetic text", keep)
    assert writes == [("verified", keep), ("retry", keep)]
    assert restored == (["original"] if keep else [])


def test_private_write_failure_never_uses_plain_copy(monkeypatch):
    monkeypatch.setattr(output.time, "sleep", lambda _: None)
    calls = []
    def fail(text, transient=False):
        calls.append(transient)
        raise RuntimeError("pasteboard unavailable")
    monkeypatch.setattr(output, "_write_clipboard", fail)
    assert not output._clipboard_write_verified("synthetic", transient=True)
    assert calls == [True] * output._MAX_CLIPBOARD_RETRIES


def test_native_selector_is_set_before_publishing():
    pytest.importorskip("objc")
    class Board:
        def respondsToSelector_(self, selector):
            return selector == b"_setShouldExcludeFromHistory:"
        def _setShouldExcludeFromHistory_(self, value):
            self.excluded = value
    board = Board()
    output._prepare_private_pasteboard(board)
    assert board.excluded is True


def test_native_pasteboard_roundtrip_without_touching_general_clipboard(monkeypatch):
    import sys
    if sys.platform != "darwin":
        pytest.skip("macOS pasteboard integration")
    import AppKit
    # A unique named board: never read/write the user's clipboard or history.
    board = AppKit.NSPasteboard.pasteboardWithUniqueName()
    monkeypatch.setattr(AppKit, "NSPasteboard", SimpleNamespace(generalPasteboard=lambda: board))
    monkeypatch.setattr(output, "_SYSTEM", "Darwin")
    try:
        output._write_clipboard("synthetic 中文 😀", transient=True)
        assert board.stringForType_(AppKit.NSPasteboardTypeString) == "synthetic 中文 😀"
        assert "org.nspasteboard.TransientType" in board.types()
        assert "org.nspasteboard.ConcealedType" in board.types()
        # Restoration preserves multiple items and binary formats exactly.
        original = [[("public.utf8-plain-text", b"old"), ("public.rtf", b"{\\rtf1 old}")],
                    [("public.png", b"synthetic-image-bytes")]]
        output._restore_clipboard(original)
        saved = output._save_clipboard()
        assert len(saved) == len(original)
        # AppKit may synthesize additional equivalent text representations.
        for actual, expected in zip(saved, original):
            assert all(dict(actual)[kind] == data for kind, data in expected)
        output._restore_clipboard([])
        assert not board.pasteboardItems()
    finally:
        board.releaseGlobally()


def test_history_exclusion_falls_back_to_expiration(monkeypatch):
    pytest.importorskip("objc")
    class Board:
        def respondsToSelector_(self, selector):
            return selector == b"_setExpirationDate:"
        def _setExpirationDate_(self, date):
            self.date = date
    board = Board()
    output._prepare_private_pasteboard(board)
    assert 290 < board.date.timeIntervalSinceNow() <= 300


def test_missing_native_history_api_is_reported(caplog):
    pytest.importorskip("objc")
    board = SimpleNamespace(respondsToSelector_=lambda _: False)
    output._prepare_private_pasteboard(board)
    assert "Native clipboard history exclusion unavailable" in caplog.text


def test_mac_private_write_publishes_policy_before_text(monkeypatch):
    kit = pytest.importorskip("AppKit")
    events = []
    class Board:
        def prepareForNewContentsWithOptions_(self, options):
            events.append(("prepare", options))
        def respondsToSelector_(self, selector):
            return selector == b"_setShouldExcludeFromHistory:"
        def _setShouldExcludeFromHistory_(self, value):
            events.append(("exclude", value))
        def writeObjects_(self, items):
            events.append(("publish", tuple(str(t) for t in items[0].types())))
            return True
    monkeypatch.setattr(kit, "NSPasteboard", SimpleNamespace(generalPasteboard=Board))
    monkeypatch.setattr(output, "_SYSTEM", "Darwin")
    output._write_clipboard("synthetic", transient=True)
    assert events[:2] == [("prepare", kit.NSPasteboardContentsCurrentHostOnly), ("exclude", True)]
    assert events[2][0] == "publish"
    assert set(events[2][1]) >= {str(kit.NSPasteboardTypeString),
                               "org.nspasteboard.TransientType", "org.nspasteboard.ConcealedType"}


def test_restoring_the_users_clipboard_adds_no_expiry_or_host_only(monkeypatch):
    """On macOS without the history selector the privacy fallback is a 5-minute expiry. Applied
    to the restored clipboard it would empty what the user had copied; it is for the temporary
    text only."""
    kit = pytest.importorskip("AppKit")
    events = []
    class Board:
        def clearContents(self): events.append("clear")
        def prepareForNewContentsWithOptions_(self, options): events.append("host-only")
        def respondsToSelector_(self, selector): return True
        def _setExpirationDate_(self, date): events.append("expiry")
        def _setShouldExcludeFromHistory_(self, value): events.append("exclude")
        def writeObjects_(self, items): events.append("write"); return True
    monkeypatch.setattr(kit, "NSPasteboard", SimpleNamespace(generalPasteboard=Board))
    monkeypatch.setattr(output, "_SYSTEM", "Darwin")
    output._restore_clipboard([[("public.utf8-plain-text", b"what the user copied")]])
    assert events == ["clear", "write"]
