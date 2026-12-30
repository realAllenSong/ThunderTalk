"""Explicit paste and send. Never post real keys or read the user's clipboard."""
import sys
from types import SimpleNamespace

import pytest

from thundertalk.core import hotkey as hk, text_output as out

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS shortcuts")


def test_replay_skips_unsent_takes_and_respects_delete_and_restart(isolated_home):
    from thundertalk.core.history import HistoryStore
    store = HistoryStore()
    for source, text in [("final", "first"), ("final", "second"), ("cancelled", "discard"),
                         ("final", " "), ("failed", "bad")]:
        store.add(text, 2, 3, "fake", recognition_source=source)
    store = HistoryStore()
    assert store.last_dictation() == "second"
    store.remove(store.entries[3].id)
    assert store.last_dictation() == "first"
    store.clear()
    assert not store.last_dictation()


@pytest.mark.parametrize("combo", ["v", "alt_l", "cmd_l+v", "cmd_r+q", "alt_l+esc",
                                   "bad", "alt_l+tab+z", "shift_l+alt_l+z"])
def test_unsafe_or_shadowing_bindings(combo):
    assert hk.paste_shortcut(combo, "shift_r+z") is None


def test_settings_opt_in_clear_and_conflicts(qapp, isolated_home):
    from thundertalk.core.settings import Settings
    from thundertalk.ui.pages.settings_page import SettingsPage
    s = Settings()
    assert s.get("paste_last_hotkey") == "" and s.get("return_to_send") is False
    s.set("hotkey", "alt_l")
    page = SettingsPage(s)
    page._paste_capture._finalize("alt_l+insert")
    assert Settings().get("paste_last_hotkey") == "alt_l+insert"
    page._hotkey_capture._finalize("alt_l+insert")
    assert s.hotkey == "alt_l"
    page._set_return(True)
    assert Settings().get("return_to_send") is True
    page._clear_paste.click()
    assert not Settings().get("paste_last_hotkey")
    page.close()


def rig(monkeypatch):
    import Quartz as q
    listener = hk.HotkeyListener(lambda: None, "alt_l", on_chord=lambda: calls.append("chord"))
    calls = []
    monkeypatch.setattr(q, "CGEventTapEnable", lambda *args: None)
    monkeypatch.setattr(hk._KeyTap, "arm", lambda self, flag: (
        setattr(self, "_tap", object()), setattr(self, "_armed", flag)))

    def key(tap, vk, down=True, flags=0, repeat=False):
        e = q.CGEventCreateKeyboardEvent(None, vk, down)
        q.CGEventSetFlags(e, flags)
        if repeat:
            q.CGEventSetIntegerValueField(e, q.kCGKeyboardEventAutorepeat, 1)
        return tap._callback(None, q.kCGEventKeyDown if down else q.kCGEventKeyUp, e, None)
    return listener, calls, key


@pytest.mark.parametrize("enter", [36, 76])
def test_return_is_scoped_and_swallows_release_even_after_stop(monkeypatch, enter):
    listener, calls, key = rig(monkeypatch)
    send = lambda: calls.append("send")
    listener.arm_return(False, send)
    assert listener._return_tap is None
    listener.arm_return(True, send)
    tap = listener._return_tap
    for flags in (hk._SHIFT, hk._ALT, hk._CMD, hk._CTRL):
        assert key(tap, enter, flags=flags) is not None
    assert key(tap, enter, repeat=True) is not None
    assert key(tap, enter) is None
    listener.arm_return(False, send)
    assert key(tap, enter, repeat=True) is None
    assert key(tap, enter, down=False) is None
    assert key(tap, enter) is not None
    assert calls == ["send"]


def test_insert_cancels_modifier_tap_and_never_leaks_or_repeats(monkeypatch):
    listener, calls, key = rig(monkeypatch)
    replay = lambda: calls.append("paste")
    assert listener.configure_paste("alt_l+insert", replay)
    tap = listener._paste_tap
    listener.set_enabled(False)
    assert key(tap, 114, flags=hk._ALT) is not None
    listener.set_enabled(True)
    assert key(tap, 114, flags=hk._ALT | hk._SHIFT) is not None
    assert key(tap, 114, flags=hk._ALT) is None
    assert key(tap, 114, flags=hk._ALT, repeat=True) is None
    assert key(tap, 114, down=False) is None
    assert listener.configure_paste("", replay)
    assert key(tap, 114, flags=hk._ALT) is not None
    assert calls == ["chord", "paste"]


@pytest.fixture
def target(monkeypatch):
    ctx = SimpleNamespace(pid=413, field=object(), window=object(), value="", editable=True,
                          bundle="com.apple.Safari", keys=[], board="old", seq=1,
                          live=True, result="test", restored=[], on_paste=lambda: None)
    monkeypatch.setattr(out, "_frontmost_pid", lambda: ctx.pid)
    monkeypatch.setattr(out, "NSRunningApplication", SimpleNamespace(
        runningApplicationWithProcessIdentifier_=lambda pid: SimpleNamespace(bundleIdentifier=lambda: ctx.bundle)))
    monkeypatch.setattr(out.activity, "generation", 2)
    monkeypatch.setattr(out.activity, "available", True)
    monkeypatch.setattr(out, "_focused_field", lambda pid: (ctx.field, ctx.window))
    import threading
    ctx.requested = threading.Event()
    ctx.read_clipboard = True
    monkeypatch.setattr(out, "_offer_text", lambda text, keep: ctx)
    monkeypatch.setattr(out, "_editor_state", lambda field: (
        (ctx.value, None, None) if field is not None and ctx.value is not None else None))
    monkeypatch.setattr(out, "_board_version", lambda: ctx.seq)
    monkeypatch.setattr(out, "_mods_held", lambda: 0)
    monkeypatch.setattr(out, "_save_clipboard", lambda: ctx.board)
    monkeypatch.setattr(out, "_restore_clipboard", ctx.restored.append)
    monkeypatch.setattr(out.pyperclip, "paste", lambda: ctx.board)
    monkeypatch.setattr(out, "_write_clipboard", lambda text, transient: setattr(ctx, "board", text))

    def post(pid, key, flags=0):
        assert pid == 413
        ctx.keys.append(key)
        if key == 9:
            ctx.value = ctx.result
            if ctx.read_clipboard:
                ctx.requested.set()
            ctx.on_paste()
    monkeypatch.setattr(out, "_post_to", post)
    ctx.capture = lambda send=True: out.capture_target(413, 2, send=send)
    ctx.paste = lambda dest: out._guarded_paste("test", dest, True, lambda: ctx.live)
    return ctx


def test_replay_and_send_are_distinct_and_restore_clipboard(target):
    assert target.paste(target.capture(False)) == "pasted"
    assert target.keys == [9] and target.restored == ["old"]
    target.value = ""
    assert target.paste(target.capture()) == "sent"
    assert target.keys == [9, 9, 36]


@pytest.mark.parametrize("change", ["window", "field", "pid", "seq", "input", "stale"])
def test_no_send_after_target_change_or_user_input(target, change):
    def change_target():
        if change == "input":
            out.activity.generation += 1
        elif change == "stale":
            target.live = False
        else:
            setattr(target, change, 999)
    target.on_paste = change_target
    assert target.paste(target.capture()) == "pasted"
    assert target.keys == [9]
    assert bool(target.restored) == (change != "seq")


@pytest.mark.parametrize("app", ["com.openai.codex", "com.tencent.xinWeChat", "com.apple.Terminal",
                                 "com.googlecode.iterm2", "com.microsoft.VSCode", "unknown"])
def test_explicit_return_is_app_independent(target, app):
    target.bundle = app
    target.value = "draft"
    target.result = "drafttest"
    if app == "com.tencent.xinWeChat":
        target.field = None
    if app == "com.openai.codex":
        target.value = "\n"
        target.result = "test\n"
    assert target.paste(target.capture()) == "sent"
    assert target.keys == [9, 36]


def test_no_ax_fields_and_no_readback_still_press_return(target, monkeypatch):
    target.field = target.window = None
    target.result = None
    monkeypatch.setattr(out.activity, "available", False)
    assert target.paste(target.capture()) == "sent"
    assert target.keys == [9, 36]


def test_clipboard_verification_failure_has_no_keystrokes(target, monkeypatch):
    monkeypatch.setattr(out.pyperclip, "paste", lambda: "other")
    assert target.paste(target.capture()) == "skipped"
    assert target.restored == ["old"]
    assert target.keys == []


def test_ui_help_expands_and_changes_language(qapp, isolated_home, monkeypatch):
    from thundertalk.core import i18n
    from thundertalk.core.settings import Settings
    from thundertalk.ui.pages.settings_page import SettingsPage
    page = SettingsPage(Settings())
    assert page._paste_capture._hint.text() == "Set shortcut"
    rows = page._cards[0]._help_rows
    assert len(rows) == 2
    for button, hint, _, _ in rows:
        assert hint.isHidden()
        button.click()
        assert not hint.isHidden() and button.accessibleName()
    monkeypatch.setattr(i18n, "LANG", "zh")
    page.retranslate()
    assert "组合键" in rows[0][1].text()
    assert "终端" in rows[1][1].text()
    assert page._paste_capture._hint.text() == "点击设置快捷键"
    for button, hint, _, _ in rows:
        button.click()
        assert hint.isHidden()
    page.close()


def test_draft_empty_result_changed_target_and_missing_clipboard(target, monkeypatch):
    target.value = "draft"
    dest = target.capture()
    assert dest.can_send
    assert out._guarded_paste("  ", dest, True, lambda: True) == "skipped"
    monkeypatch.setattr(out, "_save_clipboard", lambda: None)
    assert target.paste(dest) == "skipped"
    target.window = object()
    assert target.paste(dest) == "skipped"
    assert not target.keys

@pytest.mark.parametrize("old, start, length, text, new, expected", [
    ("\n", 0, 0, "听写", "听写", True),
    ("", 0, 0, "test", "test\n", True),
    ("a🎤cd", 3, 1, "新", "a🎤新d", True),
    ("abcd", 1, 0, "x", "ax bcd", False),
    ("abcd", 1, 0, "x", "abcdx", False),
    ("abcd", None, None, "x", "abxcd", True),
    ("abcd", None, None, "x", "xxxcd", False),
    ("test", 0, 4, "test", "test", False),
    ("draft", 5, 0, "test", "other", False),
])
def test_insertion_evidence(old, start, length, text, new, expected):
    assert out._inserted((old, start, length), (new, None, None), text) is expected


@pytest.mark.parametrize("after", ["", "different", None])
def test_unchanged_or_ambiguous_field_cannot_send(target, after):
    target.result = after
    assert target.paste(target.capture()) == "pasted"
    assert target.keys == [9]


@pytest.mark.parametrize("early", [True, False])
def test_opaque_editor_needs_a_read_after_paste(target, early):
    target.field = None
    target.read_clipboard = False
    if early:
        target.requested.set()   # unrelated manager before Cmd+V
    assert target.paste(target.capture()) == "pasted"
    assert target.keys == [9]


def test_slow_paste_waits_for_evidence(target, monkeypatch):
    readings = iter(["", "", "", "", "", "test"])
    monkeypatch.setattr(out, "_editor_state", lambda field: (next(readings), 0, 0))
    assert target.paste(target.capture()) == "sent"
    assert target.keys == [9, 36]


def test_real_lazy_clipboard_provider_on_private_board(monkeypatch):
    import AppKit
    board = AppKit.NSPasteboard.pasteboardWithUniqueName()
    monkeypatch.setattr(AppKit, "NSPasteboard", SimpleNamespace(generalPasteboard=lambda: board))
    try:
        offer = out._offer_text("Example 🎤", True)
        assert not offer.requested.is_set()
        assert "org.nspasteboard.TransientType" in board.types()
        assert board.stringForType_(AppKit.NSPasteboardTypeString) == "Example 🎤"
        assert offer.requested.is_set()
    finally:
        board.releaseGlobally()


def test_replay_posts_command_v_before_releasing_its_own_modifiers(target, monkeypatch):
    flags = hk._CMD | hk._SHIFT
    dest = out.capture_target(413, 2, replay_modifiers=flags)
    monkeypatch.setattr(out, "_mods_held", lambda: flags)
    sleeps = []
    monkeypatch.setattr(out.time, "sleep", lambda seconds: sleeps.append((seconds, list(target.keys))))
    assert target.paste(dest) == "pasted"
    assert target.keys == [9] and target.restored == ["old"]
    assert all(keys == [9] for _, keys in sleeps)


def test_replay_never_ignores_a_new_modifier(target, monkeypatch):
    dest = out.capture_target(413, 2, replay_modifiers=hk._CMD | hk._SHIFT)
    monkeypatch.setattr(out, "_mods_held", lambda: hk._CTRL)
    monkeypatch.setattr(out.time, "monotonic", iter([0., 2.]).__next__)
    assert target.paste(dest) == "skipped"
    assert not target.keys


def test_replay_retries_readback_without_overwriting_user_copy(target, monkeypatch):
    dest = out.capture_target(413, 2, replay_modifiers=hk._ALT)
    def read():
        target.seq += 1
        return "new user copy"
    monkeypatch.setattr(out.pyperclip, "paste", read)
    assert target.paste(dest) == "skipped"
    assert not target.keys and not target.restored


def test_first_replay_binding_separates_clipboards_only_once(qapp, isolated_home):
    from thundertalk.core.settings import Settings
    from thundertalk.ui.pages.settings_page import SettingsPage
    page = SettingsPage(Settings())
    assert page._clipboard_toggle.isChecked()
    page._paste_capture._finalize("cmd_l+v")
    assert Settings().get("save_to_clipboard")
    page._paste_capture._finalize("cmd_l+shift_l+v")
    assert not page._clipboard_toggle.isChecked()
    assert not Settings().get("save_to_clipboard")
    assert "⌘" in page._clipboard_hint.text() and "⇧" in page._clipboard_hint.text()
    page._clipboard_toggle._flip()
    assert Settings().get("save_to_clipboard")
    page._paste_capture._finalize("alt_l+insert")
    assert page._clipboard_toggle.isChecked()
    page._clear_paste.click()
    page.close()
    page = SettingsPage(Settings())
    page._paste_capture._finalize("f8")
    assert Settings().get("save_to_clipboard")
    page.close()


def test_failed_replay_registration_preserves_clipboard_choice(qapp, isolated_home):
    from thundertalk.core.settings import Settings
    from thundertalk.ui.pages.settings_page import SettingsPage
    page = SettingsPage(Settings())
    page.register_paste_key = lambda key: not key
    page._paste_capture._finalize("alt_l+insert")
    assert not Settings().get("paste_last_hotkey")
    assert page._paste_capture.combo() == ""
    assert Settings().get("save_to_clipboard")
    page.close()


def test_existing_binding_keeps_its_preference_on_upgrade(qapp, isolated_home):
    from thundertalk.core.settings import Settings
    from thundertalk.ui.pages.settings_page import SettingsPage
    previous = Settings()
    previous._data.update(paste_last_hotkey="alt_l+insert", save_to_clipboard=True)
    previous.save()
    page = SettingsPage(Settings())
    page._paste_capture._finalize("f9")
    assert Settings().get("save_to_clipboard")
    page.close()
