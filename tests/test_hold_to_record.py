"""Issue #11: Hold to Record — key down starts, key up ends the take."""

import pytest

from thundertalk.core.hotkey import HotkeyListener


class Ev:
    def __init__(self, etype, vk, flags=0):
        self._t, self._vk, self._f = etype, vk, flags

    def type(self):
        return self._t

    def keyCode(self):
        return self._vk

    def modifierFlags(self):
        return self._f

    def timestamp(self):
        return 0.0


CTRL, SHIFT = 59, 56
F_CTRL, F_SHIFT = 1 << 18, 1 << 17


def test_combo_press_and_release_callbacks():
    calls = []
    hk = HotkeyListener(lambda: calls.append("down"), "ctrl_l+shift_l", on_release=lambda: calls.append("up"))
    hk._handle_event(Ev(12, CTRL, F_CTRL))
    hk._handle_event(Ev(12, SHIFT, F_CTRL | F_SHIFT))
    assert calls == ["down"]
    hk._handle_event(Ev(12, SHIFT, F_CTRL))            # let go of one key
    assert calls == ["down", "up"]
    hk._handle_event(Ev(12, CTRL, 0))                  # no second release
    assert calls == ["down", "up"]


def test_single_key_release_and_no_release_without_fire():
    calls = []
    hk = HotkeyListener(lambda: calls.append("down"), "f4", on_release=lambda: calls.append("up"))
    hk._handle_event(Ev(11, 118))                      # stray key-up: nothing
    hk._handle_event(Ev(10, 118))
    hk._handle_event(Ev(11, 118))
    assert calls == ["down", "up"]


def test_release_callback_is_optional():
    hk = HotkeyListener(lambda: None, "f4")
    hk._handle_event(Ev(10, 118))
    hk._handle_event(Ev(11, 118))                      # must not raise


def test_settings_offers_hold_and_remembers_it(qapp, isolated_home):
    from thundertalk.core.settings import Settings
    from thundertalk.ui.pages.settings_page import SettingsPage
    prefs = Settings()
    page = SettingsPage(prefs)
    combo = page._mode_combo
    assert [combo.itemData(i) for i in range(combo.count())] == ["toggle", "hold"]
    combo.setCurrentIndex(1)
    assert prefs.get("press_mode") == "hold"
    page2 = SettingsPage(prefs)                        # reopening keeps the choice
    assert page2._mode_combo.currentIndex() == 1
    page.close()
    page2.close()


class Fake:
    def __init__(self, mode="hold", delay=300, modifier_only=False):
        self.mode, self.delay, self.recording, self.calls, self.logs = mode, delay, False, [], []
        self.modifier_only = modifier_only
        self.counter = 0                               # system input counter (key/click/scroll)
        self.flags = 0                                 # system modifier/Caps Lock changes

    def toggle(self):
        self.recording = not self.recording
        self.calls.append("start" if self.recording else "stop")

    def gate(self):
        from thundertalk.core.hold import HoldGate
        return HoldGate(hold_mode=lambda: self.mode == "hold", delay_ms=lambda: self.delay,
                        busy=lambda: self.recording, toggle=self.toggle,
                        log=lambda ev, **k: self.logs.append(ev),
                        modifier_only=lambda: self.modifier_only, activity=lambda: (self.counter, self.flags))


def wait(qapp, ms):
    import time
    end = time.monotonic() + ms / 1000
    while time.monotonic() < end:
        qapp.processEvents()
        time.sleep(.005)


def test_quick_tap_never_starts_a_take(qapp):
    f = Fake(delay=300)
    g = f.gate()
    for _ in range(3):                                 # tap, tap, tap
        g.press()
        wait(qapp, 80)
        g.release()
    wait(qapp, 400)
    assert f.calls == [] and f.logs.count("hold_tap_ignored") == 3


def test_shortcut_with_the_hotkey_is_ignored(qapp):
    f = Fake(delay=300)
    g = f.gate()
    g.press()                                          # ⌃ down
    wait(qapp, 50)
    g.chord()                                          # C down: ⌃C
    wait(qapp, 400)                                    # still holding ⌃ past the delay
    g.release()
    assert f.calls == [] and "hold_chord_ignored" in f.logs


def test_hold_past_the_delay_records_until_release(qapp):
    f = Fake(delay=200)
    g = f.gate()
    g.press()
    wait(qapp, 300)
    assert f.calls == ["start"]
    g.chord()                                          # other keys during a take don't stop it
    wait(qapp, 100)
    g.release()
    assert f.calls == ["start", "stop"]


def test_toggle_mode_is_unchanged(qapp):
    f = Fake(mode="toggle")
    g = f.gate()
    g.press(); g.release(); g.press(); g.release()
    assert f.calls == ["start", "stop"]


def test_menu_bar_take_is_stopped_by_the_key(qapp):
    f = Fake()
    g = f.gate()
    f.toggle()                                         # started from the menu bar
    g.press()
    g.release()                                        # release must not start a new take
    wait(qapp, 400)
    assert f.calls == ["start", "stop"]


def test_settings_hold_delay_row(qapp, isolated_home):
    from thundertalk.core.settings import Settings
    from thundertalk.ui.pages.settings_page import SettingsPage
    prefs = Settings()
    page = SettingsPage(prefs)
    page.show()
    assert not page._hold_delay_combo.isVisible()      # only in Hold mode
    page._mode_combo.setCurrentIndex(1)
    assert page._hold_delay_combo.isVisible()
    assert page._hold_delay_combo.currentData() == 300
    page._hold_delay_combo.setCurrentIndex(page._hold_delay_combo.findData(500))
    assert prefs.get("hold_delay_ms") == 500
    page.close()


def test_listener_reports_chords_only_while_fired():
    calls = []
    hk = HotkeyListener(lambda: calls.append("down"), "ctrl_l", on_release=lambda: calls.append("up"),
                        on_chord=lambda: calls.append("chord"))
    hk._handle_event(Ev(10, 8))                        # C alone: nothing
    hk._handle_event(Ev(11, 8))
    hk._handle_event(Ev(12, CTRL, F_CTRL))             # ⌃ down → fired
    hk._handle_event(Ev(10, 8))                        # C while ⌃ held → chord
    hk._handle_event(Ev(11, 8))
    hk._handle_event(Ev(12, CTRL, 0))
    assert calls == ["down", "chord", "up"]


def test_custom_hold_delay_is_typed_and_remembered(qapp, isolated_home):
    from thundertalk.core.settings import Settings
    from thundertalk.ui.pages.settings_page import SettingsPage
    prefs = Settings()
    page = SettingsPage(prefs)
    page.show()
    page._mode_combo.setCurrentIndex(1)
    combo, spin = page._hold_delay_combo, page._hold_delay_spin
    assert not spin.isVisible()                        # presets: no field
    combo.setCurrentIndex(combo.findData(-1))          # Custom…
    assert spin.isVisible()
    spin.lineEdit().setText("0.45")
    spin.interpretText()
    spin.editingFinished.emit()
    assert prefs.get("hold_delay_ms") == 450
    page2 = SettingsPage(prefs)                        # reopening shows Custom with 0.45
    page2.show()
    assert page2._hold_delay_combo.currentData() == -1
    assert page2._hold_delay_spin.isVisible() and abs(page2._hold_delay_spin.value() - .45) < 1e-9
    spin.setValue(99)                                  # clamped to the 3 s maximum
    assert prefs.get("hold_delay_ms") == 3000
    combo.setCurrentIndex(combo.findData(500))         # back to a preset hides the field
    assert not spin.isVisible() and prefs.get("hold_delay_ms") == 500
    page.close()
    page2.close()


# ── #12: Toggle with a modifier-only hotkey (Left ⌥) ─────────────────────

ALT = 58
F_ALT = 1 << 19
TAB = 48


def test_toggle_modifier_tap_toggles_on_release(qapp):
    f = Fake(mode="toggle", modifier_only=True)
    g = f.gate()
    g.press()
    assert f.calls == []                               # nothing while ⌥ is down
    g.release()
    assert f.calls == ["start"]
    g.press(); g.release()
    assert f.calls == ["start", "stop"]


def test_toggle_modifier_with_tab_never_toggles(qapp):
    f = Fake(mode="toggle", modifier_only=True)
    g = f.gate()
    g.press(); g.chord(); g.release()                  # ⌥Tab: switch windows
    assert f.calls == [] and "toggle_chord_ignored" in f.logs
    f.toggle()                                         # a take is running…
    g.press(); g.chord(); g.release()                  # …⌥Tab does not stop it either
    assert f.calls == ["start"]


def test_toggle_modifier_long_press_is_not_a_tap(qapp, monkeypatch):
    from thundertalk.core import hold
    monkeypatch.setattr(hold, "TAP_MAX_MS", 50)
    f = Fake(mode="toggle", modifier_only=True)
    g = f.gate()
    g.press()
    wait(qapp, 120)
    g.release()
    assert f.calls == [] and "toggle_long_press_ignored" in f.logs


def test_toggle_function_key_still_fires_on_press(qapp):
    f = Fake(mode="toggle", modifier_only=False)
    g = f.gate()
    g.press()
    assert f.calls == ["start"]                        # F4 / ⌘⇧Space: instant, as before


def test_listener_option_tab_and_option_click_are_chords():
    calls = []
    hk = HotkeyListener(lambda: calls.append("down"), "alt_l", on_release=lambda: calls.append("up"),
                        on_chord=lambda: calls.append("chord"))
    hk._handle_event(Ev(12, ALT, F_ALT))
    hk._handle_event(Ev(10, TAB))                      # ⌥Tab
    hk._handle_event(Ev(11, TAB))
    hk._handle_event(Ev(12, ALT, 0))
    assert calls == ["down", "chord", "up"]

    class Click:                                       # mouse events have no keyCode
        def type(self):
            return 1
        def keyCode(self):
            raise AssertionError("keyCode read on a mouse event")
    calls.clear()
    hk._handle_event(Click())                          # click without ⌥: nothing
    hk._handle_event(Ev(12, ALT, F_ALT))
    hk._handle_event(Click())                          # ⌥-click
    hk._handle_event(Ev(12, ALT, 0))
    assert calls == ["down", "chord", "up"]


def test_app_detects_modifier_only_hotkeys():
    from thundertalk.core.hotkey import _is_modifier_name, _parse_combo
    def mod_only(c):
        parts = _parse_combo(c)
        return bool(parts) and all(_is_modifier_name(p) for p in parts)
    assert mod_only("alt_l") and mod_only("cmd_r") and mod_only("ctrl_l+alt_l")
    assert not mod_only("f4") and not mod_only("cmd_l+space") and not mod_only("")


def test_option_tab_taken_by_another_app_still_does_not_toggle(qapp):
    """Raycast/AltTab consume ⌥Tab before our monitor sees Tab: no chord
    report arrives, but the system input counter moves."""
    f = Fake(mode="toggle", modifier_only=True)
    g = f.gate()
    g.press()
    f.counter += 1                                     # Tab, seen only by the system
    f.flags += 1                                       # ⌥ up
    g.release()
    assert f.calls == [] and "toggle_chord_ignored" in f.logs
    g.press(); f.flags += 1; g.release()               # a clean tap: only ⌥'s own release
    assert f.calls == ["start"]


def test_hold_mode_modifier_shortcut_taken_by_another_app(qapp):
    f = Fake(mode="hold", delay=100, modifier_only=True)
    g = f.gate()
    g.press()
    f.counter += 1
    wait(qapp, 200)
    g.release()
    assert f.calls == [] and "hold_chord_ignored" in f.logs


def test_counter_is_ignored_for_function_keys(qapp):
    f = Fake(mode="hold", delay=100, modifier_only=False)
    g = f.gate()
    g.press()
    f.counter += 5                                     # F4 auto-repeat moves the counter
    wait(qapp, 200)
    assert f.calls == ["start"]
    g.release()
    assert f.calls == ["start", "stop"]


def test_option_with_caps_lock_or_another_modifier_does_not_toggle(qapp):
    f = Fake(mode="toggle", modifier_only=True)
    g = f.gate()
    for extra in (2, 1):                               # Caps Lock down+up / one edge only
        g.press()
        f.flags += extra                               # Caps Lock, Right ⌥ or ⌘ with Left ⌥ held
        f.flags += 1                                   # Left ⌥ up
        g.release()
    assert f.calls == [] and f.logs.count("toggle_chord_ignored") == 2


def test_listener_caps_lock_and_other_modifiers_are_chords():
    CAPS, CMD, ALT_R = 57, 55, 61
    for vk, flags in ((CAPS, F_ALT | (1 << 16)), (CMD, F_ALT | (1 << 20)), (ALT_R, F_ALT)):
        calls = []
        hk = HotkeyListener(lambda: calls.append("down"), "alt_l", on_release=lambda: calls.append("up"),
                            on_chord=lambda: calls.append("chord"))
        hk._handle_event(Ev(12, ALT, F_ALT))
        hk._handle_event(Ev(12, vk, flags))
        hk._handle_event(Ev(12, ALT, 0))
        assert calls[:2] == ["down", "chord"] and "up" in calls, (vk, calls)


def test_input_activity_reads_the_system_counters():
    from thundertalk.core.hotkey import input_activity
    keys, flags = input_activity()
    assert keys > 0 and flags > 0


# #27: Mission Control consumes Tab and sometimes the modifier release as well.
@pytest.mark.parametrize("between", ["click", "escape", "nothing"])
@pytest.mark.parametrize("combo,vk,flag", [
    ("alt_l", ALT, F_ALT), ("alt_r", 61, F_ALT | 0x40),
    ("cmd_l", 55, (1 << 20) | 0x08), ("cmd_r", 54, (1 << 20) | 0x10),
    ("ctrl_l", CTRL, F_CTRL | 0x01), ("ctrl_r", 62, F_CTRL | 0x2000),
    ("shift_l", SHIFT, F_SHIFT | 0x02), ("shift_r", 60, F_SHIFT | 0x04),
])
def test_first_tap_after_missing_modifier_release(qapp, between, combo, vk, flag):
    f = Fake(mode="toggle", modifier_only=True)
    g = f.gate()
    hk = HotkeyListener(g.press, combo, on_release=g.release, on_chord=g.chord)
    for expected in (["start"], ["start", "stop"]):
        before = list(f.calls)
        hk._handle_event(Ev(12, vk, flag))
        f.counter += 1                                # system took Tab
        f.flags += 1                                  # and the release
        if between == "click":
            hk._handle_event(Ev(1, 0))
        elif between == "escape":
            hk._handle_event(Ev(10, 53))
            hk._handle_event(Ev(11, 53))
        f.flags += 1
        hk._handle_local_event(Ev(12, vk, flag))     # next real press, after focus changed
        assert f.calls == before
        f.flags += 1
        hk._handle_local_event(Ev(12, vk))
        assert f.calls == expected


def test_another_shortcut_after_missing_release_is_still_a_chord(qapp):
    f = Fake(mode="toggle", modifier_only=True)
    g = f.gate()
    hk = HotkeyListener(g.press, "alt_l", g.release, g.chord)
    hk._handle_event(Ev(12, ALT, F_ALT))
    f.counter += 1
    f.flags += 2
    hk._handle_event(Ev(12, ALT, F_ALT))
    f.counter += 1                                    # second Tab also invisible
    f.flags += 1
    hk._handle_event(Ev(12, ALT))
    assert f.calls == []
    hk._handle_event(Ev(12, ALT, F_ALT))
    hk._handle_event(Ev(12, ALT))
    assert f.calls == ["start"]


@pytest.mark.parametrize("sides", [True, False])
def test_releasing_left_option_with_right_held_does_not_rearm(qapp, sides):
    f = Fake(mode="toggle", modifier_only=True)
    g = f.gate()
    hk = HotkeyListener(g.press, "alt_l", g.release, g.chord)
    left, right = (0x20, 0x40) if sides else (0, 0)
    hk._handle_event(Ev(12, ALT, F_ALT | left))
    hk._handle_event(Ev(12, 61, F_ALT | left | right))
    hk._handle_event(Ev(12, ALT, F_ALT | right))
    assert not hk._fired
    hk._handle_event(Ev(12, 61, 0))
    assert f.calls == []
    hk._handle_event(Ev(12, ALT, F_ALT | left))
    hk._handle_event(Ev(12, ALT))
    assert f.calls == ["start"]


def test_hold_recovers_after_missed_release_without_stopping_twice(qapp):
    f = Fake(mode="hold", delay=50, modifier_only=True)
    g = f.gate()
    hk = HotkeyListener(g.press, "alt_l", g.release, g.chord)
    hk._handle_event(Ev(12, ALT, F_ALT))
    hk._handle_event(Ev(1, 0))
    hk._handle_event(Ev(12, ALT, F_ALT))
    wait(qapp, 120)
    assert f.calls == ["start"]
    hk._handle_event(Ev(12, ALT, F_ALT))              # no release observed during the take
    assert f.calls == ["start"]
    hk._handle_event(Ev(12, ALT))
    assert f.calls == ["start", "stop"]


def test_native_duplicate_flags_event_cannot_revive_cancelled_tap(qapp, _isolated_audio_log):
    from AppKit import NSEvent, NSFlagsChanged

    def option(stamp, down):
        # Real AppKit event objects, never posted to the user's keyboard.
        make = NSEvent.keyEventWithType_location_modifierFlags_timestamp_windowNumber_context_characters_charactersIgnoringModifiers_isARepeat_keyCode_
        return make(NSFlagsChanged, (0, 0), F_ALT | 0x20 if down else 0,
                    stamp, 0, None, "", "", False, ALT)

    f = Fake(mode="toggle", modifier_only=True)
    g = f.gate()
    hk = HotkeyListener(g.press, "alt_l", g.release, g.chord)
    down = option(1.0, True)
    hk._handle_event(down)
    hk._handle_event(Ev(1, 0))
    hk._handle_local_event(down)
    hk._handle_event(option(1.3, False))
    assert f.calls == []
    assert "hotkey_missed_release" not in _isolated_audio_log.getvalue()

    hk._handle_event(option(2.0, True))
    hk._handle_event(Ev(1, 0))
    hk._handle_event(option(3.0, True))
    hk._handle_event(option(3.1, False))
    assert f.calls == ["start"]
    assert _isolated_audio_log.getvalue().count("hotkey_missed_release") == 1


def test_recovery_does_not_turn_shift_option_into_a_tap(qapp):
    f = Fake(mode="toggle", modifier_only=True)
    g = f.gate()
    hk = HotkeyListener(g.press, "alt_l", g.release, g.chord)
    hk._handle_event(Ev(12, ALT, F_ALT))
    hk._handle_event(Ev(12, SHIFT, F_SHIFT))
    hk._handle_event(Ev(12, ALT, F_ALT | F_SHIFT))
    hk._handle_event(Ev(12, ALT, F_SHIFT))
    hk._handle_event(Ev(12, SHIFT))
    assert f.calls == []
    hk._handle_event(Ev(12, ALT, F_ALT))
    hk._handle_event(Ev(12, ALT))
    assert f.calls == ["start"]
