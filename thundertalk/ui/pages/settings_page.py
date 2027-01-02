"""Settings — hotkey, audio, transcription, general. One scrolling page.

Every row goes through FormCard, so a live language switch re-labels the
whole page (it used to leave most rows stale until restart).
"""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QRectF, Qt, Signal, QTimer
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from thundertalk.core.i18n import bus as i18n_bus, set_language, t
from thundertalk.ui import theme
from thundertalk.ui.keys import display_combo, split_combo
from thundertalk.ui.widgets import FormCard, IconButton, KeyCaps, PageHeader, SegmentedControl, column_scroll

if TYPE_CHECKING:
    from thundertalk.core.settings import Settings


# ── Hotkey capture ──────────────────────────────────────────────────────

_MAC_NATIVE_VK: dict[int, str] = {
    114: "insert", 0x37: "cmd_l", 0x36: "cmd_r",
    0x3A: "alt_l", 0x3D: "alt_r",
    0x38: "shift_l", 0x3C: "shift_r",
    0x3B: "ctrl_l", 0x3E: "ctrl_r",
}

_MODIFIER_NAMES = {
    "cmd", "cmd_l", "cmd_r", "alt", "alt_l", "alt_r",
    "ctrl", "ctrl_l", "ctrl_r", "shift", "shift_l", "shift_r",
}

# Keys that are safe to bind on their own (they don't type a character).
_STANDALONE_OK = {
    "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12",
    "caps_lock", "home", "end", "page_up", "page_down",
}


def _is_modifier(key_name: str) -> bool:
    return key_name.lower().strip() in _MODIFIER_NAMES


def combo_is_safe(combo: str) -> bool:
    """A global hotkey must not fire while typing: it needs a modifier, or be
    a modifier / function key by itself. A bare letter would start a
    recording on every keystroke."""
    parts = [p.lower() for p in split_combo(combo)]
    if not parts:
        return False
    if any(_is_modifier(p) for p in parts):
        return True
    return len(parts) == 1 and parts[0] in _STANDALONE_OK


def _qt_key_to_name(ev: QKeyEvent) -> str:
    from PySide6.QtCore import Qt as QtKey

    if platform.system() == "Darwin":
        native_vk = ev.nativeVirtualKey()
        if native_vk in _MAC_NATIVE_VK:
            return _MAC_NATIVE_VK[native_vk]

    special: dict[int, str] = {
        QtKey.Key.Key_F1: "f1", QtKey.Key.Key_F2: "f2", QtKey.Key.Key_F3: "f3",
        QtKey.Key.Key_F4: "f4", QtKey.Key.Key_F5: "f5", QtKey.Key.Key_F6: "f6",
        QtKey.Key.Key_F7: "f7", QtKey.Key.Key_F8: "f8", QtKey.Key.Key_F9: "f9",
        QtKey.Key.Key_F10: "f10", QtKey.Key.Key_F11: "f11", QtKey.Key.Key_F12: "f12",
        QtKey.Key.Key_Insert: "insert", QtKey.Key.Key_Help: "insert",
        QtKey.Key.Key_Space: "space",
        QtKey.Key.Key_Escape: "esc",
        QtKey.Key.Key_CapsLock: "caps_lock",
        QtKey.Key.Key_Tab: "tab",
        QtKey.Key.Key_Backspace: "backspace",
        QtKey.Key.Key_Delete: "delete",
        QtKey.Key.Key_Home: "home",
        QtKey.Key.Key_End: "end",
        QtKey.Key.Key_PageUp: "page_up",
        QtKey.Key.Key_PageDown: "page_down",
        QtKey.Key.Key_Right: "right",
        QtKey.Key.Key_Left: "left",
        QtKey.Key.Key_Up: "up",
        QtKey.Key.Key_Down: "down",
        QtKey.Key.Key_Shift: "shift_l",
        QtKey.Key.Key_Control: "cmd_l",
        QtKey.Key.Key_Meta: "ctrl_l",
        QtKey.Key.Key_Alt: "alt_l",
    }
    k = ev.key()
    if k in special:
        return special[k]
    # Option and Control can change event.text() into a symbol or control code.
    if Qt.Key.Key_A <= k <= Qt.Key.Key_Z or Qt.Key.Key_0 <= k <= Qt.Key.Key_9:
        return chr(k).lower()
    text = ev.text()
    if text and text.isprintable() and len(text) == 1:
        return text.lower()
    return ""


class HotkeyCapture(QWidget):
    """Click, then press a combo. Shows the current hotkey as key caps and
    live-echoes held modifiers while capturing. Esc cancels; unsafe combos
    (a bare letter) are rejected with an explanation."""

    key_captured = Signal(str)
    capture_started = Signal()
    capture_ended = Signal()

    def __init__(self, current: str, *, compact=False) -> None:
        super().__init__()
        self._capturing = False
        self._combo_str = current
        self.validate = lambda combo: ""
        self._held_modifiers: list[str] = []
        self._modifier_timer_id: int | None = None
        self._error = ""
        self._hover = False
        self.setFixedHeight(64 if compact else 112)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

        ly = QVBoxLayout(self)
        ly.setContentsMargins(*((10, 4, 10, 4) if compact else (0, 16, 0, 12)))
        ly.setSpacing(3 if compact else 8)
        ly.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self._caps = KeyCaps(current, height=26 if compact else 40, accent=False)
        ly.addWidget(self._caps, alignment=Qt.AlignmentFlag.AlignHCenter)
        self._hint = QLabel(t("settings.hotkey.click_to_change" if current else "shortcut.set"))
        self._hint.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self._hint.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: 12px; background: transparent;")
        ly.addWidget(self._hint)
        self._error_timer = QTimer(self)
        self._error_timer.setSingleShot(True)
        self._error_timer.timeout.connect(self._clear_error)

    # ── state ──
    def combo(self) -> str:
        return self._combo_str

    def retranslate(self) -> None:
        self._sync_labels()

    def _sync_labels(self) -> None:
        if self._error:
            self._hint.setText(self._error)
            self._hint.setStyleSheet(f"color: {theme.WARNING}; font-size: 12px; background: transparent;")
        elif self._capturing:
            self._hint.setText(t("settings.hotkey.press_keys") + "   ·   Esc")
            self._hint.setStyleSheet(f"color: {theme.ACCENT_ORANGE}; font-size: 12px; font-weight: 600; background: transparent;")
        else:
            self._hint.setText(t("settings.hotkey.click_to_change" if self._combo_str else "shortcut.set"))
            self._hint.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: 12px; background: transparent;")

    def _clear_error(self) -> None:
        self._error = ""
        self._sync_labels()

    def _show_caps(self) -> None:
        if self._capturing:
            if self._held_modifiers:
                self._caps.set_combo("+".join(self._held_modifiers))
                self._caps.show()
            else:
                self._caps.hide()
        else:
            self._caps.set_combo(self._combo_str)
            self._caps.show()

    # ── interaction ──
    def mousePressEvent(self, ev) -> None:
        if self._capturing:
            return
        self._capturing = True
        self._error = ""
        self._held_modifiers.clear()
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.grabKeyboard()
        self.capture_started.emit()
        self._show_caps()
        self._sync_labels()
        self.update()

    def _stop_capture(self) -> None:
        self._capturing = False
        self._held_modifiers.clear()
        if self._modifier_timer_id is not None:
            self.killTimer(self._modifier_timer_id)
            self._modifier_timer_id = None
        self.releaseKeyboard()
        self._show_caps()
        self._sync_labels()
        self.capture_ended.emit()
        self.update()

    def keyPressEvent(self, ev: QKeyEvent) -> None:
        if not self._capturing:
            return super().keyPressEvent(ev)
        if ev.key() == Qt.Key.Key_Escape:
            self._stop_capture()               # Esc cancels — it used to bind Esc as the hotkey
            return

        key_name = _qt_key_to_name(ev)
        if not key_name:
            return
        if self._modifier_timer_id is not None:
            self.killTimer(self._modifier_timer_id)
            self._modifier_timer_id = None

        if _is_modifier(key_name):
            if key_name not in self._held_modifiers:
                self._held_modifiers.append(key_name)
            self._show_caps()
            self._modifier_timer_id = self.startTimer(1500)
            self.update()
            return
        self._finalize("+".join(self._held_modifiers + [key_name]))

    def timerEvent(self, ev) -> None:
        if ev.timerId() == self._modifier_timer_id:
            self.killTimer(self._modifier_timer_id)
            self._modifier_timer_id = None
            if self._held_modifiers:
                self._finalize("+".join(self._held_modifiers))

    def _finalize(self, combo: str) -> None:
        self._error = self.validate(combo) if combo_is_safe(combo) else t("settings.hotkey.needs_modifier")
        if self._error:
            self._error_timer.start(4000)
            self._held_modifiers.clear()
            self._stop_capture()
            return
        self._combo_str = combo
        self._stop_capture()
        self.key_captured.emit(combo)

    def focusOutEvent(self, ev) -> None:
        if self._capturing:
            self._stop_capture()
        super().focusOutEvent(ev)

    def enterEvent(self, ev) -> None:
        self._hover = True
        self.update()
        super().enterEvent(ev)

    def leaveEvent(self, ev) -> None:
        self._hover = False
        self.update()
        super().leaveEvent(ev)

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 8, 8)
        if self._capturing:
            p.fillPath(path, theme.qcolor(theme.ACCENT_ORANGE, 12 / 255))
            pen = QPen(QColor(theme.ACCENT_ORANGE), 1.4)
            pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
        else:
            p.fillPath(path, theme.wash(10 if self._hover else 5))
            p.setPen(QPen(theme._BORDER_STRONG_C if self._hover else theme._BORDER_DEFAULT_C, 1))
        p.drawPath(path)
        p.end()


# ── SettingsPage ────────────────────────────────────────────────────────

HOLD_DELAY_MIN_MS, HOLD_DELAY_MAX_MS = 50, 3000


class SettingsPage(QWidget):
    hotkey_changed = Signal(str)
    return_changed = Signal(bool)
    settings_changed = Signal()
    capture_started = Signal()
    capture_ended = Signal()
    run_setup_requested = Signal()
    _voice_status = Signal(str)          # from the voiceprint thread

    def __init__(self, settings: "Settings") -> None:
        super().__init__()
        self._settings = settings
        self.dictating = lambda: False       # main_window sets it: a sample waits for a dictation
        self._cards: list[FormCard] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        scroll, self._col = column_scroll(spacing=14)
        root.addWidget(scroll)

        self._header = PageHeader(t("settings.title"), t("settings.subtitle"))
        self._col.addWidget(self._header)
        self._tabs = SegmentedControl(self._tab_labels(), "dictation")
        self._tabs.changed.connect(self.show_tab)
        self._col.addWidget(self._tabs, alignment=Qt.AlignmentFlag.AlignLeft)
        self._scroll = scroll
        self._tab_cards: dict[str, list] = {k: [] for k in self._tab_keys}

        self._tab = "dictation"
        self._build_hotkey()
        self._build_transcription()
        self._tab = "voice"
        self._build_voice()
        self._build_audio()
        self._tab = "general"
        self._build_general()
        self.show_tab("dictation")
        self._col.addStretch()

        i18n_bus.language_changed.connect(self.retranslate)

        # Live mic dropdown: react to hot-plug, BT pairing, and BT profile
        # transitions surfaced by DeviceWatcher.
        from thundertalk.core.device_watcher import get_watcher
        get_watcher().devices_changed.connect(self._apply_device_names)

    # ── tabs ──
    _tab_keys = ("dictation", "voice", "general")

    def _tab_labels(self) -> list[tuple[str, str]]:
        return [(k, t(f"settings.tab.{k}")) for k in self._tab_keys]

    def show_tab(self, key: str) -> None:
        self._tabs.set_current(key)
        for k, cards in self._tab_cards.items():
            for c in cards:
                c.setVisible(k == key)
        self._scroll.verticalScrollBar().setValue(0)

    def _card(self, title_key: str | None = None, badge: QWidget | None = None) -> FormCard:
        card = FormCard(title_key, badge)
        self._cards.append(card)
        self._tab_cards[self._tab].append(card)
        self._col.addWidget(card)
        return card

    @staticmethod
    def _combo(width: int) -> QComboBox:
        c = QComboBox()
        c.setFixedWidth(width)
        c.setFixedHeight(38)
        theme.style_combo(c)
        return c

    # ── Hotkey ──
    def _build_hotkey(self) -> None:
        card = self._card("settings.section.activation_hotkey")
        self._hotkey_capture = HotkeyCapture(self._settings.hotkey)
        self._hotkey_capture.key_captured.connect(self._on_hotkey_changed)
        self._hotkey_capture.capture_started.connect(self.capture_started.emit)
        self._hotkey_capture.capture_ended.connect(self.capture_ended.emit)
        card.add_widget(self._hotkey_capture)

        self._mode_combo = self._combo(170)
        self._mode_combo.addItem(t("settings.mode.toggle_click"), "toggle")
        self._mode_combo.addItem(t("settings.mode.hold_record"), "hold")
        self._mode_combo.setCurrentIndex(1 if self._settings.get("press_mode") == "hold" else 0)
        self._mode_combo.currentIndexChanged.connect(
            lambda i: self._set_mode(self._mode_combo.itemData(i) or "toggle"))
        card.add_row("settings.section.activation_mode", "settings.section.activation_mode_desc",
                     self._mode_combo, sep=True)

        # Hold to Record: how long the key must be held before recording starts,
        # so a quick tap of a modifier hotkey (⌃) never starts a take (#11).
        # Presets plus "Custom…", which reveals a field to type any value.
        from PySide6.QtWidgets import QAbstractSpinBox, QDoubleSpinBox
        self._hold_delay_combo = self._combo(130)
        for ms in (200, 300, 500, 800):
            self._hold_delay_combo.addItem(t("settings.hold_delay.value").format(s=ms / 1000), ms)
        self._hold_delay_combo.addItem(t("settings.hold_delay.custom"), -1)
        spin = QDoubleSpinBox()
        spin.setRange(HOLD_DELAY_MIN_MS / 1000, HOLD_DELAY_MAX_MS / 1000)
        spin.setDecimals(2)
        spin.setSingleStep(0.05)
        spin.setSuffix(t("settings.hold_delay.unit"))
        spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        spin.setKeyboardTracking(False)          # save on Enter / focus out, not per keystroke
        spin.setFixedSize(84, 38)
        spin.setStyleSheet(theme.INPUT_QSS.replace("QLineEdit", "QDoubleSpinBox"))
        self._hold_delay_spin = spin
        current = int(self._settings.get("hold_delay_ms") or 300)
        spin.setValue(current / 1000)
        idx = self._hold_delay_combo.findData(current)
        self._hold_delay_combo.setCurrentIndex(idx if idx >= 0 else self._hold_delay_combo.count() - 1)
        spin.setVisible(idx < 0)

        def preset(i: int) -> None:
            ms = int(self._hold_delay_combo.itemData(i))
            custom = ms < 0
            spin.setVisible(custom)
            if custom:
                spin.setFocus()
                spin.selectAll()
                ms = int(round(spin.value() * 1000))
            else:
                spin.setValue(ms / 1000)
            self._settings.set("hold_delay_ms", ms)

        self._hold_delay_combo.currentIndexChanged.connect(preset)
        spin.valueChanged.connect(lambda v: self._settings.set("hold_delay_ms", int(round(v * 1000))))
        ctl = QWidget()
        ctl.setStyleSheet("background: transparent;")
        ly = QHBoxLayout(ctl)
        ly.setContentsMargins(0, 0, 0, 0)
        ly.setSpacing(8)
        ly.addWidget(spin)
        ly.addWidget(self._hold_delay_combo)
        card.add_row("settings.hold_delay", "settings.hold_delay_desc", ctl)
        name, desc, _, _ = card._rows[-1]
        self._hold_delay_row = [w for w in (name, desc, ctl) if w is not None]
        self._show_hold_delay(self._settings.get("press_mode") == "hold")

        if platform.system() != "Darwin":
            return
        from thundertalk.core.hotkey import paste_shortcut
        self.register_paste_key = None
        alternate = self._settings.get("paste_last_hotkey") or ""
        self._paste_capture = HotkeyCapture(alternate, compact=True)
        self._paste_capture.setMinimumWidth(162)
        self._paste_capture.capture_started.connect(self.capture_started.emit)
        self._paste_capture.capture_ended.connect(self.capture_ended.emit)
        self._paste_capture.key_captured.connect(self._set_paste_key)
        self._paste_capture.validate = lambda key: (
            "" if paste_shortcut(key, self._settings.hotkey) else t("shortcut.invalid"))
        self._hotkey_capture.validate = lambda key: (
            t("shortcut.conflict") if self._paste_capture.combo()
            and not paste_shortcut(self._paste_capture.combo(), key) else "")
        self._clear_paste = IconButton("x", 28, t("shortcut.clear"))
        self._clear_paste.clicked.connect(lambda: self._set_paste_key(""))
        self._clear_paste.setVisible(bool(alternate))
        ctl = QWidget()
        row = QHBoxLayout(ctl)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self._paste_capture)
        row.addWidget(self._clear_paste)
        card.add_row("shortcut.paste", "shortcut.paste.desc", ctl, sep=True, help_key="shortcut.paste.help")

        self._clipboard_toggle = theme.ToggleSwitch(self._settings.get("save_to_clipboard"))
        self._clipboard_toggle.toggled_signal.connect(self._set_clipboard)
        card.add_row("settings.clipboard.label", "settings.clipboard.desc", self._clipboard_toggle, sep=True)
        self._clipboard_hint = card._rows[-1][1]
        self._describe_clipboard()

        self._return_toggle = theme.ToggleSwitch(self._settings.get("return_to_send") is True)
        self._return_toggle.toggled_signal.connect(self._set_return)
        card.add_row("shortcut.return", "shortcut.return.desc", self._return_toggle, sep=True,
                     help_key="shortcut.return.help")

    def _set_paste_key(self, key: str) -> None:
        previous = self._settings.get("paste_last_hotkey") or ""
        if self.register_paste_key and not self.register_paste_key(key):
            self.register_paste_key(previous)
            self._paste_capture._combo_str = previous
            self._paste_capture._show_caps()
            self._paste_capture._error = t("shortcut.unavailable")
            self._paste_capture._sync_labels()
            self._paste_capture._error_timer.start(4000)
            return
        self._paste_capture._combo_str = key
        self._paste_capture._show_caps()
        self._paste_capture._clear_error()
        self._clear_paste.setVisible(bool(key))
        self._settings.set("paste_last_hotkey", key)
        self._clipboard_toggle.setChecked(self._settings.get("save_to_clipboard"))
        self._describe_clipboard()

    def _set_clipboard(self, enabled: bool) -> None:
        self._settings.set("save_to_clipboard", bool(enabled))
        self._describe_clipboard()

    def _describe_clipboard(self) -> None:
        combo = self._paste_capture.combo()
        if self._clipboard_toggle.isChecked():
            key = "shortcut.clipboard.both" if combo else "shortcut.clipboard.saved"
        else:
            key = "shortcut.clipboard.separate" if combo else "shortcut.clipboard.original"
        desc = t(key).format(key=display_combo(combo))
        self._clipboard_hint.setText(desc)
        self._clipboard_hint.setToolTip(desc)

    def _set_return(self, enabled: bool) -> None:
        self._settings.set("return_to_send", bool(enabled))
        self.return_changed.emit(bool(enabled))

    def _on_hotkey_changed(self, key_name: str) -> None:
        self._settings.set("hotkey", key_name)
        self.hotkey_changed.emit(key_name)

    def _set_mode(self, mode: str) -> None:
        self._settings.set("press_mode", mode)
        self._show_hold_delay(mode == "hold")
        self.settings_changed.emit()

    def _show_hold_delay(self, visible: bool) -> None:
        for w in getattr(self, "_hold_delay_row", []):
            w.setVisible(visible)

    # ── Only my voice ──
    def _build_voice(self) -> None:
        card2 = self._card(None)
        # Only my voice: other people's speech is silenced before recognition
        self._voice_toggle = theme.ToggleSwitch(self._settings.get("my_voice_only") is True)
        self._voice_toggle.toggled_signal.connect(self._on_my_voice)
        card2.add_row("settings.my_voice.label", "settings.my_voice.desc", self._voice_toggle)
        vbox = QVBoxLayout()                 # the line first, what you can do about it below
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(8)
        vrow = QHBoxLayout()
        vrow.setContentsMargins(0, 0, 0, 0)
        vrow.setSpacing(8)
        self._voice_state = QLabel("")
        self._voice_state.setWordWrap(True)
        self._voice_state.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: 12px; background: transparent;")
        vbox.addWidget(self._voice_state)
        vbox.addLayout(vrow)
        self._voice_rebuild = theme.make_button(t("settings.my_voice.rebuild"), "ghost", height=28, font_px=12)
        self._voice_rebuild.clicked.connect(lambda: self._build_voiceprint(force=True))
        self._voice_delete = theme.make_button(t("settings.my_voice.delete"), "ghost", height=28, font_px=12)
        self._voice_delete.clicked.connect(self._delete_voiceprint)
        self._voice_record = theme.make_button(t("settings.my_voice.record"), "secondary", height=28, font_px=12)
        self._voice_record.clicked.connect(self._record_voice)
        vrow.addWidget(self._voice_record)
        vrow.addWidget(self._voice_rebuild)
        vrow.addWidget(self._voice_delete)
        vrow.addStretch(1)
        card2.add_layout(vbox)
        self._voice_status.connect(self._show_voice_state)
        self._show_voice_state("")

    # ── Audio ──
    def _build_audio(self) -> None:
        card = self._card("settings.mic.label")

        mic_ctl = QWidget()
        mic_ctl.setStyleSheet("background: transparent;")
        h = QHBoxLayout(mic_ctl)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)
        self._mic_combo = self._combo(250)
        self._mic_combo.addItem(t("settings.mic.auto"))
        self._refresh_mic_list()
        self._mic_combo.currentIndexChanged.connect(self._on_mic_changed)
        h.addWidget(self._mic_combo)
        rescan = IconButton("refresh", 34, t("settings.mic.rescan"))
        rescan.clicked.connect(lambda: self._refresh_mic_list(force_rescan=True))
        h.addWidget(rescan)
        card.add_row("settings.mic.from", "settings.mic.desc", mic_ctl)

        from thundertalk.core import system_audio

        combo = self._volume_combo = self._combo(160)
        for percent in system_audio.RECORDING_VOLUMES:
            combo.addItem(f"{percent}%", percent)
        self._translate_volume_options()
        combo.setCurrentIndex(combo.findData(system_audio.recording_volume(self._settings)))
        combo.currentIndexChanged.connect(
            lambda i: self._settings.set("recording_volume_percent", combo.itemData(i)))
        card.add_row("settings.recording_volume.label", "settings.recording_volume.desc", combo, sep=True)
        self._recordings_toggle = theme.ToggleSwitch(self._settings.get("keep_recent_recordings"))
        self._recordings_toggle.toggled_signal.connect(
            lambda v: self._settings.set("keep_recent_recordings", v))
        card.add_row("settings.keep_recent_recordings.label",
                     "settings.keep_recent_recordings.desc", self._recordings_toggle, sep=True)

    def _translate_volume_options(self) -> None:
        combo = self._volume_combo
        combo.setItemText(0, t("settings.recording_volume.mute"))
        combo.setItemText(combo.count() - 1, t("settings.recording_volume.unchanged"))

    def _refresh_mic_list(self, *, force_rescan: bool = False) -> None:
        """Rebuild the mic dropdown from AudioRecorder's executor-backed
        device list. ``force_rescan=True`` triggers a Pa_Terminate+Initialize
        cycle on the audio worker thread (with watchdog)."""
        from thundertalk.core.audio import AudioRecorder
        names = (AudioRecorder.refresh_devices() if force_rescan
                 else AudioRecorder.list_devices())
        self._apply_device_names(names)

    def _apply_device_names(self, names: list[str]) -> None:
        """Repopulate the mic combo from a pre-fetched list (must NOT call
        back into AudioRecorder — the watcher already paid that cost)."""
        self._mic_combo.blockSignals(True)
        while self._mic_combo.count() > 1:
            self._mic_combo.removeItem(1)
        for name in names:
            self._mic_combo.addItem(name)
        self._auto_mic = self._auto_mic_name(names)
        self._mic_combo.setItemText(0, self._auto_label())
        current = self._settings.microphone
        if current != "auto":
            idx = self._mic_combo.findText(current)
            if idx >= 0:
                self._mic_combo.setCurrentIndex(idx)
        self._mic_combo.blockSignals(False)

    @staticmethod
    def _auto_mic_name(names: list[str]) -> str:
        """The mic Auto would record from right now (CoreAudio read on the
        audio thread, so a wedged HAL can't freeze Settings)."""
        try:
            from thundertalk.core.audio_executor import get_executor
            from thundertalk.core.input_devices import auto_choice
            choice = get_executor().call(lambda: auto_choice(names), timeout=2.0)
            return choice.name or choice.default or ""
        except Exception:
            return ""

    def _auto_label(self) -> str:
        mic = getattr(self, "_auto_mic", "")
        return t("settings.mic.auto_now").format(mic=mic) if mic else t("settings.mic.auto")

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._refresh_mic_list()

    def _on_mic_changed(self, idx: int) -> None:
        self._settings.set("microphone", "auto" if idx == 0 else self._mic_combo.currentText())

    # ── Transcription ──
    def _build_transcription(self) -> None:
        card = self._card("settings.section.words")
        self._lang_combo = self._combo(190)
        self._lang_codes = ["auto", "en", "zh", "ja", "ko", "es", "fr", "de", "ar", "hi", "it", "pt", "ru", "nl", "tr"]
        for code in self._lang_codes:
            self._lang_combo.addItem(t(f"settings.recog.{code}"), code)
        cur = self._settings.transcription_language
        if cur in self._lang_codes:
            self._lang_combo.setCurrentIndex(self._lang_codes.index(cur))
        self._lang_combo.currentIndexChanged.connect(self._on_lang_changed)
        card.add_row("settings.recog.label", "settings.recog.desc", self._lang_combo)

        card2 = self._card("settings.section.bar")
        self._live_toggle = theme.ToggleSwitch(self._settings.get("live_preview"))
        self._live_toggle.toggled_signal.connect(lambda v: self._settings.set("live_preview", v))
        card2.add_row("settings.live_preview.label", "settings.live_preview.desc", self._live_toggle)
        self._fast_toggle = theme.ToggleSwitch(self._settings.get("fast_finish") is True)
        self._fast_toggle.toggled_signal.connect(lambda v: self._settings.set("fast_finish", bool(v)))
        card.add_row("settings.fast_finish.label", "settings.fast_finish.desc", self._fast_toggle, sep=True)

        # Where the dictation bar appears (#14)
        self._bar_combo = self._combo(150)
        self._bar_combo.addItem(t("settings.bar.top"), "top")
        self._bar_combo.addItem(t("settings.bar.bottom"), "bottom")
        self._bar_combo.addItem(t("settings.bar.custom"), "custom")
        self.sync_bar_position()
        self._bar_combo.currentIndexChanged.connect(
            lambda i: self._settings.set("overlay_position", self._bar_combo.itemData(i)))
        card2.add_row("settings.bar.label", "settings.bar.desc", self._bar_combo, sep=True)
        self._follow_toggle = theme.ToggleSwitch(self._settings.get("overlay_follow_display") is not False)
        self._follow_toggle.toggled_signal.connect(lambda v: self._settings.set("overlay_follow_display", bool(v)))
        card2.add_row("settings.bar_follow.label", "settings.bar_follow.desc", self._follow_toggle, sep=True)

        self._tidy_toggle = theme.ToggleSwitch(self._settings.get("tidy_dictation") is not False)
        self._tidy_toggle.toggled_signal.connect(lambda v: self._settings.set("tidy_dictation", v))
        card.add_row("settings.tidy.label", "settings.tidy.desc", self._tidy_toggle, sep=True)
        if platform.system() != "Darwin":
            clipboard = theme.ToggleSwitch(self._settings.get("save_to_clipboard"))
            clipboard.toggled_signal.connect(lambda v: self._settings.set("save_to_clipboard", v))
            card.add_row("settings.clipboard.label", "settings.clipboard.desc", clipboard, sep=True)

    def _on_lang_changed(self, idx: int) -> None:
        code = self._lang_combo.itemData(idx)
        if code:
            self._settings.set("transcription_language", code)
            self.settings_changed.emit()

    # ── General ──
    def _build_general(self) -> None:
        card = self._card("settings.section.app")
        self._ui_lang_combo = self._combo(170)
        self._ui_lang_combo.addItem("English", "en")
        self._ui_lang_combo.addItem("中文", "zh")
        cur_lang = self._settings.get("language") or "en"
        self._ui_lang_combo.setCurrentIndex(1 if cur_lang == "zh" else 0)
        self._ui_lang_combo.currentIndexChanged.connect(self._on_ui_lang_changed)
        card.add_row("settings.language", "settings.language_desc", self._ui_lang_combo)

        self._look = SegmentedControl(self._look_labels(), self._settings.get("appearance"))
        self._look.changed.connect(self._on_look_changed)
        card.add_row("settings.theme", "settings.theme_desc", self._look, sep=True)

        card2 = card
        t1 = theme.ToggleSwitch(self._settings.get("launch_at_startup"))

        def _on_launch_toggled(v: bool) -> None:
            self._settings.set("launch_at_startup", v)
            from thundertalk.core import autostart
            ok, err = autostart.set_enabled(v)
            if not ok:
                print(f"[Settings] autostart.set_enabled({v}) failed: {err}")

        t1.toggled_signal.connect(_on_launch_toggled)
        card2.add_row("settings.startup.launch.label", "settings.startup.launch.desc", t1, sep=True)
        t2 = theme.ToggleSwitch(self._settings.get("silent_launch"))
        t2.toggled_signal.connect(lambda v: self._settings.set("silent_launch", v))
        card2.add_row("settings.startup.silent.label", "settings.startup.silent.desc", t2, sep=True)

        self._close_combo = self._combo(230)
        for key in ("menu_bar", "dock", "quit"):
            self._close_combo.addItem(t(f"settings.close.{key}"), key)
        self._close_combo.setCurrentIndex(max(0, self._close_combo.findData(self._settings.get("close_action"))))
        self._close_combo.currentIndexChanged.connect(
            lambda i: self._settings.set("close_action", self._close_combo.itemData(i) or "menu_bar"))
        card2.add_row("settings.close.label", "settings.close.desc", self._close_combo, sep=True)

        perf = self._card("settings.section.upkeep")
        self._mem_combo = self._combo(230)
        self._mem_combo.addItem(t("settings.memory.high"), "high")
        self._mem_combo.addItem(t("settings.memory.low"), "low")
        cur_mem = self._settings.memory_mode
        for i in range(self._mem_combo.count()):
            if self._mem_combo.itemData(i) == cur_mem:
                self._mem_combo.setCurrentIndex(i)
                break
        self._mem_combo.currentIndexChanged.connect(self._on_memory_mode_changed)
        perf.add_row("settings.memory.label", "settings.memory.desc", self._mem_combo)
        self._mem_restart_hint = QLabel(t("settings.memory.restart_hint"))
        self._mem_restart_hint.setStyleSheet(
            f"color: {theme.WARNING}; font-size: 12px; background: transparent;")
        self._mem_restart_hint.setWordWrap(True)
        self._mem_restart_hint.hide()
        perf.add_widget(self._mem_restart_hint)

        logs = perf
        lt = theme.ToggleSwitch(self._settings.get("log_enabled"))
        lt.toggled_signal.connect(lambda v: self._settings.set("log_enabled", v))
        logs.add_row("settings.logs.enable.label", "settings.logs.enable.desc", lt, sep=True)
        self._open_btn = theme.make_button(t("settings.logs.open"), "secondary", 34, font_px=12)
        self._open_btn.setMinimumWidth(120)
        self._open_btn.clicked.connect(self._open_log_dir)
        logs.add_row("settings.logs.dir", "", self._open_btn, sep=True)

        self._diag_btn = theme.make_button(t("settings.diag.go"), "secondary", 34, font_px=12)
        self._diag_btn.setMinimumWidth(120)
        self._diag_btn.clicked.connect(self._export_diagnostics)
        logs.add_row("settings.diag.label", "settings.diag.desc", self._diag_btn, sep=True)

        setup = perf
        self._setup_btn = theme.make_button(t("onb.rerun.go"), "secondary", 34, font_px=12)
        self._setup_btn.setMinimumWidth(120)
        self._setup_btn.clicked.connect(self.run_setup_requested)
        setup.add_row("onb.rerun", "onb.rerun.desc", self._setup_btn, sep=True)

    def _on_ui_lang_changed(self, idx: int) -> None:
        code = self._ui_lang_combo.itemData(idx)
        if code:
            self._settings.set("language", code)
            set_language(code)

    @staticmethod
    def _look_labels() -> list[tuple[str, str]]:
        return [(k, t(f"settings.theme_{k}")) for k in theme.APPEARANCES]

    def _on_look_changed(self, key: str) -> None:
        self._settings.set("appearance", key)
        theme.set_appearance(QApplication.instance(), key)

    # ── only my voice ────────────────────────────────────────────────────
    def _on_my_voice(self, on: bool) -> None:
        self._settings.set("my_voice_only", bool(on))
        if on:
            from thundertalk.core import my_voice, speaker_check, voice_extract
            if not speaker_check.available() or voice_extract.missing() \
                    or not my_voice.ready(my_voice.load_profile()):
                self._build_voiceprint(force=False)
                return
        self._show_voice_state("")

    def _build_voiceprint(self, force: bool) -> None:
        """A profile from the recordings ThunderTalk kept (no new recording
        needed); otherwise it builds up from the next dictations."""
        import threading
        from thundertalk.core import my_voice
        self._show_voice_state("building")

        def run() -> None:
            from thundertalk.core import speaker_check, voice_extract
            if not speaker_check.available() or voice_extract.missing():
                self._voice_status.emit("download")
                got = speaker_check.ensure()
                voice_extract.ensure()          # without it only separate turns are handled
                if not got:
                    self._voice_status.emit("download_failed")
                    return
                self._voice_status.emit("building")
            try:
                if not force and my_voice.ready(my_voice.load_profile()):
                    return                      # only a model was missing
                prof = my_voice.make_profile(my_voice.history_takes(), source="history")
                if prof is not None:
                    old = None if force else my_voice.load_profile()
                    if old is not None and old.prints:
                        prof.prints = (prof.prints + list(old.prints))[:my_voice.MAX_PRINTS]
                        prof.seconds += old.seconds
                    prof.save()
            except Exception as exc:
                print(f"[MyVoice] building the voiceprint failed ({type(exc).__name__})")
            finally:
                self._voice_status.emit("")
        threading.Thread(target=run, daemon=True, name="my-voice-build").start()

    def _record_voice(self) -> None:
        from thundertalk.ui.voice_sample import VoiceSampleDialog
        VoiceSampleDialog(self.window(), self._settings, self.dictating).exec()
        self.sync_my_voice()

    def sync_my_voice(self) -> None:
        """The switch and its line after setup or a new sample changed them."""
        self._voice_toggle.setChecked(self._settings.get("my_voice_only") is True)
        self._show_voice_state("")

    def _delete_voiceprint(self) -> None:
        from thundertalk.core import my_voice
        my_voice.delete_profile()
        self._show_voice_state("")

    def _show_voice_state(self, phase: str) -> None:
        from thundertalk.core import my_voice, speaker_check, voice_extract
        on = self._settings.get("my_voice_only") is True
        prof = my_voice.load_profile()
        busy = phase in ("building", "download")
        if phase == "download":
            text = t("settings.my_voice.download").format(
                mb=(0 if speaker_check.available() else speaker_check.SIZE_MB)
                + (voice_extract.SIZE_MB if voice_extract.missing() else 0))
        elif phase == "download_failed":
            text = t("settings.my_voice.download_failed")
        elif on and self._settings.get("moss_speaker_labels") is True \
                and "diarize" in str(self._settings.get("active_model_id") or ""):
            text = t("settings.my_voice.labels")
        elif phase == "building":
            text = t("settings.my_voice.building")
        elif my_voice.ready(prof):
            text = t("settings.my_voice.ready").format(s=int(round(prof.seconds)))
            if on and voice_extract.missing():
                text += "\n" + t("settings.my_voice.no_extract")
        elif prof is not None and prof.prints:
            text = t("settings.my_voice.learning").format(
                s=max(1, int(round(my_voice.MIN_ENROLL_S - prof.seconds))))
        else:
            text = t("settings.my_voice.none")
        self._voice_state.setText(text)
        self._voice_record.setVisible(not busy)
        self._voice_rebuild.setVisible(on and not busy)
        self._voice_delete.setVisible(prof is not None and not busy)

    def retranslate(self) -> None:
        from thundertalk.core import i18n
        self._ui_lang_combo.blockSignals(True)          # setup may have changed it
        self._ui_lang_combo.setCurrentIndex(self._ui_lang_combo.findData(i18n.LANG))
        self._ui_lang_combo.blockSignals(False)
        self._header.set_title(t("settings.title"))
        self._header.set_subtitle(t("settings.subtitle"))
        self._tabs.set_options(self._tab_labels())
        self._look.set_options(self._look_labels())
        for card in self._cards:
            card.retranslate()
        self._hotkey_capture.retranslate()
        if hasattr(self, "_paste_capture"):
            self._paste_capture.retranslate()
            self._clear_paste.setToolTip(t("shortcut.clear"))
            self._describe_clipboard()
        # Dropdown entries that carry translated text
        self._mode_combo.setItemText(0, t("settings.mode.toggle_click"))
        for i, code in enumerate(self._lang_codes):
            self._lang_combo.setItemText(i, t(f"settings.recog.{code}"))
        self._mem_combo.setItemText(0, t("settings.memory.high"))
        self._mem_combo.setItemText(1, t("settings.memory.low"))
        self._mem_restart_hint.setText(t("settings.memory.restart_hint"))
        self._open_btn.setText(t("settings.logs.open"))
        self._diag_btn.setText(t("settings.diag.go"))
        for i in range(self._close_combo.count()):
            self._close_combo.setItemText(i, t(f"settings.close.{self._close_combo.itemData(i)}"))
        self._setup_btn.setText(t("onb.rerun.go"))
        self._mic_combo.setItemText(0, self._auto_label())
        self._translate_volume_options()
        self._voice_record.setText(t("settings.my_voice.record"))
        self._voice_rebuild.setText(t("settings.my_voice.rebuild"))
        self._voice_delete.setText(t("settings.my_voice.delete"))
        self._show_voice_state("")
        self._bar_combo.setItemText(0, t("settings.bar.top"))
        self._bar_combo.setItemText(1, t("settings.bar.bottom"))
        self._bar_combo.setItemText(2, t("settings.bar.custom"))

    def sync_bar_position(self) -> None:
        """Show the saved bar position (it changes to "where I put it" when the bar is dragged)."""
        index = {"bottom": 1, "custom": 2}.get(self._settings.get("overlay_position"), 0)
        self._bar_combo.blockSignals(True)
        self._bar_combo.setCurrentIndex(index)
        self._bar_combo.blockSignals(False)

    def _on_memory_mode_changed(self, idx: int) -> None:
        mode = self._mem_combo.itemData(idx)
        if mode not in ("high", "low") or mode == self._settings.memory_mode:
            return
        self._settings.set("memory_mode", mode)
        # ASR is already loaded with the previous setting; the new value
        # only takes effect on the next model load.
        self._mem_restart_hint.show()

    def _export_diagnostics(self) -> None:
        from thundertalk.core import health
        try:
            path = health.export(self._settings)
        except OSError as exc:
            self._diag_btn.setText(t("settings.diag.failed"))
            health.event("export_failed", type=type(exc).__name__)
            return
        self._diag_btn.setText(t("settings.diag.done"))
        if platform.system() == "Darwin":
            subprocess.run(["open", "-R", str(path)], check=False)

    def _open_log_dir(self) -> None:
        log_dir = Path.home() / ".thundertalk"
        log_dir.mkdir(parents=True, exist_ok=True)
        if platform.system() == "Darwin":
            subprocess.run(["open", str(log_dir)], check=False)
        elif platform.system() == "Linux":
            subprocess.run(["xdg-open", str(log_dir)], check=False)
        elif platform.system() == "Windows":
            subprocess.run(["explorer", str(log_dir)], check=False)
