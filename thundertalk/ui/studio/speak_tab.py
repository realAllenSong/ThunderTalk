"""Studio ▸ Speak: pick a voice (built-in or your own), type text, get speech."""

from __future__ import annotations

import html
import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from thundertalk.core import audio_io, i18n, speech, tts, tts_guide
from thundertalk.core.i18n import t
from thundertalk.core.memory_policy import IDLE_SECONDS
from thundertalk.core.playback import Player
from thundertalk.core.system_audio import recording_volume
from thundertalk.core.tts_backends.previews import has_preview, load_preview
from thundertalk.core.voices import SavedVoice, VoiceLibrary
from thundertalk.ui import theme
from thundertalk.ui.model_facts import facts_text, language_tags
from thundertalk.ui.studio.clone_dialog import CloneDialog
from thundertalk.ui.studio.parts import PlayerBar, VoiceChip, fmt_seconds
from thundertalk.ui.studio.workers import BackendDownloadWorker, PreloadWorker, SynthWorker, friendly_error
from thundertalk.ui.widgets import FlowLayout, Rule, SegmentedControl, ThinProgress, quiet_scroll

EFFECTS = ("none", "cartoon", "monster", "robot", "telephone", "megaphone", "hall", "echo")
SPEEDS = [("0.75", 0.75), ("0.9", 0.9), ("1.0", 1.0), ("1.15", 1.15), ("1.3", 1.3), ("1.5", 1.5)]
IDLE_UNLOAD_MS = int(IDLE_SECONDS * 1000)
HIDDEN_UNLOAD_MS = IDLE_UNLOAD_MS
PRELOAD_DELAY_MS = 600                  # let a pick settle before loading the engine for it
AUTO_PRELOAD = True                     # the test suite turns this off unless a test exercises it
MY_PREFIX = "my:"
TONE_REF_S = 10.0                       # a recording shorter than this loses the voice under a tone


def _voice_tag(v, zh: bool) -> str:
    """Short second line for a voice chip: "中文 · 女声" / "Chinese · female"."""
    lang = {"chinese": ("中文", "Chinese"), "english": ("英文", "English")}.get(v.language, ("多语言", "Multilingual"))
    if v.id.startswith(("phonon:", "llada:")):    # Phonon is all English (the accent tells them apart); LLaDA is zh + en
        return v.blurb_zh if zh else v.blurb_en
    sex = {"f": ("女声", "female"), "m": ("男声", "male")}.get(v.gender, ("", ""))
    parts = [lang[0] if zh else lang[1], sex[0] if zh else sex[1]]
    if v.id.startswith("apple:"):
        parts.insert(0, t("studio.voices.system"))
    return " · ".join(p for p in parts if p)


def _fav_key(vid: str) -> str:
    """What a favourite is: a shared preset voice by its name across engines (``warm-female-zh``), any
    other voice by its full id (``kokoro:3``, ``apple:…``)."""
    from thundertalk.core.tts_backends.presets import load_presets
    if ":" not in vid:
        return vid
    engine, slug = vid.split(":", 1)
    if engine in ("voxcpm2", "indextts", "longcat") and slug in {p.slug for p in load_presets()}:
        return slug
    return vid


def default_voice() -> str:
    """The first voice to offer: Kokoro when it is already on disk (small and
    instant), otherwise VoxCPM2's warm voice in the UI language."""
    zh = i18n.LANG == "zh"
    if speech.backend("kokoro").is_ready() and not speech.backend("voxcpm2").is_ready():
        return "kokoro:3" if zh else "kokoro:0"
    return "voxcpm2:warm-female-zh" if zh else "voxcpm2:male-en"


def _muted(text: str = "", size: int = 12) -> QLabel:
    lb = QLabel(text)
    lb.setWordWrap(True)
    lb.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: {size}px; background: transparent;")
    return lb


def _caption(text: str) -> QLabel:
    lb = QLabel(text)
    lb.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; font-size: 13px; font-weight: 600; background: transparent;")
    return lb


def _pick_name(info) -> str:
    """The engine's name on the picker, where all of them share one row; the full names are on the Models page."""
    return {"longcat": "LongCat", "llada": "LLaDA"}.get(info.id, info.name)


class SpeakTab(QWidget):
    navigate = Signal(str)
    toast = Signal(str, str)

    def __init__(self, settings=None) -> None:
        super().__init__()
        self._settings = settings
        self._asr = None
        self._lib = VoiceLibrary()
        self._voice_id = self._pref("studio_voice", "") or default_voice()
        self._engine_id = speech.BACKEND_ORDER[0]
        self._chips: dict[str, VoiceChip] = {}
        self._synth: Optional[SynthWorker] = None
        self._dl: Optional[BackendDownloadWorker] = None
        self._pre: Optional[PreloadWorker] = None
        self._pre_again = False                     # target changed while a preload was running
        self._prep = ""                             # "" | "preparing" | "ready"
        self._blocked = False                       # Compose is running a music job
        self._result: Optional[tts.SynthResult] = None
        self._t0 = 0.0
        self._phase = ""
        self._preview = Player()                    # voice previews, separate from the result player
        self._preview_vid: Optional[str] = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(16)
        # One voice, or a multi-speaker dialogue (MOSS-TTSD) on Macs with the memory for it.
        self._dialogue = None
        self._mode = None
        from thundertalk.core import dialogue
        if dialogue.supported():
            from thundertalk.ui.studio.dialogue_panel import DialoguePanel
            mode = self._pref("speak_mode", "single") or "single"
            self._mode = SegmentedControl(self._mode_options(), mode if mode in ("single", "dialogue") else "single")
            self._mode.changed.connect(self._on_mode)
            mrow = QHBoxLayout()
            mrow.addWidget(self._mode)
            mrow.addStretch()
            outer.addLayout(mrow)
            self._dialogue = DialoguePanel(settings, others_busy=lambda: self._synth is not None)
            self._dialogue.toast.connect(self.toast)
        self._single = QWidget()
        root = QVBoxLayout(self._single)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(16)
        outer.addWidget(self._single)
        if self._dialogue is not None:
            outer.addWidget(self._dialogue)
        outer.addStretch()

        # ── voice engine (download) ───────────────────────────────────
        self._engine_card = theme.make_card()
        ely = QVBoxLayout(self._engine_card)
        ely.setContentsMargins(24, 20, 24, 20)
        ely.setSpacing(10)
        self._engine_title = QLabel()
        self._engine_title.setFont(theme.font_serif(16))
        self._engine_title.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; background: transparent;")
        ely.addWidget(self._engine_title)
        self._engine_body = _muted(size=13)
        ely.addWidget(self._engine_body)
        erow = QHBoxLayout()
        erow.setSpacing(10)
        self._dl_btn = theme.accent_button("", 38)
        self._dl_btn.clicked.connect(self._download)
        erow.addWidget(self._dl_btn)
        self._dl_cancel = theme.make_button(t("common.cancel"), "secondary", 38)
        self._dl_cancel.clicked.connect(self._cancel_download)
        self._dl_cancel.setVisible(False)
        erow.addWidget(self._dl_cancel)
        self._dl_status = _muted()
        erow.addWidget(self._dl_status, 1)
        ely.addLayout(erow)
        self._dl_bar = ThinProgress(4)
        self._dl_bar.setVisible(False)
        ely.addWidget(self._dl_bar)
        root.addWidget(self._engine_card)

        # ── voices ────────────────────────────────────────────────────
        vcard = theme.make_card()
        vly = QVBoxLayout(vcard)
        vly.setContentsMargins(24, 20, 24, 20)
        vly.setSpacing(12)
        self._cap_fav = _caption(t("studio.voices.favorites"))
        vly.addWidget(self._cap_fav)
        self._fav_host = QWidget()
        self._fav_flow = FlowLayout(self._fav_host, 10, 10)
        vly.addWidget(self._fav_host)
        self._fav_rule = Rule()
        vly.addWidget(self._fav_rule)
        self._fav_chips: dict[str, VoiceChip] = {}
        erow2 = QHBoxLayout()
        erow2.setSpacing(12)
        self._cap_engine = _caption(t("studio.engine.pick"))
        erow2.addWidget(self._cap_engine)
        self._engine_pick = SegmentedControl([(b.info.id, _pick_name(b.info)) for b in self._backends()],
                                             self._initial_engine())
        self._engine_pick.changed.connect(self._on_engine)
        erow2.addWidget(self._engine_pick)
        erow2.addStretch()
        vly.addLayout(erow2)
        self._engine_tag = _muted(size=12)
        vly.addWidget(self._engine_tag)
        self._engine_tags_host = QWidget()
        self._engine_tags_layout = QVBoxLayout(self._engine_tags_host)
        self._engine_tags_layout.setContentsMargins(0, 0, 0, 0)
        vly.addWidget(self._engine_tags_host)
        self._engine_guide = _muted(size=13)
        vly.addWidget(self._engine_guide)
        vly.addWidget(Rule())
        self._cap_builtin = _caption(t("studio.voices.builtin"))
        vly.addWidget(self._cap_builtin)
        self._builtin_host = QWidget()
        self._builtin_flow = FlowLayout(self._builtin_host, 10, 10)
        vly.addWidget(self._builtin_host)
        self._mine_rule = Rule()
        vly.addWidget(self._mine_rule)
        head = QHBoxLayout()
        self._cap_mine = _caption(t("studio.voices.mine"))
        head.addWidget(self._cap_mine)
        head.addStretch()
        # Batch actions: "Select" turns the chips into checkboxes.
        self._select_btn = theme.make_button(t("studio.voices.select"), "secondary", 28, font_px=12)
        self._select_btn.clicked.connect(lambda: self._set_pick_mode(True))
        head.addWidget(self._select_btn)
        self._all_btn = theme.make_button(t("studio.voices.select_all"), "secondary", 28, font_px=12)
        self._all_btn.clicked.connect(self._pick_all)
        head.addWidget(self._all_btn)
        self._del_sel_btn = theme.make_button("", "danger", 28, font_px=12)
        self._del_sel_btn.clicked.connect(self._delete_picked)
        head.addWidget(self._del_sel_btn)
        self._done_btn = theme.make_button(t("studio.voices.done"), "secondary", 28, font_px=12)
        self._done_btn.clicked.connect(lambda: self._set_pick_mode(False))
        head.addWidget(self._done_btn)
        self._picking = False
        self._add_chip: Optional[VoiceChip] = None
        vly.addLayout(head)
        self._mine_host = QWidget()
        self._mine_flow = FlowLayout(self._mine_host, 10, 10)
        vly.addWidget(self._mine_host)
        self._mine_hint = _muted(t("studio.voices.mine_hint"), 12)
        vly.addWidget(self._mine_hint)
        self._no_clone = _muted("", 12)
        vly.addWidget(self._no_clone)
        root.addWidget(vcard)

        # ── text ──────────────────────────────────────────────────────
        tcard = theme.make_card()
        tly = QVBoxLayout(tcard)
        tly.setContentsMargins(24, 20, 24, 20)
        tly.setSpacing(12)
        self._text = QPlainTextEdit()
        quiet_scroll(self._text)
        self._text.setPlaceholderText(t("studio.text.placeholder"))
        self._text.setMinimumHeight(150)
        self._text.setStyleSheet(
            f"QPlainTextEdit {{ background: {theme.BG_CARD}; color: {theme.TEXT_PRIMARY};"
            f" border: 1px solid {theme.BORDER_DEFAULT}; border-radius: {theme.RADIUS_CONTROL}px;"
            f" padding: 10px 12px; font-size: 14px; }}"
            f"QPlainTextEdit:focus {{ border: 1px solid {theme.INK}; }}")
        self._text.textChanged.connect(self._on_text)
        tly.addWidget(self._text)

        # How to say it: the tones this engine really follows, and a line of one's own where it takes one.
        self._tone = self._pref("studio_tone", "") or ""
        self._tone_host = QWidget()
        self._tone_flow = FlowLayout(self._tone_host, 6, 6)
        self._tone_group = QButtonGroup(self)
        tly.addWidget(self._tone_host)
        self._tone_text = QLineEdit(self._pref("studio_tone_text", "") or "")
        self._tone_text.setStyleSheet(theme.INPUT_QSS)
        self._tone_text.setMaxLength(200)
        self._tone_text.editingFinished.connect(
            lambda: self._save_pref("studio_tone_text", self._tone_text.text().strip()))
        tly.addWidget(self._tone_text)
        self._tone_short = _muted(t("studio.tone.short"), size=12)
        tly.addWidget(self._tone_short)

        # Each option is one piece with its label, and the pieces wrap in a narrow window.
        opts_host = QWidget()
        opts = FlowLayout(opts_host, 16, 8)

        def option(label: QLabel, box: QComboBox) -> None:
            pair = QWidget()
            row = QHBoxLayout(pair)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            row.addWidget(label)
            row.addWidget(box)
            opts.addWidget(pair)

        self._scene_lbl = _muted(t("studio.scene.label"))
        self._scene = QComboBox()
        theme.style_combo(self._scene)
        self._scene.setToolTip(t("studio.scene.tip"))
        self._scene.currentIndexChanged.connect(self._on_scene_changed)
        option(self._scene_lbl, self._scene)
        self._lang_lbl = _muted(t("studio.lang.label"))
        self._lang = QComboBox()
        theme.style_combo(self._lang)
        self._lang.setMinimumWidth(150)
        self._lang.currentIndexChanged.connect(self._on_lang_changed)
        option(self._lang_lbl, self._lang)
        self._speed_lbl = _muted(t("studio.speed.label"))
        self._speed = QComboBox()
        theme.style_combo(self._speed)
        for label, val in SPEEDS:
            self._speed.addItem(f"{label}×", val)
        saved_speed = float(self._pref("studio_speed", 1.0) or 1.0)
        self._speed.setCurrentIndex(next((i for i, (_l, v) in enumerate(SPEEDS) if abs(v - saved_speed) < 1e-6), 2))
        self._speed.currentIndexChanged.connect(self._on_speed_changed)
        option(self._speed_lbl, self._speed)
        self._effect_lbl = _muted(t("studio.effect.label"))
        self._effect = QComboBox()
        theme.style_combo(self._effect)
        self._effect.setToolTip(t("studio.effect.tip"))
        for key in EFFECTS:
            self._effect.addItem(t(f"studio.effect.{key}"), key)
        saved_fx = self._pref("studio_effect", "none") or "none"
        self._effect.setCurrentIndex(max(0, self._effect.findData(saved_fx)))
        self._effect.currentIndexChanged.connect(
            lambda _i: self._save_pref("studio_effect", self._effect.currentData() or "none"))
        option(self._effect_lbl, self._effect)
        self._polish = QCheckBox(t("studio.polish.label"))
        self._polish.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; font-size: 13px; background: transparent;")
        self._polish.setCursor(Qt.CursorShape.PointingHandCursor)
        self._polish.setChecked(bool(self._pref("studio_polish", False)))
        self._polish.toggled.connect(lambda on: self._save_pref("studio_polish", bool(on)))
        self._polish.setFixedHeight(34)
        opts.addWidget(self._polish)
        tly.addWidget(opts_host)

        act = QHBoxLayout()
        act.setSpacing(10)
        self._go = theme.accent_button(t("studio.speak.go"), 40)
        self._go.clicked.connect(self._generate)
        act.addWidget(self._go)
        self._cancel = theme.make_button(t("common.cancel"), "secondary", 40)
        self._cancel.clicked.connect(self._on_cancel)
        self._cancel.setVisible(False)
        act.addWidget(self._cancel)
        self._status = _muted()
        act.addWidget(self._status, 1)
        self._count = _muted(size=12)
        self._count.setWordWrap(False)
        act.addWidget(self._count)
        tly.addLayout(act)
        self._bar = ThinProgress(4)
        self._bar.setVisible(False)
        tly.addWidget(self._bar)
        root.addWidget(tcard)

        # ── result ────────────────────────────────────────────────────
        self._result_card = theme.make_card()
        rly = QVBoxLayout(self._result_card)
        rly.setContentsMargins(24, 20, 24, 18)
        rly.setSpacing(10)
        self._player = PlayerBar()
        self._player.save_requested.connect(self._save)
        self._player.started.connect(self._stop_preview)
        rly.addWidget(self._player)
        self._result_info = _muted(size=12)
        rly.addWidget(self._result_info)
        self._warn = QLabel()
        self._warn.setWordWrap(True)
        self._warn.setStyleSheet(f"color: {theme.WARNING}; font-size: 12px; background: transparent;")
        self._warn.setVisible(False)
        rly.addWidget(self._warn)
        self._result_card.setVisible(False)
        root.addWidget(self._result_card)

        self._tick = QTimer(self)
        self._tick.setInterval(500)
        self._tick.timeout.connect(self._on_tick)
        self._idle = QTimer(self)
        self._idle.setSingleShot(True)
        self._idle.setInterval(IDLE_UNLOAD_MS)
        self._idle.timeout.connect(self._unload_idle)
        self._preload_timer = QTimer(self)
        self._preload_timer.setSingleShot(True)
        self._preload_timer.setInterval(PRELOAD_DELAY_MS)
        self._preload_timer.timeout.connect(self._start_preload)
        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(150)
        self._preview_timer.timeout.connect(self._on_preview_tick)

        self._rebuild_languages(self._pref("studio_language", "auto") or "auto")
        self._rebuild_voices()
        self._on_text()
        self._refresh()
        self._show_mode()

    # ── public ────────────────────────────────────────────────────────
    def set_engine(self, asr_engine) -> None:
        self._asr = asr_engine

    def _mode_options(self) -> list[tuple[str, str]]:
        return [("single", t("studio.speak.mode.single")), ("dialogue", t("studio.speak.mode.dialogue"))]

    def mode(self) -> str:
        return self._mode.current() if self._mode is not None else "single"

    def _on_mode(self, key: str) -> None:
        self._save_pref("speak_mode", key)
        self._show_mode()

    def _show_mode(self) -> None:
        dialogue_on = self.mode() == "dialogue"
        self._single.setVisible(not dialogue_on)
        if self._dialogue is not None:
            self._dialogue.setVisible(dialogue_on)
        if dialogue_on:
            self._dialogue.refresh()
            self._player.shutdown()
            self._stop_preview()
            self._preload_timer.stop()
        else:
            if self._dialogue is not None:
                self._dialogue.stop_playback()
            self._schedule_preload()

    def refresh(self) -> None:
        if self._dialogue is not None:
            self._dialogue.refresh()
        self._rebuild_voices()
        self._sync_polish()
        self._sync_scenes()
        self._sync_tones()
        self._refresh()
        self._schedule_preload()

    def busy(self) -> bool:
        return self._synth is not None or self._dl is not None or (
            self._dialogue is not None and self._dialogue.busy())

    def gpu_busy(self) -> bool:
        """Speech being made (a download does not compete with the other tabs)."""
        return self._synth is not None or (self._dialogue is not None and self._dialogue.gpu_busy())

    def set_blocked(self, on: bool) -> None:
        """Compose is running a music job: Generate and preloading wait for it."""
        if self._dialogue is not None:
            self._dialogue.set_blocked(on)
        self._blocked = on
        if on:
            self._preload_timer.stop()
        self._refresh()
        if not on:
            self._schedule_preload()

    def stop_playback(self) -> None:
        self._player.shutdown()
        self._stop_preview()
        if self._dialogue is not None:
            self._dialogue.stop_playback()

    def shutdown(self) -> None:
        """App is quitting: stop audio and let any running job wind down."""
        if self._dialogue is not None:
            self._dialogue.shutdown()
        self._player.shutdown()
        self._stop_preview()
        self._preload_timer.stop()
        for w in (self._synth, self._dl, self._pre):
            if w is not None:
                w.cancel()
                w.wait(8000)

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        if self._idle.isActive():
            self._arm_idle()                     # back on screen: the long grace period again
        self._schedule_preload()

    def hideEvent(self, ev) -> None:
        super().hideEvent(ev)
        self._preload_timer.stop()
        if self._pre is not None:
            self._pre.cancel()                   # a load already running finishes; no warm-up
        if self._idle.isActive() or self._model_loaded():
            self._arm_idle()

    def retranslate(self) -> None:
        if self._mode is not None:
            self._mode.set_options(self._mode_options())
            self._dialogue.retranslate()
        self._cap_builtin.setText(t("studio.voices.builtin"))
        self._cap_mine.setText(t("studio.voices.mine"))
        self._select_btn.setText(t("studio.voices.select"))
        self._all_btn.setText(t("studio.voices.select_all"))
        self._done_btn.setText(t("studio.voices.done"))
        self._update_pick_count()
        self._mine_hint.setText(t("studio.voices.mine_hint"))
        self._cap_engine.setText(t("studio.engine.pick"))
        self._text.setPlaceholderText(t("studio.text.placeholder"))
        self._lang_lbl.setText(t("studio.lang.label"))
        self._speed_lbl.setText(t("studio.speed.label"))
        self._effect_lbl.setText(t("studio.effect.label"))
        self._effect.setToolTip(t("studio.effect.tip"))
        for i, key in enumerate(EFFECTS):
            self._effect.setItemText(i, t(f"studio.effect.{key}"))
        self._go.setText(t("studio.speak.go"))
        self._cancel.setText(t("common.cancel"))
        self._dl_cancel.setText(t("common.cancel"))
        self._player.retranslate()
        self._rebuild_languages()
        self._rebuild_voices()
        self._on_text()
        self._refresh()
        if self._synth is None:
            self._show_prep()

    # ── voices ────────────────────────────────────────────────────────
    def _rebuild_languages(self, initial: Optional[str] = None) -> None:
        cur = initial or self._lang.currentData() or "auto"
        self._lang.blockSignals(True)
        self._lang.clear()
        for code in tts.LANGUAGES:
            self._lang.addItem(t(f"studio.lang.{code}"), code)
        self._lang.setCurrentIndex(max(0, self._lang.findData(cur)))
        self._lang.blockSignals(False)

    @staticmethod
    def _clear_flow(host: QWidget, flow: FlowLayout) -> None:
        while flow.count():
            it = flow.takeAt(0)
            w = it.widget()
            if w:
                w.hide()                       # gone now, not when the deferred delete runs
                w.setParent(None)
                w.deleteLater()

    def _rebuild_voices(self) -> None:
        self._stop_preview()
        self._add_chip = None
        self._clear_flow(self._builtin_host, self._builtin_flow)
        self._clear_flow(self._mine_host, self._mine_flow)
        self._chips.clear()
        zh = i18n.LANG == "zh"
        b = speech.backend(self._engine_id)
        info = b.info
        self._engine_tag.setText(facts_text(info.params, info.size_mb, not info.needs_gpu,
                                          info.speed, backbone=info.backbone_params))
        while self._engine_tags_layout.count():
            old = self._engine_tags_layout.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        self._engine_tags_layout.addWidget(language_tags(info.language_codes, clone=info.supports_clone))
        # Best for, strengths, limits: the text the command line and the MCP server show too.
        about = tts_guide.guide(info.id, "zh" if zh else "en")
        names = {"best": t("studio.engine.best"), "good": t("studio.engine.good"), "weak": t("studio.engine.weak")}
        self._engine_guide.setText("".join(
            f'<p style="margin:0 0 4px 0; line-height:130%"><span style="color:{theme.TEXT_PRIMARY}">{names[part]}</span>'
            f"&nbsp; {html.escape(text)}</p>" for part, text in about.items()))
        self._engine_guide.setVisible(bool(about))
        favs = self._favorites()
        for v in b.voices():
            chip = VoiceChip(v.name, _voice_tag(v, zh), previewable=has_preview(v.id), starrable=True,
                             starred=_fav_key(v.id) in favs)
            chip.setToolTip(v.blurb_zh if zh else v.blurb_en)
            chip.clicked.connect(lambda _=False, vid=v.id: self._select(vid))
            chip.preview.connect(lambda vid=v.id: self._toggle_preview(vid))
            chip.star_toggled.connect(lambda on, vid=v.id: self._set_favorite(vid, on))
            self._builtin_flow.addWidget(chip)
            self._chips[v.id] = chip
        self._rebuild_favorites()
        clone = b.info.supports_clone
        mine = self._lib.list() if clone else []
        for v in mine:
            chip = VoiceChip(v.name, t("studio.voices.mine_sub").format(sec=f"{v.duration:.0f}"), previewable=True,
                             has_menu=True)
            chip.clicked.connect(lambda _=False, vid=MY_PREFIX + v.id: self._select(vid))
            chip.preview.connect(lambda vid=MY_PREFIX + v.id: self._toggle_preview(vid))
            chip.menu_requested.connect(lambda c=chip, sid=v.id: self._voice_menu(sid, c))
            chip.pick_toggled.connect(lambda _on: self._update_pick_count())
            self._mine_flow.addWidget(chip)
            self._chips[MY_PREFIX + v.id] = chip
        if clone:
            add = VoiceChip(t("studio.voices.clone"), dashed=True, icon="plus")
            add.clicked.connect(self._clone_new)
            self._mine_flow.addWidget(add)
            self._add_chip = add
        for w in (self._cap_mine, self._mine_host, self._mine_rule):
            w.setVisible(clone)
        self._mine_hint.setVisible(clone and not mine)
        if not mine:
            self._picking = False
        self._apply_pick_mode()
        self._no_clone.setText(t("studio.voices.no_clone").format(name=info.name))
        self._no_clone.setVisible(not clone)
        if self._voice_id not in self._chips:
            self._voice_id = self._default_for(b)
        self._mark_selected()

    # ── voice previews ────────────────────────────────────────────────
    def _preview_audio(self, vid: str):
        """A built-in voice's shipped clip, or a saved voice's own recording."""
        if vid.startswith(MY_PREFIX):
            v = next((v for v in self._lib.list() if v.id == vid[len(MY_PREFIX):]), None)
            try:
                return audio_io.read_wav(str(v.wav_path)) if v else None
            except Exception:
                return None
        return load_preview(vid)

    def _toggle_preview(self, vid: str) -> None:
        playing = self._preview_vid == vid and self._preview.is_playing
        self._stop_preview()
        if playing:
            return
        clip = self._preview_audio(vid)
        if clip is None:
            return
        self._player.pause()
        self._preview.load(*clip)
        if not self._preview.play():
            self.toast.emit(t("studio.play_failed"), "warn")
            return
        self._preview_vid = vid
        if vid in self._chips:
            self._chips[vid].set_playing(True)
        if _fav_key(vid) in self._fav_chips:
            self._fav_chips[_fav_key(vid)].set_playing(True)
        self._preview_timer.start()

    def _stop_preview(self) -> None:
        self._preview_timer.stop()
        self._preview.stop()
        if self._preview_vid in self._chips:
            self._chips[self._preview_vid].set_playing(False)
        if self._preview_vid and _fav_key(self._preview_vid) in self._fav_chips:
            self._fav_chips[_fav_key(self._preview_vid)].set_playing(False)
        self._preview_vid = None

    def _on_preview_tick(self) -> None:
        if not self._preview.poll():
            self._stop_preview()

    def _mark_selected(self) -> None:
        for vid, chip in self._chips.items():
            chip.setChecked(vid == self._voice_id)
        for key, chip in self._fav_chips.items():
            chip.setChecked(key == _fav_key(self._voice_id))

    # ── favourites ────────────────────────────────────────────────────
    # A favourite is a voice, not an engine's copy of it: the shared preset voices exist in VoxCPM2,
    # IndexTTS and LongCat under one name, so starring one stars it everywhere, and picking it keeps the
    # engine in use when that engine has it.
    def _favorites(self) -> list[str]:
        if getattr(self, "_favs", None) is None:
            favs = self._pref("studio_favorites", []) or []
            keys: list[str] = []
            for f in favs:                       # older settings kept "<engine>:<slug>"
                if isinstance(f, str) and _fav_key(f) not in keys:
                    keys.append(_fav_key(f))
            self._favs = keys
        return list(self._favs)

    def _set_favorite(self, vid: str, on: bool) -> None:
        key = _fav_key(vid)
        self._favs = [f for f in self._favorites() if f != key] + ([key] if on else [])
        self._save_pref("studio_favorites", list(self._favs))
        for cid, chip in self._chips.items():
            if not cid.startswith(MY_PREFIX) and _fav_key(cid) == key:
                chip.set_starred(on)
        self._rebuild_favorites()

    def _resolve_favorite(self, key: str) -> Optional[tuple]:
        """(voice id, backend) for a favourite: in the engine in use if it has the voice, else the first
        engine that does (downloaded engines first)."""
        engines = self._backends()
        if ":" in key:                           # an engine's own voice (Kokoro, system voices)
            b = next((e for e in engines if e.info.id == key.split(":", 1)[0]), None)
            return (key, b) if b is not None and any(v.id == key for v in b.voices()) else None
        order = sorted(engines, key=lambda e: (e.info.id != self._engine_id, not e.is_ready()))
        for e in order:
            vid = f"{e.info.id}:{key}"
            if any(v.id == vid for v in e.voices()):
                return vid, e
        return None

    def _rebuild_favorites(self) -> None:
        """Starred voices, each once, one click away."""
        self._clear_flow(self._fav_host, self._fav_flow)
        self._fav_chips = {}
        zh = i18n.LANG == "zh"
        for key in self._favorites():
            found = self._resolve_favorite(key)
            if found is None:
                continue                       # an engine now hidden, or a system voice this Mac lacks
            vid, b = found
            v = next(x for x in b.voices() if x.id == vid)
            sub = _voice_tag(v, zh) if ":" not in key else f"{_voice_tag(v, zh)} · {b.info.name}"
            chip = VoiceChip(v.name, sub, previewable=has_preview(vid), starrable=True, starred=True)
            chip.setToolTip(v.blurb_zh if zh else v.blurb_en)
            chip.clicked.connect(lambda _=False, k=key: self._pick_favorite(k))
            chip.preview.connect(lambda k=key: self._preview_favorite(k))
            chip.star_toggled.connect(lambda on, k=key: self._set_favorite(k, on))
            chip.setChecked(_fav_key(self._voice_id) == key)
            self._fav_flow.addWidget(chip)
            self._fav_chips[key] = chip
        for w in (self._cap_fav, self._fav_host, self._fav_rule):
            w.setVisible(bool(self._fav_chips))

    def _preview_favorite(self, key: str) -> None:
        found = self._resolve_favorite(key)
        if found is not None:
            self._toggle_preview(found[0])

    def _pick_favorite(self, key: str) -> None:
        found = self._resolve_favorite(key)
        if found is None:
            return
        vid, b = found
        if b.info.id != self._engine_id:
            self._engine_pick.set_current(b.info.id)
            self._on_engine(b.info.id)
        self._select(vid)

    def _select(self, vid: str) -> None:
        self._voice_id = vid
        self._save_pref("studio_voice", vid)
        self._mark_selected()
        self._sync_scenes()
        self._sync_tone_note()
        self._refresh()
        self._schedule_preload()

    def _sync_scenes(self) -> None:
        """The way-of-speaking picker: only for an own voice that has more than one recording."""
        v = self._saved_voice()
        scenes = v.scenes if v is not None else ()
        want = self._pref("studio_scene", "auto") or "auto"
        self._scene.blockSignals(True)
        self._scene.clear()
        for key in ("auto", "main", *scenes):
            self._scene.addItem(t(f"studio.scene.{key}"), key)
        idx = self._scene.findData(want)
        self._scene.setCurrentIndex(idx if idx >= 0 else 0)
        self._scene.blockSignals(False)
        self._scene.setVisible(bool(scenes))
        self._scene_lbl.setVisible(bool(scenes))
        self._scene.parentWidget().setVisible(bool(scenes))

    def _sync_tones(self) -> None:
        """The tones of the engine in use; one it does not have falls back to the plain delivery."""
        b = self._needed_backend()
        keys = [*b.tones, *(["custom"] if b.free_style() else [])]
        if self._tone not in keys:
            self._tone = ""
        for btn in self._tone_group.buttons():
            self._tone_group.removeButton(btn)
        self._clear_flow(self._tone_host, self._tone_flow)
        lbl = _muted(t("studio.tone.label"))
        lbl.setFixedSize(lbl.sizeHint().width() + 6, 30)
        self._tone_flow.addWidget(lbl)
        for key in ("", *keys) if keys else ():
            btn = QPushButton(t(f"studio.tone.{key or 'plain'}"))
            btn.setCheckable(True)
            btn.setFixedHeight(30)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(theme.chip_qss())
            btn.setProperty("tone", key)
            btn.setChecked(key == self._tone)
            btn.clicked.connect(lambda _=False, k=key: self._on_tone(k))
            self._tone_group.addButton(btn)
            self._tone_flow.addWidget(btn)
        self._tone_host.setVisible(bool(keys))
        self._tone_text.setVisible(self._tone == "custom")
        self._tone_text.setPlaceholderText(t("studio.tone.hint"))
        self._sync_tone_note()

    def _sync_tone_note(self) -> None:
        """A short recording does not hold a voice under a tone."""
        v = self._saved_voice() if self._tone and self._voice_id.startswith(MY_PREFIX) else None
        self._tone_short.setText(t("studio.tone.short"))
        self._tone_short.setVisible(v is not None and v.duration < TONE_REF_S)

    def _on_tone(self, key: str) -> None:
        self._tone = key
        self._save_pref("studio_tone", key)
        self._tone_text.setVisible(key == "custom")
        self._sync_tone_note()
        if key == "custom":
            self._tone_text.setFocus()

    def _style(self) -> str:
        return self._tone_text.text().strip() if self._tone == "custom" else self._tone

    def _on_scene_changed(self, _i: int) -> None:
        if self._scene.currentData():
            self._save_pref("studio_scene", self._scene.currentData())
            self._schedule_preload()

    # ── remembered choices ────────────────────────────────────────────
    def _pref(self, key: str, default):
        get = getattr(self._settings, "get", None)
        try:
            return get(key) if callable(get) else default
        except Exception:
            return default

    def _save_pref(self, key: str, value) -> None:
        setter = getattr(self._settings, "set", None)
        if callable(setter):
            try:
                setter(key, value)
            except OSError:
                pass

    def _on_lang_changed(self, _i: int) -> None:
        self._save_pref("studio_language", self._lang.currentData() or "auto")
        self._on_text()

    def _on_speed_changed(self, _i: int) -> None:
        self._save_pref("studio_speed", float(self._speed.currentData() or 1.0))
        self._on_text()

    def _saved_voice(self) -> Optional[SavedVoice]:
        if self._voice_id.startswith(MY_PREFIX):
            return self._lib.get(self._voice_id[len(MY_PREFIX):])
        return None

    def _clone_new(self) -> None:
        mic = self._settings.microphone if self._settings is not None else "auto"
        dlg = CloneDialog(self.window(), self._asr, self._lib, mic,
                          volume_percent=recording_volume(self._settings))
        dlg.exec()
        if dlg.saved is not None:
            self._voice_id = MY_PREFIX + dlg.saved.id
            self._save_pref("studio_voice", self._voice_id)
            self._rebuild_voices()
            self._refresh()
            self._schedule_preload()
            self.toast.emit(t("studio.voices.saved").format(name=dlg.saved.name), "success")

    # ── managing my voices ───────────────────────────────────────────
    def _my_chips(self) -> dict[str, VoiceChip]:
        return {vid[len(MY_PREFIX):]: c for vid, c in self._chips.items() if vid.startswith(MY_PREFIX)}

    def _voice_menu(self, voice_id: str, chip: VoiceChip) -> None:
        """The ⋯ on a voice: actions for that voice, no selection needed."""
        menu = QMenu(self)
        menu.addAction(t("studio.voices.rename"), lambda: self._rename_voice(voice_id))
        menu.addAction(t("studio.voices.edit_text"), lambda: self._edit_text(voice_id))
        menu.addAction(t("studio.scene.add"), lambda: self._add_scene(voice_id))
        v = self._lib.get(voice_id)
        if v is not None and v.scenes:
            drop = menu.addMenu(t("studio.scene.remove"))
            for s in v.scenes:
                drop.addAction(t(f"studio.scene.{s}"), lambda s=s: self._remove_scene(voice_id, s))
        menu.addSeparator()
        menu.addAction(t("studio.voices.delete"), lambda: self._delete_voices([voice_id]))
        menu.exec(chip.menu_anchor())

    def _add_scene(self, voice_id: str) -> None:
        v = self._lib.get(voice_id)
        if v is None:
            return
        mic = self._settings.microphone if self._settings is not None else "auto"
        dlg = CloneDialog(self.window(), self._asr, self._lib, mic,
                          volume_percent=recording_volume(self._settings), for_voice=v)
        dlg.exec()
        if dlg.scene_saved is not None:
            self._sync_scenes()
            self._schedule_preload()
            self.toast.emit(t("studio.scene.saved").format(scene=t(f"studio.scene.{dlg.scene_saved}"),
                                                           name=v.name), "success")

    def _remove_scene(self, voice_id: str, scene: str) -> None:
        self._lib.remove_scene(voice_id, scene)
        self._sync_scenes()
        self._schedule_preload()

    def _rename_voice(self, voice_id: str) -> None:
        v = self._lib.get(voice_id)
        if v is None:
            return
        name, ok = QInputDialog.getText(self, t("studio.voices.rename"), t("studio.voices.name"), text=v.name)
        if ok and name.strip():
            self._lib.rename(v.id, name)
            self._rebuild_voices()

    def _edit_text(self, voice_id: str) -> None:
        v = self._lib.get(voice_id)
        if v is None:
            return
        text, ok = QInputDialog.getMultiLineText(self, t("studio.voices.edit_text"), t("studio.clone.said"),
                                                 v.ref_text)
        if ok and text.strip():
            self._lib.update_text(v.id, text)

    def _delete_voices(self, voice_ids: list[str]) -> None:
        voices = [v for v in (self._lib.get(i) for i in voice_ids) if v is not None]
        if not voices:
            return
        from thundertalk.ui.styled_dialog import StyledDialog
        title = (t("studio.voices.delete_title").format(name=voices[0].name) if len(voices) == 1
                 else t("studio.voices.delete_many_title").format(n=len(voices)))
        if not StyledDialog.confirm(self.window(), title=title, body=t("studio.voices.delete_body"),
                                    accept_label=t("studio.voices.delete"), cancel_label=t("common.cancel"),
                                    destructive=True):
            return
        self._stop_preview()
        for v in voices:
            self._lib.delete(v.id)
        if self._voice_id in {MY_PREFIX + v.id for v in voices}:
            self._voice_id = default_voice()
            self._save_pref("studio_voice", "")
        self._picking = self._picking and len(self._lib.list()) > 0
        self._rebuild_voices()
        self._refresh()

    def _set_pick_mode(self, on: bool) -> None:
        self._picking = on
        self._stop_preview()
        self._apply_pick_mode()

    def _apply_pick_mode(self) -> None:
        mine = self._my_chips()
        on = self._picking and bool(mine)
        for c in mine.values():
            c.set_pick_mode(on)
        add = getattr(self, "_add_chip", None)
        if add is not None:
            add.setVisible(not on)
        self._select_btn.setVisible(bool(mine) and not on)
        for w in (self._all_btn, self._del_sel_btn, self._done_btn):
            w.setVisible(on)
        self._mine_host.updateGeometry()
        self._update_pick_count()

    def _picked_ids(self) -> list[str]:
        return [sid for sid, c in self._my_chips().items() if c.is_picked()]

    def _update_pick_count(self) -> None:
        n = len(self._picked_ids())
        self._del_sel_btn.setText(t("studio.voices.delete_picked").format(n=n))
        self._del_sel_btn.setEnabled(n > 0)

    def _pick_all(self) -> None:
        chips = list(self._my_chips().values())
        everything = all(c.is_picked() for c in chips)
        for c in chips:
            c.set_picked(not everything)

    def _delete_picked(self) -> None:
        self._delete_voices(self._picked_ids())

    # ── engine readiness ──────────────────────────────────────────────
    def _needed_backend(self):
        """The speech engine that will speak with the selected voice."""
        if self._voice_id.startswith(MY_PREFIX):
            return speech.backend(self._clone_backend())
        return speech.backend(speech.backend_id_for(self._voice_id))

    def _clone_backend(self) -> str:
        """My voices are spoken by the selected engine when it can clone."""
        b = speech.backend(self._engine_id)
        return b.info.id if b.info.supports_clone else speech.DEFAULT_CLONE_BACKEND

    def _initial_engine(self) -> str:
        saved = self._pref("studio_engine", "")
        if saved in speech.BACKEND_ORDER or saved in {b.info.id for b in self._backends()}:
            self._engine_id = saved
        elif self._voice_id.startswith(MY_PREFIX):
            self._engine_id = speech.DEFAULT_CLONE_BACKEND
        else:
            try:
                self._engine_id = speech.backend_id_for(self._voice_id)
            except ValueError:
                self._engine_id = speech.BACKEND_ORDER[0]
        return self._engine_id

    def _backends(self) -> list:
        """Local engines; cloud ones only when the user asked for them in
        Models ▸ Cloud APIs (Studio is local by default, whatever keys exist)."""
        cloud_on = self._pref("studio_cloud_voices", False) is True
        return [b for b in speech.backends() if cloud_on or b.info.id not in speech.cloud_ids()]

    def reload_engines(self) -> None:
        """Cloud engines come and go with their API keys and the Studio switch (Models ▸ Cloud APIs)."""
        options = [(b.info.id, _pick_name(b.info)) for b in self._backends()]
        self._engine_pick.set_options(options)
        if self._engine_id not in {k for k, _ in options}:
            self._on_engine(speech.BACKEND_ORDER[0])
        else:
            self._engine_pick.set_current(self._engine_id)
            self._rebuild_voices()
            self._refresh()

    @staticmethod
    def _default_for(b) -> str:
        zh = i18n.LANG == "zh"
        vs = b.voices()
        want = "chinese" if zh else "english"
        return next((v.id for v in vs if v.language == want), vs[0].id if vs else default_voice())

    def _on_engine(self, bid: str) -> None:
        self._engine_id = bid
        self._save_pref("studio_engine", bid)
        keep_mine = self._voice_id.startswith(MY_PREFIX) and speech.backend(bid).info.supports_clone
        if not keep_mine:
            self._voice_id = self._default_for(speech.backend(bid))
            self._save_pref("studio_voice", self._voice_id)
        self._rebuild_languages()
        self._rebuild_voices()
        self._sync_polish()
        self._sync_tones()
        self._refresh()
        self._schedule_preload()

    def _sync_polish(self) -> None:
        """Polish chooses between takes: only engines whose takes differ have any."""
        b = self._needed_backend()
        varies = getattr(b, "stochastic", True) and b.info.id not in speech.cloud_ids()
        self._polish.setEnabled(varies)
        self._polish.setToolTip(t("studio.polish.tip" if varies else "studio.polish.na"))

    def _engine_ready(self) -> bool:
        from thundertalk.core.runtime import restart_needed
        b = self._needed_backend()
        return b.is_ready() and not ("torch" in b.info.components and restart_needed())

    def _refresh(self) -> None:
        b = self._needed_backend()
        ready = self._engine_ready()
        downloading = self._dl is not None
        zh = i18n.LANG == "zh"
        size = b.info.size_mb
        size_txt = f"{size / 1000:.1f} GB" if size >= 1000 else f"{size} MB"
        from thundertalk.core.runtime import SIZE_MB, needed, restart_needed, status
        component = status() if "torch" in b.info.components else ""
        if "torch" in b.info.components and needed():
            size_txt += f" + {SIZE_MB} MB"
        self._engine_card.setVisible(not ready or downloading or bool(component))
        self._engine_title.setText(t("studio.engine.title_named").format(name=b.info.name))
        self._engine_body.setText((b.info.blurb_zh if zh else b.info.blurb_en) + "  "
                                  + t("studio.engine.size").format(size=size_txt) + "  " + component)
        self._dl_btn.setText(t("studio.engine.download_named").format(name=b.info.name, size=size_txt))
        self._dl_btn.setVisible(not downloading and not ("torch" in b.info.components and restart_needed()))
        if not b.info.downloads:                    # built into macOS: nothing to download
            self._engine_body.setText(t("studio.voices.none_apple"))
            self._dl_btn.setVisible(False)
        self._dl_cancel.setVisible(downloading)
        self._dl_bar.setVisible(downloading)
        busy = self.busy()
        self._go.setEnabled(ready and not busy and not self._blocked and bool(self._text.toPlainText().strip()))
        self._go.setToolTip(t("studio.busy_elsewhere") if self._blocked else "")
        for chip in self._chips.values():
            chip.setEnabled(not busy)
        self._text.setReadOnly(self._synth is not None)

    def _download(self) -> None:
        if self._dl is not None:
            return
        w = BackendDownloadWorker(self._needed_backend().info)
        self._dl = w
        w.progress.connect(self._on_dl_progress)
        w.done.connect(self._on_backend_downloaded)
        w.error.connect(lambda c: self.toast.emit(friendly_error(c), "error"))
        w.finished.connect(self._on_dl_finished)
        self._dl_bar.set_indeterminate(True)
        self._dl_status.setText(t("studio.engine.connecting"))
        self._refresh()
        w.start()

    def _on_backend_downloaded(self, _result) -> None:
        from thundertalk.core.runtime import restart_needed
        key = ("runtime.restart" if "torch" in speech.backend(self._engine_id).info.components and restart_needed()
               else "studio.engine.ready")
        self.toast.emit(t(key), "success")

    def _on_dl_progress(self, pct: int, msg: str) -> None:
        self._dl_status.setText(msg)
        if pct >= 0:
            self._dl_bar.set_value(pct)
        else:
            self._dl_bar.set_indeterminate(True)

    def _cancel_download(self) -> None:
        if self._dl is not None:
            self._dl.cancel()
            self._dl_cancel.setEnabled(False)
            self._dl_status.setText(t("studio.cancelling"))

    def _on_dl_finished(self) -> None:
        self._dl = None
        self._dl_status.setText("")
        self._dl_cancel.setEnabled(True)
        self._refresh()
        self._schedule_preload()

    # ── text ──────────────────────────────────────────────────────────
    def _language(self) -> str:
        code = self._lang.currentData() or "auto"
        return tts.detect_language(self._text.toPlainText()) if code == "auto" else code

    def _on_text(self) -> None:
        text = self._text.toPlainText()
        n = len(text.strip())
        if n:
            secs = tts.expected_seconds(text, self._language()) / float(self._speed.currentData() or 1.0)
            self._count.setText(t("studio.text.count").format(n=n, est=fmt_seconds(secs)))
        else:
            self._count.setText("")
        self._go.setEnabled(self._engine_ready() and not self.busy() and not self._blocked and n > 0)

    # ── generate ──────────────────────────────────────────────────────
    def _voice_ref(self, quiet: bool = False):
        if self._voice_id.startswith(MY_PREFIX):
            v = self._saved_voice()
            if v is None:
                return None
            if not v.ref_text.strip():
                if not quiet:
                    self.toast.emit(t("studio.voices.need_text"), "warn")
                return None
            try:
                scene = (self._scene.currentData() or "auto") if v.scenes else "main"
                return self._lib.prompt(v.id, scene or "auto", self._text.toPlainText())
            except (OSError, KeyError, ValueError):
                if quiet:
                    return None
                raise
        return self._voice_id

    def _generate(self) -> None:
        if self.busy() or self._blocked:
            return
        self._stop_preview()
        text = self._text.toPlainText().strip()
        if not text:
            return
        ref = self._voice_ref()
        if ref is None:
            return
        self._preload_timer.stop()
        if self._pre is not None:
            self._pre.cancel()          # the request attaches to a load in flight; no separate warm-up
        self._player.shutdown()
        self._synth = SynthWorker(text, ref, self._lang.currentData() or "auto",
                                  float(self._speed.currentData() or 1.0), self._asr,
                                  clone_backend=self._clone_backend(),
                                  polish=self._polish.isChecked() and self._polish.isEnabled(), style=self._style())
        w = self._synth
        w.step.connect(self._on_step)
        w.done.connect(self._on_done)
        w.error.connect(self._on_error)
        w.cancelled.connect(lambda: self._status.setText(t("studio.cancelled")))
        w.finished.connect(self._on_finished)
        self._t0 = time.monotonic()
        self._phase = t("studio.speak.loading")
        self._go.setVisible(False)
        self._cancel.setVisible(True)
        self._cancel.setEnabled(True)
        self._cancel.setText(t("common.cancel"))
        self._bar.setVisible(True)
        self._bar.set_indeterminate(True)
        self._result_card.setVisible(False)
        self._idle.stop()
        self._tick.start()
        self._on_tick()
        self._refresh()
        w.start()

    def _on_step(self, i: int, n: int) -> None:
        self._bar.set_value(100.0 * i / max(1, n))
        self._phase = t("studio.speak.piece").format(i=min(i + 1, n), n=n)

    def _on_tick(self) -> None:
        el = time.monotonic() - self._t0
        self._status.setText(f"{self._phase}   {int(el // 60)}:{int(el % 60):02d}")

    def _on_cancel(self) -> None:
        if self._synth is not None:
            self._synth.cancel()
            self._cancel.setEnabled(False)
            self._cancel.setText(t("studio.cancelling"))

    def _on_done(self, res: tts.SynthResult) -> None:
        effect = self._effect.currentData() or "none"
        if effect != "none":
            import dataclasses

            from thundertalk.core import voice_fx
            res = dataclasses.replace(res, audio=voice_fx.apply(res.audio, res.sample_rate, effect))
        self._result = res
        self._player.set_audio(res.audio, res.sample_rate)
        v = self._saved_voice()
        name = v.name if v else next((p.name for p in speech.all_voices() if p.id == self._voice_id), "")
        self._result_info.setText(t("studio.speak.done").format(
            dur=fmt_seconds(res.duration), took=fmt_seconds(res.seconds_taken), voice=name))
        warns = res.warnings
        self._warn.setText(t("studio.speak.warn").format(snippet=warns[0]) if warns else "")
        self._warn.setVisible(bool(warns))
        self._result_card.setVisible(True)
        self._status.setText("")

    def _on_error(self, code: str) -> None:
        self._status.setText("")
        self.toast.emit(friendly_error(code), "error")

    def _on_finished(self) -> None:
        self._tick.stop()
        self._synth = None
        if self._dialogue is not None:
            self._dialogue.set_blocked(self._blocked)
        self._bar.setVisible(False)
        self._bar.set_indeterminate(False)
        self._cancel.setVisible(False)
        self._go.setVisible(True)
        self._prep = "ready" if self._model_loaded() else ""
        self._arm_idle()
        self._refresh()

    def _arm_idle(self) -> None:
        self._idle.setInterval(IDLE_UNLOAD_MS if self.isVisible() else HIDDEN_UNLOAD_MS)
        self._idle.start()

    def _unload_idle(self) -> None:
        """Free the ~3–4 GB the voice model holds once it's been idle for a while."""
        eng = speech.get_engine()
        if self._synth is not None or self._pre is not None or getattr(eng, "is_busy", lambda: False)():
            self._arm_idle()
            return
        # Real models are released by the shared policy's background sweeper.
        # This timer only refreshes readiness; recheck until it has run.
        if hasattr(eng, "release_idle"):
            if self._model_loaded():
                self._idle.start(15000)
                return
        else:
            eng.unload()  # lightweight injected/test engines
        self._prep = ""
        if self._synth is None:
            self._show_prep()

    # ── preloading ────────────────────────────────────────────────────
    def _model_loaded(self) -> bool:
        is_loaded = getattr(speech.get_engine(), "is_loaded", None)
        return bool(is_loaded and is_loaded(self._needed_backend().info.id))

    def _warm_language(self, ref) -> str:
        code = self._lang.currentData() or "auto"
        if code != "auto":
            return code
        text = self._text.toPlainText().strip() or (ref.text if isinstance(ref, tts.ClonePrompt) else "")
        if text:
            return tts.detect_language(text)
        v = next((v for v in speech.all_voices() if v.id == ref), None)
        return v.language if v is not None and v.language in ("chinese", "english") else "chinese"

    def _schedule_preload(self) -> None:
        """Load the engine the selected voice needs once the pick settles, so
        Generate starts speaking right away. Only while the tab is on screen,
        the engine is downloaded and nothing else is running."""
        if (not AUTO_PRELOAD or not self.isVisible() or self._synth is not None or self._dl is not None
                or self._blocked or self.mode() == "dialogue"):
            return
        if not hasattr(speech.get_engine(), "preload") or not self._engine_ready():
            return
        self._preload_timer.start()

    def _start_preload(self) -> None:
        if (not self.isVisible() or self._synth is not None or self._blocked or not self._engine_ready()
                or self.mode() == "dialogue"):
            return
        eng = speech.get_engine()
        bid = self._needed_backend().info.id
        ref = self._voice_ref(quiet=True)
        if eng.is_warm(bid, ref) if ref is not None else eng.is_loaded(bid):
            self._prep = "ready"
            self._show_prep()
            self._arm_idle()
            return
        if self._pre is not None:
            same = self._pre.backend_id == bid and (
                (self._pre.voice is None and ref is None)
                or (self._pre.voice is not None and ref is not None
                    and speech.voice_key(self._pre.voice) == speech.voice_key(ref)))
            if not same:
                self._pre.cancel()
                self._pre_again = True               # picks the new target up when it winds down
            return
        w = PreloadWorker(bid, ref, self._warm_language(ref))
        self._pre = w
        w.done.connect(self._on_preloaded)
        w.error.connect(lambda code: print(f"[Speak] preload failed: {code}"))
        w.finished.connect(self._on_preload_finished)
        self._prep = "preparing"
        if self._synth is None:
            self._t0 = time.monotonic()
            self._show_prep()
        w.start()

    def _on_preloaded(self, _bid) -> None:
        self._prep = "ready"

    def _on_preload_finished(self) -> None:
        self._pre = None
        if self._prep == "preparing":
            self._prep = "ready" if self._model_loaded() else ""
        if self._model_loaded():
            self._arm_idle()
        if self._synth is None:
            self._show_prep()
        if self._pre_again:
            self._pre_again = False
            self._schedule_preload()

    def _show_prep(self) -> None:
        """The quiet line next to Generate while no speech is being made."""
        preparing = self._prep == "preparing"
        self._bar.setVisible(preparing)
        self._bar.set_indeterminate(preparing)
        if preparing:
            self._phase = t("studio.speak.preparing")
            if not self._tick.isActive():
                self._tick.start()
            self._on_tick()
        else:
            self._tick.stop()
            self._status.setText(t("studio.speak.ready") if self._prep == "ready" else "")
        self._go.setToolTip(t("studio.speak.ready_tip") if self._prep == "ready" else "")

    # ── save ──────────────────────────────────────────────────────────
    def _save(self, fmt: str) -> None:
        if self._result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, t("studio.save"), str(Path.home() / f"speech.{fmt}"), f"*.{fmt}")
        if not path:
            return
        if not path.lower().endswith(f".{fmt}"):
            path += f".{fmt}"
        try:
            audio_io.export_audio(path, self._result.audio, self._result.sample_rate)
            self.toast.emit(t("studio.saved").format(name=Path(path).name), "success")
        except Exception as exc:
            self.toast.emit(t("studio.err.other").format(msg=exc), "error")
