"""Models page — pick, download, and activate speech models.

Every row is a small state machine (idle → downloading → loading → active)
so a click can never be ambiguous: downloads show real byte progress and can
be cancelled, activation shows a spinner, and a row that is mid-download
can't be started twice.
"""

from __future__ import annotations

import threading
from typing import Optional

from PySide6.QtCore import QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from thundertalk.core.i18n import t
from thundertalk.core.models import (
    BUILTIN_MODELS,
    busy_reason,
    DownloadCancelled,
    ModelInfo,
    delete_model,
    detect_hardware,
    download_model,
    get_families,
    get_model_path,
    get_recommended_id,
    has_files,
    is_downloaded,
    is_variant_compatible,
    loaded_model_ids,
    model_disk_bytes,
    partial_download_bytes,
    refresh_system_models,
)
from thundertalk.ui import theme
from thundertalk.ui.icons import paint_icon
from thundertalk.ui.model_facts import facts_label, facts_text, keep_chip, language_tags
from thundertalk.ui.widgets import PageHeader, SegmentedControl, Spinner, StatusDot, ThinProgress, column_scroll

_FAMILY_COLORS = {
    "SenseVoice": theme.ACCENT_CYAN,
    "Qwen3-ASR": theme.ACCENT_BLUE,
    "Qwen3-ASR-1.7B": theme.ACCENT_BLUE,
    "Parakeet-TDT-v3": theme.SUCCESS,
    "Parakeet-TDT-v2": theme.SUCCESS,
    "MOSS-Transcribe-Diarize": theme.ACCENT_PURPLE,
    "SeamlessM4T-v2": theme.ACCENT_ORANGE,
}

_BEST_FAMILY = "Qwen3-ASR"
_PROGRESS_W = 124          # the download status + bar, in the action button's place (button: 108)


def _elide_words(text: str, fm, room: int) -> str:
    """``text`` cut to ``room`` px at a word boundary ("Verifying and…", not "Verifying and insta…");
    text without spaces (Chinese) is cut by character."""
    if fm.horizontalAdvance(text) <= room:
        return text
    words = text.rstrip("…").split(" ")
    while len(words) > 1:
        words.pop()
        short = " ".join(words).rstrip(",;:·") + "…"
        if fm.horizontalAdvance(short) <= room:
            return short
    return fm.elidedText(text, Qt.TextElideMode.ElideRight, room)


def _tabular_font(px: int):
    """UI font at ``px`` with tabular figures, so changing numbers don't jiggle."""
    from PySide6.QtGui import QFont
    f = theme.font()
    f.setPixelSize(px)
    try:
        f.setFeature(QFont.Tag("tnum"), 1)
    except (AttributeError, TypeError):
        pass                                   # older Qt: proportional figures
    return f
_BIG_DOWNLOAD_MB = 2000


def _fmt_size(mb: int) -> str:
    return f"{mb / 1000:.1f} GB" if mb >= 1000 else f"{mb} MB"


def _fmt_bytes(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.1f} GB"
    return f"{max(1, round(n / 1e6))} MB" if n >= 500_000 else f"{max(1, round(n / 1e3))} KB"


def _facts(info: ModelInfo) -> str:
    """Size, speed, weights; the build and the chip it was measured on are on hover."""
    bits = []
    if info.size_mb:
        bits.append(f"{info.size_mb / 1000:.1f} GB" if info.size_mb >= 1000 else f"{info.size_mb} MB")
    if info.speed != "unmeasured":
        bits.append(keep_chip(t(f"models.speed.{info.speed}")).split(" · ")[0].split("\u00a0·")[0])      # the chip it was measured on is on hover
    if info.params:
        bits.append(t("models.params").format(n=info.params))
    return " · ".join(bits)


def _group(info: ModelInfo) -> str:
    """The family a model is listed under: Parakeet v2 and v3 are one, Qwen3-ASR 0.6B and 1.7B too."""
    return next((g for g in ("Qwen3-ASR", "Parakeet", "SenseVoice", "MOSS", "Fun-ASR", "Cohere", "Apple")
                 if info.family.startswith(g)), info.family)


def _facts_full(info: ModelInfo) -> str:
    return _variant(info) + "\n" + facts_text(info.params, info.size_mb, info.runs_on_cpu, info.speed,
                                             cpu_gpu=info.backend == "seamless-torch", ane=info.built_in)


def _row_name(info: ModelInfo) -> str:
    """The build is named only where two builds of the same model would look alike."""
    twins = [m for m in BUILTIN_MODELS if m.name == info.name]
    return f"{info.name} ({'CPU' if info.runs_on_cpu else 'GPU'})" if len(twins) > 1 else info.name


def _variant(info: ModelInfo) -> str:
    return t("apple.variant") if info.built_in else info.variant


def _blurb(info: ModelInfo) -> str:
    key = f"model.blurb.{info.id}.short"
    text = t(key)
    return _blurb_full(info) if text == key else text


def _blurb_full(info: ModelInfo) -> str:
    key = f"model.blurb.{info.id}"
    text = t(key)
    text = info.notes if text == key else text
    if info.backend == "seamless-torch":
        from thundertalk.core.runtime import status
        text += "  " + status()
    return text


# ── workers ──────────────────────────────────────────────────────────────

class DownloadWorker(QThread):
    progress = Signal(int, str)      # percent (-1 = unknown), message
    done = Signal(str)               # model_id
    error = Signal(str)
    cancelled = Signal()

    _running: dict[str, int] = {}    # model_id -> downloads in flight (this page, Studio, Compose)
    _running_lock = threading.Lock()

    @classmethod
    def is_running(cls, model_id: str) -> bool:
        with cls._running_lock:
            return cls._running.get(model_id, 0) > 0

    def __init__(self, info: ModelInfo) -> None:
        super().__init__()
        self._info = info
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        mid = self._info.id
        with self._running_lock:
            self._running[mid] = self._running.get(mid, 0) + 1
        try:
            download_model(
                self._info,
                progress_cb=lambda p, m: self.progress.emit(p, m),
                cancel=self._cancel,
            )
            self.done.emit(mid)
        except DownloadCancelled:
            self.cancelled.emit()
        except Exception as e:
            self.error.emit(str(e))
        finally:
            with self._running_lock:
                self._running[mid] -= 1


class _HardwareWorker(QThread):
    """`system_profiler` takes ~1 s — keep it off the UI thread."""

    detected = Signal(object)

    def run(self) -> None:
        try:
            self.detected.emit(detect_hardware())
        except Exception:
            self.detected.emit(None)


# ── translation card ─────────────────────────────────────────────────────

# ISO-639-3 codes + display labels for the inline target picker.
TRANSLATION_TARGETS_NEW: list[tuple[str, str]] = [
    ("eng", "English"),
    ("cmn", "中文 (Chinese)"),
    ("jpn", "日本語 (Japanese)"),
    ("spa", "Español (Spanish)"),
    ("fra", "Français (French)"),
    ("deu", "Deutsch (German)"),
    ("por", "Português (Portuguese)"),
    ("rus", "Русский (Russian)"),
    ("ita", "Italiano (Italian)"),
    ("arb", "العربية (Arabic)"),
    ("hin", "हिन्दी (Hindi)"),
]


class TranslationModeCard(QWidget):
    """Off / Direct / Review switch, target-language picker, and the status
    of the translation engine (loading → ready / error). It sits inside the
    SeamlessM4T card, the one model that translates, below that model's own
    download / use row (so it has no frame, title or download button of its own).

    Settings semantics:
      - Mode = Off    → translation_target = "off"  (mode value preserved)
      - Mode = Direct → translation_mode = "direct", target = current lang
      - Mode = Review → translation_mode = "review", target = current lang
    """

    mode_changed = Signal(str)        # "off" | "direct" | "review"
    target_changed = Signal(str)      # ISO-639-3
    download_translator_clicked = Signal()

    @staticmethod
    def _modes() -> list[tuple[str, str]]:
        return [
            ("off", t("models.mode_off")),
            ("direct", t("models.mode_direct")),
            ("review", t("models.mode_review")),
        ]

    def __init__(self, settings) -> None:
        super().__init__()
        self._settings = settings
        self.setStyleSheet("background: transparent;")

        ly = QVBoxLayout(self)
        ly.setContentsMargins(0, 4, 0, 8)
        ly.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(10)
        self._title_lbl = QLabel(t("models.translation"))
        self._title_lbl.setStyleSheet(
            f"color: {theme.TEXT_PRIMARY}; font-size: 13px; font-weight: 600; background: transparent;")
        head.addWidget(self._title_lbl)
        head.addStretch()
        ly.addLayout(head)

        from thundertalk.core.runtime import status
        self._subtitle_lbl = QLabel(t("models.translation_subtitle") + "  " + status())
        self._subtitle_lbl.setWordWrap(True)
        self._subtitle_lbl.setStyleSheet(
            f"color: {theme.TEXT_MUTED}; font-size: 12px; background: transparent;")
        ly.addWidget(self._subtitle_lbl)
        ly.addSpacing(4)

        controls = QHBoxLayout()
        controls.setSpacing(12)
        self._segment = SegmentedControl(self._modes(), "off")
        self._segment.changed.connect(self._on_mode_clicked)
        controls.addWidget(self._segment)
        controls.addStretch()
        self._into_lbl = QLabel(t("models.translate_into"))
        self._into_lbl.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: 12px; background: transparent;")
        controls.addWidget(self._into_lbl)

        self._target_combo = QComboBox()
        self._target_combo.setFixedHeight(34)
        self._target_combo.setMinimumWidth(180)
        theme.style_combo(self._target_combo)
        for code, display in TRANSLATION_TARGETS_NEW:
            self._target_combo.addItem(display, code)
        self._target_combo.currentIndexChanged.connect(self._on_target_changed)
        controls.addWidget(self._target_combo)
        ly.addLayout(controls)

        self._warning = QLabel(t("models.review_needs_asr"))
        self._warning.setStyleSheet(
            f"color: {theme.WARNING}; font-size: 12px; background: transparent; padding-top: 2px;")
        self._warning.setWordWrap(True)
        self._warning.setMinimumWidth(0)
        self._warning.hide()
        ly.addWidget(self._warning)

        # Translator engine status
        self._status_row = QWidget()
        self._status_row.setStyleSheet("background: transparent;")
        sr = QHBoxLayout(self._status_row)
        sr.setContentsMargins(0, 4, 0, 0)
        sr.setSpacing(8)
        self._dot = StatusDot(theme.TEXT_MUTED, 8)
        sr.addWidget(self._dot)
        self._status_label = QLabel("")
        self._status_label.setStyleSheet(
            f"color: {theme.TEXT_SECONDARY}; font-size: 12px; background: transparent;")
        self._status_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        sr.addWidget(self._status_label, stretch=1)
        self._action_btn = theme.make_button("", "secondary", 30, font_px=12)
        self._action_btn.clicked.connect(self.download_translator_clicked)
        self._action_btn.hide()
        sr.addWidget(self._action_btn)
        self._status_row.hide()
        ly.addWidget(self._status_row)

        self._restore_state()

    # ── public API ──
    def refresh_warning(self) -> None:
        mode = self._settings.translation_mode
        target = self._settings.translation_target
        active_id = self._settings.active_model_id
        is_review = (target != "off") and (mode == "review")
        is_asr_active = bool(active_id) and not active_id.startswith("seamless")
        self._warning.setVisible(is_review and not is_asr_active)

    def set_translator_status(self, state: str, message: str = "") -> None:
        """state ∈ {"hidden", "missing", "loading", "ready", "error"}"""
        from thundertalk.core.runtime import status
        self._subtitle_lbl.setText(t("models.translation_subtitle") + "  " + status())
        if state == "hidden":
            self._status_row.hide()
            return
        palette = {
            "missing": (theme.WARNING, False, t("models.translator.missing")),
            "loading": (theme.WARNING, True, t("models.translator.loading")),
            "ready":   (theme.SUCCESS, False, t("models.translator.ready")),
            "error":   (theme.ERROR, False, message or t("models.translator.error")),
        }
        color, pulse, default_msg = palette.get(state, (theme.TEXT_MUTED, False, ""))
        self._dot.set_state(color, pulse)
        self._status_label.setText(message or default_msg)
        self._action_btn.hide()                     # the model's own row above has the download
        self._status_row.show()

    def retranslate(self) -> None:
        self._title_lbl.setText(t("models.translation"))
        self._into_lbl.setText(t("models.translate_into"))
        from thundertalk.core.runtime import status
        self._subtitle_lbl.setText(t("models.translation_subtitle") + "  " + status())
        self._segment.set_options(self._modes())
        self._warning.setText(t("models.review_needs_asr"))

    # ── internals ──
    def _restore_state(self) -> None:
        target = self._settings.translation_target
        mode = self._settings.translation_mode
        if not target or target == "off":
            effective = "off"
        else:
            effective = mode if mode in ("direct", "review") else "direct"
        self._segment.set_current(effective)

        restore_code = target if target and target != "off" else "eng"
        self._target_combo.blockSignals(True)
        for i in range(self._target_combo.count()):
            if self._target_combo.itemData(i) == restore_code:
                self._target_combo.setCurrentIndex(i)
                break
        self._target_combo.blockSignals(False)
        self.refresh_warning()

    def _on_mode_clicked(self, mode: str) -> None:
        if mode == "off":
            self._settings.set("translation_target", "off")
        else:
            current = self._target_combo.currentData() or "eng"
            self._settings.set("translation_target", current)
            self._settings.set("translation_mode", mode)
        self.mode_changed.emit(mode)
        self.target_changed.emit(self._settings.translation_target)
        self.refresh_warning()

    def _on_target_changed(self, idx: int) -> None:
        code = self._target_combo.itemData(idx)
        if not code:
            return
        if self._settings.translation_target != "off":
            self._settings.set("translation_target", code)
            self.target_changed.emit(code)


# ── variant row ──────────────────────────────────────────────────────────

class _NameLabel(QLabel):
    """Asks for its full one-line width and wraps only when the row is narrower,
    so the longest name no longer sets the card's minimum width."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.setWordWrap(True)

    def sizeHint(self):
        hint = super().sizeHint()
        hint.setWidth(self.fontMetrics().horizontalAdvance(self.text()) + 2)
        return hint


class VariantRow(QWidget):
    """One downloadable/activatable build of a model."""

    activate_clicked = Signal(str, str, str, str)  # model_id, path, family, backend
    download_clicked = Signal(str)
    cancel_clicked = Signal(str)
    delete_clicked = Signal(str)

    def __init__(self, info: ModelInfo, active_id: Optional[str],
                 is_recommended: bool, compatible: bool) -> None:
        super().__init__()
        self.info = info
        self._compatible = compatible
        self._loading = False
        self._downloading = False
        self._cancelling = False
        self._hover = False
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setMinimumHeight(66)

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 12, 0, 12)
        row.setSpacing(14)

        # Left: name + badges, blurb underneath
        left = QVBoxLayout()
        left.setSpacing(3)
        left.setContentsMargins(0, 0, 0, 0)
        name_row = QHBoxLayout()
        name_row.setSpacing(8)
        vlabel = _NameLabel(_row_name(info))
        self._vlabel = vlabel
        vlabel.setToolTip(_variant(info))
        vlabel.setFont(theme.font(14, bold=True))
        vlabel.setStyleSheet(
            f"color: {theme.TEXT_PRIMARY if compatible else theme.TEXT_MUTED}; background: transparent;")
        name_row.addWidget(vlabel)
        self._status_badge = None
        self._status_badge_key = "models.experimental" if info.experimental else "models.recommended"
        if info.experimental or (is_recommended and compatible):
            self._status_badge = theme.badge(t(self._status_badge_key) if info.experimental else t("models.best_for_you"),
                                             "muted" if info.experimental else "orange")
            name_row.addWidget(self._status_badge, alignment=Qt.AlignmentFlag.AlignTop)
        name_row.addStretch()
        left.addLayout(name_row)
        self._blurb = QLabel(_blurb(info))
        self._blurb.setStyleSheet(f"color: {theme.TEXT_SECONDARY}; font-size: 13px; background: transparent;")
        self._blurb.setWordWrap(True)
        self._blurb.setMinimumWidth(0)
        self._blurb.setToolTip(_blurb_full(info))
        left.addWidget(self._blurb)
        self._facts = facts_label(_facts(info))
        self._facts.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: 12px; background: transparent;")
        left.addWidget(self._facts)
        tags = language_tags(info.languages, complete=info.languages_complete,
                             hotwords=info.hotword_support, speakers=info.speaker_labels,
                             clone=info.voice_cloning, timestamps=info.timestamps)
        if info.family.startswith("Qwen3-ASR"):
            tags.setToolTip(tags.toolTip() + "\n" + t("models.qwen_dialects"))
        self._facts.setToolTip(_facts_full(info))
        self._tags = tags
        self._left = left
        left.addSpacing(3)
        left.addWidget(tags)
        row.addLayout(left, stretch=1)

        # Right: while downloading, one compact unit in the button's place:
        # status and percent on one line, the bar 6 px under it, Cancel beside.
        self._prog_box = QWidget()
        self._prog_box.setStyleSheet("background: transparent;")
        self._prog_box.setFixedWidth(_PROGRESS_W)
        pb = QVBoxLayout(self._prog_box)
        pb.setContentsMargins(0, 0, 0, 0)
        pb.setSpacing(6)
        line = QHBoxLayout()
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(6)
        self._prog_msg = QLabel("")
        self._prog_pct = QLabel("")
        for lbl, color in ((self._prog_msg, theme.TEXT_SECONDARY), (self._prog_pct, theme.TEXT_PRIMARY)):
            lbl.setFont(_tabular_font(11))
            lbl.setStyleSheet(f"color: {color}; background: transparent;")
        self._prog_msg.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._prog_pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        line.addWidget(self._prog_msg, stretch=1)
        line.addWidget(self._prog_pct)
        pb.addLayout(line)
        self._progress = ThinProgress(4)
        pb.addWidget(self._progress)
        self._prog_box.setFixedHeight(self._prog_box.sizeHint().height())   # compact, centred like the button
        self._cancel_link = QPushButton()
        self._cancel_link.setCursor(Qt.CursorShape.PointingHandCursor)
        self._cancel_link.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; padding: 0; font-size: 12px;"
            f" color: {theme.TEXT_MUTED}; }}"
            f"QPushButton:hover {{ color: {theme.TEXT_PRIMARY}; }}"
            f"QPushButton:disabled {{ color: {theme.TEXT_SUBTLE}; }}")
        self._cancel_link.clicked.connect(lambda: self.cancel_clicked.emit(self.info.id))
        self._set_cancel_text()
        # Bar and Cancel travel together, ending on the buttons' right edge.
        self._dl_unit = QWidget()
        self._dl_unit.setStyleSheet("background: transparent;")
        du = QHBoxLayout(self._dl_unit)
        du.setContentsMargins(0, 0, 0, 0)
        du.setSpacing(10)
        du.addWidget(self._prog_box)
        du.addWidget(self._cancel_link)
        self._dl_unit.setFixedHeight(self._prog_box.height())
        self._dl_unit.hide()
        row.addWidget(self._dl_unit)

        # … spinner for loading …
        self._spinner = Spinner(16, theme.INK)
        self._spinner.hide()
        row.addWidget(self._spinner)

        # … a quiet Delete for a downloaded model (the page decides when) …
        self._del_btn = theme.make_button(t("models.delete"), "ghost", 32, font_px=12)
        self._del_btn.clicked.connect(lambda: self.delete_clicked.emit(self.info.id))
        self._del_btn.hide()

        # … and the action button.
        self._btn = QPushButton()
        self._btn.setFixedHeight(32)
        self._btn.setMinimumWidth(108)
        self._btn.setCursor(Qt.CursorShape.PointingHandCursor)
        # Under the button after a cancelled download: how much of it is already here.
        self._hint = QLabel("")
        self._hint.setFont(_tabular_font(11))
        self._hint.setStyleSheet(f"color: {theme.TEXT_MUTED}; background: transparent;")
        self._hint.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._hint.hide()
        # Delete and the button side by side, the hint right under both: it never widens
        # the column (the card's text keeps its room) and the unit is centred like a button.
        self._action = QWidget()
        self._action.setStyleSheet("background: transparent;")
        self._action.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        al = QVBoxLayout(self._action)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(4)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(14)
        buttons.addStretch()
        buttons.addWidget(self._del_btn)
        buttons.addWidget(self._btn)
        al.addLayout(buttons)
        al.addWidget(self._hint, alignment=Qt.AlignmentFlag.AlignRight)
        row.addWidget(self._action)

        self._update_button(active_id)
        self._btn.clicked.connect(self._on_click)

    def retranslate(self):
        if self._status_badge is not None:
            self._status_badge.setText(t(self._status_badge_key) if self.info.experimental else t("models.best_for_you"))
        info = self.info
        self._del_btn.setText(t("models.delete"))
        self._set_cancel_text()
        self._vlabel.setText(_row_name(info))
        self._vlabel.setToolTip(_variant(info))
        self._facts.setText(_facts(info))
        tags = language_tags(info.languages, complete=info.languages_complete,
                             hotwords=info.hotword_support, speakers=info.speaker_labels,
                             clone=info.voice_cloning, timestamps=info.timestamps)
        if info.family.startswith("Qwen3-ASR"):
            tags.setToolTip(tags.toolTip() + "\n" + t("models.qwen_dialects"))
        self._facts.setToolTip(_facts_full(info))
        self._left.replaceWidget(self._tags, tags)
        self._tags.hide()
        self._tags.deleteLater()
        self._tags = tags
        self._blurb.setToolTip(_blurb_full(info))
        self._blurb.setText(_blurb(info))

    # ── painting ──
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
        if self._hover:
            p.fillRect(self.rect().adjusted(-8, 0, 8, 0), QColor(31, 30, 27, 8))
        p.setPen(theme._BORDER_SUBTLE_C)
        p.drawLine(0, 0, self.width(), 0)          # hairline above each row
        p.end()

    # ── state ──
    def set_delete_state(self, visible: bool, reason: str = "") -> None:
        """Show Delete; disabled with ``reason`` as its tooltip when it can't be used now."""
        visible = visible and not (self._loading or self._downloading)
        self._del_btn.setVisible(visible)
        self._del_btn.setEnabled(not reason)
        self._del_btn.setToolTip(reason)

    def _style(self, kind: str, text: str, enabled: bool, font_px: int = 12) -> None:
        self._btn.setText(text)
        self._btn.setEnabled(enabled)
        self._btn.setStyleSheet(theme.button_qss(kind, 32, font_px))

    def set_loading(self, loading: bool) -> None:
        self._loading = loading
        self._spinner.setVisible(loading)
        if loading:
            self._del_btn.hide()
            self._style("secondary", t("models.btn.loading"), False)

    def _set_cancel_text(self) -> None:
        self._cancel_link.setText(t("models.cancel"))
        f = theme.font()
        f.setPixelSize(12)
        self._cancel_link.setFixedWidth(QFontMetrics(f).horizontalAdvance(self._cancel_link.text()) + 2)

    def set_downloading(self, on: bool) -> None:
        self._downloading = on
        self._cancelling = False
        self._dl_unit.setVisible(on)
        self._cancel_link.setEnabled(True)
        self._btn.setVisible(not on)
        self._action.setVisible(not on)
        if on:
            self._hint.hide()
            self._del_btn.hide()
            self._progress.set_indeterminate(True)
            self._set_status(t("models.connecting"))
        else:
            self._progress.set_indeterminate(False)

    def _set_status(self, text: str, pct: str = "") -> None:
        """One status line over the bar; long text (an install step) is elided, the percent never is."""
        self._prog_pct.setText(pct)
        self._prog_pct.setVisible(bool(pct))
        self._prog_msg.setToolTip(text)
        room = _PROGRESS_W - (self._prog_pct.sizeHint().width() + 6 if pct else 0)
        self._prog_msg.setText(_elide_words(text, self._prog_msg.fontMetrics(), room))

    def set_progress(self, val: int, msg: str) -> None:
        if not self._downloading or self._cancelling:
            return
        if val < 0:
            self._progress.set_indeterminate(True)
            self._set_status(msg)
        elif msg.startswith(("Connecting", "Starting")):
            self._progress.set_indeterminate(True)          # nothing measured yet
            self._set_status(t("models.connecting"))
        else:
            self._progress.set_indeterminate(False)
            self._progress.set_value(val)
            self._set_status(t("models.extracting") if msg.startswith("Extracting") else msg, f"{val}%")

    def set_cancelling(self) -> None:
        self._cancelling = True
        self._set_status(t("models.cancelling"))
        self._cancel_link.setEnabled(False)

    def _update_button(self, active_id: Optional[str],
                       translator_active: Optional[str] = None,
                       mode: str = "off") -> None:
        if self._loading or self._downloading:
            return
        self._hint.hide()
        from thundertalk.core.runtime import needed, restart_needed
        if self.info.backend == "seamless-torch":
            self._blurb.setText(_blurb(self.info))
            if restart_needed():
                self._style("secondary", t("runtime.restart_short"), False)
                return
        downloaded = is_downloaded(self.info.id) and not (self.info.backend == "seamless-torch" and needed())
        is_seamless = self.info.backend == "seamless-torch"
        is_asr_active = (active_id == self.info.id) and not is_seamless
        is_translator_active = (
            translator_active == self.info.id and is_seamless
            and mode in ("direct", "review")
        )

        if self._compatible:
            if mode == "direct" and not is_seamless and downloaded:
                self._style("secondary", t("models.btn.direct_uses_seamless"), False, 11)
                return
            if mode == "off" and is_seamless and downloaded:
                self._style("secondary", t("models.btn.direct_review_only"), False, 11)
                return

        if not self._compatible:
            key = ("models.btn.needs_apple_silicon" if self.info.platform == "apple-silicon"
                   else "models.btn.needs_nvidia")
            self._style("secondary", t(key), False, 11)
        elif is_translator_active:
            self._style("secondary", t("models.btn.translator"), False)
            fg, bg, bd = theme.PASTELS["orange"]
            self._btn.setStyleSheet(
                f"QPushButton {{ background: {bg}; color: {fg};"
                f" border: 1px solid {bd}; border-radius: 5px; padding: 0 14px;"
                " font-size: 12px; font-weight: 600; }")
        elif is_asr_active:
            self._style("secondary", t("models.btn.active"), False)
            fg, bg, bd = theme.PASTELS["orange"]
            self._btn.setStyleSheet(
                f"QPushButton {{ background: {bg}; color: {fg};"
                f" border: 1px solid {bd}; border-radius: 5px; padding: 0 14px;"
                " font-size: 12px; font-weight: 600; }")
        elif downloaded:
            self._style("secondary", t("models.btn.activate"), True)
        elif self.info.built_in:
            self._style("secondary", t("apple.btn.setup"), True)
        elif self.info.download_url:
            kept = partial_download_bytes(self.info.id)
            if kept:                                  # a cancelled download: the next one continues
                self._style("secondary", t("models.btn.resume"), True)
                total = max(self.info.size_mb * 1_000_000, kept)
                self._hint.setText(t("models.partial").format(done=_fmt_bytes(kept), total=_fmt_bytes(total)))
                self._hint.show()
            else:
                self._style("secondary", t("models.btn.download"), True)
        else:
            self._style("secondary", t("models.btn.coming_soon"), False, 11)

    def _on_click(self) -> None:
        if self._downloading:
            self.cancel_clicked.emit(self.info.id)
            return
        from thundertalk.core.runtime import needed
        if is_downloaded(self.info.id) and not (self.info.backend == "seamless-torch" and needed()):
            path = get_model_path(self.info.id)
            if path:
                self.activate_clicked.emit(
                    self.info.id, path, self.info.family, self.info.backend)
        elif self.info.built_in:
            from thundertalk.core import apple_speech
            apple_speech.open_dictation_settings()
        elif self.info.download_url:
            self.download_clicked.emit(self.info.id)

    def download_done(self, active_id: Optional[str], translator_active: Optional[str] = None,
                      mode: str = "off") -> None:
        self.set_downloading(False)
        self._update_button(active_id, translator_active, mode)

    def refresh(self, active_id: Optional[str], translator_active: Optional[str] = None,
                mode: str = "off") -> None:
        self._update_button(active_id, translator_active, mode)


# ── family card ──────────────────────────────────────────────────────────

class FamilyCard(theme.Card):
    """Card for one model family containing its variant rows."""

    activate_clicked = Signal(str, str, str, str)
    download_clicked = Signal(str)
    cancel_clicked = Signal(str)
    delete_clicked = Signal(str)

    def __init__(self, family: str, variants: list[ModelInfo], active_id: Optional[str]) -> None:
        super().__init__(radius=theme.RADIUS_CARD)
        self._family = family
        self._rows: dict[str, VariantRow] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 12)
        layout.setSpacing(10)

        self._title_key = f"models.group.{family}"            # our groups have a text, a family its own name
        top = QHBoxLayout()
        top.setSpacing(10)
        name = self._name = QLabel(self._title())
        name.setFont(theme.font_serif(20))
        name.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; background: transparent;")
        top.addWidget(name)
        top.addStretch()
        layout.addLayout(top)

        rec_id = get_recommended_id(_BEST_FAMILY)        # one pick on the page
        for v in variants:
            row = VariantRow(v, active_id, is_recommended=(v.id == rec_id and family != "best"),
                             compatible=is_variant_compatible(v))
            row.activate_clicked.connect(self.activate_clicked)
            row.download_clicked.connect(self.download_clicked)
            row.cancel_clicked.connect(self.cancel_clicked)
            row.delete_clicked.connect(self.delete_clicked)
            layout.addWidget(row)
            self._rows[v.id] = row

    def _title(self) -> str:
        text = t(self._title_key)
        return self._family if text == self._title_key else text

    def retranslate(self) -> None:
        self._name.setText(self._title())
        for row in self._rows.values():
            row.retranslate()

    def add_after(self, model_id: str, row_layout) -> None:
        """An option that belongs to one model, right under its row."""
        layout = self.layout()
        layout.insertLayout(layout.indexOf(self._rows[model_id]) + 1, row_layout)

    def add_option_widget(self, widget) -> None:
        """Append a per-family block below the variant rows (e.g. translation settings)."""
        layout = self.layout()
        layout.addSpacing(2)
        layout.addWidget(theme.separator())
        layout.addWidget(widget)

    def add_option_row(self, row_layout) -> None:
        """Append a per-family option row (e.g. a feature toggle)."""
        layout = self.layout()
        layout.addSpacing(2)
        layout.addWidget(theme.separator())
        layout.addLayout(row_layout)

    def get_row(self, model_id: str) -> Optional[VariantRow]:
        return self._rows.get(model_id)

    def refresh(self, active_id: Optional[str], translator_active: Optional[str] = None,
                mode: str = "off") -> None:
        for row in self._rows.values():
            row.refresh(active_id, translator_active, mode)


# ── hardware strip ───────────────────────────────────────────────────────

class _HardwareCard(theme.Card):
    def __init__(self) -> None:
        super().__init__(radius=14)
        self.setFixedHeight(66)
        ly = QHBoxLayout(self)
        ly.setContentsMargins(66, 10, 18, 10)
        ly.setSpacing(12)
        col = QVBoxLayout()
        col.setSpacing(2)
        self._main = QLabel(t("models.detecting_hw"))
        self._main.setStyleSheet(
            f"color: {theme.TEXT_PRIMARY}; font-size: 13px; font-weight: 600; background: transparent;")
        col.addWidget(self._main)
        self._sub = QLabel("")
        self._sub.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: 12px; background: transparent;")
        col.addWidget(self._sub)
        ly.addLayout(col, stretch=1)

    def set_info(self, hw, mlx: bool) -> None:
        if hw is None:
            self._main.setText("—")
            return
        self._main.setText(hw.cpu if hw.cpu != "Unknown" else hw.platform_tag.title())
        bits = []
        if hw.memory_gb:
            bits.append(t("models.hw.ram").format(gb=f"{hw.memory_gb:.0f}"))
        if mlx:
            bits.append(t("models.hw.mlx_ready"))
        elif hw.platform_tag == "nvidia":
            bits.append(t("models.hw.nvidia"))
        else:
            bits.append(t("models.hw.cpu_mode"))
        if hw.gpu and hw.gpu != "Unknown" and hw.gpu != hw.cpu:
            bits.append(hw.gpu)
        self._sub.setText("  ·  ".join(bits))
        self.update()

    def paintEvent(self, ev) -> None:
        super().paintEvent(ev)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        disc = QRectF(18, (self.height() - 30) / 2, 30, 30)
        paint_icon(p, "cpu", disc, theme.TEXT_SECONDARY, 1.8)
        p.end()


class _Banner(theme.Card):
    """Dismissible inline message (errors from load/download)."""

    def __init__(self) -> None:
        super().__init__(radius=12, accent=theme.ERROR)
        ly = QHBoxLayout(self)
        ly.setContentsMargins(46, 10, 10, 10)
        ly.setSpacing(10)
        self._label = QLabel("")
        self._label.setWordWrap(True)
        self._label.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; font-size: 12px; background: transparent;")
        ly.addWidget(self._label, stretch=1)
        self._close = theme.make_button(t("models.dismiss"), "ghost", 28, font_px=12)
        self._close.clicked.connect(self.hide)
        ly.addWidget(self._close)
        self.hide()

    def show_message(self, text: str) -> None:
        self._label.setText(text)
        self._close.setText(t("models.dismiss"))
        self.show()

    def paintEvent(self, ev) -> None:
        super().paintEvent(ev)
        p = QPainter(self)
        paint_icon(p, "alert", QRectF(16, (self.height() - 20) / 2, 20, 20), theme.ERROR, 2.0)
        p.end()


# ── page ─────────────────────────────────────────────────────────────────

class ModelsPage(QWidget):
    load_model_signal = Signal(str, str, str, str)  # model_id, path, family, backend
    translation_mode_changed = Signal(str)           # off | direct | review
    speaker_labels_toggled = Signal(bool)            # MOSS: keep S01:/S02: in dictation
    translation_target_changed = Signal(str)         # ISO-639-3 code or "off"
    download_translator_requested = Signal()
    model_download_completed = Signal(str)           # model_id
    download_failed = Signal(str, str)               # model_id, message
    download_cancelled = Signal(str)
    hardware_detected = Signal(object)
    download_started = Signal(str)                   # model_id
    download_progress = Signal(str, int, str)        # model_id, percent (-1 unknown), message
    cloud_changed = Signal()                         # a cloud key / model / voice changed
    model_deleted = Signal(str, str)                 # model_id, "deleted · space freed" message

    def __init__(self, settings=None) -> None:
        super().__init__()
        self._settings = settings
        self.hardware = None
        self._active_model: Optional[str] = None
        self._translator_active: Optional[str] = None
        self._current_mode: str = self._compute_current_mode(settings)
        self._family_cards: dict[str, FamilyCard] = {}
        self._workers: dict[str, DownloadWorker] = {}
        self._mode_card: Optional[TranslationModeCard] = None
        self._studio_source = None                   # () -> id of the model Studio transcribes with

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        scroll, self._layout = column_scroll(spacing=16)
        root.addWidget(scroll)

        self._header = PageHeader(t("models.title"), t("models.subtitle"))
        self._layout.addWidget(self._header)

        self._hw_card = _HardwareCard()
        self._layout.addWidget(self._hw_card)

        self._tabs = SegmentedControl(self._tab_labels(), "dictation")
        self._tabs.changed.connect(self.show_tab)
        self._layout.addWidget(self._tabs, alignment=Qt.AlignmentFlag.AlignLeft)
        self._scroll = scroll

        self._banner = _Banner()
        self._layout.addWidget(self._banner)

        if self._settings is not None:
            self._mode_card = TranslationModeCard(self._settings)
            self._mode_card.mode_changed.connect(self.translation_mode_changed)
            self._mode_card.target_changed.connect(self.translation_target_changed)
            self._mode_card.download_translator_clicked.connect(self.download_translator_requested)
            self._mode_card.mode_changed.connect(self._on_mode_changed)

        refresh_system_models()
        best = get_recommended_id(_BEST_FAMILY)
        every = [m for group in get_families().values() for m in group]
        groups = {"best": [m for m in every if m.id == best]}
        for m in every:                                      # then by family, versions together
            if m.id != best:
                groups.setdefault("translate" if m.backend == "seamless-torch" else _group(m), []).append(m)
        for family, variants in groups.items():
            if not variants:
                continue
            card = FamilyCard(family, variants, self._active_model)
            card.activate_clicked.connect(self._on_activate)
            card.download_clicked.connect(self._on_download_requested)
            card.cancel_clicked.connect(self._on_cancel)
            card.delete_clicked.connect(self._on_delete_requested)
            moss = next((m.id for m in variants if m.id.startswith("moss-transcribe")), None)
            if moss and self._settings is not None:
                row, _ = theme.setting_row(t("models.moss.labels"), t("models.moss.labels_desc"))
                tg = theme.ToggleSwitch(bool(self._settings.get("moss_speaker_labels")))
                tg.toggled_signal.connect(self._on_speaker_labels_toggled)
                row.addWidget(tg)
                row.setContentsMargins(18, 0, 0, 12)
                card.add_after(moss, row)
            self._layout.addWidget(card)
            self._family_cards[family] = card
            if family == "translate" and self._mode_card is not None:
                card.add_option_widget(self._mode_card)      # how translation is used, inside its model's card

        self._cloud_card = None
        if self._settings is not None:
            from thundertalk.ui.pages.cloud_card import CloudCard
            self._cloud_card = CloudCard(self._settings)
            self._cloud_card.use_for_dictation.connect(self._on_cloud_dictation)
            self._cloud_card.changed.connect(self.cloud_changed)
            self._layout.addWidget(self._cloud_card)

        self._layout.addStretch()
        self._sync_delete_buttons()
        self.show_tab("dictation")

        self._hw_worker = _HardwareWorker()
        self._hw_worker.detected.connect(self._on_hw_detected)
        self._hw_worker.start()

    # ── tabs ──
    _tab_keys = ("dictation", "translate", "cloud")

    def _tab_labels(self) -> list[tuple[str, str]]:
        return [(k, t(f"models.tab.{k}")) for k in self._tab_keys]

    def show_tab(self, key: str) -> None:
        self._tabs.set_current(key)
        for name, card in self._family_cards.items():
            card.setVisible(("translate" if name == "translate" else "dictation") == key)
        if self._cloud_card is not None:
            self._cloud_card.setVisible(key == "cloud")
        self._scroll.verticalScrollBar().setValue(0)

    def wait_background(self, timeout_ms: int = 5000) -> None:
        """Block until the hardware probe thread has finished (tests / shutdown)."""
        self._hw_worker.wait(timeout_ms)
        if self._cloud_card is not None:
            self._cloud_card.wait()

    def _on_cloud_dictation(self, model_id: str) -> None:
        if not self.activate_model(model_id):
            self._banner.show_message(t("cloud.not_ready"))

    # ── hardware ──
    def _on_hw_detected(self, hw) -> None:
        self.hardware = hw
        self.hardware_detected.emit(hw)
        from thundertalk.core.asr import _IS_APPLE_SILICON
        self._hw_card.set_info(hw, bool(_IS_APPLE_SILICON))

    # ── activation ──
    def _on_activate(self, model_id: str, path: str, family: str, backend: str) -> None:
        self._banner.hide()
        self.load_model_signal.emit(model_id, path, family, backend)

    def _on_speaker_labels_toggled(self, enabled: bool) -> None:
        if self._settings is not None:
            self._settings.set("moss_speaker_labels", enabled)
        self.speaker_labels_toggled.emit(bool(enabled))

    @staticmethod
    def _compute_current_mode(settings) -> str:
        if settings is None:
            return "off"
        target = settings.translation_target
        mode = settings.translation_mode
        if not target or target == "off":
            return "off"
        return mode if mode in ("direct", "review") else "direct"

    def _on_mode_changed(self, mode: str) -> None:
        self._current_mode = mode
        self._refresh_all_rows()

    def _refresh_all_rows(self) -> None:
        for card in self._family_cards.values():
            card.refresh(self._active_model, self._translator_active, self._current_mode)
        self._sync_delete_buttons()

    # ── delete ──
    def set_studio_source(self, source) -> None:
        """``source()``: the id of the model Studio transcribes with ("" for none)."""
        self._studio_source = source

    def _studio_model(self) -> str:
        try:
            return (self._studio_source() or "") if self._studio_source else ""
        except Exception:
            return ""

    def _dictation_ids(self) -> set[str]:
        """Models dictation and translation use: never deletable from this page."""
        ids = {self._active_model, self._translator_active}
        if self._settings is not None:
            ids.add(self._settings.active_model_id)
        if self._current_mode != "off":                 # the translator loads on demand
            ids.update(m.id for m in BUILTIN_MODELS if m.backend == "seamless-torch")
        return {i for i in ids if i}

    def _in_use_ids(self) -> set[str]:
        return (self._dictation_ids() | {self._studio_model()}) - {""}

    def _delete_block(self, model_id: str) -> str:
        """Why ``model_id`` can't be deleted right now ("" when it can)."""
        row = self._find_row(model_id)
        if model_id in self._workers or DownloadWorker.is_running(model_id):
            return t("models.delete.downloading")
        if model_id in self._dictation_ids():
            return t("models.delete.in_use")
        if model_id == self._studio_model():
            return t("models.delete.studio")
        if busy_reason(model_id) == "updating":
            return t("models.delete.updating")
        if (row is not None and row._loading) or busy_reason(model_id) or model_id in loaded_model_ids():
            return t("models.delete.busy")
        return ""

    def _sync_delete_buttons(self) -> None:
        shown = self._dictation_shown()
        for card in self._family_cards.values():
            for mid, row in card._rows.items():
                info = row.info
                if info.built_in or not info.download_url or not (is_downloaded(mid) or has_files(mid)):
                    row.set_delete_state(False)          # a cancelled download's files can go too
                elif mid in shown:
                    row.set_delete_state(False)          # its button already says "In use"
                else:
                    row.set_delete_state(True, self._delete_block(mid))

    def _dictation_shown(self) -> set[str]:
        """Rows whose main button already shows them in use (dictation or translator)."""
        ids = {self._active_model}
        if self._current_mode in ("direct", "review"):
            ids.add(self._translator_active)
        return {i for i in ids if i}

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        self._sync_delete_buttons()                   # Studio may have picked another model meanwhile

    def _on_delete_requested(self, model_id: str) -> None:
        from thundertalk.core.models import ModelInUse, find
        from thundertalk.ui.styled_dialog import StyledDialog
        info = find(model_id)
        if info is None or self._delete_block(model_id):
            self._sync_delete_buttons()
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            size = model_disk_bytes(model_id)
        except Exception:
            size = info.size_mb * 1_000_000
        finally:
            QApplication.restoreOverrideCursor()
        ok = StyledDialog.confirm(
            self.window(),
            title=t("models.delete_title").format(name=info.name),
            body=t("models.delete_body").format(variant=_variant(info), size=_fmt_bytes(size)),
            accept_label=t("models.delete"),
            cancel_label=t("models.cancel"),
            destructive=True,
        )
        if not ok or self._delete_block(model_id):      # something may have started using it meanwhile
            self._sync_delete_buttons()
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            freed = delete_model(model_id, in_use=self._in_use_ids())
        except Exception as exc:
            print(f"[Models] Delete of {model_id} failed: {type(exc).__name__}")
            msg = t("models.delete.busy") if isinstance(exc, ModelInUse) else str(exc)[:240]
            self._banner.show_message(t("models.delete_failed").format(name=info.name, err=msg))
            freed = None
        finally:
            QApplication.restoreOverrideCursor()
        self._refresh_all_rows()
        if freed is not None:
            print(f"[Models] Deleted {model_id}, freed {_fmt_bytes(freed)}")
            self.model_deleted.emit(model_id, t("models.deleted").format(name=info.name, size=_fmt_bytes(freed)))

    def _subtitle(self) -> str:
        """One sentence of what is true: the model in use, else the general line."""
        from thundertalk.core.models import find
        info = find(self._active_model) if self._active_model else None
        if info is None:
            return t("models.subtitle")
        return t("models.subtitle.in_use").format(name=info.name)

    def set_active_model(self, model_id: Optional[str]) -> None:
        self._active_model = model_id
        self._header.set_subtitle(self._subtitle())
        self._refresh_all_rows()
        if self._cloud_card is not None:
            self._cloud_card.refresh(model_id)
        if self._mode_card is not None:
            self._mode_card.refresh_warning()

    def set_translator_active(self, model_id: Optional[str]) -> None:
        self._translator_active = model_id
        self._refresh_all_rows()

    def set_loading(self, model_id: str, loading: bool) -> None:
        row = self._find_row(model_id)
        if row:
            row.set_loading(loading)
            if not loading:
                row.refresh(self._active_model, self._translator_active, self._current_mode)
        self._sync_delete_buttons()

    def set_translator_status(self, state: str, message: str = "") -> None:
        if self._mode_card is not None:
            self._mode_card.set_translator_status(state, message)

    def show_load_error(self, msg: str) -> None:
        self._banner.show_message(msg)

    # ── downloads ──
    def is_downloading(self, model_id: str) -> bool:
        return model_id in self._workers

    def _on_download_requested(self, model_id: str) -> None:
        """Row clicked Download: confirm very large downloads first."""
        info = next((m for m in BUILTIN_MODELS if m.id == model_id), None)
        if info is None:
            return
        # Resume continues a download already confirmed once: no second "Large download" prompt.
        if info.size_mb >= _BIG_DOWNLOAD_MB and not is_downloaded(model_id) \
                and not partial_download_bytes(model_id):
            from thundertalk.ui.styled_dialog import StyledDialog
            ok = StyledDialog.confirm(
                self.window(),
                title=t("models.big_download_title"),
                body=t("models.big_download_body").format(
                    name=info.name, size=_fmt_size(info.size_mb)),
                accept_label=t("models.big_download_go"),
                cancel_label=t("models.cancel"),
            )
            if not ok:
                return
        self._on_download(model_id)

    def _on_download(self, model_id: str) -> None:
        """Start (or ignore a duplicate request for) a download."""
        if model_id in self._workers:
            return
        info = next((m for m in BUILTIN_MODELS if m.id == model_id), None)
        if info is None:
            return
        worker = DownloadWorker(info)
        self._workers[model_id] = worker

        row = self._find_row(model_id)
        if row:
            row.set_downloading(True)
            worker.progress.connect(row.set_progress)
        worker.progress.connect(
            lambda p, msg, mid=model_id: self.download_progress.emit(mid, p, msg))
        worker.done.connect(self._download_done)
        worker.error.connect(lambda msg, mid=model_id: self._download_error(mid, msg))
        worker.cancelled.connect(lambda mid=model_id: self._download_cancelled(mid))
        # Only drop our reference once the OS thread has fully exited.
        worker.finished.connect(lambda mid=model_id, w=worker: self._forget_download(mid, w))
        worker.start()
        self.download_started.emit(model_id)

    def _forget_download(self, model_id: str, worker: DownloadWorker) -> None:
        if self._workers.get(model_id) is worker:
            self._workers.pop(model_id, None)
        self._sync_delete_buttons()

    # Public API used by the onboarding flow and app-level automation.
    quitting = False

    def start_download(self, model_id: str) -> None:
        self._on_download(model_id)

    def is_downloading(self, model_id: str = "") -> bool:
        return model_id in self._workers if model_id else bool(self._workers)

    def cancel_download(self, model_id: str) -> None:
        self._on_cancel(model_id)

    def activate_model(self, model_id: str) -> bool:
        """Load an already-downloaded model (or a configured cloud model).
        Returns False if it isn't ready."""
        from thundertalk.core.models import find
        info = find(model_id)
        if info is None or not is_downloaded(model_id):
            return False
        path = get_model_path(model_id)
        if not path:
            return False
        self._on_activate(info.id, path, info.family, info.backend)
        return True

    def _on_cancel(self, model_id: str) -> None:
        worker = self._workers.get(model_id)
        row = self._find_row(model_id)
        if worker is not None:
            worker.cancel()
        if row is not None:
            row.set_cancelling()

    def _find_row(self, model_id: str) -> Optional[VariantRow]:
        for card in self._family_cards.values():
            row = card.get_row(model_id)
            if row:
                return row
        return None

    def _download_done(self, model_id: str) -> None:
        row = self._find_row(model_id)
        if row:
            row.download_done(self._active_model, self._translator_active, self._current_mode)
        self._sync_delete_buttons()
        from thundertalk.core.runtime import restart_needed
        if model_id == "seamless-m4t-v2-large" and restart_needed():
            self._banner.show_message(t("runtime.restart"))
            if self._mode_card:
                self._mode_card.retranslate()
            return
        self.model_download_completed.emit(model_id)

    def _download_cancelled(self, model_id: str) -> None:
        worker = self._workers.get(model_id)
        if worker is not None:
            worker.wait()
            self._workers.pop(model_id, None)
        self.download_cancelled.emit(model_id)
        row = self._find_row(model_id)
        if row:
            row.download_done(self._active_model, self._translator_active, self._current_mode)

    def _download_error(self, model_id: str, msg: str) -> None:
        row = self._find_row(model_id)
        if row:
            row.download_done(self._active_model, self._translator_active, self._current_mode)
        self._banner.show_message(t("models.download_failed").format(err=msg[:240]))
        self.download_failed.emit(model_id, msg)

    def cancel_all_downloads(self) -> None:
        for w in list(self._workers.values()):
            w.cancel()

    def shutdown_downloads(self) -> None:
        """Cancel transfers and keep QThreads alive until they finish on quit."""
        self.quitting = True           # not the user's cancel: the download resumes next launch
        self.cancel_all_downloads()
        for worker in list(self._workers.values()):
            worker.wait()
        self.wait_background()

    def retranslate(self) -> None:
        for card in self._family_cards.values():
            card.retranslate()
        self._tabs.set_options(self._tab_labels())
        self._refresh_all_rows()
        self._header.set_title(t("models.title"))
        self._header.set_subtitle(self._subtitle())
        if self._mode_card is not None:
            self._mode_card.retranslate()
