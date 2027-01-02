"""First-run setup: language → model → permissions → what it does → try it → done.

A full-window overlay (child of the main window's central widget): what to do on the
left, a moving picture of it on the right (ui/setup_art.py). Every step reflects the
real system state: permissions are polled live and the model really downloads. The
download never holds anyone up. It runs on behind the other steps, on a line along the
bottom, and carries on after setup is closed (``pending_model`` resumes it next launch).

Emits ``finished(completed)``; ``onboarding_done`` and ``onboarding_step`` are saved here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from thundertalk.core import i18n
from thundertalk.core import state as st
from thundertalk.core.i18n import t
from thundertalk.core.models import BUILTIN_MODELS, find, is_downloaded
from thundertalk.ui import motion, theme
from thundertalk.ui.icons import paint_icon
from thundertalk.ui.keys import display_combo
from thundertalk.ui.setup_art import SetupArt
from thundertalk.ui.voice_sample import VoiceSample
from thundertalk.ui.widgets import BrandMark, ThinProgress, paint_canvas, quiet_scroll

if TYPE_CHECKING:
    from thundertalk.core.settings import Settings
    from thundertalk.core.state import AppState
    from thundertalk.ui.pages.models_page import ModelsPage

LANGUAGE, MODEL, PERMISSIONS, TOUR, TRY, VOICE, DONE = range(7)
_LAST = DONE
_TOUR = ("dictate", "mine", "files", "voices")
_TOUR_MS = 5200


def _fmt_size(mb: int) -> str:
    return f"{mb / 1000:.1f} GB" if mb >= 1000 else f"{mb} MB"


def recommended_model(hardware=None):
    """ThunderTalk's tuned Qwen3-ASR-0.6B (8-bit MLX) on Apple Silicon: the
    most accurate and fastest dictation model in the standard eval. Intel
    Macs, 8 GB Macs and installs without MLX get Qwen3-ASR-0.6B ONNX int8
    (CPU, half the memory)."""
    from thundertalk.core import asr
    from thundertalk.core.models import TUNED_QWEN_ID, detect_hardware, tuned_fits
    hw = hardware or detect_hardware()
    if asr._MLX_AVAILABLE is not None:
        mlx_ok = asr._IS_APPLE_SILICON and asr._MLX_AVAILABLE
    else:                               # not checked yet: look, don't import (slow)
        from importlib.util import find_spec
        mlx_ok = asr._IS_APPLE_SILICON and all(find_spec(n) for n in ("mlx", "mlx_qwen3_asr"))
    rid = TUNED_QWEN_ID if mlx_ok and tuned_fits(hw) else "qwen3-asr-06b-int8"
    return next(m for m in BUILTIN_MODELS if m.id == rid)


# Worth offering for dictation, best first. Everything else (other builds, cloud models)
# stays on the Models page, for after setup.
_CHOICES = ("qwen3-asr-06b-tuned-mlx", "qwen3-asr-06b-int8", "cohere-transcribe-2-8bit-mlx",
            "cohere-transcribe-2-nano-8bit-mlx", "qwen3-asr-17b-mlx", "sensevoice-small-int8",
            "parakeet-tdt-06b-v3-int8", "apple-speech")


def model_choices(recommended) -> list:
    """The recommended model first, then the others that run well on this Mac."""
    mlx = not recommended.runs_on_cpu
    out = [recommended]
    for m in BUILTIN_MODELS:
        if m.id not in _CHOICES or m.id == recommended.id:
            continue
        if m.built_in:
            if not is_downloaded(m.id):           # macOS has no on-device language here
                continue
        elif (not m.runs_on_cpu and not mlx) or (m.id == "qwen3-asr-06b-int8" and mlx):
            continue
        out.append(m)
    return out[:1] + sorted(out[1:], key=lambda m: _CHOICES.index(m.id))


def _model_line(m) -> str:
    parts = [t("onb.model.builtin") if m.built_in else _fmt_size(m.size_mb),
             f"{m.language_count} {t('models.languages')}"]
    if not m.supports_chinese:
        parts.append(t("onb.model.no_chinese"))
    if not m.built_in and is_downloaded(m.id):
        parts.append(t("onb.model.fact.here"))
    return " · ".join(parts)


def _download_failure_key(message: str) -> str:
    message = message.lower()
    if any(part in message for part in ("no space left", "disk full", "errno 28", "curl: (23)")):
        return "onb.model.disk_full"
    return "onb.model.failed"


# ── small pieces ─────────────────────────────────────────────────────────

class _Steps(QWidget):
    """One short rule per step; the current one fills in."""

    def __init__(self) -> None:
        super().__init__()
        self._cur, self._fill = 0, 1.0
        self.setFixedSize(DONE * 32, 8)
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    def set_current(self, i: int) -> None:
        forward = i > self._cur
        self._cur = i
        self._fill = 0.0 if forward and motion.enabled() else 1.0
        if self._fill < 1.0:
            self._timer.start()
        self.update()

    def _tick(self) -> None:
        self._fill = min(1.0, self._fill + 0.04)
        if self._fill >= 1.0:
            self._timer.stop()
        self.update()

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        for i in range(DONE):
            p.fillRect(QRectF(i * 32, 2, 26, 3), theme.wash(34))
            k = 1.0 if i < self._cur else motion.ease(self._fill) if i == self._cur else 0.0
            p.fillRect(QRectF(i * 32, 2, 26 * k, 3), QColor(theme.INK))
        p.end()


class _Option(QAbstractButton):
    """A large single choice: name, a line under it, and a ring that fills."""

    def __init__(self, title: str, sub: str, tag: str = "", height: int = 72) -> None:
        super().__init__()
        self._title, self._sub, self._tag = title, sub, tag
        self.setText(title)
        self.setAccessibleName(", ".join(x for x in (title, tag, sub) if x))
        self.setCheckable(True)
        self.setAutoExclusive(True)
        self.setFixedHeight(height)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        on = self.isChecked()
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setBrush(QColor(theme.BG_CARD))
        p.setPen(QPen(QColor(theme.INK), 2) if on else
                 QPen(theme._BORDER_STRONG_C if self.underMouse() or self.hasFocus() else theme._BORDER_DEFAULT_C, 1))
        p.drawRoundedRect(r, 10, 10)
        p.setPen(QColor(theme.TEXT_PRIMARY))
        p.setFont(theme.font_serif(18 if self.height() >= 72 else 15))
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        top = self.height() / 2 - 24
        p.drawText(QRectF(20, top, r.width() - 80, 26), left, self._title)
        if self._tag:
            x = 20 + p.fontMetrics().horizontalAdvance(self._title) + 10
            p.setFont(theme.font(11, bold=True))
            p.setPen(QColor(theme.ACCENT_ORANGE_HOVER))
            p.drawText(QRectF(x, top, r.width() - 60 - x, 26), left, self._tag)
        p.setPen(QColor(theme.TEXT_MUTED))
        p.setFont(theme.font(12))
        p.drawText(QRectF(20, top + 27, r.width() - 80, 20), left, self._sub)
        ring = QRectF(r.right() - 40, r.center().y() - 10, 20, 20)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(theme.INK), 6) if on else QPen(theme._BORDER_STRONG_C, 1.5))
        inset = 3 if on else 1
        p.drawEllipse(ring.adjusted(inset, inset, -inset, -inset))
        p.end()


class _TourItem(QAbstractButton):
    """A feature: its name, and one sentence while it is the one being shown."""

    def __init__(self, key: str) -> None:
        super().__init__()
        self._key = key
        self.setCheckable(True)
        self.setAutoExclusive(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFixedHeight(66)
        self.retranslate()

    def retranslate(self) -> None:
        self.setText(t(f"onb.tour.{self._key}.title"))
        self.setAccessibleName(self.text() + ". " + t(f"onb.tour.{self._key}.sub"))
        self.update()

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        on = self.isChecked()
        p.fillRect(QRectF(0, 4, 3, self.height() - 8), QColor(theme.INK) if on else theme.wash(30))
        p.setFont(theme.font_serif(16))
        p.setPen(QColor(theme.TEXT_PRIMARY if on or self.underMouse() or self.hasFocus() else theme.TEXT_MUTED))
        flags = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        p.drawText(QRectF(18, 8, self.width() - 18, 24), flags, self.text())
        p.setFont(theme.font(12))
        p.setPen(QColor(theme.TEXT_SECONDARY if on else theme.TEXT_SUBTLE))
        p.drawText(QRectF(18, 34, self.width() - 18, 22), flags, t(f"onb.tour.{self._key}.sub"))
        p.end()


class _DownloadLine(QWidget):
    """The model's progress along the bottom of every step: seen, never in the way."""

    action = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(48)
        ly = QHBoxLayout(self)
        ly.setContentsMargins(28, 0, 20, 0)
        ly.setSpacing(14)
        self.label = QLabel("")
        ly.addWidget(self.label)
        self.bar = ThinProgress(4, theme.ACCENT_ORANGE)
        ly.addWidget(self.bar, stretch=1)
        self.gap = QWidget()
        ly.addWidget(self.gap, stretch=1)
        self.amount = QLabel("")
        self.amount.setFont(theme.font_mono(11))
        self.amount.setStyleSheet(f"color: {theme.TEXT_MUTED}; background: transparent;")
        ly.addWidget(self.amount)
        self.button = theme.make_button("", "ghost", 30, font_px=12)
        self.button.clicked.connect(self.action)
        ly.addWidget(self.button)
        self.hide()

    def show_state(self, text: str, color: str, bar: bool, button: str = "") -> None:
        self.label.setText(text)
        self.label.setStyleSheet(f"color: {color}; font-size: 12px; background: transparent;")
        self.bar.setVisible(bar)
        self.gap.setVisible(not bar)
        self.amount.setVisible(bar)
        self.button.setText(button)
        self.button.setVisible(bool(button))
        self.show()

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.BG_BASE))
        p.setPen(QPen(theme._BORDER_DEFAULT_C, 1))
        p.drawLine(0, 0, self.width(), 0)
        p.end()


class _PermRow(theme.Card):
    action = Signal()
    reset = Signal()

    def __init__(self, icon: str, title: str, why: str) -> None:
        super().__init__(radius=8)
        self._icon = icon
        self.setFixedHeight(76)
        ly = QHBoxLayout(self)
        ly.setContentsMargins(60, 12, 16, 12)
        ly.setSpacing(14)
        col = QVBoxLayout()
        col.setSpacing(3)
        self._title = QLabel(title)
        self._title.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; font-size: 14px; font-weight: 700; background: transparent;")
        self._why = QLabel(why)
        self._why.setWordWrap(True)
        self._why.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: 12px; background: transparent;")
        col.addWidget(self._title)
        col.addWidget(self._why)
        ly.addLayout(col, stretch=1)

        self._granted = theme.badge(t("onb.perm.granted"), "green", upper=True)
        self._granted.setFixedHeight(24)
        ly.addWidget(self._granted)
        self._btn = theme.make_button("", "primary", 32, font_px=12)
        self._btn.setMinimumWidth(84)
        self._btn.clicked.connect(self.action)
        ly.addWidget(self._btn)
        self._reset_btn = theme.make_button(t("onb.perm.reset"), "secondary", 32, font_px=12)
        self._reset_btn.clicked.connect(self.reset)
        ly.addWidget(self._reset_btn)
        self._reset_btn.hide()
        self._is_granted = False
        self.set_state(False, t("onb.perm.allow"))

    def set_state(self, granted: bool, button_text: str) -> None:
        self._is_granted = granted
        self._granted.setVisible(granted)
        self._btn.setVisible(not granted)
        self._btn.setText(button_text)
        self.update()

    def retranslate(self, title: str, why: str) -> None:
        self._granted.setText(t("onb.perm.granted"))
        self._reset_btn.setText(t("onb.perm.reset"))
        self._title.setText(title)
        self._why.setText(why)

    def paintEvent(self, ev) -> None:
        super().paintEvent(ev)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        col = QColor(theme.SUCCESS if self._is_granted else theme.TEXT_PRIMARY)
        paint_icon(p, self._icon, QRectF(20, (self.height() - 24) / 2, 24, 24), col, 1.9)
        p.end()


def _title(text: str = "", size: int = 32) -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(theme.font_display(size))
    lbl.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; background: transparent;")
    lbl.setContentsMargins(0, 0, 0, 6)
    lbl.setWordWrap(True)
    return lbl


def _sub(text: str = "", px: int = 14, color: str | None = None) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(f"color: {color or theme.TEXT_SECONDARY}; font-size: {px}px; background: transparent;")
    lbl.setWordWrap(True)
    return lbl


def _page() -> tuple[QWidget, QVBoxLayout]:
    w = QWidget()
    ly = QVBoxLayout(w)
    ly.setContentsMargins(0, 0, 0, 0)
    ly.setSpacing(8)
    ly.addStretch(1)
    return w, ly


# ── overlay ──────────────────────────────────────────────────────────────

class OnboardingOverlay(QWidget):
    finished = Signal(bool)            # completed?

    def __init__(self, parent: QWidget, settings: "Settings", state: "AppState",
                 models_page: Optional["ModelsPage"] = None) -> None:
        super().__init__(parent)
        self._settings = settings
        self._state = state
        self._models = models_page
        self._first_run = not settings.get("onboarding_done")
        self._step = LANGUAGE
        self._hardware = getattr(models_page, "hardware", None)
        self._best = recommended_model(self._hardware)
        self._rec = self._best           # the model to use: the recommended one, or the one they picked
        if self._first_run:
            self._rec = find(settings.get("pending_model") or "") or self._rec
        self._picked = self._rec is not self._best       # their own choice, not ours
        self._failure_key = "onb.model.failed"
        self._trial_succeeded = False
        self._dl_phase = "idle"          # idle | downloading | cancelling | failed
        self._mic_prompted = self._acc_prompted = False
        self._closing = False
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        panes = QHBoxLayout()
        panes.setSpacing(0)
        outer.addLayout(panes, stretch=1)

        left = QWidget()
        panes.addWidget(left, stretch=54)
        self._art = SetupArt()
        panes.addWidget(self._art, stretch=46)
        row = QHBoxLayout(left)
        row.setContentsMargins(52, 52, 44, 30)
        column = QWidget()
        column.setMaximumWidth(480)
        row.addStretch(1)
        row.addWidget(column, stretch=100)
        row.addStretch(1)
        ly = QVBoxLayout(column)
        ly.setContentsMargins(0, 0, 0, 0)
        ly.setSpacing(0)
        self._dots = _Steps()
        ly.addWidget(self._dots)

        self._stack = QStackedWidget()
        self._stack.setStyleSheet("background: transparent;")
        for build in (self._build_language, self._build_model, self._build_permissions,
                      self._build_tour, self._build_try, self._build_voice, self._build_done):
            self._stack.addWidget(build())
        ly.addWidget(self._stack, stretch=1)

        foot = QHBoxLayout()
        foot.setSpacing(6)
        self._back = theme.make_button("", "ghost", 42)
        self._back.clicked.connect(self._on_back)
        foot.addWidget(self._back)
        self._skip = theme.make_button("", "ghost", 42)
        self._skip.clicked.connect(lambda: self._finish(False))
        foot.addWidget(self._skip)
        foot.addStretch()
        self._next = theme.make_button("", "primary", 44, font_px=14)
        self._next.setMinimumWidth(132)
        self._next.clicked.connect(self._on_next)
        foot.addWidget(self._next)
        ly.addLayout(foot)

        self._line = _DownloadLine()
        self._line.action.connect(self._on_line_action)
        outer.addWidget(self._line)

        # Live wiring
        self._perm_timer = QTimer(self)
        self._perm_timer.setInterval(900)
        self._perm_timer.timeout.connect(self._state.refresh_permissions)
        self._tour_timer = QTimer(self)
        self._tour_timer.setInterval(_TOUR_MS)
        self._tour_timer.timeout.connect(self._tour_next)
        self._state.permissions_changed.connect(self._refresh_permissions)
        self._state.model_changed.connect(self._refresh_model)
        self._state.recording_changed.connect(self._refresh_try_status)
        self._state.level_changed.connect(self._on_level)
        i18n.bus.language_changed.connect(self.retranslate)
        if self._models is not None:
            self._models.download_progress.connect(self._on_dl_progress)
            self._models.model_download_completed.connect(self._on_dl_done)
            self._models.download_failed.connect(self._on_dl_failed)
            self._models.download_cancelled.connect(self._on_dl_cancelled)
            self._models.hardware_detected.connect(self._on_hardware)

        # Setup closed half way (macOS asks for a restart after some permissions): carry on there.
        at = self._settings.get("onboarding_step") if self._first_run else LANGUAGE
        self._step = at if isinstance(at, int) and LANGUAGE <= at <= _LAST else LANGUAGE
        self._warm = False
        self.retranslate()
        if self._first_run and self._settings.get("pending_model") == self._rec.id:
            self._on_model_action()

    def _warm_type(self) -> None:
        """Rehearse the other language once, unseen: its typefaces load now (about 80 ms),
        not on the first click."""
        if self._closing or not motion.enabled():
            return
        chosen = i18n.LANG
        i18n.LANG = "en" if chosen == "zh" else "zh"
        try:
            self.retranslate()
            self._stack.grab()
        finally:
            i18n.LANG = chosen
            self.retranslate()

    # ── painting ──
    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        paint_canvas(p, QRectF(self.rect()))
        p.end()

    def mousePressEvent(self, ev) -> None:      # swallow clicks on the backdrop
        ev.accept()

    def keyPressEvent(self, ev) -> None:
        if ev.key() == Qt.Key.Key_Escape:
            return
        if ev.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._next.isEnabled():
            self._next.click()
            return
        super().keyPressEvent(ev)

    # ── steps ──
    def _build_language(self) -> QWidget:
        w, ly = _page()
        ly.addWidget(BrandMark(48), alignment=Qt.AlignmentFlag.AlignLeft)
        ly.addSpacing(14)
        self._l_title = _title(size=34)
        ly.addWidget(self._l_title)
        self._l_sub = _sub()
        ly.addWidget(self._l_sub)
        ly.addSpacing(16)
        # Each language is named in itself, so it is found whatever the screen says now.
        self._langs = {"zh": _Option("中文", "简体中文"), "en": _Option("English", "United States")}
        for code, option in self._langs.items():
            option.clicked.connect(lambda _=False, c=code: self._on_language(c))
            ly.addWidget(option)
        ly.addStretch(1)
        return w

    def _build_model(self) -> QWidget:
        w, ly = _page()
        self._m_title = _title()
        ly.addWidget(self._m_title)
        self._m_sub = _sub()
        ly.addWidget(self._m_sub)
        ly.addSpacing(14)
        self._m_card = theme.Card(radius=10)
        cl = QVBoxLayout(self._m_card)
        cl.setContentsMargins(22, 18, 22, 18)
        cl.setSpacing(4)
        self._m_for = _sub(px=12, color=theme.TEXT_MUTED)
        cl.addWidget(self._m_for)
        self._m_name = QLabel("")
        self._m_name.setFont(theme.font_serif(21))
        self._m_name.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; background: transparent;")
        self._m_name.setWordWrap(True)
        cl.addWidget(self._m_name)
        cl.addSpacing(10)
        facts = QHBoxLayout()
        facts.setSpacing(28)
        self._m_facts = []
        for _ in range(3):
            col = QVBoxLayout()
            col.setSpacing(1)
            a = _sub(px=12, color=theme.TEXT_MUTED)
            b = QLabel("")
            b.setFont(theme.font_serif(15))
            b.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; background: transparent;")
            for x in (a, b):
                x.setWordWrap(False)
                col.addWidget(x)
            facts.addLayout(col)
            self._m_facts.append((a, b))
        facts.addStretch()
        cl.addLayout(facts)
        ly.addWidget(self._m_card)
        self._m_status = _sub(px=13)
        ly.addWidget(self._m_status)
        self._m_other = theme.make_button("", "ghost", 32, font_px=12)
        self._m_other.clicked.connect(lambda: self._show_choices(True))
        ly.addWidget(self._m_other, alignment=Qt.AlignmentFlag.AlignLeft)
        # The other models, in the same place: choosing one never leaves setup.
        self._choices = QScrollArea()
        quiet_scroll(self._choices)
        self._choices.setWidgetResizable(True)
        self._choices.setFrameShape(QScrollArea.Shape.NoFrame)
        self._choices.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._choices.setStyleSheet("background: transparent;")
        self._choices.hide()
        ly.addWidget(self._choices, stretch=20)
        self._m_more = _sub(px=12, color=theme.TEXT_MUTED)
        self._m_more.hide()
        ly.addWidget(self._m_more)
        ly.addStretch(1)
        return w

    def _build_permissions(self) -> QWidget:
        w, ly = _page()
        self._p_title = _title()
        ly.addWidget(self._p_title)
        self._p_sub = _sub()
        ly.addWidget(self._p_sub)
        ly.addSpacing(14)
        self._mic_row = _PermRow("mic", "", "")
        self._mic_row.action.connect(self._on_mic_action)
        self._mic_row.reset.connect(self._on_mic_reset)
        ly.addWidget(self._mic_row)
        self._acc_row = _PermRow("keyboard", "", "")
        self._acc_row.action.connect(self._on_acc_action)
        self._acc_row.reset.connect(self._on_acc_reset)
        ly.addWidget(self._acc_row)
        ly.addSpacing(4)
        self._perm_hint = _sub(px=12, color=theme.TEXT_MUTED)
        self._perm_hint.hide()
        ly.addWidget(self._perm_hint)
        ly.addStretch(1)
        return w

    def _build_tour(self) -> QWidget:
        w, ly = _page()
        self._f_title = _title()
        ly.addWidget(self._f_title)
        ly.addSpacing(8)
        self._tour = [_TourItem(key) for key in _TOUR]
        for i, item in enumerate(self._tour):
            item.clicked.connect(lambda _=False, n=i: self._show_feature(n, chosen=True))
            ly.addWidget(item)
        self._tour[0].setChecked(True)
        ly.addStretch(1)
        return w

    def _build_try(self) -> QWidget:
        w, ly = _page()
        self._t_title = _title()
        ly.addWidget(self._t_title)
        self._t_sub = _sub()
        ly.addWidget(self._t_sub)
        ly.addSpacing(10)
        self._t_edit = QTextEdit()
        quiet_scroll(self._t_edit)
        self._t_edit.setFixedHeight(128)
        self._t_edit.setStyleSheet(
            f"QTextEdit {{ background: {theme.BG_CARD}; color: {theme.TEXT_PRIMARY};"
            f" border: 1px solid {theme.BORDER_DEFAULT}; border-radius: 10px; padding: 12px 14px;"
            f" font-size: 16px; selection-background-color: {theme.SELECTION}; selection-color: {theme.TEXT_PRIMARY}; }}"
            f"QTextEdit:focus {{ border: 1px solid {theme.INK}; }}"
        )
        ly.addWidget(self._t_edit)
        self._t_status = _sub(px=13, color=theme.TEXT_MUTED)
        ly.addWidget(self._t_status)
        self._t_get = theme.make_button("", "secondary", 34, font_px=12)
        self._t_get.clicked.connect(self._on_model_action)
        ly.addWidget(self._t_get, alignment=Qt.AlignmentFlag.AlignLeft)
        ly.addStretch(1)
        return w

    def _build_voice(self) -> QWidget:
        """Read a short text: "Only my voice" works from the first dictation on. Can be left out."""
        w, ly = _page()
        self._v_title = _title()
        ly.addWidget(self._v_title)
        self._v_sub = _sub()
        ly.addWidget(self._v_sub)
        ly.addSpacing(8)
        self._sample = VoiceSample(self._settings, lambda: self._state.recording != st.REC_IDLE)
        self._sample.changed.connect(self._on_sample)
        ly.addWidget(self._sample)
        ly.addStretch(1)
        return w

    @staticmethod
    def _knows_voice() -> bool:
        from thundertalk.core import my_voice
        return my_voice.ready(my_voice.load_profile())

    def _on_sample(self) -> None:
        if self._step == VOICE and not self._closing:
            self._art.restart()
            self._update_next()

    def _build_done(self) -> QWidget:
        w, ly = _page()
        ly.addWidget(BrandMark(48), alignment=Qt.AlignmentFlag.AlignLeft)
        ly.addSpacing(14)
        self._k_title = _title(size=34)
        ly.addWidget(self._k_title)
        self._k_sub = _sub()
        ly.addWidget(self._k_sub)
        ly.addStretch(1)
        return w

    # ── navigation ──
    def _go(self, step: int, animate: bool = True) -> None:
        step = max(LANGUAGE, min(_LAST, step))
        forward = step >= self._step
        moved = step != self._step
        if moved:
            self._sample.cancel()
        self._step = step
        if moved:
            self._set_choices(False)
        if animate and moved:
            motion.swap(self._stack, self._show_step, QColor(theme.BG_BASE), 28 if forward else -28)
        else:
            self._show_step()
        if moved and self._first_run and not self._closing:
            self._settings.set("onboarding_step", step)

    def _show_step(self) -> None:
        s = self._step
        self._stack.setCurrentIndex(s)
        self._dots.set_current(s)
        self._back.setVisible(s > LANGUAGE)
        self._skip.setVisible(LANGUAGE < s < DONE)
        self._art.set_scene({MODEL: "speak", PERMISSIONS: "permissions", TRY: "try", VOICE: f"tour:{_TOUR.index('mine')}", DONE: "tips"}.get(s, "speak"))
        self._perm_timer.stop()
        self._tour_timer.stop()
        if s in (PERMISSIONS, TOUR, TRY, DONE):
            self._state.refresh_permissions()
            self._refresh_permissions()
            self._perm_timer.start()
        if s == TOUR:
            self._show_feature(0)
            if motion.enabled():
                self._tour_timer.start()
        elif s == TRY:
            self._refresh_try_status()
            self._t_edit.setFocus()
        if s != TRY:
            self.setFocus()
        self._refresh_model()

    def _on_back(self) -> None:
        if self._choosing:
            self._show_choices(False)
            return
        self._go(self._step - 1)

    def _on_next(self) -> None:
        if self._step == DONE:
            self._finish(True)
            return
        if self._step == MODEL and self._needs_model():
            self._on_model_action()
        self._go(self._step + 1)

    def _update_next(self) -> None:
        s, kind, enabled = self._step, "primary", True
        text = t("onb.next")
        if s == MODEL and self._needs_model():
            if self._dl_phase in ("idle", "failed"):
                text = t("onb.model.use" if is_downloaded(self._rec.id) else "onb.model.background")
        elif s == PERMISSIONS and not self._state.permissions_ok:
            text, kind = t("onb.continue_anyway"), "secondary"
        elif s == TRY:
            enabled = self._state.recording == st.REC_IDLE
            if self._can_try() and not self._trial_succeeded:
                text, kind = t("onb.try.later"), "secondary"
        elif s == VOICE and self._sample.phase != "done" and not self._knows_voice():
            text, kind = t("vs.later"), "secondary"
        elif s == DONE:
            text = t("onb.finish")
        theme.restyle_button(self._next, kind, 44, 14)
        self._next.setText(text)
        self._next.setEnabled(enabled)

    def _finish(self, completed: bool) -> None:
        """Close setup. A download the user agreed to goes on in the background."""
        if self._closing:
            return
        self._closing = True
        self._sample.cancel()
        self._perm_timer.stop()
        self._tour_timer.stop()
        self._settings.set("onboarding_done", True)
        self._settings.set("onboarding_step", LANGUAGE)
        self.finished.emit(completed)

    # ── language ──
    def _on_language(self, code: str) -> None:
        if code == i18n.LANG:
            return
        self._settings.set("language", code)
        # retranslate() runs from the bus, for this overlay and the window behind it.
        motion.swap(self._stack, lambda: i18n.set_language(code), QColor(theme.BG_BASE), 0, 260)
        self._art.restart()              # the example starts over, in the language just chosen

    # ── what it does ──
    def _show_feature(self, i: int, chosen: bool = False) -> None:
        self._tour[i].setChecked(True)
        self._art.set_scene(f"tour:{i}")
        if chosen:                      # they are looking at this one: stop moving on
            self._tour_timer.stop()

    def _tour_next(self) -> None:
        i = next((n for n, item in enumerate(self._tour) if item.isChecked()), 0)
        self._show_feature((i + 1) % len(self._tour))

    # ── permissions ──
    def _refresh_permissions(self) -> None:
        s = self._state
        mic = s.mic_status
        self._mic_row.set_state(mic == "authorized", t("onb.perm.allow" if mic == "not_determined" else "onb.perm.open"))
        self._acc_row.set_state(s.accessibility_ok, t("onb.perm.allow"))
        self._mic_row._reset_btn.setVisible(mic == "denied")
        self._acc_row._reset_btn.setVisible(not s.accessibility_ok and self._acc_prompted)
        self._art.set_permissions(mic == "authorized", s.accessibility_ok)
        # The long explanation only appears once a click did not lead straight to "Granted".
        self._perm_hint.setVisible(not s.permissions_ok and (self._acc_prompted or mic in ("denied", "restricted")))
        self._refresh_done()
        self._update_next()
        if self._step == TRY:
            self._refresh_try_status()

    def _on_mic_action(self) -> None:
        from thundertalk.core import platform_utils as pu
        if self._state.mic_status == "not_determined":
            pu.request_microphone()
        else:
            pu.open_microphone_settings()

    def _on_acc_action(self) -> None:
        from thundertalk.core import platform_utils as pu
        self._acc_prompted = True
        pu.request_accessibility()
        pu.open_accessibility_settings()
        self._refresh_permissions()

    def _on_mic_reset(self) -> None:
        from thundertalk.core import platform_utils as pu
        self._reset_result(pu.reset_microphone())

    def _on_acc_reset(self) -> None:
        from thundertalk.core import platform_utils as pu
        self._reset_result(pu.reset_accessibility())

    def _reset_result(self, ok: bool) -> None:
        self._perm_hint.setText(t("onb.perm.hint" if ok else "onb.perm.reset_failed"))
        self._state.refresh_permissions()

    def showEvent(self, event) -> None:
        if not self._warm:
            self._warm = True
            QTimer.singleShot(0, self._warm_type)      # sized by now, and before anything moves
        super().showEvent(event)
        if self._step >= PERMISSIONS and not self._closing:
            self._state.refresh_permissions()
            self._perm_timer.start()

    def hideEvent(self, event) -> None:
        self._perm_timer.stop()
        super().hideEvent(event)

    # ── model ──
    def _on_hardware(self, hardware) -> None:
        if self._step > MODEL or self._dl_phase != "idle" or self._picked:
            return  # Never switch the model after consent, a choice of their own, or during a transfer.
        self._hardware = hardware
        self._rec = self._best = recommended_model(hardware)
        self._refresh_recommendation()
        self._refresh_model()

    def _refresh_recommendation(self) -> None:
        rec = self._rec
        self._m_for.setText(t("onb.model.for" if rec is self._best else "onb.model.chosen"))
        self._m_name.setText(rec.name)
        here = is_downloaded(rec.id)
        self._m_sub.setText(t("onb.model.sub.here" if here else "onb.model.sub"))
        facts = (("onb.model.fact.size", t("onb.model.builtin") if rec.built_in else _fmt_size(rec.size_mb)),
                 ("onb.model.fact.languages", str(rec.language_count)),
                 ("onb.model.fact.here" if here else "onb.model.fact.network", t("onb.model.fact.offline")))
        for (a, b), (key, value) in zip(self._m_facts, facts):
            a.setText(t(key))
            b.setText(value)

    # ── choosing another model, without leaving ──
    _choosing = False

    def _needs_model(self) -> bool:
        """Is there something to load or fetch? Not when a model works and they did not pick another."""
        s = self._state
        if s.model_status in (st.MODEL_READY, st.MODEL_LOADING):
            return self._picked and s.model_id != self._rec.id
        return True

    def _fill_choices(self) -> None:
        holder = QWidget()
        ly = QVBoxLayout(holder)
        ly.setContentsMargins(0, 0, 0, 0)
        ly.setSpacing(8)
        self._choice_rows = {}
        for m in model_choices(self._best):
            row = _Option(m.name, _model_line(m), t("onb.model.tag") if m is self._best else "", 60)
            row.setChecked(m.id == self._rec.id)
            row.clicked.connect(lambda _=False, m=m: self._choose(m))
            ly.addWidget(row)
            self._choice_rows[m.id] = row
        ly.addStretch(1)
        self._choices.setWidget(holder)

    def _set_choices(self, on: bool) -> None:
        self._choosing = on
        if on:
            self._fill_choices()
        self._m_title.setText(t("onb.model.pick" if on else "onb.model.title"))
        self._m_sub.setVisible(not on)
        self._m_card.setVisible(not on)
        self._choices.setVisible(on)
        self._m_more.setVisible(on)
        self._refresh_model()

    def _show_choices(self, on: bool) -> None:
        motion.swap(self._stack, lambda: self._set_choices(on), QColor(theme.BG_BASE), 28 if on else -28)

    def _choose(self, model) -> None:
        self._rec, self._picked = model, True
        if self._dl_phase == "failed":
            self._dl_phase = "idle"
        self._refresh_recommendation()
        self._show_choices(False)

    def _can_try(self) -> bool:
        return self._state.model_status == st.MODEL_READY and self._state.permissions_ok

    def _refresh_model(self) -> None:
        if self._closing:
            return
        s, line = self._state, self._line
        busy = self._dl_phase in ("downloading", "cancelling")
        failed = ""
        if s.model_status == st.MODEL_READY and (self._dl_phase == "idle" or s.model_id == self._rec.id):
            line.show_state("✓ " + t("onb.model.ready"), theme.SUCCESS, False)
        elif s.model_status == st.MODEL_LOADING:
            line.show_state(t("onb.model.loading"), theme.TEXT_SECONDARY, True)
            line.amount.setText("")
            line.bar.set_indeterminate(True)
        elif busy:
            line.show_state(t("onb.line.downloading" if self._dl_phase == "downloading" else "models.cancelling"),
                            theme.TEXT_SECONDARY, True, t("models.cancel"))
            line.button.setEnabled(self._dl_phase == "downloading")
        elif s.model_status == st.MODEL_ERROR or self._dl_phase == "failed":
            failed = t("onb.model.load_failed" if s.model_status == st.MODEL_ERROR else self._failure_key)
            line.show_state(t("onb.line.load_failed" if s.model_status == st.MODEL_ERROR else "onb.line.failed"),
                            theme.ERROR, False, t("onb.model.retry"))
            line.button.setEnabled(True)
        else:
            line.hide()
        in_use = s.model_status == st.MODEL_READY and s.model_name
        self._m_status.setText(failed or (t("onb.model.in_use").format(name=s.model_name) if in_use else ""))
        self._m_status.setStyleSheet(f"color: {theme.ERROR if failed else theme.SUCCESS}; font-size: 13px; background: transparent;")
        self._m_status.setVisible(bool(self._m_status.text()) and not self._choosing)
        self._m_other.setVisible(not busy and s.model_status != st.MODEL_LOADING and not self._choosing)
        self._refresh_try_status()
        self._refresh_done()
        self._update_next()

    def _on_line_action(self) -> None:
        if self._dl_phase == "downloading":
            self._on_model_cancel()
        else:
            self._on_model_action()

    def _on_model_action(self) -> None:
        if self._models is None or self._dl_phase in ("downloading", "cancelling"):
            return
        rec = self._rec
        if rec.backend == "onnx" and self._hardware and 0 < self._hardware.memory_gb < 16:
            self._settings.set("memory_mode", "low")
        if is_downloaded(rec.id):
            self._dl_phase = "idle"
            self._models.activate_model(rec.id)
            return
        self._settings.set("pending_model", rec.id)
        self._dl_phase = "downloading"
        self._line.amount.setText("")
        self._line.bar.set_indeterminate(True)
        self._models.start_download(rec.id)
        self._refresh_model()

    def _on_model_cancel(self) -> None:
        if self._models is not None:
            self._models.cancel_download(self._rec.id)
        self._dl_phase = "cancelling"
        self._refresh_model()

    def _on_dl_progress(self, model_id: str, pct: int, msg: str) -> None:
        if model_id != self._rec.id or self._dl_phase != "downloading":
            return
        if msg.startswith("Extracting"):
            msg = t("models.extracting")
        elif msg.startswith(("Connecting", "Starting")):
            msg = t("models.connecting")
        elif msg == "Done":
            msg = ""
        self._line.amount.setText(msg)
        if pct < 0:
            self._line.bar.set_indeterminate(True)
        else:
            self._line.bar.set_value(pct)

    def _on_dl_done(self, model_id: str) -> None:
        if model_id == self._rec.id:
            self._dl_phase = "idle"
            self._refresh_model()

    _on_dl_cancelled = _on_dl_done

    def _on_dl_failed(self, model_id: str, _msg: str) -> None:
        if model_id != self._rec.id:
            return
        self._failure_key = _download_failure_key(_msg)
        self._dl_phase = "failed"
        self._refresh_model()

    # ── try it ──
    def _refresh_try_status(self, *_a) -> None:
        s, r = self._state, self._state.recording
        key = display_combo(s.hotkey)
        self._art.key = key
        self._art.live = r == st.REC_RECORDING
        self._art.update()
        waiting = s.model_status != st.MODEL_READY and (
            self._dl_phase in ("downloading", "cancelling") or s.model_status == st.MODEL_LOADING)
        missing = not waiting and s.model_status != st.MODEL_READY
        self._t_get.setVisible(missing)
        self._t_get.setText(t("onb.model.use") if is_downloaded(self._rec.id)
                            else t("onb.model.download").format(size=_fmt_size(self._rec.size_mb)))
        if missing:
            how = t("onb.try.no_model")
        elif waiting:
            how = t("onb.try.waiting")
        else:
            how = t("onb.try.hold" if self._settings.get("press_mode") == "hold" else "onb.try.sub").format(key=key)
            if s.hotkey == "cmd_r":
                how += " " + t("onb.try.right_cmd")
        self._t_sub.setText(how)
        text, color = t("onb.try.tip"), theme.TEXT_MUTED
        if r == st.REC_RECORDING:
            text, color = t("status.listening"), theme.ACCENT_ORANGE_HOVER
        elif r == st.REC_TRANSCRIBING:
            text, color = t("status.transcribing"), theme.ACCENT_BLUE
        elif not s.permissions_ok:
            text, color = t("onb.perm.review_hint"), theme.WARNING
        elif self._trial_succeeded:
            text, color = "✓ " + t("onb.try.success"), theme.SUCCESS
        self._t_status.setText(text)
        self._t_status.setStyleSheet(f"color: {color}; font-size: 13px; background: transparent;")
        if self._step == TRY:
            self._update_next()

    def _on_level(self, rms: float) -> None:
        if self._step == TRY and self._state.recording == st.REC_RECORDING:
            self._art.push_level(min(1.0, rms * 9.0))

    def accept_dictation(self, text: str) -> bool:
        """Show only a real recognition result as success, without OS paste races."""
        if self._step != TRY or self._closing or not text.strip():
            return False
        self._trial_succeeded = True
        self._t_edit.setPlainText(text)
        self._refresh_try_status()
        return True

    # ── done ──
    def _refresh_done(self) -> None:
        s = self._state
        if s.model_status == st.MODEL_READY and s.permissions_ok:
            kind = "ready"
        elif s.model_status == st.MODEL_READY:
            kind = "permissions"
        elif self._dl_phase in ("downloading", "cancelling") or s.model_status == st.MODEL_LOADING:
            kind = "waiting"
        else:
            kind = "no_model"
        self._k_title.setText(t("onb.done.title" if kind == "ready" else "onb.done.almost"))
        self._k_sub.setText(t(f"onb.done.{kind}").format(key=display_combo(s.hotkey)))

    def retranslate(self) -> None:
        if self._closing:
            return
        self._langs[i18n.LANG].setChecked(True)
        self._l_title.setText(t("onb.lang.title"))
        self._l_sub.setText(t("onb.lang.sub"))
        self._m_title.setText(t("onb.model.pick" if self._choosing else "onb.model.title"))
        self._m_more.setText(t("onb.model.more"))
        self._m_other.setText(t("onb.model.other"))
        self._refresh_recommendation()
        self._p_title.setText(t("onb.perm.title"))
        self._p_sub.setText(t("onb.perm.sub"))
        self._perm_hint.setText(t("onb.perm.hint"))
        self._mic_row.retranslate(t("onb.perm.mic.title"), t("onb.perm.mic.why"))
        self._acc_row.retranslate(t("onb.perm.acc.title"), t("onb.perm.acc.why"))
        self._f_title.setText(t("onb.tour.title"))
        for item in self._tour:
            item.retranslate()
        self._t_title.setText(t("onb.try.title"))
        self._t_edit.setPlaceholderText(t("onb.try.placeholder"))
        self._v_title.setText(t("vs.title"))
        self._v_sub.setText(t("vs.known" if self._knows_voice() and self._sample.phase == "idle" else "vs.sub"))
        self._sample.retranslate()
        self._back.setText(t("onb.back"))
        self._skip.setText(t("onb.skip"))
        self._show_step()
