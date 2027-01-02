"""Design system v3 — "Paper & Ink".

A quiet, editorial look: warm paper canvas, off-black ink, hairline rules,
flat surfaces. No gradients, no glass, no glow, no decorative motion.

  * INK (near-black) is the primary action colour: solid buttons, on-toggles.
  * ORANGE is scarce — the live/recording dot, the active-nav marker, focus,
    links. Never a large fill.
  * Meaning comes from muted pastel tags (green / blue / yellow / red /
    orange), each a pale fill with dark text of the same hue.
  * Headings are set in a serif (Charter → Georgia; CJK falls through to
    Songti); everything else is the system UI font; keys and figures that
    should read as data use a monospace.

Colour is a token: every widget imports these names instead of hard-coding
values, so restyling the app is an edit to this file. Legacy names from the
previous design (BG_*, TEXT_*, ACCENT_*, pill_button, accent_button, ...) keep
working so pages need no rewrite to follow a palette change.

Import-safe before a QApplication exists, except the font helpers.
"""

from __future__ import annotations

import os

from PySide6.QtCore import (
    QEasingCurve,
    QRectF,
    QSize,
    Property,
    QPropertyAnimation,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

# ── Colour tokens ────────────────────────────────────────────────────────

BG_DEEPEST    = "#F3F1EC"
BG_BASE       = "#FBFBFA"   # canvas
BG_SIDEBAR    = "#F3F1EC"   # warm bone
BG_SURFACE    = "#FBFBFA"
BG_CARD       = "#FFFFFF"   # cards, inputs, popups
BG_CARD_HOVER = "#FAF9F6"
BG_ELEVATED   = "#F1EFEA"   # subtle wells, off-state tracks
BG_INPUT      = "#FFFFFF"
INK           = "#111111"   # primary action fill
INK_HOVER     = "#333333"

# Hairlines and interaction fills — ink at low alpha over paper.
BORDER_SUBTLE  = "rgba(31,30,27,0.07)"
BORDER_DEFAULT = "rgba(31,30,27,0.12)"
BORDER_STRONG  = "rgba(31,30,27,0.26)"
HOVER_FILL     = "rgba(31,30,27,0.05)"
PRESS_FILL     = "rgba(31,30,27,0.09)"
_BORDER_SUBTLE_C  = QColor(31, 30, 27, 18)
_BORDER_DEFAULT_C = QColor(31, 30, 27, 31)
_BORDER_STRONG_C  = QColor(31, 30, 27, 66)
_HOVER_FILL_C     = QColor(31, 30, 27, 13)
_PRESS_FILL_C     = QColor(31, 30, 27, 23)

# Text — never pure black.
TEXT_PRIMARY   = "#1F1E1B"
TEXT_SECONDARY = "#55534E"
TEXT_MUTED     = "#787774"
TEXT_SUBTLE    = "#A9A69D"

# The single warm accent (the bolt). Small doses only.
ACCENT_ORANGE        = "#D9480F"
ACCENT_ORANGE_HOVER  = "#B93C0B"   # darker on hover/press (this is a light theme)
ACCENT_ORANGE_WARM   = "#D9480F"
ACCENT_ORANGE_DIM    = "rgba(217,72,15,0.10)"
ACCENT_ORANGE_TOP    = "#E8590C"
ACCENT_ORANGE_DEEP   = "#9A3412"
ACCENT_ON            = "#FFFFFF"

GLOW_ACCENT   = "rgba(217,72,15,0.10)"
GLOW_ACCENT_S = "rgba(217,72,15,0.05)"

# State colours — for dots and inline text (dark enough for paper).
SUCCESS     = "#2E7D4F"
SUCCESS_DIM = "#EDF3EC"
WARNING     = "#B7791F"
WARNING_DIM = "#FBF3DB"
ERROR       = "#B42318"
ERROR_DIM   = "#FDEBEC"

# Secondary hues
ACCENT_BLUE         = "#1F6C9F"
ACCENT_BLUE_HOVER   = "#185782"
ACCENT_BLUE_DIM     = "#E1F3FE"
ACCENT_PURPLE       = "#6B4FA0"
ACCENT_CYAN         = "#1B7F8C"

# Muted pastel tags: (text, fill, hairline)
PASTELS = {
    "neutral": ("#55534E", "#EFEDE7", "#E2DFD6"),
    "muted":   ("#787774", "#F3F1EC", "#E6E3DC"),
    "green":   ("#346538", "#EDF3EC", "#D3E4D1"),
    "blue":    ("#1F6C9F", "#E1F3FE", "#C4E3F6"),
    "amber":   ("#956400", "#FBF3DB", "#F1E2B0"),
    "red":     ("#9F2F2D", "#FDEBEC", "#F4CDCF"),
    "orange":  ("#9A3D0C", "#FCEADD", "#F5D0B6"),
    "purple":  ("#5B3F94", "#EFE9F8", "#DCD0EF"),
}

# Retained alpha strings (older call sites)
ACCENT_BLUE_A10 = "rgba(31,108,159,0.10)"
ACCENT_BLUE_A20 = "rgba(31,108,159,0.20)"
ACCENT_BLUE_A30 = "rgba(31,108,159,0.30)"
SUCCESS_A20 = "rgba(46,125,79,0.20)"
SUCCESS_A40 = "rgba(46,125,79,0.40)"
ERROR_A40   = "rgba(180,35,24,0.40)"

# What sits on the ink, and surfaces that stay dark in both appearances.
ON_INK      = "#FFFFFF"   # text, icons and knobs on an INK fill
PANEL       = "#111111"   # toast, tooltip
ON_PANEL    = "#FFFFFF"
OVERLAY_BG  = "#111111"   # the recording bar on the desktop
ERROR_FILL  = "#B42318"   # a destructive button
ERROR_FILL_HOVER = "#921C12"
ERROR_FILL_PRESS = "#7A170F"
INK_PRESS   = "#000000"
TRACK_OFF   = "#D5D2C9"   # switch, off
KNOB_OFF    = "#FFFFFF"
SEG_ON      = "#111111"   # the chosen segment
ON_SEG      = "#FFFFFF"
SELECTION   = "#F5D0B6"   # selected text
KEY_FACE    = "#F7F6F3"
KEY_FACE_ON = "#FFFFFF"
_WASH       = (31, 30, 27)
_WASH_GAIN  = 1.0
SCROLL       = "rgba(31,30,27,0.16)"
SCROLL_HOVER = "rgba(31,30,27,0.30)"
DARK        = False


def _mix(a: str, b: str, t: float) -> str:
    x, y = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (a, b))
    return "#%02X%02X%02X" % tuple(round(p + (q - p) * t) for p, q in zip(x, y))


# Dark directions under review: (sidebar, canvas, card, card hover, well, input, ink, ink hover, on ink,
#  text, secondary, muted, subtle, accent, warm tint for washes)
_TRIALS = {
    "warm":     ("#1E1C1A", "#262422", "#302D2A", "#363330", "#3B3834", "#2B2927", "#F2EDE4", "#FFFFFF", "#1E1C1A",
                 "#F4F0E9", "#C5BFB4", "#A59E94", "#777168", "#EE7B45", (255, 248, 232)),
    "graphite": ("#181818", "#212121", "#2A2A2A", "#313131", "#363636", "#262626", "#ECECEC", "#FFFFFF", "#171717",
                 "#ECECEC", "#BDBDBD", "#9B9B9B", "#6C6C6C", "#F07A45", (255, 255, 255)),
    "native":   ("#2B2B2D", "#1E1E1F", "#28282A", "#2E2E30", "#3A3A3C", "#232325", "#E9E9EB", "#FFFFFF", "#1C1C1E",
                 "#E6E6E8", "#B4B4B8", "#98989D", "#68686D", "#FF8A4C", (255, 255, 255)),
}


def _use(name: str) -> None:
    """Swap the palette in place. Must run before any other module copies a token."""
    (side, base, card, hover, well, inp, ink, ink_h, on, t1, t2, t3, t4, acc, tint) = _TRIALS[name]
    a = lambda k: "rgba(%d,%d,%d,%.3f)" % (*tint, k)                                   # noqa: E731
    q = lambda k: QColor(*tint, round(255 * k))                                        # noqa: E731
    lift = "#FFEBD2" if name == "warm" else "#FFFFFF"
    hues = {"neutral": t2, "muted": t3, "green": "#8FCB9B", "blue": "#8DBFE8", "amber": "#E2BC6A",
            "red": "#F0958D", "orange": "#F3A27C", "purple": "#BEA9EA"}
    globals().update(
        DARK=True, BG_DEEPEST=side, BG_SIDEBAR=side, BG_BASE=base, BG_SURFACE=base, BG_CARD=card, BG_CARD_HOVER=hover,
        BG_ELEVATED=well, BG_INPUT=inp, INK=ink, INK_HOVER=ink_h, INK_PRESS=_mix(ink, base, 0.18), ON_INK=on,
        BORDER_SUBTLE=a(0.06), BORDER_DEFAULT=a(0.095), BORDER_STRONG=a(0.24), HOVER_FILL=a(0.055), PRESS_FILL=a(0.09),
        _BORDER_SUBTLE_C=q(0.06), _BORDER_DEFAULT_C=q(0.095), _BORDER_STRONG_C=q(0.24), _HOVER_FILL_C=q(0.055), _PRESS_FILL_C=q(0.09),
        TEXT_PRIMARY=t1, TEXT_SECONDARY=t2, TEXT_MUTED=t3, TEXT_SUBTLE=t4,
        ACCENT_ORANGE=acc, ACCENT_ORANGE_HOVER=_mix(acc, "#FFFFFF", 0.18), ACCENT_ORANGE_WARM=acc, ACCENT_ORANGE_TOP=acc,
        ACCENT_ORANGE_DEEP=_mix(acc, "#FFFFFF", 0.3), ACCENT_ORANGE_DIM="rgba(238,123,69,0.16)",
        GLOW_ACCENT="rgba(238,123,69,0.14)", GLOW_ACCENT_S="rgba(238,123,69,0.07)",
        SUCCESS="#7FC48F", SUCCESS_DIM=_mix(card, "#7FC48F", 0.15), WARNING="#E0B45C", WARNING_DIM=_mix(card, "#E0B45C", 0.15),
        ERROR="#F08A80", ERROR_DIM=_mix(card, "#F08A80", 0.16), ERROR_FILL="#C2453A", ERROR_FILL_HOVER="#CF5347", ERROR_FILL_PRESS="#A93A30",
        ACCENT_BLUE="#8DBFE8", ACCENT_BLUE_HOVER="#A9D0F0", ACCENT_BLUE_DIM=_mix(card, "#8DBFE8", 0.16), ACCENT_PURPLE="#BEA9EA", ACCENT_CYAN="#7CC5CF",
        PASTELS={k: (_mix(h, "#FFFFFF", 0.08), _mix(card, h, 0.13), _mix(card, h, 0.24)) for k, h in hues.items()},
        ACCENT_BLUE_A10="rgba(141,191,232,0.12)", ACCENT_BLUE_A20="rgba(141,191,232,0.22)", ACCENT_BLUE_A30="rgba(141,191,232,0.32)",
        SUCCESS_A20="rgba(127,196,143,0.22)", SUCCESS_A40="rgba(127,196,143,0.42)", ERROR_A40="rgba(240,138,128,0.42)",
        PANEL=_mix(card, lift, 0.10), ON_PANEL=t1, OVERLAY_BG="#1C1A18" if name == "warm" else "#1A1A1B",
        TRACK_OFF=_mix(card, lift, 0.18), KNOB_OFF=_mix(t2, "#FFFFFF", 0.25), SEG_ON=_mix(card, lift, 0.135), ON_SEG=t1, SELECTION=_mix(card, acc, 0.42), KEY_FACE=_mix(card, lift, 0.07), KEY_FACE_ON=_mix(card, lift, 0.12),
        _WASH=tint, _WASH_GAIN=1.5, SCROLL=a(0.18), SCROLL_HOVER=a(0.32))


if os.environ.get("TT_DARK_TRIAL"):
    _use(os.environ["TT_DARK_TRIAL"])



def wash(alpha: int) -> QColor:
    """The hover and well tint: ink over paper, paper over ink."""
    return QColor(*_WASH, min(255, round(alpha * _WASH_GAIN)))


# Shape — crisp, never pill-shaped for containers or buttons.
RADIUS_CARD = 10
RADIUS_CONTROL = 6

# Page rhythm — generous whitespace, constrained measure.
PAGE_MARGIN_X = 44
PAGE_MARGIN_TOP = 44
PAGE_MAX_WIDTH = 860


def qcolor(css: str, alpha: float | None = None) -> QColor:
    """QColor from '#rrggbb' or 'rgba(r,g,b,a)' strings used as QSS tokens."""
    if css.startswith("rgba("):
        r, g, b, a = [x.strip() for x in css[5:-1].split(",")]
        af = float(a)
        c = QColor(int(r), int(g), int(b))
        c.setAlphaF(af if af <= 1.0 else af / 255.0)
    else:
        c = QColor(css)
    if alpha is not None:
        c.setAlphaF(alpha)
    return c


def lerp_color(a: QColor, b: QColor, t: float) -> QColor:
    t = max(0.0, min(1.0, t))
    return QColor(
        int(a.red() + (b.red() - a.red()) * t),
        int(a.green() + (b.green() - a.green()) * t),
        int(a.blue() + (b.blue() - a.blue()) * t),
        int(a.alpha() + (b.alpha() - a.alpha()) * t),
    )


def force_light(app) -> None:
    """The palette is light-only. Without this, a Mac in dark mode gives every
    unstyled widget (text edits, native dialogs) light-on-dark colours that
    vanish against the paper."""
    try:
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    except Exception:
        pass


# ── Fonts ────────────────────────────────────────────────────────────────

_SERIF = ["Charter", "Georgia", "Songti SC", "Times New Roman"]
_MONO = ["SF Mono", "Menlo", "Courier New"]


def _ui_family() -> str:
    fam = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont).family()
    if fam in ("", "Sans Serif"):
        fam = "Helvetica Neue"
    return fam


def font(size: int = 13, bold: bool = False) -> QFont:
    f = QFont(_ui_family(), size)
    if bold:
        f.setWeight(QFont.Weight.DemiBold)
    return f


def font_serif(size: int = 20, bold: bool = True) -> QFont:
    """Editorial serif for headings and figures. Latin in Charter; CJK glyphs
    fall through to Songti."""
    f = QFont()
    f.setFamilies(_SERIF)
    f.setPointSize(size)
    f.setWeight(QFont.Weight.Bold if bold else QFont.Weight.Normal)
    f.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 99)
    return f


def font_heading(size: int = 17) -> QFont:
    return font_serif(size, True)


def font_display(size: int = 34) -> QFont:
    """Large titles and figures."""
    return font_serif(size, True)


def font_mono(size: int = 12, bold: bool = False) -> QFont:
    f = QFont()
    f.setFamilies(_MONO)
    f.setPointSize(size)
    if bold:
        f.setWeight(QFont.Weight.DemiBold)
    return f


# ── Global application stylesheet ───────────────────────────────────────

APP_QSS = f"""
QMainWindow {{ background: {BG_BASE}; }}

QStackedWidget {{ background: transparent; }}
QStackedWidget > QWidget {{ background: transparent; }}

QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget {{ background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px 2px; }}
QScrollBar::handle:vertical {{
    background: {SCROLL}; min-height: 36px; border-radius: 3px;
}}
QScrollBar::handle:vertical:hover {{ background: {SCROLL_HOVER}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
QScrollBar:horizontal {{ height: 0; }}

QToolTip {{
    background: {PANEL}; color: {ON_PANEL};
    border: none; padding: 6px 9px;
    border-radius: 4px; font-size: 12px;
}}

QMenu {{
    background: {BG_CARD}; color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_DEFAULT}; border-radius: 8px; padding: 5px;
}}
QMenu::item {{ padding: 6px 16px; border-radius: 4px; }}
QMenu::item:selected {{ background: {HOVER_FILL}; }}
QMenu::item:disabled {{ color: {TEXT_MUTED}; }}
QMenu::separator {{ height: 1px; background: {BORDER_SUBTLE}; margin: 4px 8px; }}
"""


# ── Buttons ─────────────────────────────────────────────────────────────

def button_qss(kind: str = "secondary", height: int = 36, font_px: int = 13,
               pad: int | None = None) -> str:
    """QSS for a rectangular button (4-6px radius — never a pill).

    kind: primary (solid ink) | secondary (outlined) | ghost | danger."""
    r = 5 if height <= 32 else 6
    pad = pad if pad is not None else max(12, height // 2)
    base = f"border-radius: {r}px; padding: 0 {pad}px; font-size: {font_px}px;"
    if kind == "primary":
        return (
            f"QPushButton {{ background: {INK}; color: {ON_INK};"
            f" border: 1px solid {INK}; font-weight: 600; {base} }}"
            f"QPushButton:hover {{ background: {INK_HOVER}; border: 1px solid {INK_HOVER}; }}"
            f"QPushButton:pressed {{ background: {INK_PRESS}; border: 1px solid {INK_PRESS}; }}"
            f"QPushButton:disabled {{ background: {BG_ELEVATED}; color: {TEXT_SUBTLE};"
            f" border: 1px solid {BORDER_SUBTLE}; }}"
        )
    if kind == "danger":
        return (
            f"QPushButton {{ background: {ERROR_FILL}; color: #FFFFFF;"
            f" border: 1px solid {ERROR_FILL}; font-weight: 600; {base} }}"
            f"QPushButton:hover {{ background: {ERROR_FILL_HOVER}; border: 1px solid {ERROR_FILL_HOVER}; }}"
            f"QPushButton:pressed {{ background: {ERROR_FILL_PRESS}; }}"
            f"QPushButton:disabled {{ background: {BG_ELEVATED}; color: {TEXT_SUBTLE};"
            f" border: 1px solid {BORDER_SUBTLE}; }}"
        )
    if kind == "ghost":
        return (
            f"QPushButton {{ background: transparent; color: {TEXT_SECONDARY};"
            f" border: 1px solid transparent; {base} }}"
            f"QPushButton:hover {{ background: {HOVER_FILL}; color: {TEXT_PRIMARY}; }}"
            f"QPushButton:pressed {{ background: {PRESS_FILL}; }}"
            f"QPushButton:disabled {{ color: {TEXT_SUBTLE}; }}"
        )
    return (  # secondary
        f"QPushButton {{ background: {BG_CARD}; color: {TEXT_PRIMARY};"
        f" border: 1px solid {BORDER_DEFAULT}; {base} }}"
        f"QPushButton:hover {{ background: {BG_CARD_HOVER}; border: 1px solid {BORDER_STRONG}; }}"
        f"QPushButton:pressed {{ background: {BG_ELEVATED}; }}"
        f"QPushButton:disabled {{ color: {TEXT_SUBTLE}; background: {BG_SURFACE};"
        f" border: 1px solid {BORDER_SUBTLE}; }}"
    )


def make_button(text: str, kind: str = "secondary", height: int = 36,
                width: int = 0, font_px: int = 13) -> QPushButton:
    btn = QPushButton(text)
    btn.setFixedHeight(height)
    if width:
        btn.setFixedWidth(width)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setStyleSheet(button_qss(kind, height, font_px))
    return btn


def restyle_button(btn: QPushButton, kind: str, height: int | None = None,
                   font_px: int = 13) -> None:
    btn.setStyleSheet(button_qss(kind, height or btn.height() or 36, font_px))


def chip_qss() -> str:
    return (
        f"QPushButton {{ background: transparent; color: {TEXT_SECONDARY};"
        f" border: 1px solid {BORDER_DEFAULT}; border-radius: 5px;"
        " padding: 0 12px; font-size: 12px; }"
        f"QPushButton:hover {{ color: {TEXT_PRIMARY}; border: 1px solid {BORDER_STRONG}; }}"
        f"QPushButton:checked {{ background: {BG_CARD}; color: {TEXT_PRIMARY};"
        f" border: 1.5px solid {INK}; font-weight: 600; }}")


def pill_button(
    text: str,
    bg: str = "transparent",
    fg: str = TEXT_SECONDARY,
    bg_hover: str = HOVER_FILL,
    fg_hover: str = TEXT_PRIMARY,
    border: str = BORDER_DEFAULT,
    width: int = 0,
    height: int = 34,
) -> QPushButton:
    """Legacy helper (name kept) — a quiet outlined button."""
    btn = QPushButton(text)
    btn.setFixedHeight(height)
    if width:
        btn.setFixedWidth(width)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setStyleSheet(
        f"QPushButton {{ background: {bg}; color: {fg}; border: 1px solid {border};"
        f" border-radius: 5px; padding: 0 14px; font-size: 12px; }}"
        f"QPushButton:hover {{ background: {bg_hover}; color: {fg_hover};"
        f" border: 1px solid {BORDER_STRONG}; }}"
        f"QPushButton:pressed {{ background: {PRESS_FILL}; }}"
    )
    return btn


def accent_button(text: str, height: int = 40) -> QPushButton:
    """Legacy helper (name kept) — the solid-ink primary button."""
    return make_button(text, "primary", height)


# ── Card (painted, flat) ────────────────────────────────────────────────

class Card(QFrame):
    """Flat white surface with a 1px hairline. Painted (not QSS) so child
    QLabels never inherit its border.

    ``accent`` turns it into a pale, semantic banner (tinted fill + tinted
    hairline) — meant for warnings/errors only, not decoration.
    ``hoverable`` darkens the hairline while the pointer is over it."""

    def __init__(self, radius: int = RADIUS_CARD, hoverable: bool = False,
                 accent: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._radius = radius
        self._accent = QColor(accent) if accent else None
        self._hoverable = hoverable
        self._hover = False
        if hoverable:
            self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

    def set_accent(self, color: str | None) -> None:
        self._accent = QColor(color) if color else None
        self.update()

    def enterEvent(self, e) -> None:
        if self._hoverable:
            self._hover = True
            self.update()
        super().enterEvent(e)

    def leaveEvent(self, e) -> None:
        if self._hoverable:
            self._hover = False
            self.update()
        super().leaveEvent(e)

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, self._radius, self._radius)
        p.fillPath(path, QColor(BG_CARD))
        if self._accent is not None:
            tint = QColor(self._accent)
            tint.setAlpha(22)
            p.fillPath(path, tint)
            edge = QColor(self._accent)
            edge.setAlpha(90)
            p.setPen(QPen(edge, 1))
        else:
            p.setPen(QPen(_BORDER_STRONG_C if self._hover else _BORDER_DEFAULT_C, 1))
        p.drawPath(path)
        p.end()


def make_card() -> Card:
    return Card()


# ── Page transitions ────────────────────────────────────────────────────

def fade_in(widget: QWidget, duration: int = 0) -> None:
    """Kept for callers; pages now switch instantly. Decorative fades were
    dropped on purpose — motion here should carry information or be absent."""
    return None


# ── Toggle switch ───────────────────────────────────────────────────────

class ToggleSwitch(QWidget):
    """Flat switch: ink when on, warm grey when off. A short slide of the knob
    is the only motion. Space / Return flips it when focused."""

    toggled_signal = Signal(bool)

    _W, _H = 38, 22

    def __init__(self, checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(self._W, self._H)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._checked = checked
        self._t = 1.0 if checked else 0.0
        self._anim = QPropertyAnimation(self, b"pos_t")
        self._anim.setDuration(110)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, val: bool) -> None:
        """Programmatic set — no signal, no animation."""
        self._checked = bool(val)
        self._t = 1.0 if self._checked else 0.0
        self.update()

    def _get_t(self) -> float:
        return self._t

    def _set_t(self, v: float) -> None:
        self._t = v
        self.update()

    pos_t = Property(float, _get_t, _set_t)

    def _flip(self) -> None:
        self._checked = not self._checked
        self._anim.stop()
        self._anim.setStartValue(float(self._t))
        self._anim.setEndValue(1.0 if self._checked else 0.0)
        self._anim.start()
        self.toggled_signal.emit(self._checked)

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self._flip()

    def keyPressEvent(self, ev) -> None:
        if ev.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._flip()
        else:
            super().keyPressEvent(ev)

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self._W, self._H
        track = QRectF(0.5, 0.5, w - 1, h - 1)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(lerp_color(QColor(TRACK_OFF), QColor(INK), self._t))
        p.drawRoundedRect(track, h / 2, h / 2)
        d = h - 6
        x = 3 + (w - 6 - d) * self._t
        p.setBrush(lerp_color(QColor(KNOB_OFF), QColor(ON_INK), self._t))
        p.drawEllipse(QRectF(x, 3, d, d))
        if self.hasFocus():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(ACCENT_ORANGE), 1.5))
            p.drawRoundedRect(QRectF(-1, -1, w + 2, h + 2), (h + 2) / 2, (h + 2) / 2)
        p.end()


# ── Small helpers ───────────────────────────────────────────────────────

def section_heading(title: str) -> QLabel:
    lbl = QLabel(title)
    lbl.setFont(font_serif(15))
    lbl.setStyleSheet(f"color: {TEXT_PRIMARY}; padding-top: 4px;")
    return lbl


def setting_row(label: str, description: str = "") -> tuple[QHBoxLayout, QLabel]:
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(16)
    left = QVBoxLayout()
    left.setSpacing(3)
    left.setContentsMargins(0, 0, 0, 0)
    name = QLabel(label)
    name.setFont(font(13, bold=True))
    name.setStyleSheet(f"color: {TEXT_PRIMARY}; border: none; background: transparent;")
    left.addWidget(name)
    if description:
        desc = QLabel(description)
        desc.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 12px; border: none; background: transparent;"
        )
        desc.setWordWrap(True)
        left.addWidget(desc)
    row.addLayout(left, stretch=1)
    return row, name


def separator() -> QFrame:
    s = QFrame()
    s.setFixedHeight(1)
    s.setStyleSheet(f"background: {BORDER_SUBTLE}; border: none;")
    return s


def badge_qss(color: str = TEXT_SECONDARY, bg: str = PASTELS["neutral"][1],
              border: str = BORDER_SUBTLE, size_px: int = 10) -> str:
    return (
        f"color: {color}; background: {bg}; border: 1px solid {border};"
        f" border-radius: {size_px + 3}px; padding: 2px 9px;"
        f" font-size: {size_px}px; font-weight: 600; letter-spacing: 0.5px;"
    )


class Chip(QLabel):
    """Small self-painted tag: pale fill, dark same-hue text. (QSS radius on a
    QLabel clamps inconsistently across layouts, so the pill is drawn by hand.)"""

    def __init__(self, text: str, fg: str = TEXT_SECONDARY, bg: str = PASTELS["neutral"][1],
                 border: str = BORDER_SUBTLE, size_px: int = 10, upper: bool = False) -> None:
        self._upper = upper
        super().__init__(text.upper() if upper else text)
        self._fg, self._bg, self._bd = qcolor(fg), qcolor(bg), qcolor(border)
        f = QFont(_ui_family())
        f.setPixelSize(size_px)
        f.setWeight(QFont.Weight.DemiBold)
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.5 if upper else 0.2)
        self.setFont(f)
        self.setStyleSheet("background: transparent; border: none;")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)

    def set_colors(self, fg: str, bg: str, border: str) -> None:
        self._fg, self._bg, self._bd = qcolor(fg), qcolor(bg), qcolor(border)
        self.update()

    def setText(self, text: str) -> None:
        super().setText(text.upper() if getattr(self, "_upper", False) else text)
        self.updateGeometry()

    def sizeHint(self):
        fm = self.fontMetrics()
        return QSize(fm.horizontalAdvance(self.text()) + 20, fm.height() + 7)

    def minimumSizeHint(self):
        return self.sizeHint()

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setBrush(self._bg)
        p.setPen(QPen(self._bd, 1))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        p.setPen(self._fg)
        p.setFont(self.font())
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text())
        p.end()


def badge(text: str, kind: str = "neutral", upper: bool = False) -> Chip:
    """Muted pastel tag. kind: neutral | muted | green | blue | amber | red | orange | purple."""
    fg, bg, bd = PASTELS.get(kind, PASTELS["neutral"])
    return Chip(text, fg, bg, bd, upper=upper)


# ── Combo box / line edit / tabs ────────────────────────────────────────

COMBO_QSS = (
    f"QComboBox {{ background: {BG_CARD}; color: {TEXT_PRIMARY};"
    f" border: 1px solid {BORDER_DEFAULT};"
    f" border-radius: {RADIUS_CONTROL}px; padding: 7px 12px; font-size: 13px; }}"
    f"QComboBox:hover {{ border: 1px solid {BORDER_STRONG}; }}"
    f"QComboBox:focus {{ border: 1px solid {INK}; }}"
    f"QComboBox::drop-down {{ border: none; width: 24px; }}"
    f"QComboBox QAbstractItemView {{ background: {BG_CARD}; color: {TEXT_PRIMARY};"
    f" border: 1px solid {BORDER_DEFAULT}; border-radius: 8px;"
    f" padding: 4px; outline: 0; }}"
    f"QComboBox QAbstractItemView::item {{ background: {BG_CARD}; color: {TEXT_PRIMARY};"
    f" padding: 6px 10px; min-height: 22px; border: none; border-radius: 4px; }}"
    f"QComboBox QAbstractItemView::item:selected {{"
    f" background: {INK}; color: {ON_INK}; }}"
    f"QComboBox QAbstractItemView::item:hover {{"
    f" background: {HOVER_FILL}; color: {TEXT_PRIMARY}; }}"
)


def style_combo(combo) -> None:
    """Apply COMBO_QSS and force the popup window background."""
    combo.setStyleSheet(COMBO_QSS)
    view = combo.view()
    if view is None:
        return
    view.setStyleSheet(
        f"QListView, QAbstractItemView {{"
        f" background: {BG_CARD}; border: none; outline: 0; }}"
    )
    win = view.window()
    if win is not None and win is not view:
        win.setStyleSheet(
            f"background: {BG_CARD}; border: 1px solid {BORDER_DEFAULT};"
            " border-radius: 8px;"
        )


INPUT_QSS = (
    f"QLineEdit {{ background: {BG_CARD}; color: {TEXT_PRIMARY};"
    f" border: 1px solid {BORDER_DEFAULT};"
    f" border-radius: {RADIUS_CONTROL}px; padding: 8px 12px; font-size: 13px;"
    f" selection-background-color: {SELECTION}; selection-color: {TEXT_PRIMARY}; }}"
    f"QLineEdit:hover {{ border: 1px solid {BORDER_STRONG}; }}"
    f"QLineEdit:focus {{ border: 1px solid {INK}; }}"
)


def segment_tab_qss() -> str:
    return (
        f"QTabBar {{ background: transparent; }}"
        f"QTabBar::tab {{ background: transparent; color: {TEXT_SECONDARY};"
        f" padding: 8px 20px; border: 1px solid transparent;"
        f" border-radius: 5px; margin: 0 2px; font-size: 13px; }}"
        f"QTabBar::tab:selected {{ background: {BG_CARD}; color: {TEXT_PRIMARY};"
        f" border: 1px solid {BORDER_DEFAULT}; font-weight: bold; }}"
        f"QTabBar::tab:hover {{ color: {TEXT_PRIMARY}; background: {HOVER_FILL}; }}"
    )


def draw_boltPath(p: QPainter, rect: QRectF, color: str = "#ffffff") -> None:
    """Filled lightning bolt centred in ``rect`` (legacy helper)."""
    path = QPainterPath()
    cx, cy = rect.center().x(), rect.center().y()
    w, h = min(rect.width(), 20), min(rect.height(), 24)
    path.moveTo(cx + w * 0.15, cy - h * 0.45)
    path.lineTo(cx - w * 0.35, cy + h * 0.05)
    path.lineTo(cx + w * 0.15, cy + h * 0.05)
    path.lineTo(cx - w * 0.15, cy + h * 0.45)
    path.lineTo(cx + w * 0.35, cy - h * 0.15)
    path.lineTo(cx - w * 0.15, cy - h * 0.15)
    path.closeSubpath()
    old_pen = p.pen()
    old_brush = p.brush()
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    p.drawPath(path)
    p.setPen(old_pen)
    p.setBrush(old_brush)
