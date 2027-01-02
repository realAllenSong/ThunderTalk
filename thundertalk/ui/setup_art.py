"""The moving half of first-run setup: small painted scenes that show, rather than
describe, what ThunderTalk does. Everything is drawn from one clock, so a scene can be
rendered at any moment; with reduced motion each one is shown in its finished state."""
from __future__ import annotations

import math

from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from thundertalk.core.i18n import t
from thundertalk.ui import motion, theme
from thundertalk.ui.icons import paint_icon

BG = QColor(theme.BG_SIDEBAR)
_END = 1e6          # "long after": the finished state of every scene
_CENTER = Qt.AlignmentFlag.AlignCenter
_VLEFT = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
_WRAP = Qt.TextFlag.TextWordWrap


class SetupArt(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.scene = "speak"
        self.mic = self.acc = False
        self.key = ""
        self.live = False                # real recording: draw the real level
        self._level = 0.0
        self._knob = [0.0, 0.0]
        self._clock = QElapsedTimer()
        self._clock.start()
        self._moving = motion.enabled()
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._icon = None
        self.setMinimumWidth(300)

    # ── control ──
    def set_scene(self, name: str) -> None:
        if name != self.scene:
            self.scene = name
            self._clock.restart()
        self.update()

    def restart(self) -> None:
        """Play the scene from its beginning (the language changed: no half-typed old line)."""
        self._clock.restart()
        self.update()

    def set_permissions(self, mic: bool, acc: bool) -> None:
        self.mic, self.acc = mic, acc
        if not self._timer.isActive():
            self._knob = [float(mic), float(acc)]
        self.update()

    def push_level(self, level: float) -> None:
        self._level = max(level, self._level * 0.8)
        self.update()

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        self._moving = motion.enabled()
        if self._moving:
            self._timer.start()

    def hideEvent(self, ev) -> None:
        self._timer.stop()
        super().hideEvent(ev)

    def _tick(self) -> None:
        for i, on in enumerate((self.mic, self.acc)):
            self._knob[i] += (float(on) - self._knob[i]) * 0.28
        self._level *= 0.9
        if self.window().isActiveWindow() or self.live:      # no redraws behind other apps
            self.update()

    # ── painting ──
    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        self.paint(p, self._clock.elapsed() / 1000 if self._moving else _END)
        p.end()

    def paint(self, p: QPainter, now: float) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), BG)
        self._now = now
        w = min(340.0, self.width() - 56.0)
        box = QRectF((self.width() - w) / 2, 0, w, self.height())
        getattr(self, "_" + self.scene.split(":")[0])(p, box, now)

    def _in(self, at: float, dur: float = 0.45) -> float:
        return motion.ease((self._now - at) / dur)

    def _wave(self, p: QPainter, cx: float, cy: float, now: float, color: str, amount: float, h: float = 84) -> None:
        n, gap = 27, 8.0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color))
        clock = 1.3 if now >= _END else now
        for i in range(n):
            env = math.sin((i + 1) / (n + 1) * math.pi)
            v = abs(math.sin(clock * 5.9 + i * 0.55) * math.cos(clock * 3.2 + i * 0.21)) * env
            bh = 4 + (h - 4) * amount * (0.12 * env + 0.88 * v)
            p.drawRoundedRect(QRectF(cx + (i - (n - 1) / 2) * gap - 2, cy - bh / 2, 4, bh), 2, 2)

    def _card(self, p: QPainter, r: QRectF, radius: float = 12) -> None:
        for i in range(6, 0, -1):                    # soft, close shadow
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 14) if theme.DARK else QColor(60, 50, 30, 5))
            p.drawRoundedRect(r.adjusted(-i, -i + 5, i, i + 5), radius + i, radius + i)
        p.setBrush(QColor(theme.BG_CARD))
        p.setPen(QPen(theme._BORDER_DEFAULT_C, 1))
        p.drawRoundedRect(r, radius, radius)

    def _text(self, p: QPainter, r: QRectF, s: str, font: QFont, color: str, flags=_VLEFT) -> None:
        p.setFont(font)
        p.setPen(QColor(color))
        p.drawText(r, int(flags) | int(_WRAP), s)

    # Someone speaks; the words arrive.
    def _speak(self, p, box, now) -> None:
        cy = box.height() / 2
        lines = t("onb.art.lines").split("|")
        cycle = 5.4
        still = now >= _END
        k = 0 if still else int(now / cycle) % len(lines)
        at = cycle if still else now % cycle
        line = lines[k]
        typed = min(len(line), int(max(0.0, at - 0.5) / 2.6 * len(line)))
        talking = 1.0 if still else motion.ease(at / 0.4) * (1.0 - motion.ease((at - 3.1) / 0.5))
        self._wave(p, box.center().x(), cy - 56, now, theme.INK, talking)
        font = theme.font_serif(21)
        fm = QFontMetricsF(font)
        full = fm.boundingRect(QRectF(0, 0, box.width(), 400), int(Qt.AlignmentFlag.AlignLeft) | int(_WRAP), line)
        r = QRectF(box.center().x() - full.width() / 2 - 1, cy + 22, full.width() + 4, full.height() + 4)
        # The unspoken part is drawn invisible, so words never jump to another line.
        p.setFont(font)
        p.setPen(QColor(theme.TEXT_PRIMARY))
        self._reveal(p, r, line, typed, font)

    def _reveal(self, p, r: QRectF, line: str, typed: int, font: QFont) -> None:
        from PySide6.QtGui import QTextCharFormat, QTextLayout, QTextOption
        lay = QTextLayout(line, font)
        opt = QTextOption(Qt.AlignmentFlag.AlignLeft)
        opt.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        lay.setTextOption(opt)
        fmt = QTextLayout.FormatRange()
        fmt.start, fmt.length = typed, len(line) - typed
        cf = QTextCharFormat()
        cf.setForeground(QColor(0, 0, 0, 0))
        fmt.format = cf
        lay.beginLayout()
        y, spot = 0.0, None
        while True:
            ln = lay.createLine()
            if not ln.isValid():
                break
            ln.setLineWidth(r.width() + 2)
            ln.setPosition(QPointF(0, y))
            if ln.textStart() <= typed <= ln.textStart() + ln.textLength():
                x = ln.cursorToX(typed)
                spot = (float(x[0] if isinstance(x, tuple) else x), y, ln.height())
            y += ln.height() * 1.18
        lay.endLayout()
        lay.draw(p, r.topLeft(), [fmt] if fmt.length else [])
        if spot and self._now < _END:
            p.fillRect(QRectF(r.left() + spot[0] + 2, r.top() + spot[1] + 3, 2, spot[2] - 5), QColor(theme.ACCENT_ORANGE))

    # What to look for in System Settings; the switches follow the real permissions.
    def _permissions(self, p, box, now) -> None:
        h = 176.0
        r = QRectF(box.left(), (box.height() - h) / 2 - 16, box.width(), h)
        self._card(p, r)
        self._text(p, QRectF(r.left() + 20, r.top() + 14, r.width() - 40, 24), t("onb.art.privacy"),
                   theme.font(13, True), theme.TEXT_PRIMARY)
        for i, key in enumerate(("mic", "acc")):
            y = r.top() + 52 + i * 56
            p.setPen(QPen(theme._BORDER_SUBTLE_C, 1))
            p.drawLine(QPointF(r.left() + 20, y), QPointF(r.right() - 20, y))
            self._app_icon(p, QRectF(r.left() + 20, y + 13, 30, 30))
            self._text(p, QRectF(r.left() + 62, y + 9, r.width() - 130, 20), "ThunderTalk", theme.font(13, True), theme.TEXT_PRIMARY)
            self._text(p, QRectF(r.left() + 62, y + 28, r.width() - 130, 18), t(f"onb.perm.{key}.title"),
                       theme.font(11), theme.TEXT_MUTED)
            k = self._knob[i] if self._moving else float((self.mic, self.acc)[i])
            track = QRectF(r.right() - 62, y + 17, 40, 23)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.lerp_color(QColor(theme.TRACK_OFF), QColor(theme.SUCCESS), k))
            p.drawRoundedRect(track, 11.5, 11.5)
            p.setBrush(QColor("#FFFFFF"))
            p.drawEllipse(QRectF(track.left() + 2 + 17 * k, track.top() + 2, 19, 19))
        self._text(p, QRectF(box.left(), r.bottom() + 18, box.width(), 44),
                   t("onb.art.privacy_done" if self.mic and self.acc else "onb.art.privacy_how"),
                   theme.font(12), theme.TEXT_MUTED, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)

    def _app_icon(self, p, r: QRectF) -> None:
        if self._icon is None:
            from thundertalk.ui.tray import app_icon
            self._icon = app_icon().pixmap(128, 128)
        if isinstance(self._icon, QPixmap) and not self._icon.isNull():
            p.drawPixmap(r, self._icon, QRectF(self._icon.rect()))

    def _tour(self, p, box, now) -> None:
        (self._tour_dictate, self._tour_mine, self._tour_files, self._tour_voices)[int(self.scene[-1])](p, box, now)

    def _bubble(self, p, r: QRectF, y: float, s: str, mine: bool, at: float, fade: float = 0.0) -> float:
        font = theme.font(13)
        fm = QFontMetricsF(font)
        tw = min(fm.horizontalAdvance(s) + 2, r.width() - 86)
        th = fm.boundingRect(QRectF(0, 0, tw, 200), int(_WRAP), s).height()
        w, h = tw + 28, th + 18
        a = self._in(at)
        b = QRectF(r.right() - 18 - w if mine else r.left() + 18, y + 10 * (1 - a), w, h)
        p.save()
        p.setOpacity(a * (1.0 - 0.68 * fade))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.INK if mine else theme.BG_ELEVATED))
        p.drawRoundedRect(b, 11, 11)
        self._text(p, b.adjusted(14, 9, -12, -9), s, font, theme.ON_INK if mine else theme.TEXT_PRIMARY)
        if fade > 0:
            p.setPen(QPen(QColor(theme.ACCENT_ORANGE), 1.6))
            p.drawLine(QPointF(b.left() + 10, b.center().y()), QPointF(b.left() + 10 + (b.width() - 20) * fade, b.center().y()))
        p.restore()
        return y + h + 12

    def _tour_dictate(self, p, box, now) -> None:
        r = QRectF(box.left(), box.height() / 2 - 120, box.width(), 146)
        self._card(p, r)
        y = self._bubble(p, r, r.top() + 20, t("onb.art.chat1"), False, 0.1)
        self._bubble(p, r, y, t("onb.art.chat2"), True, 1.5)
        talk = 1.0 if now >= _END else self._in(0.4) * (1.0 - self._in(1.6))
        self._wave(p, box.center().x(), r.bottom() + 62, now, theme.ACCENT_ORANGE, 0.1 + 0.9 * talk, 60)

    def _tour_mine(self, p, box, now) -> None:
        r = QRectF(box.left(), box.height() / 2 - 104, box.width(), 194)
        self._card(p, r)
        gone = self._in(1.9, 0.6)
        y = self._bubble(p, r, r.top() + 20, t("onb.art.other1"), False, 0.1, gone)
        y = self._bubble(p, r, y, t("onb.art.mine"), True, 0.6)
        self._bubble(p, r, y, t("onb.art.other2"), False, 1.1, gone)

    def _rows(self, p, box, rows, height, draw) -> QRectF:
        h = len(rows) * height + 20
        r = QRectF(box.left(), (box.height() - h) / 2 - 6, box.width(), h)
        self._card(p, r)
        for i, row in enumerate(rows):
            a = self._in(0.15 + i * 0.4)
            rr = QRectF(r.left() + 20, r.top() + 10 + i * height + 8 * (1 - a), r.width() - 40, height)
            p.save()
            p.setOpacity(a)
            draw(rr, i, row)
            if i < len(rows) - 1:
                p.setPen(QPen(theme._BORDER_SUBTLE_C, 1))
                p.drawLine(rr.bottomLeft(), rr.bottomRight())
            p.restore()
        return r

    def _tour_files(self, p, box, now) -> None:
        def draw(rr, i, row):
            self._text(p, QRectF(rr.left(), rr.top(), 50, rr.height()), f"00:{2 + i * 4:02d}", theme.font_mono(11), theme.TEXT_MUTED)
            self._text(p, rr.adjusted(56, 0, 0, 0), row, theme.font(13), theme.TEXT_PRIMARY)
        self._rows(p, box, t("onb.art.script").split("|"), 50, draw)

    def _tour_voices(self, p, box, now) -> None:
        rows = t("onb.art.voices").split("|")
        turn = 0 if now >= _END else int(max(0.0, now - 1.3) / 1.6) % len(rows)

        def draw(rr, i, row):
            on = i == turn
            self._text(p, rr.adjusted(34, 0, -80, 0), row, theme.font(13, on), theme.TEXT_PRIMARY if on else theme.TEXT_SECONDARY)
            paint_icon(p, "play", QRectF(rr.left(), rr.center().y() - 8, 16, 16),
                       QColor(theme.ACCENT_ORANGE if on else theme.TEXT_SUBTLE), 1.8)
            if on:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(theme.ACCENT_ORANGE))
                clock = 1.3 if now >= _END else now
                for k in range(9):
                    bh = 4 + 18 * abs(math.sin(clock * 6 + k * 0.8))
                    p.drawRoundedRect(QRectF(rr.right() - 60 + k * 6.5, rr.center().y() - bh / 2, 3, bh), 1.5, 1.5)
        self._rows(p, box, rows, 52, draw)

    # The key to press, and the real microphone level while recording.
    def _try(self, p, box, now) -> None:
        cy = box.height() / 2
        n = 27
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.ACCENT_ORANGE))
        for i in range(n):
            env = math.sin((i + 1) / (n + 1) * math.pi)
            wob = 0.55 + 0.45 * math.sin((0 if now >= _END else now) * 9 + i * 1.7)
            bh = 4 + 76 * env * (self._level * wob if self.live else 0)
            p.drawRoundedRect(QRectF(box.center().x() + (i - 13) * 8 - 2, cy - 60 - bh / 2, 4, bh), 2, 2)
        font = theme.font(17, True)
        w = max(76.0, QFontMetricsF(font).horizontalAdvance(self.key) + 44)
        # At rest the key dips every few seconds: this is the thing to press.
        beat = 0.0 if now >= _END else now % 2.8
        dip = 1.0 if self.live else math.sin(min(1.0, beat / 0.36) * math.pi) if beat < 0.36 else 0.0
        cap = QRectF(box.center().x() - w / 2, cy + 16 + 4 * dip, w, 54)
        p.setBrush(QColor(theme.TRACK_OFF))
        p.drawRoundedRect(QRectF(cap.left(), cy + 20, w, 54), 10, 10)
        p.setBrush(QColor(theme.BG_CARD))
        p.setPen(QPen(QColor(theme.ACCENT_ORANGE) if self.live else theme._BORDER_STRONG_C, 1.4))
        p.drawRoundedRect(cap, 10, 10)
        self._text(p, cap, self.key, font, theme.ACCENT_ORANGE if self.live else theme.TEXT_PRIMARY, _CENTER)

    def _tips(self, p, box, now) -> None:
        keys = ("long", "esc", "bar", "names")

        def draw(rr, i, key):
            self._text(p, QRectF(rr.left(), rr.top() + 9, rr.width(), 20), t(f"onb.tips.{key}.title"),
                       theme.font(13, True), theme.TEXT_PRIMARY)
            self._text(p, QRectF(rr.left(), rr.top() + 29, rr.width(), rr.height() - 32), t(f"onb.tips.{key}.sub"),
                       theme.font(12), theme.TEXT_MUTED, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._rows(p, box, keys, 74, draw)
