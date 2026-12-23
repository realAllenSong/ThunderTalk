"""Motion with a purpose: a step that leaves to one side while the next arrives.

``swap`` works on snapshots, so layouts, focus and live widgets are never touched:
the new state is in place at once and a picture of the change plays above it.
Nothing moves when macOS asks for reduced motion, or in offscreen (test) runs.
"""
from __future__ import annotations

import sys
from typing import Callable

from PySide6.QtCore import QEasingCurve, QPointF, QRect, Qt, QVariantAnimation
from PySide6.QtGui import QGuiApplication, QPainter, QPixmap
from PySide6.QtWidgets import QWidget


def enabled() -> bool:
    app = QGuiApplication.instance()
    if app is None or app.platformName() == "offscreen":
        return False
    if sys.platform == "darwin":
        try:
            from AppKit import NSWorkspace
            return not NSWorkspace.sharedWorkspace().accessibilityDisplayShouldReduceMotion()
        except Exception:      # noqa: BLE001 - motion is optional
            return True
    return True


def ease(x: float) -> float:
    """Fast start, soft landing."""
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


class _Swap(QWidget):
    def __init__(self, parent: QWidget, rect: QRect, old: QPixmap, new: QPixmap, background, dx: int, ms: int) -> None:
        super().__init__(parent)
        self._old, self._new, self._bg, self._dx = old, new, background, dx
        self._v = 0.0
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setGeometry(rect)
        self._anim = QVariantAnimation(self)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setDuration(ms)
        self._anim.setEasingCurve(QEasingCurve.Type.Linear)
        self._anim.valueChanged.connect(self._tick)
        self._anim.finished.connect(self.close_now)
        self.show()
        self.raise_()
        self._anim.start()

    def _tick(self, v) -> None:
        self._v = float(v)
        self.update()

    def close_now(self) -> None:
        self._anim.stop()
        self.hide()
        self.deleteLater()

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), self._bg)
        out, into = min(1.0, self._v / 0.4), ease((self._v - 0.18) / 0.82)
        p.setOpacity(1.0 - out)
        p.drawPixmap(QPointF(-self._dx * 0.5 * ease(out), 0), self._old)
        p.setOpacity(into)
        p.drawPixmap(QPointF(self._dx * (1.0 - into), 0), self._new)
        p.end()


def swap(widget: QWidget, change: Callable[[], None], background, dx: int = 28, ms: int = 340) -> None:
    """Run ``change`` and play the difference on ``widget``. ``dx`` > 0 moves forward."""
    running = getattr(widget, "_motion_swap", None)
    if running is not None:
        widget._motion_swap = None
        try:
            running.close_now()
        except RuntimeError:       # already deleted
            pass
    if not enabled() or not widget.isVisible() or widget.parentWidget() is None:
        change()
        return
    old = widget.grab()
    change()
    layout = widget.layout()
    if layout is not None:
        layout.activate()
    widget._motion_swap = _Swap(widget.parentWidget(), widget.geometry(), old, widget.grab(), background, dx, ms)
