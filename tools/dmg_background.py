"""Draw the disk image's background (1x and @2x): `python tools/dmg_background.py <folder>`.
Bilingual, because a disk image cannot know its reader's language. Light on purpose: Finder
draws a window with a background picture as a light one, with black labels, in dark mode too."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter  # noqa: E402

W, H = 640, 400


def text(p, y, s, px, color, serif=False):
    f = QFont()
    f.setFamilies(["Charter", "Songti SC"] if serif else ["Helvetica Neue", "PingFang SC"])
    f.setPixelSize(px)
    f.setWeight(QFont.Weight.Bold if serif else QFont.Weight.Normal)
    p.setFont(f)
    p.setPen(QColor(color))
    p.drawText(QRectF(0, y, W, px * 1.6), Qt.AlignmentFlag.AlignCenter, s)


def draw(scale: int, out: Path) -> None:
    img = QImage(W * scale, H * scale, QImage.Format.Format_RGB32)
    img.fill(QColor("#F3F1EC"))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(scale, scale)
    p.fillRect(QRectF(0, 284, W, H - 284), QColor("#FBFBFA"))
    p.fillRect(QRectF(0, 284, W, 1), QColor("#E4E0D6"))
    # the dotted path of the window that follows a double-click (mover/Mover.swift)
    p.setPen(Qt.PenStyle.NoPen)
    for i in range(16):
        loud = max(0.0, 1 - abs(i - 11) / 3)
        h = 4 + 13 * loud
        p.setBrush(QColor("#111111" if loud > 0.3 else "#BDB7A9"))
        p.drawRoundedRect(QRectF(258 + i * 8.2, 142 - h / 2, 4, h), 2, 2)
    text(p, 300, "拖进“应用程序”，或双击图标自动安装", 21, "#171614", True)
    text(p, 338, "Drag to Applications, or double-click to install automatically", 14, "#6B6963")
    p.end()
    img.setDevicePixelRatio(1)
    img.setDotsPerMeterX(2835 * scale)
    img.setDotsPerMeterY(2835 * scale)
    img.save(str(out / f"dmg{'@2x' if scale == 2 else ''}.png"))


if __name__ == "__main__":
    app = QGuiApplication([])
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for scale in (1, 2):
        draw(scale, folder)
