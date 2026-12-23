"""Draw the disk image's background (1x and @2x): `python tools/dmg_background.py <folder>`.
Bilingual, because a disk image cannot know its reader's language. Light on purpose: Finder
draws a window with a background picture as a light one, with black labels, in dark mode too."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter  # noqa: E402

W, H = 560, 400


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
    # our voice wave, coming out from behind the icon on both sides
    p.setPen(Qt.PenStyle.NoPen)
    for side in (-1, 1):
        for i in range(13):
            h = (30, 52, 38, 62, 44, 28, 40, 22, 30, 16, 20, 10, 6)[i]
            c = QColor("#111111")
            c.setAlphaF(0.16 * (1 - i / 13))
            p.setBrush(c)
            p.drawRoundedRect(QRectF(W / 2 + side * (98 + i * 11) - 2, 196 - h / 2, 4, h), 2, 2)
    text(p, 30, "双击图标，安装 ThunderTalk", 24, "#171614", True)
    text(p, 68, "Double-click the icon to install ThunderTalk", 13, "#6B6963")
    text(p, 330, "装好会自动打开  ·  It opens by itself when it's done", 13, "#6B6963")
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
