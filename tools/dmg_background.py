"""Draw the disk images' backgrounds (1x and @2x): `python tools/dmg_background.py <folder>`.
Bilingual, because a disk image cannot know its reader's language. Light on purpose: Finder
draws a window with a background picture as a light one, with black labels, in dark mode too."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPainterPath, QPen  # noqa: E402

W, H = 640, 400


def text(p, y, s, px, color, serif=False):
    f = QFont()
    f.setFamilies(["Charter", "Songti SC"] if serif else ["Helvetica Neue", "PingFang SC"])
    f.setPixelSize(px)
    f.setWeight(QFont.Weight.Bold if serif else QFont.Weight.Normal)
    p.setFont(f)
    p.setPen(QColor(color))
    p.drawText(QRectF(0, y, W, px * 1.6), Qt.AlignmentFlag.AlignCenter, s)


def draw(kind: str, scale: int, out: Path) -> None:
    img = QImage(W * scale, H * scale, QImage.Format.Format_RGB32)
    img.fill(QColor("#F3F1EC"))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(scale, scale)
    p.fillRect(QRectF(0, 284, W, H - 284), QColor("#FBFBFA"))
    p.fillRect(QRectF(0, 284, W, 1), QColor("#E4E0D6"))
    if kind == "full":
        pen = QPen(QColor("#D9480F"), 3.4, Qt.PenStyle.CustomDashLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        pen.setDashPattern([2.4, 2.6])
        p.setPen(pen)
        path = QPainterPath(QPointF(258, 152))
        path.quadTo(QPointF(320, 122), QPointF(380, 150))
        p.drawPath(path)
        p.setPen(QPen(QColor("#D9480F"), 3.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        head = QPainterPath(QPointF(371, 137))
        head.lineTo(383, 151.5)
        head.lineTo(364.5, 156)
        p.drawPath(head)
        text(p, 302, "把 ThunderTalk 拖进“应用程序”", 22, "#171614", True)
        text(p, 340, "Drag ThunderTalk into Applications", 14, "#6B6963")
    else:
        text(p, 302, "双击图标，开始安装", 22, "#171614", True)
        text(p, 340, "Double-click the icon to install", 14, "#6B6963")
    p.end()
    img.setDevicePixelRatio(1)
    img.setDotsPerMeterX(2835 * scale)
    img.setDotsPerMeterY(2835 * scale)
    img.save(str(out / f"dmg-{kind}{'@2x' if scale == 2 else ''}.png"))


if __name__ == "__main__":
    app = QGuiApplication([])
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for kind in ("full", "installer"):
        for scale in (1, 2):
            draw(kind, scale, folder)
