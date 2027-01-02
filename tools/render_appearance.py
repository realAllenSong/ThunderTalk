"""The real window, page by page, in one appearance. Offscreen, demo content, a throwaway HOME; nothing is loaded.

TT_DARK_TRIAL=warm python tools/render_appearance.py OUT [WxH]      (unset: the light palette)
"""
import os
import sys
import tempfile
import time
from pathlib import Path

REAL = Path.home()
HOME = Path(tempfile.mkdtemp(prefix="tt-look-"))
(HOME / ".thundertalk").mkdir()
if (REAL / ".thundertalk/models").exists():
    (HOME / ".thundertalk/models").symlink_to(REAL / ".thundertalk/models")      # names and sizes only
os.environ.update(HOME=str(HOME), QT_QPA_PLATFORM="offscreen", QT_SCALE_FACTOR="2", HF_HUB_OFFLINE="1")

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QColor, QPainter, QPixmap  # noqa: E402
from PySide6.QtWidgets import QApplication, QScrollArea  # noqa: E402

from thundertalk.core import i18n  # noqa: E402
from thundertalk.core import platform_utils as pu  # noqa: E402
from thundertalk.core.history import HistoryStore  # noqa: E402
from thundertalk.core.settings import Settings  # noqa: E402
from thundertalk.core.state import AppState  # noqa: E402
from thundertalk.ui import theme  # noqa: E402

pu.check_microphone = lambda: "authorized"
pu.check_accessibility = lambda: True
MODEL = "qwen3-asr-06b-tuned-mlx"
SAID = [
    (3, 6.1, "把登录页的错误提示改成中文，超时的时候给一个重试按钮，别直接跳回首页。"),
    (26, 11.4, "帮我写一封邮件给设计组：新版图标下周三之前定稿，需要 light 和 dark 两套，尺寸从 16 到 1024。"),
    (71, 4.2, "Let's move the sync to Thursday at 3 pm."),
    (128, 17.8, "这个函数现在做了三件事，读文件、解析、写缓存。先把缓存拆出去，单独写测试，然后再看要不要换成异步。"),
    (1480, 7.3, "周末爬山的路线发我一下，我来订中午吃饭的地方，六个人，有一个不吃辣。"),
    (1535, 5.0, "Rename the branch to feat/dark-mode and open a draft pull request."),
]


def main(out: Path, size) -> None:
    out.mkdir(parents=True, exist_ok=True)
    app = QApplication([])
    try:
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark if theme.DARK else Qt.ColorScheme.Light)
    except Exception:
        pass
    i18n.set_language(os.environ.get("TT_LANG", "zh"))
    from thundertalk.ui.main_window import MainWindow
    from thundertalk.ui.overlay import VoiceOverlay
    from thundertalk.ui.studio import speak_tab
    speak_tab.AUTO_PRELOAD = False
    store = HistoryStore()
    for ago, secs, text in reversed(SAID):
        store.add(text, secs, 210, MODEL, timestamp=time.time() - ago * 60)
    settings = Settings()
    settings._data["active_model_id"] = MODEL
    state = AppState("cmd_r")
    w = MainWindow(settings, store, state)
    state.set_model_ready(MODEL)
    w.resize(*size)
    w.show()

    def shot(name):
        for _ in range(12):
            app.processEvents()
            app.sendPostedEvents(None, QEvent.Type.DeferredDelete)      # rows replaced by a language change
            time.sleep(0.02)
        w.grab().save(str(out / f"{name}.png"))

    def down(page, y):
        for s in page.findChildren(QScrollArea):
            if s.isVisible():
                s.verticalScrollBar().setValue(y)

    w.navigate("home")
    shot("home")
    w.navigate("studio")
    w.studio_page.show_tab("speak")
    shot("speak")
    w.studio_page.show_tab("transcribe")
    shot("transcribe")
    w.navigate("models")
    try:
        w.models_page.wait_background()
    except Exception:
        pass
    shot("models")
    w.navigate("hotwords")
    shot("words")
    w.navigate("settings")
    shot("settings")
    down(w.settings_page, 620)
    shot("settings-2")
    w.navigate("home")
    w.show_toast("已复制", "copy", 60000)
    shot("toast")

    w._toast.hide()

    from thundertalk.ui.styled_dialog import StyledDialog
    d = StyledDialog(w, title="清空全部听写记录？", body="6 条记录会从主页移除。此操作无法撤销。",
                     accept_label="清空", cancel_label="取消", destructive=True)
    d.adjustSize()
    for _ in range(6):
        app.processEvents()
    page, box = w.grab(), d.grab()
    p = QPainter(page)
    p.fillRect(0, 0, w.width(), w.height(), QColor(0, 0, 0, 90 if theme.DARK else 40))
    p.drawPixmap((w.width() - d.width()) // 2, (w.height() - d.height()) // 2 - 30, box)
    p.end()
    page.save(str(out / "dialog.png"))

    i18n.set_language("en")
    shot("home-en")
    i18n.set_language("zh")
    w.show_onboarding()
    for _ in range(30):
        app.processEvents()
        time.sleep(0.02)
    shot("welcome")

    ov = VoiceOverlay()
    ov.show_recording()
    for i in range(60):
        ov.set_audio_level(0.02 + 0.10 * abs(((i * 37) % 23) / 23 - 0.4))
    ov.set_preview_text("这个函数现在做了三件事，读文件、解析、写缓存。先把缓存拆出去，单独写测试")
    for _ in range(40):
        app.processEvents()
        time.sleep(0.02)
    bar = ov.grab()
    bg = QPixmap(bar.size())
    bg.setDevicePixelRatio(bar.devicePixelRatio())
    bg.fill(QColor(theme.BG_BASE))
    p = QPainter(bg)
    p.drawPixmap(0, 0, bar)
    p.end()
    bg.save(str(out / "bar.png"))
    print("rendered", out, flush=True)
    os._exit(0)                                   # the pages' helper threads have nothing to finish


if __name__ == "__main__":
    dims = tuple(int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1120x780").split("x"))
    main(Path(sys.argv[1]), dims)
