"""The real window, page by page, in one appearance. Offscreen, demo content, a throwaway HOME; nothing is loaded.

    python tools/render_appearance.py OUT light|dark|light-dark|dark-light [WxH]

"light-dark" opens every page in light, switches while they are open and then takes the pictures: they must
equal the ones of a start in dark (tools/compare_renders.py). TT_LANG=en for English.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REAL = Path.home()
HOME = Path(tempfile.mkdtemp(prefix="tt-look-"))
(HOME / ".thundertalk").mkdir()
if (REAL / ".thundertalk/models").exists():
    (HOME / ".thundertalk/models").symlink_to(REAL / ".thundertalk/models")      # names and sizes only
os.environ.update(HOME=str(HOME), QT_QPA_PLATFORM="offscreen", HF_HUB_OFFLINE="1")
os.environ.setdefault("QT_SCALE_FACTOR", "2")

from PySide6.QtCore import QEvent  # noqa: E402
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
PAGES = ["home", "models", "hotwords", "proofread", "settings", "about"]
STUDIO = ["transcribe", "speak", "compose", "sound"]


def main(out: Path, looks: list, size) -> None:
    out.mkdir(parents=True, exist_ok=True)
    app = QApplication([])
    theme.start_appearance(app, looks[0])
    lang = os.environ.get("TT_LANG", "zh")
    i18n.set_language(lang)
    from thundertalk.ui.main_window import MainWindow
    from thundertalk.ui.onboarding import OnboardingOverlay
    from thundertalk.ui.overlay import VoiceOverlay
    from thundertalk.ui.review_overlay import ReviewOverlay
    from thundertalk.ui.studio import speak_tab
    from thundertalk.ui.studio.parts import PlayerBar
    from thundertalk.ui.styled_dialog import StyledDialog
    speak_tab.AUTO_PRELOAD = False
    store = HistoryStore()
    noon = time.mktime(time.localtime()[:3] + (12, 0, 0, 0, 0, -1))
    for ago, secs, text in reversed(SAID):
        store.add(text, secs, 210, MODEL, timestamp=noon - ago * 60)
    settings = Settings()
    settings._data.update(active_model_id=MODEL, language=lang, hotwords=["Qwen3-ASR", "逐日", "LlamaIndex"])
    state = AppState("cmd_r")
    w = MainWindow(settings, store, state)
    state.set_model_ready(MODEL)
    w.resize(*size)
    w.show()
    dialog = StyledDialog(w, title="清空全部听写记录？", body="6 条记录会从主页移除。此操作无法撤销。",
                          accept_label="清空", cancel_label="取消", destructive=True)
    dialog.adjustSize()
    setup = OnboardingOverlay(w.centralWidget(), settings, state, w.models_page)
    setup.hide()
    bar, review = VoiceOverlay(), ReviewOverlay()
    from thundertalk.core import voices
    from thundertalk.core.transcribe import Segment, Transcript
    from thundertalk.ui.promo_popups import MilestoneDialog, WhatsNewDialog
    from thundertalk.ui.recommend_dialog import RecommendDialog
    from thundertalk.ui.studio.clone_dialog import CloneDialog
    from thundertalk.ui.voice_sample import VoiceSampleDialog
    w.proofread_page._detect_clis_fn = lambda *_a, **_k: []          # the real ones answer when they like
    w.proofread_page._detect_servers_fn = lambda *_a, **_k: []
    extra = {"recommend": RecommendDialog(w), "whatsnew": WhatsNewDialog(w, "1.34.0", ("whatsnew.dark", "whatsnew.tones")),
             "milestone": MilestoneDialog(w, 10), "voice-sample": VoiceSampleDialog(w, settings),
             "clone": CloneDialog(w, None, voices.VoiceLibrary())}
    for d in extra.values():
        d.adjustSize()
    lines = ["大家好，今天聊聊新版图标。", "I think the dark one reads better at 16 px.", "那就先定深色，周三之前给初稿。"] * 3
    talk = Transcript([Segment(i * 4.0, i * 4.0 + 3.5, x, f"S{i % 3}") for i, x in enumerate(lines)], 36.0,
                      "Qwen3-ASR", 2.0, has_speakers=True, title="设计例会",
                      notes="## 摘要\n先定深色版。\n\n## 待办\n- 周三之前给初稿")
    wave = np.sin(np.linspace(0, 900, 48000)) * np.abs(np.sin(np.linspace(0, 9, 48000))) * 0.6
    w.studio_page.compose_tab._lyrics.setPlainText("[verse]\n灯还亮着\n[oops]\nhold the line") if hasattr(
        w.studio_page.compose_tab, "_lyrics") else None
    bar.show_recording()
    bar.set_preview_text("这个函数现在做了三件事，读文件、解析、写缓存。先把缓存拆出去，单独写测试")
    bar._timer.stop() if hasattr(bar, "_timer") else None

    w.studio_page.transcribe_tab._show_result(talk)

    def settle(n=8):
        for _ in range(n):
            app.processEvents()
            app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            time.sleep(0.015)

    def tour(take):
        for page in PAGES:
            w.navigate(page)
            settle(40 if page == "proofread" else 8)      # it looks for installed command-line tools first
            take(w, page)
            if page in ("settings", "models"):
                owner = w.settings_page if page == "settings" else w.models_page
                for key in owner._tab_keys if page == "settings" else ("translate", "cloud"):
                    if page == "settings":
                        owner._tabs.set_current(key)
                        owner._tabs.changed.emit(key)
                    else:
                        owner.show_tab(key)
                    settle()
                    take(w, f"{page}-{key}")
                    for area in owner.findChildren(QScrollArea):
                        if area.isVisible():
                            area.verticalScrollBar().setValue(600)
                    settle(3)
                    take(w, f"{page}-{key}-2")
                    for area in owner.findChildren(QScrollArea):
                        area.verticalScrollBar().setValue(0)
                if page == "settings":
                    owner._tabs.set_current("dictation")
                    owner._tabs.changed.emit("dictation")
                else:
                    owner.show_tab("dictation")
        w.navigate("studio")
        for key in STUDIO:
            w.studio_page.show_tab(key)
            settle()
            take(w, f"studio-{key}")
        w.studio_page.show_tab("transcribe")
        tab = w.studio_page.transcribe_tab
        for player in tab.findChildren(PlayerBar):
            player.set_audio(wave.astype(np.float32), 24000)
        settle(20)
        tall = tab.window().size()
        w.resize(size[0], 1900)
        settle(20)
        take(w, "transcript")
        w.resize(tall)
        for name, d in extra.items():
            take(d, f"dialog-{name}")
        w.navigate("home")
        w.show_toast("已复制", "copy", 60000)
        settle()
        take(w, "toast")
        w._toast.hide()
        take(dialog, "dialog")
        setup.setGeometry(w.centralWidget().rect())
        setup.show()
        setup.raise_()
        settle()
        for i in range(setup._stack.count() if hasattr(setup, "_stack") else 1):
            if hasattr(setup, "_stack"):
                setup._stack.setCurrentIndex(i)
            settle(4)
            take(setup, f"setup-{i}")
        setup.hide()
        take(bar, "bar")
        take(review, "review")

    def save(widget, name):
        pix = widget.grab()
        under = QPixmap(pix.size())
        under.setDevicePixelRatio(pix.devicePixelRatio())
        under.fill(QColor(theme.BG_BASE))
        p = QPainter(under)
        p.drawPixmap(0, 0, pix)
        p.end()
        under.save(str(out / f"{name}.png"))

    for look in looks[1:]:
        tour(lambda *_: None)
        began = time.perf_counter()
        theme.set_appearance(app, look)
        app.processEvents()
        print(f"switch to {look}: {(time.perf_counter() - began) * 1000:.0f} ms, {len(app.allWidgets())} widgets")
    tour(save)
    print("rendered", out, flush=True)
    os._exit(0)                                   # the pages' helper threads have nothing to finish


if __name__ == "__main__":
    dims = tuple(int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1120x780").split("x"))
    main(Path(sys.argv[1]), sys.argv[2].split("-"), dims)
