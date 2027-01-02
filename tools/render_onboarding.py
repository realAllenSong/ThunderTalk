"""Capture the real first-run widgets offscreen, with OS permissions faked.

Run with a throwaway HOME and PYTHONPATH=$PWD; use an uncommitted output directory.
No audio capture, permission prompts, downloads or model loading are performed.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from thundertalk.core import i18n, platform_utils
from thundertalk.core.history import HistoryStore
from thundertalk.core.models import HardwareInfo
from thundertalk.core.settings import Settings
from thundertalk.core.state import AppState
from thundertalk.ui import theme
from thundertalk.ui.main_window import MainWindow
from thundertalk.ui.pages import models_page
from thundertalk.ui.studio import speak_tab


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not Path.home().name.startswith("fresh-home-"):
        raise SystemExit("Use a throwaway HOME named fresh-home-*; this tool resets its synthetic history.")
    args.output.mkdir(parents=True, exist_ok=True)
    platform_utils.check_microphone = lambda: "not_determined"
    platform_utils.check_accessibility = lambda: False
    models_page.detect_hardware = lambda: HardwareInfo("Apple M3 Max", 36, "Apple M3 Max", "apple-silicon")
    speak_tab.AUTO_PRELOAD = False
    if not hasattr(MainWindow, "accept_onboarding_dictation"):
        MainWindow._setup_macos_titlebar = lambda self: None
    if sys.platform == "darwin" and QGuiApplication.platformName() != "offscreen":
        # Real Mac fonts and sizes, without a window, a Dock icon or taking focus.
        from AppKit import NSApplication
        NSApplication.sharedApplication().setActivationPolicy_(2)
    app = QApplication([])
    theme.set_appearance(app, "light")
    began = time.perf_counter()
    timings = []
    for language in ("en", "zh"):
        i18n.set_language(language)
        for width, height in ((1120, 780), (900, 620)):
            settings, state = Settings(), AppState()
            history = HistoryStore()
            history.clear()
            window = MainWindow(settings, history, state)
            window.resize(width, height)
            window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            window.show()
            window.show_onboarding()
            app.processEvents()
            window.models_page.wait_background()
            app.processEvents()
            timings.append(time.perf_counter() - began)
            overlay = window._onboarding
            shots = [("language", 0, None), ("model", 1, None), ("permissions", 2, None)]
            shots += [(f"tour{i + 1}", 3, i) for i in range(4)] + [("try-waiting", 4, None), ("done-waiting", 5, None)]
            def shoot(name):
                app.processEvents()
                window.grab().save(str(args.output / f"{language}-{width}x{height}-{name}.png"))
                text = [label.text() for label in overlay.findChildren(QLabel) + overlay.findChildren(QPushButton)
                        if label.isVisible() and label.text()]
                (args.output / f"{language}-{width}x{height}-{name}.txt").write_text("\n".join(text))
            for name, step, feature in shots:
                if step == 2 and overlay._dl_phase == "idle":
                    overlay._dl_phase = "downloading"        # drawn, not downloaded
                overlay._go(step, animate=False)
                overlay._on_dl_progress(overlay._rec.id, 34, "412 / 1212 MB")
                if feature is not None:
                    overlay._show_feature(feature)
                shoot(name)
            overlay._dl_phase = "idle"
            state.set_model_ready(overlay._rec.id)
            platform_utils.check_microphone = lambda: "authorized"
            platform_utils.check_accessibility = lambda: True
            state.refresh_permissions()
            for name, step in (("granted", 2), ("try", 4), ("done", 5)):
                overlay._go(step, animate=False)
                shoot(name)
            overlay._go(4, animate=False)
            overlay.accept_dictation("你好，这是我说的第一句话。" if language == "zh" else "Hello, this is my first sentence.")
            shoot("success")
            history.add("Hello, ThunderTalk. 你好，语音输入。", 3.6, 637, overlay._rec.id)
            window.home_page.refresh()
            overlay._finish(True)
            app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            app.processEvents()
            window.grab().save(str(args.output / f"{language}-{width}x{height}-main.png"))
            window.hide()
            window.deleteLater()
            app.processEvents()
            platform_utils.check_microphone = lambda: "not_determined"
            platform_utils.check_accessibility = lambda: False
    print(json.dumps({"first_window_seconds_after_imports": timings[0],
                      "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                      "torch_imported": "torch" in sys.modules, "captures": len(list(args.output.glob("*.png")))}))


if __name__ == "__main__":
    main()
