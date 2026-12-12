"""The Models page fits the narrowest window (900 px) without a sideways scroll."""
import pytest
from PySide6.QtWidgets import QScrollArea


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_models_page_does_not_scroll_sideways_at_the_minimum_window(qtbot, isolated_home, monkeypatch, lang):
    from thundertalk.core import i18n, platform_utils as pu
    from thundertalk.core.history import HistoryStore
    from thundertalk.core.models import HardwareInfo
    from thundertalk.core.settings import Settings
    from thundertalk.core.state import AppState
    from thundertalk.ui.main_window import MainWindow
    from thundertalk.ui.pages import models_page
    monkeypatch.setattr(i18n, "LANG", lang)
    monkeypatch.setattr(pu, "check_microphone", lambda: "authorized")
    monkeypatch.setattr(pu, "check_accessibility", lambda: True)
    monkeypatch.setattr(models_page, "detect_hardware",
                        lambda: HardwareInfo("Apple M3 Max", 36, "Apple M3 Max", "apple-silicon"))
    w = MainWindow(Settings(), HistoryStore(), AppState())
    qtbot.addWidget(w)
    w.resize(w.minimumSize())
    w.show()
    page = w.models_page
    w._stack.setCurrentWidget(page)
    page.wait_background()
    qtbot.wait(50)
    scroll = page.findChild(QScrollArea)
    try:
        assert w.width() == 900
        assert scroll.horizontalScrollBar().maximum() == 0
        assert scroll.widget().width() <= scroll.viewport().width()
    finally:
        page.shutdown_downloads()
        w.hide()


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_a_meta_line_never_breaks_inside_the_chip_name(monkeypatch, lang):
    from thundertalk.core import i18n
    from thundertalk.ui.model_facts import facts_text, keep_chip
    monkeypatch.setattr(i18n, "LANG", lang)
    line = facts_text("2B", 2900, False, "qwen_mlx_tuned")
    assert "M3\u00a0Max" in line and "M3 Max" not in line
    assert keep_chip("约实时速度 · Apple 芯片") == "约实时速度 · Apple\u00a0芯片"
    assert keep_chip("about 45 s a take on an M3 Max") == "about 45 s a take on an M3\u00a0Max"
