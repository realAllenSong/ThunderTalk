"""Pages and text boxes have no scroll bar: a thin thumb shows while you scroll, then goes."""
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QAbstractScrollArea, QApplication, QComboBox, QLabel, QPlainTextEdit, QTextBrowser

from thundertalk.ui.widgets import ScrollThumb, column_scroll, quiet_scroll


def _page(rows=80):
    scroll, col = column_scroll()
    for i in range(rows):
        col.addWidget(QLabel(f"row {i}"))
    scroll.resize(500, 300)
    scroll.show()
    for _ in range(50):                                 # the range follows a few layout passes
        QApplication.processEvents()
        if rows < 10 or scroll.verticalScrollBar().maximum() > 0:
            break
    return scroll, scroll.findChild(ScrollThumb)


def _wheel(area, dy=-120):
    at = QPointF(50, 50)
    QApplication.sendEvent(area.viewport(), QWheelEvent(
        at, area.viewport().mapToGlobal(at), QPoint(0, dy), QPoint(0, dy), Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))


def _mouse(w, kind, y):
    at = QPointF(8, y)
    held = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseButtonRelease else Qt.MouseButton.LeftButton
    QApplication.sendEvent(w, QMouseEvent(kind, at, w.mapToGlobal(at), Qt.MouseButton.LeftButton, held,
                                          Qt.KeyboardModifier.NoModifier))


def test_it_shows_on_the_wheel_takes_no_width_and_fades(qapp):
    scroll, thumb = _page()
    assert not thumb.isVisible() and not scroll.verticalScrollBar().isVisible()
    assert scroll.viewport().width() == scroll.width()
    _wheel(scroll)
    assert thumb.isVisible() and scroll.verticalScrollBar().value() > 0
    thumb._leave()
    thumb._fade.setCurrentTime(thumb._fade.duration())
    QApplication.processEvents()
    assert not thumb.isVisible()


def test_a_page_that_fits_never_shows_it(qapp):
    scroll, thumb = _page(rows=2)
    _wheel(scroll)
    assert not thumb.isVisible()


def test_it_can_be_dragged_to_the_end_and_back(qapp):
    scroll, thumb = _page()
    thumb.reveal()
    bar, start = scroll.verticalScrollBar(), thumb._thumb().center().y()
    _mouse(thumb, QEvent.Type.MouseButtonPress, start)
    _mouse(thumb, QEvent.Type.MouseMove, start + thumb.height())
    assert bar.value() == bar.maximum()
    _mouse(thumb, QEvent.Type.MouseMove, start)
    assert bar.value() == 0
    _mouse(thumb, QEvent.Type.MouseButtonRelease, start)
    _mouse(thumb, QEvent.Type.MouseButtonPress, thumb.height() - 2)      # beside the thumb: one page on
    assert bar.value() == min(bar.maximum(), bar.pageStep())


def test_a_text_box_scrolls_the_same_way(qapp):
    box = QPlainTextEdit("line\n" * 200)
    quiet_scroll(box)
    box.resize(200, 100)
    box.show()
    _wheel(box)
    assert box.findChild(ScrollThumb).isVisible() and not box.verticalScrollBar().isVisible()


def test_no_page_of_the_app_still_has_a_bar(qapp, tmp_path, monkeypatch):
    from thundertalk.core import settings as core
    from thundertalk.core.history import HistoryStore
    from thundertalk.core.state import AppState
    from thundertalk.ui.main_window import MainWindow
    from thundertalk.ui.studio import speak_tab
    monkeypatch.setattr(core, "_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(speak_tab, "AUTO_PRELOAD", False)
    w = MainWindow(core.Settings(), HistoryStore(), AppState("cmd_r"))
    for key in ("transcribe", "speak", "compose", "sound"):
        w.studio_page.show_tab(key)
    lists = {c.view() for c in w.findChildren(QComboBox)}
    left = [type(a).__name__ for a in w.findChildren(QAbstractScrollArea)
            if a not in lists and a.verticalScrollBarPolicy() != Qt.ScrollBarPolicy.ScrollBarAlwaysOff
            and not isinstance(a, QTextBrowser)]
    assert not left, left
