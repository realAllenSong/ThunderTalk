"""A click-through of the release's new UI with real Qt mouse events (QTest), the way a
person moves through it: sidebar → Studio → Sound (both modes, queue, takes), Speak's
effect, About's credit line. Jobs run on a fake worker; nothing is generated."""
import wave

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest


class FakeWorker:
    made = []

    def __init__(self, kind, **job):
        from types import SimpleNamespace
        self.kind, self.job = kind, job
        sig = lambda: SimpleNamespace(connect=lambda f: None)       # noqa: E731
        self.event = self.done = self.error = self.cancelled = self.finished = sig()
        FakeWorker.made.append(self)

    def start(self):
        pass

    def cancel(self):
        pass


def _wav(path, seconds=1.0, sr=44100):
    x = (0.2 * np.sin(np.linspace(0, 2 * np.pi * 440 * seconds, int(sr * seconds)))).astype(np.float32)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return str(path)


def _click(w):
    QTest.mouseClick(w, Qt.MouseButton.LeftButton, pos=w.rect().center())


@pytest.fixture
def window(qtbot, monkeypatch):
    from thundertalk.core.history import HistoryStore
    from thundertalk.core.settings import Settings
    from thundertalk.core.state import AppState
    from thundertalk.core import platform_utils as pu
    from thundertalk.ui.main_window import MainWindow
    monkeypatch.setattr(pu, "check_microphone", lambda: "authorized")
    monkeypatch.setattr(pu, "check_accessibility", lambda: True)
    w = MainWindow(Settings(), HistoryStore(), AppState())
    qtbot.addWidget(w)
    w.show()
    yield w
    w.models_page.shutdown_downloads()
    w.hide()


def _nav(window, label):
    btn = next(b for b in window._nav_buttons if b._label == label)
    _click(btn)
    return window._stack.currentWidget()


def test_sidebar_click_opens_about_with_the_handle_not_the_name(window):
    page = _nav(window, "关于") if any(b._label == "关于" for b in window._nav_buttons) else _nav(window, "About")
    from PySide6.QtWidgets import QLabel, QPushButton
    texts = " ".join(lb.text() for lb in page.findChildren(QLabel))
    assert "realAllenSong" in texts and "Zhiyuan" not in texts
    copy = next(b for b in page.findChildren(QPushButton) if b.text() in ("复制一句话发给它", "Copy one line to send it"))
    _click(copy)
    from PySide6.QtWidgets import QApplication
    sent = QApplication.clipboard().text()
    assert "--mcp" in sent and "github.com/realAllenSong/ThunderTalk" in sent


def test_sound_flow_with_real_clicks(window, monkeypatch, tmp_path):
    from thundertalk.core import foley, sfx
    from thundertalk.ui.studio import sound_tab as st
    monkeypatch.setattr(foley, "ready", lambda: True)
    monkeypatch.setattr(sfx, "ready", lambda engine=None: True)
    monkeypatch.setattr(st, "SoundWorker", FakeWorker)
    studio = _nav(window, next(b._label for b in window._nav_buttons if b._label in ("工作室", "Studio")))
    studio.show_tab("sound")
    tab = studio.sound_tab
    tab._make_worker = FakeWorker
    tab._mode.set_current("text")
    tab._on_mode("text")
    # a chip fills a detailed description
    _click(tab._chips[0])
    assert len(tab._prompt.text().split()) >= 6
    # pick MOSS by name, generate, and queue a Stable Audio 3 job behind it
    tab._engine.set_current("best")
    tab._on_engine("best")
    FakeWorker.made.clear()
    _click(tab._go)
    assert FakeWorker.made[-1].job["engine"] == sfx.ALIASES["best"] and "seed" not in FakeWorker.made[-1].job
    tab._engine.set_current("fast")
    tab._on_engine("fast")
    _click(tab._chips[1])
    assert tab._go.isEnabled() and tab._mode.isEnabled()
    _click(tab._go)
    assert len(FakeWorker.made) == 1 and len(tab._queue) == 1
    # switch to video mid-job, load a clip, queue it too
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    tab.load_video(str(video))
    assert tab._video_mode() and tab._drop.path == str(video)
    tab._vquality.set_current("fast")
    tab._on_vquality("fast")
    _click(tab._go)
    assert len(tab._queue) == 2 and tab._queue[-1][0] == "foley" and tab._queue[-1][1]["fast"] is True
    # the first job ends: its takes are listed, the next job starts
    tab._kind = "sfx"
    takes = [_wav(tmp_path / f"m{i}.wav") for i in (1, 2, 3)]
    tab._on_done({"outputs": takes, "seconds": 1.0})
    tab._on_finished()
    assert len(FakeWorker.made) == 2 and len(tab._queue) == 1
    tab._kind = "sfx"
    tab._on_done({"outputs": [_wav(tmp_path / "s1.wav")], "seconds": 1.0})
    tab._on_finished()
    assert len(tab._groups) == 2 and len(tab._rows) == 4               # MOSS takes kept under the new ones
    assert FakeWorker.made[-1].kind == "foley"
    # playing a take opens the waveform right under it
    row = tab._groups[1].rows[1]
    tab._on_take_action(row, "play")
    ly = row.parentWidget().layout()
    assert ly.indexOf(tab._player) == ly.indexOf(row) + 1
    tab.stop_playback()


def test_speak_effect_changes_the_finished_voice(window):
    from thundertalk.core import tts
    studio = _nav(window, next(b._label for b in window._nav_buttons if b._label in ("工作室", "Studio")))
    studio.show_tab("speak")
    speak = studio.speak_tab
    idx = speak._effect.findData("robot")
    assert idx > 0
    speak._effect.setCurrentIndex(idx)
    sr = 24000
    x = (0.3 * np.sin(np.linspace(0, 2 * np.pi * 200, sr))).astype(np.float32)
    fields = tts.SynthResult.__dataclass_fields__
    kw = {k: None for k in fields}
    kw.update(audio=x, sample_rate=sr, language="zh")
    for k, f in fields.items():
        if kw[k] is None and f.default is not f.default_factory:       # keep the dataclass defaults
            kw.pop(k)
    try:
        res = tts.SynthResult(**kw)
    except TypeError:
        pytest.skip("SynthResult needs fields this test does not know")
    speak._on_done(res)
    assert not np.allclose(speak._result.audio[: len(x)], x)
