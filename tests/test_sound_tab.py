"""Studio ▸ Sound: jobs it builds, results it shows, and how it shares the GPU with Compose."""
from pathlib import Path

import pytest

pytest.importorskip("pytestqt")


@pytest.fixture
def ready(monkeypatch, tmp_path):
    from thundertalk.core import foley, music, sfx
    monkeypatch.setattr(sfx, "ready", lambda *a: True)
    monkeypatch.setattr(foley, "ready", lambda: True)
    monkeypatch.setattr(music, "takes_root", lambda: tmp_path / "Music")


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


def test_description_mode_builds_an_sfx_job(qtbot, ready):
    from thundertalk.core import sfx
    from thundertalk.ui.studio.sound_tab import SoundTab
    tab = SoundTab(make_worker=FakeWorker)
    qtbot.addWidget(tab)
    tab._prompt.setText("a door slams")
    tab._engine.set_current("best")
    tab._on_engine("best")
    assert tab._go.isEnabled()
    FakeWorker.made.clear()
    tab._generate()
    w = FakeWorker.made[-1]
    assert w.kind == "sfx" and w.job["prompt"] == "a door slams" and w.job["engine"] == sfx.MOSS_ID
    assert w.job["variants"] == int(tab._takes.currentData()) and w.job["out"].endswith("take.wav")
    assert tab.busy()


def test_video_mode_needs_a_video_and_an_output(qtbot, ready, tmp_path):
    from thundertalk.ui.studio.sound_tab import SoundTab
    tab = SoundTab(make_worker=FakeWorker)
    qtbot.addWidget(tab)
    tab._mode.set_current("video")
    tab._on_mode("video")
    assert not tab._go.isEnabled()                              # no video yet
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    tab.load_video(str(video))
    assert tab._go.isEnabled()
    tab._out_mp4.setChecked(False)
    assert not tab._go.isEnabled()                              # nothing to write
    tab._out_wav.setChecked(True)
    FakeWorker.made.clear()
    tab._generate()
    w = FakeWorker.made[-1]
    assert w.kind == "foley" and w.job["video"] == str(video) and "video_out" not in w.job
    assert w.job["audio_out"].endswith("clip-sound.wav")


def test_takes_are_listed_after_a_job(qtbot, ready, tmp_path):
    from thundertalk.ui.studio.sound_tab import SoundTab
    tab = SoundTab(make_worker=FakeWorker)
    qtbot.addWidget(tab)
    tab._kind = "sfx"
    tab._on_done({"outputs": [str(tmp_path / f"t-{i}.wav") for i in (1, 2)], "seeds": [4, 5], "seconds": 2.0})
    assert [r.index for r in tab._rows] == [1, 2]
    assert "seed" not in tab._rows[0]._label.text().lower() and "种子" not in tab._rows[0]._label.text()
    tab._kind = "sfx"
    tab._on_done({"outputs": [str(tmp_path / "t-1.wav")], "seeds": [9], "seconds": 2.0})
    assert len(tab._rows) == 3 and len(tab._groups) == 2        # a new job's takes go on top; the old ones stay
    assert tab._groups[0].rows[0].path.endswith("t-1.wav")
    for _ in range(10):
        tab._kind = "sfx"
        tab._on_done({"outputs": [str(tmp_path / "t-1.wav")], "seconds": 2.0})
    assert len(tab._groups) == 6                                # only the last few jobs are kept


def test_sound_and_compose_never_run_together(qtbot, ready):
    from thundertalk.ui.pages.studio_page import StudioPage
    from thundertalk.ui.studio.sound_tab import SoundTab

    class Heavy(SoundTab):
        pass
    page = StudioPage(compose=True, make_compose=lambda s: _busy_stub(), make_sound=lambda s: Heavy(make_worker=FakeWorker))
    qtbot.addWidget(page)
    page.sound_tab._job = object()                              # Sound is working
    page._on_heavy_busy(True)
    assert page.compose_tab.blocked
    page.sound_tab._job = None
    page.compose_tab.working = True                             # Compose is working
    page._on_heavy_busy(True)
    assert page.sound_tab._blocked


def test_a_video_dropped_on_the_sound_tab_goes_to_sound(qtbot, ready, tmp_path):
    from thundertalk.ui.pages.studio_page import StudioPage
    page = StudioPage(compose=False)
    qtbot.addWidget(page)
    page.show_tab("sound")
    got = []
    page.sound_tab.load_video = got.append
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")

    class Mime:
        def urls(self):
            from PySide6.QtCore import QUrl
            return [QUrl.fromLocalFile(str(video))]

    class Ev:
        def mimeData(self):
            return Mime()
    page.dropEvent(Ev())
    assert got == [str(video)]


def _busy_stub():
    from PySide6.QtCore import Signal
    from PySide6.QtWidgets import QWidget

    class BusyStub(QWidget):
        """Compose stand-in: records being blocked, reports busy when told to."""
        busy_changed = Signal(bool)
        navigate = Signal(str)
        toast = Signal(str, str)

        def __init__(self):
            super().__init__()
            self.blocked, self.working = False, False

        def busy(self):
            return self.working

        def set_blocked(self, on):
            self.blocked = on

        def set_engine(self, engine):
            pass

        def stop_playback(self):
            pass

        def refresh(self):
            pass

        def retranslate(self):
            pass

        def shutdown(self):
            pass
    return BusyStub()


def test_a_second_job_waits_in_the_queue_and_the_modes_stay_usable(qtbot, ready, tmp_path):
    from thundertalk.ui.studio.sound_tab import SoundTab
    tab = SoundTab(make_worker=FakeWorker)
    qtbot.addWidget(tab)
    tab._mode.set_current("text")
    tab._on_mode("text")
    tab._prompt.setText("door creak")
    FakeWorker.made.clear()
    tab._generate()
    assert len(FakeWorker.made) == 1 and tab._job is not None
    assert tab._mode.isEnabled() and tab._go.isEnabled()        # still usable while it works
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"x")
    tab.load_video(str(video))                                   # switch to video mid-job
    tab._generate()
    assert len(FakeWorker.made) == 1 and len(tab._queue) == 1    # queued, not started
    tab._on_finished()
    assert len(FakeWorker.made) == 2 and FakeWorker.made[-1].kind == "foley" and not tab._queue


def test_no_seed_in_the_interface():
    import inspect
    from thundertalk.ui.studio import sound_tab
    src = inspect.getsource(sound_tab.SoundTab)
    assert "_seed" not in src and "OptionalIntField" not in src
