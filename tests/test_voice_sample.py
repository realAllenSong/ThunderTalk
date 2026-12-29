"""A voiceprint made on the spot: what is accepted, what is refused, and who gets the microphone."""
import numpy as np
import pytest

from thundertalk.core import my_voice as mv
from thundertalk.core import voice_sample as vs

SR = mv.SR
ME, YOU = np.eye(192, dtype=np.float32)[:2]


def speech(seconds, tone, level=0.1):
    """Syllables with gaps; ``tone`` tells the fake embedder who is talking."""
    n = np.arange(int(seconds * SR)) / SR
    return (level * np.sin(2 * np.pi * tone * n) * (np.sin(2 * np.pi * 2 * n) > -0.4)).astype(np.float32)


def embed(w):
    f = np.fft.rfftfreq(len(w), 1 / SR)[int(np.argmax(np.abs(np.fft.rfft(w))))]
    return ME if f < 300 else YOU


@pytest.mark.parametrize("x,want", [
    (None, "silent"), (np.zeros(0, np.float32), "silent"), (np.zeros(30 * SR, np.float32), "silent"),
    (speech(8, 200), "short"), (speech(30, 200, 0.0012), "quiet"),
    (np.concatenate([speech(16, 200), speech(14, 600)]), "two_voices"), (speech(30, 200), "")])
def test_only_a_usable_reading_makes_a_voiceprint(x, want):
    got = vs.check(x, embed)
    assert got.problem == want and (got.profile is not None) == (want == "")
    if got.profile:
        assert mv.ready(got.profile) and float(got.profile.matrix[0] @ ME) > 0.99


def test_the_automatic_stop_is_enough_for_a_profile():
    x = speech(60, 200)
    n = next(i for i in range(SR, len(x), SR // 4) if vs.voiced_seconds(x[:i]) >= vs.TARGET_S)
    assert n / SR < 30 and vs.check(x[:n], embed).problem == ""


def test_a_new_sample_leads_and_a_previous_person_is_dropped(tmp_path):
    p = tmp_path / "profile.json"
    new = mv.Profile([ME.tolist()], 21, 0, "recorded")
    same = vs.adopt(new, mv.Profile([(ME * .9 + YOU * .1).tolist()], 100, 0, "history"), p)
    assert len(same.prints) == 2 and same.seconds == 121 and same.prints[0] == ME.tolist()
    other = vs.adopt(new, mv.Profile([YOU.tolist()] * 8, 900, 0, "history"), p)
    assert other.prints == [ME.tolist()] and other.seconds == 21
    assert mv.load_profile(p).source == "recorded" and mv.ready(mv.load_profile(p))
    assert oct(p.stat().st_mode)[-3:] == "600"


# ── the widget ──
class Mic:
    is_recording, current_rms = True, 0.1

    def __init__(self, **k):
        self.x, self.stopped = speech(1, 200), False

    def start(self, device):
        self.device = device

    def snapshot(self):
        return self.x

    def stop(self):
        self.stopped = True
        return self.x


@pytest.fixture
def box(qapp_or_new, monkeypatch, tmp_path):
    from thundertalk.ui import voice_sample as ui
    made = []
    monkeypatch.setattr(ui, "AudioRecorder", lambda **k: made.append(Mic()) or made[-1])
    monkeypatch.setattr(ui, "_fetch_models", lambda: box.models)
    monkeypatch.setattr(mv, "profile_path", lambda: tmp_path / "profile.json")
    monkeypatch.setattr(mv, "_default_embed", embed)

    class box:
        models, mics, conf = True, made, {"mute_speakers": False, "microphone": "auto"}

        class settings:
            get = staticmethod(lambda k: box.conf.get(k))
            set = staticmethod(lambda k, v: box.conf.__setitem__(k, v))
    ui._live.clear()
    box.busy = False
    box.w = ui.VoiceSample(box.settings, lambda: box.busy)
    yield box
    box.w.cancel()
    ui._live.clear()


@pytest.fixture
def qapp_or_new():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def settle(w, qapp, phases=("done", "failed")):
    import time
    end = time.time() + 20
    while w.phase not in phases and time.time() < end:
        qapp.processEvents()
        time.sleep(.01)


def test_reading_it_through_turns_only_my_voice_on(box, qapp_or_new):
    from thundertalk.ui import voice_sample as ui
    box.w.start()
    assert box.w.phase == "recording" and ui.recording()
    box.w._tick()
    assert box.w.phase == "recording"                    # one second is not enough
    box.mics[0].x = speech(30, 200)
    box.w._tick()                                        # stops by itself
    settle(box.w, qapp_or_new)
    assert box.w.phase == "done" and box.conf["my_voice_only"] is True and box.mics[0].stopped
    assert mv.ready(mv.load_profile()) and box.w._audio is None


def test_a_fast_reader_is_asked_for_a_few_more_words(box, qapp_or_new, monkeypatch):
    from thundertalk.core.i18n import t
    box.w.start()
    box.mics[0].x = speech(12, 200)
    box.w._tick()
    assert box.w._status.text() == t("vs.recording")
    box.w._grew -= 5
    box.w._tick()
    assert box.w._status.text() == t("vs.more") and box.w.phase == "recording"


def test_a_failed_download_does_not_ask_to_read_again(box, qapp_or_new):
    box.models = False
    box.w.start()
    box.mics[0].x = speech(30, 200)
    box.w._tick()
    settle(box.w, qapp_or_new)
    assert box.w.phase == "failed" and box.w._why == "download" and "my_voice_only" not in box.conf
    box.models = True
    box.w._on_button()
    settle(box.w, qapp_or_new, ("done",))
    assert box.w.phase == "done" and len(box.mics) == 1


def test_a_dictation_takes_the_microphone(box, qapp_or_new):
    from thundertalk.ui import voice_sample as ui
    box.w.start()
    ui.interrupt()
    assert box.mics[0].stopped and box.w.phase == "failed" and box.w._why == "interrupted"
    box.busy = True
    box.w.start()
    assert box.w._why == "busy" and len(box.mics) == 1


def test_leaving_while_it_checks_saves_nothing(box, qapp_or_new):
    box.w.start()
    box.mics[0].x = speech(30, 200)
    box.w._finish()
    box.w.cancel()
    for _ in range(50):
        qapp_or_new.processEvents()
    import time
    time.sleep(.5)
    qapp_or_new.processEvents()
    assert box.w.phase == "idle" and mv.load_profile() is None and "my_voice_only" not in box.conf


def test_every_text_exists_in_both_languages():
    import re
    from pathlib import Path
    from thundertalk.core.i18n_extra import EXTRA
    from thundertalk.ui import voice_sample as ui
    keys = set(re.findall(r'"(vs\.[a-z_.]+)"', Path(ui.__file__).read_text("utf-8")))
    keys |= {f"vs.err.{k}" for k in ("short", "silent", "quiet", "two_voices", "download", "mic", "busy", "interrupted", "failed")}
    keys |= {f"vs.{p}" for p in ("idle", "starting", "recording", "checking", "done", "more")}
    for k in keys:
        assert EXTRA[k]["en"] and EXTRA[k]["zh"], k


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_no_text_is_cut_in_any_state_of_the_window(qapp, monkeypatch, lang):
    """2026-12-23: once recording started, the progress bar took 14 px from the text to read."""
    from PySide6.QtWidgets import QLabel

    from thundertalk.core import i18n
    from thundertalk.ui import voice_sample as ui
    monkeypatch.setattr(i18n, "LANG", lang)
    d = ui.VoiceSampleDialog(None, {})
    d.show()
    s = d.sample
    whys = [k[7:] for k in i18n._STRINGS if k.startswith("vs.err.")]
    heights = []
    for phase, why in [(p, "") for p in (ui.IDLE, ui.STARTING, ui.RECORDING, "more", ui.CHECKING, ui.DONE)] + [
            (ui.FAILED, w) for w in whys]:
        s._why = why
        if phase == "more":
            s._say(i18n.t("vs.more"))
        else:
            s._set(phase)
        for _ in range(4):
            qapp.processEvents()
        heights.append(d.height())
        for label in d.findChildren(QLabel):
            assert label.height() >= label.heightForWidth(label.width()), (phase, why, label.text()[:30])
    assert heights[2] == heights[0], "the window jumps when recording starts"
    s.phase = ui.IDLE
    d.close()


@pytest.mark.parametrize("level", [None, 20, 100])
def test_voice_sample_finishes_playback_transition_and_restores_on_cancel(box, qapp_or_new, monkeypatch, level):
    from concurrent.futures import Future
    from thundertalk.ui import voice_sample as ui

    events = []
    box.conf.pop("mute_speakers")
    box.conf["recording_volume_percent"] = level

    class Session:
        def __init__(self, percent):
            events.append(percent)
            self.ready = Future()
            self.ready.set_result(None)

        def microphone_transition(self, phase):
            events.append(phase)

        def synchronize(self):
            assert box.mics and box.mics[0].is_recording
            events.append("sync")
            return self.ready

        def restore(self):
            events.append("restore")

    monkeypatch.setattr(ui, "mute_system_audio", Session)
    box.w.start()
    settle(box.w, qapp_or_new, ("recording", "failed"))
    assert box.w.phase == "recording"
    box.w.cancel()
    assert events == ([] if level == 100 else [level or 0, "open", "sync", "close", "restore"])
