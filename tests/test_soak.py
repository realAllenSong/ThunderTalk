"""The repeated-use check must notice what it is there for."""
import pytest

from thundertalk import soak

GOOD = {"takes": 100, "stuck": False, "not_opened": 0, "not_played": 0, "slowest_open_s": 0.1, "slowest_stop_s": 0.2,
        "growth": {"threads": 0, "files": 0, "memory_mb": 5}, "texts": 1}


def test_a_clean_run_passes():
    assert soak.verdict(GOOD) == []


@pytest.mark.parametrize("change", [
    {"stuck": True}, {"takes": 3}, {"not_opened": 1}, {"not_played": 1}, {"slowest_stop_s": 2.0}, {"texts": 2},
    {"growth": {"threads": 9, "files": 0, "memory_mb": 0}}, {"growth": {"threads": 0, "files": 40, "memory_mb": 0}},
    {"growth": {"threads": 0, "files": 0, "memory_mb": 900}}])
def test_each_kind_of_trouble_fails_it(change):
    assert len(soak.verdict({**GOOD, **change})) == 1


def test_it_stops_at_a_stuck_call_and_counts_what_did_not_open(monkeypatch):
    from thundertalk.core import audio, audio_executor, playback, priority
    monkeypatch.setattr(priority, "DICTATION", priority.DictationPriority())
    calls = {"n": 0}

    class Rec:
        is_recording = False

        @staticmethod
        def list_devices(): return ["Someone's AirPods"]
        def start(self, device):
            assert device is None                     # never picked a headset by name
            calls["n"] += 1
        def stop(self): return None

    class Play:
        def load(self, x, sr): pass
        def play(self, start=None): return True
        def stop(self): pass
    monkeypatch.setattr(audio, "AudioRecorder", Rec)
    monkeypatch.setattr(playback, "Player", Play)
    monkeypatch.setattr(audio_executor, "stuck_for", lambda: 1.0 if calls["n"] >= 2 else 0.0)
    out = soak.run(5)
    assert out["stuck"] and out["takes"] == 2 and out["not_opened"] == 2 and len(soak.verdict(out)) == 3


@pytest.mark.parametrize("already_recording", [True, False])
def test_live_dictation_preempts_soak_even_from_another_process(monkeypatch, tmp_path, already_recording):
    from thundertalk.core import audio, playback, priority
    shared = tmp_path / "dictation.lock"
    user = priority.DictationPriority(shared_path=shared)
    monkeypatch.setattr(priority, "DICTATION", priority.DictationPriority(shared_path=shared))
    calls = []

    class Recorder:
        is_recording = True

        def start(self, device):
            calls.append("open")
            user.begin()

        def stop(self):
            calls.append("close")

    class Player:
        def load(self, x, sr):
            pass

        def play(self, start):
            pytest.fail("playback during live dictation")

    monkeypatch.setattr(audio, "AudioRecorder", Recorder)
    monkeypatch.setattr(playback, "Player", Player)
    if already_recording:
        user.begin()
    try:
        result = soak.run(2, device="fake")
        assert calls == ([] if already_recording else ["open", "close"])
        assert result["interrupted"]
        assert soak.verdict({**GOOD, "interrupted": True}) == ["stopped for a live dictation"]
    finally:
        user.end()
