"""The delivery (tone) of local speech engines: what each model gets, and Studio's picker."""

from __future__ import annotations

import numpy as np
import pytest

from thundertalk.core import speech
from thundertalk.core.i18n_studio import STUDIO
from thundertalk.core.tts import ClonePrompt
from thundertalk.core.tts_backends import indextts, llada, voxcpm2
from tests.test_tts_voxcpm2 import FakeModel


@pytest.fixture
def vox(tmp_path):
    b = voxcpm2.VoxCPM2Backend(cache_dir=tmp_path)
    b._model = FakeModel()
    return b


def test_voxcpm2_with_a_direction_gets_the_clip_without_its_words(vox):
    """A transcript makes the model continue the clip in the clip's own tone, and the direction does nothing."""
    vox.generate("你好。", "voxcpm2:warm-female-zh", "chinese", context={"style": "happy"})
    call = vox._model.calls[-1]
    assert call["instruct"] == voxcpm2._TONES["happy"] and call["ref_audio"] is not None
    assert "prompt_text" not in call and "prompt_audio" not in call


def test_voxcpm2_without_a_direction_is_as_before(vox):
    vox.generate("你好。", "voxcpm2:warm-female-zh", "chinese", context={})
    call = vox._model.calls[-1]
    assert "instruct" not in call and call["prompt_text"] and call["prompt_audio"] is not None


def test_voxcpm2_direction_keeps_free_words_and_drops_brackets():
    assert voxcpm2.direction(" Happy ") == voxcpm2._TONES["happy"]
    assert voxcpm2.direction("有点累，但很温和") == "有点累，但很温和"
    assert voxcpm2.direction("tired (but kind)（慢）") == "tired but kind 慢"
    assert voxcpm2.direction("") == voxcpm2.direction(" () ") == ""


@pytest.mark.parametrize("style, names", [
    ("happy", {"happy"}), ("非常生气", {"angry"}), ("sad, afraid", {"sad", "afraid"}), ("惊讶", {"surprised"}),
    ("shocked and angry", {"surprised", "angry"}), ("粤语", set()), ("", set())])
def test_indextts_mixes_the_emotions_a_direction_names(style, names):
    got = indextts.emotion(style)
    assert set(got) == names and (not got or sum(got.values()) == pytest.approx(indextts._STRENGTH, abs=.01))


def test_indextts_passes_the_emotion_on(monkeypatch, tmp_path):
    seen = {}

    class Model:
        def generate(self, *a, **kw):
            seen.clear()
            seen.update(kw)
            return np.zeros(100, np.float32)
    b = indextts.IndexTTSBackend()
    b._model = Model()
    monkeypatch.setattr(b, "load", lambda: None)
    b.generate("你好。", "indextts:warm-female-zh", "chinese", context={"style": "sad"})
    assert seen["emotion"] == {"sad": indextts._STRENGTH}
    monkeypatch.setattr(b, "_reference_path", lambda voice: "me.wav")
    b.generate("你好。", ClonePrompt(np.zeros(24000, np.float32), "你好"), "chinese", context={"style": "sad"})
    assert seen["emotion"] == {"sad": indextts._CLONE_STRENGTH}       # a real recording keeps its voice at less
    b.generate("你好。", "indextts:warm-female-zh", "chinese", context={})
    assert "emotion" not in seen


@pytest.mark.parametrize("bid", speech.BACKEND_ORDER)
def test_every_tone_an_engine_offers_reaches_its_model_and_has_a_name(bid):
    b = speech.backend(bid)
    told = {"voxcpm2": voxcpm2._TONES.get, "indextts": indextts.emotion,
            "llada": lambda s: llada.direction(s) != s and llada.direction(s)}.get(bid)
    assert bool(b.tones) == (told is not None) == b.supports_style()
    for tone in b.tones:
        assert told(tone) and b.follows(tone)
        for lang in ("en", "zh"):
            assert STUDIO[f"studio.tone.{tone}"][lang]


def test_tones_of_one_engine_all_differ():
    for bid, told in (("voxcpm2", voxcpm2._TONES.get), ("indextts", lambda s: str(indextts.emotion(s))), ("llada", llada.direction)):
        tones = speech.backend(bid).tones
        assert len({told(x) for x in tones}) == len(tones)


# ── a tone must not cost the voice ──

class _Voice(voxcpm2.VoxCPM2Backend):
    """Each take is a tone whose pitch says which take it is."""
    def __init__(self, takes):
        super().__init__()
        self.takes, self.seeds = list(takes), []

    def generate(self, text, voice, language, *, seed=0, speed=1.0, context=None):
        x = self.takes[len(self.seeds)]
        self.seeds.append(seed)
        t = np.arange(int(1.9 * self.sample_rate)) / self.sample_rate
        return (x * np.sin(2 * np.pi * 200 * t) * np.clip((1.8 - t) * 4, 0, 1)).astype(np.float32)     # dies away: no clipped word


def _say(monkeypatch, takes, likeness, style="happy"):
    from thundertalk.core import speaker_check
    b, heard = _Voice(takes), iter(likeness)
    monkeypatch.setattr(speaker_check, "ensure", lambda *a: True)
    monkeypatch.setattr(speaker_check, "embed", lambda *a: np.ones(3))
    monkeypatch.setattr(speaker_check, "similarity", lambda a, r: next(heard))
    res = speech.SpeechEngine()._synthesize(b, "我们走吧，好吗？", "voxcpm2:warm-female-zh", "chinese", 1.0, None, 1, None, None,
                                            None, style=style)
    return b, res.segments[0]


def test_a_tone_that_turned_into_another_voice_is_made_again(monkeypatch):
    b, seg = _say(monkeypatch, [.2, .2, .2], [.41, .78])
    assert len(b.seeds) == seg.attempts == 2 and seg.similarity == .78


def test_the_most_alike_of_three_is_kept_when_none_is_close(monkeypatch):
    b, seg = _say(monkeypatch, [.2, .2, .2], [.41, .55, .30])
    assert len(b.seeds) == 3 and seg.similarity == .55


def test_without_a_tone_the_voice_is_not_checked(monkeypatch):
    b, seg = _say(monkeypatch, [.2], [], style="")
    assert len(b.seeds) == 1 and seg.similarity is None


def test_a_silent_take_is_made_again(monkeypatch):
    b, seg = _say(monkeypatch, [.0001, .2], [.8])
    assert len(b.seeds) == 2 and seg.similarity == .8
    b, seg = _say(monkeypatch, [.0001, .2], [], style="")
    assert len(b.seeds) == 2


def test_offline_the_tone_is_still_spoken(monkeypatch):
    from thundertalk.core import speaker_check
    monkeypatch.setattr(speaker_check, "ensure", lambda *a: False)
    b = _Voice([.2])
    res = speech.SpeechEngine()._synthesize(b, "我们走吧，好吗？", "voxcpm2:warm-female-zh", "chinese", 1.0, None, 1, None, None,
                                            None, style="happy")
    assert len(b.seeds) == 1 and res.warnings


def test_an_engine_whose_tones_hold_the_voice_is_not_checked(monkeypatch):
    monkeypatch.setattr(voxcpm2.VoxCPM2Backend, "tone_drifts", False)
    b, seg = _say(monkeypatch, [.2], [])
    assert len(b.seeds) == 1 and seg.similarity is None
