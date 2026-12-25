"""Phonon (English, CPU, live streaming): text preparation, routing, trimming, and the real model when downloaded."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from thundertalk.api.speech_stream import AUTO, TtsHost, tighten
from thundertalk.core import speech
from thundertalk.core.tts_backends import phonon
from thundertalk.core.tts_backends.base import BackendVoice

SR = 24000


@pytest.mark.parametrize("text,want", [
    ("The API returned a 404, then a 503.", "The API returned a four hundred four, then a five hundred three."),
    ("We need 1,000,000.", "We need one million."),
    ("It opened in 1995.", "It opened in nineteen ninety-five."),
    ("Take number 7", "Take number seven"),
    ("Shipped on Dec. 19.", "Shipped on Dec. nineteenth."), ("On March 3, 2027, we met.", "On March third, twenty twenty-seven, we met."),
    ("Add 1/2 cup of milk and 3/4 cup of rice.", "Add one half cup of milk and three quarters cup of rice."),
    ("He ran it in 3:42:18.", "He ran it in 3 hours, 42 minutes and 18 seconds."), ("Took 0:01:00", "Took 1 minute"),
    ("Saoirse's nginx, in Gloucester.", "Sersha's engine-ex, in Gloster."), ("Björn and Xu ate gnocchi", "Be-yorn and Shu ate nyohkey"),
    ("It takes 2 1/2 hours.", "It takes 2 and a half hours."),
    ('She said "42."', 'She said "forty-two."'),
    ("He turned 30. She turned 28.", "He turned thirty. She turned twenty-eight."),
    ("60 fps, e.g. on a TV", "60 frames per second, for example, on a TV"),
])
def test_only_what_phonon_misreads_is_written_out(text, want):
    assert phonon.prepare(text) == want


@pytest.mark.parametrize("text", [
    "It costs $5.", "Use Python 3.12.", "Take exit 27A.", "We leave at 6:45.", "Turn onto I-95.", "Is it 503?", "Open localhost:8765", "Edit vite.config or my_regex", "Mail Xu@example.com", "Xuan met Zhangs",
    "At 6:45:30.5", "Due 1/2/2027 at noon", "We pay $1,249.50, today",
    "Call 415-555-0137.", "It takes 10 days.", "Version 2.0.1 fixes 3 bugs.", "It grew 8%.", "", "No numbers here."])
def test_everything_else_is_left_to_the_runtime(text):
    assert phonon.prepare(text) == text


def test_catalogue_and_licence_guard():
    b = phonon.PhononBackend()
    ids = [v.id for v in b.voices()]
    assert len(ids) == len(set(ids)) == 30 and {v.language for v in b.voices()} == {"english"}
    assert {v.gender for v in b.voices()} == {"f", "m"}
    assert not b.info.supports_clone and not b.info.needs_gpu and speech.backend_id_for("phonon:harper") == "phonon"
    model, voices = b.info.downloads
    assert model.source == "gradium/phonon-31m-en"          # the Apache-2.0 one; its siblings are non-commercial
    assert len(model.revision) == len(voices.revision) == 40 and len(voices.allow) == 30
    assert not any("*" in g for g in (*model.allow, *voices.allow))


@pytest.mark.parametrize("voice", ["kokoro:0", "phonon:nobody", "harper", None])
def test_unknown_voices_are_refused_before_loading(voice):
    with pytest.raises(ValueError):
        phonon.PhononBackend().generate("Hello.", voice, "english")


def test_nothing_to_say_is_silence_not_an_error(tmp_path):
    b = phonon.PhononBackend(tmp_path)                      # no model there: it must not try to load one
    assert all(len(b.generate(t, "phonon:harper", "english")) == 0 for t in ("", "  ", "🎉", "…"))
    assert not b.is_ready()


def test_tighten_trims_the_ends_and_keeps_inner_silence():
    z, s = (lambda sec: np.zeros(int(sec * SR), np.float32)), np.full(int(.4 * SR), .3, np.float32)
    x = np.concatenate([z(.3), s, z(.5), s, z(.9)])
    out = list(tighten((x[i:i + 1920] for i in range(0, len(x), 1920)), SR))
    assert abs(sum(map(len, out)) / SR - (.03 + .4 + .5 + .4 + .12)) < .001
    assert np.abs(out[0]).max() > .2                        # the first chunk is sound, not silence
    assert list(tighten(iter([z(.5)]), SR)) == [] and list(tighten(iter([]), SR)) == []


class Fake:
    sample_rate = SR

    def __init__(self, bid, ready, langs):
        self.bid, self.ready, self.closed, self.loaded = bid, ready, 0, 0
        self.streams = bid == "phonon"
        self.info = SimpleNamespace(id=bid, name=bid.title(), needs_gpu=False)
        self._voices = [BackendVoice(id=f"{bid}:{n}", name=n, language=la, gender="f") for n, la in langs]

    def is_ready(self):
        return self.ready

    def voices(self):
        return self._voices

    def load(self):
        self.loaded += 1

    def stream(self, text, voice, language):
        try:
            for _ in range(5):
                yield np.full(1920, .3, np.float32)
        finally:
            self.closed += 1

    def generate(self, text, voice, language, *, seed=0, speed=1.0, context=None):
        return np.full(4800, .3, np.float32)


def host(phonon_ready=True, default=AUTO):
    made = {"phonon": Fake("phonon", phonon_ready, [("harper", "english"), ("easton", "english")]),
            "kokoro": Fake("kokoro", True, [("0", "english"), ("3", "chinese")])}
    return TtsHost(default, backend_factory=lambda b: made.get(b) or Fake(b, False, [])), made


@pytest.mark.parametrize("model,voice,text,want", [
    (None, None, "Hello there.", "phonon:harper"), ("tts-1", "alloy", "Hello there.", "phonon:harper"),
    (None, None, "你好，今天天气不错。", "kokoro:3"), (None, None, "Meet 张伟 at 3 p.m. in the main office.", None),
    (None, None, "Email support@example.com or visit www.example.com/help.", "phonon:harper"),
    (None, "Easton", "Hello there.", "phonon:easton"), (None, "3", "Hello there.", "kokoro:3"),
    ("kokoro", None, "Hello there.", "kokoro:0"), (None, "kokoro:0", "Hello there.", "kokoro:0"),
    ("phonon", None, "Hello there.", "phonon:harper")])
def test_english_goes_to_phonon_the_rest_to_kokoro(model, voice, text, want):
    got = host()[0].resolve(model, voice, text)
    assert got[1] == want if want else got[0] == "kokoro"


@pytest.mark.parametrize("text", ["你好", "Meet 张伟 at noon.", "Привет", "こんにちは", "안녕"])
def test_other_scripts_never_reach_phonon(text):
    from thundertalk.api.speech_stream import SpeechError
    h = host()[0]
    for kw in (("phonon", None), (None, "phonon:harper")):
        with pytest.raises(SpeechError) as e:
            h.resolve(*kw, text)
        assert e.value.status == 400
    with pytest.raises(ValueError, match="English only"):
        phonon.PhononBackend().generate(text, "phonon:harper", "english")


def test_accents_and_symbols_are_fine():
    assert all(phonon.speakable(t) for t in ("Café José, naïve.", "It is 5 µm, or 3π.", "Great 🎉 — “yes”…"))


def test_without_phonon_or_with_an_explicit_default_nothing_changes():
    assert host(phonon_ready=False)[0].resolve(None, None, "Hello there.")[:2] == ("kokoro", "kokoro:0")
    assert host(default="kokoro")[0].resolve(None, None, "Hello there.")[:2] == ("kokoro", "kokoro:0")
    h, made = host()
    h.warm_up = TtsHost.warm_up.__get__(h)
    h.warm_up(AUTO)
    assert made["phonon"].loaded and made["kokoro"].loaded
    assert {e["id"] for e in h.voices()["engines"] if e["default"]} == {"phonon", "kokoro"}


def test_live_stream_sends_chunks_and_cancel_closes_the_synthesis():
    h, made = host()
    text = "First sentence here. Second one now."
    assert len(list(h.stream("phonon", "phonon:harper", "english", text))) == 5 + 1 + 5     # a pause between the two
    cancel = threading.Event()
    gen = h.stream("phonon", "phonon:harper", "english", text, cancel=cancel)
    next(gen)
    cancel.set()
    assert list(gen) == [] and made["phonon"].closed == 3
    assert len(list(h.stream("phonon", "phonon:harper", "english", text, speed=1.3))) == 2  # other speeds: per piece


needs_model = pytest.mark.skipif(not phonon.PhononBackend().is_ready(), reason="Phonon is not downloaded")


@needs_model
def test_real_model_streams_and_repeats():
    b = phonon.PhononBackend()
    a = b.generate("Your package was delivered this afternoon.", "phonon:harper", "english", seed=1)
    assert 1.5 < len(a) / SR < 5 and np.abs(a).max() > .05
    # the same seed gives the same speech, up to float rounding across threads
    assert np.allclose(a, b.generate("Your package was delivered this afternoon.", "phonon:harper", "english", seed=1), atol=1e-3)
    live = b.stream("This one is stopped early, long before it has finished speaking.", "phonon:easton")
    next(live)
    live.close()
    assert len(b.generate("It still works.", "phonon:reuben", "english"))
    b.unload()
