"""Encoder voice gate: a take with no voice anywhere is not decoded; speech always is."""

from pathlib import Path

import numpy as np
import pytest

from thundertalk.core import voice_gate
from thundertalk.core.asr import AsrResult
from thundertalk.core.audio_io import decode_audio
from thundertalk.core.dictation import recover_final

SR = 16000
SPEECH = Path(__file__).parent / "fixtures/speech-zh-kokoro.wav"
TUNED = Path.home() / ".thundertalk/models/qwen3-asr-06b-tuned-mlx"


class Engine:
    current_model, active_backend, max_clip_seconds, uses_gpu = "fake", "mlx", 20, True

    def __init__(self, voice: bool):
        self.voice, self.calls = voice, 0

    def voice_gate_ready(self):
        return True

    def has_voice(self, samples, sr=SR):
        return self.voice

    def recognize(self, samples, sr=SR):
        self.calls += 1
        return AsrResult("Thank you.", len(samples) / sr, 5, "fake", "mlx")


@pytest.mark.real_vad
def test_no_voice_take_is_not_decoded_or_pasted():
    engine = Engine(voice=False)
    r = recover_final(engine, decode_audio(str(SPEECH), SR), preview="Thank you.")
    assert (r.text, engine.calls) == ("", 0)


@pytest.mark.real_vad
def test_voiced_take_is_decoded():
    engine = Engine(voice=True)
    r = recover_final(engine, decode_audio(str(SPEECH), SR))
    assert engine.calls == 1 and r.text


def test_weights_ship_and_load():
    w = voice_gate._load()
    assert w is not None and w["w"].shape == w["mu"].shape == (2048,)
    assert 0 < float(w["threshold"]) < 0.5 and int(w["seg"]) == 26


def test_other_encoders_are_never_gated(monkeypatch):
    monkeypatch.setattr(voice_gate, "fingerprint", lambda m: 1.0)
    assert not voice_gate.fits(object())


def test_a_broken_gate_answers_voiced(monkeypatch):
    class Boom:
        def audio_tower(self, *a):
            raise RuntimeError("metal")
    assert voice_gate.voiced(Boom(), np.zeros(SR * 3, np.float32) + 0.01)


def test_engine_without_mlx_model_answers_voiced():
    from thundertalk.core.asr import AsrEngine
    assert AsrEngine().has_voice(np.zeros(SR, np.float32))


@pytest.mark.skipif(not (TUNED / "config.json").exists(), reason="ThunderTalk ASR not downloaded")
def test_real_model_keeps_speech_and_drops_tones():
    from thundertalk.core.asr import AsrEngine
    from thundertalk.core import models
    info = models.find("qwen3-asr-06b-tuned-mlx")
    e = AsrEngine()
    e.load_model(str(TUNED), info.family, info.backend)
    try:
        speech = decode_audio(str(SPEECH), SR)
        t = np.arange(SR * 12) / SR
        notes = [220, 277, 330, 440, 330, 277] * 4                   # a plucked arpeggio, no voice
        tones = np.concatenate([.2 * np.sin(2 * np.pi * f * t[:SR // 2]) * np.exp(-t[:SR // 2] * 6)
                                for f in notes]).astype(np.float32)
        quiet = np.zeros(SR * 6, np.float32)
        quiet[SR * 2:SR * 2 + len(speech)] = speech[:SR * 4] if len(speech) > SR * 4 else speech
        assert e.has_voice(speech)
        assert e.has_voice(np.concatenate([tones, quiet]))             # a sentence after music
        assert not e.has_voice(tones)
    finally:
        e.unload()


def _train_noise(seconds=5, seed=0):
    """Loud broadband rumble and chatter-like noise, as in a train carriage."""
    from scipy.signal import butter, sosfilt
    rng = np.random.default_rng(seed)
    low = sosfilt(butter(4, [30, 140], "bandpass", fs=SR, output="sos"), rng.standard_normal(SR * seconds))
    hiss = sosfilt(butter(2, [300, 3000], "bandpass", fs=SR, output="sos"), rng.standard_normal(SR * seconds))
    x = low / np.std(low) * 0.25 + hiss / np.std(hiss) * 0.03
    return x.astype(np.float32)


@pytest.mark.real_vad
def test_gate_decides_over_silero_in_a_loud_place():
    """Silero hears no speech in loud noise; when the encoder gate fits the
    model it decides, so a voice it hears is decoded (a train, 2026-12-19)."""
    from thundertalk.core import speech_gate
    noisy = _train_noise()
    assert not speech_gate.has_speech(noisy)              # Silero alone would drop it
    engine = Engine(voice=True)
    assert recover_final(engine, noisy).text == "Thank you." and engine.calls == 1


@pytest.mark.real_vad
def test_engine_without_gate_keeps_silero():
    class NoGate(Engine):
        def voice_gate_ready(self):
            return False
    engine = NoGate(voice=True)
    assert recover_final(engine, _train_noise()).text == "" and engine.calls == 0


def test_broken_gate_falls_back_to_silero(monkeypatch):
    from thundertalk.core import dictation, speech_gate
    class Broken(Engine):
        def voice_gate_ready(self):
            raise RuntimeError("metal")
    monkeypatch.setattr(speech_gate, "has_speech", lambda s, sr=SR: True)
    assert dictation.heard_voice(Broken(voice=False), np.zeros(SR, np.float32))
