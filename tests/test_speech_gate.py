"""Silero VAD gate: noise never reaches the decoder, speech always does."""

from pathlib import Path

import numpy as np
import pytest

from thundertalk.core import speech_gate
from thundertalk.core.audio_io import decode_audio
from thundertalk.core.dictation import recover_final

pytestmark = pytest.mark.real_vad
SR = 16000
SPEECH = Path(__file__).parent / "fixtures/speech-zh-kokoro.wav"


def noises():
    rng = np.random.default_rng(7)
    white = rng.normal(0, .05, SR * 5).astype(np.float32)
    pink = np.cumsum(rng.normal(0, .01, SR * 5)).astype(np.float32)
    pink = (pink - np.convolve(pink, np.ones(400) / 400, "same")) * 3
    t = np.arange(SR * 5) / SR
    hum = (.05 * np.sin(2 * np.pi * 120 * t)).astype(np.float32)
    keys = np.zeros(SR * 5, np.float32)          # decaying key-press bursts
    for pos in rng.integers(0, SR * 5 - 1600, 30):
        keys[pos:pos + 1600] += rng.normal(0, .05, 1600) * np.exp(-np.arange(1600) / 130)
    return {"white": white, "pink": pink.astype(np.float32), "hum": hum, "keys": keys.astype(np.float32)}


class Engine:
    current_model, active_backend, max_clip_seconds, uses_gpu = "fake", "onnx", 20, False

    def __init__(self):
        self.calls = 0

    def recognize(self, samples, sr=SR):
        from thundertalk.core.asr import AsrResult
        self.calls += 1
        return AsrResult("在生产过程中，无毒无害的食品", len(samples) / sr, 5, "fake", "onnx")


def test_bundled_model_runs():
    assert speech_gate.speech_seconds(decode_audio(str(SPEECH), SR)) > 2


@pytest.mark.parametrize("name", ["white", "pink", "hum", "keys"])
def test_noise_is_not_decoded_or_pasted(name):
    engine = Engine()
    r = recover_final(engine, noises()[name], preview="嗯。")
    assert (r.text, engine.calls) == ("", 0)


def test_speech_is_decoded():
    engine = Engine()
    r = recover_final(engine, decode_audio(str(SPEECH), SR))
    assert engine.calls == 1 and r.text


def test_speech_inside_noise_is_kept():
    x = decode_audio(str(SPEECH), SR)
    bed = noises()["white"][: len(x)] * .3
    assert speech_gate.has_speech(np.concatenate([noises()["white"][:SR], x + bed]))


def test_gate_failure_falls_back_to_energy(monkeypatch):
    monkeypatch.setattr(speech_gate, "_config", None)
    monkeypatch.setattr(speech_gate, "_unavailable", False)
    monkeypatch.setattr(speech_gate, "_model_path", lambda: "/nonexistent/silero.onnx")
    assert speech_gate.speech_seconds(noises()["white"]) is None
    assert speech_gate.has_speech(noises()["white"])           # energy decides: never swallow


def test_gate_is_cheap():
    import time
    x = np.tile(decode_audio(str(SPEECH), SR), 14)[: SR * 60]
    t0 = time.perf_counter()
    speech_gate.speech_seconds(x)
    assert time.perf_counter() - t0 < 1.5


def test_quiet_voice_is_raised_and_decoded():
    # A far / low-gain microphone: the same sentence at -40 dB (rms ~0.002).
    x = decode_audio(str(SPEECH), SR) * .01
    engine = Engine()
    r = recover_final(engine, x)
    assert engine.calls == 1 and r.text


def test_quiet_noise_is_still_rejected():
    engine = Engine()
    r = recover_final(engine, noises()["pink"] * .01)
    assert (r.text, engine.calls) == ("", 0)


def test_level_rules():
    from thundertalk.core.audio_level import loudness, normalize_quiet
    loud = decode_audio(str(SPEECH), SR)
    assert normalize_quiet(loud) is loud                      # normal level untouched
    silent = np.zeros(SR, np.float32)
    assert normalize_quiet(silent) is silent                  # digital silence untouched
    raised = normalize_quiet(loud * .01)
    assert .03 <= loudness(raised) <= .06 and np.abs(raised).max() <= .95
    assert np.abs(normalize_quiet(loud * 1e-5)).max() < 1e-3   # gain is capped (+40 dB)


def _rumble(n, seed=0):
    """Desk vibration / fan rumble as a MacBook mic picked it up (30-90 Hz, rms 0.25)."""
    from scipy.signal import butter, sosfilt
    x = sosfilt(butter(4, [30, 90], "bandpass", fs=SR, output="sos"),
                np.random.default_rng(seed).standard_normal(n))
    return (x / np.sqrt(np.mean(x ** 2)) * 0.25).astype(np.float32)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_voice_under_loud_rumble_is_kept(seed):
    speech = decode_audio(str(SPEECH), SR)
    speech = speech / np.sqrt(np.mean(speech ** 2)) * 0.02     # ten times quieter than the rumble
    mix = _rumble(len(speech) + SR, seed)
    mix[SR // 2:SR // 2 + len(speech)] += speech
    assert speech_gate.speech_seconds(mix) == 0.0               # what Silero alone heard
    assert speech_gate.has_speech(mix)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rumble_alone_is_still_rejected(seed):
    assert not speech_gate.has_speech(_rumble(SR * 5, seed))
