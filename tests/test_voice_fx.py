"""Voice effects: pitch accuracy, lengths, level, stereo, CLI and MCP wiring."""
import numpy as np
import pytest

from thundertalk.core import voice_fx as fx

SR = 24000


def _peak_hz(y, sr):
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    return np.fft.rfftfreq(len(y), 1 / sr)[np.argmax(spec)]


@pytest.mark.parametrize("semis", [7, -6, 3])
def test_pitch_shift_moves_pitch_and_keeps_length(semis):
    t = np.arange(SR) / SR
    y = fx.pitch_shift(np.sin(2 * np.pi * 300 * t), semis)
    assert len(y) == SR
    assert abs(_peak_hz(y, SR) - 300 * 2 ** (semis / 12)) < 4


@pytest.mark.parametrize("name", fx.EFFECTS)
def test_every_effect_is_finite_level_matched_and_keeps_channels(name):
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((SR * 2, 2)) * 0.1).astype(np.float32)
    y = fx.apply(x, SR, name)
    assert y.ndim == 2 and y.shape[1] == 2 and np.isfinite(y).all()
    assert len(y) >= len(x) and (len(y) == len(x) or name in ("hall", "echo"))   # only these add a tail
    assert np.abs(y).max() <= 0.99
    rms = lambda a: np.sqrt(np.mean(a ** 2))                                         # noqa: E731
    assert 0.5 < rms(y) / rms(x) < 2.0 or np.abs(y).max() >= 0.97                  # matched unless it had to be limited


def test_telephone_removes_lows_and_highs():
    t = np.arange(SR) / SR
    x = np.sin(2 * np.pi * 100 * t) + np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 8000 * t)
    y = fx._band(x, SR, 300, 3400)
    spec = np.abs(np.fft.rfft(y))
    f = np.fft.rfftfreq(len(y), 1 / SR)
    level = lambda hz: spec[np.argmin(np.abs(f - hz))]                               # noqa: E731
    assert level(1000) > 20 * level(100) and level(1000) > 20 * level(8000)


def test_unknown_effect_is_refused():
    with pytest.raises(ValueError):
        fx.apply(np.zeros(100, np.float32), SR, "underwater")


def test_fx_command_and_speak_effect_option(tmp_path):
    from types import SimpleNamespace

    from thundertalk import cli
    from thundertalk.core import audio_io
    src = tmp_path / "in.wav"
    audio_io.write_wav(str(src), (np.sin(np.arange(SR) / SR * 2 * np.pi * 220) * 0.3).astype(np.float32), SR)
    events = []
    out = SimpleNamespace(emit=lambda **e: events.append(e), stage=lambda s: None, progress=lambda v: None)
    rc = cli.execute(cli._parser().parse_args(["fx", str(src), "--effect", "robot", "--out", str(tmp_path / "o.wav")]), out)
    assert rc == 0 and events[-1]["effect"] == "robot" and (tmp_path / "o.wav").exists()
    a = cli._parser().parse_args(["speak", "--text", "hi", "--out", str(tmp_path / "s.wav"), "--effect", "cartoon"])
    assert a.effect == "cartoon"


def test_mcp_speak_passes_the_effect():
    from thundertalk.mcp import server
    calls = []
    orig = server._cli
    server._cli = lambda *a, **kw: calls.append(a) or {"ok": True}
    try:
        server.speak_text("hello", "/tmp/x.wav", effect="hall")
    finally:
        server._cli = orig
    assert "--effect" in calls[0] and calls[0][calls[0].index("--effect") + 1] == "hall"


def test_pitch_shift_drops_what_lands_above_nyquist_instead_of_folding_it_back():
    sr = 48000
    t = np.arange(sr) / sr
    hf = 0.5 * np.sin(2 * np.pi * 18000 * t)            # 18 kHz up a fifth is above 24 kHz
    from thundertalk.core.voice_fx import pitch_shift
    y = pitch_shift(hf, 7)
    assert np.sqrt(np.mean(y[2000:-2000] ** 2)) < 0.01 * np.sqrt(np.mean(hf ** 2))


def test_pitch_shift_keeps_a_tones_energy():
    sr = 48000
    t = np.arange(sr) / sr
    x = 0.5 * np.sin(2 * np.pi * 1000 * t)
    from thundertalk.core.voice_fx import pitch_shift
    y = pitch_shift(x, 7)[4000:-4000]                    # a plain vocoder loses ~half to phasiness
    assert abs(np.sqrt(np.mean(y ** 2)) / np.sqrt(np.mean(x[4000:-4000] ** 2)) - 1) < 0.1
