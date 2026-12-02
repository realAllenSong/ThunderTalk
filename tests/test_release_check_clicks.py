"""The release check's click counter: glottal pulses of a low, buzzy voice are not clicks."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from release_check import count_clicks  # noqa: E402

SR = 24000


def buzzy_voice(seconds: float = 2.0, f0: float = 110.0) -> np.ndarray:
    """A vowel-like tone with a sharp spike at every glottal closure (like Kokoro 63)."""
    t = np.arange(int(seconds * SR)) / SR
    x = 0.3 * np.sin(2 * np.pi * f0 * t) + 0.1 * np.sin(2 * np.pi * 2 * f0 * t + 0.4)
    period = SR / f0
    for k in np.arange(period / 2, len(x) - 2, period):
        i = int(k)
        x[i] -= 0.25
        x[i + 1] += 0.08
    return x


def test_pitch_periodic_spikes_are_not_clicks():
    assert count_clicks(buzzy_voice(), SR) == 0


def test_one_off_click_in_buzzy_voice_is_counted():
    x = buzzy_voice()
    x[int(0.9 * SR) + 37] += 0.3
    assert count_clicks(x, SR) == 1


def test_clean_tone_has_no_clicks_and_a_jump_is_one_click():
    t = np.arange(SR) / SR
    x = 0.3 * np.sin(2 * np.pi * 220 * t)
    assert count_clicks(x, SR) == 0
    x[SR // 2:] += 0.2                      # a step: samples around it count as one click
    assert count_clicks(x, SR) == 1
