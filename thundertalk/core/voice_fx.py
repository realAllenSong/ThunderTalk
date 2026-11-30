"""Voice effects for fun voiceovers: cartoon, monster, robot, telephone, megaphone, hall, echo.

Plain signal processing in numpy (no model, no extra dependency), applied to a
finished clip. ``apply(x, sr, name)`` takes mono or [samples, channels] float audio
in [-1, 1] and returns the same shape; the level is matched back to the input's.
"""
from __future__ import annotations

import numpy as np

EFFECTS = ("cartoon", "monster", "robot", "telephone", "megaphone", "hall", "echo")


def _mono_apply(fn, x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return fn(x)
    return np.stack([fn(x[:, c]) for c in range(x.shape[1])], axis=1)


def _match_level(y: np.ndarray, ref: np.ndarray) -> np.ndarray:
    r = np.sqrt(np.mean(ref ** 2)) + 1e-9
    g = r / (np.sqrt(np.mean(y ** 2)) + 1e-9)
    y = y * g
    peak = np.max(np.abs(y)) if y.size else 0.0
    return y / peak * 0.98 if peak > 0.98 else y


# ── pitch: phase-vocoder time stretch, then resample ─────────────────────

def _stretch(x: np.ndarray, rate: float, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """Time-stretch by ``rate`` (>1 shorter) keeping pitch: a phase vocoder with identity
    phase locking (Laroche & Dolson 1999). Each spectral peak advances its own phase and
    the bins around it keep their offset to it, which removes most of the plain vocoder's
    metallic "phasiness"."""
    win = np.hanning(n_fft)
    pad = np.pad(x, (n_fft, n_fft))
    frames = 1 + (len(pad) - n_fft) // hop
    spec = np.stack([np.fft.rfft(pad[i * hop:i * hop + n_fft] * win) for i in range(frames)])
    steps = np.arange(0, frames - 1, rate)
    bins = n_fft // 2 + 1
    omega = 2 * np.pi * hop * np.arange(bins) / n_fft
    phase = np.angle(spec[0])
    out = np.zeros(int(len(steps) * hop + n_fft))
    norm = np.zeros_like(out)
    idx = np.arange(bins)
    for k, s in enumerate(steps):
        i = int(s)
        frac = s - i
        mag = (1 - frac) * np.abs(spec[i]) + frac * np.abs(spec[i + 1])
        if k:
            a0, a1 = np.angle(spec[i]), np.angle(spec[i + 1])
            dphi = a1 - a0 - omega
            dphi -= 2 * np.pi * np.round(dphi / (2 * np.pi))
            # peaks: local maxima of the magnitude; every bin belongs to its nearest peak
            m = np.r_[0.0, mag, 0.0]
            peaks = np.flatnonzero((m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:]))
            if peaks.size:
                peak_phase = prev_phase[peaks] + omega[peaks] + dphi[peaks]
                edges = (peaks[:-1] + peaks[1:]) / 2
                owner = peaks[np.searchsorted(edges, idx)]
                own = np.searchsorted(peaks, owner)
                phase = peak_phase[own] + (a1 - a1[owner])
            else:
                phase = prev_phase + omega + dphi
        prev_phase = phase
        frame = np.fft.irfft(mag * np.exp(1j * phase), n=n_fft) * win
        out[k * hop:k * hop + n_fft] += frame
        norm[k * hop:k * hop + n_fft] += win ** 2
    out = out / np.maximum(norm, 1e-6)
    return out[n_fft:n_fft + int(round(len(x) / rate))]


def _resample(x: np.ndarray, n: int) -> np.ndarray:
    """Band-limited resample to ``n`` samples. Linear interpolation here folded everything
    above the new Nyquist back into the audible band, which made cartoon voices fizz."""
    from thundertalk.core.audio_io import resample
    return resample(np.asarray(x, np.float32), len(x), n).astype(np.float64)[:n]


def pitch_shift(x: np.ndarray, semitones: float) -> np.ndarray:
    """Same length, pitch moved by ``semitones``."""
    factor = 2 ** (semitones / 12)
    stretched = _stretch(x, 1 / factor)
    return _resample(stretched, len(x))


# ── filters and space ─────────────────────────────────────────────────────

def _band(x: np.ndarray, sr: int, lo: float, hi: float, edge: float = 0.15) -> np.ndarray:
    """Band-pass in the frequency domain with soft (raised-cosine) edges."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    g = np.ones_like(f)
    lo_w, hi_w = lo * edge * 4, hi * edge
    g = np.where(f < lo - lo_w, 0.0, g)
    m = (f >= lo - lo_w) & (f < lo)
    g[m] = 0.5 - 0.5 * np.cos(np.pi * (f[m] - (lo - lo_w)) / lo_w)
    g = np.where(f > hi + hi_w, 0.0, g)
    m = (f > hi) & (f <= hi + hi_w)
    g[m] = 0.5 + 0.5 * np.cos(np.pi * (f[m] - hi) / hi_w)
    return np.fft.irfft(X * g, n=len(x))


def _convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    n = len(x) + len(h) - 1
    size = 1 << (n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(h, size), size)[:n]


def _hall_ir(sr: int, rt60: float = 1.8, seed: int = 3) -> np.ndarray:
    n = int(sr * rt60)
    t = np.arange(n) / sr
    rng = np.random.default_rng(seed)
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    ir = _band(ir, sr, 120, 6000)                            # a hall is darker than white noise
    ir[: int(0.012 * sr)] *= np.linspace(0, 1, int(0.012 * sr))   # short pre-delay
    return ir / np.sqrt(np.sum(ir ** 2))


def _fx(name: str, x: np.ndarray, sr: int) -> np.ndarray:
    if name == "cartoon":
        return pitch_shift(x, 7)
    if name == "monster":
        y = pitch_shift(x, -6)
        return y + 0.35 * _band(y, sr, 40, 300)               # weight in the low end
    if name == "robot":
        t = np.arange(len(x)) / sr
        y = x * np.sin(2 * np.pi * 55 * t)                    # ring modulation
        return 0.7 * y + 0.3 * np.round(x * 24) / 24          # plus a touch of bit-crush
    if name == "telephone":
        y = _band(x, sr, 300, 3400)
        return np.tanh(y * 3.0) / np.tanh(3.0)
    if name == "megaphone":
        y = _band(x, sr, 500, 4200)
        return np.tanh(y * 6.0) / np.tanh(6.0)
    if name == "hall":
        wet = _convolve(x, _hall_ir(sr))[: len(x) + int(sr * 1.2)]
        dry = np.pad(x, (0, len(wet) - len(x)))
        return 0.75 * dry + 0.45 * wet / (np.max(np.abs(wet)) + 1e-9) * np.max(np.abs(x))
    if name == "echo":
        d, fb = int(0.28 * sr), 0.42
        y = np.pad(x, (0, d * 4)).astype(np.float64)
        for k in range(1, 5):
            y[k * d:k * d + len(x)] += (fb ** k) * x
        return y
    raise ValueError(f"unknown effect {name!r}; choose from {', '.join(EFFECTS)}")


def apply(x: np.ndarray, sr: int, name: str) -> np.ndarray:
    """Return ``x`` with effect ``name`` applied, level-matched. Hall and echo add a tail."""
    if name not in EFFECTS:
        raise ValueError(f"unknown effect {name!r}; choose from {', '.join(EFFECTS)}")
    x = np.asarray(x, dtype=np.float64)
    y = _mono_apply(lambda c: _fx(name, c, sr), x)
    return _match_level(y, x).astype(np.float32)
