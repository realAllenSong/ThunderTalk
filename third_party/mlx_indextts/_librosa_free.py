"""Drop-in replacements for the two librosa calls used on the IndexTTS path."""


def _mel_filters(sr, n_fft, n_mels, fmin=0.0, fmax=None):
    """librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax) with its defaults
    (Slaney scale, Slaney area norm), via torchaudio. ThunderTalk: avoids
    librosa, which needs scipy/numba that the app does not bundle."""
    import torchaudio
    fb = torchaudio.functional.melscale_fbanks(
        n_freqs=n_fft // 2 + 1, f_min=float(fmin), f_max=float(fmax if fmax is not None else sr / 2.0),
        n_mels=n_mels, sample_rate=int(sr), norm="slaney", mel_scale="slaney")
    return fb.T.numpy()


def mel_filters_np(sr, n_fft, n_mels, fmin=0.0, fmax=None):
    """librosa.filters.mel defaults (Slaney mel scale, Slaney area norm) in plain numpy, so the
    MLX reference front end needs neither librosa nor torch. Matches _mel_filters to float precision."""
    import numpy as np
    fmax = float(fmax if fmax is not None else sr / 2.0)
    f_sp, min_log_hz, logstep = 200.0 / 3, 1000.0, np.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp

    def hz_to_mel(f):
        f = np.asanyarray(f, dtype=np.float64)
        return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, f / f_sp)

    def mel_to_hz(m):
        m = np.asanyarray(m, dtype=np.float64)
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)

    fft_freqs = np.linspace(0, sr / 2.0, n_fft // 2 + 1)
    mel_f = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels]))[:, None]
    return weights.astype(np.float32)


def _load_audio(path, sr=None, mono=True):
    """librosa.load(path, sr=None, mono=True) without librosa: native rate, float32."""
    import soundfile as sf
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1) if mono else audio.T
    if sr is not None and sr != rate:
        import torch, torchaudio
        audio = torchaudio.functional.resample(torch.from_numpy(audio), rate, sr).numpy()
        rate = sr
    return audio, rate
