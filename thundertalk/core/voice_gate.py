"""Is there a voice anywhere in this take? A check on the ASR's own audio encoder.

Silero VAD (speech_gate) already stops silence and most noise, but music, singing,
laughter and some noise pass it, and the decoder then writes a sentence nobody said
(HushBench: Qwen3-ASR v3 wrote text on 16.9% of clips with no voice). Teaching the
decoder to stay silent cost long English (rounds 7/7b), so the decoder is left alone.

Instead a logistic regression reads the encoder output that recognition computes anyway:
every 2 s segment (26 encoder tokens, 1 s hop) gets a speech probability, and the take
counts as voiced when any segment passes. Only a take where no segment anywhere sounds
like a voice is dropped.

Measured (2026-12-12, threshold fixed on dev data only): HushBench no-voice clips with
output 16.9% → 0.5%; 0 of 200 HushBench speech-in-noise clips and 0 of 7034 clips of
AISHELL-1, SwitchLingua, FLEURS zh/en, Earnings-22, SPGISpeech, VoxPopuli and URGENT
dropped; 1 of 500 AMI clips ("Yeah.") and 1 of 500 GigaSpeech clips dropped.

The weights fit one encoder: they load only when the model's encoder matches the
fingerprint stored with them (Qwen3-ASR 0.6B and ThunderTalk ASR share it). For any
other model, or if anything fails, the gate answers "voiced": it can never swallow a
take because it broke.
"""

from __future__ import annotations

import threading
from typing import Optional

import numpy as np

SAMPLE_RATE = 16_000
CHUNK = 30 * SAMPLE_RATE        # mlx_qwen3_asr encodes at most 30 s at a time

_lock = threading.Lock()
_weights: Optional[dict] = None
_unavailable = False


def _load() -> Optional[dict]:
    global _weights, _unavailable
    if _weights is not None or _unavailable:
        return _weights
    try:
        from thundertalk import asset_path
        with np.load(asset_path("voice_gate_qwen3_06b.npz")) as d:
            _weights = {k: d[k] for k in d.files}
    except Exception as exc:
        print(f"[VoiceGate] unavailable: {type(exc).__name__}: {exc}")
        _unavailable = True
    return _weights


def fingerprint(model) -> float:
    import mlx.core as mx
    w = model["audio_tower"].conv2d1.weight
    return round(float(mx.abs(w.astype(mx.float32)).sum().item()), 3)


def fits(model) -> bool:
    """True when the gate's weights were trained on this model's encoder."""
    w = _load()
    if w is None or model is None:
        return False
    try:
        return abs(fingerprint(model) - float(w["fingerprint"])) < 1e-3
    except Exception:
        return False


def _segments(e: np.ndarray, seg: int, hop: int) -> np.ndarray:
    starts = range(0, len(e) - seg + 1, hop) if len(e) > seg else [0]
    return np.stack([np.concatenate([e[s:s + seg].mean(0), e[s:s + seg].std(0)]) for s in starts])


def voiced(model, samples: np.ndarray) -> bool:
    """False only when no 2 s stretch of the take sounds like a voice.

    Encodes the take in the same ≤30 s pieces as recognition: for a take of up to
    30 s the decode that follows reuses this encoder output (remember_encoder_output).
    Stops at the first piece with a voice in it."""
    w = _load()
    if w is None:
        return True
    try:
        import mlx.core as mx
        from mlx_qwen3_asr.audio import compute_features, load_audio_np
        from mlx_qwen3_asr.chunking import split_audio_into_chunks
        audio = load_audio_np((samples, SAMPLE_RATE), sr=SAMPLE_RATE)
        seg, hop, thr = int(w["seg"]), int(w["hop"]), float(w["threshold"])
        with _lock:
            for chunk, _ in split_audio_into_chunks(audio, sr=SAMPLE_RATE):
                if len(chunk) < SAMPLE_RATE // 10:
                    continue
                mel, lens = compute_features(chunk)
                out, _ = model.audio_tower(mel.astype(mx.float16), lens)
                F = _segments(np.array(out[0].astype(mx.float32)), seg, hop)
                z = ((F - w["mu"]) / w["sd"]) @ w["w"] + w["b"]
                if 1 / (1 + np.exp(-np.clip(z.max(), -60, 60))) >= thr:
                    return True
        return False
    except Exception as exc:
        print(f"[VoiceGate] check failed: {type(exc).__name__}: {exc}")
        return True
