"""IndexTTS-2.5 (bilibili) on MLX, through the vendored ``third_party/mlx_indextts``.

IndexTTS is a pure cloning model: every voice is a reference recording. The
built-in voices are the shared preset clips (``presets.py``); "My voices" are
the user's own recordings.

Mac notes (see third_party/README.md): the official PyTorch build is slow and
memory-hungry on MPS, so this uses the MLX port (indextts-mlx) with 8-bit weights and
the official 120-token text segmentation. Everything, the reference-voice front end
included, runs on MLX from one 2.4 GB folder: no PyTorch.
"""

from __future__ import annotations

import hashlib
import re
import sys
import tempfile
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from thundertalk.core.gpu_lock import GPU_LOCK
from thundertalk.core.mlx_runtime import chunked, preemptible, replaced, serialized_mlx
from thundertalk.core.tts_backends.base import BackendInfo, BackendVoice, Download, TtsBackend
from thundertalk.core.tts_backends.presets import load_presets

REPO = "Oulasong/IndexTTS-2.5-MLX"           # one folder: weights, native front end, W2V-BERT (indextts-mlx)
REVISION = "39d927dff09c782f049fdf06b4b9789c7102417d"
SR = 22050
_LANG = {"chinese": "zh", "english": "en", "japanese": "ja", "spanish": "es", "arabic": "ar"}
# Everything the port reads at load time (no .pt files: the native front end reads safetensors).
_NEEDED = ("config.yaml", "gpt.safetensors", "s2mel.safetensors", "bigvgan.safetensors",
           "codec.safetensors", "model_manifest.json", "multilingual_zh_ja_yue_char_del.tiktoken",
           "campplus.safetensors", "reference-stats.safetensors",
           "w2v-bert/config.json", "w2v-bert/model.safetensors")
_EXTRA_FILES = ("*.yaml", "*.tiktoken", "w2v-bert/*", "LICENSE", "licenses/*")


# The model mixes eight emotions; a direction is the ones it names.
_STRENGTH = 0.8
_CLONE_STRENGTH = 0.6      # a real recording: at 0.8 a man's voice rises by most of an octave; at 0.45 no sadness is heard
_EMOTIONS = tuple((name, re.compile(words, re.I)) for name, words in (
    ("happy", r"\b(?:happy|happily|cheerful|joyful|excited|upbeat|delighted|playful)|高兴|开心|快乐|愉快|喜悦|兴奋|激动"),
    ("angry", r"\b(?:angry|angrily|furious|annoyed)|生气|愤怒|恼火"),
    ("sad", r"\b(?:sad|sorrowful|heartbroken|tearful)|难过|悲伤|伤心|哀伤"),
    ("afraid", r"\b(?:afraid|scared|fearful|frightened|terrified)|害怕|恐惧|惊恐"),
    ("disgusted", r"\b(?:disgust)|厌恶|反感|嫌弃"),
    ("melancholic", r"\b(?:melanchol|gloomy|wistful|down\b)|低落|忧郁|忧伤|惆怅"),
    ("surprised", r"\b(?:surprise|astonish|amazed|shocked)|惊讶|吃惊|震惊|意外"),
    ("calm", r"\b(?:calm|serene|soothing|relaxed|composed)|平静|冷静|沉稳|舒缓"),
))


def emotion(style: str, strength: float = _STRENGTH) -> dict[str, float]:
    """The emotions a delivery direction names, sharing the strength; {} when it names none."""
    found = [name for name, words in _EMOTIONS if words.search(style or "")]
    return {name: round(strength / len(found), 3) for name in found}


def _third_party() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[3]))
    return base / "third_party"


class IndexTTSBackend(TtsBackend):
    preemptible = True
    info = BackendInfo(
        params="~0.8B", language_codes=("zh", "en", "ja", "es", "ar"), speed="indextts",
        backbone_params=True,
        id="indextts",
        name="IndexTTS-2.5",
        blurb_en=("bilibili IndexTTS-2.5 (8-bit MLX). Very faithful voice cloning in Chinese, English, "
                  "Japanese, Spanish and Arabic. About real time on Apple silicon. "
                  "Weights under the bilibili Model Use License."),
        blurb_zh=("bilibili IndexTTS-2.5（8-bit MLX）。克隆还原度很高，支持中、英、日、西、阿语。"
                  "在 Apple 芯片上约为实时速度。权重遵循 bilibili 模型使用许可。"),
        languages=("chinese", "english", "japanese", "spanish", "arabic"),
        supports_presets=True,
        supports_clone=True,
        needs_gpu=True,
        downloads=(Download(kind="hf", source=REPO, size_mb=2450, revision=REVISION, allow=_EXTRA_FILES,
                            required=_NEEDED),),
        components=(),
    )
    sample_rate = SR

    def __init__(self, repo: str = REPO) -> None:
        self.repo = repo
        self._model = None
        self._lock = threading.Lock()
        self._tmp = Path(tempfile.gettempdir()) / "thundertalk-indextts-refs"

    # ── contract ─────────────────────────────────────────────────────────
    def _snapshot(self) -> Optional[Path]:
        from thundertalk.core.models import hf_snapshot_dir
        return hf_snapshot_dir(self.repo)

    def is_ready(self) -> bool:
        snap = self._snapshot()
        return bool(snap and all((snap / f).exists() for f in _NEEDED))

    def voices(self) -> list[BackendVoice]:
        return [BackendVoice(id=f"indextts:{p.slug}", name=p.name, language=p.language, gender=p.gender,
                             blurb_en=p.blurb_en, blurb_zh=p.blurb_zh) for p in load_presets()]

    @serialized_mlx
    def load(self) -> None:
        if self._model is not None:
            return
        from thundertalk.core.tts import TtsModelMissing
        if not self.is_ready():
            raise TtsModelMissing(self.repo)
        tp = str(_third_party())
        if tp not in sys.path:
            sys.path.insert(0, tp)
        from mlx_indextts.generate_v25 import IndexTTSv25      # imports are CPU work: outside GPU_LOCK
        with self._lock, GPU_LOCK:
            if self._model is None:
                # W2V-BERT and CAMPPlus come from the same folder (w2v-bert/, *.safetensors): no network,
                # no PyTorch.
                self._model = IndexTTSv25(model_dir=str(self._snapshot()), quantize_bits=8,
                                          reference_backend="mlx", vocoder_backend="reference")

    @serialized_mlx
    def unload(self) -> None:
        with self._lock:
            self._model = None
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass

    tones = ("happy", "sad", "angry", "afraid", "surprised")   # calm and melancholic change little

    def supports_style(self, model: str = "") -> bool:
        return True

    def follows(self, style: str, model: str = "") -> bool:
        return bool(emotion(style))

    def free_style(self) -> bool:
        return False

    @serialized_mlx
    def generate(self, text: str, voice, language: str, *, seed: int = 0,
                 speed: float = 1.0, context: Optional[dict] = None) -> np.ndarray:
        ref = self._reference_path(voice)
        feeling = emotion(str((context or {}).get("style") or ""),
                          _STRENGTH if isinstance(voice, str) else _CLONE_STRENGTH)
        self.load()
        if context is not None:
            context["native_speed"] = True
        m = self._model
        cfm = getattr(getattr(m, "s2mel_mlx", None), "cfm", None)
        # Steps aside for dictation per GPT token, per diffusion step of the mel
        # decoder, and between pieces of the vocoder (one pass over a 15 s
        # sentence held the GPU for 6.8 s). 32 frames of context make the pieces
        # equal to the one-pass vocoder (measured 104 dB SNR). 128-frame pieces
        # (about 0.5 s of GPU each; 256 took up to 1.3 s under load), 64 while the
        # user dictates; ~6% more time for the whole sentence.
        voc = getattr(m, "bigvgan_mlx", None)
        vocoder = chunked(voc, in_axis=2, out_axis=2, chunk=128, ctx=32, small_chunk=64) if voc is not None else None
        with GPU_LOCK, preemptible((getattr(m, "gpt", None), "generate_step"), (cfm, "estimator")), \
                replaced(m if voc is not None else None, "bigvgan_mlx", vocoder):
            audio = self._model.generate(
                text, str(ref), language=_LANG.get(language, "auto"), seed=int(seed) & 0x7FFFFFFF,
                speed=float(speed), max_text_tokens_per_segment=120, interval_silence=200,
                **({"emotion": feeling} if feeling else {}))
        return np.asarray(audio, dtype=np.float32).reshape(-1)

    @serialized_mlx
    def warm_up(self, voice, language: str) -> None:
        """The port loads W2V-BERT and CAMPPlus on its first request and caches
        each reference's speaker features by path; do both now, each step in its
        own GPU_LOCK hold so a dictation can slip in between, then speak one word."""
        ref = self._reference_path(voice)
        self.load()
        m = self._model
        if hasattr(m, "_process_reference_audio"):
            with GPU_LOCK:
                m._process_reference_audio(str(ref))
        super().warm_up(voice, language)

    # ── references ───────────────────────────────────────────────────────
    def _reference_path(self, voice) -> Path:
        if isinstance(voice, str):
            slug = voice.split(":", 1)[1] if voice.startswith("indextts:") else None
            clip = next((p for p in load_presets() if p.slug == slug), None)
            if clip is None:
                raise ValueError(f"unknown IndexTTS voice: {voice}")
            return clip.wav
        # ClonePrompt: 24 kHz float32 → a stable temp WAV (the port reads files and
        # caches speaker features per path, so the same prompt must map to one path).
        from thundertalk.core import audio_io
        a = np.asarray(voice.audio, dtype=np.float32).reshape(-1)
        key = hashlib.sha1(a.tobytes()).hexdigest()[:16]
        path = self._tmp / f"{key}.wav"
        if not path.is_file():
            self._tmp.mkdir(parents=True, exist_ok=True)
            audio_io.write_wav(str(path), a, 24000)
        return path
