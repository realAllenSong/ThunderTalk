"""IndexTTS-2.5 (bilibili) on MLX, through the vendored ``third_party/mlx_indextts``.

IndexTTS is a pure cloning model: every voice is a reference recording. The
built-in voices are the shared preset clips (``presets.py``); "My voices" are
the user's own recordings.

Mac notes (see third_party/README.md): the official PyTorch build is slow and
memory-hungry on MPS, so this uses the MLX port with the fp32 GroupNorm fix,
8-bit weights (1.7 GB) and the official 120-token text segmentation.
"""

from __future__ import annotations

import hashlib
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

REPO = "vanch007/mlx-indextts2-2.5-8bit"
W2V_REPO = "facebook/w2v-bert-2.0"          # semantic front-end, fetched by the port via transformers
SR = 22050
_LANG = {"chinese": "zh", "english": "en", "japanese": "ja", "spanish": "es", "arabic": "ar"}
# Everything the vendored port reads at load time. The generic MLX download
# filter (json/safetensors/txt/model) used to skip the yaml, .pt and tiktoken
# files, so fresh installs never became ready.
_NEEDED = ("config.yaml", "gpt.safetensors", "s2mel.safetensors", "bigvgan.safetensors",
           "codec.safetensors", "model_manifest.json", "wav2vec2bert_stats.pt",
           "feat1.pt", "feat2.pt", "multilingual_zh_ja_yue_char_del.tiktoken")
_EXTRA_FILES = ("*.yaml", "*.pt", "*.tiktoken")
_W2V_NEEDED = ("config.json", "preprocessor_config.json", "model.safetensors")
# Torch-free reference conditioning (W2V-BERT + CAMPPlus on MLX, from blossomstack/mlx-indextts):
# these two converted files live in ~/.thundertalk/models/indextts-native; with them IndexTTS needs no
# PyTorch component. Without them the port falls back to its PyTorch front end.
NATIVE_DIR = "indextts-native"
NATIVE_FILES = ("campplus.safetensors", "reference-stats.safetensors")


def _third_party() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[3]))
    return base / "third_party"


class IndexTTSBackend(TtsBackend):
    preemptible = True
    info = BackendInfo(
        params="~0.8B", language_codes=("zh", "en", "ja", "es", "ar"), speed="realtime",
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
        downloads=(Download(kind="hf", source=REPO, size_mb=1720, allow=_EXTRA_FILES, required=_NEEDED),
                   Download(kind="hf", source=W2V_REPO, size_mb=2320, required=_W2V_NEEDED)),
        components=("torch",),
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

    @staticmethod
    def native_dir() -> Path:
        from thundertalk.core.models import get_models_dir
        return get_models_dir() / NATIVE_DIR

    def native(self) -> bool:
        """The MLX reference front end is available (no PyTorch needed)."""
        return all((self.native_dir() / f).is_file() for f in NATIVE_FILES)

    def _model_dir(self) -> Path:
        """The weights folder the port reads. Native: the snapshot's files linked beside the two
        converted ones (the Hugging Face cache stays untouched)."""
        snap = self._snapshot()
        if not self.native():
            return snap
        d = self.native_dir() / "model"
        d.mkdir(parents=True, exist_ok=True)
        for f in list(snap.iterdir()) + [self.native_dir() / n for n in NATIVE_FILES]:
            link = d / f.name
            target = f.resolve()
            if link.is_symlink() and link.resolve() != target:
                link.unlink()
            if not link.exists():
                link.symlink_to(target)
        return d

    def is_ready(self) -> bool:
        from thundertalk.core.models import hf_snapshot_dir
        snap, w2v = self._snapshot(), hf_snapshot_dir(W2V_REPO)
        from thundertalk.core.runtime import needed
        return bool((self.native() or not needed()) and snap and all((snap / f).exists() for f in _NEEDED)
                    and w2v and all((w2v / f).exists() for f in _W2V_NEEDED))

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
        if not self.native():
            from thundertalk.core.runtime import require
            require()                                       # the PyTorch front end
        tp = str(_third_party())
        if tp not in sys.path:
            sys.path.insert(0, tp)
        import os
        from thundertalk.core.models import hf_snapshot_dir
        # Point the port at the cached encoder so it never reaches the network.
        os.environ.setdefault("INDEXTTS_W2V_BERT_DIR", str(hf_snapshot_dir(W2V_REPO)))
        from mlx_indextts.generate_v25 import IndexTTSv25      # torch & co: CPU work, outside GPU_LOCK
        with self._lock, GPU_LOCK:
            if self._model is None:
                self._model = IndexTTSv25(model_dir=str(self._model_dir()), quantize_bits=8,
                                          reference_backend="mlx" if self.native() else "torch",
                                          vocoder_backend="reference")

    @serialized_mlx
    def unload(self) -> None:
        with self._lock:
            self._model = None
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass

    @serialized_mlx
    def generate(self, text: str, voice, language: str, *, seed: int = 0,
                 speed: float = 1.0, context: Optional[dict] = None) -> np.ndarray:
        ref = self._reference_path(voice)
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
                speed=float(speed), max_text_tokens_per_segment=120, interval_silence=200)
        return np.asarray(audio, dtype=np.float32).reshape(-1)

    @serialized_mlx
    def warm_up(self, voice, language: str) -> None:
        """The port loads W2V-BERT and CAMPPlus on its first request and caches
        each reference's speaker features by path; do both now, each step in its
        own GPU_LOCK hold so a dictation can slip in between, then speak one word."""
        ref = self._reference_path(voice)
        self.load()
        m = self._model
        if getattr(m, "reference_backend", "torch") == "torch" and hasattr(m, "_ensure_pytorch_modules"):
            with GPU_LOCK:
                m._ensure_pytorch_modules()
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
