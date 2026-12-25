"""ASR engine — multi-backend architecture.

Backends (determined per-model variant, not globally):
  - MLX:       mlx-qwen3-asr on Apple Silicon (Metal GPU). RTF ~0.06-0.08.
  - ONNX-CPU:  sherpa-onnx on any platform (CPU only). RTF ~0.3-0.5.
  - ONNX-CUDA: sherpa-onnx with CUDA on NVIDIA GPUs. RTF ~0.05.

load_model() receives the backend from the ModelInfo.backend field.
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import platform
import re
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from thundertalk.core.gpu_lock import GPU_LOCK
from thundertalk.core.mlx_runtime import evaluate_model, serialized_mlx
from thundertalk.core.model_metadata import COHERE_LANGUAGES as COHERE_LANGS


# Strip leaked model special tokens from ASR output. Qwen3-ASR was
# trained with a chat-template wrapper (`<asr_text>...</asr_text>`,
# `<|im_start|>`, `<|im_end|>`) and a language-tag scheme (`<|zh|>`),
# and on short or noisy audio its inference wrapper occasionally lets
# one of those control markers reach us. Likewise SenseVoice has its
# own `<|HAPPY|>`, `<|Speech|>`, `<|withitn|>` event tags.
#
# The two patterns deliberately require something tag-like:
#   - `<|...|>` — pipe-wrapped special tokens
#   - `</?<letter>...>` — XML-ish tags whose name STARTS with a letter
#
# So legitimate dictation like "x < 5", "<3", "if a<b" is left alone —
# `5`, `3`, `b` (well, `b` is a letter, but "a<b" has no `>`) don't
# match a full tag. Only well-formed tag tokens get stripped.
_RX_PIPE_TOKEN = re.compile(r"<\|[^|>\s]*\|>")
_RX_XML_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9_]*(\s+[^>]*)?>")
# MOSS labels non-speech sounds ("[clear throat]", "[sniff]", "[Clapping]");
# they are not dictated words.
_RX_SOUND_EVENT = re.compile(r"\[[A-Za-z][A-Za-z _'-]{1,30}\]")


def _strip_special_tokens(text: str) -> str:
    """Remove model-special tokens that occasionally leak into output."""
    out = _RX_PIPE_TOKEN.sub("", text)
    out = _RX_XML_TAG.sub("", out)
    return out.strip()


# ---------------------------------------------------------------------------
# Platform detection (used for informational display, not backend selection)
# ---------------------------------------------------------------------------

_SYSTEM = platform.system()
_MACHINE = platform.machine()
_IS_APPLE_SILICON = _SYSTEM == "Darwin" and _MACHINE == "arm64"

_MLX_AVAILABLE: bool | None = None  # None = not yet checked

def _check_mlx() -> bool:
    """Lazy-check MLX availability (import only when first needed)."""
    global _MLX_AVAILABLE
    if _MLX_AVAILABLE is not None:
        return _MLX_AVAILABLE
    if not _IS_APPLE_SILICON:
        _MLX_AVAILABLE = False
        return False
    try:
        import mlx.core  # noqa: F401
        import mlx_qwen3_asr  # noqa: F401
        _MLX_AVAILABLE = True
    except ImportError as e:
        import sys
        import traceback
        print("MLX Load Error:", e, file=sys.stderr)
        traceback.print_exc()
        _MLX_AVAILABLE = False
    return _MLX_AVAILABLE

_HAS_NVIDIA = False
if _SYSTEM in ("Linux", "Windows"):
    try:
        import subprocess as _sp
        _r = _sp.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=3,
        )
        if _r.returncode == 0 and _r.stdout.strip():
            _HAS_NVIDIA = True
    except (FileNotFoundError, Exception):
        pass


# ---------------------------------------------------------------------------
# sherpa-onnx helpers
# ---------------------------------------------------------------------------

def _detect_threads(memory_mode: str = "high") -> int:
    """Inference thread count.

    "low" memory mode caps to 4 threads. ONNX Runtime allocates a
    ~128 MB arena per thread; capping saves ~half a GB on a 14-core
    M-series chip vs the default 0.65×cores.
    """
    if memory_mode == "low":
        return 4
    n = os.cpu_count() or 4
    if _IS_APPLE_SILICON:
        return max(4, int(n * 0.65))
    elif _SYSTEM == "Windows":
        return max(4, int(n * 0.75))
    return max(4, int(n * 0.80))


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class AsrResult:
    text: str
    duration_secs: float
    inference_ms: int
    model: str
    backend: str = ""
    rtf: float = 0.0
    tokens: list[str] = field(default_factory=list)
    token_timestamps: list[float] = field(default_factory=list)
    truncated: bool = False
    recovery_source: str = ""
    no_speech: bool = False  # explicit decoder silence marker, not an energy gate
    # (start_s, end_s, text) per word, from engines with acoustic word times (Apple)
    words: list[tuple[float, float, str]] = field(default_factory=list)
    language: str = ""       # the locale an engine chose, when it chose one


# ---------------------------------------------------------------------------
# AsrEngine
# ---------------------------------------------------------------------------

MOSS_DICTATION_SPAN_S = 60.0     # longest piece MOSS decodes in one pass while dictating
# Cohere Transcribe keeps every intermediate buffer of a decode in MLX's cache; with the
# default limit and no clear after each take, the process grew to 12 GB over a test set.
COHERE_CACHE_BYTES = 1 << 30
COHERE_WINDOW_S = 35.0           # the model's own window (mlx-audio cuts long audio near quiet points)
# Cohere writes ASCII ",?!;:" after Chinese characters (219 times in 196 Chinese test clips).
_RX_ASCII_AFTER_HAN = re.compile(r"(?<=[\u4e00-\u9fff])([,?!;:]) ?")
_FULLWIDTH = str.maketrans(",?!;:", "，？！；：")
_QWEN_LANG = {"en": "English", "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "ru": "Russian"}
# Unicode ranges each language may write in (Latin is always allowed: names and terms).
_SCRIPTS = {
    "zh": [(0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x3000, 0x303F), (0xFF00, 0xFFEF)],
    "en": [],
    "ja": [(0x3040, 0x30FF), (0x4E00, 0x9FFF), (0x3000, 0x303F), (0xFF00, 0xFFEF)],
    "ko": [(0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F), (0x4E00, 0x9FFF)],
    "ru": [(0x0400, 0x04FF)],
    "el": [(0x0370, 0x03FF), (0x1F00, 0x1FFF)],
    "ar": [(0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
    "vi": [(0x1E00, 0x1EFF)],                # Latin Extended Additional (ế, ộ, ừ...)
}
LANG_HINTS = {("zh", "en"): "中文或英文（Chinese or English）。", ("en", "zh"): "English or Chinese（中文或英文）。"}


def foreign_script(text: str, languages: list[str]) -> bool:
    """True when most letters of ``text`` are in a script none of ``languages``
    writes (Hangul or Thai from a Chinese/English speaker)."""
    allowed = [r for code in languages for r in _SCRIPTS.get(code, [])]
    letters = [c for c in text or "" if c.isalpha()]
    if not letters:
        return False
    def ok(c: str) -> bool:
        cp = ord(c)
        return c.isascii() or 0x00C0 <= cp <= 0x024F or any(a <= cp <= b for a, b in allowed)
    return sum(not ok(c) for c in letters) > len(letters) * 0.3


def load_qwen_mlx(path_or_repo: str):
    """Load a Qwen3-ASR MLX model in float16, or as saved when it is quantized.

    mlx_qwen3_asr only reads models quantized as a whole. ThunderTalk's 8-bit
    builds quantize the text decoder (where dictation spends its time, one
    token after another) and keep the audio encoder in float16, so only the
    layers saved with quantization scales are quantized here."""
    import json

    import mlx.core as mx
    import mlx.nn as nn
    import mlx_qwen3_asr
    from mlx_qwen3_asr import load_models as L

    path = L._resolve_path(path_or_repo)
    qconf = path / "quantization_config.json"
    if not qconf.is_file():
        return mlx_qwen3_asr.load_model(path_or_repo, dtype=mx.float16)[0]
    q = json.loads(qconf.read_text(encoding="utf-8"))
    config = L.Qwen3ASRConfig.from_dict(json.loads((path / "config.json").read_text(encoding="utf-8")))
    weights = L.remap_weights(L._load_safetensors(path))
    model = L.Qwen3ASRModel(config)
    nn.quantize(model, bits=int(q.get("bits", 8)), group_size=int(q.get("group_size", 64)),
                class_predicate=lambda name, _m: f"{name}.scales" in weights)
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())
    model.eval()
    model._source_model_id = path_or_repo
    model._resolved_model_path = str(path)
    return model


def seed_tokenizer(model_dir: str) -> None:
    """Serve the Qwen3-ASR tokenizer from the model folder on disk.

    Handed a model object, mlx_qwen3_asr looks its tokenizer up under the default
    repo id, i.e. the Hugging Face cache of Qwen/Qwen3-ASR-0.6B. Without that cache
    it either fails offline (thundertalk serve, --cli) or downloads the whole 1.8 GB
    base model just for two text files. Every Qwen3-ASR size and our tuned model
    share one tokenizer (vocab.json and merges.txt are byte-identical)."""
    from pathlib import Path
    p = Path(model_dir)
    if not ((p / "vocab.json").is_file() and (p / "merges.txt").is_file()):
        return
    from mlx_qwen3_asr.config import DEFAULT_MODEL_ID
    from mlx_qwen3_asr.tokenizer import Tokenizer, _TokenizerHolder
    key = _TokenizerHolder._canonical_key(DEFAULT_MODEL_ID)
    if _TokenizerHolder._cache.get(key) is None:
        _TokenizerHolder._cache.put(key, Tokenizer(str(p)))


def remember_encoder_output(model) -> None:
    """Keep the audio encoder's last output on ``model``.

    Checking hotword stretches (hotword_score) needs the encoder output of the
    take the decoder has just written. Asked again with the same features, the
    encoder now answers from memory instead of encoding the take twice. Set past
    mlx's own attribute handling, so the module itself stays in the parameter tree."""
    import mlx.core as mx

    tower = model.audio_tower
    last: dict = {}

    def audio_tower(mel, feature_lens):
        seen = last.get("mel")
        if (seen is not None and seen.shape == mel.shape and seen.dtype == mel.dtype
                and bool(mx.array_equal(seen, mel).item())):
            return last["out"]
        out = tower(mel, feature_lens)
        last.update(mel=mel, out=out)
        return out

    object.__setattr__(model, "audio_tower", audio_tower)


class AsrEngine:
    def __init__(self) -> None:
        self._state_lock = threading.RLock()
        self._recognizer = None          # sherpa-onnx recognizer (ONNX backends)
        self._mlx_model = None           # pre-loaded mlx model object
        self._moss_model = None          # MOSS-Transcribe-Diarize (mlx-audio)
        self._cohere_model = None        # Cohere Transcribe 2.0 (mlx-audio cohere_asr_v2)
        self._apple = None               # Apple Speech framework (core/apple_speech.py)
        self._cloud: Optional[str] = None  # cloud model id "<provider>:<model>" (core/cloud.py)
        self._language_code = "auto"     # settings code, before mapping to Qwen names
        self._model_id: Optional[str] = None
        self._hotwords: str = ""
        self._builtin_terms = True       # core/terms.py: AI-era vocabulary + spelling fixes
        self._stream = None              # core/cloud_stream.CloudStream (cloud dictation)
        self._streamed: Optional[tuple[str, int]] = None
        self._context_override: Optional[str] = None
        self._auto_languages: list[str] = ["zh", "en"]   # what "auto" may answer in
        self._hotword_set: set[str] = set()
        self._model_dir: str = ""
        self._model_family: str = ""
        self._active_backend: str = ""   # actual backend of the currently loaded model
        self._language: Optional[str] = None  # forced language (None = auto-detect)
        self._itn_enabled: bool = True   # Inverse Text Normalization
        self._speaker_labels: bool = False  # MOSS: keep S01:/S02: in dictation
        self._max_new_tokens: int = 2048    # sherpa Qwen3 load-time generation limit

        print(f"[ASR] Platform: {_SYSTEM}/{_MACHINE}  "
              f"mlx=lazy  "
              f"nvidia={'yes' if _HAS_NVIDIA else 'no'}")

    @property
    def is_loaded(self) -> bool:
        return (
            self._recognizer is not None
            or self._mlx_model is not None
            or self._moss_model is not None
            or self._cohere_model is not None
            or self._apple is not None
            or self._cloud is not None
        )

    @property
    def is_cloud(self) -> bool:
        """Recognition sends audio to a provider (no live preview, no GPU)."""
        return self._cloud is not None

    @property
    def word_timestamps(self) -> bool:
        """Results carry acoustic per-word times (``AsrResult.words``)."""
        return self._apple is not None

    @property
    def current_model(self) -> Optional[str]:
        return self._model_id

    @property
    def active_backend(self) -> str:
        return self._active_backend

    @property
    def uses_gpu(self) -> bool:
        """MLX models decode on the shared Metal GPU (under GPU_LOCK)."""
        return self._mlx_model is not None or self._moss_model is not None or self._cohere_model is not None

    def _model_info(self):
        from thundertalk.core.models import BUILTIN_MODELS
        if self._active_backend == "cloud":
            from thundertalk.core import cloud
            return cloud.model_info(self._model_id or "")
        return next((m for m in BUILTIN_MODELS
                     if m.family == self._model_family and m.backend == self._active_backend), None)

    @property
    def file_window_s(self) -> float:
        """Studio cuts a file into windows of this length the model's own way (0: at pauses)."""
        return COHERE_WINDOW_S if self._cohere_model is not None else 0.0

    @property
    def max_clip_seconds(self) -> float:
        info = self._model_info()
        return info.max_clip_seconds if info else 20.0

    def _prompt_hotwords(self) -> str:
        words = self._bounded(self._hotwords.split("/"))
        if "/".join(words) != self._hotwords:
            print(f"[ASR] Hotword prompt bounded to {len(','.join(words).encode('utf-8'))} UTF-8 bytes")
        return ",".join(words)

    def _bounded(self, candidates: list[str]) -> list[str]:
        info = self._model_info()
        limit = info.max_hotword_bytes if info else 64
        words, size = [], 0
        for word in candidates:
            cost = len(word.encode("utf-8")) + bool(words)
            if size + cost <= limit:
                words.append(word)
                size += cost
        return words

    def _bounded_prompt(self, candidates: list[str]) -> str:
        """Prompt for the second, hinted decode: the hotwords the plain
        transcript sounds like, closest first, within the model's budget."""
        return " ".join(self._bounded(candidates))

    @property
    def needs_reload_for_hotwords(self) -> bool:
        """True if the loaded model is sherpa-onnx (hotwords baked at load time)."""
        return self._recognizer is not None

    def set_hotwords(self, words: list[str]) -> None:
        """Store hotwords. Does NOT reload the model — caller must handle reload."""
        self._hotwords = "/".join(w.strip() for w in words if w.strip())
        self._hotword_set = {w.strip().lower() for w in words if w.strip()}

    def set_auto_languages(self, codes: list[str]) -> None:
        """Languages the user speaks; with auto-detect, output in any other
        script is decoded again (see foreign_script)."""
        codes = [c for c in (codes or []) if c in _SCRIPTS]
        self._auto_languages = codes or ["zh", "en"]

    def set_builtin_terms(self, enabled: bool) -> None:
        """Built-in AI-era terms (Claude Code, ChatGPT, MCP…): appended after the
        user's hotwords for engines with room for them (cloud, Apple Speech), and
        their spelling fixed in every engine's output."""
        self._builtin_terms = bool(enabled)

    def _user_hotwords(self) -> list[str]:
        return [w for w in self._hotwords.split("/") if w]

    def set_context_terms(self, words: list[str]) -> None:
        """Names read from where the user is typing (core.context_terms), for
        the next final decode. Checked like hotwords, after the user's own."""
        self._context_terms = [w.strip() for w in (words or []) if w and w.strip()]

    def _checked_words(self) -> list[str]:
        own = self._user_hotwords()
        seen = {w.lower() for w in own}
        return own + [w for w in getattr(self, "_context_terms", []) if w.lower() not in seen]

    def _is_hotword_hallucination(self, text: str) -> bool:
        """Detect when ASR output is just a concatenation of hotwords (hallucinated)."""
        if not self._hotword_set:
            return False
        words = text.replace(",", " ").replace("，", " ").replace("、", " ").split()
        if not words:
            return False
        hotword_count = sum(1 for w in words if w.strip().lower() in self._hotword_set)
        return hotword_count >= len(words) * 0.8 and len(words) >= 2

    @property
    def labels_speakers(self) -> bool:
        """Dictation writes down several speakers (MOSS with speaker labels on):
        "only my voice" would defeat it, so it is not applied."""
        return self._speaker_labels and self.active_backend == "mlx-moss"

    def set_speaker_labels(self, enabled: bool) -> None:
        """MOSS dictation: keep S01:/S02: speaker labels in the pasted
        text when the utterance contains two or more speakers."""
        self._speaker_labels = bool(enabled)
        print(f"[ASR] Speaker labels: {'on' if self._speaker_labels else 'off'}")

    def set_language(self, language: str) -> None:
        """Set forced language for transcription. 'auto' = auto-detect."""
        self._language_code = language or "auto"
        if language in ("auto", ""):
            self._language = None
        else:
            # Map our settings codes to mlx_qwen3_asr language names
            _LANG_MAP = {
                "en": "English", "zh": "Chinese", "ja": "Japanese",
                "ko": "Korean", "es": "Spanish", "fr": "French",
                "de": "German", "ar": "Arabic", "hi": "Hindi",
                "it": "Italian", "pt": "Portuguese", "ru": "Russian",
                "nl": "Dutch", "tr": "Turkish",
            }
            self._language = _LANG_MAP.get(language, language)
        print(f"[ASR] Language set to: {self._language or 'auto-detect'}")

    @contextmanager
    def _locked(self, *, gpu: bool = False):
        """Keep model state stable; always take Metal before the state lock.

        CPU calls use only this instance's lock. Recheck after acquiring it
        because another thread may have changed the backend in the meantime.
        """
        while True:
            metal = gpu or self.uses_gpu
            if metal:
                GPU_LOCK.acquire()
            self._state_lock.acquire()
            if metal or not self.uses_gpu:
                break
            self._state_lock.release()
        try:
            yield
        finally:
            self._state_lock.release()
            if metal:
                GPU_LOCK.release()

    def unload(self) -> None:
        with self._locked():
            self._unload()

    def _unload(self) -> None:
        had_mlx = self.uses_gpu
        mx = sys.modules.get("mlx.core") if had_mlx else None
        if mx is not None:
            from thundertalk.core.mlx_runtime import synchronize
            synchronize()
        self._recognizer = None
        self._mlx_model = None
        self._moss_model = None
        self._cohere_model = None
        self._apple = None
        self._cloud = None
        from thundertalk.core import diarize
        diarize.unpin_model(self)
        self._model_id = None
        if mx is not None:
            mx.clear_cache()

    # -- Loading ----------------------------------------------------------

    def load_model(self, model_dir: str, family: str, backend: str = "onnx",
                   memory_mode: str = "high") -> None:
        from thundertalk.core.models import busy, ids_for_source
        with busy(ids_for_source(model_dir)), self._locked(gpu=backend.startswith("mlx")):
            try:
                self._load_model(model_dir, family, backend, memory_mode)
            except BaseException:
                self._unload()
                raise

    def _load_model(
        self,
        model_dir: str,
        family: str,
        backend: str = "onnx",
        memory_mode: str = "high",
    ) -> None:
        """Load model using the specified backend (from ModelInfo.backend).

        memory_mode = "low" trims KV-cache buffers and thread count
        to cut runtime RAM by roughly 3 GB on Apple Silicon, at the
        cost of shorter max-utterance length and slightly higher RTF.
        """
        self.unload()
        self._model_dir = model_dir
        self._model_family = family
        self._memory_mode = memory_mode
        self._active_backend = backend

        if backend in ("mlx", "mlx-moss", "mlx-cohere"):
            from thundertalk.core import speech
            speech.release_gpu()          # an idle Studio voice model makes room
        if backend == "mlx":
            if not _check_mlx():
                raise RuntimeError("MLX is not available on this system")
            self._load_mlx_qwen3(model_dir)
        elif backend == "mlx-moss":
            if not _check_mlx():
                raise RuntimeError("MLX is not available on this system")
            self._load_mlx_moss(model_dir)
        elif backend == "mlx-cohere":
            if not _check_mlx():
                raise RuntimeError("MLX is not available on this system")
            self._load_mlx_cohere(model_dir)
        elif backend == "apple":
            self._load_apple()
        elif backend == "cloud":
            self._load_cloud(model_dir)
        elif family == "SenseVoice":
            self._load_sherpa_sensevoice(model_dir, backend, memory_mode)
        elif family in ("Qwen3-ASR", "Qwen3-ASR-1.7B"):
            self._load_sherpa_qwen3(model_dir, backend, memory_mode)
        elif family == "Fun-ASR-Nano":
            self._load_sherpa_funasr(model_dir, memory_mode)
        elif family.startswith("Parakeet-TDT"):
            self._load_sherpa_parakeet(model_dir, backend, memory_mode)
        else:
            raise ValueError(f"Unknown model family: {family}")

    def _onnx_provider(self, backend: str) -> str:
        if backend == "onnx-cuda" and _HAS_NVIDIA:
            return "cuda"
        return "cpu"

    @serialized_mlx
    def _load_mlx_qwen3(self, model_dir: str) -> None:
        import mlx_qwen3_asr
        import mlx.core as mx

        # Buffer cache used *within* one recognition. Measured on M3 Max
        # (10 utterances, ~2.5 min): limit 0 → 4x real time, 512 MB → 6.5x,
        # 1 GB → 7x, 2 GB → 11x, 4 GB → 12x. Peak memory is the same (4.4 GB)
        # at every setting, and the cache is emptied after each recognition,
        # so idle memory is unaffected either way.
        mx.set_cache_limit(2048 << 20)

        hf_repo = model_dir
        source = model_dir
        if hf_repo.startswith("hf://"):
            hf_repo = source = hf_repo[5:]
            # Load what is on disk; asking the Hub first made every launch wait for
            # it, and a new upload download itself inside this call.
            from thundertalk.core.models import hf_local_snapshot
            cached = hf_local_snapshot(hf_repo)
            if cached is not None:
                source = str(cached)

        print(f"[ASR-MLX] Calling load_model({source!r})...")
        model = load_qwen_mlx(source)
        seed_tokenizer(source)
        evaluate_model(model)
        remember_encoder_output(model)
        mx.clear_cache()
        print("[ASR-MLX] load_model returned")
        self._mlx_model = model
        self._model_id = hf_repo.split("/")[-1] if "/" in hf_repo else os.path.basename(model_dir)
        print(f"[ASR] Loaded {hf_repo} via MLX (Metal GPU)  "
              f"hotwords={len(self._hotwords.split('/')) if self._hotwords else 0}")

    @serialized_mlx
    def _load_mlx_moss(self, model_dir: str) -> None:
        # diarize.load_model prefers the Models-page copy on disk and
        # falls back to the HF repo/cache — model_dir points at the same
        # local directory when downloaded, so both resolve identically.
        from thundertalk.core import diarize

        self._moss_model = diarize.load_model(owner=self)
        self._model_id = "MOSS-Transcribe-Diarize"
        print("[ASR] Loaded MOSS-Transcribe-Diarize via MLX (Metal GPU)")

    @serialized_mlx
    def _load_mlx_cohere(self, model_dir: str) -> None:
        import mlx.core as mx
        from mlx_audio.stt.utils import load_model

        repo = source = model_dir
        if model_dir.startswith("hf://"):
            repo = source = model_dir[5:]
            from thundertalk.core.models import hf_local_snapshot
            cached = hf_local_snapshot(repo)       # what is on disk; never ask the Hub at load
            if cached is not None:
                source = str(cached)
        mx.set_cache_limit(COHERE_CACHE_BYTES)
        print(f"[ASR-Cohere] Loading {source!r}...")
        model = load_model(source)
        evaluate_model(model)
        mx.clear_cache()
        self._cohere_model = model
        self._model_id = repo.split("/")[-1] if "/" in repo else os.path.basename(model_dir)
        print(f"[ASR] Loaded {repo} via MLX (Metal GPU, no hotwords)")

    def _load_apple(self) -> None:
        """Nothing to load: check that macOS can recognise on device, asking
        for Speech Recognition access the first time (app bundle only)."""
        from thundertalk.core import apple_speech

        def fail(key: str) -> RuntimeError:
            from thundertalk.core.i18n import t          # Qt; the CLI's happy path stays Qt-free
            return RuntimeError(t(key))

        if not apple_speech.available():
            raise fail("apple.unavailable")
        if not apple_speech.on_device_locales():
            raise fail("apple.no_locales")
        if apple_speech.request_permission() in ("denied", "restricted"):
            raise fail("apple.denied")
        self._apple = apple_speech.AppleRecognizer()
        self._model_id = "apple-speech"
        print(f"[ASR] Apple Speech ready  on-device={apple_speech.on_device_locales()}  "
              f"permission={apple_speech.authorization_status()}")

    def _load_cloud(self, model_id: str) -> None:
        """Nothing to load: check the provider is configured, keep the id."""
        from thundertalk.core import cloud
        pid, model = cloud.split_id(model_id)
        if not pid:
            raise ValueError(f"Unknown cloud model: {model_id}")
        if not cloud.is_configured(pid):
            raise cloud.CloudError("cloud_no_key", f"No API key for {cloud.PROVIDERS[pid].name}. "
                                   "Add one on the Models page.")
        self._cloud = f"{pid}:{model}"
        self._model_id = self._cloud
        print(f"[ASR] Cloud engine ready: {self._cloud} (audio is sent to {cloud.PROVIDERS[pid].name})")

    def _recognize_cloud(self, samples: np.ndarray, sample_rate: int, preview: bool) -> AsrResult:
        duration = len(samples) / sample_rate
        if preview:
            # The cloud preview is core/cloud_stream.py (each piece sent once);
            # re-sending growing windows here would bill the same audio again.
            return AsrResult(text="", duration_secs=duration, inference_ms=0,
                             model=self._cloud or "", backend="cloud")
        from thundertalk.core import cloud
        t0 = time.perf_counter()
        prefix, upto = self._streamed if self._streamed else ("", 0)
        self._streamed = None
        tail = samples[upto:]
        if upto and (len(tail) < 0.3 * sample_rate):
            r = cloud.Transcription(prefix)
            print(f"[ASR-Cloud] final = streamed text ({upto / sample_rate:.1f}s already sent)")
        else:
            r = self.cloud_segment(tail, prefix, sample_rate)
            if upto:
                from thundertalk.core.live_preview import join_text
                print(f"[ASR-Cloud] final: {upto / sample_rate:.1f}s streamed + {len(tail) / sample_rate:.1f}s tail")
                r.text = join_text(prefix, r.text)
        ms = int((time.perf_counter() - t0) * 1000)
        print(f"[ASR-Cloud] {duration:.1f}s → {len(r.text)} chars in {ms}ms ({self._cloud})")
        return AsrResult(text=r.text, duration_secs=duration, inference_ms=ms, model=self._cloud or "",
                         backend="cloud", rtf=ms / 1000 / duration if duration else 0.0,
                         language=r.language)

    def cloud_segment(self, samples: np.ndarray, previous: str = "", sample_rate: int = 16000):
        """One cloud request for ``samples`` (a whole take or one streamed piece)."""
        from thundertalk.core import cloud
        from thundertalk.core.terms import BUILTIN_TERMS
        return cloud.transcribe(self._cloud or "", samples, sample_rate, language=self._language_code,
                                hotwords=self._user_hotwords(),
                                terms=list(BUILTIN_TERMS) if self._builtin_terms else None,
                                previous=previous)

    def attach_stream(self, stream) -> None:
        """Dictation with a cloud engine: ``recognize`` asks ``stream`` for the
        part of the take it already transcribed (core/cloud_stream.py)."""
        self._stream = stream

    def _apple_locales(self) -> list[str]:
        from thundertalk.core import apple_speech
        code = self._language_code
        return apple_speech.auto_locales() if code in ("", "auto") else [apple_speech.resolve_locale(code)]

    def _recognize_apple(self, samples: np.ndarray, sample_rate: int, preview: bool) -> AsrResult:
        duration = len(samples) / sample_rate
        from thundertalk.core import apple_speech
        from thundertalk.core.terms import merged
        t0 = time.perf_counter()
        try:
            hints = merged(self._user_hotwords(), self._builtin_terms)[:100]
            if preview:
                r = self._apple.recognize_quick(samples, sample_rate, self._apple_locales(), contextual=hints)
            else:
                r = self._apple.recognize(samples, sample_rate, self._apple_locales(),
                                          contextual=hints, dictation=True)
        except apple_speech.AppleSpeechError as exc:
            if exc.code in ("permission_denied", "locale_unsupported"):
                from thundertalk.core.i18n import t
                exc.args = (t(f"apple.{'denied' if exc.code == 'permission_denied' else 'locale_unsupported'}"),)
            raise
        ms = int((time.perf_counter() - t0) * 1000)
        print(f"[ASR-Apple] {duration:.1f}s → {len(r.text)} chars in {ms}ms ({r.locale}, conf {r.confidence:.2f})")
        return AsrResult(text=r.text, duration_secs=duration, inference_ms=ms, model="apple-speech",
                         backend="apple", rtf=ms / 1000 / duration if duration else 0.0,
                         tokens=[w.text for w in r.words], token_timestamps=[w.start for w in r.words],
                         words=[(w.start, w.end, w.text) for w in r.words], language=r.locale)

    def _load_sherpa_sensevoice(
        self, model_dir: str, backend: str, memory_mode: str = "high"
    ) -> None:
        import sherpa_onnx
        model_file = _find(model_dir, "model", ".onnx")
        tokens_file = os.path.join(model_dir, "tokens.txt")
        provider = self._onnx_provider(backend)
        threads = _detect_threads(memory_mode)

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=model_file,
            tokens=tokens_file,
            language="auto",
            use_itn=True,
            num_threads=threads,
            provider=provider,
        )
        self._model_id = os.path.basename(model_dir)
        print(
            f"[ASR] Loaded SenseVoice  threads={threads}  "
            f"provider={provider}  memory_mode={memory_mode}"
        )

    def _load_sherpa_parakeet(
        self, model_dir: str, backend: str, memory_mode: str = "high"
    ) -> None:
        """NVIDIA Parakeet-TDT (NeMo transducer) via sherpa-onnx."""
        import sherpa_onnx
        encoder = _find(model_dir, "encoder", ".onnx")
        decoder = _find(model_dir, "decoder", ".onnx")
        joiner = _find(model_dir, "joiner", ".onnx")
        tokens_file = os.path.join(model_dir, "tokens.txt")
        provider = self._onnx_provider(backend)
        threads = _detect_threads(memory_mode)

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=encoder,
            decoder=decoder,
            joiner=joiner,
            tokens=tokens_file,
            model_type="nemo_transducer",
            num_threads=threads,
            provider=provider,
        )
        self._model_id = os.path.basename(model_dir)
        print(
            f"[ASR] Loaded Parakeet-TDT (sherpa-onnx nemo_transducer)  "
            f"threads={threads}  provider={provider}"
        )

    def _load_sherpa_funasr(self, model_dir: str, memory_mode: str) -> None:
        import sherpa_onnx
        threads = _detect_threads(memory_mode)
        tokenizer = os.path.join(model_dir, "Qwen3-0.6B")
        if not os.path.isdir(tokenizer):
            raise FileNotFoundError(f"Missing Fun-ASR-Nano tokenizer: {tokenizer}")
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_funasr_nano(
            encoder_adaptor=_find(model_dir, "encoder_adaptor", ".onnx"),
            llm=_find(model_dir, "llm", ".onnx"),
            embedding=_find(model_dir, "embedding", ".onnx"),
            tokenizer=tokenizer, hotwords=self._prompt_hotwords(),
            language="", itn=self._itn_enabled,
            max_new_tokens=256 if memory_mode == "low" else 512,
            num_threads=threads, provider="cpu")
        self._model_id = os.path.basename(model_dir)
        self._max_new_tokens = 256 if memory_mode == "low" else 512
        print(f"[ASR] Loaded Fun-ASR-Nano on CPU  threads={threads}")

    def _load_sherpa_qwen3(
        self, model_dir: str, backend: str, memory_mode: str = "high"
    ) -> None:
        import sherpa_onnx
        encoder = _find(model_dir, "encoder", ".onnx")
        decoder = _find(model_dir, "decoder", ".onnx")
        conv_frontend = _find(model_dir, "conv_frontend", ".onnx")
        tokenizer_dir = os.path.join(model_dir, "tokenizer")
        provider = self._onnx_provider(backend)
        threads = _detect_threads(memory_mode)

        # KV-cache + decoder-output limits. The "high" preset is what
        # the project shipped in 1.0 and supports very long single
        # utterances; the "low" preset trims them by 4× and saves
        # roughly 1 GB of pre-allocated decoder state.
        if memory_mode == "low":
            max_total_len = 1024
            max_new_tokens = 256
        else:
            max_total_len = 4096
            max_new_tokens = 2048
        self._max_new_tokens = max_new_tokens

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            encoder=encoder,
            decoder=decoder,
            conv_frontend=conv_frontend,
            tokenizer=tokenizer_dir if os.path.isdir(tokenizer_dir) else "",
            num_threads=threads,
            provider=provider,
            hotwords=self._prompt_hotwords(),
            max_total_len=max_total_len,
            max_new_tokens=max_new_tokens,
        )
        self._model_id = os.path.basename(model_dir)
        print(
            f"[ASR] Loaded Qwen3-ASR (sherpa-onnx)  threads={threads}  "
            f"provider={provider}  memory_mode={memory_mode}  "
            f"max_total_len={max_total_len}  max_new_tokens={max_new_tokens}"
        )

    # -- Inference --------------------------------------------------------

    def voice_gate_ready(self) -> bool:
        """True when the encoder voice gate was trained for the loaded model."""
        model = self._mlx_model
        if model is None:
            return False
        if getattr(self, "_voice_gate_for", None) is not model:
            from thundertalk.core import voice_gate
            self._voice_gate_fits = voice_gate.fits(model)
            self._voice_gate_for = model
        return bool(self._voice_gate_fits)

    def has_voice(self, samples: np.ndarray, sample_rate: int = 16000) -> bool:
        """False only when the encoder-level voice gate (voice_gate) is sure nobody
        speaks in the take. Models it was not trained for always answer True."""
        model = self._mlx_model
        if model is None or sample_rate != 16000 or samples is None or not len(samples):
            return True
        from thundertalk.core import voice_gate
        if getattr(self, "_voice_gate_for", None) is not model:
            self._voice_gate_fits = voice_gate.fits(model)
            self._voice_gate_for = model
        if not self._voice_gate_fits:
            return True
        with self._locked(gpu=True):
            return voice_gate.voiced(model, samples)

    def recognize(self, samples: np.ndarray, sample_rate: int = 16000,
                  *, preview: bool = False, cut_loops: bool = True) -> AsrResult:
        """*preview*: a live-preview decode of a partial clip. Generation is
        capped by clip length (with the 4096-token limit, Qwen3 MLX once ran
        57 s on a 5 s partial clip); the result is never pasted, so a
        truncated preview is harmless.

        A final result that loops ("hands up，hands up，…" far beyond what the
        clip can hold) is cut back at the loop; plausible text is never
        touched (repetition.clean). File transcription passes
        ``cut_loops=False``: it re-decodes a looping span in pieces instead,
        which recovers the words a cut would lose."""
        # Asked before the engine lock: the stream may still be decoding its last piece under it.
        done = None if preview else self._take_local_stream(samples, sample_rate)
        with self._locked():
            self._take_stream(samples, preview)
            if done is not None:
                from thundertalk.core.dictation import decode_chunks
                prefix, upto = done
                print(f"[ASR] {upto / sample_rate:.1f}s decoded while recording; "
                      f"{(len(samples) - upto) / sample_rate:.1f}s left")
                r = decode_chunks(self._recognize_any, samples, sample_rate, self.max_clip_seconds,
                                  start=upto, prefix=prefix)
            elif not preview and not self._streamed and len(samples) / sample_rate > self.max_clip_seconds:
                from thundertalk.core.dictation import decode_chunks
                r = decode_chunks(self._recognize_any, samples, sample_rate, self.max_clip_seconds)
            else:
                r = self._recognize_any(samples, sample_rate, preview=preview)
        if cut_loops and not preview and r.text:
            from thundertalk.core.repetition import clean
            text, cut = clean(r.text, len(samples) / sample_rate)
            if cut:
                print(f"[ASR] Repetition loop cut back: {len(r.text)} → {len(text)} chars")
                r.text = text
                r.truncated = True
        if self._builtin_terms and r.text:
            from thundertalk.core.terms import normalize
            r.text = normalize(r.text)
        return r

    # ── finishing earlier speech while recording (core/local_stream.py) ──
    _STREAM_BACKENDS = ("mlx", "onnx")        # engines whose long takes are decoded window by window

    @property
    def streams_locally(self) -> bool:
        """True for a loaded local engine that decodes a long take in windows cut at pauses
        (so the windows that are over can be decoded while the speaker goes on)."""
        return (self.is_loaded and self._cloud is None and self._apple is None and self._moss_model is None
                and (self._active_backend or "").startswith(self._STREAM_BACKENDS)
                and self.max_clip_seconds <= 60)

    def attach_local_stream(self, stream) -> None:
        self._local_stream = stream

    def stream_token(self):
        """What must stay the same from the first piece of a take to its final."""
        return (self._model_id, self._active_backend, self._language_code, self._hotwords,
                tuple(getattr(self, "_context_terms", ())), self._builtin_terms)

    def recognize_window(self, samples: np.ndarray, sample_rate: int = 16000) -> AsrResult:
        """The final decode of one window (hotwords checked), for the local stream."""
        from thundertalk.core.audio_level import normalize_quiet
        with self._locked():
            return self._recognize_any(normalize_quiet(samples, sample_rate), sample_rate)

    def _take_local_stream(self, samples: np.ndarray, sample_rate: int):
        stream = getattr(self, "_local_stream", None)
        if stream is None or sample_rate != 16000 or not self.streams_locally:
            return None
        return stream.take(samples)

    def _take_stream(self, samples: np.ndarray, preview: bool) -> None:
        self._streamed = None
        if self._cloud is not None and not preview and self._stream is not None:
            self._streamed = self._stream.take(samples)

    def _recognize_any(self, samples: np.ndarray, sample_rate: int,
                       *, preview: bool = False) -> AsrResult:
        if not self.is_loaded:
            raise RuntimeError("No model loaded")
        if len(samples) == 0:
            raise ValueError("Empty audio")

        from thundertalk.core.audio_level import is_digital_silence, normalize_quiet
        if is_digital_silence(samples):
            duration = len(samples) / sample_rate
            print("[ASR] Digital silence, skipping inference")
            return AsrResult(text="", duration_secs=duration, inference_ms=0,
                             model=self._model_id or "unknown", backend=self._active_backend)
        # A quiet voice (far or low-gain mic) is raised, not skipped.
        samples = normalize_quiet(samples, sample_rate)

        if self._apple is not None:
            return self._recognize_apple(samples, sample_rate, preview)

        if self._cloud is not None:
            return self._recognize_cloud(samples, sample_rate, preview)

        # MLX runs on the shared Metal queue; serialise with TTS / file jobs.
        if self._moss_model is not None:
            with GPU_LOCK:
                return self._recognize_moss(samples, sample_rate)

        if self._mlx_model is not None:
            with GPU_LOCK:
                return self._recognize_mlx(samples, sample_rate, preview=preview)

        if self._cohere_model is not None:
            with GPU_LOCK:
                return self._recognize_cohere(samples, sample_rate, preview=preview)

        from thundertalk.core.vad import segment_audio
        segments = segment_audio(samples, sr=sample_rate, max_secs=self.max_clip_seconds)
        if len(segments) == 1:
            return self._recognize_sherpa(segments[0], sample_rate, preview=preview)

        all_text: list[str] = []
        total_ms = 0
        total_dur = 0.0
        truncated = False
        for seg in segments:
            r = self._recognize_sherpa(seg, sample_rate, preview=preview)
            if r.text:
                all_text.append(r.text)
            total_ms += r.inference_ms
            total_dur += r.duration_secs
            truncated |= r.truncated

        merged_text = " ".join(all_text)
        rtf = (total_ms / 1000) / total_dur if total_dur > 0 else 0
        return AsrResult(
            text=merged_text,
            duration_secs=total_dur,
            inference_ms=total_ms,
            truncated=truncated,
            model=self._model_id or "unknown",
            backend=self._active_backend,
            rtf=rtf,
        )

    @serialized_mlx
    def _recognize_moss(self, samples: np.ndarray, sample_rate: int) -> AsrResult:
        """Dictation via MOSS-Transcribe-Diarize: speaker labels and
        timestamps are stripped — the paste target gets plain text."""
        import mlx.core as mx
        from thundertalk.core import diarize
        from thundertalk.core.itn import normalize_numbers
        from thundertalk.core.spoken_symbols import write_symbols

        duration_secs = len(samples) / sample_rate
        print(f"[ASR-MOSS] Starting transcribe ({len(samples)} samples, {duration_secs:.1f}s)...")
        t0 = time.perf_counter()
        x = samples.astype(np.float32)
        if duration_secs <= MOSS_DICTATION_SPAN_S:
            segs = diarize.transcribe(x, max_tokens=diarize.dictation_max_tokens(duration_secs))
        else:
            # One pass over a long take makes MOSS stop early and skip whole
            # sentences (measured: 172 s of English → 8 segments, half the
            # words missing). Dictation decodes it in pieces cut at pauses.
            from thundertalk.core.transcribe import segment_speech
            segs = []
            for a, b in segment_speech(x, sample_rate, target=MOSS_DICTATION_SPAN_S * 0.75,
                                       max_len=MOSS_DICTATION_SPAN_S, keep_all=True):
                piece = x[int(a * sample_rate): int(b * sample_rate)]
                for seg in diarize.transcribe(piece, max_tokens=diarize.dictation_max_tokens(b - a)):
                    seg.start += a
                    seg.end += a
                    segs.append(seg)
        inference_ms = int((time.perf_counter() - t0) * 1000)
        print(f"[ASR-MOSS] Transcribe done in {inference_ms}ms ({len(segs)} segments)")
        mx.clear_cache()
        rtf = (inference_ms / 1000) / duration_secs if duration_secs > 0 else 0

        speakers = {s.speaker for s in segs if s.speaker}
        if self._speaker_labels and len(speakers) >= 2:
            # Multi-speaker utterance with labels enabled: one line per
            # speaker turn. A single speaker keeps plain text — labelling
            # a solo dictation is noise.
            text = "\n".join(
                f"{s.speaker}: {s.text}" if s.speaker else s.text
                for s in diarize.merge_turns(segs)
            )
        else:
            text = diarize.plain_text(segs)
        cleaned = _RX_SOUND_EVENT.sub("", _strip_special_tokens(text)).strip()
        if cleaned != text:
            print(f"[ASR-CLEAN] '{text}' → '{cleaned}'")
            text = cleaned

        if self._itn_enabled and text:
            raw = text
            text = write_symbols(normalize_numbers(text))
            if text != raw:
                print(f"[ASR-ITN] '{raw}' → '{text}'")

        return AsrResult(
            text=text,
            duration_secs=duration_secs,
            inference_ms=inference_ms,
            model=self._model_id or "unknown",
            backend="mlx-moss",
            rtf=rtf,
        )

    @serialized_mlx
    def _recognize_cohere(self, samples: np.ndarray, sample_rate: int,
                          preview: bool = False) -> AsrResult:
        """Cohere Transcribe 2.0: the "clean" transcript (no fillers), language
        detected unless the user chose one it knows. No hotwords: the model has no
        prompt for them."""
        import mlx.core as mx
        from thundertalk.core.itn import normalize_numbers
        from thundertalk.core.spoken_symbols import write_symbols

        mx.set_cache_limit(COHERE_CACHE_BYTES)
        duration_secs = len(samples) / sample_rate
        # Per window of at most COHERE_WINDOW_S, like the Qwen budget: a loop ends in seconds.
        window = min(duration_secs, COHERE_WINDOW_S)
        max_tokens = int(32 + 12 * window) if preview else int(64 + 24 * window)
        code = self._language_code if self._language_code in COHERE_LANGS else "auto"
        print(f"[ASR-Cohere] Starting transcribe ({duration_secs:.1f}s, lang={code})...")
        t0 = time.perf_counter()

        def decode(language: str) -> str:
            try:
                r = self._cohere_model.generate(samples.astype(np.float32), sample_rate=sample_rate,
                                                language=language, transcript_mode="clean",
                                                max_tokens=max_tokens)
            finally:
                mx.clear_cache()
            return (r.text or "").strip()

        text = decode(code)
        if code == "auto" and not preview and foreign_script(text, self._auto_languages):
            forced = next((c for c in reversed(self._auto_languages) if c in COHERE_LANGS), "en")
            again = decode(forced)
            print(f"[ASR-Cohere] Off-language output redone as {forced}: {text[:40]!r} → {again[:40]!r}")
            text = again
        inference_ms = int((time.perf_counter() - t0) * 1000)
        print(f"[ASR-Cohere] Transcribe done in {inference_ms}ms")

        cleaned = _RX_ASCII_AFTER_HAN.sub(lambda m: m.group(1).translate(_FULLWIDTH), _strip_special_tokens(text))
        if cleaned != text:
            print(f"[ASR-CLEAN] '{text}' → '{cleaned}'")
            text = cleaned
        if self._itn_enabled and text:
            raw = text
            text = write_symbols(normalize_numbers(text))
            if text != raw:
                print(f"[ASR-ITN] '{raw}' → '{text}'")
        return AsrResult(text=text, duration_secs=duration_secs, inference_ms=inference_ms,
                         model=self._model_id or "unknown", backend="mlx-cohere",
                         rtf=(inference_ms / 1000) / duration_secs if duration_secs > 0 else 0.0)

    # A sound-alike stretch becomes the hotword when the decoder, shown the hotword, rates that
    # spelling at least this much (log-probability, nats) against what it wrote. Measured on 65
    # names the model was never trained on (2026-11-20): stretches where the name was said reach
    # up to +3 and a quarter of them sit between -1 and 0. Of 418 stretches where it was not
    # said, the closest are -1.4 ("Rabbit", itself a mishearing, for the hotword "Raycast") and
    # -4.2 ("OpenAI" for "OpenMAIC"). At -1: 54.7 -> 69.3 % of the names, nothing else changed.
    HOTWORD_GAIN = -1.0
    # Names read off the screen need this much more (so: at least 0). One of them may be an earlier
    # mishearing still sitting in the text field; wrong spellings of 82 names the model writes
    # correctly replaced none of 176 at 0 and the first one at -1.
    CONTEXT_GAIN = 1.0

    def _check_stretches(self, samples, sample_rate, plain: str, found: list, result, decode) -> str:
        """Decide the sound-alike stretches of ``plain``: score each against its
        hotword (hotword_score: a few tokens per stretch); if that cannot run
        (a take the library splits, an engine without the pieces), decode once
        more with the hotwords as prompt and take only their stretches."""
        from thundertalk.core import hotword_merge as hm
        likely = list(dict.fromkeys(word for _alike, word, _s, _e in found))
        prompted = self._bounded(likely)
        try:
            from mlx_qwen3_asr.chunking import MAX_CHUNK_SECONDS
            # Scoring needs the take in one decode window. It used to stop at 29 s, below the
            # library's 30 s window, so a 30 s take and every ~30 s piece of a long one paid a
            # whole second decode (#15: +0.66 s at 30 s with names on screen).
            if getattr(self, "_hotword_mode", "score") != "score" or len(samples) / sample_rate > MAX_CHUNK_SECONDS:
                raise ValueError("second decode")
            from mlx_qwen3_asr.audio import load_audio_np
            from mlx_qwen3_asr.config import DEFAULT_MODEL_ID
            from mlx_qwen3_asr.tokenizer import _TokenizerHolder

            from thundertalk.core import hotword_score as hs
            own = {w.lower() for w in self._user_hotwords()}
            tried = [hs.Stretch(start, end, word, alike, bar=0.0 if word.lower() in own else self.CONTEXT_GAIN)
                     for alike, word, start, end in found if word in prompted]
            scored = hs.score(self._mlx_model, _TokenizerHolder.get(DEFAULT_MODEL_ID),
                              load_audio_np((samples, sample_rate), sr=16000), plain, tried,
                              prompt=" ".join(prompted), language=self._language,
                              detected=getattr(result, "language", None))
            self._last_stretches = scored                 # eval reads the gains
            return hs.apply(plain, scored, self.HOTWORD_GAIN)
        except Exception as exc:
            if str(exc) != "second decode":
                print(f"[ASR-HOTWORD] Scoring unavailable ({type(exc).__name__}: {exc}); decoding again")
            hinted = _strip_special_tokens(decode(" ".join(prompted), self._language).text.strip())
            if self._is_hotword_hallucination(hinted) or foreign_script(hinted, self._auto_languages):
                return plain
            return hm.merge(plain, hinted, prompted)

    @serialized_mlx
    def _recognize_mlx(self, samples: np.ndarray, sample_rate: int,
                       preview: bool = False) -> AsrResult:
        import mlx.core as mx
        import mlx_qwen3_asr
        from thundertalk.core.itn import normalize_numbers
        from thundertalk.core.spoken_symbols import write_symbols
        # Keep the measured dictation throughput within a job; the shared
        # context restores the 512 MiB on-demand budget and clears on exit.
        mx.set_cache_limit(2048 << 20)

        duration_secs = len(samples) / sample_rate
        # eval experiments (cli_eval --context) put a fixed prompt on the one decode
        context = self._context_override or ""
        # Dictated speech stays well under 12 tokens/s; 32 covers the language
        # tag. Final decodes get twice that, so a repetition loop ends within
        # a second or two instead of running to the old 4096-token limit.
        max_new_tokens = (int(32 + 12 * duration_secs) if preview
                          else min(4096, int(64 + 24 * duration_secs)))

        lang_info = f", lang={self._language}" if self._language else ""
        print(f"[ASR-MLX] Starting transcribe ({len(samples)} samples, {duration_secs:.1f}s{lang_info})...")
        t0 = time.perf_counter()
        def decode(ctx: str, language):
            r = mlx_qwen3_asr.transcribe((samples, sample_rate), model=self._mlx_model, context=ctx,
                                         language=language, max_new_tokens=max_new_tokens)
            mx.eval(r.text) if hasattr(r.text, '__mlx_array__') else None
            return r

        # The user's hotwords never go into the decode that the text comes
        # from: as a prompt they shift the whole transcript, not just the
        # hotword (one hotword changed 21 of 40 real dictations, unrelated
        # sentences included). The final is decoded plain, then once more with
        # the hotwords, and only the hotword stretches of that second decode
        # are taken (hotword_merge). Previews stay plain: one decode per tick.
        hotwords = self._context_override is None and bool(self._checked_words())
        result = decode(context, self._language)
        if self._language is None and not preview and foreign_script(result.text, self._auto_languages):
            # Auto-detect picked a language this user does not speak (measured:
            # English speech → Korean or Thai on Qwen3-0.6B). Ask again with the
            # expected languages named, then force the first of them.
            hint = LANG_HINTS.get(tuple(self._auto_languages), "")
            again = decode((context + " " + hint).strip(), None)
            if foreign_script(again.text, self._auto_languages):
                again = decode(context, _QWEN_LANG.get(self._auto_languages[-1]))
            print(f"[ASR-MLX] Off-language output redone: {result.text[:40]!r} → {again.text[:40]!r}")
            result = again
        text = result.text.strip()
        if hotwords and not preview and text:
            from thundertalk.core import hotword_merge as hm
            words = self._checked_words()
            merged = hm.respell(text, self._user_hotwords())   # the user's spelling; a name on screen may be cased wrongly
            found = hm.stretches(merged, words)      # no sound-alike stretch → nothing more to run
            if found:
                merged = self._check_stretches(samples, sample_rate, merged, found, result, decode)
            if merged != text:
                print(f"[ASR-HOTWORD] '{text}' → '{merged}'")
                text = merged
        inference_ms = int((time.perf_counter() - t0) * 1000)
        print(f"[ASR-MLX] Transcribe done in {inference_ms}ms")

        mx.clear_cache()
        rtf = (inference_ms / 1000) / duration_secs if duration_secs > 0 else 0

        cleaned = _strip_special_tokens(text)
        if cleaned != text:
            print(f"[ASR-CLEAN] '{text}' → '{cleaned}'")
            text = cleaned

        if self._itn_enabled and text:
            raw = text
            text = write_symbols(normalize_numbers(text))
            if text != raw:
                print(f"[ASR-ITN] '{raw}' → '{text}'")

        if text and self._is_hotword_hallucination(text):
            print(f"[ASR] Filtered hotword hallucination: '{text}'")
            text = ""

        return AsrResult(
            text=text,
            duration_secs=duration_secs,
            inference_ms=inference_ms,
            model=self._model_id or "unknown",
            backend="mlx",
            rtf=rtf,
        )

    def _recognize_sherpa(self, samples: np.ndarray, sample_rate: int,
                          preview: bool = False) -> AsrResult:
        duration_secs = len(samples) / sample_rate
        stream = self._recognizer.create_stream()
        budget = self._max_new_tokens
        if self._model_family.startswith("Qwen3-ASR"):
            # Same per-clip budget as the MLX path. The load-time limit (2048)
            # let one looping 20 s span decode for minutes on a busy CPU.
            budget = int(32 + 12 * duration_secs) if preview else int(64 + 24 * duration_secs)
            budget = min(budget, self._max_new_tokens)
            try:
                stream.set_option("max_new_tokens", str(budget))
            except Exception:
                pass                    # older sherpa-onnx: load-time limit only
        stream.accept_waveform(sample_rate, samples)

        t0 = time.perf_counter()
        self._recognizer.decode_stream(stream)
        inference_ms = int((time.perf_counter() - t0) * 1000)

        tokens = list(getattr(stream.result, "tokens", ()) or ())
        if self._model_family == "Fun-ASR-Nano":
            # 512-token export: upper audio rate + scaffold + byte-BPE prompt.
            remaining = 512 - int(np.ceil(17 * duration_secs)) - 64 - len(self._prompt_hotwords().encode())
            budget = min(budget, max(1, remaining))
        truncated = (bool(getattr(stream.result, "truncated", False))
                     or getattr(stream.result, "finish_reason", "") == "length"
                     or len(tokens) >= budget)
        text = stream.result.text.strip()
        rtf = (inference_ms / 1000) / duration_secs if duration_secs > 0 else 0

        cleaned = _strip_special_tokens(text)
        if self._model_family == "Fun-ASR-Nano":
            cleaned = re.sub(r"(?<!\S)/sil(?!\S)", "", cleaned).strip()
        if cleaned != text:
            print(f"[ASR-CLEAN] '{text}' → '{cleaned}'")
            text = cleaned

        if self._itn_enabled and text:
            from thundertalk.core.itn import normalize_numbers
            from thundertalk.core.spoken_symbols import write_symbols
            raw = text
            text = write_symbols(normalize_numbers(text))
            if text != raw:
                print(f"[ASR-ITN] '{raw}' → '{text}'")

        if text and self._is_hotword_hallucination(text):
            print(f"[ASR] Filtered hotword hallucination: '{text}'")
            text = ""

        return AsrResult(
            text=text,
            duration_secs=duration_secs,
            inference_ms=inference_ms,
            model=self._model_id or "unknown",
            backend=self._active_backend,
            rtf=rtf,
            tokens=tokens,
            truncated=truncated,
            no_speech=stream.result.text.strip() == "/sil",
            # Fun-ASR-Nano distributes token times uniformly over the audio;
            # those are estimates, not acoustic alignment timestamps.
            token_timestamps=(list(getattr(stream.result, "timestamps", ()) or ())
                              if self._model_family.startswith("Parakeet-TDT") else []),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find(directory: str, keyword: str, ext: str) -> str:
    kw_lower = keyword.lower()
    for fname in os.listdir(directory):
        if fname.lower().endswith(ext) and kw_lower in fname.lower():
            return os.path.join(directory, fname)
    exact = os.path.join(directory, f"{keyword}{ext}")
    if os.path.isfile(exact):
        return exact
    raise FileNotFoundError(f"No {ext} file matching '{keyword}' in {directory}")
