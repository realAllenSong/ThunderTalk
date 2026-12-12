"""Model registry and download management.

Each model family can have multiple **variants** — different formats
targeting different hardware:
  - MLX fp16    → Apple Silicon (Metal GPU)
  - ONNX int8   → All platforms (CPU)

The UI presents variants grouped by family, with a "Recommended" badge
on the best variant for the detected hardware.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import threading
import time
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


from thundertalk.core.model_metadata import (
    COHERE_LANGUAGES, MOSS_LANGUAGES, PARAKEET_LANGUAGES, QWEN_LANGUAGES, SEAMLESS_LANGUAGES,
)


APPLE_SPEECH_ID = "apple-speech"


@dataclass
class ModelInfo:
    id: str
    family: str          # "Qwen3-ASR", "Qwen3-ASR-1.7B", "SenseVoice"
    name: str            # family display name (shared by variants in the same group)
    variant: str         # "MLX fp16", "ONNX int8", "GGUF Q4", etc.
    backend: str         # "mlx" | "onnx" | "onnx-cuda" — tells asr.py which loader to use
    size_mb: int
    language_count: int
    accuracy_stars: int
    download_url: str
    params: str = ""  # empty when the publisher gives no count
    languages: list[str] = field(default_factory=list)
    speaker_labels: bool = False
    timestamps: bool = False  # native timestamps; Studio span times are always available
    voice_cloning: bool = False
    languages_complete: bool = True
    speed: str = "unmeasured"
    experimental: bool = False
    max_clip_seconds: float = 30.0  # safe decode window, not a recording limit
    max_hotword_bytes: int = 512  # bounds byte-BPE tokens as well as prompt bytes
    notes: str = ""
    hotword_support: bool = False
    platform: str = "all"  # "apple-silicon" | "nvidia" | "all"
    # For hf:// snapshots stored under models/<id>: only fetch files matching
    # these globs (keeps us from pulling duplicate checkpoint formats).
    hf_allow: tuple = ()
    # Size of the unpacked folder of an archive download (measured), for extract progress; 0 = unknown.
    unpacked_mb: int = 0

    @property
    def runs_on_cpu(self) -> bool:
        return not self.backend.startswith("mlx")

    @property
    def built_in(self) -> bool:
        """Ships with macOS: nothing to download."""
        return self.backend == "apple"

    @property
    def supports_chinese(self) -> bool:
        return bool({"zh", "cmn", "cmn_Hant"}.intersection(self.languages))


# ---------------------------------------------------------------------------
# Built-in model registry
# ---------------------------------------------------------------------------

BUILTIN_MODELS: list[ModelInfo] = [
    # ── Qwen3-ASR 0.6B ─────────────────────────────────────────────────
    ModelInfo(
        id="qwen3-asr-06b-mlx",
        params="0.6B",
        languages=list(QWEN_LANGUAGES),
        speed="qwen_mlx",
        family="Qwen3-ASR",
        name="Qwen3-ASR-0.6B",
        variant="MLX fp16",
        backend="mlx",
        size_mb=1881,
        language_count=30,
        accuracy_stars=5,
        download_url="hf://Qwen/Qwen3-ASR-0.6B",
        hotword_support=True,
        platform="apple-silicon",
        notes="Metal GPU · ~11x real time on M3 Max",
    ),
    ModelInfo(
        id="qwen3-asr-06b-int8",
        unpacked_mb=1000,
        max_clip_seconds=20.0, max_hotword_bytes=64,
        params="0.6B",
        languages=list(QWEN_LANGUAGES),
        speed="qwen_cpu",
        family="Qwen3-ASR",
        name="Qwen3-ASR-0.6B",
        variant="ONNX int8",
        backend="onnx",
        size_mb=879,
        language_count=30,
        accuracy_stars=5,
        download_url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2",
        hotword_support=True,
        platform="all",
        notes="CPU · ~12x real time on M3 Max · Works on all platforms",
    ),
    # ── Qwen3-ASR 1.7B ─────────────────────────────────────────────────
    ModelInfo(
        id="qwen3-asr-17b-mlx",
        params="1.7B",
        languages=list(QWEN_LANGUAGES),
        speed="unmeasured",
        family="Qwen3-ASR-1.7B",
        name="Qwen3-ASR-1.7B",
        variant="MLX fp16",
        backend="mlx",
        size_mb=4703,
        language_count=30,
        accuracy_stars=5,
        download_url="hf://Qwen/Qwen3-ASR-1.7B",
        hotword_support=True,
        platform="apple-silicon",
        notes="Metal GPU · Higher accuracy · Needs 4 GB+ RAM",
    ),
    # ── NVIDIA Parakeet-TDT 0.6B v3 (multilingual) ─────────────────────
    ModelInfo(
        id="parakeet-tdt-06b-v3-int8",
        unpacked_mb=671,
        params="0.6B",
        languages=list(PARAKEET_LANGUAGES),
        speed="unmeasured",
        timestamps=True,
        family="Parakeet-TDT-v3",
        name="Parakeet-TDT 0.6B v3",
        variant="ONNX int8",
        backend="onnx",
        size_mb=487,
        language_count=25,
        accuracy_stars=5,
        download_url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
        hotword_support=False,
        platform="all",
        notes="CPU · 25 European languages · Punctuation + casing built in",
    ),
    # ── NVIDIA Parakeet-TDT 0.6B v2 (English) ──────────────────────────
    ModelInfo(
        id="parakeet-tdt-06b-v2-int8",
        params="0.6B",
        languages=list(("en",)),
        speed="parakeet",
        timestamps=True,
        family="Parakeet-TDT-v2",
        name="Parakeet-TDT 0.6B v2",
        variant="ONNX int8",
        backend="onnx",
        size_mb=482,
        language_count=1,
        accuracy_stars=5,
        download_url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
        hotword_support=False,
        platform="all",
        notes="CPU · English only · ~50x real time on M3 Max · Punctuation + casing",
    ),
    # ── SenseVoice-Small ────────────────────────────────────────────────
    ModelInfo(
        id="sensevoice-small-int8",
        params="234M",
        languages=list(("zh", "en", "ja", "ko", "yue")),
        speed="fast",
        family="SenseVoice",
        name="SenseVoice-Small",
        variant="ONNX int8",
        backend="onnx",
        size_mb=163,
        language_count=5,
        accuracy_stars=3,
        download_url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2",
        platform="all",
        notes="CPU · Lightweight · Fast on all platforms",
    ),
    # ── MOSS-Transcribe-Diarize (Studio: multi-speaker transcription) ─────
    ModelInfo(
        id="moss-transcribe-diarize-mlx",
        max_clip_seconds=5400.0,
        params="0.9B",
        languages=list(MOSS_LANGUAGES),
        speed="unmeasured",
        speaker_labels=True,
        timestamps=True,
        languages_complete=False,
        family="MOSS-Transcribe-Diarize",
        name="MOSS-Transcribe-Diarize 0.9B",
        variant="MLX bf16",
        backend="mlx-moss",
        size_mb=1833,
        language_count=50,
        accuracy_stars=5,
        download_url="hf://OpenMOSS-Team/MOSS-Transcribe-Diarize",
        hotword_support=False,
        platform="apple-silicon",
        notes="Multi-speaker ASR · Diarization + timestamps in Studio · Metal GPU",
    ),
    ModelInfo(
        max_clip_seconds=20.0, max_hotword_bytes=64,
        id="funasr-nano-int8", unpacked_mb=1019, family="Fun-ASR-Nano", name="Fun-ASR-Nano-2512",
        variant="ONNX int8", backend="onnx", size_mb=842,
        params="0.8B", languages=['zh', 'en', 'ja'], language_count=3,
        accuracy_stars=0, hotword_support=True,
        download_url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-funasr-nano-int8-2025-12-30.tar.bz2",
    ),
    # ── Cohere Transcribe 2.0 (English-first; Apache-2.0) ───────────────
    ModelInfo(
        id="cohere-transcribe-2-8bit-mlx",
        params="2B",
        languages=list(COHERE_LANGUAGES),
        speed="cohere_mlx",
        family="Cohere-Transcribe-2",
        name="Cohere Transcribe 2.0",
        variant="MLX 8-bit",
        backend="mlx-cohere",
        size_mb=2572,
        language_count=len(COHERE_LANGUAGES),
        accuracy_stars=0,
        download_url="hf://mlx-community/cohere-transcribe-2.0-8bit",
        hotword_support=False,
        platform="apple-silicon",
        max_clip_seconds=35.0,
        notes="English-first · Metal GPU · no hotwords",
    ),
    ModelInfo(
        id="cohere-transcribe-2-nano-8bit-mlx",
        params="0.46B",
        languages=list(COHERE_LANGUAGES),
        speed="cohere_nano_mlx",
        family="Cohere-Transcribe-2",
        name="Cohere Transcribe 2.0 Nano",
        variant="MLX 8-bit",
        backend="mlx-cohere",
        size_mb=567,
        language_count=len(COHERE_LANGUAGES),
        accuracy_stars=0,
        download_url="hf://mlx-community/cohere-transcribe-2.0-nano-8bit",
        hotword_support=False,
        platform="apple-silicon",
        max_clip_seconds=35.0,
        notes="Small and fast · English about as accurate as ThunderTalk ASR · weaker on Chinese and names · no hotwords",
    ),
    # ── Apple Speech (macOS built in, on-device only) ───────────────────
    # Languages are whatever this Mac has installed for on-device dictation
    # (filled in by refresh_system_models()); zh/en until then.
    ModelInfo(
        id=APPLE_SPEECH_ID, family="Apple-Speech", name="Apple", variant="Built in",
        backend="apple", size_mb=0, languages=["zh", "en"], language_count=2, languages_complete=False,
        accuracy_stars=0, download_url="",
        speed="apple", timestamps=True, hotword_support=True, platform="macos",
        notes="macOS Speech framework, on device",
        max_clip_seconds=60.0,
    ),
    # ── SeamlessM4T v2 (translation) ────────────────────────────────────
    ModelInfo(
        id="seamless-m4t-v2-large",
        params="2.3B",
        languages=list(SEAMLESS_LANGUAGES),
        speed="unmeasured",
        family="SeamlessM4T-v2",
        name="SeamlessM4T v2 Large",
        variant="PyTorch fp16",
        backend="seamless-torch",
        size_mb=9258,
        language_count=len(SEAMLESS_LANGUAGES),
        accuracy_stars=5,
        download_url="hf://facebook/seamless-m4t-v2-large",
        hotword_support=False,
        platform="all",
        notes="Direct speech→translated-text. Required for Translation feature.",
        # The repo also holds ~20 GB of fairseq .pt checkpoints that the
        # transformers loader never reads; without this filter the download
        # was 29.9 GB instead of 9.3 GB.
        hf_allow=("*.json", "*.safetensors", "*.txt", "*.model"),
    ),
]


# ---------------------------------------------------------------------------
# Grouping & recommendation
# ---------------------------------------------------------------------------

def find(model_id: str) -> Optional[ModelInfo]:
    """Catalog entry for a local model id or a cloud ``<provider>:<model>`` id."""
    info = next((m for m in BUILTIN_MODELS if m.id == model_id), None)
    if info is None and model_id and ":" in model_id:
        from thundertalk.core import cloud
        info = cloud.model_info(model_id)
    return info


def is_cloud(model_id: str) -> bool:
    from thundertalk.core import cloud
    return cloud.is_cloud_id(model_id)


def refresh_system_models() -> None:
    """Fill in what only this Mac can say about the built-in recognizer."""
    from thundertalk.core import apple_speech
    info = next(m for m in BUILTIN_MODELS if m.id == APPLE_SPEECH_ID)
    try:
        info.languages = apple_speech.on_device_languages() if apple_speech.available() else []
    except Exception as exc:              # a broken Speech binding must not break the Models page
        print(f"[Models] Apple Speech languages unavailable: {exc}")
        info.languages = []
    info.language_count = len(info.languages)
    info.languages_complete = True


def get_families() -> OrderedDict[str, list[ModelInfo]]:
    """Group BUILTIN_MODELS by family, preserving insertion order."""
    groups: OrderedDict[str, list[ModelInfo]] = OrderedDict()
    for m in BUILTIN_MODELS:
        groups.setdefault(m.family, []).append(m)
    return groups


def _detect_platform() -> str:
    """Return current platform tag: 'apple-silicon', 'nvidia', or 'all'."""
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "apple-silicon"
    if platform.system() in ("Linux", "Windows"):
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=3,
            )
            if r.returncode == 0 and r.stdout.strip():
                return "nvidia"
        except (FileNotFoundError, Exception):
            pass
    return "all"


_CURRENT_PLATFORM = _detect_platform()


def is_variant_compatible(info: ModelInfo) -> bool:
    """Can this variant run on the current hardware?"""
    if info.platform == "all":
        return True
    if info.platform == "macos":
        return platform.system() == "Darwin"
    if info.platform == "apple-silicon" and _CURRENT_PLATFORM == "apple-silicon":
        return True
    if info.platform == "nvidia" and _CURRENT_PLATFORM == "nvidia":
        return True
    return False


_PLATFORM_BACKEND_PRIORITY = {
    # ONNX int8 matches MLX accuracy here, is faster, needs no GPU and is
    # half the download, so it is recommended first even on Apple Silicon.
    "apple-silicon": ["onnx", "mlx", "onnx-cuda"],
    "nvidia": ["onnx-cuda", "onnx", "mlx"],
    "all": ["onnx", "onnx-cuda", "mlx"],
}


def tuned_fits(hw: "HardwareInfo") -> bool:
    """The tuned 8-bit MLX model is recommended on Apple Silicon with 16 GB
    or more; it peaks around 4 GB while decoding (8 GB Macs get ONNX int8)."""
    return hw.platform_tag == "apple-silicon" and (hw.memory_gb or 16) >= 16


def get_recommended_id(family: str) -> Optional[str]:
    """Return the recommended model id for a family on current hardware."""
    if family == "Qwen3-ASR" and tuned_fits(detect_hardware()):
        # ThunderTalk's tuned 8-bit build: fewer errors than every other
        # Qwen3 variant and the fastest (standard eval 2026-11-18: 7.97 %,
        # RTF 0.067 vs ONNX int8 10.1 %, 0.155).
        return TUNED_QWEN_ID
    families = get_families()
    variants = families.get(family)
    if not variants:
        return None

    priority = _PLATFORM_BACKEND_PRIORITY.get(_CURRENT_PLATFORM, ["onnx"])
    for be in priority:
        for v in variants:
            if v.backend == be and is_variant_compatible(v) and v.download_url:
                return v.id
    # Fallback: first compatible variant with a download URL
    for v in variants:
        if is_variant_compatible(v) and v.download_url:
            return v.id
    return None


# ---------------------------------------------------------------------------
# Download & path management
# ---------------------------------------------------------------------------

def get_models_dir() -> Path:
    base = Path.home() / ".thundertalk" / "models"
    base.mkdir(parents=True, exist_ok=True)
    return base


TUNED_QWEN_ID = "qwen3-asr-06b-tuned-mlx"
# Backends whose weights are downloaded into, and loaded from, the shared HuggingFace cache.
HF_CACHE_BACKENDS = ("mlx", "mlx-cohere")
TUNED_QWEN_URL = "hf://Oulasong/ThunderTalk-ASR-0.6B"     # ThunderTalk Model License (not Apache)


def _local_mlx_dir(model_id: str) -> Optional[Path]:
    """A complete MLX model folder under ~/.thundertalk/models, if present."""
    d = Path.home() / ".thundertalk" / "models" / model_id
    return d if (d / "model.safetensors").is_file() and (d / "config.json").is_file() else None


# ThunderTalk's fine-tune of Qwen3-ASR-0.6B (model card at
# huggingface.co/Oulasong/ThunderTalk-ASR-0.6B).
_base = next(m for m in BUILTIN_MODELS if m.id == "qwen3-asr-06b-mlx")
from dataclasses import replace as _replace  # noqa: E402
BUILTIN_MODELS.insert(BUILTIN_MODELS.index(_base) + 1, _replace(
    _base, id=TUNED_QWEN_ID, name="ThunderTalk ASR 0.6B", variant="MLX 8-bit · tuned Qwen3-ASR-0.6B", speed="qwen_mlx_tuned",
    download_url=TUNED_QWEN_URL, size_mb=1176,
    notes="Fine-tuned for Chinese, English and mixed dictation · 8-bit · ~22x real time on M3 Max (short clips, end to end)"))


def is_downloaded(model_id: str) -> bool:
    """Ready to load. For a cloud model: its provider has a key (and URL)."""
    if model_id and ":" in model_id:
        from thundertalk.core import cloud
        pid, _model = cloud.split_id(model_id)
        if pid:
            return cloud.is_configured(pid)
    info = next((m for m in BUILTIN_MODELS if m.id == model_id), None)
    if info and info.built_in:
        # "Downloaded" = macOS has at least one on-device dictation language.
        from thundertalk.core import apple_speech
        try:
            return apple_speech.available() and bool(apple_speech.on_device_locales())
        except Exception:
            return False
    if info and info.backend in HF_CACHE_BACKENDS:
        # MLX weights live in the shared HuggingFace cache (that is where
        # mlx-qwen3-asr resolves them). This used to return True
        # unconditionally, so a fresh install showed "Activate" and the
        # multi-GB download happened invisibly inside load_model().
        if _local_mlx_dir(model_id) is not None:
            return True
        return bool(info.download_url) and _hf_cache_has(info.download_url[len("hf://"):])
    if info and info.backend == "mlx-moss":
        d = get_models_dir() / model_id
        if d.is_dir() and local_snapshot_complete(d, model_id):
            return True
        # Already fetched into the HuggingFace cache (e.g. by a Studio run)
        return _hf_cache_has(info.download_url[len("hf://"):])
    d = get_models_dir() / model_id
    if not d.is_dir() and not (info and _is_archive(info) and _restore_moved_aside(d)):
        return False                                  # (a copy a force-quit left moved aside comes back)
    if info and (info.download_url or "").startswith("hf://") and not local_snapshot_complete(d, model_id):
        return False                                  # a cancelled snapshot keeps its finished shards
    # SeamlessM4T (and other HF snapshot models) use .safetensors weights.
    # ASR models (sherpa-onnx) use .onnx; some llama-cpp-style models use .gguf.
    return any(
        f.suffix in (".onnx", ".gguf", ".safetensors")
        for f in d.iterdir() if f.is_file()
    )


def _is_archive(info: ModelInfo) -> bool:
    return ".tar.bz2" in (info.download_url or "") or ".tar.gz" in (info.download_url or "")


def get_model_path(model_id: str) -> Optional[str]:
    if is_cloud(model_id):
        return model_id               # asr.py's cloud loader takes the id itself
    info = next((m for m in BUILTIN_MODELS if m.id == model_id), None)
    if info and info.built_in:
        return "apple://speech"
    if info and info.backend in HF_CACHE_BACKENDS:
        local = _local_mlx_dir(model_id)
        return str(local) if local else info.download_url  # "hf://Qwen/Qwen3-ASR-0.6B" — resolved by asr.py
    if info and info.backend == "mlx-moss":
        d = get_models_dir() / model_id
        if d.is_dir():
            return str(d)
        return info.download_url  # HF cache copy — resolved by diarize.load_model
    d = get_models_dir() / model_id
    if d.is_dir():
        return str(d)
    return None


class DownloadCancelled(Exception):
    """Raised inside a download when the user pressed Cancel."""


# The revision (a tag on the Hub) of ThunderTalk's own models that this app
# version was measured with. Without a pin the app followed ``main``: a new
# upload reached every user as an unannounced download inside the next model
# load, with dictation unavailable until it finished. Now a launch loads what
# is on disk and never waits for the network; a newer pinned revision is
# fetched in the background and swapped in when it is complete (app.py).
# A full commit hash pins a repo we don't tag ourselves.
HF_REVISIONS: dict[str, str] = {
    "Oulasong/ThunderTalk-ASR-0.6B": "v3",
    "mlx-community/cohere-transcribe-2.0-8bit": "062c60e1cbad7fdb2591235b569fb8ba6b709f8b",
    "mlx-community/cohere-transcribe-2.0-nano-8bit": "a672c2ff33b580749bd81473b4526a1a0b021e9f",
}
_COMMIT = re.compile(r"[0-9a-f]{40}")


def _hf_repo_dir(repo_id: str) -> Path:
    try:
        from huggingface_hub import constants
        return Path(constants.HF_HUB_CACHE) / ("models--" + repo_id.replace("/", "--"))
    except Exception:
        return Path.home() / ".cache" / "huggingface" / "hub" / ("models--" + repo_id.replace("/", "--"))


# ── "downloaded" means complete ─────────────────────────────────────────
# A Hugging Face download that was cancelled keeps its finished files so the next
# one resumes, and a model of several shards could look present once one shard
# had arrived. A snapshot now counts only when the files its loader needs are there
# and nothing we download is missing, dangling or empty (the strict check). After a
# download whose result passes that check, _hf_snapshot() records the files it holds
# (``complete-<commit>.json`` in the cache repo, ``complete.json`` in a local folder)
# so a file lost later is noticed. No other mark exists: an interrupted download can't
# leave anything that hides a model which is really there.

_MARKS = ".thundertalk-download"
_SHARD = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.safetensors$")

# What each loader opens (any one name of a tuple will do). Checked by the strict check
# and by a recorded download alike: config and weights alone looked complete to
# startup, and then the tokenizer failed to load.
_REQUIRED: dict[str, tuple[tuple[str, ...], ...]] = {
    # mlx_qwen3_asr: config, weights, a byte-level BPE (vocab + merges) and its special tokens
    "mlx": (("config.json",), ("*.safetensors",), ("vocab.json",), ("merges.txt",), ("tokenizer_config.json",)),
    # MOSS: AutoTokenizer + WhisperFeatureExtractor
    "mlx-moss": (("config.json",), ("*.safetensors",), ("tokenizer.json", "vocab.json"),
                 ("tokenizer_config.json",), ("preprocessor_config.json",)),
    # mlx_audio cohere_asr_v2: config, weights and the tokenizer its post-load hook reads
    "mlx-cohere": (("config.json",), ("*.safetensors",), ("tokenizer.json",)),
    # SeamlessM4T: AutoProcessor (sentencepiece tokenizer + feature extractor) and the model,
    # whose generate() reads the target-language map (text_decoder_lang_to_code_id) from
    # generation_config.json: without it every translation fails.
    "seamless-torch": (("config.json",), ("generation_config.json",), ("*.safetensors",),
                       ("sentencepiece.bpe.model", "tokenizer.json"), ("tokenizer_config.json",),
                       ("preprocessor_config.json",)),
}
_BASE_REQUIRED = (("config.json",), ("*.safetensors",))     # any other repo loaded as a model


def _needs(repo_id: str) -> tuple[Optional[list], tuple]:
    """What we download of ``repo_id`` (allow patterns, None = everything) and what its
    loader needs, from the catalog; voice-engine repos name their own files."""
    info = next((m for m in BUILTIN_MODELS if m.download_url == "hf://" + repo_id), None)
    if info is None:
        return list(_MLX_ALLOW), ()
    allow = list(info.hf_allow) or (list(_MLX_ALLOW) if info.backend in HF_CACHE_BACKENDS else None)
    return allow, _REQUIRED.get(info.backend, _BASE_REQUIRED)


def _matches(name: str, patterns) -> bool:
    from fnmatch import fnmatch
    return any(fnmatch(name, p) for p in patterns)


def _counts(name: str, allow, ignore, required) -> bool:
    """Is ``name`` a file the completeness check looks at? What a loader needs always is;
    otherwise only what our download fetches (``allow``, minus ``ignore``)."""
    if _matches(name, [p for group in required for p in group]):
        return True
    return not ((allow is not None and not _matches(name, allow)) or (ignore and _matches(name, ignore)))


def _checked_files(root: Path, allow, ignore, required, skip: tuple) -> list[Path]:
    files = []
    for f in root.rglob("*"):
        rel = f.relative_to(root)
        if rel.parts and rel.parts[0] in skip:
            continue
        if (f.is_symlink() or f.is_file()) and _counts(rel.as_posix(), allow, ignore, required):
            files.append(rel)
    return files


def _strict_complete(root: Path, allow=None, ignore=None, required=(), skip: tuple = ()) -> bool:
    """Every file we download for ``allow`` (all when None, minus ``ignore``) that the
    snapshot holds is really there: no dangling link, no empty file, every shard a
    ``*.safetensors.index.json`` names, every shard of a numbered set; and each group
    in ``required`` has a file. Files we never download (a README another tool left,
    dangling or not) are not looked at."""
    files = _checked_files(root, allow, ignore, required, skip)
    if not files:
        return False
    for rel in files:
        try:
            if (root / rel).stat().st_size == 0:     # follows the link: dangling raises
                return False
        except OSError:
            return False
    names = {rel.as_posix() for rel in files}
    for group in required:
        if not any(_matches(n, group) for n in names):
            return False
    for rel in files:
        if rel.name.endswith(".safetensors.index.json"):
            try:
                shards = set(json.loads((root / rel).read_text(encoding="utf-8")).get("weight_map", {}).values())
            except (OSError, ValueError, AttributeError):
                return False
            folder = rel.parent.as_posix()
            if any((f"{folder}/{s}" if folder != "." else s) not in names for s in shards):
                return False
    sets: dict[tuple, set[int]] = {}
    for rel in files:
        m = _SHARD.match(rel.name)
        if m:
            sets.setdefault((rel.parent.as_posix(), m.group(1), int(m.group(3))), set()).add(int(m.group(2)))
    for (_folder, _prefix, total), present in sets.items():
        # Most repos count shards from 1 ("-00001-of-00002"), a few from 0 ("-00000-of-00001").
        if present != set(range(1, total + 1)) and present != set(range(total)):
            return False
    return True


def _finished(base: Path, snap: Path, local: bool, allow=None, ignore=None, required=()) -> bool:
    """Has ``snap`` (a cache snapshot of the repo at ``base``, or the local folder
    ``base`` itself) been downloaded completely?"""
    skip = (".cache", _MARKS) if local else ()
    record = base / _MARKS / ("complete.json" if local else f"complete-{snap.name}.json")
    if record.is_file():
        try:
            files = json.loads(record.read_text(encoding="utf-8"))["files"]
        except (OSError, ValueError, KeyError, TypeError):
            files = None
        if files is not None:
            # Only what the strict check looks at: a record written before that rule may name a
            # README another tool left, and a dangling one must not make the snapshot look missing.
            files = [n for n in files if _counts(n, allow, ignore, required)]
            for name in files:
                try:
                    if (snap / name).stat().st_size == 0:
                        return False
                except OSError:
                    return False                     # recorded, then lost
            return all(any(_matches(n, g) for n in files) for g in required) \
                or _strict_complete(snap, allow, ignore, required, skip)
    # No record (an older version, a crash before it was written): look at the files.
    return _strict_complete(snap, allow, ignore, required, skip)


def _record_files(root: Path, allow, ignore, required, skip: tuple) -> list[str]:
    """What a completion record lists: exactly the files the strict check looks at."""
    return sorted(rel.as_posix() for rel in _checked_files(root, allow, ignore, required, skip))


def _begin_download(base: Path, local: bool) -> None:
    """A local folder is being filled again: its old record no longer describes it."""
    if local:
        (base / _MARKS / "complete.json").unlink(missing_ok=True)


class DownloadIncomplete(RuntimeError):
    """snapshot_download returned, but what is on disk isn't the whole model (e.g. the Hub
    was unreachable and it handed back the partial local copy)."""


def _finish_download(base: Path, snap: Optional[Path], local: bool, allow, ignore, required) -> None:
    """Record the files of a snapshot that passed the strict check; refuse one that didn't."""
    skip = (".cache", _MARKS) if local else ()
    if snap is None or not snap.is_dir():
        return                                        # nothing to record: the strict check decides
    if not _strict_complete(snap, allow, ignore, required, skip):
        from thundertalk.core.i18n import t
        raise DownloadIncomplete(t("models.download_incomplete"))
    marks = base / _MARKS
    try:
        marks.mkdir(parents=True, exist_ok=True)
        name = "complete.json" if local else f"complete-{snap.name}.json"
        tmp = marks / (name + ".tmp")
        tmp.write_text(json.dumps({"files": _record_files(snap, allow, ignore, required, skip)}))
        os.replace(tmp, marks / name)
    except OSError:
        pass                                          # unwritable: the strict check decides on each look


def _forget_marks(repo: Path, commits) -> None:
    for c in commits:
        (repo / _MARKS / f"complete-{c}.json").unlink(missing_ok=True)


_LOCAL_IGNORE = ["*.bin", "*.h5", "*.msgpack", "*.ot", "*.gguf"]   # what download_model skips without hf_allow


def _local_needs(model_id: str) -> tuple:
    info = find(model_id)
    if info is None:
        return None, None, ()
    allow = list(info.hf_allow) or None
    return allow, (None if allow else _LOCAL_IGNORE), _REQUIRED.get(info.backend, _BASE_REQUIRED)


def local_snapshot_complete(folder: Path, model_id: Optional[str] = None) -> bool:
    """A model folder filled by snapshot_download(local_dir=...) is complete."""
    allow, ignore, required = _local_needs(model_id or folder.name)
    return folder.is_dir() and _finished(folder, folder, True, allow, ignore, required)


def _snapshot_finished(snap: Path, required=None) -> bool:
    if not snap.is_dir():
        return False
    repo = snap.parent.parent
    repo_id = repo.name[len("models--"):].replace("--", "/") if repo.name.startswith("models--") else ""
    allow, needed = _needs(repo_id)
    return _finished(repo, snap, False, allow, None, needed if required is None else required)


def _snapshot_complete(snap: Path) -> bool:
    """A cached snapshot that loads as a model: complete, with config and weights."""
    repo = snap.parent.parent
    repo_id = repo.name[len("models--"):].replace("--", "/") if repo.name.startswith("models--") else ""
    _allow, needed = _needs(repo_id)
    return _snapshot_finished(snap, needed or _BASE_REQUIRED)


def _hf_cache_has(repo_id: str) -> bool:
    """True when a complete snapshot of ``repo_id`` (one its loader can open) is in the HF cache."""
    root = _hf_repo_dir(repo_id) / "snapshots"
    return root.is_dir() and any(_snapshot_complete(snap) for snap in root.iterdir())


def has_files(model_id: str) -> bool:
    """Anything of ``model_id`` on disk, complete or a partial download (so it can be deleted)."""
    info = find(model_id)
    if info is None or info.built_in or is_cloud(model_id):
        return False
    folder, repo = _storage(info)
    if folder is not None and (folder.is_symlink() or any(folder.iterdir())):
        return True
    return bool(repo) and _hf_repo_dir(repo).is_dir()


def _file_bytes(f: Path) -> int:
    """Bytes ``f`` holds on disk: a link into the shared store counts its target, a dangling one 0."""
    try:
        return f.stat().st_size if f.is_symlink() else f.lstat().st_size
    except OSError:
        return 0


def partial_download_bytes(model_id: str) -> int:
    """Bytes a cancelled download of ``model_id`` kept that its next download continues from
    (0 when it is complete, nothing is there, or the next one starts over).

    Only Hugging Face downloads resume: an MLX model from its repo's blobs in the HF cache
    (finished files and ``*.incomplete`` ones), the others from their folder under
    ~/.thundertalk/models (finished files and ``.cache/huggingface/download/*.incomplete``).
    An archive download deletes its partial file on cancel, so it never resumes."""
    info = find(model_id)
    url = (info.download_url or "") if info else ""
    if info is None or info.built_in or not url.startswith("hf://") or is_downloaded(model_id):
        return 0
    if info.backend in HF_CACHE_BACKENDS:
        blobs = _hf_repo_dir(url[len("hf://"):]) / "blobs"
        files = [f for f in blobs.iterdir() if f.is_file() or f.is_symlink()] if blobs.is_dir() else []
    else:
        folder = get_models_dir() / model_id
        files = [f for f in folder.rglob("*") if (f.is_file() or f.is_symlink())
                 and _MARKS not in f.relative_to(folder).parts] if folder.is_dir() else []
    return sum(_file_bytes(f) for f in files)


def hf_pinned_snapshot(repo_id: str) -> Optional[Path]:
    """The complete cached snapshot of the revision this app pins for ``repo_id``, if it is there."""
    revision = HF_REVISIONS.get(repo_id)
    if not revision:
        return None
    repo = _hf_repo_dir(repo_id)
    try:
        commit = revision if _COMMIT.fullmatch(revision) else (repo / "refs" / revision).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    snap = repo / "snapshots" / commit
    return snap if commit and _snapshot_complete(snap) else None


def hf_local_snapshot(repo_id: str) -> Optional[Path]:
    """What to load without asking the network: the pinned revision when it is
    cached, otherwise the newest complete snapshot (an older build of the
    model still dictates while the pinned one downloads)."""
    pinned = hf_pinned_snapshot(repo_id)
    if pinned:
        return pinned
    root = _hf_repo_dir(repo_id) / "snapshots"
    snaps = [d for d in root.iterdir() if d.is_dir() and _snapshot_complete(d)] if root.is_dir() else []
    return max(snaps, key=lambda d: d.stat().st_mtime) if snaps else None


def hf_update_pending(repo_id: str) -> bool:
    """A model that is downloaded, but not in the revision this app pins."""
    return bool(HF_REVISIONS.get(repo_id)) and _hf_cache_has(repo_id) and hf_pinned_snapshot(repo_id) is None


def hf_update(repo_id: str, progress_cb=None, cancel: "threading.Event | None" = None) -> bool:
    """Fetch the pinned revision of a downloaded model. True when it arrived
    (the caller reloads). Older snapshots are removed once the new one is
    complete, so an update does not leave a second copy of the weights behind."""
    if not hf_update_pending(repo_id):
        return False
    ids = ids_for_source("hf://" + repo_id)
    with ExitStack() as stack:
        # delete_model() holds this lock from its check to its last unlink: re-check here,
        # so an updater that saw the old revision before a delete won it can't download the
        # model again afterwards. Once marked busy, a delete is refused until this returns.
        with _BUSY_LOCK:
            if ids & _DELETING or not hf_update_pending(repo_id):
                return False
            stack.enter_context(busy(ids, "updating"))
        _hf_snapshot(repo_id, None, _MLX_ALLOW, None, progress_cb, cancel, revision=HF_REVISIONS[repo_id])
        snap = hf_pinned_snapshot(repo_id)
        if snap is None:
            return False
        _prune_snapshots(repo_id, snap)
        return True


def sweep_leaked_weights(repo_id: str) -> int:
    """Free shared-store weights of ``repo_id`` that no snapshot links to any more.

    1.23.0's updater removed the repo's link to the old weights but not the
    weights themselves (see _prune_snapshots), so a Mac that updated with it
    keeps an orphaned 1.2 GB copy. Only entries whose manifest names nothing
    but this repo are touched, and huggingface_hub re-checks each one before
    deleting. Returns the bytes freed."""
    freed = 0
    try:
        from huggingface_hub.utils import _shared_blobs
        repo = _hf_repo_dir(repo_id)
        for entry in _shared_blobs.unreferenced_shared_blobs(repo.parent):
            if _only_refs_of(entry, repo.name):
                freed += _shared_blobs.sweep_shared_blob(entry, cache_dir=repo.parent)
    except Exception:
        pass
    return freed


def _delete_revisions_within(repo: Path, hashes: list[str]) -> bool:
    """Run the hub's cache API on ``hashes`` of ``repo`` only. ``delete_revisions``
    looks commit hashes up across the whole cache, so a fork or mirror holding the
    same commit would go too: the plan runs only when every path in it lies inside
    ``repo``. False when it didn't run (the caller's manual pass does the work)."""
    if not hashes:
        return False
    try:
        from huggingface_hub import scan_cache_dir
        strategy = scan_cache_dir(repo.parent).delete_revisions(*hashes)
        # The scan resolves the cache folder once and lists every path under it as is.
        # Compare those listed paths, not their symlink targets: a repo blob is often a
        # link into the shared Xet store, and resolving it made a valid plan look foreign.
        root = Path(os.path.abspath(Path(repo.parent).resolve() / repo.name))
        paths = [Path(os.path.abspath(p)) for p in (*strategy.repos, *strategy.snapshots, *strategy.refs,
                                                    *strategy.blobs, *getattr(strategy, "files", ()))]
        if not all(p == root or root in p.parents for p in paths):
            return False
        strategy.execute()
        return True
    except Exception:
        return False


def _drop_dangling_refs(repo: Path) -> None:
    """Remove refs that name a snapshot no longer there: huggingface_hub's cache
    scanner rejects the whole repo when one ref points at a missing commit."""
    refs = repo / "refs"
    if not refs.is_dir():
        return
    for ref in [f for f in refs.rglob("*") if f.is_file()]:
        try:
            commit = ref.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            continue
        if not (repo / "snapshots" / commit).is_dir():
            ref.unlink(missing_ok=True)


def _prune_snapshots(repo_id: str, keep: Path) -> None:
    """Remove every snapshot of ``repo_id`` but ``keep``, and the weights only they used.

    huggingface_hub 2.x keeps Xet downloads once per cache in a shared store
    (``<cache>/blobs/<xx>/<hash>``) and makes the repo's own ``blobs/<etag>`` a
    symlink into it. Unlinking only the repo blob, as this did before 1.23.1,
    left the old 1.2 GB of weights in the store after every model update. The
    hub's own cache API removes revisions together with their shared blobs; the
    manual pass below catches what it skips (e.g. a snapshot it can't parse)
    and sweeps the store entries those blobs pointed to."""
    import shutil
    repo = _hf_repo_dir(repo_id)
    keep = keep.resolve()
    old = [d for d in (repo / "snapshots").iterdir() if d.is_dir() and d.resolve() != keep] \
        if (repo / "snapshots").is_dir() else []
    if not old:
        return
    _delete_revisions_within(repo, [d.name for d in old])    # the manual pass below still runs
    kept = {f.resolve() for f in keep.rglob("*") if f.is_symlink() or f.is_file()}
    for snap in old:
        shutil.rmtree(snap, ignore_errors=True)
    _forget_marks(repo, [d.name for d in old])
    _drop_dangling_refs(repo)
    store_entries = []
    blobs = repo / "blobs"
    if blobs.is_dir():
        for blob in blobs.iterdir():
            target = blob.resolve()
            if (blob.is_file() or blob.is_symlink()) and target not in kept:
                if blob.is_symlink() and target != blob:
                    store_entries.append(target)
                try:
                    blob.unlink()
                except OSError:
                    pass
    if store_entries:
        try:
            from huggingface_hub.utils import _shared_blobs
            for entry in store_entries:
                _shared_blobs.sweep_shared_blob(entry, cache_dir=repo.parent)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Deleting a downloaded model
# ---------------------------------------------------------------------------

class ModelInUse(Exception):
    """delete_model() refused: the app is using this model (or its files) right now."""


_BUSY: dict[str, dict[str, int]] = {}      # model id -> {"loading" | "updating": count}
_DELETING: set[str] = set()               # model ids delete_model() is removing right now
_BUSY_LOCK = threading.RLock()     # delete_model holds it: no load or update can start mid-delete


def ids_for_source(source) -> set[str]:
    """Catalog ids a load path / ``hf://`` repo / HF snapshot folder belongs to."""
    s = str(source or "")
    if not s:
        return set()
    repos = {"hf://" + part[len("models--"):].replace("--", "/")
             for part in Path(s).parts if part.startswith("models--")}
    return {m.id for m in BUILTIN_MODELS
            if s == m.id or Path(s).name == m.id or (m.download_url and (s == m.download_url or m.download_url in repos))}


@contextmanager
def busy(ids, why: str = "loading"):
    """Mark ``ids`` as being loaded or updated, so they can't be deleted meanwhile."""
    ids = set(ids)
    with _BUSY_LOCK:
        for i in ids:
            reasons = _BUSY.setdefault(i, {})
            reasons[why] = reasons.get(why, 0) + 1
    try:
        yield
    finally:
        with _BUSY_LOCK:
            for i in ids:
                reasons = _BUSY.get(i, {})
                reasons[why] = reasons.get(why, 1) - 1
                if reasons.get(why) == 0:
                    reasons.pop(why)
                if not reasons:
                    _BUSY.pop(i, None)


def busy_reason(model_id: str) -> str:
    """"updating", "loading" or "" for a model nothing is loading or updating."""
    with _BUSY_LOCK:
        reasons = _BUSY.get(model_id, {})
        return "updating" if "updating" in reasons else ("loading" if reasons else "")


def busy_model_ids() -> set[str]:
    with _BUSY_LOCK:
        return set(_BUSY)


def _storage(info: ModelInfo) -> tuple[Optional[Path], Optional[str]]:
    """Where a model's files are: its folder under ~/.thundertalk/models, and
    the Hugging Face cache repo it loads from (MLX models), when present."""
    folder = get_models_dir() / info.id
    url = info.download_url or ""
    repo = url[len("hf://"):] if info.backend in (*HF_CACHE_BACKENDS, "mlx-moss") and url.startswith("hf://") else None
    return (folder if folder.is_dir() or folder.is_symlink() else None), repo


def loaded_model_ids() -> set[str]:
    """Catalog ids of models held in memory right now outside dictation: the
    temporary engines Studio and the music check load, the translator, MOSS."""
    import sys
    ids: set[str] = set()
    diarize = sys.modules.get("thundertalk.core.diarize")
    if diarize is not None and getattr(diarize, "_MODEL", None) is not None:
        ids.add(diarize.MODEL_ID)
    policy = sys.modules.get("thundertalk.core.memory_policy")
    for owner in (policy.POLICY.owners() if policy is not None else []):
        try:
            if not getattr(owner, "is_loaded", False):
                continue
            if type(owner).__name__ in ("TranslationEngine", "TranslationProcess"):
                ids.update(m.id for m in BUILTIN_MODELS if m.backend == "seamless-torch")
            else:
                from thundertalk.core.transcribe import active_model_id
                mid = active_model_id(owner)
                if mid:
                    ids.add(mid)
        except Exception:
            continue
    return ids


def _hf_repo_files(repo_id: str) -> dict[Path, int]:
    """Files removing ``repo_id`` from the HF cache frees, with their sizes: the
    repo's own files plus the shared-store weights nothing outside it links to."""
    repo = _hf_repo_dir(repo_id)
    if not repo.parent.is_dir():
        return {}
    cache = Path(os.path.abspath(repo.parent))
    repo = cache / repo.name
    try:
        from huggingface_hub.utils import _shared_blobs
    except Exception:
        _shared_blobs = None
    files: dict[Path, int] = {}
    links, store = set(), set()
    for f in (repo.rglob("*") if repo.is_dir() else ()):
        if f.is_symlink():
            target = _shared_blobs.shared_blob_target(f, cache) if _shared_blobs else None
            if target is not None:
                links.add(f)
                store.add(target)
        elif f.is_file():
            files[f] = f.lstat().st_size
    if _shared_blobs is None:
        return files
    for target in store:
        size = _shared_blobs.expected_shared_blob_freed_size(target, blob_paths_to_delete=links, cache_dir=cache)
        if size:
            files[target] = size
    for entry, size in _shared_blobs.unreferenced_shared_blobs(cache).items():
        if entry not in store and _only_refs_of(entry, repo.name):
            files[entry] = size
    return files


def _hf_repo_bytes(repo_id: str) -> int:
    return sum(_hf_repo_files(repo_id).values())


def _only_refs_of(entry: Path, repo_folder: str) -> bool:
    """A shared-store entry whose manifest names nothing but ``repo_folder``."""
    manifest = entry.with_name(entry.name + ".refs")
    try:
        refs = manifest.read_text(encoding="utf-8").split() if manifest.is_file() else []
    except (OSError, UnicodeError):
        return False
    return bool(refs) and all(r.startswith(repo_folder + "/") for r in refs)


def _folder_files(folder: Path) -> dict[Path, int]:
    if folder.is_symlink():
        return {}
    return {f: f.lstat().st_size for f in folder.rglob("*") if f.is_file() and not f.is_symlink()}


def _model_files(model_id: str) -> dict[Path, int]:
    """The files deleting ``model_id`` would remove, with their sizes."""
    info = find(model_id)
    if info is None or info.built_in or is_cloud(model_id):
        return {}
    folder, repo = _storage(info)
    return {**(_folder_files(folder) if folder else {}), **(_hf_repo_files(repo) if repo else {})}


def model_disk_bytes(model_id: str) -> int:
    """Bytes on disk deleting ``model_id`` would free (0 when nothing is there)."""
    return sum(_model_files(model_id).values())


def _delete_hf_repo(repo_id: str) -> None:
    """Remove every revision of ``repo_id`` from the HF cache, with the shared
    Xet weights only it used. Other repos' files are never touched: the hub's
    cache API keeps any store entry another repo still links to, and the sweep
    afterwards only takes entries whose manifest names this repo alone."""
    import shutil
    repo = _hf_repo_dir(repo_id)
    snaps = repo / "snapshots"
    if snaps.is_dir():
        _delete_revisions_within(repo, [d.name for d in snaps.iterdir() if d.is_dir()])
    if repo.is_dir():
        # What the cache API skipped (no complete snapshot, a repo it can't parse).
        store = []
        try:
            from huggingface_hub.utils import _shared_blobs
            store = [t for f in repo.rglob("*") if f.is_symlink()
                     for t in [_shared_blobs.shared_blob_target(f, repo.parent)] if t is not None]
        except Exception:
            _shared_blobs = None
        shutil.rmtree(repo)
        for entry in store:
            _shared_blobs.sweep_shared_blob(entry, cache_dir=repo.parent)
    sweep_leaked_weights(repo_id)


def delete_model(model_id: str, in_use=()) -> int:
    """Delete a downloaded model's files and return the bytes freed.

    ``in_use``: ids the app is using (dictation, Studio, translator). Raises
    ModelInUse for those, for a model sharing their files, and for one loaded
    in memory right now; ValueError for a built-in or cloud model."""
    info = find(model_id)
    if info is None or info.built_in or is_cloud(model_id):
        raise ValueError(f"not a downloadable model: {model_id}")
    with _BUSY_LOCK:
        taken = set(in_use) | loaded_model_ids() | busy_model_ids()
        folder, repo = _storage(info)
        for other in taken:
            o = find(other)
            if other == model_id or (o is not None and repo and not o.built_in and _storage(o)[1] == repo):
                raise ModelInUse(model_id)
        sharing = ({m.id for m in BUILTIN_MODELS if not m.built_in and _storage(m)[1] == repo} if repo else set())
        deleting = {model_id} | sharing
        counted = _model_files(model_id)
        _DELETING.update(deleting)
        try:
            if folder is not None:
                if folder.is_symlink():
                    folder.unlink()
                else:
                    import shutil
                    shutil.rmtree(folder)
            if repo:
                _delete_hf_repo(repo)
        finally:
            _DELETING.difference_update(deleting)
    # Only what is really gone: a file still on disk (a sweep had to keep it) never counts.
    return sum(size for path, size in counted.items() if not os.path.lexists(path))


def _content_length(url: str) -> int:
    """Final Content-Length after redirects (0 when the server won't say)."""
    try:
        r = subprocess.run(
            ["curl", "-sIL", "--max-time", "15", url],
            capture_output=True, text=True,
        )
        n = 0
        for line in r.stdout.splitlines():
            if line.lower().startswith("content-length:"):
                try:
                    n = int(line.split(":", 1)[1].strip()) or n
                except ValueError:
                    pass
        return n
    except Exception:
        return 0


def _curl_download(url: str, dest: Path, progress_cb, cancel, lo: int, hi: int,
                   *, resume: bool = False, total_bytes: int = 0, mirrors: bool = True,
                   sha256: Optional[str] = None) -> None:
    """Download ``url`` into ``dest``, from the first of its sources that works
    (core/netsource.py: the original host, then our R2 mirror or a PyPI mirror, in the
    order this network suits). When the sha256 is known (passed, or listed for a GitHub
    file) a copy that differs is deleted and the next source is tried."""
    from thundertalk.core import netsource as ns
    urls = ns.candidates(url) if mirrors else [url]
    expected = sha256 or ns.expected_sha256(url)
    errors = []
    first: Optional[BaseException] = None
    for u in urls:
        _check_cancel(cancel)
        try:
            _curl_one(u, dest, progress_cb, cancel, lo, hi, resume=resume, total_bytes=total_bytes)
        except DownloadCancelled:
            raise
        except Exception as exc:
            first = first or exc
            errors.append(f"{u}: {str(exc)[:160]}")
            print(f"[Download] failed from {u.split('/')[2]}: {str(exc)[:120]}")
            ns.forget("github")
            continue                                   # a partial file stays: the next source resumes it
        if expected and ns.sha256_of(dest) != expected:
            dest.unlink(missing_ok=True)
            errors.append(f"{u}: sha256 differs")
            print(f"[Download] {u.split('/')[2]} served a file with the wrong sha256; trying the next source")
            first = first or ValueError(f"{u.split('/')[2]} served a file whose sha256 does not match")
            continue
        return
    if len(urls) > 1:
        print("[Download] every source failed:\n  " + "\n  ".join(errors))
    raise first if first else RuntimeError("no download source")


def _curl_one(url: str, dest: Path, progress_cb, cancel, lo: int, hi: int,
              *, resume: bool = False, total_bytes: int = 0) -> None:
    """curl into ``dest`` while reporting real byte progress.

    ``curl`` (not urllib) on purpose: it uses the macOS trust store, so it
    works in the frozen app where Python has no CA bundle."""
    total = total_bytes or _content_length(url)
    proc = subprocess.Popen(
        ["curl", "-L", "-f", "-sS", "--connect-timeout", "15",
         "--speed-limit", "1", "--speed-time", "30",
         *(["-C", "-"] if resume else []), "-o", str(dest), url],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    try:
        while proc.poll() is None:
            if cancel is not None and cancel.is_set():
                proc.terminate()
                proc.wait()
                raise DownloadCancelled()
            size = dest.stat().st_size if dest.exists() else 0
            if progress_cb:
                if total:
                    frac = min(1.0, size / total)
                    progress_cb(int(lo + (hi - lo) * frac),
                                f"{size / 1e6:.0f} / {total / 1e6:.0f} MB")
                else:
                    progress_cb(-1, f"{size / 1e6:.0f} MB")
            time.sleep(0.25)
        if proc.returncode != 0:
            err = (proc.stderr.read() if proc.stderr else "").strip()
            raise RuntimeError(err or f"download failed (curl exit {proc.returncode})")
    except BaseException:
        if not resume:
            dest.unlink(missing_ok=True)
        raise
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
        if proc.stderr:
            proc.stderr.close()


def hf_snapshot_dir(repo_id: str) -> Optional[Path]:
    """The newest snapshot folder of ``repo_id`` in the HF cache, if any."""
    try:
        from huggingface_hub import constants
        root = (Path(constants.HF_HUB_CACHE)
                / ("models--" + repo_id.replace("/", "--")) / "snapshots")
    except Exception:
        root = (Path.home() / ".cache" / "huggingface" / "hub"
                / ("models--" + repo_id.replace("/", "--")) / "snapshots")
    if not root.is_dir():
        return None
    snaps = sorted((d for d in root.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True)
    # The newest complete one: an update still downloading must not be what gets loaded.
    return next((d for d in snaps if _snapshot_finished(d)), snaps[0] if snaps else None)


def _hf_snapshot_from(endpoint: str, repo_id: str, local_dir, allow, ignore, progress_cb, cancel,
                      revision: Optional[str] = None) -> Optional[Path]:
    """snapshot_download from one endpoint, with real byte progress and cancel support.
    Returns the folder the files are in."""
    from huggingface_hub import snapshot_download
    from tqdm import tqdm as byte_tqdm

    kwargs: dict = {"repo_id": repo_id, "endpoint": endpoint}
    if revision:
        kwargs["revision"] = revision
    kwargs["max_workers"] = 2
    if cancel is not None and cancel.is_set():
        raise DownloadCancelled()
    if allow:
        kwargs["allow_patterns"] = allow
    if ignore:
        kwargs["ignore_patterns"] = ignore
    if local_dir is not None:
        kwargs["local_dir"] = str(local_dir)

    total = 0
    try:
        plan = snapshot_download(dry_run=True, **kwargs)
        total = sum(i.file_size for i in plan if i.will_download)
    except Exception:
        pass  # unknown size → indeterminate progress

    if cancel is not None and cancel.is_set():
        raise DownloadCancelled()
    devnull = open(os.devnull, "w")

    class _Progress(byte_tqdm):
        """Receives the aggregated *bytes* bar (unit "B", total grows as file
        metadata arrives) plus the outer per-file bar (unit "it").

        tqdm auto-disables itself on non-TTY streams (i.e. always, in the
        packaged app) and returns from __init__ before setting attributes, so
        we force it on (output to devnull) and remember the kwargs ourselves.
        """

        def __init__(self, *a, **kw):
            # ASR disables HF console bars globally. Use plain tqdm so that
            # setting cannot disable byte accounting in our GUI progress hook.
            kw.pop("name", None)
            kw["disable"] = False
            kw["file"] = devnull
            self._tt_bytes = kw.get("unit") == "B"
            super().__init__(*a, **kw)

        def update(self, n=1):
            if cancel is not None and cancel.is_set():
                raise DownloadCancelled()
            out = super().update(n)
            if self._tt_bytes and progress_cb:
                d = int(self.n or 0)
                tot = total or int(self.total or 0)
                if tot:
                    progress_cb(int(5 + 90 * min(1.0, d / tot)),
                                f"{d / 1e6:.0f} / {tot / 1e6:.0f} MB")
                else:
                    progress_cb(-1, f"{d / 1e6:.0f} MB")
            return out

    if progress_cb:
        progress_cb(2, f"Connecting to {repo_id}…" if endpoint == "https://huggingface.co"
                    else f"Connecting to {repo_id} ({endpoint.split('//')[1]})…")

    # The Xet transfer backend downloads inside native code and reports
    # progress in huge, rare bursts, so a Cancel click could take minutes to
    # be noticed (measured: 205 s on a 4.7 GB repo). Plain chunked HTTP calls
    # our progress hook every 10 MB, which makes Cancel effectively instant.
    from huggingface_hub import constants as hf_constants
    prev_xet = getattr(hf_constants, "HF_HUB_DISABLE_XET", False)
    hf_constants.HF_HUB_DISABLE_XET = True
    local = local_dir is not None
    base = Path(local_dir) if local else _hf_repo_dir(repo_id)
    info = next((m for m in BUILTIN_MODELS if m.download_url == "hf://" + repo_id), None)
    required = _REQUIRED.get(info.backend, _BASE_REQUIRED) if info else ()
    try:
        _begin_download(base, local)
        result = snapshot_download(tqdm_class=_Progress, **kwargs)
        snap = Path(local_dir) if local else (Path(result) if result else None)
        _finish_download(base, snap, local, list(allow) if allow else None, ignore, required)
        return snap
    except DownloadCancelled:
        raise
    except Exception as exc:  # HF wraps worker exceptions; unwrap cancel
        if isinstance(exc.__cause__, DownloadCancelled):
            raise exc.__cause__
        raise
    finally:
        hf_constants.HF_HUB_DISABLE_XET = prev_xet
        devnull.close()



def _hf_snapshot(repo_id: str, local_dir, allow, ignore, progress_cb, cancel, revision: Optional[str] = None) -> None:
    """Download ``repo_id`` from the first source that works (core/netsource.py):
    huggingface.co, hf-mirror.com, then ModelScope, in the order the network suits.

    Through a mirror the app asks for the commit in model_manifest.json and checks every
    file against the hashes recorded there from huggingface.co; a file that differs is
    deleted and the next source is tried."""
    from thundertalk.core import netsource as ns
    entry = ns.manifest_entry(repo_id)
    # The manifest describes this download when it was made for the same revision.
    known = entry if entry and (revision in (None, entry.get("revision"), entry["commit"])) else None
    errors: list[str] = []
    first: Optional[BaseException] = None
    for endpoint in ns.hf_endpoints():
        official = endpoint == ns.HF_OFFICIAL
        rev = revision if official or not known else known["commit"]
        try:
            snap = _hf_snapshot_from(endpoint, repo_id, local_dir, allow, ignore, progress_cb, cancel, revision=rev)
            if not official:
                if known:
                    _verify_against_manifest(snap, known, progress_cb, cancel)
                    _point_refs(repo_id, local_dir, revision, known["commit"])
                else:
                    print(f"[Download] {repo_id} from {endpoint}: no manifest entry for {revision!r}, not verified")
            ns.prefer_hf(endpoint)
            return
        except DownloadCancelled:
            raise
        except Exception as exc:
            if isinstance(exc.__cause__, DownloadCancelled):
                raise exc.__cause__
            first = first or exc
            errors.append(f"{endpoint}: {type(exc).__name__}: {str(exc)[:160]}")
            print(f"[Download] {repo_id} failed from {endpoint}: {type(exc).__name__}")
            ns.forget("hf")
    if known:
        try:
            _modelscope_snapshot(repo_id, local_dir, allow, ignore, known, progress_cb, cancel)
            _point_refs(repo_id, local_dir, revision, known["commit"])
            return
        except DownloadCancelled:
            raise
        except Exception as exc:
            errors.append(f"modelscope: {type(exc).__name__}: {str(exc)[:160]}")
    print("[Download] every source failed:\n  " + "\n  ".join(errors))
    # The first source's own error (DownloadIncomplete, a Hub error…): what the UI already explains.
    raise first if first else RuntimeError("no download source")


def _verify_against_manifest(snap: Optional[Path], entry: dict, progress_cb, cancel) -> None:
    """Every downloaded file a manifest lists must match its size and hash from huggingface.co."""
    from thundertalk.core import netsource as ns
    if snap is None:
        return
    files = [(name, meta) for name, meta in entry["files"].items() if (snap / name).exists()]
    bad = []
    for i, (name, meta) in enumerate(files):
        _check_cancel(cancel)
        if progress_cb:
            progress_cb(99, f"Checking files {i + 1}/{len(files)}…")
        if not ns.verify_file((snap / name).resolve(), meta):
            bad.append(name)
            (snap / name).resolve().unlink(missing_ok=True)
            (snap / name).unlink(missing_ok=True)
    if bad:
        if snap.parent.name == "snapshots":
            _forget_marks(snap.parent.parent, [snap.name])
        else:
            (snap / _MARKS / "complete.json").unlink(missing_ok=True)
        raise RuntimeError(f"files differ from huggingface.co: {', '.join(bad[:5])}")


def _point_refs(repo_id: str, local_dir, revision: Optional[str], commit: str) -> None:
    """A mirror was asked for a commit: name it as the revision the app looks up
    (``refs/v3`` for a pinned tag, ``refs/main`` otherwise) so offline loads find it."""
    if local_dir is not None:
        return
    name = revision if revision and not _COMMIT.fullmatch(revision) else ("main" if not revision else None)
    if not name:
        return
    ref = _hf_repo_dir(repo_id) / "refs" / name
    try:
        ref.parent.mkdir(parents=True, exist_ok=True)
        if not ref.exists() or name != "main":
            ref.write_text(commit, encoding="utf-8")
    except OSError:
        pass


def _modelscope_snapshot(repo_id: str, local_dir, allow, ignore, entry: dict, progress_cb, cancel) -> None:
    """Last resort: the same files from ModelScope (it mirrors Qwen and mlx-community repos),
    each checked against the manifest. Written as plain files into the snapshot folder."""
    import fnmatch
    from thundertalk.core import netsource as ns

    def wanted(name: str) -> bool:
        if allow and not any(fnmatch.fnmatch(name, g) for g in allow):
            return False
        return not (ignore and any(fnmatch.fnmatch(name, g) for g in ignore))
    names = [n for n in entry["files"] if wanted(n) and not n.startswith(".")]
    if not names:
        raise RuntimeError("nothing to fetch")
    local = local_dir is not None
    base = Path(local_dir) if local else _hf_repo_dir(repo_id)
    snap = Path(local_dir) if local else base / "snapshots" / entry["commit"]
    total = sum(entry["files"][n]["size"] for n in names) or 1
    done = 0
    # Our own repos are mirrored with a tag per Hugging Face commit (hf-<12 hex>), so an older
    # app still finds the files it pins after master moves on; other repos only have master.
    ms_repo = ns.modelscope_repo(repo_id)
    refs = [f"hf-{entry['commit'][:12]}", "master"]
    _begin_download(base, local)
    for n in names:
        meta, dest = entry["files"][n], snap / n
        if not (dest.is_file() and ns.verify_file(dest, meta)):
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            base_done = done

            def cb(pct, msg, _b=base_done, _m=meta):
                if progress_cb and pct >= 0:
                    d = _b + _m["size"] * (pct / 100)
                    progress_cb(int(5 + 90 * d / total), f"{d / 1e6:.0f} / {total / 1e6:.0f} MB (ModelScope)")
            for ref in refs:
                try:
                    _curl_download(f"{ns.MODELSCOPE}/models/{ms_repo}/resolve/{ref}/{n}", part, cb, cancel, 0, 100,
                                   resume=True, total_bytes=meta["size"], mirrors=False)
                except DownloadCancelled:
                    raise
                except Exception:
                    part.unlink(missing_ok=True)
                    continue
                if ns.verify_file(part, meta):
                    refs = [ref]                      # this revision has the files: use it for the rest
                    break
                part.unlink(missing_ok=True)
            else:
                raise RuntimeError(f"ModelScope has no copy of {n} matching huggingface.co")
            if dest.is_symlink():
                dest.unlink()
            os.replace(part, dest)
        done += meta["size"]
    info = next((m for m in BUILTIN_MODELS if m.download_url == "hf://" + repo_id), None)
    required = _REQUIRED.get(info.backend, _BASE_REQUIRED) if info else ()
    _finish_download(base, snap, local, list(allow) if allow else None, ignore, required)


_MLX_ALLOW = ["*.json", "*.safetensors", "*.txt", "*.model"]


def hf_snapshot_has(repo_id: str, files) -> bool:
    """True when a complete cached snapshot of ``repo_id`` has every file in ``files``."""
    snap = hf_snapshot_dir(repo_id)
    return bool(snap) and _snapshot_finished(snap, tuple((f,) for f in files))


def download_repo(repo_id: str, ready=None, progress_cb=None,
                  cancel: "threading.Event | None" = None, allow=None) -> None:
    """Fetch a whole MLX repo into the shared HuggingFace cache with real byte
    progress and instant cancel. ``ready`` is an optional predicate that says
    whether the repo is already complete (defaults to the weights check)."""
    if (ready or _hf_cache_has)(repo_id):
        if progress_cb:
            progress_cb(100, "Done")
        return
    _hf_snapshot(repo_id, None, list(allow) if allow else _MLX_ALLOW, None, progress_cb, cancel)
    if progress_cb:
        progress_cb(100, "Done")


def _check_cancel(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise DownloadCancelled()


def _run_cancellable(cmd: list[str], cancel) -> None:
    """Run ``cmd``, polling ``cancel`` (it was a blocking subprocess.run: a click on Cancel waited)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        while proc.poll() is None:
            if cancel is not None and cancel.is_set():
                proc.terminate()
                proc.wait()
                raise DownloadCancelled()
            time.sleep(0.1)
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr.read() or "").strip() or f"{cmd[0]} exit {proc.returncode}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if proc.stderr:
            proc.stderr.close()


_TAR = "/usr/bin/tar" if os.path.exists("/usr/bin/tar") else "tar"   # macOS: bsdtar (libarchive)


def _dir_bytes(folder: Path) -> int:
    """Apparent size of the files under ``folder``: a scandir walk, no file is opened."""
    total, stack = 0, [str(folder)]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                for e in it:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                    elif e.is_file(follow_symlinks=False):
                        total += e.stat(follow_symlinks=False).st_size
        except OSError:
            continue
    return total


def _extract_archive(archive: Path, dest: Path, progress_cb, cancel, lo: int = 88, hi: int = 99,
                     unpacked_bytes: int = 0) -> None:
    """Unpack a .tar.bz2 / .tar.gz into ``dest`` with the system tar (twice as fast as
    Python's tarfile on an 800 MB archive), polling ``cancel`` every 0.1 s. bsdtar
    refuses members containing '..', strips a leading '/' and won't extract through a
    symlink unless -P is given, which is never passed. On cancel tar is stopped (killed
    if it ignores that for 2 s); the caller removes ``dest``. Progress runs ``lo``→``hi``
    from the bytes in ``dest`` against ``unpacked_bytes``, or stays at ``lo`` without it."""
    import tempfile
    flag = "-xzf" if archive.name.endswith(".gz") else "-xjf"
    with tempfile.TemporaryFile() as err:              # a file, not a pipe: tar's warnings can't fill it and stall
        proc = subprocess.Popen([_TAR, flag, str(archive), "-C", str(dest)],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err)
        try:
            last = 0.0
            while proc.poll() is None:
                if cancel is not None and cancel.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    raise DownloadCancelled()
                now = time.monotonic()
                if progress_cb and unpacked_bytes and now - last >= 0.5:
                    last = now
                    progress_cb(int(lo + (hi - lo) * min(1.0, _dir_bytes(dest) / unpacked_bytes)), "Extracting…")
                time.sleep(0.1)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if proc.returncode != 0:
            err.seek(0)
            raise RuntimeError(err.read().decode("utf-8", "replace").strip()[-400:]
                               or f"tar exit {proc.returncode}")
    _check_cancel(cancel)
    if progress_cb:
        progress_cb(hi, "Extracting…")


def _archive_complete(folder: Path) -> bool:
    """An unpacked archive model is there (what is_downloaded checks for these models)."""
    try:
        return folder.is_dir() and any(f.suffix in (".onnx", ".gguf", ".safetensors")
                                       for f in folder.iterdir() if f.is_file())
    except OSError:
        return False


@contextmanager
def _install_lock(target: Path, blocking: bool = True):
    """Serialise the swap into ``target`` across processes (the app and the CLI). Yields
    False when ``blocking`` is off and another process holds it."""
    try:
        import fcntl
    except ImportError:                               # no flock (Windows): the renames still refuse a clobber
        yield True
        return
    locks = target.parent / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    with open(locks / f"{target.name}.install", "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _restore_moved_aside(target: Path, complete=_archive_complete) -> bool:
    """A force-quit between moving ``target`` aside and moving the new copy in leaves no
    ``target``, only ``.replaced-<name>-*``. Put back an aside copy that is complete. Never
    while another process is in its swap (it holds the lock and will finish it)."""
    if target.exists() or target.is_symlink():
        return False
    asides = [a for a in target.parent.glob(f".replaced-{target.name}-*") if a.is_dir()]
    if not asides:
        return False
    with _install_lock(target, blocking=False) as got:
        if not got or target.exists() or target.is_symlink():
            return False
        for aside in sorted(asides, key=lambda a: a.stat().st_mtime, reverse=True):
            if complete(aside):
                os.rename(aside, target)
                return True
    return False


def _install_archive(archive: Path, target: Path, progress_cb, cancel, unpacked_bytes: int = 0,
                     complete=None) -> None:
    """Extract ``archive`` into a hidden staging folder next to ``target``, then move
    it into place. On cancel or failure the staging folder goes; nothing half-extracted
    is ever at ``target``, so is_downloaded() can't see it.

    The swap runs under a per-model lock the CLI takes too, so the "already installed?"
    check and the renames can't interleave with another install. A complete ``target``
    (the CLI fetched the same model meanwhile) is kept and ours dropped; only an incomplete
    leftover is replaced, moved aside rather than deleted until ours is in place, so a
    cancel or failure while swapping puts back what was there. A force-quit mid-swap is
    repaired by is_downloaded() (_restore_moved_aside)."""
    import shutil
    import tempfile
    import uuid
    complete = complete or _archive_complete
    if progress_cb:
        progress_cb(88, "Extracting…")
    stage = Path(tempfile.mkdtemp(prefix=f".extract-{target.name}-", dir=target.parent))
    aside = None
    try:
        _extract_archive(archive, stage, progress_cb, cancel, unpacked_bytes=unpacked_bytes)
        _check_cancel(cancel)
        entries = [e for e in stage.iterdir() if not e.name.startswith("._")]
        # sherpa-onnx archives hold one top folder; take it, otherwise the files themselves.
        source = entries[0] if len(entries) == 1 and entries[0].is_dir() else stage
        with _install_lock(target):
            _restore_moved_aside_locked(target, complete)
            if complete(target):
                return                                # someone else finished it: theirs stays
            if target.exists() or target.is_symlink():
                aside = target.parent / f".replaced-{target.name}-{uuid.uuid4().hex[:8]}"
                os.rename(target, aside)              # a leftover of a failed attempt, out of the way
                if complete(aside):                   # it became complete just now (a process without
                    os.rename(aside, target)          # the lock, e.g. an older ThunderTalk): put it back
                    aside = None
                    return
            try:
                # Atomic, and it refuses a non-empty folder: a complete copy that appeared
                # since the check above is never overwritten.
                os.rename(source, target)
            except OSError:
                if aside is not None and not (target.exists() or target.is_symlink()):
                    os.rename(aside, target)
                    aside = None
                if complete(target):
                    return
                raise
            if cancel is not None and cancel.is_set():  # clicked while the folder moved: undo it
                trash = target.parent / f".rollback-{target.name}-{uuid.uuid4().hex[:8]}"
                os.rename(target, trash)
                if aside is not None:
                    os.rename(aside, target)
                    aside = None
                shutil.rmtree(trash, ignore_errors=True)
                raise DownloadCancelled()
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        if aside is not None:
            shutil.rmtree(aside, ignore_errors=True)  # ours is in place: the leftover can go


def _restore_moved_aside_locked(target: Path, complete) -> None:
    """Inside the swap lock: an earlier, force-quit swap's complete copy comes back first."""
    if target.exists() or target.is_symlink():
        return
    for aside in sorted((a for a in target.parent.glob(f".replaced-{target.name}-*") if a.is_dir()),
                        key=lambda a: a.stat().st_mtime, reverse=True):
        if complete(aside):
            os.rename(aside, target)
            return


def download_model(
    info: ModelInfo,
    progress_cb=None,
    cancel: "threading.Event | None" = None,
) -> None:
    """Download and extract a model.

    ``progress_cb(percent, msg)`` — percent is 0-100, or -1 when the total
    size is unknown (show an indeterminate bar). ``cancel`` is a
    ``threading.Event``; setting it aborts with ``DownloadCancelled``.
    """
    if cancel is not None and cancel.is_set():
        raise DownloadCancelled()
    if not is_downloaded(info.id):
        import shutil
        import errno
        # HF may retain an incomplete blob; archives also need extraction room.
        reserve = info.size_mb * 1_000_000 * (3 if ".tar." in info.download_url else 1.2)
        if shutil.disk_usage(Path.home()).free < reserve:
            raise OSError(errno.ENOSPC, "Not enough disk space (disk full)")
    if info.backend == "seamless-torch":
        from thundertalk.core.runtime import SIZE_MB, install, needed
        cb = progress_cb
        fraction = SIZE_MB / (SIZE_MB + (0 if is_downloaded(info.id) else info.size_mb)) if needed() else 0
        component_cb = (lambda p, msg: cb(-1 if p < 0 else int(p * fraction), msg)) if cb else None
        install(component_cb, cancel)
        if cb and fraction < 1:
            def progress_cb(p, msg):
                cb(-1 if p < 0 else int(100 * fraction + p * (1 - fraction)), msg)
    url = info.download_url
    if not url:
        raise ValueError("No download URL")

    if info.backend in HF_CACHE_BACKENDS:
        # Pre-fetch into the shared HF cache with exactly the patterns
        # mlx_qwen3_asr uses, so load_model() finds everything locally
        # instead of downloading (invisibly) at activation time.
        repo_id = url[len("hf://"):]
        if _hf_cache_has(repo_id):
            if progress_cb:
                progress_cb(100, "Done")
            return
        revision = HF_REVISIONS.get(repo_id)
        try:
            _hf_snapshot(repo_id, None, _MLX_ALLOW, None, progress_cb, cancel, revision=revision)
        except DownloadCancelled:
            raise
        except Exception as exc:
            # The pinned tag is not on the Hub (a build made before the upload): take main.
            if not revision or "Revision" not in type(exc).__name__:
                raise
            _hf_snapshot(repo_id, None, _MLX_ALLOW, None, progress_cb, cancel)
        if progress_cb:
            progress_cb(100, "Done")
        return

    models_dir = get_models_dir()
    target = models_dir / info.id

    # A leftover directory from a cancelled/failed attempt is NOT a finished
    # download — only skip when the weights are really there. (HF snapshots
    # resume into the same directory; tar extractions are cleaned below.)
    if is_downloaded(info.id):
        if progress_cb:
            progress_cb(100, "Done")
        return

    is_tar = ".tar.bz2" in url or ".tar.gz" in url
    is_hf_git = "huggingface.co" in url and not is_tar
    is_hf_snapshot = url.startswith("hf://")

    if is_tar:
        import uuid
        ext = ".tar.bz2" if ".tar.bz2" in url else ".tar.gz"
        # Its own name per download: the CLI and the app fetching the same model at once
        # would otherwise write, and then delete, one file.
        tmp = models_dir / f".{info.id}-{uuid.uuid4().hex[:8]}{ext}"

        if progress_cb:
            progress_cb(2, "Starting download…")
        _curl_download(url, tmp, progress_cb, cancel, 5, 82)

        try:
            _install_archive(tmp, target, progress_cb, cancel, unpacked_bytes=info.unpacked_mb * 1_000_000)
        finally:
            tmp.unlink(missing_ok=True)

    elif is_hf_git:
        if progress_cb:
            progress_cb(-1, "Cloning from HuggingFace…")
        try:
            _run_cancellable(["git", "clone", "--depth", "1", url, str(target)], cancel)
        except BaseException:
            import shutil
            shutil.rmtree(target, ignore_errors=True)
            raise

    elif is_hf_snapshot:
        repo_id = url[len("hf://"):]
        # Blocking; callers run this on a worker QThread.
        allow = list(info.hf_allow) or None
        _hf_snapshot(
            repo_id, target,
            allow,
            # Skip pytorch_model.bin variants — we use safetensors.
            None if allow else ["*.bin", "*.h5", "*.msgpack", "*.ot", "*.gguf"],
            progress_cb, cancel,
        )

    else:
        raise ValueError(f"Unsupported URL format: {url}")

    if progress_cb:
        progress_cb(100, "Done")


# ---------------------------------------------------------------------------
# Hardware detection
# ---------------------------------------------------------------------------

@dataclass
class HardwareInfo:
    cpu: str = "Unknown"
    memory_gb: float = 0
    gpu: str = "Unknown"
    platform_tag: str = "all"


def detect_hardware() -> HardwareInfo:
    info = HardwareInfo(platform_tag=_CURRENT_PLATFORM)
    system = platform.system()

    if system == "Darwin":
        try:
            r = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True,
            )
            info.cpu = r.stdout.strip() or "Apple Silicon"
        except Exception:
            pass
        try:
            r = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True,
            )
            info.memory_gb = int(r.stdout.strip()) / 1024**3
        except Exception:
            pass
        try:
            r = subprocess.run(
                ["system_profiler", "SPDisplaysDataType", "-detailLevel", "mini"],
                capture_output=True, text=True,
            )
            for line in r.stdout.splitlines():
                if "Chipset Model:" in line or "Chip:" in line:
                    info.gpu = line.split(":")[-1].strip()
                    break
        except Exception:
            pass

    elif system in ("Linux", "Windows"):
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=3,
            )
            if r.returncode == 0 and r.stdout.strip():
                info.gpu = r.stdout.strip().split("\n")[0]
        except (FileNotFoundError, Exception):
            pass

    return info
