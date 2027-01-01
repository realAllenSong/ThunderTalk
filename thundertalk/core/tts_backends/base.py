"""The contract every TTS backend implements."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Download:
    """One thing to fetch before the backend can run.

    ``kind`` is "hf" (a HuggingFace repo fetched into the shared HF cache with
    ``models.download_repo``) or "tar" (an archive extracted under
    ``~/.thundertalk/models/<dest>``) or "file" (a single file saved to
    ``~/.thundertalk/models/<dest>``) or "hf-dir" (the files of a HuggingFace
    repo matching ``allow`` copied into ``~/.thundertalk/models/<dest>``)."""
    kind: str
    source: str                 # repo id or URL
    dest: str = ""              # folder / file name under ~/.thundertalk/models for tar/file/hf-dir
    size_mb: int = 0
    allow: tuple[str, ...] = () # hf-dir globs (required there); hf: extra globs to fetch. Never code (*.py)
    required: tuple[str, ...] = ()  # hf: files the backend needs; complete only when all exist
    convert_bf16: bool = False  # convert downloaded safetensors once, before publishing readiness
    revision: str = ""          # hf-dir: commit to fetch (pinned); empty = the repo's main


@dataclass(frozen=True)
class BackendVoice:
    """A ready-made voice the backend offers (no reference recording needed)."""
    id: str                     # unique across all backends, e.g. "kokoro:3", "voxcpm2:warm-female-zh"
    name: str                   # short display name
    language: str               # "chinese" | "english" | "multi"
    gender: str                 # "f" | "m"
    blurb_en: str = ""
    blurb_zh: str = ""
    quality: str = ""           # system voices: "premium" | "enhanced" | "siri" | "compact"


@dataclass(frozen=True)
class BackendInfo:
    id: str                     # "kokoro" | "phonon" | "voxcpm2" | "indextts" | "longcat" | "llada"
    name: str                   # display name, e.g. "VoxCPM2"
    blurb_en: str
    blurb_zh: str
    languages: tuple[str, ...]
    supports_presets: bool
    supports_clone: bool
    needs_gpu: bool             # True → MLX / Apple GPU (serialise with GPU_LOCK)
    params: str = ""
    language_codes: tuple[str, ...] = ()
    speed: str = "unmeasured"
    backbone_params: bool = False
    downloads: tuple[Download, ...] = field(default_factory=tuple)
    components: tuple[str, ...] = ()    # optional runtime components installed first, e.g. ("torch",)

    @property
    def size_mb(self) -> int:
        return sum(d.size_mb for d in self.downloads)


class TtsBackend:
    """Subclasses implement the four methods below. They must be thread-safe
    for one caller at a time (the engine never calls them concurrently)."""

    info: BackendInfo
    sample_rate: int
    # Generation steps aside for dictation between its own steps (gpu_lock.py),
    # so the engine need not pause between sentences while the user dictates.
    preemptible = False
    # True: ``stream(text, voice, language, seed=…)`` yields audio while it is being made.
    streams = False

    def is_ready(self) -> bool:
        """True when every download is present and complete."""
        raise NotImplementedError

    def voices(self) -> list[BackendVoice]:
        """Built-in voices; empty for clone-only backends."""
        return []

    def load(self) -> None:
        """Load weights (idempotent). Raise ``TtsModelMissing`` if not ready."""
        raise NotImplementedError

    def unload(self) -> None:
        pass

    def chunk_scale(self, voice, language: str, default: float) -> float:
        """Multiplier on the pipeline's piece-length targets for ``voice``. A
        local backend with a hard limit on how much it can speak at once returns
        a smaller number, never a larger one (cloud backends take a paragraph)."""
        return default

    def supports_style(self, model: str = "") -> bool:
        """Whether a natural-language delivery direction (``context["style"]``,
        from ``speak --style``) changes how this engine speaks. Engines that
        return False ignore it; the caller warns."""
        return False

    tone_drifts: bool = False             # a tone can turn a take into another person: check it, take again
    tones: tuple[str, ...] = ()
    """The deliveries Studio offers for this engine, by name (``studio.tone.*``): only ones it was heard to follow.
    ``context["style"]`` carries the name, and the engine turns it into its own words."""

    def follows(self, style: str, model: str = "") -> bool:
        """Whether this engine can do what ``style`` asks for; the caller says so when it cannot."""
        return self.supports_style(model)

    def free_style(self) -> bool:
        """Whether the user may also describe the delivery in their own words."""
        return self.supports_style()

    def words(self, text: str) -> str:
        """The words a listener should hear in ``text``: what a take is timed and read back against. An engine that
        takes marks which are acted out, not read (``[laugh]``), leaves them out here."""
        return text

    def warm_up(self, voice, language: str) -> None:
        """Pay the first-call costs (lazy sub-models, kernel set-up, preparing
        ``voice``'s reference) ahead of the first real request. The default
        speaks one short word and throws it away."""
        self.generate("你好。" if language == "chinese" else "Hello.", voice, language, seed=0, context={})

    def generate(self, text: str, voice, language: str, *, seed: int = 0,
                 speed: float = 1.0, context: Optional[dict] = None) -> np.ndarray:
        """Speak one short piece (a few sentences) and return mono float32 at
        ``sample_rate``.

        ``voice`` is a ``BackendVoice.id`` string or a
        ``thundertalk.core.tts.ClonePrompt`` (audio at 24 kHz + transcript).
        ``language`` is "chinese" | "english" | …; ``speed`` may be honoured
        natively (else the engine time-stretches afterwards — return
        ``native_speed=True`` via ``context`` if you applied it).
        ``context`` is a per-synthesis dict the backend may use to keep the
        voice consistent across pieces (e.g. store the first piece's audio as
        a reference for the next ones)."""
        raise NotImplementedError
