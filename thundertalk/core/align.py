"""Word timing: Qwen3-ForcedAligner (0.6B, 8-bit MLX) puts a start and end time on every word
(every character for Chinese) of a text that is already known.

Two uses:
- ``add_word_times(transcript, audio)``: after ThunderTalk ASR transcribes, each segment gets its
  words timed, so subtitles cut between words and JSON exports carry per-word times. Before this,
  only the Apple engine (9.2 % errors) gave word times.
- ``align(audio, text)``: a script, a voice-over's own text or lyrics, timed to its audio
  (``thundertalk align``), so the subtitle text is exactly the script.

Model: Qwen/Qwen3-ForcedAligner-0.6B (Apache-2.0), the mlx-community 8-bit conversion at a pinned
revision, 1.27 GB. Official accuracy: 42.9 ms mean boundary error (Chinese 33.1 ms, English
37.5 ms) against 129.8 ms for NeMo's aligner and 133.2 ms for WhisperX; up to 300 s per call,
11 languages. Measured on an M3 Max: 0.07-0.12 s per clip once loaded, about 1.3 GB in memory.

Its raw output has rare bad spans (a word of zero length, a time outside the clip, one out of
order); ``tidy`` repairs them so callers always get ordered, non-empty spans inside the audio.
"""
from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from thundertalk.core.memory_policy import managed
from thundertalk.core.tts_backends.base import BackendInfo, Download

ID = "qwen3-forced-aligner"
REPO = "mlx-community/Qwen3-ForcedAligner-0.6B-8bit"
REVISION = "0e1a68e91d815300c7c9754b2a7639378b23db15"
DIR = "qwen3-forced-aligner-0.6b-8bit"
SR = 16000
MAX_SECONDS = 290.0                # the model's limit is 300 s per call; keep a margin
MIN_WORD_S = 0.04                  # a zero-length span gets at least this, borrowed from its neighbours
LANGUAGES = {"zh": "Chinese", "en": "English", "yue": "Cantonese", "ja": "Japanese", "ko": "Korean",
             "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese", "ru": "Russian",
             "es": "Spanish"}

INFO = BackendInfo(
    id=ID, name="Qwen3-ForcedAligner (word timing)",
    blurb_en="Times every word of a known text: subtitles cut on words, scripts and lyrics timed to audio.",
    blurb_zh="给已知文字的每个字词标上时间：字幕按词切分，配音稿、歌词与音频对齐。",
    languages=tuple(LANGUAGES), supports_presets=False, supports_clone=False, needs_gpu=True,
    downloads=(
        Download("hf-dir", REPO, dest=DIR, size_mb=1300, revision=REVISION,
                 allow=("config.json", "generation_config.json", "chat_template.json", "merges.txt",
                        "model.safetensors", "model.safetensors.index.json", "preprocessor_config.json",
                        "tokenizer_config.json", "vocab.json")),
    ),
)


class AlignError(RuntimeError):
    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code if not detail else f"{code}: {detail}")
        self.code, self.detail = code, detail


def folder() -> Path:
    from thundertalk.core import models
    return models.get_models_dir() / DIR


def missing() -> list[Download]:
    from thundertalk.core import speech
    return [d for d in INFO.downloads if not speech.download_ready(d)]


def ready() -> bool:
    return not missing()


def download(progress: Optional[Callable[[int, str], None]] = None,
             cancel: Optional[threading.Event] = None) -> None:
    from thundertalk.core import speech
    speech.download_backend(INFO, progress=progress, cancel=cancel)


_CJK = re.compile(r"[㐀-鿿豈-﫿぀-ヿ가-힯]")


def language_for(text: str, hint: str = "auto") -> str:
    """The aligner's language name: from a code ("zh", "en", …) or guessed from the script."""
    if hint and hint != "auto":
        return LANGUAGES.get(hint, hint if hint in LANGUAGES.values() else "English")
    cjk = len(_CJK.findall(text))
    if cjk > max(1, len(text.strip()) * 0.2):
        return "Japanese" if re.search(r"[぀-ヿ]", text) else \
            "Korean" if re.search(r"[가-힯]", text) else "Chinese"
    return "English"


def tidy(words: list[tuple[float, float, str]], duration: float) -> list[tuple[float, float, str]]:
    """Ordered, non-overlapping, non-empty spans inside [0, duration]."""
    out: list[list] = []
    last = 0.0
    for s, e, w in words:
        if not str(w).strip():
            continue
        s = min(max(float(s), last), duration)
        e = min(max(float(e), s), duration)
        out.append([s, e, str(w)])
        last = s
    for i, cur in enumerate(out):                       # end never past the next start
        if i + 1 < len(out):
            cur[1] = min(cur[1], out[i + 1][0]) if out[i + 1][0] >= cur[0] else cur[1]
    for i, cur in enumerate(out):                       # short words borrow from the gaps around them,
        if cur[1] - cur[0] >= MIN_WORD_S:               # then from a longer neighbour
            continue
        lo = out[i - 1][1] if i else 0.0
        hi = out[i + 1][0] if i + 1 < len(out) else duration
        need = MIN_WORD_S - (cur[1] - cur[0])
        take = min(need, max(0.0, hi - cur[1]))
        cur[1] += take
        need -= take
        take = min(need, max(0.0, cur[0] - lo))
        cur[0] -= take
        need -= take
        nxt = out[i + 1] if i + 1 < len(out) else None
        prv = out[i - 1] if i else None
        if need > 0 and nxt is not None and nxt[1] - nxt[0] >= 2 * MIN_WORD_S and abs(nxt[0] - cur[1]) < 1e-9:
            nxt[0] += need
            cur[1] += need
        elif need > 0 and prv is not None and prv[1] - prv[0] >= 2 * MIN_WORD_S and abs(prv[1] - cur[0]) < 1e-9:
            prv[1] -= need
            cur[0] -= need
    return [(round(s, 3), round(e, 3), w) for s, e, w in out]


def _key(ch: str) -> str:
    return ch.lower() if ch.isalnum() else ""


def restore_text(words: list[tuple[float, float, str]], text: str) -> list[tuple[float, float, str]]:
    """Give each aligned word its spelling from ``text`` plus the punctuation after it.

    The aligner returns bare words ("错", "today"); subtitles need "错，" and "today," because cues
    are cut at clause marks. Each word is found in order in the original text (case and punctuation
    ignored); a word that cannot be found keeps the aligner's spelling."""
    starts: list[Optional[int]] = []
    pos = 0
    for _, _, w in words:
        target = "".join(_key(c) for c in w)
        i, j, first = pos, 0, None
        while i < len(text) and j < len(target):
            k = _key(text[i])
            if not k:
                i += 1
                continue
            if k != target[j]:
                break
            first = i if first is None else first
            i += 1
            j += 1
        if target and j == len(target):
            starts.append(first)
            pos = i
        else:
            starts.append(None)
    out = []
    for n, (s, e, w) in enumerate(words):
        a = starts[n]
        if a is None:
            out.append((s, e, w))
            continue
        nxt = next((x for x in starts[n + 1:] if x is not None), len(text))
        if n == 0:
            a = 0                                       # opening quotes or brackets stay with the first word
        piece = text[a:nxt].strip()
        out.append((s, e, piece or w))
    return out


class Aligner:
    """The loaded model, kept until idle (memory_policy releases it like other models)."""

    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        if not ready():
            raise AlignError("no_model", f"word timing needs {ID}: thundertalk models download {ID}")
        from mlx_audio.stt.utils import load_model
        self._model = load_model(str(folder()))

    def unload(self) -> None:
        self._model = None
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass

    @managed(release="unload")
    def align(self, audio: np.ndarray, text: str, language: str = "auto") -> list[tuple[float, float, str]]:
        """Word spans (start_s, end_s, word) for mono 16 kHz ``audio`` saying ``text``."""
        from thundertalk.core.gpu_lock import GPU_LOCK
        text = (text or "").strip()
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        duration = len(audio) / SR
        if not text or duration <= 0:
            return []
        if duration > MAX_SECONDS:
            raise AlignError("too_long", f"{duration:.0f} s; the aligner takes up to {MAX_SECONDS:.0f} s per piece")
        with self._lock, GPU_LOCK:
            self.load()
            res = self._model.generate(audio, text=text, language=language_for(text, language))
        items = getattr(res, "items", None) or []
        return restore_text(tidy([(i.start_time, i.end_time, i.text) for i in items], duration), text)


ALIGNER = Aligner()


def align(audio: np.ndarray, text: str, language: str = "auto") -> list[tuple[float, float, str]]:
    return ALIGNER.align(audio, text, language)


def add_word_times(tr, audio: np.ndarray, language: str = "auto",
                   progress: Optional[Callable[[int, str], None]] = None,
                   cancel: Optional[threading.Event] = None) -> int:
    """Fill ``words`` of every transcript segment that has none (file time). Returns how many
    segments got times. Segments longer than the aligner's limit keep their clause timing."""
    todo = [s for s in tr.segments if not s.words and s.text.strip() and s.end - s.start <= MAX_SECONDS]
    pad = 0.15
    for n, s in enumerate(todo):
        if cancel is not None and cancel.is_set():
            break
        if progress:
            progress(int(100 * n / max(1, len(todo))), f"words:{n + 1}:{len(todo)}")
        a = max(0.0, s.start - pad)
        piece = audio[int(a * SR): int(min(len(audio) / SR, s.end + pad) * SR)]
        words = align(piece, s.text, language)
        s.words = [(round(w0 + a, 3), round(w1 + a, 3), w) for w0, w1, w in words]
    return len(todo)
