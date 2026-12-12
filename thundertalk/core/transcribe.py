"""File transcription: fast single-speaker, or multi-speaker with MOSS.

  * decoding uses macOS `afconvert` (see audio_io) — no ffmpeg required;
  * fast path: the audio is cut at natural pauses into 12–18 s utterances and
    each is recognised by the active dictation model, which also gives
    sentence-level timestamps for free. A result that loops ("hands up，
    hands up，…" hundreds of times) is re-decoded in ≤ 8 s pieces, and cut
    back if it still loops (see repetition.py);
  * speaker path: MOSS-Transcribe-Diarize returns speaker turns with
    timestamps in a single pass (up to ~90 minutes);
  * a hold-to-talk dictation always goes first: both paths pause between
    units of work (a span, a MOSS token) while one is in progress (priority.py);
  * web links (YouTube, Bilibili, …) are fetched audio-only via links.py;
  * results export to TXT / Markdown / SRT / VTT / JSON.
"""

from __future__ import annotations

import json
import platform
import shutil
import threading
import time
from dataclasses import dataclass, field
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from thundertalk.core import audio_io, memory_policy, repetition
from thundertalk.core.gpu_lock import GPU_LOCK
from thundertalk.core.priority import DICTATION, EXTRA_MODEL, STUDIO

SR = 16000
ProgressCB = Callable[[int, str], None]

# Fast-path span lengths. Qwen3-ASR 0.6B dropped words and fell into loops on
# 20–30 s spans of mixed-language video audio; no single decode runs past
# FAST_MAX_SPAN_S, and a looping span is re-decoded in REDECODE_MAX_S pieces.
FAST_TARGET_S = 12.0
FAST_MAX_SPAN_S = 18.0
REDECODE_TARGET_S = 5.0
REDECODE_MAX_S = 8.0


def _has_model_headroom(info) -> bool:
    """Fail closed; leave RAM for inference buffers and the user's apps.

    Use macOS's native gauge (including reclaimable pages) on Macs and
    psutil elsewhere. Leave 4 GiB after a 3x model-size allowance.
    A cloud engine loads nothing, so it always fits.
    """
    if getattr(info, "backend", "") == "cloud":
        return True
    import psutil
    try:
        mem = psutil.virtual_memory()
        needed = 4 * 1024**3 + info.size_mb * 1024**2 * 3
        if platform.system() == "Darwin":
            pct = memory_policy.free_percent()
            return pct is not None and pct >= 40 and mem.total * pct / 100 >= needed
        return mem.available >= needed and mem.available / mem.total >= 0.4
    except (OSError, ValueError):
        return False


class TranscribeCancelled(Exception):
    pass


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: str = ""
    # (start_s, end_s, text) per word, file time; only from engines with
    # acoustic word times (Apple). Subtitle cues are cut at these.
    words: list = field(default_factory=list)


@dataclass
class Transcript:
    segments: list[Segment]
    duration: float
    engine: str
    seconds_taken: float = 0.0
    has_speakers: bool = False
    speaker_names: dict[str, str] = field(default_factory=dict)
    title: str = ""                       # e.g. the video title for a link
    source_url: str = ""
    expected_duration: float = 0.0        # length the site advertised for a link
    notes: str = ""                       # optional AI meeting notes (Markdown)

    model_id: str = ""                    # catalog variant used in Studio
    history_id: str = ""                  # persistent Studio entry

    # -- derived -------------------------------------------------------
    @property
    def is_partial(self) -> bool:
        """The site served noticeably less than the advertised length (e.g. a
        30 s preview of a members-only Bilibili video)."""
        return self.expected_duration > 0 and self.duration < 0.8 * self.expected_duration - 1.0

    @property
    def realtime_factor(self) -> float:
        """How many times faster than real time (e.g. 18.0 = 18×)."""
        return self.duration / self.seconds_taken if self.seconds_taken > 0 else 0.0

    @property
    def speakers(self) -> list[str]:
        seen: list[str] = []
        for s in self.segments:
            if s.speaker and s.speaker not in seen:
                seen.append(s.speaker)
        return seen

    def label(self, speaker: str) -> str:
        return self.speaker_names.get(speaker) or speaker

    def rename_speaker(self, speaker: str, name: str) -> None:
        if name.strip():
            self.speaker_names[speaker] = name.strip()
        else:
            self.speaker_names.pop(speaker, None)

    def turns(self) -> list[Segment]:
        """Consecutive segments by the same speaker merged into one turn."""
        out: list[Segment] = []
        for s in self.segments:
            if out and out[-1].speaker == s.speaker:
                sep = "" if _ends_cjk(out[-1].text) or _starts_cjk(s.text) else " "
                out[-1] = Segment(out[-1].start, s.end, out[-1].text + sep + s.text, s.speaker)
            else:
                out.append(Segment(s.start, s.end, s.text, s.speaker))
        return out

    # -- exports -------------------------------------------------------
    def to_text(self, timestamps: bool = False) -> str:
        if self.has_speakers:
            lines = []
            for t in self.turns():
                head = f"{self.label(t.speaker)}" if t.speaker else ""
                if timestamps:
                    head = f"[{fmt_time(t.start)}] {head}".strip()
                lines.append(f"{head}: {t.text}" if head else t.text)
            return "\n\n".join(lines)
        if timestamps:
            return "\n".join(f"[{fmt_time(s.start)}] {s.text}" for s in self.segments)
        out = ""
        for s in self.segments:
            sep = "" if not out or _ends_cjk(out) or _starts_cjk(s.text) else " "
            out += sep + s.text
        return out

    def to_markdown(self, title: str = "") -> str:
        title = title or self.title or "Transcript"
        meta = f"*{fmt_time(self.duration)} · {self.engine}*"
        if self.source_url:
            meta += f"  \n<{self.source_url}>"
        if self.has_speakers:
            body = "\n\n".join(f"**{self.label(t.speaker)}** ({fmt_time(t.start)})  \n{t.text}" for t in self.turns())
        else:
            body = "\n\n".join(f"`{fmt_time(s.start)}` {s.text}" for s in self.segments)
        notes = f"\n\n---\n\n{self.notes.strip()}" if self.notes else ""
        return f"# {title}\n\n{meta}\n\n{body}{notes}\n"

    def to_srt(self) -> str:
        blocks = []
        for i, s in enumerate(self.segments, 1):
            text = f"{self.label(s.speaker)}: {s.text}" if s.speaker else s.text
            blocks.append(f"{i}\n{srt_time(s.start)} --> {srt_time(max(s.end, s.start + 0.5))}\n{text}\n")
        return "\n".join(blocks)

    def to_vtt(self) -> str:
        blocks = ["WEBVTT\n"]
        for s in self.segments:
            text = f"<v {self.label(s.speaker)}>{s.text}" if s.speaker else s.text
            blocks.append(f"{srt_time(s.start, '.')} --> {srt_time(max(s.end, s.start + 0.5), '.')}\n{text}\n")
        return "\n".join(blocks)

    def to_json(self) -> str:
        head = {k: v for k, v in (("title", self.title), ("source_url", self.source_url)) if v}
        return json.dumps({
            **head,
            "duration": round(self.duration, 3), "engine": self.engine, "speakers": self.speakers,
            "speaker_names": self.speaker_names,
            "segments": [{"start": round(s.start, 3), "end": round(s.end, 3), "speaker": s.speaker, "text": s.text}
                         for s in self.segments],
        }, ensure_ascii=False, indent=2)

    def export(self, fmt: str) -> str:
        return {"txt": self.to_text, "md": self.to_markdown, "srt": self.to_srt,
                "vtt": self.to_vtt, "json": self.to_json}[fmt]()


def _ends_cjk(s: str) -> bool:
    return bool(s) and "　" <= s[-1] <= "鿿"


def _starts_cjk(s: str) -> bool:
    return bool(s) and "　" <= s[0] <= "鿿"


def fmt_time(secs: float) -> str:
    secs = max(0.0, secs)
    h, m, s = int(secs // 3600), int(secs % 3600 // 60), int(secs % 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def srt_time(secs: float, sep: str = ",") -> str:
    secs = max(0.0, secs)
    ms = int(round((secs - int(secs)) * 1000))
    if ms == 1000:
        secs, ms = secs + 1, 0
    h, m, s = int(secs // 3600), int(secs % 3600 // 60), int(secs % 60)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


# ── on-screen subtitle cues ──────────────────────────────────────────────

_CLAUSE_END = "。！？；!?;，,、：:"


def _cjk_heavy(text: str) -> bool:
    return sum(_ends_cjk(c) for c in text) > len(text) * 0.3


def _split_long(text: str, limit: int) -> list[str]:
    """Split ``text`` into pieces of at most ``limit`` characters: at clause
    punctuation first, then at spaces, then hard (CJK has no spaces)."""
    pieces: list[str] = []
    buf = ""
    for ch in text:
        buf += ch
        if ch in _CLAUSE_END:
            pieces.append(buf)
            buf = ""
    if buf:
        pieces.append(buf)
    out: list[str] = []
    for piece in pieces:
        while len(piece) > limit:
            target = len(piece) // -(-len(piece) // limit)       # balanced, not 84 + 6
            spaces = [i for i, c in enumerate(piece[: limit + 1]) if c == " " and i > target // 2]
            cut = min(spaces, key=lambda i: abs(i - target)) if spaces else target
            out.append(piece[:cut])
            piece = piece[cut:].lstrip()
        if piece:
            out.append(piece)
    lines: list[str] = []
    for piece in out:                              # greedily re-pack short clauses
        if lines and len(lines[-1]) + len(piece) <= limit:
            lines[-1] += piece
        else:
            lines.append(piece)
    return [s.strip() for s in lines if s.strip()]


def subtitle_cues(tr: Transcript, cjk_chars: int = 32, latin_chars: int = 84) -> list[Segment]:
    """Segments cut to subtitle size (about two lines on screen). Fast-mode
    segments run 10–30 s, far too long to read as one caption, so each is split
    at clause boundaries and its time shared out by character count. A speaker
    label is shown only when the speaker changes."""
    cues: list[Segment] = []
    last_speaker = ""
    for s in tr.segments:
        text = s.text.strip()
        if not text:
            continue
        limit = cjk_chars if _cjk_heavy(text) else latin_chars
        parts = _split_long(text, limit)
        total = sum(len(p) for p in parts) or 1
        span = max(s.end - s.start, 0.5 * len(parts))
        t = s.start
        for i, p in enumerate(parts):
            dur = span * len(p) / total
            label = ""
            if i == 0 and s.speaker and s.speaker != last_speaker:
                label = f"{tr.label(s.speaker)}: "
            cues.append(Segment(t, t + dur, label + p, s.speaker))
            t += dur
        if s.speaker:
            last_speaker = s.speaker
    return cues


def cues_to_srt(cues: list[Segment]) -> str:
    return "\n".join(f"{i}\n{srt_time(c.start)} --> {srt_time(max(c.end, c.start + 0.3))}\n{c.text}\n"
                     for i, c in enumerate(cues, 1))


def cues_to_vtt(cues: list[Segment]) -> str:
    return "WEBVTT\n\n" + "\n".join(
        f"{srt_time(c.start, '.')} --> {srt_time(max(c.end, c.start + 0.3), '.')}\n{c.text}\n" for c in cues)


_SENTENCE_END = "。！？!?."
_NO_SPACE_BEFORE = ",.;:!?%)]}'’”，。！？；：、"


def _glue(prev: str, word: str, cjk: bool) -> str:
    if not prev:
        return word
    if word[:1] in _NO_SPACE_BEFORE:
        return prev + word
    latin = prev[-1:].isascii() and prev[-1:].isalnum() and word[:1].isascii() and word[:1].isalnum()
    return prev + (" " if latin or not cjk else "") + word


_CJK_BREAK_AFTER = "的了是在和与及也就都还又而但把被让给对从向着过吧呢吗啊呀嘛"
_CJK_NO_BREAK_BEFORE = "的了着过们吧呢吗啊呀嘛，。！？；：、）》」』"


def _two_lines(text: str, limit: int, cjk: bool) -> str:
    """Break a cue longer than one line (half of ``limit``) near its middle:
    at a space for Latin text, after a comma for Chinese if one is close."""
    if len(text) <= limit // 2:
        return text
    mid = len(text) // 2
    if cjk:
        line = max(limit // 2, mid)
        marks = [i + 1 for i, c in enumerate(text[:-1])
                 if c in _CLAUSE_END + "。" and i + 1 <= line and len(text) - i - 1 <= line]
        if not marks:
            # No punctuation near the middle: break after a function word (的, 了, 是, 在…), as Chinese
            # subtitle style does, so a word such as 篇章 is never split across the two lines.
            marks = [i for i in range(2, len(text) - 1)
                     if text[i - 1] in _CJK_BREAK_AFTER and text[i] not in _CJK_NO_BREAK_BEFORE
                     and i <= line and len(text) - i <= line]
        if not marks:
            # Never cut inside a Latin word or number embedded in Chinese.
            def latin(c: str) -> bool:
                return c.isascii() and c.isalnum()
            marks = [i for i in range(1, len(text))
                     if not (latin(text[i - 1]) and latin(text[i]))
                     and i <= line and len(text) - i <= line]
        cut = min(marks, key=lambda i: abs(i - mid)) if marks else mid
    else:
        spaces = [i for i, c in enumerate(text) if c == " "]
        if not spaces:
            return text
        cut = min(spaces, key=lambda i: abs(i - mid))
    return text[:cut].rstrip() + "\n" + text[cut:].lstrip()


def _cues_from_words(words, speaker: str, cjk: bool, limit: int, max_s: float) -> list[Segment]:
    out: list[Segment] = []
    cur: list = []

    def text_of(ws) -> str:
        s = ""
        for w in ws:
            s = _glue(s, w[2].strip(), cjk)
        return s

    def emit(ws) -> None:
        if ws:
            out.append(Segment(ws[0][0], ws[-1][1], text_of(ws), speaker))

    for w in words:
        if not str(w[2]).strip():
            continue
        while cur:
            gap = w[0] - cur[-1][1]
            too_long = w[1] - cur[0][0] > max_s or len(text_of(cur + [w])) > limit
            if not too_long and gap < 0.8:
                break
            # Cut at the last clause mark inside the cue when that leaves a
            # readable piece; otherwise between the last word and this one.
            marks = [i for i, c in enumerate(cur[:-1]) if c[2].strip()[-1:] in _CLAUSE_END + "."]
            if too_long and marks and cur[marks[-1]][1] - cur[0][0] >= 1.0:
                k = marks[-1] + 1
                emit(cur[:k])
                cur = cur[k:]
            else:
                emit(cur)
                cur = []
        cur.append(w)
        dur = cur[-1][1] - cur[0][0]
        end = w[2].strip()[-1:]
        if (end in _SENTENCE_END and dur >= 1.2) or (end in _CLAUSE_END and dur >= 0.6 * max_s):
            emit(cur)
            cur = []
    emit(cur)
    return out


def timed_cues(tr: Transcript, max_seconds: float = 7.0, cjk_chars: int = 32,
               latin_chars: int = 84) -> list[Segment]:
    """Subtitle cues of at most ``max_seconds`` and two lines, in order and
    never overlapping. Segments with word times (Apple) are cut between words,
    at punctuation or a pause where possible; the others are split at clauses
    into pieces short enough to fit, their time shared out by length."""
    cues: list[Segment] = []
    for s in tr.segments:
        text = s.text.strip()
        if not text:
            continue
        cjk = _cjk_heavy(text)
        limit = cjk_chars if cjk else latin_chars
        if s.words:
            parts = _cues_from_words(s.words, s.speaker, cjk, limit, max_seconds)
        else:
            span = max(s.end - s.start, 0.5)
            fit = max(4, int(len(text) * max_seconds / span))     # chars that fit in max_seconds
            pieces = _split_long(text, min(limit, fit))
            total = sum(len(p) for p in pieces) or 1
            parts, t = [], s.start
            for p in pieces:
                dur = span * len(p) / total
                parts.append(Segment(t, t + dur, p, s.speaker))
                t += dur
        cues.extend(Segment(c.start, c.end, _two_lines(c.text, limit, cjk), c.speaker) for c in parts)
    for i, c in enumerate(cues):
        if i:
            c.start = max(c.start, cues[i - 1].end)
        c.end = min(max(c.end, c.start + 0.3), c.start + max_seconds)
    return cues


# ── segmentation at natural pauses ───────────────────────────────────────

def segment_speech(x: np.ndarray, sr: int = SR, target: float = 15.0, max_len: float = 30.0,
                   min_gap: float = 0.30, *, keep_all: bool = False) -> list[tuple[float, float]]:
    """Cut audio into utterances at pauses. Returns (start_s, end_s) spans.

    The silence threshold adapts to the recording (noise floor × 4) so quiet
    phone memos and loud studio audio are both handled. Long stretches with no
    pause are cut at their quietest moment instead of at a hard boundary."""
    from thundertalk.core.audio_level import normalize_quiet
    x = normalize_quiet(x, sr)          # a quiet file is judged at speaking level
    n_total = len(x) / sr
    if n_total <= max_len:
        return [(0.0, n_total)] if keep_all or _has_speech(x, sr) else []
    frame = int(0.02 * sr)
    n = len(x) // frame
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    floor = float(np.percentile(rms, 10))
    # noise floor × 4, but never above a fraction of the loud passages: in a
    # recording that is nearly all speech the 10th percentile *is* speech.
    thr = max(min(floor * 4.0, 0.2 * float(np.percentile(rms, 95))), 0.004)
    silent = rms < thr
    gaps: list[tuple[int, int]] = []          # (start_frame, end_frame) of pauses >= min_gap
    i = 0
    need = int(min_gap / 0.02)
    while i < n:
        if silent[i]:
            j = i
            while j < n and silent[j]:
                j += 1
            if j - i >= need:
                gaps.append((i, j))
            i = j
        else:
            i += 1
    gaps = [g for a, b in gaps for g in _real_pauses(rms, a, b, need)]
    cuts_s = [((a + b) / 2) * 0.02 for a, b in gaps]

    spans: list[tuple[float, float]] = []

    def quiet_cut(start: float) -> float:
        """Quietest moment in the last 8 s before the length limit."""
        lo = max(int((start + 4.0) / 0.02), int((start + max_len - 8.0) / 0.02))
        hi = max(lo + 1, min(n, int((start + max_len) / 0.02)))
        return (lo + int(np.argmin(rms[lo:hi]))) * 0.02

    start = 0.0
    last_ok: Optional[float] = None
    for c in cuts_s:
        while c - start > max_len:                    # next pause is too far away
            cut = last_ok if last_ok and last_ok - start > 4.0 else quiet_cut(start)
            spans.append((start, cut))
            start, last_ok = cut, None
        if c - start >= target:
            spans.append((start, c))
            start, last_ok = c, None
        elif c - start > 1.0:
            last_ok = c
    while n_total - start > max_len:
        cut = quiet_cut(start)
        spans.append((start, cut))
        start = cut
    spans.append((start, n_total))
    # drop spans that are only silence/noise (they make recognisers hallucinate)
    out = []
    for a, b in spans:
        seg = x[int(a * sr): int(b * sr)]
        if keep_all or _has_speech(seg, sr):
            out.append((a, b))
    return out


def quiet_windows(x: np.ndarray, sr: int = SR, window: float = 35.0, search: float = 5.0,
                  step: float = 0.1) -> list[tuple[float, float]]:
    """Cut audio the way Cohere Transcribe's own splitter does: windows of ``window``
    seconds, each ending at the quietest ``step`` of its last ``search`` seconds. On two
    long English recordings (266 s) it made 17 errors in 527 words where the pause spans
    above made 22, and decoded faster. Spans with no speech are dropped."""
    size, look, hop = int(window * sr), int(search * sr), int(step * sr)
    spans, pos = [], 0
    while pos < len(x):
        end = min(pos + size, len(x))
        if end < len(x):
            end = min(range(end - look, end - hop, hop), key=lambda i: float(np.mean(x[i: i + hop] ** 2)))
        spans.append((pos / sr, end / sr))
        pos = end
    return [(a, b) for a, b in spans if _window_has_speech(x[int(a * sr): int(b * sr)], sr)]


def _window_has_speech(x: np.ndarray, sr: int = SR, part: float = 3.0) -> bool:
    """A long window counts as speech when any ``part``-second stretch of it does: judged
    whole, one short reply in 35 s of silence sits below the 95th percentile and is lost."""
    size, hop = int(part * sr), int(part * sr / 2)
    if len(x) <= size:
        return _has_speech(x, sr)
    return any(_has_speech(x[i: i + size], sr) for i in range(0, len(x) - hop, hop))


_LONG_PAUSE_FRAMES = 50          # 1 s: a longer "pause" is checked for quiet speech inside
_QUIET_FLOOR = 1e-4              # about -80 dBFS: below this a frame is silence at any level


def _real_pauses(rms: np.ndarray, a: int, b: int, need: int) -> list[tuple[int, int]]:
    """The real pauses inside the below-threshold stretch rms[a:b].

    The global threshold has a floor (0.004) and follows the loud passages, so a speaker far
    quieter than the rest (a distant voice in a meeting, clips recorded at very different
    levels) falls under it, and that sentence plus the pauses around it reads as one long
    pause whose midpoint is mid-sentence. Inside a long stretch, judge silence against the
    stretch's own floor; a stretch of steady noise stays one pause."""
    if b - a < _LONG_PAUSE_FRAMES:
        return [(a, b)]
    seg = rms[a:b]
    thr = max(4.0 * float(np.percentile(seg, 10)), _QUIET_FLOOR)
    if float(np.percentile(seg, 90)) < 3.0 * thr:
        return [(a, b)]                       # no voice inside: noise or silence throughout
    out, i, silent = [], 0, seg < thr
    while i < len(seg):
        if silent[i]:
            j = i
            while j < len(seg) and silent[j]:
                j += 1
            if j - i >= need:
                out.append((a + i, a + j))
            i = j
        else:
            i += 1
    return out


def _has_speech(x: np.ndarray, sr: int = SR) -> bool:
    if len(x) < int(0.15 * sr):
        return False
    from thundertalk.core.audio_level import normalize_quiet
    x = normalize_quiet(x, sr)
    frame = int(0.02 * sr)
    n = len(x) // frame
    if n == 0:
        return False
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    lo, hi = float(np.percentile(rms, 10)), float(np.percentile(rms, 95))
    if hi < 0.006:
        return False                       # too quiet to be speech
    if hi < 2.0 * lo:
        return False                       # steady level: hum / fan / hiss, not speech
    thr = max(0.006, min(lo * 4.0, 0.2 * hi))
    return bool(np.sum(rms > thr) >= 5)


# ── transcription ────────────────────────────────────────────────────────

def active_model_id(engine) -> str:
    """Map the engine's display/repository name back to a catalog variant."""
    from thundertalk.core.models import BUILTIN_MODELS
    if not getattr(engine, "is_loaded", False):
        return ""
    current = getattr(engine, "current_model", "") or ""
    if getattr(engine, "is_cloud", False) is True:
        return current
    path = getattr(engine, "_model_dir", "")
    for m in BUILTIN_MODELS:
        if current == m.id or (m.download_url and path == m.download_url) or Path(path).name == m.id:
            return m.id
        if current == m.name and getattr(engine, "active_backend", "") == m.backend:
            return m.id
    return ""


@contextmanager
def selected_engine(engine, model_id: str, progress=None):
    """Own an alternate engine for this job; never mutate dictation's engine."""
    from thundertalk.core.asr import AsrEngine
    from thundertalk.core.models import busy, find, get_model_path, is_downloaded
    if model_id == active_model_id(engine) or model_id == "moss-transcribe-diarize-mlx":
        # MOSS owns its model in diarize and releases Metal between tokens.
        yield engine
        return
    info = find(model_id)
    if info is None or not is_downloaded(model_id):
        raise RuntimeError("no_model")
    slot = EXTRA_MODEL.acquire(blocking=False)
    temporary = None
    # Busy from before the load until the memory policy lists the engine (loaded_model_ids()
    # sees it from then on), so the Models page can't delete it in between.
    loading = ExitStack()
    try:
        loading.enter_context(busy({model_id}))
        reason = "model_busy" if not slot else "memory"
        # Check immediately before loading, under Metal for GPU models.
        with GPU_LOCK if info.backend.startswith("mlx") else nullcontext():
            if not slot or not _has_model_headroom(info):
                if not getattr(engine, "is_loaded", False):
                    raise RuntimeError(reason)
                if progress:
                    progress(-1, reason + "_fallback")
            else:
                temporary = AsrEngine()
                if progress:
                    progress(-1, "load_model")
                temporary.load_model(get_model_path(model_id), info.family, info.backend,
                                     memory_mode=getattr(engine, "_memory_mode", "high"))
        from thundertalk.core.memory_policy import using
        with using(temporary) if temporary is not None else nullcontext():
            loading.close()
            yield temporary if temporary is not None else engine
    finally:
        loading.close()
        try:
            if temporary is not None:
                temporary.unload()
        finally:
            if slot:
                EXTRA_MODEL.release()


def transcribe_file(path: str, engine, speakers: bool = False,
                    progress: Optional[ProgressCB] = None,
                    cancel: Optional[threading.Event] = None,
                    model_id: str = "", word_times: bool = False, speaker_turns: bool = False) -> Transcript:
    """``word_times``: time every word with the forced aligner (core/align.py) after recognition,
    for engines that give none, so subtitles cut between words and JSON carries per-word times.
    ``speaker_turns``: label speakers with Nemotron diarization (core/speakers.py) whatever the
    recognizer; words are timed first when the aligner is there, so turns split at the right word."""
    try:
        with STUDIO.running():
            tr = _transcribe_selected(path, engine, speakers, progress, cancel, model_id)
            if speaker_turns and tr.has_speakers:
                speaker_turns = False                     # MOSS already labelled them
            x = None
            if speaker_turns or (word_times and any(not s.words for s in tr.segments)):
                from thundertalk.core.audio_io import decode_audio
                x = decode_audio(path, SR)
            if word_times or speaker_turns:
                from thundertalk.core import align
                if any(not s.words for s in tr.segments) and (word_times or align.ready()):
                    add_word_times(tr, path, progress, cancel, audio=x)
            if speaker_turns:
                from thundertalk.core import speakers as spk
                if progress:
                    progress(-1, "speakers")
                spk.label(tr, spk.turns(x))
                if cancel is not None and cancel.is_set():
                    raise TranscribeCancelled()
            return tr
    finally:
        from thundertalk.core.memory_policy import trim_caches
        trim_caches()


def add_word_times(tr: Transcript, path: str, progress: Optional[ProgressCB] = None,
                   cancel: Optional[threading.Event] = None, audio: Optional[np.ndarray] = None) -> None:
    from thundertalk.core import align
    from thundertalk.core.audio_io import decode_audio
    if progress:
        progress(-1, "words")
    x = audio if audio is not None else decode_audio(path, SR)

    def p(pct: int, msg: str) -> None:
        if progress:
            progress(pct, msg)
    align.add_word_times(tr, x, progress=p, cancel=cancel)
    if cancel is not None and cancel.is_set():
        raise TranscribeCancelled()


def _transcribe_selected(path, engine, speakers, progress, cancel, model_id):
    if cancel is not None and cancel.is_set():
        raise TranscribeCancelled()
    selected = model_id or ("moss-transcribe-diarize-mlx" if speakers else "")
    speakers = speakers and selected == "moss-transcribe-diarize-mlx"
    if selected and selected == active_model_id(engine) and selected != "moss-transcribe-diarize-mlx":
        tr = _transcribe_file(path, engine, False, progress, cancel)
        tr.model_id = selected
        return tr
    if selected:
        DICTATION.wait_clear(cancel, on_wait=lambda: progress and progress(-1, "yield"))
        if cancel is not None and cancel.is_set():
            raise TranscribeCancelled()
        with selected_engine(engine, selected, progress) as chosen:
            tr = _transcribe_file(path, chosen, speakers, progress, cancel,
                                  moss=selected == "moss-transcribe-diarize-mlx")
            tr.model_id = (selected if selected == "moss-transcribe-diarize-mlx"
                           else active_model_id(chosen))
        return tr
    tr = _transcribe_file(path, engine, speakers, progress, cancel)
    tr.model_id = active_model_id(engine)
    return tr


def _transcribe_file(
    path: str,
    engine,                                   # AsrEngine (active dictation model)
    speakers: bool = False,
    progress: Optional[ProgressCB] = None,
    cancel: Optional[threading.Event] = None,
    moss: bool = False,
) -> Transcript:
    """Transcribe an audio/video file.

    ``speakers=True`` uses MOSS-Transcribe-Diarize (speaker labels + timestamps);
    otherwise the active dictation model is used, segment by segment."""
    t0 = time.monotonic()

    def _check() -> None:
        if cancel is not None and cancel.is_set():
            raise TranscribeCancelled()

    def _p(pct: int, msg: str) -> None:
        if progress:
            progress(pct, msg)

    _p(3, "decode")
    x = audio_io.decode_audio(path, SR)
    duration = len(x) / SR
    _check()

    if speakers or moss:
        from thundertalk.core import diarize
        _p(10, "load_moss")
        with GPU_LOCK:
            diarize.load_model()
        _check()
        _p(25, "diarize")

        def between_tokens() -> None:
            # Called with GPU_LOCK held and generation suspended: hand the
            # GPU to a dictation, then carry on where we stopped.
            _check()
            if DICTATION.active:
                diarize.synchronize()
                GPU_LOCK.release()
                try:
                    DICTATION.wait_clear(cancel, on_wait=lambda: _p(-1, "yield"))
                finally:
                    GPU_LOCK.acquire()
                _check()
                _p(-1, "diarize")

        with GPU_LOCK:
            segs = diarize.transcribe(x, between_tokens=between_tokens)
        _check()
        if not segs:
            raise RuntimeError("no_speech")
        out = [Segment(s.start, s.end, s.text, s.speaker if speakers else "") for s in segs]
        _p(100, "done")
        return Transcript(out, duration, "MOSS-Transcribe-Diarize", time.monotonic() - t0,
                          has_speakers=any(s.speaker for s in out))

    if engine is None or not getattr(engine, "is_loaded", False):
        raise RuntimeError("no_model")
    own_window = getattr(engine, "file_window_s", 0.0)
    spans = (quiet_windows(x, SR, own_window) if own_window
             else segment_speech(x, target=FAST_TARGET_S, max_len=FAST_MAX_SPAN_S))
    if not spans:
        raise RuntimeError("no_speech")
    segs: list[Segment] = []
    total = len(spans)
    for i, (a, b) in enumerate(spans):
        pct = 8 + int(90 * i / total)

        def yield_to_dictation(pct: int = pct, i: int = i) -> None:
            _check()
            if DICTATION.wait_clear(cancel, on_wait=lambda: _p(pct, "yield")):
                _check()
                _p(pct, f"{i + 1}/{total}")

        yield_to_dictation()
        _p(pct, f"{i + 1}/{total}")
        pad = 0 if own_window else int(0.15 * SR)     # windows meet at a quiet point: nothing is said twice
        seg = x[max(0, int(a * SR) - pad): min(len(x), int(b * SR) + pad)]
        if getattr(engine, "word_timestamps", False):
            # Not autoregressive: it cannot loop, so no repetition guard.
            r = engine.recognize(seg, SR, cut_loops=False)
            text = (r.text or "").strip()
            off = max(0.0, a - pad / SR)
            words = [(round(s + off, 3), round(e + off, 3), w) for s, e, w in r.words]
            if text:
                segs.append(Segment(words[0][0] if words else a, words[-1][1] if words else b, text, words=words))
            continue
        text = decode_guarded(engine, seg, before_decode=yield_to_dictation, where=f"{a:.1f}–{b:.1f}s")
        if text:
            segs.append(Segment(a, b, text))
    if not segs:
        raise RuntimeError("no_speech")
    _p(100, "done")
    return Transcript(segs, duration, getattr(engine, "current_model", "") or "ASR", time.monotonic() - t0)


def _uses_gpu(engine) -> bool:
    """MLX shares Metal; CPU work uses only its own engine's state lock."""
    backend = getattr(engine, "active_backend", None)
    return backend is None or str(backend).startswith("mlx")


def _recognize(engine, seg: np.ndarray, before_decode=None) -> str:
    if _uses_gpu(engine):
        while True:
            with GPU_LOCK:
                # A dictation may have started while we waited for Metal.
                if not DICTATION.active:
                    r = engine.recognize(seg, SR, cut_loops=False)
                    break
            if before_decode is not None:
                before_decode()
            else:
                DICTATION.wait_clear()
    else:
        r = engine.recognize(seg, SR, cut_loops=False)
    return (r.text or "").strip()


def _join(parts: list[str]) -> str:
    out = ""
    for s in parts:
        sep = "" if not out or _ends_cjk(out) or _starts_cjk(s) else " "
        out += sep + s
    return out


def decode_guarded(engine, seg: np.ndarray, before_decode: Optional[Callable[[], None]] = None,
                   where: str = "") -> str:
    """Recognise one span, guarding against repetition loops.

    A result that looks degenerate (a phrase repeated many times in a row, or
    more speech than the span can hold) is re-decoded in ≤ 8 s pieces cut at
    pauses — loops come from long decodes and rarely survive the split. The
    pieces replace the original when it was implausibly long or repeated its
    phrase far more often than they do; a real chorus comes back as often in
    the pieces (maybe split across them), so the original is kept. Whatever
    still doesn't fit the audio is cut back at the loop."""
    dur = len(seg) / SR
    text = _recognize(engine, seg, before_decode)
    if not text or not repetition.looks_degenerate(text, dur):
        return text
    subs = (segment_speech(seg, target=REDECODE_TARGET_S, max_len=REDECODE_MAX_S, min_gap=0.15)
            if dur > REDECODE_MAX_S + 0.5 else [])
    if len(subs) >= 2:
        parts = []
        for a, b in subs:
            if before_decode is not None:
                before_decode()
            piece = _recognize(engine, seg[int(a * SR): int(b * SR)], before_decode)
            piece, cut = repetition.clean(piece, b - a)
            if cut:
                print(f"[Transcribe] {where}: piece {a:.1f}–{b:.1f}s still looped; cut back")
            if piece:
                parts.append(piece)
        redone = _join(parts)
        runs = repetition.find_runs(text)
        worst = max(runs, key=lambda r: r.count) if runs else None
        if (repetition.is_implausible(text, dur) or worst is None
                or repetition.count_phrase(redone, worst.phrase) < 0.6 * worst.count):
            print(f"[Transcribe] {where}: loop ({len(text)} chars) → re-decoded in "
                  f"{len(subs)} pieces ({len(redone)} chars)")
            return redone
        print(f"[Transcribe] {where}: repetition is real (pieces agree); kept")
        return text
    cleaned, cut = repetition.clean(text, dur)
    if cut:
        print(f"[Transcribe] {where}: loop cut back ({len(text)} → {len(cleaned)} chars)")
    return cleaned


def transcribe_link(
    url: str,
    engine,
    speakers: bool = False,
    progress: Optional[ProgressCB] = None,
    cancel: Optional[threading.Event] = None,
    on_title: Optional[Callable[[str], None]] = None,
    model_id: str = "",
    word_times: bool = False,
    speaker_turns: bool = False,
) -> Transcript:
    """Download the audio of a web link, transcribe it, delete the download.

    Progress messages: "fetch", then "download:<bytes done>:<bytes total>",
    then the same ones as ``transcribe_file``."""
    from thundertalk.core import links

    if progress:
        progress(-1, "fetch")

    def dl(pct: int, done: int, total: int) -> None:
        if progress:
            progress(pct, f"download:{done}:{total}")

    try:
        got = links.fetch_audio(url, dl, cancel, on_title)
    except links.LinkCancelled:
        raise TranscribeCancelled() from None
    try:
        tr = transcribe_file(got.path, engine, speakers=speakers, progress=progress, cancel=cancel, model_id=model_id,
                             word_times=word_times, speaker_turns=speaker_turns)
    finally:
        shutil.rmtree(got.workdir, ignore_errors=True)
    tr.title, tr.source_url, tr.expected_duration = got.title, url, got.duration
    return tr


# ── saving ───────────────────────────────────────────────────────────────

EXPORT_EXTS = {"txt": ".txt", "md": ".md", "srt": ".srt", "vtt": ".vtt", "json": ".json"}


def unique_path(path: Path) -> Path:
    """``path``, or "name (2).ext", "name (3).ext"… if it already exists."""
    if not path.exists():
        return path
    for i in range(2, 1000):
        cand = path.with_name(f"{path.stem} ({i}){path.suffix}")
        if not cand.exists():
            return cand
    return path


def save_outputs(tr: Transcript, folder: str, stem: str, formats: list[str]) -> list[str]:
    """Write ``tr`` as each format into ``folder``; never overwrites a file."""
    out: list[str] = []
    Path(folder).mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        p = unique_path(Path(folder) / f"{stem}{EXPORT_EXTS[fmt]}")
        p.write_text(tr.export(fmt), encoding="utf-8")
        out.append(str(p))
    return out
