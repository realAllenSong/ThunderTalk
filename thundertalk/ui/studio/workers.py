"""Background jobs for the Studio. Each worker is a QThread with one result
signal; errors arrive as a stable code or a plain message the page can map to
a sentence in the user's language."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QThread, Signal

from thundertalk.core import audio_io, burn, links, meeting_notes, transcribe, tts, tts_verify
from thundertalk.core.llm_providers import CompletionCancelled
from thundertalk.core.models import DownloadCancelled, download_repo
from thundertalk.core.music_process import MusicError
from thundertalk.core.music_worker import MusicCancelled


def _music_code(exc: MusicError) -> str:
    if exc.code == "model_busy":
        return exc.code
    code = exc.code if exc.code.startswith("music:") else f"music:{exc.code}"
    if exc.detail and code.count(":") == 1:
        lines = [s for s in exc.detail.strip().splitlines() if s.strip()]
        code += ":" + (lines[0][:200] if lines else "")
    return code


def error_code(exc: BaseException) -> str:
    """Map an exception to a short code the UI translates (or the raw text)."""
    from thundertalk.core.dialogue import DialogueError
    if isinstance(exc, DialogueError):
        code = exc.code if exc.code.startswith("dialogue:") else f"dialogue:{exc.code}"
        return f"{code}:{exc.detail}" if code.count(":") == 1 else code
    if isinstance(exc, MusicError):
        return _music_code(exc)
    if isinstance(exc, links.LinkError):
        return f"link:{exc.code}:{exc.detail}"
    if isinstance(exc, burn.BurnError):
        return f"burn:{exc.code}:{exc.detail}"
    if isinstance(exc, meeting_notes.NotesError):
        return f"notes:{exc}"
    if isinstance(exc, audio_io.AudioDecodeError):
        return f"decode:{exc}"
    if isinstance(exc, tts.TtsModelMissing):
        return "tts_missing"
    if isinstance(exc, RuntimeError) and str(exc) in ("no_model", "no_speech", "memory", "model_busy"):
        return str(exc)
    if isinstance(exc, MemoryError):
        return "memory"
    return f"other:{exc}"


def friendly_error(code: str) -> str:
    """A sentence in the user's language for an ``error_code``."""
    from thundertalk.core.i18n import t
    if code.startswith("notes:"):
        return t(f"studio.notes.err.{code[6:]}")
    if code in ("no_speech", "no_model", "tts_missing", "memory", "model_busy"):
        return t(f"studio.err.{code}")
    for kind in ("link", "burn"):
        if code.startswith(kind + ":"):
            sub, _, detail = code[len(kind) + 1:].partition(":")
            if sub == "other" or sub == "failed":
                return t(f"studio.{kind}.err.{sub}").format(msg=detail or "?")
            return t(f"studio.{kind}.err.{sub}")
    if code.startswith("music:"):
        sub, _, detail = code[6:].partition(":")
        if sub in ("memory", "memory_low", "stalled", "worker_stopped", "load_failed", "failed", "no_asr"):
            return t(f"studio.music.err.{sub}").format(pct=detail or "?", msg=detail or "?")
    if code.startswith("dialogue:"):
        return dialogue_error(code[9:])
    if code.startswith("decode:"):
        return t("studio.err.decode").format(msg=code[7:])
    if "Chinese and English only" in code:    # LLaDA given another language
        return t("studio.err.zh_en_only")
    if "English only" in code:                # an English-only voice (Phonon) given another language
        return t("studio.err.english_only")
    return t("studio.err.other").format(msg=code[6:] if code.startswith("other:") else code)


def dialogue_error(code: str) -> str:
    """A sentence for a DialogueError code (``bad_args:<detail>``, ``memory:<pct>``…)."""
    from thundertalk.core.i18n import t
    sub, _, detail = code.partition(":")
    if sub == "bad_args":
        for needle, key in (("empty", "empty"), ("one turn per line", "format"), ("Up to", "too_many"),
                            ("Pick a voice", "voice"), ("under", "too_long")):
            if needle in detail:
                return t(f"studio.dialogue.err.{key}")
    if sub in ("not_found", "transcript_required", "unsupported", "no_model", "memory", "memory_low",
               "stalled", "worker_stopped"):
        return t(f"studio.dialogue.err.{sub}").format(pct=detail or "?")
    lines = [s for s in detail.strip().splitlines() if s.strip()]
    return t("studio.dialogue.err.failed").format(msg=(lines[0][:200] if lines else sub))


class _Worker(QThread):
    progress = Signal(int, str)          # percent (-1 = unknown), message key/text
    done = Signal(object)
    error = Signal(str)
    cancelled = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._cancel = threading.Event()

    @property
    def cancel_event(self) -> threading.Event:
        return self._cancel

    def cancel(self) -> None:
        self._cancel.set()

    def work(self):                      # pragma: no cover - overridden
        raise NotImplementedError

    def run(self) -> None:
        try:
            result = self.work()
        except (transcribe.TranscribeCancelled, tts.TtsCancelled, DownloadCancelled,
                links.LinkCancelled, burn.BurnCancelled, CompletionCancelled, MusicCancelled):
            self.cancelled.emit()
            return
        except BaseException as exc:      # noqa: BLE001 - surfaced to the UI
            import traceback
            traceback.print_exc()
            self.error.emit(error_code(exc))
            return
        self.done.emit(result)


class TranscribeWorker(_Worker):
    """One file, or one web link (``url``: downloaded first, then transcribed)."""

    titled = Signal(str)                  # the link's title, once known

    def __init__(self, path: str, engine, speakers: bool, url: str = "", model_id: str = "",
                 word_times: bool = False, speaker_turns: bool = False) -> None:
        super().__init__()
        self._model_id = model_id
        self._word_times, self._turns = word_times, speaker_turns
        self._path, self._engine, self._speakers, self._url = path, engine, speakers, url

    def work(self):
        prog = lambda p, m: self.progress.emit(p, m)      # noqa: E731
        if self._url:
            return transcribe.transcribe_link(self._url, self._engine, speakers=self._speakers, model_id=self._model_id,
                                              progress=prog, cancel=self._cancel, on_title=self.titled.emit,
                                              word_times=self._word_times, speaker_turns=self._turns)
        return transcribe.transcribe_file(self._path, self._engine, speakers=self._speakers, model_id=self._model_id,
                                          progress=prog, cancel=self._cancel, word_times=self._word_times,
                                          speaker_turns=self._turns)


class NotesWorker(_Worker):
    def __init__(self, transcript, provider, model):
        super().__init__()
        self._transcript, self._provider, self._model = transcript, provider, model

    def work(self):
        return meeting_notes.generate(self._transcript, self._provider, self._model,
                                      cancel=self._cancel, progress=self.progress.emit)


@dataclass
class BatchItem:
    source: str                           # file path or URL
    is_url: bool = False


class BatchWorker(_Worker):
    """Transcribe a queue strictly one item at a time and save each result.

    ``out_dir`` empty = next to each source file (links go to ``link_dir``).
    Items can be appended while it runs; ``cancel_item`` skips one, ``cancel``
    stops the current item and everything after it."""

    item_started = Signal(int)
    item_progress = Signal(int, int, str)          # index, percent, message
    item_titled = Signal(int, str)
    item_done = Signal(int, object, object)        # index, Transcript, saved paths
    item_failed = Signal(int, str)                 # index, error code
    item_cancelled = Signal(int)
    item_notes_failed = Signal(int, str)

    def __init__(self, items: list[BatchItem], engine, speakers: bool, formats: list[str],
                 out_dir: str = "", link_dir: str = "", notes_provider=None, notes_model: str = "", model_id: str = "", history=None,
                 word_times: bool = False, speaker_turns: bool = False) -> None:
        super().__init__()
        self._model_id = model_id
        self._word_times, self._turns = word_times, speaker_turns
        self._history = history
        self._items = list(items)
        self._lock = threading.Lock()
        self._engine, self._speakers, self._formats = engine, speakers, list(formats)
        self._out_dir = out_dir
        self._link_dir = link_dir or str(Path.home() / "Downloads")
        self._notes_provider, self._notes_model = notes_provider, notes_model
        self._skip: set[int] = set()
        self._current = -1
        self._item_cancel = threading.Event()

    def add(self, item: BatchItem) -> int:
        with self._lock:
            self._items.append(item)
            return len(self._items) - 1

    def cancel_item(self, index: int) -> None:
        if index == self._current:
            self._item_cancel.set()
        else:
            self._skip.add(index)

    def cancel(self) -> None:
        super().cancel()
        self._item_cancel.set()

    def _next(self, i: int) -> Optional[BatchItem]:
        with self._lock:
            return self._items[i] if i < len(self._items) else None

    def _save_history(self, tr: transcribe.Transcript, source: str) -> None:
        from thundertalk.core.transcript_history import TranscriptHistory
        try:
            self._history = self._history or TranscriptHistory()
            self._history.save(tr, source)
        except (OSError, ValueError, sqlite3.Error) as exc:
            # The exported files are already saved; history is a convenience copy.
            print(f"[Studio] Could not save history: {exc}")

    def work(self):
        i, ok = 0, 0
        while (item := self._next(i)) is not None:
            if self._cancel.is_set() or i in self._skip:
                self.item_cancelled.emit(i)
                i += 1
                continue
            self._current, self._item_cancel = i, threading.Event()
            if self._cancel.is_set():
                self._item_cancel.set()
            self.item_started.emit(i)
            try:
                tr = self._one(i, item)
                if self._notes_provider is not None:
                    try:
                        tr.notes = meeting_notes.generate(
                            tr, self._notes_provider, self._notes_model, cancel=self._item_cancel,
                            progress=lambda p, m: self.item_progress.emit(i, p, m))
                    except meeting_notes.NotesError as exc:
                        self.item_notes_failed.emit(i, error_code(exc))
                if self._item_cancel.is_set():
                    raise transcribe.TranscribeCancelled()
                stem = (links.safe_name(tr.title) if item.is_url else Path(item.source).stem)
                folder = self._out_dir or (self._link_dir if item.is_url else str(Path(item.source).parent))
                paths = transcribe.save_outputs(tr, folder, stem, self._formats)
                self._save_history(tr, item.source)
            except (transcribe.TranscribeCancelled, links.LinkCancelled, CompletionCancelled):
                self.item_cancelled.emit(i)
            except Exception as exc:      # noqa: BLE001 - one bad item must not stop the queue
                self.item_failed.emit(i, error_code(exc))
            else:
                ok += 1
                self.item_done.emit(i, tr, paths)
            i += 1
        self._current = -1
        return ok

    def _one(self, i: int, item: BatchItem) -> transcribe.Transcript:
        prog = lambda p, m: self.item_progress.emit(i, p, m)      # noqa: E731
        if item.is_url:
            return transcribe.transcribe_link(item.source, self._engine, speakers=self._speakers, model_id=self._model_id,
                                              progress=prog, cancel=self._item_cancel,
                                              on_title=lambda s: self.item_titled.emit(i, s), word_times=self._word_times,
                                              speaker_turns=self._turns)
        return transcribe.transcribe_file(item.source, self._engine, speakers=self._speakers, model_id=self._model_id,
                                          progress=prog, cancel=self._item_cancel, word_times=self._word_times,
                                          speaker_turns=self._turns)


class BurnWorker(_Worker):
    def __init__(self, src: str, tr: transcribe.Transcript, out: str, soft: bool) -> None:
        super().__init__()
        self._a = (src, tr, out, soft)

    def work(self):
        src, tr, out, soft = self._a
        return burn.burn(src, tr, out, soft=soft, progress=lambda p, m: self.progress.emit(p, m),
                         cancel=self._cancel)


class SynthWorker(_Worker):
    step = Signal(int, int)              # finished pieces, total pieces

    def __init__(self, text: str, voice, language: Optional[str], speed: float,
                 asr_engine=None, clone_backend: Optional[str] = None, polish: bool = False,
                 style: str = "") -> None:
        super().__init__()
        self._a = (text, voice, language, speed, clone_backend)
        self._polish, self._style = polish, style
        self._asr = asr_engine            # reads each piece back to catch skipped/garbled text

    def work(self):
        from thundertalk.core import speech
        text, voice, language, speed, clone_backend = self._a
        last = [-1]

        def prog(i: int, n: int, _seg: str) -> None:
            if i != last[0]:
                last[0] = i
                self.step.emit(i, n)

        params = tts.TtsParams(takes=speech.POLISH_TAKES) if self._polish else None
        return speech.get_engine().synthesize(text, voice, language=language, speed=speed, params=params,
                                              progress=prog, cancel=self._cancel,
                                              verifier=tts_verify.make_verifier(self._asr),
                                              clone_backend=clone_backend, style=self._style)


class PreloadWorker(_Worker):
    """Load a speech engine (and warm it up in one voice) before it's asked to
    speak. Cancelling skips whatever hasn't started; a load in progress finishes."""

    def __init__(self, backend_id: str, voice=None, language: str = "chinese") -> None:
        super().__init__()
        self.backend_id, self.voice, self.language = backend_id, voice, language

    def work(self):
        from thundertalk.core import speech
        if not speech.get_engine().preload(self.backend_id, self.voice, self.language, cancel=self._cancel):
            raise tts.TtsCancelled()
        return self.backend_id


class BackendDownloadWorker(_Worker):
    """Fetch everything a speech backend needs (HF repos and/or archives)."""

    def __init__(self, info) -> None:
        super().__init__()
        self._info = info

    def work(self):
        from thundertalk.core import speech
        speech.download_backend(self._info, lambda p, m: self.progress.emit(p, m), self._cancel)
        return self._info.id


class RepoDownloadWorker(_Worker):
    def __init__(self, repo: str, ready=None) -> None:
        super().__init__()
        self._repo, self._ready = repo, ready

    def work(self):
        download_repo(self._repo, self._ready, lambda p, m: self.progress.emit(p, m), self._cancel)
        return self._repo


class RefTranscribeWorker(_Worker):
    """Transcribe a cloning reference with the dictation model so the user only
    has to confirm the words instead of typing them."""

    def __init__(self, audio_16k: np.ndarray, engine) -> None:
        super().__init__()
        self._x, self._engine = audio_16k, engine

    def work(self):
        from thundertalk.core.gpu_lock import GPU_LOCK
        if self._engine is None or not getattr(self._engine, "is_loaded", False):
            raise RuntimeError("no_model")
        with GPU_LOCK:
            r = self._engine.recognize(self._x, 16000)
        return (r.text or "").strip()


def music_status(event: tuple) -> Optional[str]:
    """The progress line for one compose event, or None for events without one."""
    from thundertalk.core.i18n import t
    kind = event[0]
    if kind == "phase":
        return t(f"studio.music.progress.{event[1]}") if event[1] in ("load", "render", "write") else None
    if kind == "tokens":
        return t("studio.music.progress.plan").format(done=f"{event[1]:,}", total=f"{event[2]:,}")
    if kind == "step":
        return t("studio.music.progress.compose").format(done=event[1], total=event[2])
    if kind == "paused":
        return t("studio.music.progress.paused")
    if kind == "memory_low_warn":
        return t("studio.music.progress.memory_low").format(pct=event[1])
    return None


class MusicWorker(_Worker):
    """One Compose job (every take) in a disposable process. ``done`` carries the
    finished takes; each also arrives on ``take`` as soon as it is written, so a
    later cancel or error keeps it."""

    event = Signal(object)                # phase / tokens / step / paused / memory_low_warn tuples
    take = Signal(int, str, object)       # index, WAV path, sidecar dict

    def __init__(self, request, ram_need_mb: int, process=None) -> None:
        super().__init__()
        from thundertalk.core.music_process import MusicProcess
        self._request, self._ram_need_mb = request, ram_need_mb
        self._process = process or MusicProcess()
        self.takes: list[tuple[int, str, dict]] = []

    def _on_event(self, event: tuple) -> None:
        if event[0] == "take":
            _, index, path, meta = event
            self.takes.append((index, path, meta))
            self.take.emit(index, path, meta)
        else:
            self.event.emit(event)

    def work(self):
        outcome = self._process.run(self._request, self._on_event, self._cancel, ram_need_mb=self._ram_need_mb)
        if outcome == "cancelled":
            raise MusicCancelled
        return list(self.takes)


class DialogueWorker(_Worker):
    """One multi-speaker dialogue (core/dialogue.py) in its own process; ``done`` carries
    (audio, sample_rate, result dict)."""

    event = Signal(object)                # ("stage", "load"|"generate") / paused / memory_low_warn

    def __init__(self, script: str, voices: dict[str, str], stream: bool = True) -> None:
        super().__init__()
        self._script, self._voices, self._stream = script, dict(voices), stream

    def work(self):
        import tempfile

        from thundertalk.core import dialogue
        out = Path(tempfile.mkdtemp(prefix="tt-dialogue-")) / "dialogue.wav"
        try:
            res = dialogue.generate(self._script, str(out), self._voices, on_event=self.event.emit,
                                    cancel=self._cancel, stream=self._stream)
        except dialogue.DialogueError as exc:
            if exc.code == "cancelled":
                raise MusicCancelled from None
            raise
        import soundfile as sf
        audio, sr = sf.read(str(out), dtype="float32", always_2d=False)
        try:
            out.unlink()
            out.parent.rmdir()
        except OSError:
            pass
        return audio, sr, res


class LyricCheckWorker(_Worker):
    """Read a finished take after its generation process has exited."""

    def __init__(self, path: str, engine=None, meta=None) -> None:
        super().__init__()
        self._path, self._engine, self._meta = path, engine, meta

    def work(self):
        import json
        from contextlib import nullcontext

        from thundertalk.core import music_check, models
        from thundertalk.core.memory_policy import using
        from thundertalk.core.priority import DICTATION, STUDIO

        meta = self._meta if self._meta is not None else json.loads(Path(self._path).with_suffix(".json").read_text())
        if meta.get("instrumental") or not (meta.get("shown_lyrics") or meta.get("lyrics")):
            return None
        active = transcribe.active_model_id(self._engine)
        qwen = [m.id for m in models.BUILTIN_MODELS if m.family.startswith("Qwen3-ASR")]
        if active in qwen and getattr(self._engine, "is_loaded", False):
            context = nullcontext(self._engine)
        else:
            # Prefer CPU: it can coexist with dictation without a second Metal model.
            ordered = sorted(qwen, key=lambda m: m != "qwen3-asr-06b-int8")
            chosen = next((m for m in ordered if models.is_downloaded(m)), None)
            if chosen is None:
                raise MusicError("music:no_asr")
            context = transcribe.selected_engine(self._engine, chosen, self.progress.emit)

        def between():
            DICTATION.wait_clear(self._cancel)
            if self._cancel.is_set():
                raise MusicCancelled

        between()
        with STUDIO.running(), context as engine:
            # selected_engine may fall back under pressure. Do not check with an
            # unrelated recogniser, or change the resident dictation language.
            if transcribe.active_model_id(engine) not in qwen:
                raise RuntimeError("memory")
            if engine is not self._engine:
                engine.set_language(meta.get("vocal_language") or "auto")
            with using(engine):
                return music_check.check_take(Path(self._path),
                                             lambda x: engine.recognize(x, 16000).text,
                                             meta=meta, between=between)


class SoundWorker(_Worker):
    """One Studio ▸ Sound job in its own process: sound effects from a description
    (``kind="sfx"``) or sound for a video (``kind="foley"``). ``event`` relays the
    process's stage / progress / waiting_memory tuples."""

    event = Signal(object)

    def __init__(self, kind: str, **job) -> None:
        super().__init__()
        self._kind, self._job = kind, job

    def work(self):
        from thundertalk.core import foley, sfx
        mod, err = (sfx, sfx.SfxError) if self._kind == "sfx" else (foley, foley.FoleyError)
        try:
            return mod.generate(**self._job, on_event=self.event.emit, cancel=self._cancel)
        except err as exc:
            if exc.code == "cancelled":
                raise MusicCancelled() from None
            raise RuntimeError(exc.code if not exc.detail else f"{exc.code}: {exc.detail}") from None
