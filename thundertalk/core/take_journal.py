"""A dictation survives the app going away mid-take.

Until a take ended, its audio and the text already recognised lived only in
memory: quitting, an update, a crash or a kill during a two-minute dictation
lost all of it. Now each take keeps a journal on disk while it runs:

    ~/.thundertalk/recordings/in-progress/<id>.pcm    16 kHz int16, appended ~1/s
    ~/.thundertalk/recordings/in-progress/<id>.json   pid, model, language, text so far

A take that ends normally removes its journal once its History entry is
written. Any journal left by a process that is gone is an interrupted take:
on the next start it is recognised (only the part not yet recognised, when
"finish while speaking" already did the rest) and added to History, so it
shows on Home. At most the last second of audio can be lost, on a hard kill.

Files are 0600 in a 0700 folder, like saved recordings.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

SR = 16_000
FLUSH_S = 1.0
MIN_RECOVER_S = 0.5          # shorter leftovers are not worth a History entry


def journal_dir(base: Optional[Path] = None) -> Path:
    return (base or Path.home() / ".thundertalk" / "recordings") / "in-progress"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class TakeJournal:
    """One per app. ``begin`` per take, ``finish`` when its History entry exists.

    ``chunks`` returns ``(generation, list_of_chunks)`` from the recorder: the
    list only grows within a generation; a new generation (the recorder dropped
    its start-up samples) means the audio so far is replaced."""

    def __init__(self, chunks: Callable[[], tuple[int, list]], base: Optional[Path] = None) -> None:
        self._chunks = chunks
        self._dir = journal_dir(base)
        self._lock = threading.Lock()
        self._id: Optional[str] = None
        self._meta: dict = {}
        self._written = 0            # chunks already on disk
        self._gen = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ── take lifecycle (UI thread) ──
    def begin(self, take_id: str, *, model: str, language: str) -> None:
        self.stop_writing()
        with self._lock:
            try:
                self._dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                self._id = take_id
                self._written, self._gen = 0, None
                self._meta = {"v": 1, "pid": os.getpid(), "started": time.time(), "model": model,
                              "language": language, "text": "", "upto": 0, "preview": ""}
                _write_json(self._json(), self._meta)
                fd = os.open(self._pcm(), os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
                os.close(fd)
            except OSError as exc:
                print(f"[Journal] off for this take: {exc}")
                self._id = None
                return
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, args=(self._stop,), name="take-journal", daemon=True)
        self._thread.start()

    def stop_writing(self) -> None:
        """Recording ended: write what is left, keep the journal until ``finish``."""
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(3.0)
        self._thread = None
        self.flush()

    def replace_audio(self, samples: np.ndarray) -> None:
        """The recorder's final samples (with the tail it kept after the key
        came up): from here the journal holds the whole take."""
        with self._lock:
            if not self._id or samples is None:
                return
            try:
                tmp = self._pcm().with_suffix(".pcm.tmp")
                fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
                with os.fdopen(fd, "wb") as f:
                    f.write((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self._pcm())
            except OSError as exc:
                print(f"[Journal] final audio not saved: {exc}")

    @property
    def take_id(self) -> Optional[str]:
        return self._id

    def finish(self, take_id: Optional[str] = None) -> None:
        """That take is in History (or was deliberately dropped): forget it.
        No id = the current take. A take that already gave way to the next
        one (recognised after a new recording began) is removed too."""
        with self._lock:
            current = self._id
        take = take_id or current
        if not take:
            return
        if take == current:
            self.stop_writing()
            with self._lock:
                self._id = None
        for p in (self._dir / f"{take}.pcm", self._dir / f"{take}.json"):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
            except OSError as exc:
                print(f"[Journal] could not remove {p.name}: {exc}")

    @property
    def active(self) -> bool:
        return self._id is not None

    # ── text so far (any thread) ──
    def note_text(self, text: str, upto: int) -> None:
        self._update(text=text, upto=int(upto))

    def note_preview(self, text: str) -> None:
        if text and text != self._meta.get("preview"):
            self._update(preview=text)

    def _update(self, **fields) -> None:
        with self._lock:
            if not self._id:
                return
            self._meta.update(fields)
            try:
                _write_json(self._json(), self._meta)
            except OSError as exc:
                print(f"[Journal] text not saved: {exc}")

    # ── audio ──
    def _loop(self, stop: threading.Event) -> None:
        while not stop.wait(FLUSH_S):
            self.flush()

    def flush(self) -> None:
        with self._lock:
            if not self._id:
                return
            try:
                gen, chunks = self._chunks()
            except Exception:
                return
            mode = "ab"
            if gen != self._gen or len(chunks) < self._written:
                self._gen, self._written, mode = gen, 0, "wb"     # start-up samples were dropped
            new = chunks[self._written:]
            if not new and mode == "ab":
                return
            pcm = np.concatenate(new) if new else np.zeros(0, np.float32)
            data = (np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()
            try:
                with open(self._pcm(), mode) as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                self._written += len(new)
            except OSError as exc:
                print(f"[Journal] audio not saved: {exc}")

    def _json(self) -> Path:
        return self._dir / f"{self._id}.json"

    def _pcm(self) -> Path:
        return self._dir / f"{self._id}.pcm"


@dataclass
class Interrupted:
    take_id: str
    samples: np.ndarray
    text: str           # recognised before the app went away
    upto: int           # samples that text covers
    preview: str
    model: str
    language: str
    started: float
    paths: tuple[Path, Path]

    def discard(self) -> None:
        for p in self.paths:
            try:
                p.unlink()
            except OSError:
                pass


def interrupted_takes(base: Optional[Path] = None, *, alive: Callable[[int], bool] = _pid_alive) -> list[Interrupted]:
    """Journals whose process is gone, oldest first. Unreadable ones are removed."""
    d = journal_dir(base)
    out = []
    for meta_path in sorted(d.glob("*.json")) if d.is_dir() else []:
        pcm_path = meta_path.with_suffix(".pcm")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if alive(int(meta.get("pid", 0))):
                continue                                  # a running app's own take
            raw = pcm_path.read_bytes() if pcm_path.exists() else b""
            samples = np.frombuffer(raw[: len(raw) // 2 * 2], "<i2").astype(np.float32) / 32767
            out.append(Interrupted(meta_path.stem, samples, str(meta.get("text", "")),
                                   int(meta.get("upto", 0)), str(meta.get("preview", "")),
                                   str(meta.get("model", "")), str(meta.get("language", "")),
                                   float(meta.get("started", 0)), (meta_path, pcm_path)))
        except Exception as exc:
            print(f"[Journal] unreadable {meta_path.name} removed: {exc}")
            for p in (meta_path, pcm_path):
                try:
                    p.unlink()
                except OSError:
                    pass
    for tmp in d.glob("*.json.tmp") if d.is_dir() else []:
        try:
            tmp.unlink()
        except OSError:
            pass
    return sorted(out, key=lambda t: t.started)


def recover_text(take: Interrupted, decode: Optional[Callable[[np.ndarray], str]]) -> tuple[str, str]:
    """(text, how): what was recognised, plus the rest of the audio when a decoder is given."""
    done = take.text.strip()
    rest = take.samples[take.upto:] if done and 0 < take.upto <= len(take.samples) else take.samples
    if decode is not None and len(rest) >= int(MIN_RECOVER_S * SR):
        try:
            tail = (decode(rest) or "").strip()
            if tail:
                joined = f"{done} {tail}".strip() if done and done[-1:].isascii() and tail[:1].isascii() else done + tail
                return joined, "decoded"
        except Exception as exc:
            print(f"[Journal] could not recognise the rest: {type(exc).__name__}: {exc}")
    if done:
        return done, "partial"
    return take.preview.strip(), "preview"
