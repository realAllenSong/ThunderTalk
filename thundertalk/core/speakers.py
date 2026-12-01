"""Speaker labels for any recognizer: NVIDIA Nemotron-3-Diarization says who spoke when (up to 8
speakers, overlaps included), and the transcript from whichever model was used is split and labelled
to match. With word times (core/align.py) each word goes to the speaker talking at that moment, so a
segment that crosses a turn is cut at the right word; without them each segment takes the speaker
heard most during it.

Model: mlx-community/Nemotron-3-Diarization-8bit (107 MB, OpenMDW-1.1), code vendored from mlx-audio
(core/nemotron_diarization, MIT). Official: 6.40 % DER on Mandarin AliMeeting vs 11.57 for Sortformer
v2.1. Measured on an M3 Max, 5 min of a two-person Chinese interview: 0.9 s, 0.47 GB peak, and the
same speaker as MOSS-Transcribe-Diarize for 99.4 % of the 267 s where both heard speech.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from thundertalk.core.memory_policy import managed
from thundertalk.core.tts_backends.base import BackendInfo, Download

ID = "nemotron-diarization"
REPO = "mlx-community/Nemotron-3-Diarization-8bit"
REVISION = "dd8b8ce3d69a80540a7e50150e2beed1c34fee37"
DIR = "nemotron-3-diarization-8bit"
SR = 16000
THRESHOLD = 0.5
MIN_SPEAKER_S = 3.0                # a "speaker" heard for less than this (or < 5 % of the speech) is a mistake
MIN_SPEAKER_SHARE = 0.05

INFO = BackendInfo(
    id=ID, name="Nemotron-3-Diarization (speaker labels)",
    blurb_en="Who spoke when, for any speech model: labels transcripts with speakers (NVIDIA).",
    blurb_zh="判断谁在什么时候说话，可配合任意识别模型给转写标注说话人（NVIDIA）。",
    languages=(), supports_presets=False, supports_clone=False, needs_gpu=True,
    downloads=(Download("hf-dir", REPO, dest=DIR, size_mb=110, revision=REVISION,
                        allow=("config.json", "model.safetensors")),),
)


class SpeakersError(RuntimeError):
    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code if not detail else f"{code}: {detail}")
        self.code, self.detail = code, detail


def folder() -> Path:
    from thundertalk.core import models
    return models.get_models_dir() / DIR


def ready() -> bool:
    from thundertalk.core import speech
    return all(speech.download_ready(d) for d in INFO.downloads)


def download(progress: Optional[Callable[[int, str], None]] = None,
             cancel: Optional[threading.Event] = None) -> None:
    from thundertalk.core import speech
    speech.download_backend(INFO, progress=progress, cancel=cancel)


class Diarizer:
    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()

    def load(self) -> None:
        if self._model is not None:
            return
        if not ready():
            raise SpeakersError("no_model", f"speaker labels need {ID}: thundertalk models download {ID}")
        import thundertalk.core.nemotron_diarization as vendored
        # mlx-audio's loader finds model code by module name; ours is newer than the installed package
        sys.modules.setdefault("mlx_audio.vad.models.nemotron_diarization", vendored)
        from mlx_audio.vad.utils import load_model
        self._model = load_model(str(folder()), strict=True)

    def unload(self) -> None:
        self._model = None
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass

    @managed(release="unload")
    def turns(self, audio: np.ndarray) -> list[tuple[float, float, str]]:
        """(start_s, end_s, "S01"…) for mono 16 kHz audio, speakers numbered by first appearance."""
        from thundertalk.core.gpu_lock import GPU_LOCK
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if not len(audio):
            return []
        with self._lock, GPU_LOCK:
            self.load()
            res = self._model.generate(audio, sample_rate=SR, threshold=THRESHOLD)
        raw = sorted((float(s.start), float(s.end), int(s.speaker)) for s in res.segments)
        order: dict[int, str] = {}
        for _, _, k in raw:
            order.setdefault(k, f"S{len(order) + 1:02d}")
        return [(a, b, order[k]) for a, b, k in raw if b > a]


DIARIZER = Diarizer()


def turns(audio: np.ndarray) -> list[tuple[float, float, str]]:
    return DIARIZER.turns(audio)


def _who(turns_: list, a: float, b: float) -> str:
    """The speaker heard most in [a, b]; for an instant, the nearest turn."""
    best, overlap = "", 0.0
    for s, e, k in turns_:
        o = min(b, e) - max(a, s)
        if o > overlap:
            best, overlap = k, o
    if best:
        return best
    mid = (a + b) / 2
    near = min(turns_, key=lambda t: 0 if t[0] <= mid <= t[1] else min(abs(mid - t[0]), abs(mid - t[1])),
               default=None)
    return near[2] if near else ""


def label(tr, turns_: list[tuple[float, float, str]]) -> None:
    """Split and label ``tr`` (a core.transcribe.Transcript) by speaker turns, in place."""
    from thundertalk.core.transcribe import Segment, _cjk_heavy, _glue
    if not turns_:
        return
    out = []
    for seg in tr.segments:
        if not seg.words:
            out.append(Segment(seg.start, seg.end, seg.text, _who(turns_, seg.start, seg.end), []))
            continue
        groups: list[list] = []
        for w in seg.words:
            k = _who(turns_, w[0], w[1])
            if groups and groups[-1][0] == k:
                groups[-1][1].append(w)
            else:
                groups.append([k, [w]])
        cjk = _cjk_heavy(seg.text)
        for k, ws in groups:
            text = ""
            for w in ws:
                text = _glue(text, str(w[2]).strip(), cjk)
            out.append(Segment(ws[0][0], ws[-1][1], text, k, list(ws)))
    tr.segments = _fold_stray_speakers(out)
    tr.has_speakers = len({s.speaker for s in tr.segments if s.speaker}) > 1
    if not tr.has_speakers:                              # one voice: no labels, same as before
        for s in tr.segments:
            s.speaker = ""


def _fold_stray_speakers(segs: list) -> list:
    """Give the segments of a speaker heard only briefly (diarization noise on a monologue: a laugh,
    music, a change of microphone) to the speaker next to them, then renumber by first appearance."""
    talk: dict[str, float] = {}
    for s in segs:
        if s.speaker:
            talk[s.speaker] = talk.get(s.speaker, 0.0) + max(0.0, s.end - s.start)
    total = sum(talk.values())
    stray = {k for k, v in talk.items() if v < MIN_SPEAKER_S or v < MIN_SPEAKER_SHARE * total}
    if stray and len(stray) < len(talk):
        for i, s in enumerate(segs):
            if s.speaker in stray:
                prev = next((segs[j].speaker for j in range(i - 1, -1, -1) if segs[j].speaker not in stray), "")
                nxt = next((segs[j].speaker for j in range(i + 1, len(segs)) if segs[j].speaker not in stray), "")
                s.speaker = prev or nxt
    order: dict[str, str] = {}
    for s in segs:
        if s.speaker:
            s.speaker = order.setdefault(s.speaker, f"S{len(order) + 1:02d}")
    return segs
