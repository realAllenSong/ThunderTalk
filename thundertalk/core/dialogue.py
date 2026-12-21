"""Multi-speaker dialogue voice-overs (a podcast, an interview, a sketch) in one pass:
MOSS-TTSD v1.0 (OpenMOSS, Apache-2.0) speaks a script of up to five speakers, each in a voice the user
picks from ThunderTalk's presets or their saved voices, with natural turn-taking.

Weights: mlx-community/MOSS-TTSD-v1.0-MLX-8bit (8.9 GB) and the MOSS audio tokenizer (OpenMOSS, Apache-2.0)
in float16 (3.3 GB instead of 7.1 GB; decoding the same codes: 60.5 dB SNR against float32), both pinned. The 8-bit conversion carries local-transformer fields MOSS-TTSD (a Delay model) does not have,
and quantized its audio embeddings too; the worker loads it with the original config shape and
quantizes exactly the layers that have scales.

It needs memory: measured 17.7 GB peak (MLX) on an M3 Max for ~15-19 s of dialogue, so it is offered on
Macs with 32 GB or more and runs in its own process (memory goes back to macOS when it ends).
Measured: an 18.7 s Chinese dialogue in 14.7 s, a 15.4 s English one in 9.5 s; read back by
ThunderTalk ASR the words were right and diarization found the two speakers turn by turn.
"""
from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Callable, Optional

from thundertalk.core.tts_backends.base import BackendInfo, Download

ID = "moss-ttsd"
REPO = "mlx-community/MOSS-TTSD-v1.0-MLX-8bit"
REVISION = "71218455a298c168ec093211bfa97f9e8d04148f"
DIR = "moss-ttsd-v1.0-8bit"
TOKENIZER_REPO = "Oulasong/MOSS-Audio-Tokenizer-fp16"      # OpenMOSS-Team/MOSS-Audio-Tokenizer @3cd226b in fp16
TOKENIZER_REVISION = "b5c4a8fe4838212f403214863fb019c71c1e5314"
TOKENIZER_DIR = "moss-audio-tokenizer-fp16"
MIN_MEMORY_GB = 32
RAM_NEED_MB = 19000
MAX_SPEAKERS = 5
MAX_CHARS = 4000                   # about 3-4 minutes of speech

INFO = BackendInfo(
    id=ID, name="MOSS-TTSD (dialogue)",
    blurb_en="Podcast-style dialogue for up to five speakers in one pass, each in a voice you pick. "
             "Needs a Mac with 32 GB or more; it uses about 18 GB while speaking.",
    blurb_zh="一次生成最多五人的播客式对话，每个角色用你选的音色。需要 32 GB 及以上内存的 Mac，生成时约占 18 GB。",
    languages=("chinese", "english"), supports_presets=True, supports_clone=True, needs_gpu=True,
    downloads=(
        Download("hf-dir", REPO, dest=DIR, size_mb=8890, revision=REVISION,
                 allow=("mlx-int8/*.json", "mlx-int8/*.txt", "mlx-int8/model.safetensors")),
        Download("hf-dir", TOKENIZER_REPO, dest=TOKENIZER_DIR, size_mb=3300, revision=TOKENIZER_REVISION,
                 allow=("config.json", "model-*.safetensors", "model.safetensors.index.json")),
    ),
)


class DialogueError(RuntimeError):
    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code if not detail else f"{code}: {detail}")
        self.code, self.detail = code, detail


def folder() -> Path:
    from thundertalk.core import models
    return models.get_models_dir() / DIR


def tokenizer_folder() -> Path:
    from thundertalk.core import models
    return models.get_models_dir() / TOKENIZER_DIR


def ready() -> bool:
    from thundertalk.core import speech
    return all(speech.download_ready(d) for d in INFO.downloads)


def supported() -> bool:
    from thundertalk.core import music_process
    return music_process.total_memory_mb() >= MIN_MEMORY_GB * 1024 - 512


def download(progress: Optional[Callable[[int, str], None]] = None,
             cancel: Optional[threading.Event] = None) -> None:
    from thundertalk.core import speech
    speech.download_backend(INFO, progress=progress, cancel=cancel)


# ── script ───────────────────────────────────────────────────────────────

_TAG = re.compile(r"\[(S[1-9])\]")
_LINE = re.compile(r"^\s*(?:\[([^\]\n]{1,24})\]|([^:：\n]{1,24})[:：])\s*(.+)$")


def parse_script(text: str) -> tuple[str, list[str]]:
    """The model's ``[S1] … [S2] …`` form and the speakers' own names in order of first appearance.

    Accepts ``[S1] …`` already, or one turn per line as ``Name: …`` / ``Name：…`` / ``[Name] …``
    (``S1``, ``A``, ``主持人`` …). Raises DialogueError(bad_args) for an empty script or more than
    five speakers."""
    text = (text or "").strip()
    if not text:
        raise DialogueError("bad_args", "The script is empty")
    if len(text) > MAX_CHARS:
        raise DialogueError("bad_args", f"Keep the script under {MAX_CHARS} characters")
    names: list[str] = []
    turns: list[tuple[int, str]] = []
    if _TAG.search(text) and not any(_LINE.match(ln) and not _TAG.match(ln.strip()) for ln in text.splitlines()):
        for name, said in re.findall(r"\[(S[1-9])\]\s*([^\[]+)", text):
            if name not in names:
                names.append(name)
            turns.append((names.index(name), said.strip()))
    else:
        for ln in text.splitlines():
            m = _LINE.match(ln)
            if m:
                name = (m.group(1) or m.group(2)).strip()
                if name not in names:
                    names.append(name)
                turns.append((names.index(name), m.group(3).strip()))
            elif ln.strip() and turns:                      # a wrapped line continues the turn
                i, said = turns[-1]
                turns[-1] = (i, f"{said} {ln.strip()}")
    turns = [(i, s) for i, s in turns if s]
    if not turns:
        raise DialogueError("bad_args", "Write one turn per line as  Name: what they say  (or [S1] … [S2] …)")
    if len(names) > MAX_SPEAKERS:
        raise DialogueError("bad_args", f"Up to {MAX_SPEAKERS} speakers")
    return " ".join(f"[S{i + 1}] {s}" for i, s in turns), names


def reference_for(voice_id: str) -> tuple[str, str]:
    """(wav path, exact transcript) of a voice: a preset (``<engine>:<slug>`` or ``<slug>``) or a saved
    voice (``my:<id>``)."""
    if voice_id.startswith("my:"):
        from thundertalk.core.voices import VoiceLibrary
        v = VoiceLibrary().get(voice_id[3:])
        if v is None:
            raise DialogueError("not_found", f"Saved voice not found: {voice_id}")
        if not v.ref_text.strip():
            raise DialogueError("transcript_required", f"{voice_id} has no reference transcript")
        return str(v.wav_path), v.ref_text
    from thundertalk.core.tts_backends.presets import load_presets
    slug = voice_id.split(":", 1)[1] if ":" in voice_id else voice_id
    clip = next((p for p in load_presets() if p.slug == slug), None)
    if clip is None:
        raise DialogueError("not_found", f"Unknown voice: {voice_id} (use a preset id from `voices` or my:<id>)")
    return str(clip.wav), clip.text


def assign_voices(names: list[str], voices: dict[str, str]) -> list[tuple[str, str]]:
    """References in speaker order. ``voices`` maps a speaker's name (``主持人``), its tag (``S1``) or
    its position (``1``) to a voice id; every speaker needs one."""
    refs = []
    for i, name in enumerate(names):
        vid = voices.get(name) or voices.get(f"S{i + 1}") or voices.get(str(i + 1))
        if not vid:
            raise DialogueError("bad_args", f"Pick a voice for {name} (e.g. --voice {name}=voxcpm2:warm-female-zh)")
        refs.append(reference_for(vid))
    return refs


# ── generation ───────────────────────────────────────────────────────────

def generate(script: str, out: str, voices: dict[str, str], *,
             on_event: Callable[[tuple], None] = lambda e: None,
             cancel: Optional[threading.Event] = None, seed: Optional[int] = None,
             sampling: Optional[dict] = None, stream: bool = False) -> dict:
    """Speak ``script`` into ``out`` (.wav) in the worker process; returns the result dict.
    Raises DialogueError (no_model, unsupported, bad_args, not_found, dialogue:memory…, cancelled)."""
    from thundertalk.core import music_process
    if not supported():
        raise DialogueError("unsupported", f"Dialogue needs a Mac with {MIN_MEMORY_GB} GB of memory or more")
    if not ready():
        raise DialogueError("no_model", f"Download it first: thundertalk models download {ID}")
    text, names = parse_script(script)
    refs = assign_voices(names, voices)
    job = {"model": str(folder()), "tokenizer": str(tokenizer_folder()), "text": text,
           "refs": [r[0] for r in refs], "ref_texts": [r[1] for r in refs],
           "output": str(Path(out).expanduser().resolve()), "seed": seed, "sampling": sampling or {},
           "stream": bool(stream)}
    result: dict = {}

    def relay(event):
        if event[0] == "result":
            result.update(event[1])
        else:
            on_event(event)
    try:
        status = DialogueProcess().run(job, relay, cancel or threading.Event(), ram_need_mb=RAM_NEED_MB)
    except music_process.MusicError as exc:
        raise DialogueError(exc.code.replace("music:", "dialogue:", 1), exc.detail) from None
    if status == "cancelled":
        raise DialogueError("cancelled", "Cancelled")
    result.update(speakers=names, turns=text.count("[S"))
    return result


def _process_class():
    from thundertalk.core.foley import _ResultPipe
    from thundertalk.core.music_process import MusicProcess

    class _DialogueProcess(MusicProcess):
        """The Compose/Foley process manager with the dialogue worker as the child.
        Memory counts RAM and swap together (``swap_ok``): a 19 GB job on a 36 GB Mac
        with a browser open would otherwise never start; other apps may be swapped out
        while it speaks, and it stops if the room runs out or pressure turns critical."""
        admit_wait_s = 900.0
        swap_ok = True
        critical_readings = 3

        def _spawn(self, request):
            import multiprocessing
            from thundertalk.core.dialogue_worker import _serve
            ctx = multiprocessing.get_context("spawn")
            parent, child = ctx.Pipe(duplex=False)
            self._go, self._cancel = ctx.Event(), ctx.Event()
            self._process = ctx.Process(target=_serve, args=(child, request, self._go, self._cancel),
                                        name="dialogue", daemon=True)
            try:
                self._process.start()
            except Exception:
                parent.close()
                child.close()
                self._process = None
                raise
            child.close()
            return _ResultPipe(parent)
    return _DialogueProcess


def DialogueProcess():                                      # noqa: N802 - reads like a class at call sites
    return _process_class()()


def subtitles(tagged: str, names: list[str], audio, sr: int):
    """A speaker-labelled Transcript of the finished dialogue: the script's words timed by the forced
    aligner (core/align.py), each turn a segment under its speaker's name."""
    import numpy as np

    from thundertalk.core import align
    from thundertalk.core.audio_io import resample
    from thundertalk.core.transcribe import Segment, Transcript
    turns = [(int(k) - 1, s.strip()) for k, s in re.findall(r"\[S([1-9])\]\s*([^\[]+)", tagged)]
    x = resample(np.asarray(audio, np.float32).reshape(-1), sr, align.SR)
    duration = len(x) / align.SR
    text = " ".join(s for _, s in turns)
    if duration <= align.MAX_SECONDS:
        words = list(align.align(x, text))
    else:
        words = _align_long(x, duration, [s for _, s in turns])
    segs, cursor = [], 0
    for who, said in turns:
        n = len([c for c in said if c.isalnum()])
        got, take = 0, []
        while cursor < len(words) and got < n:
            take.append(words[cursor])
            got += len([c for c in words[cursor][2] if c.isalnum()])
            cursor += 1
        if take:
            segs.append(Segment(take[0][0], take[-1][1], said, names[who], take))
    return Transcript(segs, duration, "MOSS-TTSD", has_speakers=len({s.speaker for s in segs}) > 1,
                      speaker_names={})


GROUP_SECONDS = 150.0              # turns aligned together in one pass (the aligner takes up to ~290 s)


def _align_long(x, duration: float, turns: list[str]) -> list:
    """Word times for a dialogue longer than the aligner's limit: turns go in groups of about
    GROUP_SECONDS (estimated from their share of the characters), each aligned within a window that starts
    where the previous group's last word ended, with room on both sides for a wrong estimate."""
    from thundertalk.core import align
    chars = [max(1, len([c for c in t if c.isalnum()])) for t in turns]
    per_char = duration / max(1, sum(chars))
    words, cursor, i = [], 0.0, 0
    while i < len(turns):
        j, est = i, 0.0
        while j < len(turns) and (j == i or est + chars[j] * per_char <= GROUP_SECONDS):
            est += chars[j] * per_char
            j += 1
        start = max(0.0, cursor - 1.0)
        end = duration if j >= len(turns) else min(duration, cursor + est * 1.35 + 15.0)
        end = min(end, start + align.MAX_SECONDS)
        got = align.align(x[int(start * align.SR):int(end * align.SR)], " ".join(turns[i:j]))
        shifted = [(a + start, b + start, w) for a, b, w in got]
        words.extend(shifted)
        if shifted:
            cursor = shifted[-1][1]
        i = j
    return words

