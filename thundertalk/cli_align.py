"""`thundertalk align AUDIO --text "…" --out OUT`: time a known text to its audio, word by word.

For a voice-over's own script, a speech you have the text of, or lyrics: the subtitles are the text
exactly, with times from Qwen3-ForcedAligner (``models download qwen3-forced-aligner``, 1.3 GB,
Apache-2.0). ``.json`` gets every word with start/end; ``.srt`` / ``.vtt`` get subtitle cues cut on
words; ``.txt`` the text. Up to about 5 minutes of audio per call; for longer recordings use
``transcribe --word-times`` (ThunderTalk ASR, then the aligner per segment).
"""
from __future__ import annotations

from pathlib import Path


def add_parser(sub) -> None:
    p = sub.add_parser("align", help="time a known text (script, lyrics) to its audio, word by word")
    p.add_argument("input", help="audio or video file")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--text")
    src.add_argument("--text-file")
    p.add_argument("--out", required=True, help="output .json (words), .srt, .vtt or .txt")
    p.add_argument("--language", default="auto", help="auto (default), zh, en, yue, ja, ko, fr, de, it, pt, ru, es")


def cmd_align(a, out) -> dict:
    import time

    from thundertalk import cli
    from thundertalk.cli import CliError
    from thundertalk.core import align, audio_io
    from thundertalk.core.transcribe import Segment, Transcript
    src = Path(a.input).expanduser()
    if not src.is_file():
        raise CliError("not_found", f"Audio not found: {src}")
    text = a.text if a.text is not None else Path(a.text_file).expanduser().read_text("utf-8")
    # one line: newlines in a script become spaces (Chinese keeps its own spacing)
    text = text.strip() if align.language_for(text, a.language) == "Chinese" else " ".join(text.split())
    if not text:
        raise CliError("bad_args", "The text is empty")
    dest = Path(a.out).expanduser().resolve()
    fmt = dest.suffix.lower().lstrip(".")
    if fmt not in ("json", "srt", "vtt", "txt"):
        raise CliError("bad_args", "--out must end in .json, .srt, .vtt or .txt")
    if not align.ready():
        raise CliError("no_model", f"Word timing needs the aligner: thundertalk models download {align.ID}")
    t0 = time.monotonic()
    try:
        x = audio_io.decode_audio(str(src), align.SR)
    except audio_io.AudioDecodeError as exc:
        raise CliError("decode", str(exc)) from exc
    duration = len(x) / align.SR
    out.stage("align")
    with cli.model_slot(out, heavy=True):
        try:
            words = align.align(x, text, a.language)
        except align.AlignError as exc:
            raise CliError(exc.code, exc.detail or str(exc)) from exc
    if not words:
        raise CliError("no_speech", "Nothing could be aligned")
    tr = Transcript([Segment(words[0][0], words[-1][1], text, words=words)], duration, "Qwen3-ForcedAligner",
                    time.monotonic() - t0)
    body, entries = cli.export_transcript(tr, fmt)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(body, "utf-8")
    out.progress(1.0)
    return dict(output=str(dest), format=fmt, duration=round(duration, 2), words=len(words), entries=entries,
                language=align.language_for(text, a.language), seconds=round(time.monotonic() - t0, 2))
