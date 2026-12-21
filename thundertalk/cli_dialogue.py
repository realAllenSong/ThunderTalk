"""`thundertalk dialogue --script FILE --voice NAME=VOICE … --out OUT.wav`: a multi-speaker dialogue
(podcast, interview, sketch) in one pass with MOSS-TTSD, each speaker in a voice you pick.

Script: one turn per line as ``Name: what they say`` (``主持人：…``, ``A: …``, ``[S1] …`` all work), up to
five speakers. Voices: a preset id from ``voices`` (``voxcpm2:warm-female-zh``) or ``my:<id>``, given per
speaker by name, by ``S1``/``S2`` or by position. ``--subtitles x.srt|.vtt|.json`` also writes subtitles
timed word by word and labelled with each speaker (needs the aligner).
Needs a Mac with 32 GB or more (about 18 GB while it speaks); ``models download moss-ttsd`` first.
"""
from __future__ import annotations

from pathlib import Path


def add_parser(sub) -> None:
    p = sub.add_parser("dialogue", help="a multi-speaker dialogue voice-over (MOSS-TTSD; 32 GB Macs)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--script", help="text file, one turn per line: Name: what they say")
    src.add_argument("--text", help="the script inline (use [S1] … [S2] … or newlines)")
    p.add_argument("--voice", action="append", default=[], metavar="NAME=VOICE",
                   help="voice per speaker, e.g. 主持人=voxcpm2:warm-female-zh or S2=my:abc")
    p.add_argument("--out", required=True, help="output .wav / .m4a / .mp3")
    p.add_argument("--seed", type=int, help="fixed random seed (the same script and voices then give the same take)")
    p.add_argument("--subtitles", help="also write subtitles timed word by word: .srt / .vtt (clean, for burn-in) or .json (with each line's speaker)")
    p.add_argument("--style", default="", help="accepted for symmetry with speak; MOSS-TTSD has no delivery "
                                               "direction, so it is ignored with a warning")


def cmd_dialogue(a, out) -> dict:
    import time

    from thundertalk import cli
    from thundertalk.cli import CliError
    from thundertalk.core import audio_io, dialogue
    script = a.text if a.text is not None else Path(a.script).expanduser().read_text("utf-8")
    voices = {}
    for item in a.voice:
        if "=" not in item:
            raise CliError("bad_args", f"--voice takes NAME=VOICE, got {item!r}")
        k, v = item.split("=", 1)
        voices[k.strip()] = v.strip()
    dest = Path(a.out).expanduser().resolve()
    if dest.suffix.lower() not in (".wav", ".m4a", ".mp3"):
        raise CliError("bad_args", "--out must end in .wav, .m4a or .mp3")
    style_note = ("--style ignored: MOSS-TTSD dialogue has no delivery direction (speak --engine gemini --style "
                  "does, one voice per call)") if (getattr(a, "style", "") or "").strip() else ""
    if style_note:
        import sys
        print(f"warning: {style_note}", file=sys.stderr)
    t0 = time.monotonic()
    wav = dest if dest.suffix.lower() == ".wav" else dest.with_suffix(".tmp.wav")
    out.stage("dialogue")
    try:                                     # the process manager admits it (memory, dictation), as for sfx/foley
        res = dialogue.generate(script, str(wav), voices,
                                on_event=lambda e: out.stage(e[1]) if e[0] == "stage" else None,
                                cancel=cli._cancel(), seed=a.seed)
    except dialogue.DialogueError as exc:
        raise CliError(exc.code.split(":")[0] if exc.code.startswith("dialogue:") else exc.code,
                       exc.detail or str(exc)) from exc
    x, sr = audio_io.read_wav(str(wav))
    if wav != dest:
        audio_io.export_audio(str(dest), x, sr)
        wav.unlink(missing_ok=True)
    result = {**res, "output": str(dest), "seconds": round(time.monotonic() - t0, 2)}
    if style_note:
        result["warnings"] = [*(result.get("warnings") or []), style_note]
    if a.subtitles:
        from thundertalk.core import align
        sub = Path(a.subtitles).expanduser().resolve()
        fmt = sub.suffix.lower().lstrip(".")
        if fmt not in ("srt", "vtt", "json"):
            raise CliError("bad_args", "--subtitles must end in .srt, .vtt or .json")
        if not align.ready():
            raise CliError("no_model", f"Subtitles need the aligner: thundertalk models download {align.ID}")
        tagged, names = dialogue.parse_script(script)
        out.stage("align")
        with cli.model_slot(out, heavy=True):
            tr = dialogue.subtitles(tagged, names, x, sr)
        body, _ = cli.export_transcript(tr, fmt)
        sub.write_text(body, "utf-8")
        result["subtitles"] = str(sub)
    out.progress(1.0)
    return result
