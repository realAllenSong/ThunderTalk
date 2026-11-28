"""`thundertalk sfx "PROMPT" --out OUT.wav`: a sound effect from a short description.

Two engines: ``fast`` = Stable Audio 3 small-sfx (Stability AI; 44.1 kHz stereo, ~0.3 s a
take; ``models download stable-audio-3-sfx --accept-license``, ~3.4 GB, Stability AI
Community License + Gemma Terms of Use) and ``best`` = MOSS-SoundEffect v2 (OpenMOSS,
Apache-2.0; 48 kHz mono, follows the prompt more closely, ~45-60 s a take;
``models download moss-sfx``, ~6.4 GB). ``auto`` uses fast when downloaded.
``--variants N`` writes OUT-1.wav … OUT-N.wav (different seeds) to pick from.
"""
from __future__ import annotations

from pathlib import Path


def add_parser(sub) -> None:
    p = sub.add_parser("sfx", help="a sound effect from a description (Stable Audio 3)")
    p.add_argument("prompt", help='what it should sound like, in English ("a glass shatters on a tile floor")')
    p.add_argument("--out", required=True, help="output .wav (with --variants: OUT-1.wav, OUT-2.wav, …)")
    p.add_argument("--seconds", type=float, default=3.0, help="length, up to 30 (default 3)")
    p.add_argument("--variants", type=int, default=1, help="how many takes to write, 1–8 (default 1)")
    p.add_argument("--engine", default="auto", help="auto (default), fast (Stable Audio 3) or best (MOSS)")
    p.add_argument("--steps", type=int, help="sampling steps, 1–100 (default 8 fast, 30 best)")
    p.add_argument("--seed", type=int)


def cmd_fx(a, out) -> dict:
    """``thundertalk fx IN --effect NAME --out OUT``: plain signal processing, instant."""
    from thundertalk.cli import CliError
    from thundertalk.core import audio_io, voice_fx
    src = Path(a.input).expanduser()
    if not src.is_file():
        raise CliError("not_found", f"Audio not found: {src}")
    dest = Path(a.out).expanduser().resolve()
    try:
        if src.suffix.lower() == ".wav":
            x, sr = audio_io.read_wav(str(src))
        else:
            sr = 48000
            x = audio_io.decode_audio(str(src), sr)
        y = voice_fx.apply(x, sr, a.effect)
        dest.parent.mkdir(parents=True, exist_ok=True)
        audio_io.export_audio(str(dest), y, sr)
    except audio_io.AudioDecodeError as exc:
        raise CliError("ffmpeg_missing" if str(exc) == "ffmpeg_missing" else "failed", str(exc)) from exc
    out.progress(1.0)
    return {"output": str(dest), "effect": a.effect, "duration": round(len(y) / sr, 2), "sample_rate": sr}


def cmd_sfx(a, out) -> dict:
    from thundertalk.cli import CliError
    from thundertalk.core import sfx
    dest = Path(a.out).expanduser().resolve()
    if dest.suffix.lower() != ".wav":
        raise CliError("bad_args", "--out must end in .wav")
    try:
        engine = sfx.resolve(a.engine)
    except sfx.SfxError as exc:
        raise CliError(exc.code, exc.detail) from None
    if not sfx.ready(engine):
        how = ("models download stable-audio-3-sfx --accept-license (~3.4 GB). " + sfx.LICENSE_NOTE["en"]
               if engine == sfx.ID else "models download moss-sfx (~6.4 GB, Apache-2.0).")
        raise CliError("no_model", "Download it first: thundertalk " + how)
    dest.parent.mkdir(parents=True, exist_ok=True)

    def event(e):
        if e[0] == "stage":
            out.stage(e[1])
        elif e[0] == "progress":
            out.progress(e[1])
        elif e[0] == "waiting_memory":
            out.emit(type="stage", label="waiting_for_memory", free_percent=e[1])
    try:
        result = sfx.generate(a.prompt, str(dest), seconds=a.seconds, variants=a.variants, steps=a.steps,
                              seed=a.seed, engine=engine, on_event=event)
    except sfx.SfxError as exc:
        raise CliError(exc.code, exc.detail or exc.code) from None
    out.progress(1.0)
    return result
