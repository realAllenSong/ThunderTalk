"""`thundertalk sfx "PROMPT" --out OUT.wav`: a sound effect from a short description.

Stable Audio 3 small-sfx (Stability AI) on MLX: 44.1 kHz stereo, up to 30 s,
about 0.3 s per take. ``--variants N`` writes OUT-1.wav … OUT-N.wav (different
seeds) to pick from. Needs ``models download stable-audio-3-sfx --accept-license``
first (~3.4 GB; Stability AI Community License + Gemma Terms of Use).
"""
from __future__ import annotations

from pathlib import Path


def add_parser(sub) -> None:
    p = sub.add_parser("sfx", help="a sound effect from a description (Stable Audio 3)")
    p.add_argument("prompt", help='what it should sound like, in English ("a glass shatters on a tile floor")')
    p.add_argument("--out", required=True, help="output .wav (with --variants: OUT-1.wav, OUT-2.wav, …)")
    p.add_argument("--seconds", type=float, default=3.0, help="length, up to 30 (default 3)")
    p.add_argument("--variants", type=int, default=1, help="how many takes to write, 1–8 (default 1)")
    p.add_argument("--steps", type=int, default=8, help="sampling steps, 1–50 (default 8)")
    p.add_argument("--seed", type=int)


def cmd_sfx(a, out) -> dict:
    from thundertalk.cli import CliError
    from thundertalk.core import sfx
    dest = Path(a.out).expanduser().resolve()
    if dest.suffix.lower() != ".wav":
        raise CliError("bad_args", "--out must end in .wav")
    if not sfx.ready():
        raise CliError("no_model", "Download it first: thundertalk models download stable-audio-3-sfx "
                                   "--accept-license (~3.4 GB). " + sfx.LICENSE_NOTE["en"])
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
                              seed=a.seed, on_event=event)
    except sfx.SfxError as exc:
        raise CliError(exc.code, exc.detail or exc.code) from None
    out.progress(1.0)
    return {"engine": sfx.ID, **result}
