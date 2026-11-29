"""`thundertalk foley VIDEO --out OUT`: sound effects for a (silent) video.

HunyuanVideo-Foley XXL watches the clip and generates matching 48 kHz sound
(mono .wav; a stereo track in the video); ``--prompt`` steers it ("rain on a tin roof, distant thunder"). ``--out``
ending in .mp4/.mov/.m4v writes the video with the new sound (the picture is
copied, any original sound is replaced); ending in .wav writes the sound only.
``--audio-out`` adds a .wav beside a video output. Clips longer than 15 s are
done in overlapping windows. ``--fast`` uses a second-order sampler with 30
steps (about half the time, same quality in our tests). Runs on MLX. Needs
``models download hunyuanvideo-foley --accept-license`` first (7.1 GB; Tencent
Hunyuan Community License).
"""
from __future__ import annotations

from pathlib import Path

VIDEO_EXT = (".mp4", ".mov", ".m4v")


def add_parser(sub) -> None:
    p = sub.add_parser("foley", help="sound effects for a video, in sync with the picture (HunyuanVideo-Foley)")
    p.add_argument("input", help="video file")
    p.add_argument("--out", required=True, help="video with the new sound (.mp4/.mov/.m4v) or the sound alone (.wav)")
    p.add_argument("--audio-out", help="also write the sound alone as .wav")
    p.add_argument("--prompt", default="", help="what should be heard, in English (optional)")
    p.add_argument("--steps", type=int, default=50, help="denoising steps, 10–100 (default 50)")
    p.add_argument("--guidance", type=float, default=4.5, help="prompt strength (default 4.5)")
    p.add_argument("--fast", action="store_true", help="about half the time: AB2 sampler, 30 steps")
    p.add_argument("--seed", type=int)


def cmd_foley(a, out) -> dict:
    from thundertalk.cli import CliError
    from thundertalk.core import foley
    video = Path(a.input).expanduser()
    if not video.is_file():
        raise CliError("not_found", f"Video not found: {video}")
    dest = Path(a.out).expanduser().resolve()
    ext = dest.suffix.lower()
    if ext not in (*VIDEO_EXT, ".wav"):
        raise CliError("bad_args", "--out must end in .mp4, .mov, .m4v or .wav")
    audio_out = str(Path(a.audio_out).expanduser().resolve()) if a.audio_out else ""
    if audio_out and not audio_out.lower().endswith(".wav"):
        raise CliError("bad_args", "--audio-out must end in .wav")
    if not 10 <= a.steps <= foley.MAX_STEPS:
        raise CliError("bad_args", f"--steps must be 10–{foley.MAX_STEPS}")
    if not foley.ready():
        raise CliError("no_model", "Download it first: thundertalk models download hunyuanvideo-foley "
                                   "--accept-license (7.1 GB). " + foley.LICENSE_NOTE["en"])
    dest.parent.mkdir(parents=True, exist_ok=True)

    def event(e):
        kind = e[0]
        if kind == "stage":
            out.stage(e[1])
        elif kind == "progress":
            out.progress(e[1])
        elif kind == "waiting_memory":
            out.emit(type="stage", label="waiting_for_memory", free_percent=e[1])
        elif kind == "memory_low_warn":
            out.emit(type="stage", label="memory_low", free_percent=e[1])
    try:
        result = foley.generate(str(video), prompt=a.prompt, steps=a.steps, guidance=a.guidance, seed=a.seed,
                                fast=getattr(a, "fast", False),
                                video_out=str(dest) if ext in VIDEO_EXT else "",
                                audio_out=str(dest) if ext == ".wav" else audio_out, on_event=event)
    except foley.FoleyError as exc:
        raise CliError(exc.code, exc.detail or exc.code) from None
    out.progress(1.0)
    return {"engine": foley.ID, **result}
