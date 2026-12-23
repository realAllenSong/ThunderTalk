"""Opened from the disk image (or a quarantined download macOS runs from a hidden copy)?
Then permissions and updates would belong to a copy that disappears. The native window in
mover/Mover.swift moves the app into Applications and opens it. Standard library only: the
frozen app runs hand_over() before it loads anything else."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional


_OUR_IMAGE = re.compile(r"ThunderTalk \d+(\.\d+)+( \d+)?")      # "ThunderTalk 1.29.0"; a second one gets " 1"


def running_bundle() -> Optional[Path]:
    if sys.platform != "darwin" or not getattr(sys, "frozen", False):
        return None
    app = Path(sys.executable).resolve().parents[2]
    return app if app.suffix == ".app" else None


def needs_move(app: Optional[Path]) -> bool:
    """Only the two places an app cannot live. A copy kept elsewhere is the user's choice."""
    if app is None:
        return False
    s = str(app)
    return "/AppTranslocation/" in s or s.startswith("/Volumes/")


def hand_over(app: Optional[Path] = None, argv: Optional[list] = None, become=os.execv) -> None:
    """Become the mover window. Command-line use (any argument) and "Not now" start as usual."""
    app = app or running_bundle()
    argv = sys.argv if argv is None else argv
    if len(argv) > 1 or os.environ.get("THUNDERTALK_STAY") or not needs_move(app):
        return
    mover = app / "Contents/MacOS/Mover"
    if mover.is_file():
        try:
            become(str(mover), [str(mover)])
        except OSError as exc:
            print(f"[Move] {exc}")


def put_away_images(volumes: Path = Path("/Volumes"), eject=None, read_only=None) -> list[Path]:
    """Dragged in by hand, the disk image stays open on the desktop: eject ours once the app runs
    from its own place. Never forced, so an image in use stays."""
    if needs_move(running_bundle()):
        return []
    eject = eject or (lambda v: subprocess.Popen(["/usr/bin/hdiutil", "detach", str(v)], stdin=subprocess.DEVNULL,
                                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    read_only = read_only or (lambda v: bool(os.statvfs(v).f_flag & os.ST_RDONLY))
    gone = []
    try:
        for v in volumes.glob("ThunderTalk *"):
            if _OUR_IMAGE.fullmatch(v.name) and (v / "ThunderTalk.app").is_dir() and read_only(v):
                eject(v)
                gone.append(v)
    except OSError as exc:
        print(f"[Move] {exc}")
    return gone
