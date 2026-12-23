"""Opened from the disk image (or a quarantined download macOS runs from a hidden copy)?
Then permissions and updates would belong to a copy that disappears. The native window in
mover/Mover.swift moves the app into Applications and opens it. Standard library only: the
frozen app runs hand_over() before it loads anything else."""
from __future__ import annotations

import fcntl
import os
import re
import subprocess
import sys
import time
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


class BusyLock:
    """Held while there is something to lose, so an installer waits instead of quitting the app
    in the middle of it (isLocked in mover/Mover.swift). The system drops it with the process."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or Path.home() / "Library/Caches/thundertalk/busy.lock"
        self._fd: Optional[int] = None

    def set(self, busy: bool) -> None:
        if busy == (self._fd is not None):
            return
        if not busy:
            os.close(self._fd)
            self._fd = None
            return
        fd = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0), 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._fd = fd
        except OSError:                       # another copy holds it (or no disk): it says busy already
            if fd is not None:
                os.close(fd)


def being_replaced(app: Path) -> bool:
    """Our installer window has its copy ready beside this app and asked it to quit."""
    try:
        return any(time.time() - p.stat().st_mtime < 900 or time.time() - p.stat().st_ctime < 900
                   for p in app.parent.glob(".ThunderTalk-moving-*.app"))
    except OSError:
        return False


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
