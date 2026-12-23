"""Opened from the disk image (or a quarantined download macOS runs from a hidden copy)?
Then permissions and updates would belong to a copy that disappears. Offer to move in."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

APPLICATIONS = Path("/Applications")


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


def move(app: Path, folder: Path = APPLICATIONS) -> Path:
    """Copy ``app`` into Applications, replacing an older copy in one step. Returns the new path."""
    target = folder / "ThunderTalk.app"
    staged = folder / f".ThunderTalk-moving-{os.getpid()}.app"
    old = folder / f".ThunderTalk-old-{os.getpid()}.app"
    try:
        subprocess.run(["/usr/bin/ditto", str(app), str(staged)], check=True, capture_output=True)
        subprocess.run(["/usr/bin/xattr", "-dr", "com.apple.quarantine", str(staged)], capture_output=True)
        if target.exists():
            target.rename(old)
        try:
            staged.rename(target)
        except OSError:
            if old.exists():
                old.rename(target)       # the version that worked goes back
            raise
    finally:
        shutil.rmtree(staged, ignore_errors=True)
        shutil.rmtree(old, ignore_errors=True)
    return target


def offer(app: Optional[Path] = None, ask=None, folder: Path = APPLICATIONS, launch=None) -> bool:
    """Ask, move and open the moved copy. True when this process should end."""
    app = app or running_bundle()
    if not needs_move(app):
        return False
    from thundertalk.core.i18n import t
    if ask is None:
        from thundertalk.ui.styled_dialog import StyledDialog

        def ask() -> bool:
            from thundertalk.core.platform_utils import activate_app
            box = StyledDialog(None, title=t("move.title"), body=t("move.body"),
                               accept_label=t("move.yes"), cancel_label=t("move.no"))
            activate_app()
            return bool(box.exec())
    if not ask():
        return False
    try:
        target = move(app, folder)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"[Move] {exc}")
        subprocess.run(["/usr/bin/open", str(folder)], capture_output=True)      # they can still drag it
        return False
    (launch or (lambda p: subprocess.Popen(
        ["/bin/sh", "-c", 'while kill -0 "$1" 2>/dev/null; do sleep 0.2; done; /usr/bin/open "$0"', str(p), str(os.getpid())],
        start_new_session=True)))(target)
    return True
