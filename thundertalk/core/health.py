"""What happened on a Mac we cannot see: a small local log of starts, freezes, crashes and quits.

~/.thundertalk/logs/app.log    one JSON line per event: versions, chip, durations, exception types and code lines
~/.thundertalk/logs/freeze.log what every thread was doing when the app froze or crashed (code lines only)
Never dictated text, audio, file names or device names. Nothing is sent anywhere; "Export diagnostics"
puts the files in one zip for the user to pass on. Settings > Enable Logging turns it off.
"""

from __future__ import annotations

import faulthandler
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path

FREEZE_S = 6.0            # the window has not answered for this long: note what every thread is doing
BEAT_MS = 1000
SYSTEM_REPORTS = Path("/Library/Logs/DiagnosticReports")
_MAX = 400_000

_state: dict = {"on": False, "file": None, "timer": None, "beat": 0.0, "mark": None}


def folder() -> Path:
    return Path.home() / ".thundertalk" / "logs"


def _open_private(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > _MAX:
        os.replace(path, path.with_name(path.name + ".1"))
    fd = os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
    os.fchmod(fd, 0o600)
    return os.fdopen(fd, "a", encoding="utf-8")


def event(name: str, **fields) -> None:
    if not _state["on"]:
        return
    try:
        with _open_private(folder() / "app.log") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(), "event": name, **fields},
                               ensure_ascii=False) + "\n")
    except OSError:
        pass                                  # a full disk must never stop a dictation


def _sysctl(name: str) -> str:
    try:
        return subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def machine() -> dict:
    from thundertalk import __version__
    out = {"app": __version__, "os": platform.mac_ver()[0] or platform.platform(), "arch": platform.machine()}
    if sys.platform == "darwin":
        out.update(chip=_sysctl("machdep.cpu.brand_string"), model=_sysctl("hw.model"),
                   ram_gb=round(int(_sysctl("hw.memsize") or 0) / 2 ** 30))
    return out


def _where(tb) -> list[str]:
    return [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in traceback.extract_tb(tb)[-12:]]


def _hook_exceptions() -> None:
    """Type and code lines only: an exception's own words can quote the user's text or a path."""
    main, thread = sys.excepthook, threading.excepthook

    def on_main(kind, value, tb):
        event("exception", type=kind.__name__, where=_where(tb))
        main(kind, value, tb)

    def on_thread(args):
        if args.exc_type is not SystemExit:
            event("exception", type=args.exc_type.__name__, where=_where(args.exc_traceback),
                  thread=args.thread.name if args.thread else "")
        thread(args)
    sys.excepthook, threading.excepthook = on_main, on_thread


def start(enabled: bool) -> None:
    """Call once, before the window is built."""
    if not enabled or _state["on"]:
        return
    _state["on"] = True
    mark = _state["mark"] = folder() / "running.json"
    try:
        old = json.loads(mark.read_text(encoding="utf-8"))
        event("last_run_did_not_quit", app=old.get("app"), started=old.get("started"))   # crash, force quit, power cut
    except (OSError, ValueError):
        pass
    event("start", **machine())
    try:
        from thundertalk import __version__
        with _open_private(mark) as f:
            f.truncate(0)
            f.write(json.dumps({"app": __version__, "pid": os.getpid(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}))
        _state["file"] = _open_private(folder() / "freeze.log")
        _state["file"].write(f"\n== {time.strftime('%Y-%m-%d %H:%M:%S')} pid {os.getpid()} {__version__}\n")
        _state["file"].flush()
        faulthandler.enable(_state["file"], all_threads=True)
    except (OSError, ValueError, RuntimeError):
        _state["file"] = None
    _hook_exceptions()


def watch(parent=None) -> None:
    """Note every freeze of the window. The dump comes from a C thread, so it works even while the
    frozen code holds Python's lock."""
    if not _state["on"] or _state["timer"] is not None:
        return
    from PySide6.QtCore import QTimer
    timer = _state["timer"] = QTimer(parent)
    timer.timeout.connect(beat)
    _state["beat"] = 0.0
    timer.start(BEAT_MS)
    beat()


def beat() -> None:
    now, last = time.monotonic(), _state["beat"]           # stands still while the Mac sleeps
    _state["beat"] = now
    if last and now - last > FREEZE_S:
        event("froze", seconds=round(now - last, 1))
    if _state["file"] is not None:
        faulthandler.dump_traceback_later(FREEZE_S, repeat=False, file=_state["file"])


def quitting() -> None:
    """The app is leaving in good order."""
    if not _state["on"]:
        return
    if _state["timer"] is not None:
        try:
            _state["timer"].stop()
        except RuntimeError:                  # Qt has already taken it apart, with the app
            pass
        _state["timer"] = None
    faulthandler.cancel_dump_traceback_later()
    event("quit")
    try:
        _state["mark"].unlink(missing_ok=True)
    except OSError:
        pass


def _report_folders() -> list[Path]:
    """Crashes land in the user's folder; hangs, CPU and disk reports in the system-wide one."""
    mine = Path.home() / "Library/Logs/DiagnosticReports"
    return [mine, mine / "Retired", SYSTEM_REPORTS]


def _report_name(name: str) -> str:
    """macOS puts the Mac's name in it ("Anna's-MacBook"); keep the time and the kind."""
    when = re.search(r"\d{4}-\d{2}-\d{2}-\d{6}", name)
    kind = re.search(r"(\.\w+_resource)?\.\w+$", name)
    return f"ThunderTalk-{when[0] if when else 'report'}{kind[0] if kind else ''}"


def export(settings, to: Path | None = None) -> Path:
    """One zip on the Desktop: the logs above, the audio log, macOS's own reports of ThunderTalk
    (crashes, hangs, heavy use), this Mac's model and a few settings. No text, recordings, history or keys."""
    to = to or Path.home() / "Desktop"
    out = to / f"ThunderTalk-diagnostics-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    keep = ("active_model_id", "press_mode", "hotkey", "memory_mode", "live_preview", "finish_while_speaking",
            "my_voice_only", "launch_at_startup", "silent_launch", "close_action", "mute_speakers", "overlay_position",
            "recording_volume_percent", "last_run_version", "log_enabled")
    info = {"machine": machine(), "settings": {k: settings.get(k) for k in keep}}
    found = [p for d in _report_folders() if d.is_dir() for p in d.glob("ThunderTalk*")
             if p.suffix in (".ips", ".hang", ".spin", ".diag")]
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("info.json", json.dumps(info, ensure_ascii=False, indent=1))
        for p in sorted(folder().glob("*.log*")):
            z.write(p, f"logs/{p.name}")
        for n, p in enumerate(found[:20], 1):
            try:                               # system-wide reports can be closed to a non-admin account
                z.write(p, f"crash-reports/{n:02}-{_report_name(p.name)}")
            except OSError:
                continue
    return out
