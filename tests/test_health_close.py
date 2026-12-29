"""Closing the window, the hidden menu bar icon, and the log of freezes and crashes."""
import json
import os
import subprocess
import sys
import textwrap
import time
import types
import zipfile
from pathlib import Path

import pytest

from thundertalk.core import health, platform_utils


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(health, "_state", {"on": False, "file": None, "timer": None, "beat": 0.0, "mark": None})
    hooks = sys.excepthook, health.threading.excepthook
    yield tmp_path
    health.faulthandler.cancel_dump_traceback_later()
    health.faulthandler.disable()
    sys.excepthook, health.threading.excepthook = hooks


def _events(home):
    return [json.loads(x) for x in (home / ".thundertalk/logs/app.log").read_text().splitlines()]


def _window(monkeypatch, action, seen):
    from thundertalk.ui import main_window
    calls = []
    monkeypatch.setattr(platform_utils, "menu_bar_icon_visible", lambda: seen)
    monkeypatch.setattr(platform_utils, "deactivate_app", lambda: calls.append("dock icon gone"))
    monkeypatch.setattr(main_window, "quit_app", lambda: calls.append("quit"))
    me = types.SimpleNamespace(hide=lambda: calls.append("hidden"), _settings={"close_action": action})
    main_window.MainWindow.closeEvent(me, types.SimpleNamespace(ignore=lambda: None))
    return calls


@pytest.mark.parametrize("action,seen,expected", [
    ("menu_bar", True, ["hidden", "dock icon gone"]),
    ("menu_bar", False, ["hidden"]),                       # notch or macOS setting: the Dock icon stays
    ("dock", True, ["hidden"]),
    ("dock", False, ["hidden"]),
    ("quit", True, ["hidden", "quit"]),
])
def test_closing_the_window(monkeypatch, action, seen, expected):
    assert _window(monkeypatch, action, seen) == expected


def test_a_run_that_never_quit_is_noted(home):
    health.start(True)
    health._state.update(on=False)                         # crashed: no quitting()
    health.start(True)
    health.quitting()
    health._state.update(on=False)
    health.start(True)
    names = [e["event"] for e in _events(home)]
    assert names == ["start", "last_run_did_not_quit", "start", "quit", "start"]
    assert (home / ".thundertalk/logs/app.log").stat().st_mode & 0o777 == 0o600


def test_logging_off_writes_nothing(home):
    health.start(False)
    health.event("x")
    health.quitting()
    assert not (home / ".thundertalk").exists()


def test_exception_words_stay_out_of_the_log(home, monkeypatch):
    monkeypatch.setattr(sys, "excepthook", lambda *_: None)
    health.start(True)
    try:
        raise ValueError("my dictated secret")
    except ValueError as exc:
        sys.excepthook(ValueError, exc, exc.__traceback__)
    raw = (home / ".thundertalk/logs/app.log").read_text()
    assert "ValueError" in raw and "secret" not in raw


def test_a_freeze_is_noted_with_the_code_that_froze(home, monkeypatch):
    monkeypatch.setattr(health, "FREEZE_S", 0.2)
    health.start(True)

    def stuck_here():
        time.sleep(0.5)
    health.beat()
    stuck_here()
    health.beat()
    assert _events(home)[-1]["event"] == "froze"
    assert "stuck_here" in (home / ".thundertalk/logs/freeze.log").read_text()


def test_export_has_logs_and_crash_reports_only(home, monkeypatch):
    (home / "Desktop").mkdir()
    reports = home / "Library/Logs/DiagnosticReports"
    reports.mkdir(parents=True)
    (reports / "ThunderTalk-2026-12-26-005333.ips").write_text("{}")
    system = home / "system"
    system.mkdir()
    monkeypatch.setattr(health, "SYSTEM_REPORTS", system)
    (system / "ThunderTalk_2026-12-25-014324_Annas-MacBook.cpu_resource.diag").write_text("cpu")
    closed = system / "ThunderTalk_2026-12-25-014325_Annas-MacBook.hang"
    closed.write_text("no permission")
    closed.chmod(0)
    (reports / "Other-2026.ips").write_text("{}")
    health.start(True)
    (home / ".thundertalk/history.jsonl").write_text("private")
    out = health.export({"cleanup_api_key": "sk-1", "hotwords": ["Allen"], "close_action": "dock"})
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        info = z.read("info.json").decode()
    assert "logs/app.log" in names
    assert sorted(n.split("-", 2)[2] for n in names if n.startswith("crash-reports/")) == [
        "ThunderTalk-2026-12-25-014324.cpu_resource.diag", "ThunderTalk-2026-12-26-005333.ips"]
    assert not any("Annas" in n for n in names)
    assert not any("Other" in n or "history" in n or "running" in n for n in names)
    assert "sk-1" not in info and "Allen" not in info and '"close_action": "dock"' in info


def test_leaving_finishes_background_writes_and_hooks(tmp_path):
    code = textwrap.dedent("""
        import atexit, threading, time
        from thundertalk.app import _leave
        atexit.register(lambda: print("hook"))
        threading.Thread(target=lambda: (time.sleep(.3), print("written"))).start()
        _leave(5)
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                       cwd=Path(__file__).parents[1], env={**os.environ, "HOME": str(tmp_path)})
    assert r.returncode == 5 and r.stdout.split() == ["written", "hook"]


def test_leaving_a_real_qt_app_that_watched_for_freezes(tmp_path):
    """Qt destroys the freeze timer in an exit hook, before the log is closed (1.32.0 crashed there)."""
    code = textwrap.dedent("""
        import sys
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication
        from thundertalk.app import _leave
        from thundertalk.core import health
        app = QApplication([])
        health.start(True)
        health.watch(app)
        QTimer.singleShot(50, app.quit)
        app.exec()
        _leave(5)
    """)
    env = {**os.environ, "HOME": str(tmp_path), "QT_QPA_PLATFORM": "offscreen"}
    run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60,
                         cwd=Path(__file__).parents[1])
    assert run.returncode == 5, run.stderr
    log = (tmp_path / ".thundertalk/logs/app.log").read_text()
    assert '"event": "quit"' in log and "exception" not in log
    assert not list((tmp_path / ".thundertalk/logs").glob("*running*"))


@pytest.mark.parametrize("x, rtl, visible", [
    (758, False, True), (118, False, False), (118, True, True),
    (758, True, False), (-120, True, False), (1210, False, False),
])
def test_menubar_overflow_keeps_a_dock_fallback_on_offset_screens(x, rtl, visible):
    def frame(left, width):
        return types.SimpleNamespace(origin=types.SimpleNamespace(x=left), size=types.SimpleNamespace(width=width))
    for left in (-1024, 0, 1440):
        assert platform_utils._on_status_side(frame(left + x, 38), frame(left, 1024), rtl) is visible


@pytest.mark.parametrize("major", [15, 26, 27])
def test_icon_visibility_reads_the_real_window(monkeypatch, major):
    if sys.platform != "darwin":
        pytest.skip("macOS only")
    import AppKit
    monkeypatch.setattr(platform_utils.platform, "mac_ver", lambda: (str(major), (), ""))
    from PySide6.QtGui import QGuiApplication
    monkeypatch.setattr(QGuiApplication, "platformName", staticmethod(lambda: "cocoa"))

    main = types.SimpleNamespace(frame=lambda: AppKit.NSMakeRect(0, 0, 1024, 768))

    def bar(occlusion, width=38.0, name="NSStatusBarWindow", screen=main, shown=True, x=758):
        return types.SimpleNamespace(className=lambda: name, isVisible=lambda: shown,
                                     occlusionState=lambda: occlusion, screen=lambda: screen,
                                     frame=lambda: AppKit.NSMakeRect(x, 738, width, 30))
    for windows, seen in (([bar(8194)], True), ([bar(8192)], False), ([bar(8194, 0.0)], False), ([], False),
                          ([bar(8192), bar(8194)], True), ([bar(8194, x=118)], major < 27),
                          # macOS 27: no room = "visible" but off every screen; switched off = not shown
                          ([bar(8194, screen=None)], False), ([bar(8194, shown=False)], False),
                          ([bar(8194, name="NSWindow")], False)):
        monkeypatch.setattr(AppKit, "NSApp", types.SimpleNamespace(windows=lambda w=windows: w,
                                                                  userInterfaceLayoutDirection=lambda: 0))
        assert platform_utils.menu_bar_icon_visible() is seen


def test_unknown_option_never_opens_the_app(monkeypatch, capsys):
    import sys
    import pytest
    import thundertalk
    from thundertalk import app as app_module

    def opened(*_):
        raise AssertionError("the app was opened")
    monkeypatch.setattr(app_module, "QApplication", opened)
    for option, code in (("--help", 0), ("--version", 0), ("--anything", 2)):
        monkeypatch.setattr(sys, "argv", ["ThunderTalk", option])
        with pytest.raises(SystemExit) as stop:
            app_module.main()
        assert stop.value.code == code
    assert thundertalk.__version__ in capsys.readouterr().out


def test_options_from_macos_still_open_the_app():
    from thundertalk.app import _option_answer
    for argv in ([], ["-psn_0_12345"], ["-AppleLanguages", "(en)"], ["--multiprocessing-fork", "x"]):
        assert _option_answer(argv) is None
