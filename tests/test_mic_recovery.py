"""A microphone CoreAudio never gives back (ui/mic_recovery.py): told, and freed by a restart that loses nothing."""
import os
import pathlib
import subprocess
import sys
import time

import pytest
from PySide6.QtWidgets import QApplication

from thundertalk.core import i18n_extra
from thundertalk.ui import mic_recovery as mr


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class App:
    def __init__(self, **state):
        self.stuck, self.busy, self.window, self.path, self.clock = 0.0, False, False, pathlib.Path("/A/T.app"), 1_000_000.0
        self.said, self.reopened, self.quits, self.logged, self.values = [], [], 0, [], {}
        self.__dict__.update(state)
        self.r = mr.MicRecovery(self, say=self.said.append, window_open=lambda: self.window, quit_app=self._quit,
                                log=lambda *a, **k: self.logged.append(a[0]), stuck=lambda: self.stuck,
                                busy=lambda: self.busy, app_path=lambda: self.path,
                                reopen=self.reopened.append, now=lambda: self.clock)

    def _quit(self):
        self.quits += 1

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value):
        self.values[key] = value

    def wait(self, qapp):
        end = time.monotonic() + 1.8
        while time.monotonic() < end:
            qapp.processEvents()
            time.sleep(0.01)


def test_all_well_does_nothing_and_the_key_dictates(qapp):
    a = App()
    a.r.check()
    assert a.r.hotkey() is False and a.said == [] and a.reopened == []


def test_idle_in_the_menu_bar_it_says_so_and_restarts_by_itself(qapp):
    a = App(stuck=1.0)
    a.r.check()
    a.r.check()
    assert a.said == ["restarting"] and a.quits == 0 and a.logged == ["microphone_stuck"]
    a.wait(qapp)
    assert a.reopened == [a.path] and a.quits == 1
    assert a.values == {"mic_restart_at": a.clock, "mic_restart_as": "quiet"}


def test_with_the_window_open_it_waits_for_the_key(qapp):
    a = App(stuck=1.0, window=True)
    for _ in range(3):
        a.r.check()
    assert a.said == ["press"] and a.reopened == []
    assert a.r.hotkey() is True
    a.wait(qapp)
    assert a.said == ["press", "restarting"] and a.quits == 1 and a.values["mic_restart_as"] == "window"


def test_a_running_job_is_never_cut_off(qapp):
    a = App(stuck=1.0, busy=True)
    a.r.check()
    assert a.r.hotkey() is True and a.said == ["waiting", "waiting"] and a.quits == 0
    a.busy = False
    a.r.check()
    a.busy = True                                    # an agent's job starts in the last second
    a.wait(qapp)
    assert a.quits == 0 and a.values == {}
    a.busy = False
    a.r.check()
    a.wait(qapp)
    assert a.quits == 1


def test_no_restart_loop(qapp):
    a = App(stuck=1.0)
    a.values["mic_restart_at"] = a.clock - 60
    a.r.check()
    assert a.r.hotkey() is True
    a.wait(qapp)
    assert set(a.said) == {"again"} and a.quits == 0
    a.clock += mr.AGAIN_S
    a.r.check()
    a.wait(qapp)
    assert a.quits == 1


def test_it_came_back_by_itself(qapp):
    a = App(stuck=1.0, busy=True)
    a.r.check()
    a.stuck = 0.0
    a.r.check()
    assert a.r.hotkey() is False and a.quits == 0


def test_from_source_or_when_the_restart_fails_the_user_is_asked(qapp):
    a = App(stuck=1.0, path=None)
    a.r.check()
    assert a.said == ["reopen"]

    b = App(stuck=1.0)

    def refuse(_):
        raise OSError("no shell")
    b.r._reopen = refuse
    b.r.check()
    b.wait(qapp)
    assert b.said == ["restarting", "reopen"] and b.quits == 0


def test_the_next_start_knows_once_and_only_soon_after(qapp):
    a = App()
    assert mr.restarted_as(a, 5000.0) == ""
    a.values = {"mic_restart_at": 5000.0, "mic_restart_as": "quiet"}
    assert mr.restarted_as(a, 5010.0) == "quiet" and mr.restarted_as(a, 5011.0) == ""
    a.values = {"mic_restart_at": 5000.0, "mic_restart_as": "quiet"}
    assert mr.restarted_as(a, 5000.0 + mr.QUIET_S + 1) == ""      # opened by hand an hour later: show the window


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS")
def test_the_helper_opens_the_app_only_after_this_one_has_gone(tmp_path):
    (tmp_path / "open").write_text(f'#!/bin/sh\necho "$@" > {tmp_path}/opened\n')
    (tmp_path / "open").chmod(0o755)
    old = subprocess.Popen(["/bin/sleep", "1.2"])
    env, os.environ["PATH"] = os.environ["PATH"], f"{tmp_path}:{os.environ['PATH']}"
    try:
        mr.reopen_after_exit(pathlib.Path("/Some Where/ThunderTalk.app"), old.pid)
        time.sleep(0.6)
        assert not (tmp_path / "opened").exists()
        old.wait()
        for _ in range(40):
            if (tmp_path / "opened").exists():
                break
            time.sleep(0.1)
        assert (tmp_path / "opened").read_text().strip() == "-g /Some Where/ThunderTalk.app"
    finally:
        os.environ["PATH"] = env


def test_every_message_fits_the_bar_in_both_languages():
    table = next(v for v in vars(i18n_extra).values() if isinstance(v, dict) and "overlay.mic_unavailable" in v)
    texts = {k: v for k, v in table.items() if k.startswith("overlay.mic_stuck.")}
    assert {k.rsplit(".", 1)[1] for k in texts} == {"restarting", "press", "waiting", "again", "reopen", "back", "visualizer", "recovering"}
    for v in texts.values():
        for lang in ("en", "zh"):
            assert len(v[lang].format(key="Right ⌥")) <= 70, v[lang]


def test_visualizer_stall_does_not_restart_when_hal_recovers(qapp, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(mr, "get_executor", lambda: SimpleNamespace(pending_mic_open=True))
    monkeypatch.setattr(mr, "visualizer_running", lambda: True)
    a = App(stuck=1)
    a.r.check()
    assert a.said == ["visualizer"]
    monkeypatch.setattr(mr, "visualizer_running", lambda: False)
    a.r.check()
    assert a.said[-1] == "recovering"
    a.stuck = 0
    a.r.check()
    assert not a.r.hotkey() and not a.r._leaving and not a.reopened


def test_recovered_while_restart_was_scheduled(qapp):
    a = App(stuck=1)
    a.r.check()
    a.stuck = 0
    a.r._restart(a.path)
    assert not a.r.hotkey() and not a.reopened


@pytest.mark.parametrize("cancel,ok", [(True, True), (False, False), (False, True)])
def test_open_is_cancellable_and_only_success_is_logged_as_open(qapp, monkeypatch, cancel, ok):
    import threading
    release, results, logged = threading.Event(), [], []
    monkeypatch.setattr(mr, "audio_diagnostic", lambda key, **kw: logged.append(key))

    class Recorder:
        is_recording = False

        def start(self, device, timeout):
            assert device == "usb" and release.wait(2)
            self.is_recording = ok

        def stop(self):
            self.is_recording = False

    r = Recorder()
    op = mr.MicStartup(r)
    op.ready.connect(results.append)
    op.begin("usb")
    assert op.pending
    if cancel:
        op.cancel()
        with pytest.raises(RuntimeError):
            op.begin(None)
    release.set()
    deadline = time.monotonic()+2
    while op.pending and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(.005)
    assert not op.pending
    assert results == ([] if cancel else ["" if ok else "timeout"])
    assert r.is_recording == (ok and not cancel)
    assert ("microphone_opened" in logged) == ok
    assert ("microphone_open_failed" in logged) != ok
