"""Quiet updates (ui/auto_update.py): check, download and verify in the background,
"Restart to Update" or install on quit, never while the app is busy."""
import pathlib

import pytest
from PySide6.QtWidgets import QApplication

from thundertalk.core import app_activity, updater
from thundertalk.ui import auto_update as au


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _rel(v):
    return updater.UpdateInfo(version=v, zip_url="z", release_url="", notes="", tag=f"v{v}", asset="a")


class Fake:
    def __init__(self, tmp_path, latest="1.29.0"):
        self.latest = latest
        self.busy = False
        self.installs, self.quits, self.downloads = [], 0, []
        self.fail_download = False
        self.app = tmp_path / "Applications" / "ThunderTalk.app"
        self.tmp = tmp_path

    def check(self, cur):
        return _rel(self.latest) if self.latest and updater._is_newer(self.latest, cur) else None

    def download(self, info, progress_cb=None):
        if self.fail_download:
            raise OSError("network")
        self.downloads.append(info.version)
        progress_cb(50, 100)
        return self.tmp / f"{info.version}.zip"

    def prepare(self, zip_path):
        p = self.tmp / f"prepared-{zip_path.stem}" / "ThunderTalk.app"
        p.mkdir(parents=True)
        return p

    def install(self, new_app, app, relaunch=True):
        self.installs.append((pathlib.Path(new_app).parent.name, relaunch))

    def quit(self):
        self.quits += 1


def _make(qapp, tmp_path, dev=False, **kw):
    f = Fake(tmp_path, **kw)
    u = au.AutoUpdater("1.28.0", check=f.check, download=f.download, prepare=f.prepare, install=f.install,
                       app_path=lambda: None if dev else f.app, busy=lambda: f.busy, quit_app=f.quit,
                       run=lambda fn: fn())          # run the worker inline: signals arrive queued
    return u, f


def _settle(qapp):
    for _ in range(5):
        qapp.processEvents()


def test_a_background_check_downloads_verifies_and_offers_restart_without_a_dialog(qapp, tmp_path):
    u, f = _make(qapp, tmp_path)
    seen = []
    u.changed.connect(lambda: seen.append(u.state))
    u.check_now()
    _settle(qapp)
    assert u.state == au.READY and u.version == "1.29.0" and f.downloads == ["1.29.0"]
    assert "downloading" in seen and f.installs == [] and f.quits == 0
    assert QApplication.activeModalWidget() is None


def test_restart_swaps_and_relaunches_when_idle(qapp, tmp_path):
    u, f = _make(qapp, tmp_path)
    u.check_now()
    _settle(qapp)
    u.restart_now()
    assert f.installs == [("prepared-1.29.0", True)] and f.quits == 1 and u.state == au.INSTALLING


def test_restart_waits_for_a_dictation_or_job_to_finish(qapp, tmp_path):
    u, f = _make(qapp, tmp_path)
    u.check_now()
    _settle(qapp)
    f.busy = True
    u.restart_now()
    assert f.installs == [] and f.quits == 0 and u.waiting and u._wait_timer.isActive()
    u._try_restart()                     # still busy on the next poll
    assert f.installs == []
    f.busy = False
    u._try_restart()
    assert f.installs == [("prepared-1.29.0", True)] and f.quits == 1
    assert not u._wait_timer.isActive()


def test_not_clicked_it_installs_on_quit_without_relaunching_once(qapp, tmp_path):
    u, f = _make(qapp, tmp_path)
    u.check_now()
    _settle(qapp)
    u.install_on_quit()
    u.install_on_quit()
    assert f.installs == [("prepared-1.29.0", False)] and f.quits == 0


def test_quitting_with_nothing_ready_installs_nothing(qapp, tmp_path):
    u, f = _make(qapp, tmp_path, latest="")
    u.check_now()
    _settle(qapp)
    u.install_on_quit()
    assert f.installs == [] and u.state == au.IDLE


def test_up_to_date_is_reported_only_for_a_manual_check(qapp, tmp_path):
    u, f = _make(qapp, tmp_path, latest="")
    u.check_now(manual=False)
    _settle(qapp)
    assert u.last_result == ""
    u.check_now(manual=True)
    _settle(qapp)
    assert u.last_result == "up_to_date"


def test_a_failed_download_goes_quiet_and_the_next_check_retries(qapp, tmp_path):
    u, f = _make(qapp, tmp_path)
    f.fail_download = True
    u.check_now()
    _settle(qapp)
    assert u.state == au.IDLE and u.last_result == "failed" and f.installs == []
    f.fail_download = False
    u.check_now()
    _settle(qapp)
    assert u.state == au.READY


def test_a_ready_update_is_kept_and_a_newer_release_replaces_it(qapp, tmp_path):
    u, f = _make(qapp, tmp_path)
    u.check_now()
    _settle(qapp)
    u.check_now()                        # 4 h later, nothing newer: no second download
    _settle(qapp)
    assert u.state == au.READY and f.downloads == ["1.29.0"]
    f.latest = "1.29.1"
    u.check_now()
    _settle(qapp)
    assert u.state == au.READY and u.version == "1.29.1" and f.downloads == ["1.29.0", "1.29.1"]
    u.restart_now()
    assert f.installs == [("prepared-1.29.1", True)]


def test_running_from_source_never_checks(qapp, tmp_path):
    u, f = _make(qapp, tmp_path, dev=True)
    u.start()
    u.check_now(manual=True)
    _settle(qapp)
    assert u.state == au.IDLE and f.downloads == [] and not u._timer.isActive()


def test_a_prepared_bundle_that_vanished_is_not_installed(qapp, tmp_path):
    import shutil
    u, f = _make(qapp, tmp_path)
    u.check_now()
    _settle(qapp)
    shutil.rmtree(u._new_app)
    u.restart_now()
    u.install_on_quit()
    assert f.installs == [] and f.quits == 0 and u.state == au.IDLE


def test_starts_8_seconds_after_launch_then_every_4_hours(qapp, tmp_path):
    u, f = _make(qapp, tmp_path)
    assert au.AutoUpdater.FIRST_CHECK_MS == 8_000 and u._timer.interval() == 4 * 3600 * 1000
    u.start()
    assert u._timer.isActive()
    u._timer.stop()


# ── what counts as busy ──
def test_activity_registry(monkeypatch):
    app_activity.clear()
    from thundertalk.core import priority
    monkeypatch.setattr(app_activity, "_extra_model_held", lambda: False)
    assert not app_activity.busy()
    with priority.STUDIO.running():
        assert app_activity.reasons() == ["studio"]
    flag = {"v": True}

    def recording():
        return flag["v"]
    app_activity.register(recording)
    assert app_activity.reasons() == ["recording"]

    def broken():
        raise RuntimeError
    app_activity.register(broken)
    flag["v"] = False
    assert not app_activity.busy()      # a check that fails never blocks forever
    app_activity.clear()


def test_a_restart_for_another_reason_takes_a_ready_update_along(qapp, tmp_path):
    u, f = _make(qapp, tmp_path)
    assert u.restart_instead() is False and f.quits == 0          # nothing ready: the caller restarts itself
    u.check_now()
    _settle(qapp)
    f.busy = True
    assert u.restart_instead() is False and not u.waiting
    f.busy = False
    assert u.restart_instead() is True
    assert f.installs == [("prepared-1.29.0", True)] and f.quits == 1
