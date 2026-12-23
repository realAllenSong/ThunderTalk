"""Update install: extraction happens off the UI thread (prepare_update),
and the helper swaps the bundle by rename before relaunching."""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from thundertalk.core import updater

pytestmark = pytest.mark.skipif(shutil.which("ditto") is None, reason="macOS ditto only")


def _fake_zip(tmp_path, executable=True):
    app = tmp_path / "src" / "ThunderTalk.app" / "Contents" / "MacOS"
    app.mkdir(parents=True)
    binary = app / "ThunderTalk"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755 if executable else 0o644)
    z = tmp_path / "ThunderTalk-v9.9.9-macOS.zip"
    subprocess.run(["ditto", "-c", "-k", "--keepParent", str(tmp_path / "src" / "ThunderTalk.app"), str(z)],
                   check=True)
    return z


@pytest.fixture(autouse=True)
def _signed(request, monkeypatch):
    """The fake bundles here aren't signed; the signature check has tests of its own."""
    if "real_signature" not in request.node.name:
        monkeypatch.setattr(updater, "verify_signature", lambda app: "")
    if "start_check" not in request.node.name:
        monkeypatch.setattr(updater, "starts", lambda app: True)


def test_prepare_extracts_checks_and_cleans(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setattr(updater, "_CACHE_DIR", cache)
    stale = cache / "thundertalk-update-old"
    stale.mkdir(parents=True)
    z = _fake_zip(tmp_path)

    new_app = updater.prepare_update(z)

    assert new_app.name == "ThunderTalk.app" and new_app.parent.parent == cache
    assert os.access(new_app / "Contents" / "MacOS" / "ThunderTalk", os.X_OK)
    assert not z.exists() and not stale.exists()


def test_prepare_refuses_a_bundle_without_executable(tmp_path, monkeypatch):
    monkeypatch.setattr(updater, "_CACHE_DIR", tmp_path / "cache")
    with pytest.raises(RuntimeError, match="not \\+x"):
        updater.prepare_update(_fake_zip(tmp_path, executable=False))
    assert not list((tmp_path / "cache").glob("thundertalk-update-*"))


def test_install_writes_a_rename_first_helper_and_returns_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr(updater, "_CACHE_DIR", tmp_path / "cache")
    new_app = updater.prepare_update(_fake_zip(tmp_path))
    spawned = []
    monkeypatch.setattr(updater, "subprocess", type("S", (), {
        "Popen": staticmethod(lambda args, **kw: spawned.append(args)),
        "DEVNULL": subprocess.DEVNULL}))

    updater.install_update(new_app, tmp_path / "Applications" / "ThunderTalk.app")

    helper = new_app.parent / "install.sh"
    script = helper.read_text()
    assert spawned == [["/bin/bash", str(helper)]]
    assert subprocess.run(["bash", "-n", str(helper)]).returncode == 0
    # Rename first, ditto only as fallback, relaunch before the slow checks.
    assert script.index('mv "$NEW" "$OLD"') < script.index('ditto "$NEW" "$OLD"')
    assert script.index('open "$OLD"\nSTARTED=') < script.index("codesign --verify")


def test_real_signature_an_unsigned_update_is_refused(tmp_path, monkeypatch):
    """A mirror could serve any zip with a matching sha256 it also serves: no signature, no install."""
    monkeypatch.setattr(updater, "_CACHE_DIR", tmp_path / "cache")
    z = _fake_zip(tmp_path)
    with pytest.raises(RuntimeError, match="Update refused"):
        updater.prepare_update(z)
    assert not list((tmp_path / "cache").glob("thundertalk-update-*"))     # nothing left to install


def test_real_signature_another_teams_app_is_refused(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.setattr(updater.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0, "", "TeamIdentifier=ABCDE12345\nsource=Notarized Developer ID"))
    assert "another developer" in updater.verify_signature(tmp_path)


def test_real_signature_the_installed_release_passes():
    app = updater.pathlib.Path("/Applications/ThunderTalk.app")
    if not app.exists():
        pytest.skip("no release installed here")
    assert updater.verify_signature(app) == ""


def _helper(tmp_path, monkeypatch, **kw):
    monkeypatch.setattr(updater, "_CACHE_DIR", tmp_path / "cache")
    new_app = updater.prepare_update(_fake_zip(tmp_path))
    monkeypatch.setattr(updater, "subprocess", type("S", (), {
        "Popen": staticmethod(lambda args, **k: None), "DEVNULL": subprocess.DEVNULL}))
    updater.install_update(new_app, tmp_path / "Applications" / "ThunderTalk.app", **kw)
    return (new_app.parent / "install.sh").read_text()


def test_the_helper_waits_for_this_app_only_never_mcp_servers_or_cli_jobs(tmp_path, monkeypatch):
    import os
    script = _helper(tmp_path, monkeypatch)
    assert f"APP_PID={os.getpid()}" in script
    assert "pgrep" not in script and "pkill" not in script     # same process name as `ThunderTalk --mcp`


def test_install_on_quit_swaps_without_relaunching(tmp_path, monkeypatch):
    script = _helper(tmp_path, monkeypatch, relaunch=False)
    assert 'open "$OLD"' not in script
    assert subprocess.run(["bash", "-n", "-c", script]).returncode == 0
    assert 'mv "$NEW" "$OLD"' in script


# ── the new version does not start ──

def _app(path, version, body):
    exe = path / "Contents/MacOS/ThunderTalk"
    exe.parent.mkdir(parents=True)
    (path / "Contents/Info.plist").write_text(
        '<?xml version="1.0"?><plist version="1.0"><dict><key>CFBundleShortVersionString</key>'
        f"<string>{version}</string></dict></plist>")
    exe.write_text("#!/bin/bash\n" + body)
    exe.chmod(0o755)
    return path


def _swap(tmp_path, monkeypatch, new_body, before="", ticks=1200):
    """The real helper, run by the real bash on two small apps; `open` starts them like macOS would."""
    cache = tmp_path / "cache"
    monkeypatch.setattr(updater, "_CACHE_DIR", cache)
    old = _app(tmp_path / "Applications/ThunderTalk.app", "1.0", f"echo old >> '{tmp_path}/opened'\n")
    new = _app(cache / "thundertalk-update-x/ThunderTalk.app", "2.0", new_body.format(cache=cache, tmp=tmp_path))
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "open").write_text('#!/bin/bash\nnohup "$1/Contents/MacOS/ThunderTalk" >/dev/null 2>&1 &\n')
    (bin_ / "open").chmod(0o755)
    real = subprocess.Popen
    monkeypatch.setattr(updater.subprocess, "Popen", lambda *a, **k: None)
    gone = real(["true"])
    gone.wait()
    monkeypatch.setattr(updater.os, "getpid", lambda: gone.pid)
    updater.install_update(new, old)
    monkeypatch.undo()
    script = (new.parent / "install.sh").read_text().replace("/tmp/thundertalk-install.log", str(tmp_path / "log"))
    r = subprocess.run(["bash", "-c", script], timeout=60, env={
        **os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "THUNDERTALK_WATCH_TICKS": str(ticks), "THUNDERTALK_REOPEN_S": "0"})
    monkeypatch.setattr(updater, "_CACHE_DIR", cache)
    return old, r.returncode


def test_an_update_that_starts_stays_and_the_old_copy_goes(tmp_path, monkeypatch):
    app, code = _swap(tmp_path, monkeypatch, "sleep 1; echo $$ > '{cache}/started'; sleep 2\n")
    assert code == 0 and updater.bundle_version(app) == "2.0"
    assert updater.bad_version() == "" and updater.rolled_back_version() == ""
    assert [p.name for p in app.parent.iterdir()] == ["ThunderTalk.app"]      # no backup left behind


def test_an_update_macos_ends_once_by_mistake_is_opened_again_and_stays(tmp_path, monkeypatch):
    """Gatekeeper ended a good version 50 ms after its first start (2026-12-23); the next start passed."""
    app, code = _swap(tmp_path, monkeypatch, "echo x >> '{tmp}/starts'\n[ $(wc -l < '{tmp}/starts') -ge 2 ] || exit 1\n"
                                             "sleep 1; echo $$ > '{cache}/started'; sleep 2\n")
    assert code == 0 and updater.bundle_version(app) == "2.0"
    assert (tmp_path / "starts").read_text() == "x\nx\n"
    assert updater.bad_version() == "" and updater.rolled_back_version() == ""


def test_an_update_that_crashes_at_start_is_taken_back_out_and_the_old_one_opens(tmp_path, monkeypatch):
    app, code = _swap(tmp_path, monkeypatch, "sleep 2; exit 1\n")
    assert code == 1 and updater.bundle_version(app) == "1.0"
    for _ in range(40):
        if (tmp_path / "opened").exists():
            break
        __import__("time").sleep(0.1)
    assert (tmp_path / "opened").read_text() == "old\n"
    assert [p.name for p in app.parent.iterdir()] == ["ThunderTalk.app"]
    assert updater.bad_version() == "2.0"
    assert updater.rolled_back_version() == "2.0" and updater.rolled_back_version() == ""     # said once


def test_a_slow_start_is_never_taken_for_a_crash_or_killed(tmp_path, monkeypatch):
    """Still running and silent when the watch ends: the user may be in it. It stays."""
    app, code = _swap(tmp_path, monkeypatch, "sleep 8; echo alive > '{tmp}/alive'\n", ticks=6)
    assert code == 0 and updater.bundle_version(app) == "2.0" and updater.bad_version() == ""
    for _ in range(80):
        if (tmp_path / "alive").exists():
            break
        __import__("time").sleep(0.1)
    assert (tmp_path / "alive").exists()


def test_an_agents_server_from_the_same_bundle_is_not_taken_for_the_app(tmp_path):
    line = next(x for x in updater._WATCH.splitlines() if x.startswith("running()"))
    for command, want in (("/A/ThunderTalk.app/Contents/MacOS/ThunderTalk", 0),
                          ("/A/ThunderTalk.app/Contents/MacOS/ThunderTalk --mcp", 1), ("ThunderTalk", 1)):
        r = subprocess.run(["bash", "-c", f"ps() {{ echo '{command}'; }}\nOLD=/A/ThunderTalk.app\n"
                            f"BIN=\"$OLD/Contents/MacOS/ThunderTalk\"\n{line}\nrunning"])
        assert r.returncode == want, command


def test_an_update_whose_start_check_fails_is_never_offered(tmp_path, monkeypatch):
    monkeypatch.setattr(updater, "_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(updater, "starts", lambda app: False)
    with pytest.raises(RuntimeError, match="does not start"):
        updater.prepare_update(_fake_zip(tmp_path))
    assert not list((tmp_path / "cache").glob("thundertalk-update-*"))


def test_the_start_check_runs_hidden_in_an_empty_home(tmp_path):
    ok = _app(tmp_path / "ok.app", "2.0", 'echo "$HOME $QT_QPA_PLATFORM $*" > "$(dirname "$0")/seen"; echo SELFTEST PASS\n')
    assert updater.starts(ok)
    home, qt, args = (ok / "Contents/MacOS/seen").read_text().split(" ", 2)
    assert home != os.environ["HOME"] and not os.path.exists(home)
    assert qt == "offscreen" and args.strip() == "--selftest start"
    assert not updater.starts(_app(tmp_path / "crash.app", "2.0", "exit 134\n"))
    assert updater.starts(_app(tmp_path / "slow.app", "2.0", "sleep 5\n"), timeout=0.5)      # slow is not broken


def test_this_version_answers_the_start_check(tmp_path):
    """Updaters already out there ask every later release exactly this."""
    import sys
    r = subprocess.run([sys.executable, "-m", "thundertalk", "--selftest", "start"], capture_output=True, text=True,
                       timeout=120, env={**os.environ, "HOME": str(tmp_path), "QT_QPA_PLATFORM": "offscreen"})
    assert r.returncode == 0 and "SELFTEST PASS" in r.stdout, r.stdout + r.stderr
