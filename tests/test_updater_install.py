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
    assert script.index('open "$OLD"\n# Housekeeping') < script.index("codesign --verify")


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
