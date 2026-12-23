"""The small installer and the first launch from a disk image. The Swift parts run through the
installer's own headless switches; nothing here touches /Applications or the network."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from thundertalk.core import netsource, relocate, updater
from thundertalk.core.i18n import t

ROOT = Path(__file__).parent.parent
SRC = (ROOT / "installer" / "Installer.swift").read_text(encoding="utf-8")
SHA = "ab" * 32


@pytest.fixture(scope="module")
def tool(tmp_path_factory):
    if sys.platform != "darwin" or not shutil.which("xcrun"):
        pytest.skip("needs Xcode")
    out = tmp_path_factory.mktemp("installer") / "installer"
    r = subprocess.run(["xcrun", "swiftc", "-Onone", "-parse-as-library", "-target", "arm64-apple-macos12.0",
                        str(ROOT / "installer/Installer.swift"), "-o", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return out


def parse(tool, tmp_path, data, tz="America/New_York"):
    f = tmp_path / "m.json"
    f.write_text(data if isinstance(data, str) else json.dumps(data))
    r = subprocess.run([str(tool), "--parse", str(f)], capture_output=True, text=True, env={"TZ": tz})
    return r.stdout.split("\n")[:4] if r.returncode == 0 else None


def mirror(tag="v1.30.0", sha=SHA, size=275_000_000, name=None):
    return {"tag": tag, "assets": {"ThunderTalk-Installer.dmg": {"sha256": SHA, "size": 900_000},
                                   name or f"ThunderTalk-{tag}-macOS.zip": {"sha256": sha, "size": size, "url": "https://evil.example/x"}}}


def test_same_sources_and_team_as_the_updater():
    assert f'"{updater.TEAM_ID}"' in SRC and netsource.R2 + "/app" in SRC and netsource.MS_RELEASES in SRC
    zones = set(re.findall(r'"([A-Z][A-Za-z]+(?:/[A-Z][a-z]+)?)"', SRC.split("let inChina = [")[1].split("]")[0]))
    assert zones == set(netsource.CN_TIMEZONES)


@pytest.mark.parametrize("tz,first", [("Asia/Shanghai", "modelscope.cn"), ("America/New_York", "github.com")])
def test_reads_a_mirror_manifest_and_ignores_its_urls(tool, tmp_path, tz, first):
    head, *urls = parse(tool, tmp_path, mirror(), tz)
    assert head == f"v1.30.0 ThunderTalk-v1.30.0-macOS.zip 275000000 {SHA}"
    assert first in urls[0] and len(urls) == 3 and not any("evil" in u for u in urls)


def test_reads_githubs_own_description(tool, tmp_path):
    body = {"tag_name": "v1.30.0", "assets": [
        {"name": "ThunderTalk-v1.30.0-macOS.dmg", "size": 2_000_000, "digest": "sha256:" + "cd" * 32},
        {"name": "ThunderTalk-v1.30.0-macOS.zip", "size": 275_000_000, "digest": "sha256:" + SHA}]}
    assert parse(tool, tmp_path, body)[0].endswith(SHA)


@pytest.mark.parametrize("bad", [
    "not json", {}, mirror(tag="v1.30.0/../../x"), mirror(tag="latest"), mirror(sha=""), mirror(sha="zz" * 32),
    mirror(size=0), mirror(name="Other.zip"),
])
def test_refuses_a_manifest_it_cannot_trust(tool, tmp_path, bad):
    assert parse(tool, tmp_path, bad) is None


def test_refuses_an_app_that_is_not_ours(tool, tmp_path):
    app = tmp_path / "ThunderTalk.app"
    (app / "Contents/MacOS").mkdir(parents=True)
    shutil.copy("/bin/echo", app / "Contents/MacOS/ThunderTalk")
    assert subprocess.run([str(tool), "--verify", str(app)]).returncode == 1
    assert subprocess.run([str(tool), "--verify", "/System/Applications/Calculator.app"]).returncode == 1


def test_every_word_has_both_languages():
    table = SRC.split("let words")[1].split("\n]\n")[0]
    assert len(re.findall(r'^    "[a-z.]+": \[', table, re.M)) >= 20
    for used in set(re.findall(r'\bw\("([a-z.]+)"\)', SRC)):
        assert f'"{used}": [' in table, used


@pytest.mark.parametrize("path,want", [
    ("/Volumes/ThunderTalk 1.30.0/ThunderTalk.app", True),
    ("/private/var/folders/a/b/T/AppTranslocation/X/d/ThunderTalk.app", True),
    ("/Applications/ThunderTalk.app", False), ("/Users/x/Applications/ThunderTalk.app", False), (None, False),
])
def test_only_a_copy_that_cannot_stay_is_asked_to_move(path, want):
    assert relocate.needs_move(path and Path(path)) is want


def bundle(folder, mark):
    exe = folder / "ThunderTalk.app/Contents/MacOS/ThunderTalk"
    exe.parent.mkdir(parents=True)
    exe.write_text(mark)
    return folder / "ThunderTalk.app"


def test_moving_replaces_the_old_copy_and_opens_the_new_one(tmp_path, monkeypatch):
    monkeypatch.setattr(relocate, "needs_move", lambda a: True)
    new, apps = bundle(tmp_path / "vol", "new"), tmp_path / "apps"
    bundle(apps, "old")
    opened = []
    assert relocate.offer(new, ask=lambda: False, folder=apps, launch=opened.append) is False and not opened
    assert relocate.offer(new, ask=lambda: True, folder=apps, launch=opened.append) is True
    assert opened == [apps / "ThunderTalk.app"] and [p.name for p in apps.iterdir()] == ["ThunderTalk.app"]
    assert (apps / "ThunderTalk.app/Contents/MacOS/ThunderTalk").read_text() == "new"
    assert t("move.title") != "move.title"


def test_a_failed_move_keeps_the_old_copy_and_the_app_running(tmp_path, monkeypatch):
    monkeypatch.setattr(relocate, "needs_move", lambda a: True)
    apps = tmp_path / "apps"
    bundle(apps, "old")
    real = subprocess.run
    monkeypatch.setattr(relocate.subprocess, "run", lambda c, **k: None if c[0].endswith("open") else real(c, **k))
    assert relocate.offer(tmp_path / "missing.app", ask=lambda: True, folder=apps, launch=lambda p: pytest.fail("opened")) is False
    assert (apps / "ThunderTalk.app/Contents/MacOS/ThunderTalk").read_text() == "old"
