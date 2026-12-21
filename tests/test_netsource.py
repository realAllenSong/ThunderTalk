"""Downloads work on any network: mirrors, fallback order and integrity checks (core/netsource.py)."""
import hashlib
import json
from pathlib import Path

import pytest

from thundertalk.core import models, netsource as ns

pytestmark = pytest.mark.mirrors


@pytest.fixture(autouse=True)
def _auto(monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.setenv("THUNDERTALK_REGION", "global")     # results must not depend on this Mac's time zone
    ns._order.clear()
    yield
    ns._order.clear()


def _official_reachable(monkeypatch, ok: bool):
    monkeypatch.setattr(ns, "_answers", lambda url, timeout=4.0: ok or not url.startswith(("https://huggingface.co", "https://github.com")))


def test_mirrors_of_each_kind_of_url(monkeypatch):
    _official_reachable(monkeypatch, True)
    gh = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2"
    assert ns.candidates(gh) == [gh, "https://dl.entropinia.com/github/k2-fsa/sherpa-onnx/tts-models/kokoro-multi-lang-v1_1.tar.bz2"]
    app = "https://github.com/realAllenSong/ThunderTalk/releases/download/v1.25.0/ThunderTalk-v1.25.0-macOS.zip"
    assert ns.candidates(app)[1] == "https://dl.entropinia.com/app/v1.25.0/ThunderTalk-v1.25.0-macOS.zip"
    wheel = "https://files.pythonhosted.org/packages/6f/8b/abc/torch-2.11.0-cp312-cp312-macosx_11_0_arm64.whl"
    assert ns.candidates(wheel)[1:] == ["https://pypi.tuna.tsinghua.edu.cn/packages/6f/8b/abc/torch-2.11.0-cp312-cp312-macosx_11_0_arm64.whl",
                                        "https://mirrors.aliyun.com/pypi/packages/6f/8b/abc/torch-2.11.0-cp312-cp312-macosx_11_0_arm64.whl"]
    code = "https://codeload.github.com/realAllenSong/hunyuanvideo-foley-mlx/zip/9a174cd"
    assert ns.candidates(code)[1] == "https://dl.entropinia.com/github/realAllenSong/hunyuanvideo-foley-mlx/9a174cd.zip"
    assert ns.candidates("https://example.com/x") == ["https://example.com/x"]


def test_mirror_goes_first_when_the_official_host_does_not_answer(monkeypatch):
    _official_reachable(monkeypatch, False)
    gh = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2"
    assert ns.candidates(gh)[0].startswith("https://dl.entropinia.com/")
    assert ns.hf_endpoints() == [ns.HF_MIRROR, ns.HF_OFFICIAL]


def test_a_users_hf_endpoint_is_kept(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://my.mirror/")
    assert ns.hf_endpoints() == ["https://my.mirror"]


def test_every_github_file_the_app_downloads_has_a_known_sha256():
    import re
    src = "\n".join(p.read_text(encoding="utf-8") for p in Path(models.__file__).parent.rglob("*.py"))
    src = re.sub(r'"\s*\n\s*"', "", src)                                  # join implicitly concatenated strings
    urls = set(re.findall(r'https://github\.com/[^"\s]+/releases/download/[^"\s]+\.(?:tar\.bz2|onnx)', src))
    assert urls
    assert {u for u in urls if ns.expected_sha256(u) is None} == set()


def test_curl_download_falls_back_and_rejects_a_wrong_file(monkeypatch, tmp_path):
    good = b"the real archive"
    url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2"
    monkeypatch.setitem(ns.GITHUB_SHA256, ns.github_key(url), hashlib.sha256(good).hexdigest())
    _official_reachable(monkeypatch, True)
    tried = []

    def one(u, dest, *a, **k):
        tried.append(u)
        if u.startswith("https://github.com"):
            raise RuntimeError("curl: (28) Connection timed out")
        dest.write_bytes(good)
    monkeypatch.setattr(models, "_curl_one", one)
    dest = tmp_path / "a.tar.bz2"
    models._curl_download(url, dest, None, None, 0, 100)
    assert dest.read_bytes() == good and len(tried) == 2

    def tampered(u, dest, *a, **k):
        dest.write_bytes(b"something else")
    monkeypatch.setattr(models, "_curl_one", tampered)
    with pytest.raises(ValueError, match="sha256"):
        models._curl_download(url, tmp_path / "b.tar.bz2", None, None, 0, 100)
    assert not (tmp_path / "b.tar.bz2").exists()


def _fake_repo(tmp_path, monkeypatch, content: bytes):
    """A one-file repo in a fake HF cache, plus a manifest entry for it."""
    repo = "org/model"
    commit = "c" * 40
    monkeypatch.setattr(models, "_hf_repo_dir", lambda r: tmp_path / ("models--" + r.replace("/", "--")))
    entry = {"commit": commit, "revision": None,
             "files": {"model.safetensors": {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}}}
    monkeypatch.setattr(ns, "manifest_entry", lambda r: entry if r == repo else None)
    return repo, commit, entry


def test_hf_download_through_the_mirror_asks_for_the_manifest_commit_and_checks_it(monkeypatch, tmp_path):
    good = b"weights" * 10
    repo, commit, _ = _fake_repo(tmp_path, monkeypatch, good)
    monkeypatch.setattr(ns, "hf_endpoints", lambda: [ns.HF_OFFICIAL, ns.HF_MIRROR])
    monkeypatch.setattr(ns, "prefer_hf", lambda e: None)
    calls = []

    def fetch(endpoint, repo_id, local_dir, allow, ignore, cb, cancel, revision=None):
        calls.append((endpoint, revision))
        if endpoint == ns.HF_OFFICIAL:
            raise ConnectionError("huggingface.co unreachable")
        snap = tmp_path / "models--org--model" / "snapshots" / revision
        snap.mkdir(parents=True)
        (snap / "model.safetensors").write_bytes(good)
        return snap
    monkeypatch.setattr(models, "_hf_snapshot_from", fetch)
    models._hf_snapshot(repo, None, None, None, None, None)
    assert calls == [(ns.HF_OFFICIAL, None), (ns.HF_MIRROR, commit)]
    assert (tmp_path / "models--org--model" / "refs" / "main").read_text() == commit


def test_a_mirror_file_that_differs_is_deleted_and_modelscope_is_tried(monkeypatch, tmp_path):
    good = b"weights" * 10
    repo, commit, _ = _fake_repo(tmp_path, monkeypatch, good)
    monkeypatch.setattr(ns, "hf_endpoints", lambda: [ns.HF_MIRROR])
    monkeypatch.setattr(ns, "prefer_hf", lambda e: None)
    snap = tmp_path / "models--org--model" / "snapshots" / commit

    def fetch(endpoint, repo_id, local_dir, allow, ignore, cb, cancel, revision=None):
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "model.safetensors").write_bytes(b"tampered" * 9)
        return snap
    monkeypatch.setattr(models, "_hf_snapshot_from", fetch)
    fetched = []

    def ms_one(url, dest, *a, **k):
        fetched.append(url)
        dest.write_bytes(good)
    monkeypatch.setattr(models, "_curl_one", ms_one)
    monkeypatch.setattr(models, "_finish_download", lambda *a, **k: None)
    models._hf_snapshot(repo, None, None, None, None, None)
    assert fetched == [f"{ns.MODELSCOPE}/models/org/model/resolve/hf-cccccccccccc/model.safetensors"]
    assert (snap / "model.safetensors").read_bytes() == good


def test_manifest_lists_every_repo_the_app_downloads():
    import subprocess
    import sys
    root = Path(models.__file__).resolve().parents[2]
    r = subprocess.run([sys.executable, str(root / "tools" / "model_manifest.py"), "--check"],
                       capture_output=True, text=True, cwd=root, env={**__import__("os").environ, "PYTHONPATH": str(root)})
    assert r.returncode == 0, r.stdout + r.stderr


def test_manifest_hashes_match_cached_files_when_present():
    """Spot check against real cached files (small ones; skipped on a machine without them)."""
    checked = 0
    for repo, entry in ns.manifest().items():
        snap = models._hf_repo_dir(repo) / "snapshots" / entry["commit"]
        for name, meta in entry["files"].items():
            f = snap / name
            if f.exists() and meta["size"] < 5_000_000:
                assert ns.verify_file(f.resolve(), meta), f"{repo}/{name}"
                checked += 1
    if not checked:
        pytest.skip("no cached models here")


def test_when_every_source_fails_the_ui_gets_the_first_sources_own_error(monkeypatch, tmp_path):
    """The Models page explains DownloadIncomplete ("the part already downloaded is kept"):
    a mirror failing afterwards must not turn it into a generic error."""
    repo, commit, _ = _fake_repo(tmp_path, monkeypatch, b"w" * 8)
    monkeypatch.setattr(ns, "hf_endpoints", lambda: [ns.HF_OFFICIAL, ns.HF_MIRROR])

    def fetch(endpoint, *a, **k):
        if endpoint == ns.HF_OFFICIAL:
            raise models.DownloadIncomplete("partial")
        raise ConnectionError("mirror down")
    monkeypatch.setattr(models, "_hf_snapshot_from", fetch)

    def ms_down(*a, **k):
        raise RuntimeError("curl: (6) Could not resolve host")
    monkeypatch.setattr(models, "_curl_one", ms_down)
    with pytest.raises(models.DownloadIncomplete):
        models._hf_snapshot(repo, None, None, None, None, None)


APP = "https://github.com/realAllenSong/ThunderTalk/releases/download/v1.27.0/ThunderTalk-v1.27.0-macOS.zip"
APP_MS = "https://modelscope.cn/models/oulasong/ThunderTalk-Releases/resolve/master/v1.27.0/ThunderTalk-v1.27.0-macOS.zip"
APP_R2 = "https://dl.entropinia.com/app/v1.27.0/ThunderTalk-v1.27.0-macOS.zip"


def test_app_installers_come_from_modelscope_first_in_mainland_china(monkeypatch):
    monkeypatch.setenv("THUNDERTALK_REGION", "cn")
    monkeypatch.setattr(ns, "_answers", lambda *a, **k: pytest.fail("no probe needed in China"))
    assert ns.candidates(APP) == [APP_MS, APP_R2, APP]


def test_app_installers_elsewhere_github_then_r2_then_modelscope(monkeypatch):
    _official_reachable(monkeypatch, True)
    assert ns.candidates(APP) == [APP, APP_R2, APP_MS]
    ns._order.clear()
    _official_reachable(monkeypatch, False)
    assert ns.candidates(APP) == [APP_R2, APP_MS, APP]


@pytest.mark.parametrize("tz,cn", [("Asia/Shanghai", True), ("Asia/Urumqi", True), ("PRC", True),
                                   ("Asia/Hong_Kong", False), ("Asia/Taipei", False), ("America/New_York", False), ("", False)])
def test_region_follows_the_time_zone_unless_overridden(monkeypatch, tz, cn):
    monkeypatch.delenv("THUNDERTALK_REGION")
    monkeypatch.setattr(ns, "system_timezone", lambda: tz)
    assert ns.in_mainland_china() is cn
    monkeypatch.setenv("THUNDERTALK_REGION", "global")
    assert ns.in_mainland_china() is False
    monkeypatch.setenv("THUNDERTALK_REGION", "cn")
    assert ns.in_mainland_china() is True


def test_model_downloads_ignore_the_time_zone(monkeypatch):
    """Only ThunderTalk's own installers follow the region; models keep the probe order."""
    monkeypatch.setenv("THUNDERTALK_REGION", "cn")
    _official_reachable(monkeypatch, True)
    gh = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2"
    assert ns.candidates(gh)[0] == gh
    assert ns.hf_endpoints()[0] == ns.HF_OFFICIAL
