"""App updates download from the region's best mirror and fall back (core/updater.py)."""
import hashlib
import io
import json

import pytest

from thundertalk.core import netsource as ns, updater


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    monkeypatch.setattr(updater, "_CACHE_DIR", tmp_path / "cache")
    ns._order.clear()
    yield
    ns._order.clear()


def _info(sha):
    return updater.UpdateInfo(
        version="1.27.0",
        zip_url="https://github.com/realAllenSong/ThunderTalk/releases/download/v1.27.0/ThunderTalk-v1.27.0-macOS.zip",
        release_url="", notes="", sha256=sha,
        mirror_url="https://dl.entropinia.com/app/v1.27.0/ThunderTalk-v1.27.0-macOS.zip",
        tag="v1.27.0", asset="ThunderTalk-v1.27.0-macOS.zip")


def _serve(monkeypatch, good, broken=(), tampered=()):
    tried = []

    def fake(url, target, cb):
        tried.append(url.split("/")[2])
        if any(h in url for h in broken):
            raise OSError("unreachable")
        target.write_bytes(b"other bytes" if any(h in url for h in tampered) else good)
    monkeypatch.setattr(updater, "_download_from", fake)
    return tried


def test_mainland_china_downloads_from_modelscope_first(monkeypatch):
    monkeypatch.setenv("THUNDERTALK_REGION", "cn")
    good = b"zip"
    tried = _serve(monkeypatch, good)
    path = updater.download_update(_info(hashlib.sha256(good).hexdigest()))
    assert tried == ["modelscope.cn"] and path.read_bytes() == good


def test_modelscope_down_or_wrong_falls_back_to_r2_then_github(monkeypatch):
    monkeypatch.setenv("THUNDERTALK_REGION", "cn")
    good = b"zip"
    tried = _serve(monkeypatch, good, broken=("modelscope.cn",), tampered=("dl.entropinia.com",))
    updater.download_update(_info(hashlib.sha256(good).hexdigest()))
    assert tried == ["modelscope.cn", "dl.entropinia.com", "github.com"]


def test_elsewhere_github_goes_first(monkeypatch):
    monkeypatch.setenv("THUNDERTALK_REGION", "global")
    monkeypatch.setattr(ns, "_answers", lambda *a, **k: True)
    good = b"zip"
    tried = _serve(monkeypatch, good)
    updater.download_update(_info(hashlib.sha256(good).hexdigest()))
    assert tried == ["github.com"]


def test_mirror_check_in_china_asks_modelscope_first_and_skips_a_lagging_mirror(monkeypatch):
    monkeypatch.setenv("THUNDERTALK_REGION", "cn")
    ms_old = {"tag": "v1.26.0", "assets": {"ThunderTalk-v1.26.0-macOS.zip": {"url": "u", "sha256": "s"}}}
    r2_new = {"tag": "v1.27.0", "assets": {"ThunderTalk-v1.27.0-macOS.zip": {"url": "https://dl.entropinia.com/app/v1.27.0/ThunderTalk-v1.27.0-macOS.zip", "sha256": "abc"}}}
    asked = []

    def urlopen(req, context=None, timeout=None):
        asked.append(req.full_url.split("/")[2])
        body = ms_old if "modelscope" in req.full_url else r2_new
        r = io.BytesIO(json.dumps(body).encode())
        r.__enter__ = lambda *a: r
        r.__exit__ = lambda *a: None
        return r
    monkeypatch.setattr(updater.urllib.request, "urlopen", urlopen)
    info = updater._check_mirror("1.26.0")
    assert asked == ["modelscope.cn", "dl.entropinia.com"]
    assert info.version == "1.27.0" and info.tag == "v1.27.0" and info.sha256 == "abc"
