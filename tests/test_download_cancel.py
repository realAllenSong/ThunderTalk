"""Cancel works in every stage after the bytes arrive: extracting, verifying, installing, moving into place."""
import io
import shutil
import tarfile
import threading
import time

import pytest

from thundertalk.core import models

MID = "sensevoice-small-int8"            # a .tar.bz2 model
OTHER = "parakeet-tdt-06b-v2-int8"


def _archive(path, big: int = 9 << 20):
    """A sherpa-onnx style archive: one top folder holding the weights and tokens."""
    with tarfile.open(path, "w:bz2") as tf:
        for name, data in (("top/model.int8.onnx", b"\0" * big), ("top/tokens.txt", b"a b c"),
                           ("top/test_wavs/x.wav", b"RIFF")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


class _CancelAfter:
    """An Event that becomes set after ``n`` looks: lands the click at an exact point."""

    def __init__(self, n: int):
        self.n, self.looks = n, 0

    def is_set(self) -> bool:
        self.looks += 1
        return self.looks > self.n

    def set(self):
        self.n = 0


@pytest.fixture
def home(isolated_home, monkeypatch, tmp_path):
    archive = _archive(tmp_path / "fake.tar.bz2")

    def fetch(url, dest, cb, cancel, lo, hi, **kw):
        shutil.copyfile(archive, dest)
        if cb:
            cb(hi, "bytes transferred")

    monkeypatch.setattr(models, "_curl_download", fetch)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: shutil._ntuple_diskusage(1 << 50, 0, 1 << 50))
    models_dir = isolated_home / ".thundertalk" / "models"
    other = models_dir / OTHER
    other.mkdir(parents=True)
    (other / "model.onnx").write_bytes(b"theirs")
    return models_dir


def _left_behind(models_dir):
    return sorted(p.name for p in models_dir.iterdir() if p.name != OTHER)


def test_a_normal_download_still_completes(home):
    seen = []
    models.download_model(models.find(MID), progress_cb=lambda p, m: seen.append((p, m)))
    assert models.is_downloaded(MID)
    assert (home / MID / "model.int8.onnx").stat().st_size == 9 << 20
    assert (home / MID / "tokens.txt").read_bytes() == b"a b c"
    assert _left_behind(home) == [MID]                 # no archive, no staging folder
    pcts = [p for p, m in seen if m == "Extracting…"]
    assert pcts and pcts == sorted(pcts) and 88 <= pcts[0] and pcts[-1] < 100
    assert seen[-1] == (100, "Done")


def test_cancel_between_archive_members(home):
    stop = threading.Event()

    def progress(pct, msg):
        if msg == "Extracting…" and pct > 88:          # the first member is out
            stop.set()

    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(MID), progress_cb=progress, cancel=stop)
    assert not models.is_downloaded(MID)
    assert _left_behind(home) == []                    # no partial folder, no archive
    assert (home / OTHER / "model.onnx").read_bytes() == b"theirs"


def test_cancel_inside_one_large_member(home, monkeypatch):
    """A single 900 MB .onnx is most of the extraction: cancel is checked every chunk of it."""
    monkeypatch.setattr(models, "_EXTRACT_CHUNK", 1 << 20)
    cancel = _CancelAfter(4)                           # download start, first member, then 2 chunks
    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(MID), cancel=cancel)
    assert cancel.looks < 9                            # stopped mid-member, long before its 9 chunks
    assert not models.is_downloaded(MID) and _left_behind(home) == []


def test_cancel_during_the_move_into_place_rolls_it_back(home, monkeypatch):
    """The rename can't be interrupted: it finishes, then the click is honoured and undone."""
    from pathlib import Path
    stop = threading.Event()
    real_rename = Path.rename

    def rename(self, target):
        out = real_rename(self, target)
        stop.set()                                     # the click lands while the folder moves
        return out

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(MID), cancel=stop)
    assert not models.is_downloaded(MID) and _left_behind(home) == []


def test_a_leftover_folder_of_this_model_is_replaced_not_merged(home):
    (home / MID).mkdir()
    (home / MID / "stale.txt").write_text("from a failed attempt")
    models.download_model(models.find(MID))
    assert models.is_downloaded(MID) and not (home / MID / "stale.txt").exists()


def test_unsafe_archive_members_are_refused(home, tmp_path, monkeypatch):
    bad = tmp_path / "bad.tar.bz2"
    with tarfile.open(bad, "w:bz2") as tf:
        info = tarfile.TarInfo("../escape.onnx")
        info.size = 1
        tf.addfile(info, io.BytesIO(b"x"))
    monkeypatch.setattr(models, "_curl_download", lambda url, dest, *a, **k: shutil.copyfile(bad, dest))
    with pytest.raises(tarfile.FilterError):
        models.download_model(models.find(MID))
    assert not (home.parent / "escape.onnx").exists() and _left_behind(home) == []


def test_cancel_during_the_torch_install_step(home, monkeypatch, tmp_path):
    """SeamlessM4T installs the torch runtime after its bytes arrive ("Verifying and installing
    torch…"): a click there stops it, publishes nothing and never starts the weights."""
    import hashlib
    import sys
    import zipfile

    from thundertalk.core import runtime
    wheel = tmp_path / "component.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("fakepkg/__init__.py", "VALUE = 42\n")
    item = dict(name="fakepkg", version="1", url="https://example.invalid/component.whl",
                sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(), size=wheel.stat().st_size)
    monkeypatch.setattr(runtime, "_MANIFEST", dict(id=runtime.RUNTIME_ID, wheels=[item]))
    monkeypatch.setattr(runtime, "root", lambda: tmp_path / "runtime")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(runtime.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(runtime.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(runtime, "activate", lambda *_: None)
    monkeypatch.setattr(models, "_curl_download", lambda url, dest, *a, **k: shutil.copyfile(wheel, dest))
    weights = []
    monkeypatch.setattr(models, "_hf_snapshot", lambda *a, **k: weights.append(a))
    stop = threading.Event()

    def progress(pct, msg):
        if msg.startswith("Verifying"):
            stop.set()

    seamless = models.find("seamless-m4t-v2-large")
    with pytest.raises(models.DownloadCancelled):
        models.download_model(seamless, progress_cb=progress, cancel=stop)
    assert not runtime.installed() and weights == []
    assert not list(runtime.root().glob(".install-*"))
    assert not models.is_downloaded(seamless.id) and _left_behind(home) == []


def test_a_command_step_stops_promptly_on_cancel():
    stop = threading.Event()
    threading.Timer(0.2, stop.set).start()
    t0 = time.monotonic()
    with pytest.raises(models.DownloadCancelled):
        models._run_cancellable(["sleep", "5"], stop)
    assert time.monotonic() - t0 < 2


def test_the_card_returns_to_download_when_cancelled_while_extracting(qapp, home, monkeypatch):
    from thundertalk.core.settings import Settings
    from thundertalk.ui.pages import models_page
    monkeypatch.setattr(models_page, "detect_hardware", lambda: None)
    page = models_page.ModelsPage(Settings())
    real_extract = models._extract_archive
    clicked = threading.Event()

    def extract(archive, dest, progress_cb, cancel, *a):
        clicked.set()                                  # the user is looking at "Extracting…"
        while not cancel.is_set():
            time.sleep(0.01)
        real_extract(archive, dest, progress_cb, cancel, *a)

    monkeypatch.setattr(models, "_extract_archive", extract)
    cancelled = []
    page.download_cancelled.connect(cancelled.append)
    page.start_download(MID)
    assert clicked.wait(5)
    row = page._find_row(MID)
    row._cancel_link.click()                           # what the user did
    deadline = time.monotonic() + 5
    while not cancelled and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert cancelled == [MID]
    assert not row._btn.isHidden() and row._btn.text() == "Download" and row._dl_unit.isHidden()
    assert not models.is_downloaded(MID) and _left_behind(home) == []
    page.wait_background()
    page.deleteLater()
