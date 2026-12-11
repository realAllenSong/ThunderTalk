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
    """Everything but the other model and the swap locks (empty files flock needs to keep)."""
    return sorted(p.name for p in models_dir.iterdir() if p.name not in (OTHER, ".locks"))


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
    assert models.find(MID).unpacked_mb == 0 and set(pcts) <= {88, 99}   # unknown size: a steady 88 %


def test_cancel_during_extraction(home):
    stop = threading.Event()

    def progress(pct, msg):
        if msg == "Extracting…":                       # the user sees "Extracting…" and clicks
            stop.set()

    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(MID), progress_cb=progress, cancel=stop)
    assert not models.is_downloaded(MID)
    assert _left_behind(home) == []                    # no partial folder, no archive
    assert (home / OTHER / "model.onnx").read_bytes() == b"theirs"


def _slow_tar(tmp_path, monkeypatch, body: str):
    """A stand-in for /usr/bin/tar: writes into its -C folder as told, slowly."""
    script = tmp_path / "slow-tar"
    script.write_text("#!/bin/sh\n" + 'dest="$4"\n' + body)
    script.chmod(0o755)
    monkeypatch.setattr(models, "_TAR", str(script))


def test_cancel_stops_tar_midway_and_removes_the_partial_folder(home, tmp_path, monkeypatch):
    _slow_tar(tmp_path, monkeypatch, 'mkdir -p "$dest/top"; head -c 1000000 /dev/zero > "$dest/top/model.int8.onnx"\n'
                                     'exec sleep 30\n')
    stop = threading.Event()
    threading.Timer(0.4, stop.set).start()
    t0 = time.monotonic()
    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(MID), cancel=stop)
    assert time.monotonic() - t0 < 2                   # polled every 0.1 s
    assert not models.is_downloaded(MID) and _left_behind(home) == []


def test_a_tar_that_ignores_terminate_is_killed(home, tmp_path, monkeypatch):
    _slow_tar(tmp_path, monkeypatch, "trap '' TERM\n: > \"$dest/.ignoring-term\"\nwhile :; do sleep 0.05; done\n")
    stop = threading.Event()
    clicked = []

    def click_once_tar_ignores_term():
        # Not a fixed delay: on a loaded Mac sh may not have set its trap yet, and the
        # first terminate would then simply work.
        deadline = time.monotonic() + 20
        while not list(home.glob(".extract-*/.ignoring-term")) and time.monotonic() < deadline:
            time.sleep(0.02)
        clicked.append(time.monotonic())
        stop.set()

    threading.Thread(target=click_once_tar_ignores_term, daemon=True).start()
    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(MID), cancel=stop)
    assert 2 <= time.monotonic() - clicked[0] < 5      # 2 s grace after the click, then kill
    assert _left_behind(home) == []


def test_extract_progress_follows_the_unpacked_size(home, tmp_path, monkeypatch):
    _slow_tar(tmp_path, monkeypatch, 'mkdir -p "$dest/top"\n'
                                     'for i in 1 2 3 4; do head -c 250000 /dev/zero > "$dest/top/part$i.onnx"; sleep 0.6; done\n')
    monkeypatch.setattr(models.find(MID), "unpacked_mb", 1)
    seen = []
    models.download_model(models.find(MID), progress_cb=lambda p, m: seen.append((p, m)))
    pcts = [p for p, m in seen if m == "Extracting…"]
    assert pcts == sorted(pcts) and pcts[0] == 88 and pcts[-1] == 99
    assert len({p for p in pcts if 88 < p < 99}) >= 2   # it moved in between
    assert models.is_downloaded(MID)


def test_cancel_during_the_move_into_place_rolls_it_back(home, monkeypatch):
    """The rename can't be interrupted: it finishes, then the click is honoured and undone."""
    import os
    stop = threading.Event()
    real_rename = os.rename

    def rename(src, dst):
        real_rename(src, dst)
        if os.path.basename(dst) == MID:
            stop.set()                                 # the click lands while the folder moves

    monkeypatch.setattr(models.os, "rename", rename)
    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(MID), cancel=stop)
    assert not models.is_downloaded(MID) and _left_behind(home) == []


def test_a_leftover_folder_of_this_model_is_replaced_not_merged(home):
    (home / MID).mkdir()
    (home / MID / "stale.txt").write_text("from a failed attempt")
    models.download_model(models.find(MID))
    assert models.is_downloaded(MID) and not (home / MID / "stale.txt").exists()


def test_unsafe_archive_members_write_nothing_outside_the_staging_folder(home, tmp_path, monkeypatch):
    """bsdtar refuses '..' members and won't write through a symlink (no -P is passed)."""
    bad = tmp_path / "bad.tar.bz2"
    outside = tmp_path / "outside"
    outside.mkdir()
    with tarfile.open(bad, "w:bz2") as tf:
        for name in ("../x.onnx", "../../x.onnx", "top/../../y.onnx", "top/ok.onnx"):
            info = tarfile.TarInfo(name)
            info.size = 1
            tf.addfile(info, io.BytesIO(b"x"))
        link = tarfile.TarInfo("top/link")
        link.type, link.linkname = tarfile.SYMTYPE, str(outside)
        tf.addfile(link)
        info = tarfile.TarInfo("top/link/z.onnx")
        info.size = 1
        tf.addfile(info, io.BytesIO(b"x"))
    monkeypatch.setattr(models, "_curl_download", lambda url, dest, *a, **k: shutil.copyfile(bad, dest))
    before = {p for p in tmp_path.rglob("*")}
    with pytest.raises(RuntimeError, match=r"\.\."):
        models.download_model(models.find(MID))
    assert {p for p in tmp_path.rglob("*")} - before == set()   # nothing new anywhere around it
    assert list(outside.iterdir()) == []
    assert not models.is_downloaded(MID) and _left_behind(home) == []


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

    def extract(archive, dest, progress_cb, cancel, *a, **kw):
        clicked.set()                                  # the user is looking at "Extracting…"
        while not cancel.is_set():
            time.sleep(0.01)
        real_extract(archive, dest, progress_cb, cancel, *a, **kw)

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


# ── cross-review: the CLI installing the same model meanwhile ───────────

def test_a_copy_the_cli_finished_while_the_app_was_staging_is_kept(home, monkeypatch):
    """[Medium] The app must not delete or replace a model folder that became complete
    through another process after its staging began."""
    real = models._extract_archive

    def extract(archive, dest, *a, **kw):
        real(archive, dest, *a, **kw)
        cli = home / MID                               # the CLI's own staging finished and moved in
        cli.mkdir()
        (cli / "model.int8.onnx").write_bytes(b"from the cli")

    monkeypatch.setattr(models, "_extract_archive", extract)
    models.download_model(models.find(MID))
    assert (home / MID / "model.int8.onnx").read_bytes() == b"from the cli"
    assert models.is_downloaded(MID) and _left_behind(home) == [MID]


def test_the_cli_winning_the_race_at_the_rename_is_kept(home, monkeypatch):
    """The check passed, then the CLI moved its copy in just before the app's rename."""
    import os
    real_rename = os.rename

    def rename(src, dst):
        if os.path.basename(dst) == MID and not (home / MID).exists():
            (home / MID).mkdir()
            (home / MID / "model.int8.onnx").write_bytes(b"from the cli")
        real_rename(src, dst)

    monkeypatch.setattr(models.os, "rename", rename)
    models.download_model(models.find(MID))
    assert (home / MID / "model.int8.onnx").read_bytes() == b"from the cli"
    assert _left_behind(home) == [MID]


def test_cancel_during_the_swap_puts_the_previous_folder_back(home, monkeypatch):
    """A leftover (incomplete) folder is moved aside, not deleted, until the new one is in place:
    a cancel during the swap restores it, and nothing else is left behind."""
    import os
    (home / MID).mkdir()
    (home / MID / "notes.txt").write_text("what was there before")
    stop = threading.Event()
    real_rename = os.rename

    def rename(src, dst):
        real_rename(src, dst)
        if os.path.basename(dst) == MID and ".replaced-" not in os.path.basename(src):
            stop.set()                                 # the click lands as the new folder moves in

    monkeypatch.setattr(models.os, "rename", rename)
    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(MID), cancel=stop)
    assert (home / MID / "notes.txt").read_text() == "what was there before"
    assert not models.is_downloaded(MID) and _left_behind(home) == [MID]


# ── cross-review, last round: the CLI publishing just after the check ───

def test_a_copy_published_just_after_the_check_is_put_back_not_moved_aside(home, monkeypatch):
    """The installed check said no, then a process that doesn't take the lock (an older
    ThunderTalk) published: the app moved the finished copy aside. It must go straight back."""
    real = models._archive_complete
    looks = []

    def complete(folder):
        looks.append(folder.name)
        if folder == home / MID and looks.count(MID) == 1:   # right after the first look …
            folder.mkdir()
            (folder / "model.int8.onnx").write_bytes(b"from the cli")   # … the other process publishes
            return False
        return real(folder)

    monkeypatch.setattr(models, "_archive_complete", complete)
    models.download_model(models.find(MID))
    assert (home / MID / "model.int8.onnx").read_bytes() == b"from the cli"
    assert _left_behind(home) == [MID]                       # nothing left moved aside


def test_a_force_quit_after_moving_a_complete_copy_aside_is_repaired(home):
    """Force-quit between "move aside" and "move ours in": no <id>, a complete .replaced-<id>-*.
    The next look restores it instead of hiding the model."""
    aside = home / f".replaced-{MID}-0123abcd"
    aside.mkdir()
    (aside / "model.int8.onnx").write_bytes(b"installed")
    assert models.is_downloaded(MID)
    assert (home / MID / "model.int8.onnx").read_bytes() == b"installed"
    assert _left_behind(home) == [MID]


def test_an_incomplete_moved_aside_leftover_is_not_restored(home):
    aside = home / f".replaced-{MID}-0123abcd"
    aside.mkdir()
    (aside / "notes.txt").write_text("a failed attempt")
    assert not models.is_downloaded(MID) and not (home / MID).exists()


def test_no_repair_while_another_process_is_in_its_swap(home):
    """It holds the lock and will move its own copy in: is_downloaded must not race it."""
    aside = home / f".replaced-{MID}-0123abcd"
    aside.mkdir()
    (aside / "model.int8.onnx").write_bytes(b"installed")
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    ready, done = ctx.Event(), ctx.Event()
    holder = ctx.Process(target=_hold_install_lock, args=(str(home / MID), ready, done))
    holder.start()
    try:
        assert ready.wait(20)
        assert not models.is_downloaded(MID) and not (home / MID).exists()
    finally:
        done.set()
        holder.join(20)
    assert models.is_downloaded(MID)                         # lock released: repaired


def _hold_install_lock(target, ready, done):
    from pathlib import Path

    from thundertalk.core import models as m
    with m._install_lock(Path(target)):
        ready.set()
        done.wait(20)


def test_the_swap_waits_for_another_process_holding_the_lock(home):
    """The app and the CLI take the same per-model lock around check and renames."""
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    ready, done = ctx.Event(), ctx.Event()
    holder = ctx.Process(target=_hold_install_lock, args=(str(home / MID), ready, done))
    holder.start()
    finished = threading.Event()
    try:
        assert ready.wait(20)
        worker = threading.Thread(target=lambda: (models.download_model(models.find(MID)), finished.set()))
        worker.start()
        time.sleep(0.8)
        assert not finished.is_set() and not (home / MID).exists()   # waiting at the swap
    finally:
        done.set()
        holder.join(20)
    worker.join(20)
    assert finished.is_set() and models.is_downloaded(MID)
