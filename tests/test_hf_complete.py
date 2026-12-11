"""A Hugging Face model counts as downloaded only when its download is complete."""
import json
import shutil

import pytest

from thundertalk.core import models

MLX = "qwen3-asr-17b-mlx"                         # hf://Qwen/Qwen3-ASR-1.7B, in the HF cache
MLX_REPO = "Qwen/Qwen3-ASR-1.7B"
SEAMLESS = "seamless-m4t-v2-large"               # snapshot into ~/.thundertalk/models/<id>
SHARDED = {
    "config.json": b'{"a": 1}',
    "model.safetensors.index.json": json.dumps({"weight_map": {
        "w1": "model-00001-of-00002.safetensors", "w2": "model-00002-of-00002.safetensors"}}).encode(),
    "model-00001-of-00002.safetensors": b"1" * 300,
    "model-00002-of-00002.safetensors": b"2" * 300,
    "tokenizer.json": b"{}",
}
ORDER = ["config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors",
         "model-00002-of-00002.safetensors", "tokenizer.json"]


@pytest.fixture
def hub(isolated_home, monkeypatch):
    import huggingface_hub
    from huggingface_hub import constants
    cache = isolated_home / "hf-hub"
    cache.mkdir()
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: shutil._ntuple_diskusage(1 << 50, 0, 1 << 50))
    from thundertalk.core import runtime
    monkeypatch.setattr(runtime, "install", lambda *a, **k: None)
    monkeypatch.setattr(runtime, "needed", lambda *a, **k: False)
    fake = FakeHub(cache)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    return fake


class FakeHub:
    """snapshot_download over a fake repo: files arrive one by one, as on the Hub;
    ``stop_after`` cancels after that many, leaving the next one as an .incomplete blob."""

    def __init__(self, cache):
        self.cache, self.stop_after, self.written, self.calls = cache, None, [], 0

    def __call__(self, repo_id, revision=None, local_dir=None, dry_run=False, tqdm_class=None, **kw):
        if dry_run:
            return []
        self.calls += 1
        if local_dir is None:
            repo = self.cache / ("models--" + repo_id.replace("/", "--"))
            snap = repo / "snapshots" / "c0ffee"
            (repo / "refs").mkdir(parents=True, exist_ok=True)
            (repo / "refs" / "main").write_text("c0ffee")
            (repo / "blobs").mkdir(exist_ok=True)
        else:
            snap = repo = __import__("pathlib").Path(local_dir)
        snap.mkdir(parents=True, exist_ok=True)
        for n, name in enumerate(ORDER):
            if (snap / name).exists():
                continue                                # resume: what arrived stays
            if self.stop_after is not None and n >= self.stop_after:
                part = (repo / "blobs" / f"{name}.incomplete") if local_dir is None else \
                    (snap / ".cache" / "huggingface" / "download" / f"x.{name}.incomplete")
                part.parent.mkdir(parents=True, exist_ok=True)
                part.write_bytes(SHARDED[name][:10])
                raise models.DownloadCancelled()
            if local_dir is None:
                blob = repo / "blobs" / name
                blob.write_bytes(SHARDED[name])
                (snap / name).symlink_to(blob)
            else:
                (snap / name).write_bytes(SHARDED[name])
            self.written.append(name)
        return str(snap)


def _legacy_snapshot(cache, repo_id, files, commit="0ld"):
    """A snapshot as an older ThunderTalk left it: no download record at all."""
    repo = cache / ("models--" + repo_id.replace("/", "--"))
    snap = repo / "snapshots" / commit
    snap.mkdir(parents=True)
    (repo / "blobs").mkdir(exist_ok=True)
    (repo / "refs").mkdir(exist_ok=True)
    (repo / "refs" / "main").write_text(commit)
    for name, data in files.items():
        blob = repo / "blobs" / f"{commit}-{name}"
        blob.write_bytes(data)
        (snap / name).symlink_to(blob)
    return repo, snap


def test_cancelled_with_one_full_shard_is_not_downloaded(hub):
    hub.stop_after = 3                                  # config, index and shard 1 are complete
    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(MLX))
    snap = models._hf_repo_dir(MLX_REPO) / "snapshots" / "c0ffee"
    assert (snap / "config.json").exists() and (snap / "model-00001-of-00002.safetensors").exists()
    assert not models.is_downloaded(MLX)                # the old check said yes here
    assert not models._hf_cache_has(MLX_REPO)
    assert models.has_files(MLX)                        # so it can still be deleted


def test_cancelled_between_whole_files_is_not_downloaded(hub):
    """Every file present is whole and the index is satisfied, but the tokenizer never came:
    only the download record can tell."""
    hub.stop_after = 4
    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(MLX))
    assert not models.is_downloaded(MLX)


def test_complete_download_is_downloaded(hub):
    models.download_model(models.find(MLX))
    assert models.is_downloaded(MLX)
    marks = models._hf_repo_dir(MLX_REPO) / models._MARKS
    assert [p.name for p in marks.iterdir()] == ["complete-c0ffee.json"]   # no pending left
    assert sorted(json.loads((marks / "complete-c0ffee.json").read_text())["files"]) == sorted(ORDER)


def test_resume_after_cancel_completes(hub):
    hub.stop_after = 3
    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(MLX))
    first = list(hub.written)
    hub.stop_after = None
    models.download_model(models.find(MLX))             # the next Download continues
    assert hub.calls == 2
    assert hub.written[len(first):] == ["model-00002-of-00002.safetensors", "tokenizer.json"]
    assert models.is_downloaded(MLX)


def test_a_file_lost_after_completion_makes_it_incomplete(hub):
    models.download_model(models.find(MLX))
    blob = models._hf_repo_dir(MLX_REPO) / "blobs" / "tokenizer.json"
    blob.unlink()
    assert not models.is_downloaded(MLX)


def test_legacy_complete_snapshot_without_a_record_is_downloaded(hub):
    _legacy_snapshot(hub.cache, MLX_REPO, SHARDED)
    assert models.is_downloaded(MLX)                    # nobody is asked to download again


def test_legacy_snapshot_missing_a_shard_the_index_names_is_not_downloaded(hub):
    files = {k: v for k, v in SHARDED.items() if k != "model-00002-of-00002.safetensors"}
    _legacy_snapshot(hub.cache, MLX_REPO, files)
    assert not models.is_downloaded(MLX)


def test_legacy_snapshot_missing_a_numbered_shard_without_an_index_is_not_downloaded(hub):
    files = {k: v for k, v in SHARDED.items()
             if k not in ("model-00002-of-00002.safetensors", "model.safetensors.index.json")}
    _legacy_snapshot(hub.cache, MLX_REPO, files)
    assert not models.is_downloaded(MLX)


def test_legacy_dangling_or_empty_files_are_not_downloaded(hub):
    repo, snap = _legacy_snapshot(hub.cache, MLX_REPO, SHARDED)
    (repo / "blobs" / "0ld-tokenizer.json").write_bytes(b"")
    assert not models.is_downloaded(MLX)
    (repo / "blobs" / "0ld-tokenizer.json").unlink()
    assert not models.is_downloaded(MLX)


def test_shards_counted_from_zero_are_complete(hub):
    """MOSS ships model-00000-of-00001.safetensors."""
    files = {"config.json": b"{}", "model-00000-of-00001.safetensors": b"w" * 10,
             "model.safetensors.index.json": json.dumps({"weight_map": {"w": "model-00000-of-00001.safetensors"}}).encode()}
    _legacy_snapshot(hub.cache, MLX_REPO, files)
    assert models.is_downloaded(MLX)


def test_an_update_in_progress_does_not_hide_a_legacy_snapshot(hub):
    """A legacy snapshot is adopted before the next download is marked pending."""
    _repo, old = _legacy_snapshot(hub.cache, MLX_REPO, SHARDED)
    hub.stop_after = 1
    with pytest.raises(models.DownloadCancelled):
        models._hf_snapshot(MLX_REPO, None, models._MLX_ALLOW, None, None, None, revision="v9")
    assert models.is_downloaded(MLX)
    assert models.hf_snapshot_dir(MLX_REPO) == old       # the half-fetched newer one is never loaded
    assert models.hf_local_snapshot(MLX_REPO) == old


def test_hf_snapshot_has_needs_a_complete_snapshot(hub):
    hub.stop_after = 3
    with pytest.raises(models.DownloadCancelled):
        models._hf_snapshot(MLX_REPO, None, None, None, None, None)
    assert not models.hf_snapshot_has(MLX_REPO, ["config.json"])
    hub.stop_after = None
    models._hf_snapshot(MLX_REPO, None, None, None, None, None)
    assert models.hf_snapshot_has(MLX_REPO, ["config.json"])


# ── a model folder filled by snapshot_download(local_dir=...) ───────────

def test_seamless_cancelled_with_one_full_shard_then_resumed(hub, isolated_home):
    folder = isolated_home / ".thundertalk" / "models" / SEAMLESS
    hub.stop_after = 3
    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(SEAMLESS))
    assert (folder / "model-00001-of-00002.safetensors").stat().st_size == 300
    assert not models.is_downloaded(SEAMLESS)           # the old check: any .safetensors = downloaded
    assert models.has_files(SEAMLESS)
    hub.stop_after = None
    models.download_model(models.find(SEAMLESS))
    assert models.is_downloaded(SEAMLESS)
    assert (folder / models._MARKS / "complete.json").is_file()


def test_seamless_legacy_folder_without_a_record_is_downloaded(hub, isolated_home):
    folder = isolated_home / ".thundertalk" / "models" / SEAMLESS
    folder.mkdir(parents=True)
    for name, data in SHARDED.items():
        (folder / name).write_bytes(data)
    (folder / ".cache" / "huggingface" / "download").mkdir(parents=True)
    (folder / ".cache" / "huggingface" / "download" / "x.metadata").write_text("meta")
    assert models.is_downloaded(SEAMLESS)
    (folder / "model-00002-of-00002.safetensors").unlink()
    assert not models.is_downloaded(SEAMLESS)


# ── delete still removes a partial download ─────────────────────────────

def test_delete_removes_a_partial_hf_download(hub):
    hub.stop_after = 3
    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(MLX))
    assert models.delete_model(MLX) > 0
    assert not models._hf_repo_dir(MLX_REPO).exists()
    assert not models.has_files(MLX)


def test_delete_removes_a_partial_local_download(hub, isolated_home):
    hub.stop_after = 2
    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(SEAMLESS))
    models.delete_model(SEAMLESS)
    assert not (isolated_home / ".thundertalk" / "models" / SEAMLESS).exists()


def test_the_page_offers_delete_for_a_partial_download(qapp, hub, monkeypatch):
    from thundertalk.core.settings import Settings
    from thundertalk.ui.pages import models_page
    monkeypatch.setattr(models_page, "detect_hardware", lambda: None)
    monkeypatch.setattr(models, "is_variant_compatible", lambda info: True)
    hub.stop_after = 3
    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(MLX))
    page = models_page.ModelsPage(Settings())
    row = page._find_row(MLX)
    assert row._btn.text() == "Download"                # resumes, not "Use"
    assert not row._del_btn.isHidden() and row._del_btn.isEnabled()
    page.wait_background()
    page.deleteLater()
