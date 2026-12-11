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
    # What the loaders open besides config and weights (Qwen: BPE files; SeamlessM4T: sentencepiece).
    "vocab.json": b'{"a": 0}',
    "merges.txt": b"a b",
    "tokenizer_config.json": b"{}",
    "preprocessor_config.json": b"{}",
    "sentencepiece.bpe.model": b"spm",
    "generation_config.json": b'{"text_decoder_lang_to_code_id": {"eng": 3}}',
}
ORDER = ["config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors",
         "model-00002-of-00002.safetensors", "vocab.json", "merges.txt", "tokenizer_config.json",
         "preprocessor_config.json", "sentencepiece.bpe.model", "generation_config.json"]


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


def test_cancelled_before_the_tokenizer_arrived_is_not_downloaded(hub):
    """Every file present is whole and the index is satisfied, but the tokenizer never came."""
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
    assert hub.written[len(first):] == ORDER[3:]       # only what was missing
    assert models.is_downloaded(MLX)


def test_a_file_lost_after_completion_makes_it_incomplete(hub):
    models.download_model(models.find(MLX))
    blob = models._hf_repo_dir(MLX_REPO) / "blobs" / "vocab.json"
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
    (repo / "blobs" / "0ld-merges.txt").write_bytes(b"")
    assert not models.is_downloaded(MLX)
    (repo / "blobs" / "0ld-merges.txt").unlink()
    assert not models.is_downloaded(MLX)


def test_shards_counted_from_zero_are_complete(hub):
    """MOSS ships model-00000-of-00001.safetensors."""
    files = {**{k: SHARDED[k] for k in ("vocab.json", "merges.txt", "tokenizer_config.json")},
             "config.json": b"{}", "model-00000-of-00001.safetensors": b"w" * 10,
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
    assert row._btn.text() == "Resume"                  # continues, not "Use"
    assert not row._del_btn.isHidden() and row._del_btn.isEnabled()
    page.wait_background()
    page.deleteLater()


# ── cross-review findings ────────────────────────────────────────────────

def test_a_retry_during_a_hub_outage_is_not_recorded_as_complete(hub, isolated_home, monkeypatch):
    """[High] Offline, snapshot_download hands back the partial local folder. That must not be
    recorded as complete, or the next retry skips the download."""
    import huggingface_hub
    folder = isolated_home / ".thundertalk" / "models" / SEAMLESS
    hub.stop_after = 3                                  # shard 1 of 2 arrived, then Cancel
    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(SEAMLESS))
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kw: [] if kw.get("dry_run") else kw["local_dir"])   # the Hub is down
    with pytest.raises(models.DownloadIncomplete):
        models.download_model(models.find(SEAMLESS))
    assert not (folder / models._MARKS / "complete.json").exists()
    assert not models.is_downloaded(SEAMLESS)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", hub)               # back online
    hub.stop_after = None
    models.download_model(models.find(SEAMLESS))
    assert hub.calls == 2 and models.is_downloaded(SEAMLESS)


def test_a_download_interrupted_before_its_record_is_written_still_counts(hub):
    """[High] Force-quit after the last file landed, before the record: an old pending mark
    (as an earlier build left it) must not hide a model that passes the strict check."""
    _repo, snap = _legacy_snapshot(hub.cache, MLX_REPO, SHARDED, commit="c0ffee")
    marks = _repo / models._MARKS
    marks.mkdir()
    (marks / "pending-0123456789ab").write_text("4242")
    assert models.is_downloaded(MLX)
    assert models.hf_local_snapshot(MLX_REPO) == snap   # what dictation loads at startup


def test_a_dangling_readme_we_never_download_does_not_hide_a_legacy_snapshot(hub):
    """[Medium] The app's download excludes README files, so a retry can't repair the link:
    it must not count against the snapshot."""
    repo, snap = _legacy_snapshot(hub.cache, MLX_REPO, SHARDED)
    (snap / "README.md").symlink_to(repo / "blobs" / "never-downloaded")
    (snap / "LICENSE").symlink_to(repo / "blobs" / "gone-too")
    assert models.is_downloaded(MLX)
    assert models.hf_local_snapshot(MLX_REPO) == snap
    (repo / "blobs" / "0ld-model-00002-of-00002.safetensors").unlink()            # but a file we fetch, dangling:
    assert not models.is_downloaded(MLX)


@pytest.mark.parametrize("missing", ["vocab.json", "merges.txt", "tokenizer_config.json"])
def test_a_legacy_snapshot_without_its_tokenizer_files_is_not_downloaded(hub, missing):
    """[Medium] Config and weights alone passed; startup chose the snapshot and the tokenizer failed."""
    files = {k: v for k, v in SHARDED.items() if k != missing}
    _legacy_snapshot(hub.cache, MLX_REPO, files)
    assert not models.is_downloaded(MLX)
    assert models.hf_local_snapshot(MLX_REPO) is None
    assert not models._hf_cache_has(MLX_REPO)


def test_a_local_folder_needs_what_its_loader_opens(hub, isolated_home):
    folder = isolated_home / ".thundertalk" / "models" / SEAMLESS
    folder.mkdir(parents=True)
    for name, data in SHARDED.items():
        if name != "preprocessor_config.json":          # AutoProcessor needs it
            (folder / name).write_bytes(data)
    assert not models.is_downloaded(SEAMLESS)
    (folder / "preprocessor_config.json").write_bytes(b"{}")
    assert models.is_downloaded(SEAMLESS)


def test_a_voice_engine_repo_counts_the_files_it_names_outside_the_mlx_patterns(hub):
    """IndexTTS needs config.yaml and a .tiktoken file: required, so never filtered out."""
    files = {"config.yaml": b"a: 1", "gpt.safetensors": b"w" * 5, "vocab.tiktoken": b"t",
             "w2v-bert/config.json": b"{}"}
    repo = "someone/voice"
    _legacy_snapshot(hub.cache, repo, {k: v for k, v in files.items() if "/" not in k})
    snap = models._hf_repo_dir(repo) / "snapshots" / "0ld"
    (snap / "w2v-bert").mkdir()
    (models._hf_repo_dir(repo) / "blobs" / "w2v").write_bytes(b"{}")
    (snap / "w2v-bert" / "config.json").symlink_to(models._hf_repo_dir(repo) / "blobs" / "w2v")
    assert models.hf_snapshot_has(repo, list(files))
    assert not models.hf_snapshot_has(repo, [*files, "missing.yaml"])


# ── cross-review, last round ─────────────────────────────────────────────

def test_seamless_without_generation_config_is_not_installed(hub, isolated_home, monkeypatch):
    """[models.py:509] All shards but no generation_config.json: generate() has no
    target-language map, so every translation would fail."""
    import huggingface_hub
    folder = isolated_home / ".thundertalk" / "models" / SEAMLESS
    folder.mkdir(parents=True)
    for name, data in SHARDED.items():
        if name != "generation_config.json":
            (folder / name).write_bytes(data)
    assert not models.is_downloaded(SEAMLESS)                  # a legacy folder like this
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kw: [] if kw.get("dry_run") else kw["local_dir"])   # offline retry
    with pytest.raises(models.DownloadIncomplete):
        models.download_model(models.find(SEAMLESS))
    assert not (folder / models._MARKS / "complete.json").exists() and not models.is_downloaded(SEAMLESS)


def test_a_dangling_readme_is_not_recorded_so_the_snapshot_stays_usable(hub):
    """[models.py:634] The strict check ignored a dangling README but the record listed it,
    so after a retry the same usable snapshot looked missing again."""
    repo, snap = _legacy_snapshot(hub.cache, MLX_REPO, SHARDED, commit="c0ffee")
    (snap / "README.md").symlink_to(repo / "blobs" / "never-downloaded")
    models._hf_snapshot(MLX_REPO, None, models._MLX_ALLOW, None, None, None)      # the retry
    record = json.loads((repo / models._MARKS / "complete-c0ffee.json").read_text())
    assert "README.md" not in record["files"]
    assert sorted(record["files"]) == sorted(SHARDED)
    assert models.is_downloaded(MLX)
    assert models.hf_local_snapshot(MLX_REPO) == snap


def test_an_older_record_naming_a_dangling_readme_still_counts(hub):
    repo, snap = _legacy_snapshot(hub.cache, MLX_REPO, SHARDED, commit="c0ffee")
    (snap / "README.md").symlink_to(repo / "blobs" / "never-downloaded")
    (repo / models._MARKS).mkdir()
    (repo / models._MARKS / "complete-c0ffee.json").write_text(json.dumps({"files": [*SHARDED, "README.md"]}))
    assert models.is_downloaded(MLX)


# ── Resume after a cancelled download ────────────────────────────────────

@pytest.fixture
def page(qapp, hub, monkeypatch):
    from thundertalk.core.settings import Settings
    from thundertalk.ui.pages import models_page
    monkeypatch.setattr(models_page, "detect_hardware", lambda: None)
    monkeypatch.setattr(models, "is_variant_compatible", lambda info: True)
    monkeypatch.setattr(models_page, "is_variant_compatible", lambda info: True)

    def make():
        p = models_page.ModelsPage(Settings())
        made.append(p)
        return p

    made = []
    yield make
    for p in made:
        p.wait_background()
        p.deleteLater()


def _cancel_midway(hub, model_id, after=3):
    hub.stop_after = after
    with pytest.raises(models.DownloadCancelled):
        models.download_model(models.find(model_id))
    hub.stop_after = None


def test_partial_hf_download_shows_resume_with_the_bytes_kept(hub, page):
    _cancel_midway(hub, MLX)                            # config, index and shard 1, plus shard 2's .incomplete
    kept = sum(len(SHARDED[n]) for n in ORDER[:3]) + 10
    assert models.partial_download_bytes(MLX) == kept
    row = page()._find_row(MLX)
    assert row._btn.text() == "Resume" and row._btn.isEnabled()
    assert not row._hint.isHidden()
    assert row._hint.text() == f"1 KB of {models.find(MLX).size_mb / 1000:.1f} GB downloaded"


def test_partial_local_download_shows_resume_in_chinese(hub, page, monkeypatch):
    from thundertalk.core import i18n
    monkeypatch.setattr(i18n, "LANG", "zh")
    _cancel_midway(hub, SEAMLESS)
    assert models.partial_download_bytes(SEAMLESS) > 0
    row = page()._find_row(SEAMLESS)
    assert row._btn.text() == "继续下载"
    assert row._hint.text().startswith("已下载 ") and row._hint.text().endswith(" / 9.3 GB")


def test_complete_download_shows_use(hub, page):
    models.download_model(models.find(MLX))
    assert models.partial_download_bytes(MLX) == 0
    row = page()._find_row(MLX)
    assert row._btn.text() == "Use" and row._hint.isHidden()


def test_nothing_on_disk_shows_download(hub, page):
    assert models.partial_download_bytes(MLX) == 0
    row = page()._find_row(MLX)
    assert row._btn.text() == "Download" and row._hint.isHidden()


def test_an_archive_model_never_shows_resume(hub, page, isolated_home):
    """curl deletes a cancelled archive's partial file: the next download starts over."""
    models_dir = isolated_home / ".thundertalk" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "sensevoice-small-int8").mkdir()
    (models_dir / "sensevoice-small-int8" / "stray.txt").write_text("x")
    assert models.partial_download_bytes("sensevoice-small-int8") == 0
    assert page()._find_row("sensevoice-small-int8")._btn.text() == "Download"


def test_after_deleting_the_partial_files_the_button_says_download(hub, page, monkeypatch):
    from thundertalk.ui.styled_dialog import StyledDialog
    monkeypatch.setattr(StyledDialog, "confirm", classmethod(lambda cls, *a, **k: True))
    _cancel_midway(hub, MLX)
    p = page()
    row = p._find_row(MLX)
    assert row._btn.text() == "Resume" and not row._del_btn.isHidden()
    p._on_delete_requested(MLX)
    assert row._btn.text() == "Download" and row._hint.isHidden() and row._del_btn.isHidden()
    assert not models.has_files(MLX)


def test_clicking_resume_starts_the_same_download(hub, page, monkeypatch):
    """Same path as Download; a 4.7 GB model was confirmed when it started, so no second prompt."""
    from thundertalk.ui.styled_dialog import StyledDialog
    asked = []
    monkeypatch.setattr(StyledDialog, "confirm", classmethod(lambda cls, *a, **k: asked.append(k) or False))
    _cancel_midway(hub, MLX)
    p = page()
    started = []
    monkeypatch.setattr(p, "_on_download", started.append)       # the path Download takes
    row = p._find_row(MLX)
    assert row._btn.text() == "Resume"
    row._btn.click()
    assert started == [MLX] and asked == []


def test_a_fresh_large_download_is_still_confirmed(hub, page, monkeypatch):
    from thundertalk.ui.styled_dialog import StyledDialog
    asked = []
    monkeypatch.setattr(StyledDialog, "confirm", classmethod(lambda cls, *a, **k: asked.append(k) or False))
    p = page()
    started = []
    monkeypatch.setattr(p, "_on_download", started.append)
    p._find_row(MLX)._btn.click()
    assert len(asked) == 1 and started == []


def test_cancel_turns_download_into_resume_and_resume_finishes(hub, page, qapp):
    """The real worker: a cancel keeps the files and the card offers Resume; Resume completes."""
    import time
    p = page()
    row = p._find_row(MLX)
    hub.stop_after = 3
    p.start_download(MLX)
    deadline = time.monotonic() + 10
    while p.is_downloading(MLX) and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    qapp.processEvents()
    assert row._btn.text() == "Resume" and not row._hint.isHidden()
    hub.stop_after = None
    row._btn.click()                                  # Resume: no "Large download" prompt to block on
    deadline = time.monotonic() + 10
    while (p.is_downloading(MLX) or row._btn.text() != "Use") and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert models.is_downloaded(MLX) and row._btn.text() == "Use" and row._hint.isHidden()
