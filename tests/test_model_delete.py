"""Deleting a downloaded model from the Models page frees its space and nothing else."""
import pytest

from thundertalk.core import models

QWEN = "qwen3-asr-06b-mlx"                    # hf://Qwen/Qwen3-ASR-0.6B, in the HF cache
QWEN_REPO = "Qwen/Qwen3-ASR-0.6B"
SENSEVOICE = "sensevoice-small-int8"          # a folder under ~/.thundertalk/models


@pytest.fixture
def cache(isolated_home, monkeypatch):
    from huggingface_hub import constants
    hub = isolated_home / "hf-hub"
    hub.mkdir()
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub))
    return hub


def _hf_model(cache, repo_id: str, commit: str, weights: bytes, xet: str):
    """A downloaded repo laid out like huggingface_hub 2.x with Xet: snapshot links to
    blobs/, and the weights blob is itself a link into the shared store <cache>/blobs/."""
    from huggingface_hub.utils import _shared_blobs
    repo = cache / ("models--" + repo_id.replace("/", "--"))
    snap = repo / "snapshots" / commit
    snap.mkdir(parents=True)
    (repo / "blobs").mkdir()
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(commit)
    config = repo / "blobs" / "config-etag"
    config.write_bytes(b"{}")
    (snap / "config.json").symlink_to(config)
    for name in ("vocab.json", "merges.txt", "tokenizer_config.json"):   # what the loader also opens
        (snap / name).symlink_to(config)
    blob = repo / "blobs" / "weights-etag"
    blob.write_bytes(weights)
    assert _shared_blobs.publish_blob_to_shared_store(
        blob_path=str(blob), xet_hash=xet, cache_dir=cache, expected_size=len(weights))
    (snap / "model.safetensors").symlink_to(blob)
    return repo, _shared_blobs.shared_blob_path(cache, xet)


def test_deleting_an_hf_model_frees_its_shared_weights_and_leaves_other_repos_alone(cache):
    repo, mine = _hf_model(cache, QWEN_REPO, "aaa", b"qwen-weights" * 100, "ab" + "0" * 62)
    other, theirs = _hf_model(cache, "someone/else", "bbb", b"other-weights", "cd" + "1" * 62)
    assert models.is_downloaded(QWEN) and mine.is_file() and theirs.is_file()

    expected = len(b"qwen-weights" * 100) + len(b"{}") + len(b"aaa")     # weights, config, refs/main
    assert models.model_disk_bytes(QWEN) == expected          # the store payload counts, once
    assert models.delete_model(QWEN) == expected

    assert not repo.exists()
    assert not mine.exists()                                   # the weights themselves, not only the link
    assert not models.is_downloaded(QWEN)
    assert theirs.is_file() and other.is_dir()                 # another repo: untouched
    assert (other / "snapshots" / "bbb" / "model.safetensors").read_bytes() == b"other-weights"


def test_weights_another_repo_also_links_to_are_kept(cache):
    """Same file in two repos: the store keeps one copy; deleting one repo must not free it."""
    from huggingface_hub.utils import _shared_blobs
    xet = "ef" + "2" * 62
    _hf_model(cache, QWEN_REPO, "aaa", b"same", xet)
    other = cache / "models--someone--else"
    (other / "blobs").mkdir(parents=True)
    other_blob = other / "blobs" / "etag"
    other_blob.write_bytes(b"same")
    assert _shared_blobs.publish_blob_to_shared_store(
        blob_path=str(other_blob), xet_hash=xet, cache_dir=cache, expected_size=4)
    assert models.model_disk_bytes(QWEN) == len(b"{}") + len(b"aaa")   # the weights don't count: still needed
    models.delete_model(QWEN)
    assert _shared_blobs.shared_blob_path(cache, xet).is_file()
    assert other_blob.read_bytes() == b"same"


def test_deleting_a_local_folder_model(isolated_home):
    folder = isolated_home / ".thundertalk" / "models" / SENSEVOICE
    folder.mkdir(parents=True)
    (folder / "model.int8.onnx").write_bytes(b"x" * 1000)
    (folder / "tokens.txt").write_bytes(b"abc")
    keep = isolated_home / ".thundertalk" / "models" / "parakeet-tdt-06b-v2-int8"
    keep.mkdir()
    (keep / "model.onnx").write_bytes(b"y")
    assert models.is_downloaded(SENSEVOICE)
    assert models.model_disk_bytes(SENSEVOICE) == 1003
    assert models.delete_model(SENSEVOICE) == 1003
    assert not folder.exists()
    assert not models.is_downloaded(SENSEVOICE)
    assert (keep / "model.onnx").exists()


def test_a_model_in_use_cannot_be_deleted(isolated_home):
    folder = isolated_home / ".thundertalk" / "models" / SENSEVOICE
    folder.mkdir(parents=True)
    (folder / "model.int8.onnx").write_bytes(b"x")
    with pytest.raises(models.ModelInUse):
        models.delete_model(SENSEVOICE, in_use={SENSEVOICE})
    with pytest.raises(ValueError):
        models.delete_model(models.APPLE_SPEECH_ID)
    assert folder.is_dir()


def test_a_model_loaded_right_now_cannot_be_deleted(isolated_home, monkeypatch):
    folder = isolated_home / ".thundertalk" / "models" / SENSEVOICE
    folder.mkdir(parents=True)
    (folder / "model.int8.onnx").write_bytes(b"x")
    monkeypatch.setattr(models, "loaded_model_ids", lambda: {SENSEVOICE})   # e.g. a Studio job's engine
    with pytest.raises(models.ModelInUse):
        models.delete_model(SENSEVOICE)
    assert folder.is_dir()


# ── Models page ──────────────────────────────────────────────────────────

@pytest.fixture
def page(qapp, isolated_home, cache, monkeypatch):
    from thundertalk.core.settings import Settings
    from thundertalk.ui.pages import models_page
    monkeypatch.setattr(models_page, "detect_hardware", lambda: None)
    for name in (SENSEVOICE, "parakeet-tdt-06b-v2-int8"):
        d = isolated_home / ".thundertalk" / "models" / name
        d.mkdir(parents=True)
        (d / "model.onnx").write_bytes(b"x" * 2000)
    settings = Settings()
    settings.set("active_model_id", "parakeet-tdt-06b-v2-int8")
    p = models_page.ModelsPage(settings)
    p.set_active_model("parakeet-tdt-06b-v2-int8")
    yield p
    p.wait_background()
    p.deleteLater()


def test_page_offers_delete_only_for_downloaded_models_not_in_use(page):
    row = page._find_row(SENSEVOICE)
    assert not row._del_btn.isHidden() and row._del_btn.isEnabled()
    assert row._del_btn.text() == "Delete"
    assert page._find_row("parakeet-tdt-06b-v2-int8")._del_btn.isHidden()     # dictation uses it
    assert page._find_row("parakeet-tdt-06b-v3-int8")._del_btn.isHidden()     # not downloaded
    assert page._find_row(models.APPLE_SPEECH_ID)._del_btn.isHidden()          # ships with macOS


def test_page_disables_delete_for_the_studio_model_with_a_reason(page):
    page.set_studio_source(lambda: SENSEVOICE)
    page._refresh_all_rows()
    btn = page._find_row(SENSEVOICE)._del_btn
    assert not btn.isHidden() and not btn.isEnabled()
    assert "Studio" in btn.toolTip()


def test_page_refuses_the_dictation_model_even_when_asked(page, isolated_home, monkeypatch):
    from thundertalk.ui.styled_dialog import StyledDialog
    asked = []
    monkeypatch.setattr(StyledDialog, "confirm", classmethod(lambda cls, *a, **k: asked.append(k) or True))
    page._on_delete_requested("parakeet-tdt-06b-v2-int8")
    assert asked == []
    assert (isolated_home / ".thundertalk" / "models" / "parakeet-tdt-06b-v2-int8").is_dir()


def test_page_confirms_with_the_real_size_then_deletes_and_offers_download_again(page, isolated_home, monkeypatch):
    from thundertalk.ui.styled_dialog import StyledDialog
    asked, deleted = [], []
    monkeypatch.setattr(StyledDialog, "confirm", classmethod(lambda cls, *a, **k: asked.append(k) or True))
    page.model_deleted.connect(lambda mid, msg: deleted.append((mid, msg)))
    page._on_delete_requested(SENSEVOICE)
    assert "SenseVoice-Small" in asked[0]["title"]
    assert "2 KB" in asked[0]["body"]
    assert asked[0]["destructive"] is True
    assert not (isolated_home / ".thundertalk" / "models" / SENSEVOICE).exists()
    row = page._find_row(SENSEVOICE)
    assert row._btn.text() == "Download" and row._del_btn.isHidden()
    assert deleted and deleted[0][0] == SENSEVOICE


def test_page_keeps_the_model_when_the_dialog_is_cancelled(page, isolated_home, monkeypatch):
    from thundertalk.ui.styled_dialog import StyledDialog
    monkeypatch.setattr(StyledDialog, "confirm", classmethod(lambda cls, *a, **k: False))
    page._on_delete_requested(SENSEVOICE)
    assert (isolated_home / ".thundertalk" / "models" / SENSEVOICE).is_dir()


def test_delete_strings_exist_in_english_and_chinese():
    from thundertalk.core import i18n
    for key in ("models.delete", "models.delete_title", "models.delete_body", "models.deleted",
                "models.delete_failed", "models.delete.in_use", "models.delete.studio",
                "models.delete.busy", "models.delete.downloading"):
        assert i18n._STRINGS[key]["en"] and i18n._STRINGS[key]["zh"]


def test_the_manual_pass_frees_the_weights_when_the_cache_api_fails(cache, monkeypatch):
    import huggingface_hub
    repo, mine = _hf_model(cache, QWEN_REPO, "aaa", b"qwen-weights", "ab" + "3" * 62)
    _other, theirs = _hf_model(cache, "someone/else", "bbb", b"other", "cd" + "4" * 62)

    def broken(*_a, **_k):
        raise OSError("cannot scan")

    monkeypatch.setattr(huggingface_hub, "scan_cache_dir", broken)
    models.delete_model(QWEN)
    assert not repo.exists() and not mine.exists()
    assert theirs.is_file()


# ── review fixes ─────────────────────────────────────────────────────────

@pytest.fixture
def fork_scanned_first(monkeypatch):
    """delete_revisions() hands a commit hash to the first repo it finds holding it, and
    the repos are a frozenset: put the fork first so the old bug shows every run."""
    import dataclasses

    import huggingface_hub
    real = huggingface_hub.scan_cache_dir

    def scan(*a, **k):
        info = real(*a, **k)
        return dataclasses.replace(info, repos=sorted(info.repos, key=lambda r: "fork" not in r.repo_id))

    monkeypatch.setattr(huggingface_hub, "scan_cache_dir", scan)

def test_a_fork_with_the_same_commit_hash_is_left_alone(cache, fork_scanned_first):
    """delete_revisions() looks hashes up across the whole cache: a fork sharing the commit
    went too. The plan now runs only when every path in it is inside this repo."""
    repo, mine = _hf_model(cache, QWEN_REPO, "samecommit", b"qwen", "ab" + "5" * 62)
    fork, theirs = _hf_model(cache, "someone/qwen-fork", "samecommit", b"fork", "cd" + "6" * 62)
    models.delete_model(QWEN)
    assert not repo.exists() and not mine.exists()
    assert (fork / "snapshots" / "samecommit" / "model.safetensors").read_bytes() == b"fork"
    assert (fork / "refs" / "main").read_text() == "samecommit"
    assert theirs.is_file()


def test_pruning_old_revisions_leaves_a_fork_with_the_same_commit_alone(cache, fork_scanned_first):
    repo, old_weights = _hf_model(cache, QWEN_REPO, "oldcommit", b"old", "ab" + "7" * 62)
    fork, theirs = _hf_model(cache, "someone/qwen-fork", "oldcommit", b"fork", "cd" + "8" * 62)
    keep = repo / "snapshots" / "newcommit"
    keep.mkdir()
    new_blob = repo / "blobs" / "new-weights"
    new_blob.write_bytes(b"new")
    (keep / "model.safetensors").symlink_to(new_blob)
    (keep / "config.json").symlink_to(repo / "blobs" / "config-etag")
    models._prune_snapshots(QWEN_REPO, keep)
    assert not (repo / "snapshots" / "oldcommit").exists() and not old_weights.exists()
    assert (keep / "model.safetensors").read_bytes() == b"new"
    assert (fork / "snapshots" / "oldcommit" / "model.safetensors").read_bytes() == b"fork"
    assert theirs.is_file()


def test_a_model_being_loaded_cannot_be_deleted(isolated_home, monkeypatch):
    """The Compose lyric check's temporary engine registers with the memory policy only
    after loading; the load itself now marks the model busy."""
    from thundertalk.core import asr
    folder = isolated_home / ".thundertalk" / "models" / SENSEVOICE
    folder.mkdir(parents=True)
    (folder / "model.int8.onnx").write_bytes(b"x")
    seen = {}

    def fake_load(self, model_dir, family, backend="onnx", memory_mode="high"):
        seen["reason"] = models.busy_reason(SENSEVOICE)
        with pytest.raises(models.ModelInUse):
            models.delete_model(SENSEVOICE)

    monkeypatch.setattr(asr.AsrEngine, "_load_model", fake_load)
    asr.AsrEngine().load_model(str(folder), "SenseVoice", "onnx")
    assert seen["reason"] == "loading"
    assert folder.is_dir()
    assert models.busy_reason(SENSEVOICE) == ""                 # released after the load
    assert models.ids_for_source("hf://" + QWEN_REPO) == {QWEN}
    assert models.ids_for_source("/c/hub/models--Qwen--Qwen3-ASR-0.6B/snapshots/aaa") == {QWEN}


def test_page_disables_delete_while_a_model_loads(page):
    with models.busy({SENSEVOICE}):
        page._refresh_all_rows()
        btn = page._find_row(SENSEVOICE)._del_btn
        assert not btn.isHidden() and not btn.isEnabled()
        assert btn.toolTip() == page._delete_block(SENSEVOICE) != ""
    page._refresh_all_rows()
    assert page._find_row(SENSEVOICE)._del_btn.isEnabled()


def test_a_model_being_updated_cannot_be_deleted(cache, monkeypatch):
    repo_id = "Oulasong/ThunderTalk-ASR-0.6B"
    monkeypatch.setitem(models.HF_REVISIONS, repo_id, "v2")
    repo, _ = _hf_model(cache, repo_id, "aaa", b"old", "ab" + "9" * 62)
    seen = {}

    def fake_download(rid, local_dir, allow, ignore, progress_cb, cancel, revision=None):
        seen["reason"] = models.busy_reason(models.TUNED_QWEN_ID)
        with pytest.raises(models.ModelInUse):
            models.delete_model(models.TUNED_QWEN_ID)
        snap = repo / "snapshots" / "bbb"
        snap.mkdir()
        blob = repo / "blobs" / "new"
        blob.write_bytes(b"new")
        (snap / "model.safetensors").symlink_to(blob)
        for name in ("config.json", "vocab.json", "merges.txt", "tokenizer_config.json"):
            (snap / name).symlink_to(repo / "blobs" / "config-etag")
        (repo / "refs" / "v2").write_text("bbb")

    monkeypatch.setattr(models, "_hf_snapshot", fake_download)
    assert models.hf_update(repo_id) is True
    assert seen["reason"] == "updating"
    assert models.busy_reason(models.TUNED_QWEN_ID) == ""
    assert models.delete_model(models.TUNED_QWEN_ID) > 0       # deletable once the update is done


def test_page_says_an_update_is_running(page):
    with models.busy({SENSEVOICE}, "updating"):
        assert page._delete_block(SENSEVOICE) == "A newer version of this model is downloading. " \
                                                 "Try again when it finishes."


def test_the_bytes_reported_are_what_was_really_freed(cache, monkeypatch):
    """Weights a sweep had to keep are not reported as freed."""
    from huggingface_hub.utils import _shared_blobs
    repo, mine = _hf_model(cache, QWEN_REPO, "aaa", b"w" * 500, "ab" + "a" * 62)
    estimate = models.model_disk_bytes(QWEN)
    monkeypatch.setattr(_shared_blobs, "sweep_shared_blob", lambda *a, **k: 0)   # the store won't let go
    freed = models.delete_model(QWEN)
    assert mine.is_file()
    assert freed == estimate - 500 == len(b"{}") + len(b"aaa")
    assert freed <= estimate


def test_page_toast_uses_the_freed_bytes_not_the_estimate(page, monkeypatch):
    from thundertalk.ui.pages import models_page
    from thundertalk.ui.styled_dialog import StyledDialog
    monkeypatch.setattr(StyledDialog, "confirm", classmethod(lambda cls, *a, **k: True))
    monkeypatch.setattr(models_page, "model_disk_bytes", lambda _mid: 5_000_000)
    monkeypatch.setattr(models_page, "delete_model", lambda mid, in_use=(): 2_000_000)
    messages = []
    page.model_deleted.connect(lambda _mid, msg: messages.append(msg))
    page._on_delete_requested(SENSEVOICE)
    assert messages == ["SenseVoice-Small deleted · 2 MB freed"]


# ── second review ────────────────────────────────────────────────────────

def test_an_updater_that_lost_the_race_to_a_delete_does_not_download_again(cache, monkeypatch):
    """The updater saw a pending revision, then a delete ran before it marked the model busy."""
    repo_id = "Oulasong/ThunderTalk-ASR-0.6B"
    monkeypatch.setitem(models.HF_REVISIONS, repo_id, "v2")
    repo, _ = _hf_model(cache, repo_id, "aaa", b"old", "ab" + "b" * 62)
    real_pending = models.hf_update_pending
    calls, downloads = [], []

    def pending_then_deleted(rid):
        result = real_pending(rid)
        calls.append(result)
        if len(calls) == 1:                                    # the unlocked first look …
            models.delete_model(models.TUNED_QWEN_ID)          # … and the delete wins the race
        return result

    monkeypatch.setattr(models, "hf_update_pending", pending_then_deleted)
    monkeypatch.setattr(models, "_hf_snapshot", lambda *a, **k: downloads.append(a))
    assert models.hf_update(repo_id) is False
    assert calls == [True, False]                              # re-checked under the lock
    assert downloads == [] and not repo.exists()
    assert models.busy_reason(models.TUNED_QWEN_ID) == ""


def test_an_updater_refuses_a_model_that_is_being_deleted(cache, monkeypatch):
    repo_id = "Oulasong/ThunderTalk-ASR-0.6B"
    monkeypatch.setitem(models.HF_REVISIONS, repo_id, "v2")
    _hf_model(cache, repo_id, "aaa", b"old", "ab" + "c" * 62)
    downloads = []
    monkeypatch.setattr(models, "_hf_snapshot", lambda *a, **k: downloads.append(a))
    monkeypatch.setattr(models, "_DELETING", {models.TUNED_QWEN_ID})
    assert models.hf_update(repo_id) is False and downloads == []


def test_prune_goes_through_the_cache_api_when_repo_blobs_link_into_the_shared_store(cache, monkeypatch):
    """Resolving the repo's blob links into <cache>/blobs/ made a valid plan look foreign; the
    fallback then left refs/main naming a deleted snapshot and the scanner dropped the repo."""
    from huggingface_hub import scan_cache_dir
    from huggingface_hub.utils import _shared_blobs
    from huggingface_hub.utils._cache_manager import DeleteCacheStrategy
    repo, old_weights = _hf_model(cache, QWEN_REPO, "oldcommit", b"old" * 10, "ab" + "d" * 62)
    keep = repo / "snapshots" / "newcommit"
    keep.mkdir()
    new_blob = repo / "blobs" / "new-weights"
    new_blob.write_bytes(b"new")
    assert _shared_blobs.publish_blob_to_shared_store(
        blob_path=str(new_blob), xet_hash="cd" + "e" * 62, cache_dir=cache, expected_size=3)
    assert new_blob.is_symlink()
    (keep / "model.safetensors").symlink_to(new_blob)
    (keep / "config.json").symlink_to(repo / "blobs" / "config-etag")
    (repo / "refs" / "v2").write_text("newcommit")
    ran = []
    real_execute = DeleteCacheStrategy.execute
    monkeypatch.setattr(DeleteCacheStrategy, "execute", lambda self: ran.append(self) or real_execute(self))
    models._prune_snapshots(QWEN_REPO, keep)
    assert len(ran) == 1                                       # the hub's API did the work
    assert not old_weights.exists()                            # with the old shared weights
    assert not (repo / "refs" / "main").exists()               # its ref went with its snapshot
    info = scan_cache_dir(cache)
    assert info.warnings == []
    [r] = [r for r in info.repos if r.repo_id == QWEN_REPO]
    assert [rev.commit_hash for rev in r.revisions] == ["newcommit"]
    assert (keep / "model.safetensors").read_bytes() == b"new"


def test_the_manual_pass_leaves_no_dangling_ref(cache, fork_scanned_first):
    """When the API is skipped (a fork shares the commit), the old snapshot's ref goes too."""
    from huggingface_hub import scan_cache_dir
    repo, _ = _hf_model(cache, QWEN_REPO, "oldcommit", b"old", "ab" + "f" * 62)
    _hf_model(cache, "someone/qwen-fork", "oldcommit", b"fork", "cd" + "0" * 61 + "1")
    keep = repo / "snapshots" / "newcommit"
    keep.mkdir()
    (repo / "blobs" / "new").write_bytes(b"new")
    (keep / "model.safetensors").symlink_to(repo / "blobs" / "new")
    (keep / "config.json").symlink_to(repo / "blobs" / "config-etag")
    models._prune_snapshots(QWEN_REPO, keep)
    assert not (repo / "refs" / "main").exists()
    assert scan_cache_dir(cache).warnings == []


def test_a_blob_a_failed_sweep_kept_is_not_reported_as_freed(cache, monkeypatch):
    """Its manifest still names a fork deleted by hand, so a second measurement skipped it
    and the toast counted its bytes as freed."""
    from huggingface_hub.utils import _shared_blobs
    xet = "ab" + "1" * 61 + "2"
    repo, store = _hf_model(cache, QWEN_REPO, "aaa", b"w" * 400, xet)
    fork = cache / "models--someone--qwen-fork"
    (fork / "blobs").mkdir(parents=True)
    fork_blob = fork / "blobs" / "etag"
    fork_blob.write_bytes(b"w" * 400)
    assert _shared_blobs.publish_blob_to_shared_store(
        blob_path=str(fork_blob), xet_hash=xet, cache_dir=cache, expected_size=400)
    import shutil
    shutil.rmtree(fork)                                        # the fork, deleted by hand: a stale manifest line
    assert models.model_disk_bytes(QWEN) == 400 + len(b"{}") + len(b"aaa")
    monkeypatch.setattr(_shared_blobs, "sweep_shared_blob", lambda *a, **k: 0)   # the sweep fails
    freed = models.delete_model(QWEN)
    assert store.is_file()
    assert freed == len(b"{}") + len(b"aaa")                   # the 400 bytes still on disk don't count


def _recording_busy(monkeypatch, check):
    """Wrap models.busy so ``check()`` runs as the mark is about to drop."""
    from contextlib import contextmanager
    real = models.busy
    seen = []

    @contextmanager
    def recording(ids, why="loading"):
        with real(ids, why):
            yield
            seen.append(check())

    monkeypatch.setattr(models, "busy", recording)
    return seen


def test_moss_is_published_before_its_busy_mark_drops(monkeypatch):
    import sys
    import types
    from thundertalk.core import diarize, speech
    monkeypatch.setattr(diarize, "_MODEL", None)
    monkeypatch.setattr(diarize, "resolve_model_path", lambda: "/fake/moss")
    monkeypatch.setattr(diarize, "evaluate_model", lambda m: None)
    monkeypatch.setattr(speech, "release_gpu", lambda: None)
    fake = types.ModuleType("mlx_audio.stt.utils")
    fake.load_model = lambda path: object()
    monkeypatch.setitem(sys.modules, "mlx_audio.stt.utils", fake)
    seen = _recording_busy(monkeypatch, lambda: diarize.MODEL_ID in models.loaded_model_ids())
    diarize.load_model()
    assert seen == [True]                                     # no moment where neither guard holds
    monkeypatch.setattr(diarize, "_MODEL", None)


def test_the_translator_is_published_before_its_busy_mark_drops(monkeypatch):
    from thundertalk.core import priority
    from thundertalk.core.translate_process import TranslationProcess
    monkeypatch.setattr(priority, "foreground_active", lambda: True)
    proc = TranslationProcess()
    monkeypatch.setattr(proc, "_call", lambda *a, **k: None)
    monkeypatch.setattr(TranslationProcess, "pid", property(lambda self: 4242))
    seen = _recording_busy(monkeypatch, lambda: proc.is_loaded and "seamless-m4t-v2-large" in models.loaded_model_ids())
    proc.load_model("hf://facebook/seamless-m4t-v2-large")
    assert seen == [True]
    proc._loaded = False


def test_a_studio_engine_stays_busy_until_the_memory_policy_lists_it(isolated_home, monkeypatch):
    from thundertalk.core import asr, transcribe
    folder = isolated_home / ".thundertalk" / "models" / SENSEVOICE
    folder.mkdir(parents=True)
    (folder / "model.int8.onnx").write_bytes(b"x")
    monkeypatch.setattr(transcribe, "_has_model_headroom", lambda info: True)

    def fake_load(self, model_dir, family, backend="onnx", memory_mode="high"):
        self._model_dir, self._model_id, self._recognizer = model_dir, SENSEVOICE, object()

    monkeypatch.setattr(asr.AsrEngine, "_load_model", fake_load)
    seen = _recording_busy(monkeypatch, lambda: SENSEVOICE in models.loaded_model_ids())
    with transcribe.selected_engine(None, SENSEVOICE) as engine:
        assert engine is not None and SENSEVOICE in models.loaded_model_ids()
        with pytest.raises(models.ModelInUse):
            models.delete_model(SENSEVOICE)
    assert seen[-1] is True                                    # the outer mark dropped only once listed
    assert folder.is_dir()


# ── download progress in the button's place ─────────────────────────────

def test_download_progress_is_one_compact_unit_in_the_buttons_place(page, qapp):
    from thundertalk.ui.pages import models_page
    row = page._find_row(SENSEVOICE)
    page.resize(808, 900)
    page.show()
    for _ in range(3):
        qapp.processEvents()
    btn = row._btn                                               # where the Download button sat
    ref_btn = btn.geometry().translated(btn.parentWidget().mapTo(row, btn.parentWidget().rect().topLeft()))
    row.set_downloading(True)
    row.set_progress(12, "20 / 163 MB")
    qapp.processEvents()
    unit, box, bar = row._dl_unit, row._prog_box, row._progress
    assert row._btn.isHidden() and not unit.isHidden()
    assert box.width() == models_page._PROGRESS_W
    assert (row._prog_msg.text(), row._prog_pct.text()) == ("20 / 163 MB", "12%")
    text_bottom = row._prog_msg.geometry().bottom()
    assert 5 <= bar.geometry().top() - text_bottom <= 8      # the bar sits right under its text
    centre = unit.geometry().center().y()
    assert abs(centre - ref_btn.center().y()) <= 1           # centred in the row like the button
    assert unit.geometry().right() == ref_btn.right()
    assert row._prog_msg.font().pixelSize() == 11

    clicks = []
    row.cancel_clicked.connect(clicks.append)
    row._cancel_link.click()
    assert clicks == [SENSEVOICE]
    row.set_cancelling()
    assert row._prog_msg.text() == "Cancelling…" and not row._cancel_link.isEnabled()
    row.download_done(page._active_model)
    assert not row._btn.isHidden() and unit.isHidden()


def test_long_status_is_cut_at_a_word_and_the_percent_stays(page):
    row = page._find_row(SENSEVOICE)
    row.set_downloading(True)
    row.set_progress(96, "Verifying and installing torch…")
    assert row._prog_pct.text() == "96%"
    assert row._prog_msg.text().endswith("…") and " insta" not in row._prog_msg.text()
    assert row._prog_msg.toolTip() == "Verifying and installing torch…"
    row.set_progress(-1, "48 MB")                               # size unknown: no percent
    assert row._prog_pct.isHidden() and row._prog_msg.text() == "48 MB"
