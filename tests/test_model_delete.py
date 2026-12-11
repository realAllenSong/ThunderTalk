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
