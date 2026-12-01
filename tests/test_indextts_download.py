"""IndexTTS downloads every file its port reads (one pinned folder, no PyTorch), and repairs partial
snapshots."""
from pathlib import Path

from thundertalk.core import models, speech
from thundertalk.core.tts_backends import indextts


def _snapshot(root: Path, files) -> Path:
    snap = root / "snap"
    snap.mkdir(parents=True, exist_ok=True)
    for f in files:
        (snap / f).parent.mkdir(parents=True, exist_ok=True)
        (snap / f).write_bytes(b"x")
    return snap


def test_required_files_cover_what_the_port_loads():
    needed = set(indextts._NEEDED)
    assert {"config.yaml", "campplus.safetensors", "reference-stats.safetensors", "w2v-bert/model.safetensors",
            "multilingual_zh_ja_yue_char_del.tiktoken"} <= needed
    assert not any(f.endswith(".pt") for f in needed)                    # nothing needs PyTorch to read
    (main,) = indextts.IndexTTSBackend.info.downloads
    assert main.source == indextts.REPO and main.revision == indextts.REVISION and main.required == indextts._NEEDED
    assert {"*.yaml", "*.tiktoken", "w2v-bert/*"} <= set(main.allow)
    assert indextts.IndexTTSBackend.info.components == ()


def test_partial_snapshot_is_not_complete_and_is_refetched(monkeypatch, tmp_path):
    # What the old generic filter left behind: json + safetensors only.
    snap = _snapshot(tmp_path, ["config.json", "gpt.safetensors", "s2mel.safetensors",
                                "bigvgan.safetensors", "codec.safetensors", "model_manifest.json"])
    monkeypatch.setattr(models, "hf_snapshot_dir", lambda repo: snap)
    main = indextts.IndexTTSBackend.info.downloads[0]
    assert not speech.download_ready(main)
    fetched = []
    monkeypatch.setattr(models, "_hf_snapshot",
                        lambda repo, local, allow, ignore, cb, cancel: fetched.append(allow))
    models.download_repo(main.source, lambda r: models.hf_snapshot_has(r, main.required), None, None,
                         allow=(*models._MLX_ALLOW, *main.allow))
    assert fetched and {"*.yaml", "w2v-bert/*", "*.tiktoken", "*.json"} <= set(fetched[0])
    _snapshot(tmp_path, indextts._NEEDED)
    assert speech.download_ready(main)


def test_other_hf_backends_keep_the_generic_filter(monkeypatch):
    fetched = []
    monkeypatch.setattr(models, "_hf_cache_has", lambda repo: False)
    monkeypatch.setattr(models, "_hf_snapshot",
                        lambda repo, local, allow, ignore, cb, cancel: fetched.append(allow))
    models.download_repo("mlx-community/VoxCPM2-8bit")
    assert fetched == [models._MLX_ALLOW]


def test_ready_from_the_one_folder_without_the_torch_component(monkeypatch, tmp_path):
    """Everything comes from the pinned folder; the port reads it directly (MLX front end)."""
    snap = _snapshot(tmp_path, indextts._NEEDED)
    monkeypatch.setattr(models, "hf_snapshot_dir", lambda repo: snap)
    b = indextts.IndexTTSBackend()
    assert b.is_ready()
    (snap / "w2v-bert" / "model.safetensors").unlink()
    assert not b.is_ready()


def test_load_uses_the_native_front_end(monkeypatch, tmp_path):
    import sys
    import types
    seen = {}

    class Fake:
        def __init__(self, **kw):
            seen.update(kw)
    mod = types.ModuleType("mlx_indextts.generate_v25")
    mod.IndexTTSv25 = Fake
    monkeypatch.setitem(sys.modules, "mlx_indextts.generate_v25", mod)
    b = indextts.IndexTTSBackend()
    monkeypatch.setattr(b, "is_ready", lambda: True)
    monkeypatch.setattr(b, "_snapshot", lambda: tmp_path)
    b.load()
    assert seen["model_dir"] == str(tmp_path) and seen["reference_backend"] == "mlx"


def test_numpy_mel_filters_match_librosa_defaults():
    """The torch-free mel basis equals the torchaudio Slaney one the port used before."""
    import sys

    import numpy as np
    import pytest
    pytest.importorskip("torchaudio")
    sys.path.insert(0, str(indextts._third_party()))
    from mlx_indextts._librosa_free import _mel_filters, mel_filters_np
    for args in [(22050, 1024, 80, 0, None), (16000, 400, 80, 20, 7600)]:
        a, b = mel_filters_np(*args), _mel_filters(*args)
        assert a.shape == b.shape and np.abs(a - b).max() < 1e-6
