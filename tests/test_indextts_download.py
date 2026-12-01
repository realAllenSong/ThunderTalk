"""IndexTTS downloads every file its port reads, and repairs partial snapshots."""
from pathlib import Path

from thundertalk.core import models, speech
from thundertalk.core.tts_backends import indextts


def _snapshot(root: Path, files) -> Path:
    snap = root / "snap"
    snap.mkdir(parents=True, exist_ok=True)
    for f in files:
        (snap / f).write_bytes(b"x")
    return snap


def test_required_files_cover_what_the_port_loads():
    needed = set(indextts._NEEDED)
    assert {"config.yaml", "wav2vec2bert_stats.pt", "feat1.pt", "feat2.pt",
            "multilingual_zh_ja_yue_char_del.tiktoken"} <= needed
    main, w2v = indextts.IndexTTSBackend.info.downloads
    assert main.required == indextts._NEEDED and w2v.required == indextts._W2V_NEEDED
    assert {"*.yaml", "*.pt", "*.tiktoken"} <= set(main.allow)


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
    assert fetched and {"*.yaml", "*.pt", "*.tiktoken", "*.json"} <= set(fetched[0])
    _snapshot(tmp_path, indextts._NEEDED)
    assert speech.download_ready(main)


def test_other_hf_backends_keep_the_generic_filter(monkeypatch):
    fetched = []
    monkeypatch.setattr(models, "_hf_cache_has", lambda repo: False)
    monkeypatch.setattr(models, "_hf_snapshot",
                        lambda repo, local, allow, ignore, cb, cancel: fetched.append(allow))
    models.download_repo("mlx-community/VoxCPM2-8bit")
    assert fetched == [models._MLX_ALLOW]


def test_native_front_end_needs_no_torch_and_links_a_model_dir(monkeypatch, tmp_path):
    """With the two converted files IndexTTS is ready without the PyTorch component, and the port
    reads a folder of links (snapshot files + converted files), never a modified cache."""
    from thundertalk.core import runtime
    snap = _snapshot(tmp_path, indextts._NEEDED)
    w2v = _snapshot(tmp_path / "w2v", indextts._W2V_NEEDED)
    monkeypatch.setattr(models, "hf_snapshot_dir", lambda repo: w2v if repo == indextts.W2V_REPO else snap)
    monkeypatch.setattr(models, "get_models_dir", lambda: tmp_path / "models")
    monkeypatch.setattr(runtime, "needed", lambda *a: True)                  # PyTorch component missing
    b = indextts.IndexTTSBackend()
    assert not b.native() and not b.is_ready()
    native = tmp_path / "models" / indextts.NATIVE_DIR
    native.mkdir(parents=True)
    for f in indextts.NATIVE_FILES:
        (native / f).write_bytes(b"y")
    assert b.native() and b.is_ready()
    d = b._model_dir()
    names = {p.name for p in d.iterdir()}
    assert set(indextts._NEEDED) | set(indextts.NATIVE_FILES) <= names
    assert all((d / n).is_symlink() for n in names) and (d / "feat1.pt").resolve() == (snap / "feat1.pt").resolve()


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
