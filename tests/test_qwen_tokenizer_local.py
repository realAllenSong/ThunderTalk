"""The Qwen3-ASR tokenizer comes from the model folder, not the Hugging Face cache.

Regression: with the cache of Qwen/Qwen3-ASR-0.6B gone, every decode of the tuned
model failed offline (thundertalk serve returned 500) because mlx_qwen3_asr looks the
tokenizer up under its default repo id."""
import shutil
from pathlib import Path

import pytest

MODEL = Path.home() / ".thundertalk" / "models" / "qwen3-asr-06b-tuned-mlx"


@pytest.mark.skipif(not (MODEL / "vocab.json").is_file(), reason="tuned model not downloaded")
def test_seeded_tokenizer_needs_no_hub_cache(tmp_path, monkeypatch):
    pytest.importorskip("mlx_qwen3_asr")
    from mlx_qwen3_asr.config import DEFAULT_MODEL_ID
    from mlx_qwen3_asr.tokenizer import _TokenizerHolder

    from thundertalk.core.asr import seed_tokenizer

    folder = tmp_path / "model"
    folder.mkdir()
    for name in ("vocab.json", "merges.txt", "tokenizer_config.json"):
        if (MODEL / name).is_file():
            shutil.copy(MODEL / name, folder / name)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty-cache"))
    from mlx_qwen3_asr.cache_utils import LRUCache
    monkeypatch.setattr(_TokenizerHolder, "_cache", LRUCache(max_entries=8))   # nothing cached yet
    seed_tokenizer(str(folder))
    tok = _TokenizerHolder.get(DEFAULT_MODEL_ID)
    assert tok.decode(tok.encode("今天天气不错")) == "今天天气不错"


def test_folder_without_tokenizer_files_is_left_alone(tmp_path):
    pytest.importorskip("mlx_qwen3_asr")
    from thundertalk.core.asr import seed_tokenizer
    seed_tokenizer(str(tmp_path))          # nothing to seed from; must not raise
