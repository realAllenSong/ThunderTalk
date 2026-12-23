"""Cohere Transcribe 2.0: an optional English-first recognizer (no hotwords)."""
from __future__ import annotations

import numpy as np
import pytest

from thundertalk.core import models
from thundertalk.core.asr import COHERE_CACHE_BYTES, AsrEngine

COHERE = "cohere-transcribe-2-8bit-mlx"
REPO = "mlx-community/cohere-transcribe-2.0-8bit"


# ── catalog ──────────────────────────────────────────────────────────────

def test_catalog_entry():
    info = models.find(COHERE)
    assert info.backend == "mlx-cohere" and info.download_url == "hf://" + REPO
    assert info.params == "2B" and info.platform == "apple-silicon" and not info.runs_on_cpu
    assert not info.hotword_support
    assert info.languages[0] == "en" and {"zh", "ja", "de"} <= set(info.languages)
    assert info.language_count == 14
    assert 2400 < info.size_mb < 2700


def test_never_the_default_or_the_pick():
    from thundertalk.cli import ASR_QUALITY
    from thundertalk.ui.pages import models_page
    assert COHERE not in ASR_QUALITY                          # `--engine best` keeps choosing ThunderTalk ASR
    assert models.find(COHERE).family != models_page._BEST_FAMILY
    assert models.get_recommended_id("Qwen3-ASR") != COHERE


# ── files on disk ────────────────────────────────────────────────────────

@pytest.fixture
def cache(isolated_home, monkeypatch):
    from huggingface_hub import constants
    hub = isolated_home / "hf-hub"
    hub.mkdir()
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub))
    return hub


FILES = {"config.json": b'{"model_type": "cohere_asr_v2"}', "model.safetensors": b"w" * 64,
         "tokenizer.json": b"{}", "processor_config.json": b"{}"}


def _snapshot(cache, files, commit="c0ffee"):
    repo = cache / ("models--" + REPO.replace("/", "--"))
    snap = repo / "snapshots" / commit
    snap.mkdir(parents=True)
    (repo / "blobs").mkdir()
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(commit)
    for name, data in files.items():
        blob = repo / "blobs" / name
        blob.write_bytes(data)
        (snap / name).symlink_to(blob)
    return repo, snap


def test_complete_snapshot_in_the_hf_cache_is_installed(cache):
    _repo, snap = _snapshot(cache, FILES)
    assert models.is_downloaded(COHERE)
    assert models.get_model_path(COHERE) == "hf://" + REPO
    assert models.hf_local_snapshot(REPO) == snap
    assert models.ids_for_source(str(snap)) == {COHERE}


def test_without_the_tokenizer_it_is_not_installed_but_can_be_deleted_or_resumed(cache):
    _snapshot(cache, {k: v for k, v in FILES.items() if k != "tokenizer.json"})
    assert not models.is_downloaded(COHERE)
    assert models.has_files(COHERE)
    assert models.partial_download_bytes(COHERE) > 0           # Resume shows what is already here


def test_delete_removes_the_repo(cache):
    repo, _snap = _snapshot(cache, FILES)
    assert models.delete_model(COHERE) > 0
    assert not repo.exists() and not models.is_downloaded(COHERE)


def test_download_goes_to_the_hf_cache_with_the_mlx_patterns(cache, monkeypatch):
    import shutil
    seen = {}
    monkeypatch.setattr(models, "_hf_snapshot", lambda repo, local, allow, *a, **k: seen.update(
        repo=repo, local=local, allow=allow))
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: shutil._ntuple_diskusage(1 << 50, 0, 1 << 50))
    models.download_model(models.find(COHERE))
    assert seen == {"repo": REPO, "local": None, "allow": models._MLX_ALLOW}


# ── engine (fake model, no weights) ──────────────────────────────────────

class FakeCohere:
    def __init__(self, texts=("Hello world.",)):
        self.calls, self._texts = [], list(texts)

    def generate(self, audio, *, sample_rate, language, transcript_mode, max_tokens):
        self.calls.append(dict(n=len(audio), sr=sample_rate, language=language, mode=transcript_mode,
                               max_tokens=max_tokens))
        text = self._texts.pop(0) if len(self._texts) > 1 else self._texts[0]
        return type("R", (), {"text": text})()


def _engine(fake):
    eng = AsrEngine()
    eng._cohere_model = fake
    eng._active_backend, eng._model_family, eng._model_id = "mlx-cohere", "Cohere-Transcribe-2", "x"
    return eng


def _speech(seconds):
    """A tone that swells and fades three times a second, like syllables (a steady tone is hum)."""
    t = np.arange(int(16000 * seconds)) / 16000
    return (0.1 * np.sin(2 * np.pi * 200 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) ** 2).astype(np.float32)


def test_clean_transcript_language_auto_and_a_bounded_budget():
    fake = FakeCohere()
    eng = _engine(fake)
    r = eng.recognize(_speech(2.0), 16000)
    assert r.text == "Hello world." and r.backend == "mlx-cohere"
    call = fake.calls[0]
    assert call["language"] == "auto" and call["mode"] == "clean" and call["sr"] == 16000
    assert call["max_tokens"] == 64 + 24 * 2
    eng.recognize(_speech(2.0), 16000, preview=True)
    assert fake.calls[-1]["max_tokens"] < call["max_tokens"]


@pytest.mark.parametrize("code, sent", [("en", "en"), ("zh", "zh"), ("ru", "auto"), ("auto", "auto")])
def test_language_it_knows_is_passed_others_detected(code, sent):
    fake = FakeCohere()
    eng = _engine(fake)
    eng.set_language(code)
    eng.recognize(_speech(1.0), 16000)
    assert fake.calls[0]["language"] == sent


def test_output_in_a_script_the_user_does_not_speak_is_decoded_again():
    fake = FakeCohere(["안녕하세요 여러분", "Hello everyone"])
    eng = _engine(fake)
    eng.set_auto_languages(["zh", "en"])
    assert eng.recognize(_speech(1.5), 16000).text == "Hello everyone"
    assert [c["language"] for c in fake.calls] == ["auto", "en"]


@pytest.mark.parametrize("raw, expected", [
    ("这是一个篇章的结束,也是新篇章的开始。", "这是一个篇章的结束，也是新篇章的开始。"),
    ("桥下净空15米, 该项目完工了吗?", "桥下净空15米，该项目完工了吗？"),
    ("净空15, 该项目", "净空15, 该项目"),
    ("Hello, world: a test?", "Hello, world: a test?"),
])
def test_chinese_gets_fullwidth_punctuation(raw, expected):
    eng = _engine(FakeCohere([raw]))
    eng._itn_enabled = False
    assert eng.recognize(_speech(1.5), 16000).text == expected


def test_hotwords_never_reach_the_model():
    fake = FakeCohere(["call open eye"])
    eng = _engine(fake)
    eng.set_hotwords(["OpenAI", "Claude"])
    assert eng.recognize(_speech(1.5), 16000).text == "call open eye"
    assert len(fake.calls) == 1                                # no second, hinted decode


def test_cache_limit_and_clear_after_every_decode(monkeypatch):
    import mlx.core as mx
    limits, clears = [], []
    real_limit = mx.set_cache_limit
    monkeypatch.setattr(mx, "set_cache_limit", lambda n: (limits.append(n), real_limit(n))[1])
    real_clear = mx.clear_cache
    fake = FakeCohere()

    def generate(*a, **k):
        clears.clear()
        return FakeCohere.generate(fake, *a, **k)
    monkeypatch.setattr(fake, "generate", generate)
    monkeypatch.setattr(mx, "clear_cache", lambda: (clears.append(1), real_clear())[1])
    _engine(fake).recognize(_speech(1.0), 16000)
    assert COHERE_CACHE_BYTES in limits
    assert clears                                              # cleared after the decode, not only before


def test_long_dictation_is_cut_into_windows_and_streams_locally():
    fake = FakeCohere()
    eng = _engine(fake)
    assert eng.max_clip_seconds == 35.0 and eng.uses_gpu and eng.streams_locally
    eng.recognize(_speech(80.0), 16000)
    assert len(fake.calls) >= 3 and all(c["n"] <= 35 * 16000 + 1 for c in fake.calls)


def test_quiet_windows_end_at_the_quietest_point_of_their_last_seconds():
    from thundertalk.core.transcribe import quiet_windows
    x = _speech(80.0)
    x[int(32.0 * 16000): int(32.2 * 16000)] = 0          # the one pause in 30-35 s
    spans = quiet_windows(x, 16000, 35.0)
    assert spans[0] == (0.0, 32.0)
    assert all(b - a <= 35.0 for a, b in spans) and spans[-1][1] == 80.0
    assert all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))


def test_studio_decodes_a_file_in_the_models_own_windows(tmp_path, monkeypatch):
    import soundfile as sf
    from thundertalk.core import transcribe
    path = tmp_path / "long.wav"
    sf.write(path, _speech(80.0), 16000)
    fake = FakeCohere()
    tr = transcribe.transcribe_file(str(path), _engine(fake))
    assert len(fake.calls) == len(tr.segments) == 3        # 35 + 35 + 10 s, no 12-18 s pause spans
    assert sum(c["n"] for c in fake.calls) == 80 * 16000     # windows meet: no padding decoded twice


def test_load_and_unload_under_the_busy_registry(cache, monkeypatch):
    _repo, snap = _snapshot(cache, FILES)
    import mlx_audio.stt.utils as stt
    seen = {}

    class Loaded:
        def parameters(self):
            return {}

    def load_model(path):
        seen["path"], seen["busy"] = path, models.busy_model_ids()
        return Loaded()
    monkeypatch.setattr(stt, "load_model", load_model)
    eng = AsrEngine()
    eng.load_model(models.get_model_path(COHERE), "Cohere-Transcribe-2", "mlx-cohere")
    assert seen == {"path": str(snap), "busy": {COHERE}}       # the cached snapshot, never the Hub
    assert eng.is_loaded and eng.uses_gpu and eng.max_clip_seconds == 35.0
    from thundertalk.core.transcribe import active_model_id
    assert active_model_id(eng) == COHERE
    eng.unload()
    assert not eng.is_loaded and eng._cohere_model is None


# ── Models page card and the Hotwords page ───────────────────────────────

def test_card_text_in_english_and_chinese():
    from thundertalk.core import i18n
    key = f"model.blurb.{COHERE}"
    en, zh = i18n._STRINGS[key]["en"], i18n._STRINGS[key]["zh"]
    assert "English-first" in en and "no hotwords" in en and "Chinese" in en
    assert "英文优先" in zh and "不支持热词" in zh and "中文" in zh
    assert "models.speed.cohere_mlx" in i18n._STRINGS


def test_models_page_card_offers_no_hotwords_and_no_badge(qapp, isolated_home, cache, monkeypatch):
    from thundertalk.core.i18n import t
    from thundertalk.core.settings import Settings
    from thundertalk.ui.pages import models_page
    from PySide6.QtWidgets import QLabel
    monkeypatch.setattr(models_page, "detect_hardware", lambda: None)
    _snapshot(cache, FILES)
    page = models_page.ModelsPage(Settings())
    try:
        row = page._find_row(COHERE)
        texts = [w.text() for w in row.findChildren(QLabel)]
        assert t("models.feature.hotwords") not in texts
        assert t("models.best_for_you") not in texts and row._status_badge is None
        assert row._blurb.text() == t(f"model.blurb.{COHERE}.short")
        assert row._blurb.toolTip() == t(f"model.blurb.{COHERE}")      # the whole text is on hover
        assert not row._del_btn.isHidden()                     # downloaded and not in use: Delete is offered
    finally:
        page.wait_background()
        page.deleteLater()


def test_hotwords_page_says_the_active_model_has_none(qapp, isolated_home):
    from thundertalk.core import state as st
    from thundertalk.core.i18n import t
    from thundertalk.core.settings import Settings
    from thundertalk.ui.pages.hotwords_page import HotwordsPage
    state = st.AppState()
    page = HotwordsPage(Settings(), state)
    state.set_model_ready(COHERE)
    assert not page._info.isHidden()
    assert page._info._label.text() == t("hotwords.unsupported").format(name="Cohere Transcribe 2.0")
    page.deleteLater()


# ── Nano ─────────────────────────────────────────────────────────────────

NANO = "cohere-transcribe-2-nano-8bit-mlx"


def test_nano_catalog_entry_shares_the_engine():
    from thundertalk.cli import ASR_QUALITY
    from thundertalk.core import i18n
    info = models.find(NANO)
    assert info.backend == "mlx-cohere" and info.download_url == "hf://mlx-community/cohere-transcribe-2.0-nano-8bit"
    assert info.params == "0.46B" and not info.hotword_support and 500 < info.size_mb < 650
    assert models._COMMIT.fullmatch(models.HF_REVISIONS["mlx-community/cohere-transcribe-2.0-nano-8bit"])
    assert NANO not in ASR_QUALITY
    for key in ("models.speed.cohere_nano_mlx", "model.blurb." + NANO):
        assert set(i18n._STRINGS[key]) >= {"en", "zh"}
