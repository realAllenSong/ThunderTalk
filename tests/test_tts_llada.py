"""LLaDA3.0-Live's voice (Chinese + English, Apple GPU, live streaming): what is asked of the model, languages, the
speech API, the CLI's choice of voice, and the real model when downloaded."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from thundertalk.api.speech_stream import SpeechError, TtsHost
from thundertalk.core import speech, tts
from thundertalk.core.gpu_lock import DICTATION_GPU, GPU_LOCK
from thundertalk.core.tts_backends import llada
from thundertalk.core.tts_backends.base import BackendVoice

SR, FRAME, ROOT = 24000, 1920, Path(__file__).resolve().parents[1]


class FakeTalker:
    """Frames of a tone; records what was asked, and calls ``backbone`` once a frame as the real one does."""

    def __init__(self, frames=10):
        self.n, self.calls, self.closed = frames, [], 0

    def backbone(self):
        return None

    def stream(self, text, language, **kw):
        self.calls.append(dict(kw, text=text, language=language))
        try:
            for _ in range(min(self.n, kw["max_frames"])):
                self.backbone()
                yield np.full(FRAME, 0.1, np.float32)
            if self.n > kw["max_frames"]:
                raise RuntimeError("Speech frame limit reached")
        finally:
            self.closed += 1


@pytest.fixture
def loaded(monkeypatch):
    b = llada.LladaBackend()
    b._model = FakeTalker()
    monkeypatch.setattr(b, "is_ready", lambda: True)
    return b


def test_info_voice_and_pinned_download():
    i = llada.LladaBackend.info
    assert (i.id, i.supports_presets, i.supports_clone, i.needs_gpu) == ("llada", True, False, True)
    (d,) = i.downloads
    assert d.kind == "hf-dir" and len(d.revision) == 40 and not any("*" in g or g.endswith(".py") for g in d.allow)
    assert all(f.startswith("talker/") for f in d.allow)          # never the 9 GB thinker beside it
    (v,) = speech.backend("llada").voices()
    assert v.id == "llada:live" and v.language == "multi" and v.gender == "f" and v.blurb_en and v.blurb_zh
    assert speech.backend_id_for(v.id) == "llada" and "llada" in speech.BACKEND_ORDER


def test_every_downloaded_file_has_a_hash_for_the_mirrors():
    entry = json.loads((ROOT / "thundertalk/core/model_manifest.json").read_text())[llada.REPO]
    assert entry["commit"] == llada.REVISION
    assert all(entry["files"][f].get("sha256") or entry["files"][f].get("git") for f in llada.MODEL_FILES)
    size = sum(entry["files"][f]["size"] for f in llada.MODEL_FILES) / 1e6
    assert abs(size - llada.LladaBackend.info.size_mb) < 30


def test_the_licences_travel_with_the_code():
    d = ROOT / "third_party/llada_talker"
    assert "MIT License" in (d / "LICENSE").read_text() and "Apache License" in (d / "LICENSE-APACHE-2.0").read_text()
    assert "inclusionAI" in (d / "NOTICE").read_text()
    spec = (ROOT / "ThunderTalk.spec").read_text()
    assert 'collect_submodules("llada_talker")' in spec and "third_party/llada_talker/{_f}" in spec


def test_not_ready_until_every_file_is_there(tmp_path):
    b = llada.LladaBackend(tmp_path)
    for f in llada.MODEL_FILES:
        assert not b.is_ready()
        (tmp_path / f).parent.mkdir(exist_ok=True)
        (tmp_path / f).write_bytes(b"x")
    assert b.is_ready()
    with pytest.raises(tts.TtsModelMissing):
        llada.LladaBackend(tmp_path / "none").load()


@pytest.mark.parametrize("voice", ["kokoro:0", "llada:nobody", "live", None, tts.ClonePrompt(np.zeros(9, np.float32), "x")])
def test_other_voices_are_refused(loaded, voice):
    with pytest.raises(ValueError):
        loaded.generate("你好。", voice, "chinese")
    assert not loaded._model.calls


@pytest.mark.parametrize("text", ["こんにちは", "안녕하세요", "Привет", "مرحبا"])
def test_other_languages_are_refused_not_mumbled(loaded, text):
    with pytest.raises(ValueError, match="Chinese and English only"):
        loaded.generate(text, "llada:live", "japanese")
    from thundertalk.core.i18n import t
    from thundertalk.ui.studio.workers import friendly_error
    assert friendly_error("other:LLaDA speaks Chinese and English only; …") == t("studio.err.zh_en_only")


def test_chinese_english_accents_and_symbols_are_fine():
    assert all(llada.speakable(t) for t in ("用 Claude 写代码", "Café José, naïve.", "“好”——５µm，３π。🎉", "〇二年，人人々"))


def test_nothing_to_say_is_silence(tmp_path):
    b = llada.LladaBackend(tmp_path)                       # no model there: it must not try to load one
    assert all(len(b.generate(t, "llada:live", "chinese")) == 0 for t in ("", "  ", "🎉", "……"))
    assert list(b.stream("…", "llada:live")) == []


def test_generate_asks_for_the_language_of_the_text_seed_and_style(loaded):
    y = loaded.generate("今天用 Claude 写代码。", "llada:live", "english")
    assert y.dtype == np.float32 and len(y) == 10 * FRAME
    loaded.generate("Good morning.", "llada:live", "english", seed=7919, context={"style": "喜悦"})
    zh, en = loaded._model.calls
    assert (zh["language"], zh["seed"], zh["instruct"]) == ("zh", llada.BASE_SEED, "")
    assert (en["language"], en["seed"], en["instruct"]) == ("en", llada.BASE_SEED + 7919, "喜悦")
    assert loaded.supports_style() and loaded._model.closed == 2


def test_a_runaway_is_stopped_and_returned_for_the_pipeline_to_judge(loaded):
    loaded._model.n = 100_000
    y = loaded.generate("你好。", "llada:live", "chinese")
    assert 3 < len(y) / SR < 12
    assert 3 < sum(map(len, loaded.stream("你好。", "llada:live"))) / SR < 12


def test_pieces_stay_within_what_the_model_card_reads_at_once(loaded):
    s = loaded.chunk_scale("llada:live", "chinese", 2.5)
    assert 80 * s <= 148 and 200 * s <= 480 and loaded.chunk_scale("llada:live", "chinese", 1.0) == 1.0


def test_generation_steps_aside_for_dictation_between_frames(loaded, monkeypatch):
    from thundertalk.core import mlx_runtime
    seen = []
    monkeypatch.setattr(mlx_runtime, "checkpoint", lambda: seen.append(GPU_LOCK._is_owned()))
    loaded.generate("你好。", "llada:live", "chinese")
    assert seen == [True] * 10
    assert "backbone" not in vars(loaded._model)            # unwrapped again


def test_a_live_stream_leaves_the_gpu_free_while_the_listener_waits(loaded):
    it = loaded.stream("你好。", "llada:live")
    next(it)
    got = []
    th = threading.Thread(target=lambda: got.append(DICTATION_GPU.acquire(blocking=False)) or DICTATION_GPU.release())
    th.start()
    th.join()
    assert got == [True]
    it.close()
    assert loaded._model.closed == 1


# ── the speech API ───────────────────────────────────────────────────────

class Kokoro:
    sample_rate, info = SR, SimpleNamespace(id="kokoro", name="Kokoro", needs_gpu=False)

    def is_ready(self):
        return True

    def voices(self):
        return [BackendVoice("kokoro:0", "Maple", "english", "f"), BackendVoice("kokoro:3", "F1", "chinese", "f")]


@pytest.fixture
def api(loaded, monkeypatch):
    def make(bid):
        return {"llada": loaded, "kokoro": Kokoro()}.get(bid) or SimpleNamespace(is_ready=lambda: False)
    h = TtsHost(backend_factory=make)
    monkeypatch.setattr(h, "load", lambda bid: None)
    return h


def test_api_lists_the_voice_and_speaks_with_it_only_when_asked(api):
    assert {"id": "llada:live", "engine": "llada"}.items() <= next(v for v in api.voices()["voices"] if v["engine"] == "llada").items()
    assert next(e for e in api.voices()["engines"] if e["id"] == "llada")["default"] is False
    assert api.resolve(None, None, "你好，今天不错。")[0] == api.resolve(None, None, "Hello there.")[0] == "kokoro"
    for model, voice, text in (("llada", None, "你好。"), ("llada", "alloy", "Hello."), (None, "llada:live", "Hello."), ("llada", "live", "你好。")):
        assert api.resolve(model, voice, text)[:2] == ("llada", "llada:live")
    with pytest.raises(SpeechError) as e:
        api.resolve("llada", None, "こんにちは、元気ですか。")
    assert e.value.status == 400


def test_api_streams_frame_by_frame_and_cancel_stops_the_model(api, loaded):
    assert len(list(api.stream("llada", "llada:live", "chinese", "今天天气不错。明天也不错。"))) == 10 + 1 + 10
    cancel = threading.Event()
    it = api.stream("llada", "llada:live", "chinese", "今天天气不错。", cancel=cancel)
    next(it)
    cancel.set()
    assert list(it) == [] and loaded._model.closed == 3


def test_a_model_that_is_speaking_is_not_let_go_as_idle(api):
    from thundertalk.core import speech
    engine = speech.get_engine()
    it = api.stream("llada", "llada:live", "chinese", "今天天气不错。")
    next(it)
    assert engine.is_busy()
    it.close()
    assert not engine.is_busy()


# ── the CLI ──────────────────────────────────────────────────────────────

def test_cli_knows_the_engine_and_keeps_the_order_of_the_best_ones(monkeypatch):
    from thundertalk import cli
    q = cli.TTS_QUALITY
    assert "llada" in cli.TTS_ENGINES and "llada" not in cli.CLONE_ENGINES
    assert q.index("voxcpm2") < q.index("indextts") < q.index("longcat") < q.index("llada")
    ready = {"llada", "kokoro"}
    for b in speech.BACKEND_ORDER:
        monkeypatch.setattr(speech.backend(b), "is_ready", lambda b=b: b in ready)
    for lang in ("chinese", "english"):
        assert cli.resolve_voice("best", "", lang, {}, mixed=True) == "llada:live"
        assert cli.resolve_voice("llada", "", lang, {}) == "llada:live"
        assert cli.resolve_voice("auto", "", lang, {"studio_voice": "llada:live"}) == "llada:live"
    with pytest.raises(cli.CliError):                       # "multi" means its two languages, not every one
        cli.resolve_voice("llada", "", "japanese", {})
    assert cli._best_voice("japanese", False, {}) is None


def test_studio_shows_the_voice_with_its_sample(monkeypatch):
    from thundertalk.core.tts_backends.previews import load_preview
    from thundertalk.ui.studio import speak_tab
    assert speak_tab._voice_tag(llada.VOICE, True) == "中英文 · 女声" and speak_tab._voice_tag(llada.VOICE, False) == "Chinese and English · female"
    x, sr = load_preview("llada:live")
    assert 2 < len(x) / sr < 12


# ── the real model ───────────────────────────────────────────────────────

needs_model = pytest.mark.skipif(not llada.LladaBackend().is_ready(), reason="LLaDA3.0-Live is not downloaded")


@needs_model
def test_real_model_speaks_from_any_thread_and_repeats():
    b, out = llada.LladaBackend(), {}

    def work(key):
        out[key] = b.generate("你好，今天用 Claude 写代码。", "llada:live", "chinese")
    try:
        for k in (1, 2):                                    # loaded on one thread, used on another
            t = threading.Thread(target=work, args=(k,))
            t.start()
            t.join()
        assert 1.5 < len(tts.trim_silence(out[1])) / SR < 6 and np.abs(out[1]).max() > 0.05
        assert len(out[1]) == len(out[2]) and np.allclose(out[1], out[2], atol=1e-2)
        live = b.stream("This one is stopped early, long before it has finished speaking.", "llada:live", "english")
        assert len(next(live)) == FRAME
        live.close()
        assert not GPU_LOCK._is_owned()
    finally:
        b.unload()


# ── how things are read out ──────────────────────────────────────────────
@pytest.mark.parametrize("text, said", [
    ("价格¥12,999，便宜了8.5%", "价格一万二千九百九十九元，便宜了百分之八点五"),
    ("上线日期是 2027-01-08，备用 1/15", "上线日期是 二零二七年一月八日，备用 一月十五日"),
    ("完成了 1/3", "完成了 三分之一"),
    ("验证码是 493027，订单号 A7-3391", "验证码是 四九三零二七，订单号 A 七 三三九一"),
    ("下午3:30在302会议室", "下午三点三十分在三零二会议室"),
    ("v2.0.1 版本", "二点零点一 版本"),
    ("report_final.pdf 在 ~/.config/app.json 里", "report final 点 P D F 在 app 点 J S O N 里"),
    ("打开 https://openai.com/news 看看", "打开 openai 点 com news 看看"),
    ("[laugh]真不错", "[laugh]真不错"),
    ("他/她都来了", "他/她都来了"),
    ("$1,249.50", "one thousand two hundred forty-nine dollars fifty"),
    ("It costs $1,000", "It costs one thousand dollars"),
    ("in the 1990s", "in the nineteen nineties"),
    ("on 5/20 at 9 a.m.", "on May twentieth at nine AM"),
    ("moved to March 15th, 2026, at 2:30 p.m.", "moved to March fifteenth, twenty twenty-six, at two thirty PM"),
    ("by 2027-01-08", "by January eighth, twenty twenty-seven"),
    ("May 2026 was wet, May 5 was dry", "May twenty twenty six was wet, May fifth was dry"),
    ("Order A7-3391", "Order A seven three three nine one"),
    ("I like it.So do I", "I like it.So do I"),
    ("see report_final.pdf", "see report final dot P D F"),
])
def test_what_is_written_is_said_the_way_people_say_it(text, said):
    assert llada.prepare(text) == said


def test_a_text_without_letters_goes_by_the_chosen_language():
    assert llada.prepare("-3℃", "chinese") == "负三摄氏度"
    assert llada.prepare("-3℃", "english") == "negative three degrees Celsius"
    assert llada.prepare("Room 2 is free", "chinese") == "Room two is free"          # an English line in a Chinese text


@pytest.mark.parametrize("style, said", [
    ("", ""), ("用温柔、安慰的语气说话。", "用温柔、安慰的语气说话。"), ("excited, fast", "语速非常快，喜悦"),
    ("warm and gentle, a little slow", "语速慢一点，安慰"), ("whispering", "音量小"), ("not sad", "not sad"),
    ("like a pirate", "like a pirate"), ("in a deep voice", "语调低"),
])
def test_english_directions_reach_the_model_in_the_words_it_knows(style, said):
    assert llada.direction(style) == said


def test_acted_out_marks_are_not_words_to_be_read_back():
    b = llada.LladaBackend()
    assert b.words("好的，[laugh]没问题 [pause] [1]") == "好的，没问题 [pause] [1]"
    assert all(f"[{t}]" == llada.prepare(f"[{t}]") for t in llada.TAGS)      # and they reach the model whole


def test_dialects_go_by_the_names_the_model_was_taught():
    assert llada.direction("用四川话说") == "西南官话" and llada.direction("Cantonese, happy") == "粤语"


@pytest.mark.parametrize("lang, text, heard", [
    ("chinese", "明天最低 -3℃，最高 12℃，降水概率 40%，出门记得带伞。", "明天最低负三摄氏度，最高十二摄氏度，降水概率百分之四十，出门记得带伞。"),
    ("chinese", "这台笔记本 ¥12,999，比上个月便宜了8.5%。", "这台笔记本一万二千九百九十九元，比上个月便宜了百分之八点五。"),
    ("english", "Between minus three and twelve degrees, with a forty percent chance.", "Between -3 and 12 degrees, with a 40% chance."),
    ("english", "It costs $1,249.50 until 2:30 p.m. today.", "It costs one thousand two hundred forty nine dollars fifty until 2:30 PM today."),
])
def test_a_line_read_right_is_not_made_again_over_how_it_is_written(lang, text, heard):
    from thundertalk.core.tts_verify import error_rate
    assert error_rate(text, heard, lang) == error_rate(heard, text, lang) == 0


def test_the_read_back_still_catches_what_was_dropped():
    from thundertalk.core.tts_verify import error_rate
    assert error_rate("明天最低 -3℃，最高 12℃，出门记得带伞。", "明天最低三，最高十二，出门记得带伞。", "chinese") > 0.12     # units lost
    assert error_rate("他负责这个项目的预算和进度。", "这个项目的预算和进度。", "chinese") > 0.12


@pytest.mark.parametrize("text,heard,lang", [
    ("你居然真的信了？别当真啊。", "哈哈哈，你居然真的信了？别当真啊。", "chinese"),
    ("又下雨了，今天就不出门了。", "唉，又下雨了，今天就不出门了。", "chinese"),
    ("You really believed that?", "Ha ha ha, you really believed that?", "english"),
    ("You really believed that?", "Hahaha! You really believed that?", "english")])
def test_a_laugh_or_a_sigh_that_is_heard_is_no_misread_word(text, heard, lang):
    from thundertalk.core.tts_verify import error_rate
    assert error_rate(text, heard, lang) == 0


def test_words_that_look_like_a_laugh_still_count():
    from thundertalk.core.tts_verify import error_rate
    assert error_rate("哈尔滨今天很冷", "今天很冷", "chinese") > 0.3
    assert error_rate("He has had half a habit", "He habit", "english") > 0.5
