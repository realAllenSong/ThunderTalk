"""Cloud engines: request building, response parsing, error mapping, key
handling, and an end-to-end run against a local OpenAI-compatible server.
No real provider is called and no real key is used."""

from __future__ import annotations

import base64
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from thundertalk.core import cloud

FAKE_PORT = 18765
SECRET = "sk-test-SECRET-0123456789abcdef"


class _MemSettings(dict):
    def set(self, k, v):
        self[k] = v


@pytest.fixture(autouse=True)
def _isolated_keys(monkeypatch, tmp_path):
    monkeypatch.setenv("THUNDERTALK_KEYCHAIN_SERVICE", "ThunderTalk Cloud TEST")
    monkeypatch.setenv("THUNDERTALK_CLOUD_USAGE", str(tmp_path / "cloud_usage.json"))
    monkeypatch.delenv("OPENAI_ADMIN_KEY", raising=False)
    monkeypatch.delenv("THUNDERTALK_OPENAI_ADMIN_KEY", raising=False)
    mem = _MemSettings(language="en")
    monkeypatch.setattr(cloud, "_settings", lambda: mem)
    from thundertalk.core import cloud_usage
    cloud_usage._BILLING_CACHE.clear()
    for pid, p in cloud.PROVIDERS.items():
        monkeypatch.delenv(f"THUNDERTALK_{pid.upper()}_API_KEY", raising=False)
        for name in p.env:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cloud, "_keychain_available", lambda: False)
    cloud.forget_cached_keys()
    cloud._VOICE_CACHE.clear()
    yield
    cloud.forget_cached_keys()


def _tone(seconds=1.0, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _wav(seconds=0.5, sr=24000) -> bytes:
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, _tone(seconds, sr), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _Capture:
    def __init__(self, response, status=200, ctype="application/json"):
        self.calls = []
        self.response, self.status, self.ctype = response, status, ctype

    def __call__(self, req, timeout=0):
        self.calls.append(req)
        if self.status != 200:
            import urllib.error
            body = io.BytesIO(json.dumps({"error": {"message": f"bad key {SECRET}"}}).encode())
            raise urllib.error.HTTPError(req.full_url, self.status, "err", {}, body)
        payload = self.response if isinstance(self.response, bytes) else json.dumps(self.response).encode()

        class R(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        return R(payload)


def _use(monkeypatch, capture):
    monkeypatch.setattr(cloud.urllib.request, "urlopen", capture)


def _fields(req) -> dict:
    body = req.data
    ctype = req.headers.get("Content-type") or req.get_header("Content-type")
    boundary = ctype.split("boundary=")[1].encode()
    out: dict = {}
    for part in body.split(b"--" + boundary):
        if b"Content-Disposition" not in part:
            continue
        head, _, value = part.partition(b"\r\n\r\n")
        name = head.split(b'name="')[1].split(b'"')[0].decode()
        out.setdefault(name, []).append(value[:-2] if value.endswith(b"\r\n") else value)
    return out


# ── ids, catalog, config ─────────────────────────────────────────────────

def test_ids():
    assert cloud.split_id("openai:gpt-transcribe") == ("openai", "gpt-transcribe")
    assert cloud.split_id("kokoro:3") == ("", "")
    assert cloud.split_id("openai:") == ("", "")
    assert not cloud.is_cloud_id("qwen3-asr-06b-int8")


def test_models_find_and_downloaded(monkeypatch):
    from thundertalk.core import models
    info = models.find("groq:whisper-large-v3-turbo")
    assert info.backend == "cloud" and info.size_mb == 0 and "Groq" in info.notes
    assert not models.is_downloaded("groq:whisper-large-v3-turbo")
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    assert models.is_downloaded("groq:whisper-large-v3-turbo")
    assert models.get_model_path("groq:whisper-large-v3-turbo") == "groq:whisper-large-v3-turbo"


def test_custom_needs_base_url_not_key():
    assert not cloud.is_configured("custom")
    cloud.save_config("custom", base_url="http://127.0.0.1:18765/v1/")
    assert cloud.is_configured("custom")
    assert cloud.config("custom")["base_url"] == "http://127.0.0.1:18765/v1"
    with pytest.raises(cloud.CloudError) as e:
        cloud.save_config("custom", base_url="ftp://x")
    assert e.value.code == "cloud_bad_request"


def test_settings_keep_cloud_dictation_model(tmp_path, monkeypatch):
    from thundertalk.core import settings as settings_mod
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"active_model_id": "openai:gpt-transcribe", "studio_engine": "gemini",
                                "studio_voice": "gemini:Kore"}))
    monkeypatch.setattr(settings_mod, "_PATH", path)
    s = settings_mod.Settings()
    assert s.get("active_model_id") == "openai:gpt-transcribe"
    assert s.get("studio_engine") == "gemini" and s.get("studio_voice") == "gemini:Kore"


# ── speech to text ───────────────────────────────────────────────────────

def test_openai_gpt_transcribe_request(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    cap = _Capture({"text": " hello ", "languages": [{"code": "en"}]})
    _use(monkeypatch, cap)
    r = cloud.transcribe("openai:gpt-transcribe", _tone(), language="en", hotwords=["ThunderTalk", "Qwen<3>"])
    assert r.text == "hello" and r.language == "en"
    req = cap.calls[0]
    assert req.full_url == "https://api.openai.com/v1/audio/transcriptions"
    assert req.get_header("Authorization") == f"Bearer {SECRET}"
    f = _fields(req)
    assert f["model"] == [b"gpt-transcribe"] and f["languages[]"] == [b"en"]
    assert f["keywords[]"] == [b"ThunderTalk", b"Qwen 3"]          # no < > per the docs
    assert "language" not in f and "prompt" not in f
    assert f["file"][0][:4] == b"fLaC"


def test_whisper_style_uses_language_and_prompt(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    cap = _Capture({"text": "你好"})
    _use(monkeypatch, cap)
    cloud.transcribe("groq:whisper-large-v3-turbo", _tone(), language="zh", hotwords=["闪电说"])
    f = _fields(cap.calls[0])
    assert cap.calls[0].full_url.startswith("https://api.groq.com/openai/v1/")
    assert f["language"] == [b"zh"]
    prompt = f["prompt"][0].decode()
    assert prompt.startswith("以下是") and prompt.endswith("闪电说")   # Simplified + hotword


def test_auto_language_sends_no_hint(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    cap = _Capture({"text": "x"})
    _use(monkeypatch, cap)
    cloud.transcribe("openai:whisper-1", _tone(), language="auto")
    f = _fields(cap.calls[0])
    assert "language" not in f and "languages[]" not in f


def test_elevenlabs_scribe(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", SECRET)
    cap = _Capture({"text": "hi there", "language_code": "eng", "words": [
        {"text": "hi", "type": "word", "start": 0.1, "end": 0.3},
        {"text": " ", "type": "spacing", "start": 0.3, "end": 0.35},
        {"text": "there", "type": "word", "start": 0.35, "end": 0.7}]})
    _use(monkeypatch, cap)
    r = cloud.transcribe("elevenlabs:scribe_v2", _tone(), language="en")
    assert r.text == "hi there" and r.words == [(0.1, 0.3, "hi"), (0.35, 0.7, "there")]
    req = cap.calls[0]
    assert req.full_url == "https://api.elevenlabs.io/v1/speech-to-text"
    assert req.get_header("Xi-api-key") == SECRET
    assert _fields(req)["model_id"] == [b"scribe_v2"] and _fields(req)["language_code"] == [b"en"]


def test_gemini_interactions_request_and_parse(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    cap = _Capture({"steps": [{"type": "thought"}, {"type": "model_output", "content": [
        {"type": "text", "text": "Good "}, {"type": "text", "text": "morning."}]}]})
    _use(monkeypatch, cap)
    r = cloud.transcribe("gemini:gemini-3.8-flash", _tone(), language="en", hotwords=["ThunderTalk"])
    assert r.text == "Good morning."
    req = cap.calls[0]
    assert req.full_url == "https://generativelanguage.googleapis.com/v1beta/interactions"
    assert req.get_header("X-goog-api-key") == SECRET
    assert req.get_header("Api-revision") == cloud.GEMINI_API_REVISION
    body = json.loads(req.data)
    assert body["model"] == "gemini-3.8-flash"
    text, audio = body["input"]
    assert text["type"] == "text" and "English" in text["text"] and "ThunderTalk" in text["text"]
    assert audio["type"] == "audio" and audio["mime_type"] == "audio/flac"
    assert base64.b64decode(audio["data"])[:4] == b"fLaC"


def test_gemini_generatecontent_shape_also_parses():
    data = {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
    assert cloud._gemini_text(data, "Gemini") == "ok"


@pytest.mark.parametrize("status,code", [(401, "cloud_auth"), (403, "cloud_auth"), (429, "cloud_quota"),
                                         (413, "cloud_too_large"), (400, "cloud_bad_request"),
                                         (503, "cloud_network")])
def test_http_errors_map_and_never_leak_the_key(monkeypatch, status, code):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setattr(cloud.time, "sleep", lambda s: None)
    _use(monkeypatch, _Capture({}, status=status))
    with pytest.raises(cloud.CloudError) as e:
        cloud.transcribe("openai:gpt-transcribe", _tone())
    assert e.value.code == code
    assert SECRET not in str(e.value) and SECRET[3:] not in str(e.value)


def test_no_key_fails_before_any_request(monkeypatch):
    cap = _Capture({"text": "x"})
    _use(monkeypatch, cap)
    with pytest.raises(cloud.CloudError) as e:
        cloud.transcribe("openai:gpt-transcribe", _tone())
    assert e.value.code == "cloud_no_key" and not cap.calls


def test_timeout_maps(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)

    def boom(req, timeout=0):
        raise TimeoutError("timed out")
    monkeypatch.setattr(cloud.urllib.request, "urlopen", boom)
    with pytest.raises(cloud.CloudError) as e:
        cloud.transcribe("openai:gpt-transcribe", _tone())
    assert e.value.code == "cloud_timeout"


def test_bad_json_maps(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    _use(monkeypatch, _Capture(b"<html>oops</html>"))
    with pytest.raises(cloud.CloudError) as e:
        cloud.transcribe("openai:gpt-transcribe", _tone())
    assert e.value.code == "cloud_bad_response"


# ── engine integration ───────────────────────────────────────────────────

def test_asr_engine_cloud_backend(monkeypatch):
    from thundertalk.core.asr import AsrEngine
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    cap = _Capture({"text": "hello world"})
    _use(monkeypatch, cap)
    eng = AsrEngine()
    eng.load_model("openai:gpt-transcribe", "Cloud-OpenAI", "cloud")
    assert eng.is_loaded and eng.is_cloud and not eng.uses_gpu
    assert eng.current_model == "openai:gpt-transcribe" and eng.max_clip_seconds == 600.0
    assert eng.recognize(_tone(2.0), 16000, preview=True).text == "" and not cap.calls   # previews are free
    assert eng.recognize(_tone(2.0), 16000).text == "hello world" and len(cap.calls) == 1
    from thundertalk.core.transcribe import active_model_id
    assert active_model_id(eng) == "openai:gpt-transcribe"
    eng.unload()
    assert not eng.is_loaded


def test_asr_engine_refuses_without_key():
    from thundertalk.core.asr import AsrEngine
    with pytest.raises(cloud.CloudError) as e:
        AsrEngine().load_model("openai:gpt-transcribe", "Cloud-OpenAI", "cloud")
    assert e.value.code == "cloud_no_key"


def test_long_audio_is_split_under_the_upload_limit(monkeypatch):
    from thundertalk.core.asr import AsrEngine
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    cap = _Capture({"text": "part"})
    _use(monkeypatch, cap)
    eng = AsrEngine()
    eng.load_model("openai:gpt-transcribe", "Cloud-OpenAI", "cloud")
    x = np.tile(np.concatenate([_tone(3.0), np.zeros(8000, np.float32)]), 300)   # ~17.5 min
    r = eng.recognize(x, 16000)
    assert len(cap.calls) >= 2 and r.text
    assert all(len(c.data) < 25 * 1024 * 1024 for c in cap.calls)


def test_live_preview_off_for_cloud_dictation():
    from thundertalk.core.live_preview import preview_wanted
    assert preview_wanted(dict(live_preview=True, active_model_id="qwen3-asr-06b-int8"))
    assert not preview_wanted(dict(live_preview=True, active_model_id="openai:gpt-transcribe"))


def _speech_take(seconds):
    sr = 16000
    t = np.arange(sr * seconds) / sr
    return (0.3 * np.sin(2 * np.pi * 220 * t) * ((t % 6) < 5)).astype(np.float32)   # 1 s pause every 6 s


def test_cloud_stream_sends_each_piece_once_and_final_only_the_tail(monkeypatch, qapp):
    import time as _t
    from thundertalk.core import cloud_stream
    from thundertalk.core.asr import AsrEngine
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setattr(cloud_stream, "TICK_S", 0.01)
    sent = []

    def fake_transcribe(model_id, samples, sr=16000, **kw):
        sent.append((len(samples) / sr, kw.get("previous", "")))
        return cloud.Transcription(f"part{len(sent)}")
    monkeypatch.setattr(cloud, "transcribe", fake_transcribe)
    sr, take = 16000, _speech_take(30)
    eng = AsrEngine()
    eng.load_model("openai:gpt-transcribe", "Cloud-OpenAI", "cloud")
    cur = {"n": 0}
    stream = cloud_stream.CloudStream(lambda: take[:cur["n"]], lambda x, prev: eng.cloud_segment(x, prev).text)
    eng.attach_stream(stream)
    stream.start()
    for n in range(0, len(take) + 1, sr // 2):               # half a second at a time
        cur["n"] = n
        _t.sleep(0.03)
    stream.stop()
    assert stream.segments >= 2
    r = eng.recognize(take)
    assert abs(sum(s for s, _p in sent) - 30.0) < 0.05     # every second sent exactly once
    assert sent[-1][0] < 12 and sent[-1][1].startswith("part1")   # tail only, with the text so far
    assert r.text.startswith("part1") and r.text.endswith(f"part{len(sent)}")
    eng.recognize(take)                                      # one-shot: a retry sends it all
    assert sent[-1][0] == 30.0


def test_cloud_stream_failure_falls_back_to_whole_take(monkeypatch, qapp):
    import time as _t
    from thundertalk.core import cloud_stream
    from thundertalk.core.asr import AsrEngine
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setattr(cloud_stream, "TICK_S", 0.01)
    calls = []

    def flaky(model_id, samples, sr=16000, **kw):
        calls.append(len(samples) / sr)
        if len(calls) == 1:
            raise cloud.CloudError("cloud_network", "down")
        return cloud.Transcription("all of it")
    monkeypatch.setattr(cloud, "transcribe", flaky)
    take = _speech_take(20)
    eng = AsrEngine()
    eng.load_model("openai:gpt-transcribe", "Cloud-OpenAI", "cloud")
    stream = cloud_stream.CloudStream(lambda: take, lambda x, prev: eng.cloud_segment(x, prev).text)
    eng.attach_stream(stream)
    stream.start()
    _t.sleep(0.3)
    stream.stop()
    assert eng.recognize(take).text == "all of it" and calls[-1] == 20.0


def test_stream_never_leaks_into_another_clip(monkeypatch, qapp):
    """Studio transcribes files with the same engine: a streamed prefix must
    only be used for the take it followed."""
    import time as _t
    from thundertalk.core import cloud_stream
    from thundertalk.core.asr import AsrEngine
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setattr(cloud_stream, "TICK_S", 0.01)
    sent = []
    monkeypatch.setattr(cloud, "transcribe",
                        lambda m, x, sr=16000, **kw: sent.append(len(x) / sr) or cloud.Transcription("t"))
    take, other = _speech_take(20), _speech_take(20) * 0.5
    eng = AsrEngine()
    eng.load_model("openai:gpt-transcribe", "Cloud-OpenAI", "cloud")
    stream = cloud_stream.CloudStream(lambda: take, lambda x, prev: eng.cloud_segment(x, prev).text)
    eng.attach_stream(stream)
    stream.start()
    _t.sleep(0.3)
    stream.stop()
    eng.recognize(other)
    assert sent[-1] == 20.0


def test_previous_text_reaches_the_prompt(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    cap = _Capture({"text": "x"})
    _use(monkeypatch, cap)
    cloud.transcribe("openai:whisper-1", _tone(), previous="前面说的话")
    assert _fields(cap.calls[0])["prompt"][0].decode().endswith("前面说的话")
    cloud.transcribe("openai:gpt-transcribe", _tone(), previous="earlier words")
    assert _fields(cap.calls[1])["prompt"][0].decode().endswith("earlier words")


def test_cli_auto_and_best_never_pick_cloud(monkeypatch):
    from thundertalk import cli
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setattr("thundertalk.core.models.is_downloaded",
                        lambda mid: mid == "apple-speech" or cloud.is_cloud_id(mid))
    s = {"active_model_id": "openai:gpt-transcribe"}
    assert cli.resolve_asr("auto", s) == "apple-speech"
    assert cli.resolve_asr("best", s) == "apple-speech"
    assert cli.resolve_asr("openai:gpt-transcribe", s) == "openai:gpt-transcribe"
    with pytest.raises(cli.CliError) as e:
        cli.resolve_asr("gemini:gemini-3.8-flash", s)
    assert e.value.code == "cloud_no_key"


# ── text to speech ───────────────────────────────────────────────────────

def test_openai_speech(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    cap = _Capture(_wav(0.5, 24000))
    _use(monkeypatch, cap)
    x = cloud.synthesize("openai", "Hello", "marin")
    assert abs(len(x) / cloud.TTS_RATE - 0.5) < 0.01
    body = json.loads(cap.calls[0].data)
    assert body == {"model": "gpt-4o-mini-tts", "input": "Hello", "voice": "marin", "response_format": "wav"}


def test_gemini_speech(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    data = base64.b64encode(_wav(0.4, 24000)).decode()
    cap = _Capture({"steps": [{"type": "model_output", "content": [
        {"type": "audio", "data": data, "mime_type": "audio/wav"}]}]})
    _use(monkeypatch, cap)
    x = cloud.synthesize("gemini", "你好", "Kore")
    assert abs(len(x) / cloud.TTS_RATE - 0.4) < 0.01
    body = json.loads(cap.calls[0].data)
    assert body["model"] == "gemini-3.8-flash-tts"
    assert body["generation_config"]["speech_config"] == [{"voice": "Kore"}]
    assert body["input"][0]["type"] == "user_input"


def test_gemini_raw_l16_audio():
    pcm = (np.zeros(2400, dtype="<i2")).tobytes()
    assert len(cloud._decode_audio(pcm, "audio/l16;rate=24000")) == 2400


def test_elevenlabs_speech_pcm(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", SECRET)
    cap = _Capture((np.zeros(4800, dtype="<i2")).tobytes())
    _use(monkeypatch, cap)
    x = cloud.synthesize("elevenlabs", "hi", "abc123")
    assert len(x) == 4800
    assert cap.calls[0].full_url == "https://api.elevenlabs.io/v1/text-to-speech/abc123?output_format=pcm_24000"
    assert json.loads(cap.calls[0].data) == {"text": "hi", "model_id": "eleven_multilingual_v2"}


def test_speech_engine_lists_only_configured_cloud(monkeypatch):
    from thundertalk.core import speech
    ids = [b.info.id for b in speech.backends()]
    assert "openai" not in ids
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    ids = [b.info.id for b in speech.backends()]
    assert "openai" in ids
    b = speech.backend("openai")
    assert not b.info.needs_gpu and b.stochastic is False and b.open_voices
    assert speech.backend_id_for("openai:cedar") == "openai"


def test_speech_engine_synthesizes_with_cloud(monkeypatch):
    from thundertalk.core import speech
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    cap = _Capture(_wav(0.6, 24000))
    _use(monkeypatch, cap)
    r = speech.SpeechEngine().synthesize("Hello there.", "openai:any-new-voice", language="english")
    assert r.sample_rate == 24000 and r.duration > 0.3
    assert json.loads(cap.calls[0].data)["voice"] == "any-new-voice"


# ── delivery direction (speak --style) ───────────────────────────────────

def _gemini_audio(seconds=0.4):
    data = base64.b64encode(_wav(seconds, 24000)).decode()
    return {"steps": [{"type": "model_output", "content": [{"type": "audio", "data": data, "mime_type": "audio/wav"}]}]}


@pytest.mark.parametrize("model", ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"])
def test_gemini_style_rides_on_the_text_as_speech_metadata(monkeypatch, model):
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    cap = _Capture(_gemini_audio())
    _use(monkeypatch, cap)
    cloud.synthesize("gemini", "Hello there.", "Callirrhoe", model=model, style="  warm, upbeat, a little fast ")
    body = json.loads(cap.calls[0].data)
    assert body["model"] == model
    assert body["generation_config"]["speech_config"] == [{"voice": "Callirrhoe"}]
    part = body["input"][0]["content"][0]
    assert part == {"type": "text", "text": "Hello there.",
                    "annotations": [{"type": "speech_metadata", "style": "warm, upbeat, a little fast"}]}
    assert cap.calls[0].get_header("X-goog-api-key") == SECRET       # the key goes in the header, never the body
    assert SECRET not in cap.calls[0].data.decode()


def test_gemini_without_style_sends_plain_text(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    cap = _Capture(_gemini_audio())
    _use(monkeypatch, cap)
    cloud.synthesize("gemini", "Hello.", "Kore", style="   ")
    assert json.loads(cap.calls[0].data)["input"][0]["content"][0] == {"type": "text", "text": "Hello."}


def test_older_gemini_tts_model_gets_no_style(monkeypatch):
    # gemini-2.x TTS answers HTTP 400 to speech_metadata: the style is dropped, the speech still made
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    cap = _Capture(_gemini_audio())
    _use(monkeypatch, cap)
    assert not cloud.style_supported("gemini", "gemini-2.5-flash-preview-tts")
    cloud.synthesize("gemini", "Hello.", "Kore", model="gemini-2.5-flash-preview-tts", style="calm")
    assert "annotations" not in json.loads(cap.calls[0].data)["input"][0]["content"][0]


def test_openai_style_is_instructions_only_on_gpt_tts(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    cap = _Capture(_wav(0.3, 24000))
    _use(monkeypatch, cap)
    cloud.synthesize("openai", "Hi", "marin", style="whisper it")
    assert json.loads(cap.calls[0].data)["instructions"] == "whisper it"
    cloud.synthesize("openai", "Hi", "marin", model="tts-1", style="whisper it")
    assert "instructions" not in json.loads(cap.calls[1].data)


def test_elevenlabs_has_no_style(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", SECRET)
    cap = _Capture((np.zeros(4800, dtype="<i2")).tobytes())
    _use(monkeypatch, cap)
    assert not cloud.style_supported("elevenlabs")
    cloud.synthesize("elevenlabs", "hi", "abc123", style="excited")
    assert json.loads(cap.calls[0].data) == {"text": "hi", "model_id": "eleven_multilingual_v2"}


class _RateLimitedOnce(_Capture):
    """First call: Google's free-tier 429 with a RetryInfo delay; then audio."""

    def __call__(self, req, timeout=0):
        if not self.calls:
            self.calls.append(req)
            import urllib.error
            err = {"error": {"code": 429, "message": "Quota exceeded", "details": [
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "21s"}]}}
            raise urllib.error.HTTPError(req.full_url, 429, "err", {}, io.BytesIO(json.dumps(err).encode()))
        return super().__call__(req, timeout)


def test_per_minute_429_waits_as_told_and_retries_once(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    slept = []
    monkeypatch.setattr(cloud.time, "sleep", slept.append)
    cap = _RateLimitedOnce(_gemini_audio())
    _use(monkeypatch, cap)
    x = cloud.synthesize("gemini", "Hello.", "Kore")
    assert len(cap.calls) == 2 and slept == [22.0] and len(x) > 0


def test_429_with_a_long_wait_fails_at_once(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    monkeypatch.setattr(cloud.time, "sleep", lambda s: pytest.fail("must not wait"))
    import urllib.error

    def daily(req, timeout=0):
        body = json.dumps({"error": {"details": [{"retryDelay": "3600s"}]}}).encode()
        raise urllib.error.HTTPError(req.full_url, 429, "err", {}, io.BytesIO(body))
    _use(monkeypatch, daily)
    with pytest.raises(cloud.CloudError) as e:
        cloud.synthesize("gemini", "Hello.", "Kore")
    assert e.value.code == "cloud_quota"


def test_speech_engine_sends_style_and_one_request_per_paragraph(monkeypatch):
    from thundertalk.core import speech
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    cap = _Capture(_gemini_audio(1.0))
    _use(monkeypatch, cap)
    text = ("ThunderTalk turns speech into text on your Mac. It runs offline and costs nothing. "
            "It also reads text aloud in many voices, and it can follow a direction on how to say it.")
    r = speech.SpeechEngine().synthesize(text, "gemini:Callirrhoe", language="english", style="bright, friendly")
    assert len(cap.calls) == 1 and r.duration > 0.5                    # 3 sentences, one paragraph → one request
    part = json.loads(cap.calls[0].data)["input"][0]["content"][0]
    assert part["text"] == text and part["annotations"][0]["style"] == "bright, friendly"


def test_cli_speak_gemini_style_end_to_end(monkeypatch, tmp_path):
    from thundertalk import cli
    from thundertalk.core import settings as settings_mod
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(settings_mod, "_PATH", tmp_path / ".thundertalk/settings.json")
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    cap = _Capture(_gemini_audio(0.8))
    _use(monkeypatch, cap)
    events = []
    monkeypatch.setattr(cli, "_Out", lambda: type("O", (), {
        "emit": lambda self, **e: events.append(e), "stage": lambda self, l: None,
        "progress": lambda self, v: None})())
    out = tmp_path / "vo.wav"
    rc = cli.main(["speak", "--text", "Hello from ThunderTalk.", "--engine", "gemini", "--voice", "gemini:Callirrhoe",
                   "--style", "calm and warm", "--out", str(out)])
    res = events[-1]
    assert rc == 0 and res["ok"] and res["engine"] == "gemini" and res["style"] == "calm and warm"
    assert res["voice"] == "gemini:Callirrhoe" and out.exists() and res["duration"] > 0.5
    assert json.loads(cap.calls[0].data)["input"][0]["content"][0]["annotations"][0]["style"] == "calm and warm"
    assert SECRET not in json.dumps(events)


def test_cli_speak_model_is_per_request_and_cloud_only(monkeypatch, tmp_path):
    from thundertalk import cli
    from thundertalk.core import settings as settings_mod
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(settings_mod, "_PATH", tmp_path / ".thundertalk/settings.json")
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)
    cap = _Capture(_gemini_audio(0.5))
    _use(monkeypatch, cap)
    events = []
    monkeypatch.setattr(cli, "_Out", lambda: type("O", (), {
        "emit": lambda self, **e: events.append(e), "stage": lambda self, l: None,
        "progress": lambda self, v: None})())
    rc = cli.main(["speak", "--text", "Hi.", "--engine", "gemini", "--voice", "gemini:Kore", "--model",
                   "gemini-2.5-flash-preview-tts", "--style", "calm", "--out", str(tmp_path / "a.wav")])
    body = json.loads(cap.calls[0].data)
    assert rc == 0 and body["model"] == "gemini-2.5-flash-preview-tts" and events[-1]["model"] == body["model"]
    assert "annotations" not in body["input"][0]["content"][0]            # that model has no style: warned, dropped
    assert "style" not in events[-1] and any("--style ignored" in w for w in events[-1]["warnings"])
    rc = cli.main(["speak", "--text", "Hi.", "--engine", "apple", "--model", "x", "--out", str(tmp_path / "b.wav")])
    assert rc == 1 and events[-1]["code"] == "bad_args"


# ── keys ─────────────────────────────────────────────────────────────────

def test_env_key_and_summary_never_show_it(monkeypatch):
    monkeypatch.setenv("THUNDERTALK_GROQ_API_KEY", SECRET)
    assert cloud.get_key("groq") == SECRET and cloud.key_source("groq") == "env"
    assert SECRET not in json.dumps(cloud.summary())


def test_bad_key_shape_rejected():
    with pytest.raises(cloud.CloudError):
        cloud.set_key("openai", "has space in it")


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Keychain")
def test_real_keychain_roundtrip(monkeypatch):
    monkeypatch.setattr(cloud, "_keychain_available", lambda: True)
    service = "ThunderTalk Cloud TEST"
    try:
        cloud.set_key("groq", SECRET)
        cloud.forget_cached_keys()
        assert cloud.get_key("groq") == SECRET and cloud.key_source("groq") == "keychain"
        import subprocess
        ps = subprocess.run(["ps", "-axww", "-o", "command"], capture_output=True, text=True).stdout
        assert SECRET not in ps
    finally:
        assert cloud.remove_key("groq")
    cloud.forget_cached_keys()
    assert cloud.get_key("groq") == ""
    assert service == cloud._service()


# ── end to end: a local OpenAI-compatible server ─────────────────────────

class _Server(BaseHTTPRequestHandler):
    hits: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.hits.append(("GET", self.path, dict(self.headers)))
        self._send(200, b'{"data": []}', "application/json")

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        self.hits.append(("POST", self.path, dict(self.headers)))
        if self.path == "/v1/audio/transcriptions":
            assert b'name="model"' in body and b"RIFF" in body          # custom endpoints get WAV
            self._send(200, json.dumps({"text": "local server words"}).encode(), "application/json")
        elif self.path == "/v1/audio/speech":
            req = json.loads(body)
            assert req["response_format"] == "wav"
            self._send(200, _wav(0.5, 22050), "audio/wav")
        else:
            self._send(404, b"{}", "application/json")

    def _send(self, code, payload, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def local_server():
    _Server.hits = []
    srv = ThreadingHTTPServer(("127.0.0.1", FAKE_PORT), _Server)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield _Server.hits
    srv.shutdown()
    srv.server_close()


def test_end_to_end_cli_against_local_server(local_server, tmp_path, monkeypatch):
    import soundfile as sf
    from thundertalk import cli
    from thundertalk.core import settings as settings_mod
    monkeypatch.setenv("HOME", str(tmp_path))
    from thundertalk.core.settings import Settings
    monkeypatch.setattr(cloud, "_settings", lambda: Settings())     # the real file under HOME
    monkeypatch.setattr(settings_mod, "_PATH", tmp_path / ".thundertalk/settings.json")
    monkeypatch.setenv("THUNDERTALK_CUSTOM_API_KEY", SECRET)

    class Events:
        def __init__(self):
            self.events = []

        def emit(self, **event):
            self.events.append(event)

        def stage(self, label):
            self.emit(type="stage", label=label)

        def progress(self, value):
            self.emit(type="progress", value=value)

    def run(*argv):
        sink = Events()
        monkeypatch.setattr(cli, "_Out", lambda: sink)
        code = cli.main(list(argv))
        return code, sink.events[-1]

    code, res = run("cloud", "set", "custom", "--base-url", f"http://127.0.0.1:{FAKE_PORT}/v1",
                    "--asr-model", "whisper-large", "--tts-model", "kokoro", "--voice", "af_sky")
    assert code == 0 and res["ready"] and res["asr_model"] == "whisper-large"
    code, res = run("cloud", "test", "custom")
    assert code == 0 and res["ok"]

    audio = tmp_path / "talk.wav"
    sf.write(audio, np.concatenate([_tone(2.0), np.zeros(16000, np.float32), _tone(2.0)]), 16000)
    out = tmp_path / "talk.srt"
    code, res = run("transcribe", str(audio), "--out", str(out), "--engine", "custom:whisper-large")
    assert code == 0, res
    assert res["engine"] == "custom:whisper-large" and "local server words" in out.read_text()

    speech_out = tmp_path / "hi.wav"
    code, res = run("speak", "--text", "Hello from the cloud.", "--out", str(speech_out), "--engine", "custom")
    assert code == 0, res
    assert res["engine"] == "custom" and res["voice"] == "custom:af_sky" and speech_out.stat().st_size > 1000

    posts = [h for h in local_server if h[0] == "POST"]
    assert {p[1] for p in posts} == {"/v1/audio/transcriptions", "/v1/audio/speech"}
    assert all(h[2].get("Authorization") == f"Bearer {SECRET}" for h in local_server)
    assert SECRET not in json.dumps(res)


# ── Models page card ─────────────────────────────────────────────────────

def test_cloud_card_use_for_dictation(qapp, monkeypatch, tmp_path):
    from thundertalk.core import settings as settings_mod
    monkeypatch.setattr(settings_mod, "_PATH", tmp_path / "settings.json")
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    s = settings_mod.Settings()
    s.set("cloud_dictation_ok", True)
    from thundertalk.ui.pages.cloud_card import CloudCard
    card = CloudCard(s)
    got = []
    card.use_for_dictation.connect(got.append)
    row = card.rows["groq"]
    assert row._use.isEnabled() and not card.rows["openai"]._use.isEnabled()
    row._use.click()
    assert got == ["groq:whisper-large-v3-turbo"]
    card.refresh("groq:whisper-large-v3-turbo")
    assert not row._use.isEnabled()


def test_cloud_card_never_shows_or_stores_key_in_settings(qapp, monkeypatch, tmp_path):
    from thundertalk.core import settings as settings_mod
    monkeypatch.setattr(settings_mod, "_PATH", tmp_path / "settings.json")
    saved = {}
    monkeypatch.setattr(cloud, "set_key", lambda pid, key: saved.setdefault(pid, key))
    from thundertalk.ui.pages.cloud_card import CloudCard
    card = CloudCard(settings_mod.Settings())
    row = card.rows["openai"]
    row._key.setText(SECRET)
    row._save.click()
    assert saved == {"openai": SECRET} and row._key.text() == ""
    assert SECRET not in (tmp_path / "settings.json").read_text() if (tmp_path / "settings.json").exists() else True


def test_cloud_voices_join_studio_only_when_switched_on(qapp, monkeypatch, tmp_path):
    from thundertalk.core import settings as settings_mod
    monkeypatch.setattr(settings_mod, "_PATH", tmp_path / "settings.json")
    s = settings_mod.Settings()
    from thundertalk.ui.pages.cloud_card import CloudCard
    card = CloudCard(s)
    changed = []
    card.changed.connect(lambda: changed.append(1))
    assert s.get("studio_cloud_voices") is False and not card._studio.isChecked()      # local by default
    card._studio._flip()                                                              # as a click does
    assert s.get("studio_cloud_voices") is True and changed == [1]
    assert CloudCard(settings_mod.Settings())._studio.isChecked()                     # remembered


def test_models_page_hosts_cloud_card(qapp, monkeypatch, tmp_path):
    from thundertalk.core import settings as settings_mod
    monkeypatch.setattr(settings_mod, "_PATH", tmp_path / "settings.json")
    from thundertalk.ui.pages.models_page import ModelsPage
    page = ModelsPage(settings_mod.Settings())
    try:
        assert page._cloud_card is not None and set(page._cloud_card.rows) == set(cloud.PROVIDERS)
        page.set_active_model("openai:gpt-transcribe")
        assert page.activate_model("openai:gpt-transcribe") is False      # no key: refuse
        monkeypatch.setenv("OPENAI_API_KEY", SECRET)
        loads = []
        page.load_model_signal.connect(lambda *a: loads.append(a))
        assert page.activate_model("openai:gpt-transcribe") is True
        assert loads == [("openai:gpt-transcribe", "openai:gpt-transcribe", "Cloud-OpenAI", "cloud")]
    finally:
        page.wait_background()


def test_dictation_does_not_retry_cloud_errors():
    from thundertalk.core.dictation import recover_final

    class Engine:
        current_model, active_backend, max_clip_seconds = "openai:gpt-transcribe", "cloud", 600
        calls = 0

        def recognize(self, samples, sr=16000, **kw):
            Engine.calls += 1
            raise cloud.CloudError("cloud_quota", "OpenAI: rate limit or quota reached.")

    t = np.arange(16000 * 2) / 16000
    voice = (0.3 * np.sin(2 * np.pi * 180 * t) * (1 + np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    with pytest.raises(cloud.CloudError):
        recover_final(Engine(), voice)
    assert Engine.calls == 1


def test_key_cache_expires(monkeypatch):
    calls = []
    monkeypatch.setattr(cloud, "_keychain_available", lambda: True)

    class R:
        returncode, stdout = 1, ""
    monkeypatch.setattr(cloud.subprocess, "run", lambda *a, **kw: calls.append(a) or R())
    clock = [1000.0]
    monkeypatch.setattr(cloud.time, "monotonic", lambda: clock[0])
    assert cloud.get_key("openai") == "" and cloud.get_key("openai") == ""
    assert len(calls) == 1                      # a miss is cached briefly...
    clock[0] += 31
    cloud.get_key("openai")
    assert len(calls) == 2                      # ...then asked again (another process may have set it)


def test_elevenlabs_voices_never_block_the_gui(qapp, monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", SECRET)
    started = []
    monkeypatch.setattr(cloud, "_prefetch_voices", lambda pid: started.append(pid))
    monkeypatch.setattr(cloud.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("network on the UI thread"))
    assert cloud.voices("elevenlabs") == [] and started == ["elevenlabs"]


def test_elevenlabs_voices_blocking_for_cli(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", SECRET)
    _use(monkeypatch, _Capture({"voices": [{"voice_id": "v1", "name": "Rachel", "labels": {"gender": "female"}}]}))
    assert cloud.voices("elevenlabs", blocking=True) == [
        {"id": "elevenlabs:v1", "name": "Rachel", "language": "multi", "gender": "f"}]


# ── terms, Simplified Chinese, keyterms ──────────────────────────────────

def test_terms_normalize_only_fixes_spelling():
    from thundertalk.core.terms import normalize
    assert normalize("我用ios和chat gpt写github的api") == "我用iOS和ChatGPT写GitHub的API"
    assert normalize("用mcp连接claude code") == "用MCP连接Claude Code"
    assert normalize("rapid apigee") == "rapid apigee"            # inside words: untouched
    assert normalize("qwen3-asr-06b at github.com/x") == "qwen3-asr-06b at github.com/x"
    assert normalize("I use github.") == "I use GitHub."
    assert normalize("纯中文") == "纯中文"


def test_terms_merged_user_first():
    from thundertalk.core.terms import merged
    out = merged(["闪电说", "claude code"])
    assert out[:2] == ["闪电说", "claude code"] and "Claude Code" not in out and "ChatGPT" in out
    assert merged(["a"], include_builtin=False) == ["a"]


def test_engine_sends_builtin_terms_and_normalizes(monkeypatch):
    from thundertalk.core.asr import AsrEngine
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    cap = _Capture({"text": "open ai 的 mcp"})
    _use(monkeypatch, cap)
    eng = AsrEngine()
    eng.set_hotwords(["闪电说"])
    eng.load_model("openai:gpt-transcribe", "Cloud-OpenAI", "cloud")
    assert eng.recognize(_tone()).text == "OpenAI 的 MCP"
    kw = [v.decode() for v in _fields(cap.calls[0])["keywords[]"]]
    assert kw[0] == "闪电说" and "Claude Code" in kw
    eng.set_builtin_terms(False)
    eng.recognize(_tone())
    assert [v.decode() for v in _fields(cap.calls[1])["keywords[]"]] == ["闪电说"]


def test_elevenlabs_keyterms_are_only_user_words(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", SECRET)
    cap = _Capture({"text": "x", "words": []})
    _use(monkeypatch, cap)
    cloud.transcribe("elevenlabs:scribe_v2", _tone(), hotwords=["闪电说", "a b c d e f"],
                     terms=["ChatGPT"])
    assert [v.decode() for v in _fields(cap.calls[0])["keyterms"]] == ["闪电说"]   # ≤5 words, no built-ins


def test_traditional_becomes_simplified_for_mandarin(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    _use(monkeypatch, _Capture({"text": "刪掉就完事了"}))
    assert cloud.transcribe("openai:whisper-1", _tone(), language="zh").text == "删掉就完事了"
    _use(monkeypatch, _Capture({"text": "刪掉就完事了"}))
    assert cloud.transcribe("openai:whisper-1", _tone(), language="en").text == "刪掉就完事了"
    assert cloud.to_simplified("会話を話す") == "会話を話す"                  # Japanese untouched


def test_auto_language_follows_app_language(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    cap = _Capture({"text": "這個"})
    _use(monkeypatch, cap)
    zh = _MemSettings(language="zh")
    assert cloud.transcribe("openai:gpt-transcribe", _tone(), settings=zh).text == "这个"
    assert _fields(cap.calls[0])["prompt"][0].decode().startswith("以下是")


# ── usage and billing ─────────────────────────────────────────────────────

def test_usage_is_metered_and_priced(monkeypatch):
    from thundertalk.core import cloud_usage
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    _use(monkeypatch, _Capture({"text": "x"}))
    cloud.transcribe("openai:gpt-transcribe", _tone(60.0))
    cloud.transcribe("groq:whisper-large-v3-turbo", _tone(1.0))      # billed as 10 s
    o = cloud_usage.provider_summary("openai")
    assert o["minutes"] == 1.0 and o["usd"] == pytest.approx(0.0045) and not o["unpriced"]
    g = [r for r in cloud_usage.month_rows() if r["model"].startswith("groq:")][0]
    assert g["seconds"] == 10.0
    assert cloud_usage.provider_summary("gemini")["requests"] == 0


def test_usage_tts_chars(monkeypatch):
    from thundertalk.core import cloud_usage
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    _use(monkeypatch, _Capture(_wav(1.0), ctype="audio/wav"))
    cloud.synthesize("openai", "hello world", "marin", model="tts-1")
    row = [r for r in cloud_usage.month_rows() if r["kind"] == "tts"][0]
    assert row["chars"] == 11 and row["usd"] == pytest.approx(11 / 1e6 * 15, abs=1e-6)


def test_openai_spend_needs_admin_key(monkeypatch):
    from thundertalk.core import cloud_usage
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    assert cloud_usage.billing("openai", refresh=True) is None           # project key: no spend API
    monkeypatch.setenv("OPENAI_ADMIN_KEY", "sk-admin-0123456789abcdef")
    cloud.forget_cached_keys()
    cap = _Capture({"data": [{"results": [{"amount": {"value": 1.25, "currency": "usd"}}]},
                             {"results": [{"amount": {"value": 0.5, "currency": "usd"}}]}],
                    "has_more": False})
    _use(monkeypatch, cap)
    b = cloud_usage.billing("openai", refresh=True)
    assert b == {"kind": "spend", "month_usd": 1.75, "currency": "usd", "scope": "organization"}
    req = cap.calls[0]
    assert "/organization/costs?start_time=" in req.full_url
    assert req.headers["Authorization"] == "Bearer sk-admin-0123456789abcdef"


def test_elevenlabs_quota(monkeypatch):
    from thundertalk.core import cloud_usage
    monkeypatch.setenv("ELEVENLABS_API_KEY", SECRET)
    _use(monkeypatch, _Capture({"character_count": 1200, "character_limit": 30000, "tier": "starter"}))
    b = cloud_usage.billing("elevenlabs", refresh=True)
    assert b["kind"] == "quota" and b["used"] == 1200 and b["limit"] == 30000


# ── model pickers ─────────────────────────────────────────────────────────

def test_custom_models_come_from_the_server(monkeypatch):
    s = _MemSettings()
    cloud.save_config("custom", s, base_url="http://127.0.0.1:9/v1")
    assert cloud.model_choices("custom", "asr", s) == ["whisper-1"]
    _use(monkeypatch, _Capture({"data": [{"id": "llama-3"}, {"id": "whisper-large-v3"}, {"id": "kokoro"}]}))
    assert cloud.test("custom", s)["models"] == 3
    assert cloud.model_choices("custom", "asr", s)[:2] == ["whisper-1", "whisper-large-v3"]
    assert "kokoro" in cloud.model_choices("custom", "tts", s)
    assert cloud.model_choices("openai", "asr", s) == ["gpt-transcribe", "whisper-1"]


def test_card_models_are_pick_only(qapp, monkeypatch):
    from thundertalk.ui.pages.cloud_card import ProviderRow, _combo_value
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    s = _MemSettings(language="en")
    row = ProviderRow("openai", s)
    assert not row._asr.isEditable() and not row._tts.isEditable() and not row._voice.isEditable()
    labels = [row._asr.itemText(i) for i in range(row._asr.count())]
    from thundertalk.core.i18n import t
    assert t("cloud.recommended") in labels[0] and "2027-02" in labels[1]
    row._asr.setCurrentIndex(1)
    assert _combo_value(row._asr) == "whisper-1" and cloud.config("openai", s)["asr_model"] == "whisper-1"
    row._voice.setCurrentIndex(row._voice.findData("cedar"))
    assert cloud.config("openai", s)["voice"] == "cedar"
    custom = ProviderRow("custom", s)
    assert custom._asr.isEditable()                 # unknown server until Test lists its models


def test_cli_cloud_usage_and_model_validation(monkeypatch):
    from types import SimpleNamespace
    from thundertalk import cli_cloud
    from thundertalk.cli import CliError
    from thundertalk.core import cloud_usage
    cloud_usage.record("openai:gpt-transcribe", seconds=120)
    out = SimpleNamespace(stage=lambda *a: None)
    res = cli_cloud.cmd_cloud(SimpleNamespace(action="usage", provider=None, month=None), out)
    row = [p for p in res["providers"] if p["provider"] == "openai"][0]
    assert row["minutes"] == 2.0 and row["usd"] == pytest.approx(0.009) and "reported" not in row
    with pytest.raises(CliError):
        cli_cloud.cmd_cloud(SimpleNamespace(action="set", provider="openai", base_url=None,
                                            asr_model="made-up", tts_model=None, voice=None), out)
    with pytest.raises(CliError):
        cli_cloud.cmd_cloud(SimpleNamespace(action="test", provider="openai-admin"), out)


def test_tidy_is_conservative():
    from thundertalk.core.tidy import tidy
    assert tidy("它就没有呃之前那些 local model") == "它就没有之前那些 local model"
    assert tidy("就是你可以你可以你可以 fetch") == "就是你可以 fetch"
    assert tidy("挺好用的，呃，但是呢") == "挺好用的，但是呢"
    assert tidy("um, I think uh we should") == "I think we should"
    for keep in ("好啊，嗯嗯好的", "你看看，谢谢，试试", "可以可以", "嗯。", "就就这个"):
        assert tidy(keep) == keep


def test_eval_scores_ignore_style(tmp_path):
    from thundertalk.cli_eval import latin_terms, score
    s = score("然后你要making sure,就是我们的CLI", "然后你要 making sure 对吧，就是呃我们的 CLI")
    assert s["terms"] == 2 and s["terms_hit"] == 2           # "making", "CLI" ("sure" is everyday)
    assert s["errors"] == 2                   # "对吧" only: fillers are not errors
    assert latin_terms("the API and Claude Code") == ["API", "Claude", "Code"]


# ── Apple: a language switch mid-recording ────────────────────────────────

def _apple_fake(monkeypatch, spoken):
    """Pieces are 10 s each; piece i is filled at amplitude 0.1·(i+1), which
    tells the fake recognizer which language was "spoken" there."""
    from thundertalk.core import transcribe
    from thundertalk.core.apple_speech import AppleRecognizer, AppleResult
    n = len(spoken)
    monkeypatch.setattr(transcribe, "segment_speech",
                        lambda *a, **k: [(10.0 * i, 10.0 * (i + 1)) for i in range(n)])
    monkeypatch.setattr(transcribe, "_has_speech", lambda *a, **k: True)
    calls = []

    def chunk(self, x, sr, loc, contextual, dictation):
        lang = spoken[min(n - 1, int(round(float(np.median(np.abs(x))) * 10)) - 1)]
        calls.append((lang, loc))
        if loc.startswith("zh"):
            text, conf = ("我们先说中文然后", 0.9) if lang == "zh" else ("That's he can not just take", 0.7)
        else:
            text, conf = ("ni men xian", 0.2) if lang == "zh" else ("so I switch to English now", 0.85)
        return AppleResult(text, [], loc, conf, 0.1)
    monkeypatch.setattr(AppleRecognizer, "_recognize_chunk", chunk)
    x = np.concatenate([np.full(160000, 0.1 * (i + 1), dtype=np.float32) for i in range(n)])
    return AppleRecognizer(), x, calls


def test_apple_follows_a_switch_to_english(monkeypatch):
    rec, x, calls = _apple_fake(monkeypatch, ["zh", "en", "en"])
    r = rec.recognize(x, 16000, ["zh-CN", "en-US"])
    assert "我们先说中文" in r.text and r.text.count("so I switch to English now") == 2
    assert "That's he" not in r.text
    assert rec._last_locale == "en-US"
    # piece 3 starts in English directly: no extra decode once switched
    assert calls[-1] == ("en", "en-US") and calls.count(("en", "zh-CN")) == 1


def test_apple_switch_back_to_chinese(monkeypatch):
    rec, x, _calls = _apple_fake(monkeypatch, ["en", "zh"])
    r = rec.recognize(x, 16000, ["en-US", "zh-CN"])
    assert "so I switch" in r.text and "我们先说中文" in r.text and "ni men" not in r.text


def test_apple_one_language_costs_one_decode_per_piece(monkeypatch):
    rec, x, calls = _apple_fake(monkeypatch, ["zh", "zh", "zh"])
    rec.recognize(x, 16000, ["zh-CN", "en-US"])
    assert len(calls) == 4          # 4 s language probe + the first piece, then one per piece


def test_apple_preview_is_one_decode_and_flips_language(monkeypatch):
    rec, x, calls = _apple_fake(monkeypatch, ["en"])
    x = x[:160000]
    r = rec.recognize_quick(x, 16000, ["zh-CN", "en-US"])
    assert len(calls) == 1 and calls[0][1] == "zh-CN"          # one decode, even when wrong
    assert rec._last_locale == "en-US"                          # …and the next tick is English
    r = rec.recognize_quick(x, 16000, ["zh-CN", "en-US"])
    assert r.text == "so I switch to English now" and len(calls) == 2


def test_foreign_script_guard():
    from thundertalk.core.asr import foreign_script
    assert foreign_script("이 보시면 돌려내.", ["zh", "en"]) and foreign_script("สั่งอาหาร", ["zh", "en"])
    assert not foreign_script("我们的CLI和café", ["zh", "en"]) and not foreign_script("こんにちは", ["ja", "en"])


def test_known_mishearings_are_fixed_and_nothing_else():
    from thundertalk.core.terms import normalize
    assert normalize("Cursor 和 Cloud Code，我都在用。") == "Cursor 和 Claude Code，我都在用。"
    assert normalize("跟cloud code，跟codeex聊天") == "跟Claude Code，跟Codex聊天"
    assert normalize("CODAX都要有") == "Codex都要有"
    assert normalize("数据库用SuperBase") == "数据库用Supabase"
    assert normalize("基于 Quinn 3调的") == "基于 Qwen3调的"
    assert normalize("GBT5.6 和 GBT-5") == "GPT5.6 和 GPT-5"
    assert normalize("然后我们的rebot，然后来判断") == "然后我们的rebuttal，然后来判断"
    for keep in ("Google Cloud Code 插件", "我们的cloud costs太高", "Quinn is a name", "decode extra",
                 "the super based model", "gbt is", "UGBT5", "明天 reboot", "a robot", "rebottle it"):
        assert normalize(keep) == keep, keep


def test_whisper_on_auto_is_not_told_that_the_speech_is_chinese():
    from thundertalk.core import cloud
    auto = cloud._whisper_prompt([], True, chinese=False)
    assert "普通话" not in auto and "let's start" in auto and "我们" in auto
    assert cloud._whisper_prompt([], True, chinese=True) == cloud._ZH_STYLE
    assert cloud._whisper_prompt([], False, chinese=False) == ""
