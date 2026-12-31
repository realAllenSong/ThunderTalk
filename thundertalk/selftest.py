"""Headless checks that run inside the *packaged* app:

    ThunderTalk.app/Contents/MacOS/ThunderTalk --selftest audio
    ThunderTalk.app/Contents/MacOS/ThunderTalk --selftest tts
    ThunderTalk.app/Contents/MacOS/ThunderTalk --selftest asr --file talk.m4a
    ThunderTalk.app/Contents/MacOS/ThunderTalk --selftest clone --file me.wav --text "what I said"
    ThunderTalk.app/Contents/MacOS/ThunderTalk --selftest link --file https://…   (downloads the audio only)
    ThunderTalk.app/Contents/MacOS/ThunderTalk --selftest burn                   (needs ffmpeg installed)
    ThunderTalk.app/Contents/MacOS/ThunderTalk --selftest soak --seconds 60      (repeated takes; see soak.py)

The old Lab worked from source but not from the shipped app (missing server,
ffmpeg, scipy). These exist so a release can prove each Studio feature works
in the bundle, with real models, before it is published."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


def _say(ok: bool, name: str, **info) -> bool:
    print(json.dumps({"ok": ok, "check": name, **info}, ensure_ascii=False), flush=True)
    return ok


def check_audio() -> bool:
    from thundertalk.core import audio_io, playback  # noqa: F401
    sr = 24000
    t = np.arange(sr * 2) / sr
    x = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        m4a = str(Path(d) / "x.m4a")
        audio_io.export_audio(m4a, x, sr)
        y = audio_io.decode_audio(m4a, 16000)
        dur = audio_io.audio_duration(m4a)
        spec = np.abs(np.fft.rfft(y[1600:-1600] * np.hanning(len(y) - 3200)))
        hz = float(np.fft.rfftfreq(len(y) - 3200, 1 / 16000)[int(np.argmax(spec))])
    return _say(abs(hz - 300) < 6 and abs(dur - 2.0) < 0.2, "audio", m4a_roundtrip_hz=round(hz, 1), duration=round(dur, 2))


def check_tts(engine: str = "") -> bool:
    """Speak one English sentence with every downloaded engine (or just ``engine``)."""
    from thundertalk.core import speech
    ok_all, ran = True, 0
    for b in speech.backends():
        if engine and b.info.id != engine:
            continue
        if not engine and b.info.id in speech.cloud_ids():
            # A self-check must not bill anyone: a cloud voice is only tried when it is named.
            _say(True, f"tts:{b.info.id}", skipped="cloud engine (billed); pass --engine to test it")
            continue
        if not b.is_ready():
            _say(True, f"tts:{b.info.id}", skipped="not downloaded")
            continue
        voice = next(v.id for v in b.voices() if v.language in ("english", "multi")) if any(
            v.language in ("english", "multi") for v in b.voices()) else b.voices()[0].id
        t0 = time.monotonic()
        r = speech.get_engine().synthesize("Hello from the packaged app. This sentence checks that speech comes out.",
                                           voice, language="english", seed=7)
        rms = float(np.sqrt(np.mean(r.audio ** 2)))
        ok = 2.0 < r.duration < 14.0 and rms > 0.02
        ok_all &= _say(ok, f"tts:{b.info.id}", voice=voice, seconds_audio=round(r.duration, 1),
                       seconds_taken=round(time.monotonic() - t0, 1), rms=round(rms, 3), sample_rate=r.sample_rate)
        ran += 1
        speech.get_engine().unload()
    if ran == 0:
        return _say(False, "tts", error="no speech engine downloaded")
    return ok_all


def _load_asr():
    from thundertalk.core.asr import AsrEngine
    eng = AsrEngine()
    eng.load_model("hf://Qwen/Qwen3-ASR-0.6B", "Qwen3-ASR", "mlx")
    return eng


def check_asr(path: str, model_id: str = "", model_dir: str = "") -> bool:
    from thundertalk.core import audio_io, transcribe
    from thundertalk.core.asr import AsrEngine
    from thundertalk.core.models import BUILTIN_MODELS, get_model_path
    if model_id:
        info = next((m for m in BUILTIN_MODELS if m.id == model_id and m.backend != "seamless-torch"), None)
        if info is None:
            return _say(False, "asr", error=f"Unknown ASR model: {model_id}")
        directory = model_dir or get_model_path(model_id)
        if not directory:
            return _say(False, "asr", error=f"Model not downloaded: {model_id}")
        eng = AsrEngine()
        eng.load_model(directory, info.family, info.backend)
    else:
        eng = _load_asr()
    try:
        direct = eng.recognize(audio_io.decode_audio(path, 16000), 16000)
        transcript = transcribe.transcribe_file(path, eng)
        return _say(bool(direct.text and transcript.segments), "asr", model=model_id,
                    dictation=direct.text, inference_ms=direct.inference_ms,
                    native_timestamps=len(getattr(direct, "token_timestamps", ())),
                    segments=len(transcript.segments), realtime=round(transcript.realtime_factor, 2),
                    text=transcript.to_text()[:400])
    finally:
        eng.unload()


def check_moss(path: str) -> bool:
    """MOSS dictation: noise with nobody speaking must come back empty and
    fast (it used to loop for ~20 s and paste bare timestamps); *path*, if
    given, must come back as words."""
    import time

    import numpy as np

    from thundertalk.core import audio_io, diarize
    from thundertalk.core.asr import AsrEngine
    eng = AsrEngine()
    eng._load_mlx_moss(diarize.resolve_model_path())
    noise = (0.006 * np.random.default_rng(0).standard_normal(22400)).astype(np.float32)
    t0 = time.perf_counter()
    quiet = eng.recognize(noise, 16000).text
    quiet_s = time.perf_counter() - t0
    ok = quiet == "" and quiet_s < 5.0
    said = ""
    if path:
        said = eng.recognize(audio_io.decode_audio(path, 16000), 16000).text
        ok &= bool(said.strip()) and "[" not in said
    return _say(ok, "moss", noise_text=quiet, noise_seconds=round(quiet_s, 2), text=said[:200])


def check_clone(path: str, text: str, engine: str = "") -> bool:
    from thundertalk.core import audio_io, speech, tts, tts_verify, voices
    bid = engine or speech.DEFAULT_CLONE_BACKEND
    if not speech.backend(bid).is_ready():
        return _say(False, "clone", error=f"{bid} not downloaded")
    x = audio_io.decode_audio(path, tts.SR)
    chk = voices.prepare_reference(x, tts.SR)
    prompt = tts.ClonePrompt(chk.audio, text, "selftest")
    src = "Now the cloned voice reads a brand new sentence that was never in the recording."
    r = speech.get_engine().synthesize(src, prompt, language="english", seed=11, clone_backend=bid)
    speech.get_engine().unload()
    asr = _load_asr()
    a24 = audio_io.resample(r.audio, r.sample_rate, 24000)
    err = tts_verify.make_verifier(asr)(a24, src, "english")
    return _say(2.0 < r.duration < 14.0 and (err is None or err < 0.3), "clone", engine=bid, reference_ok=chk.ok,
                seconds_audio=round(r.duration, 1), read_back_error=None if err is None else round(err, 3))


def check_link(url: str) -> bool:
    """Download the audio of a web link (no model) and decode it."""
    from thundertalk.core import audio_io, links
    t0 = time.monotonic()
    got = links.fetch_audio(url)
    try:
        size = Path(got.path).stat().st_size
        x = audio_io.decode_audio(got.path, 16000)
    finally:
        import shutil
        shutil.rmtree(got.workdir, ignore_errors=True)
    secs = len(x) / 16000
    return _say(secs > 1.0, "link", title=got.title, format=Path(got.path).suffix, bytes=size,
                seconds_audio=round(secs, 1), seconds_advertised=got.duration,
                seconds_taken=round(time.monotonic() - t0, 1))


def check_burn() -> bool:
    """Burn a two-line Chinese/English transcript into a generated clip (needs ffmpeg)."""
    from PySide6.QtGui import QGuiApplication

    from thundertalk.core import audio_io, burn
    from thundertalk.core.transcribe import Segment, Transcript
    ff = audio_io.find_ffmpeg()
    if not ff:
        return _say(False, "burn", error="ffmpeg not found")
    app = QGuiApplication.instance() or QGuiApplication(["selftest"])  # noqa: F841 - fonts need it
    with tempfile.TemporaryDirectory() as d:
        src, out = str(Path(d) / "clip.mp4"), str(Path(d) / "out.mp4")
        import subprocess
        subprocess.run([ff, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25", "-f", "lavfi",
                        "-i", "sine=frequency=300", "-t", "4", "-pix_fmt", "yuv420p", "-c:a", "aac", src], check=True)
        tr = Transcript([Segment(0.2, 1.8, "你好，这是字幕测试。"), Segment(2.0, 3.8, "Subtitles in the packaged app.")],
                        4.0, "selftest")
        r = burn.burn(src, tr, out, soft=True, ffmpeg=ff)
        info = burn.probe(ff, out)
    return _say(info is not None and info.width == 640 and r.cues == 2, "burn", bytes=r.size,
                seconds_taken=round(r.seconds, 2), encoder=burn.pick_encoder(ff))


def check_translate() -> bool:
    from thundertalk.core import audio_io
    from thundertalk.core.models import get_model_path
    from thundertalk.core.translate import TranslationEngine
    from thundertalk.core.tts_backends.presets import load_presets
    eng = TranslationEngine()
    try:
        eng.load_model(get_model_path("seamless-m4t-v2-large") or "hf://facebook/seamless-m4t-v2-large")
        result = eng.translate_text("Hello world. How are you today?", "eng", "cmn")
        clip = next(p for p in load_presets() if p.language == "english")
        speech = eng.translate(audio_io.decode_audio(str(clip.wav), 16000), "cmn")
        def has_cjk(text):
            return any("\u3400" <= c <= "\u4dbf" or "\u4e00" <= c <= "\u9fff" for c in text)

        return _say(has_cjk(result.text) and has_cjk(speech.text), "translate",
                    text=result.text, speech_text=speech.text,
                    inference_ms=result.inference_ms, speech_inference_ms=speech.inference_ms)
    finally:
        eng.unload()


def check_apple() -> bool:
    """Built-in Apple engines: a system voice speaks zh and en, Apple recognition reads it back."""
    from thundertalk.core import apple_speech, audio_io, speech, tts_verify
    from thundertalk.core.tts_backends.apple import best_voice
    apple_speech.PROMPT = False
    status = apple_speech.authorization_status()
    ok_all = True
    for lang, text in (("chinese", "今天下午三点开会，请大家准时到会议室。"),
                       ("english", "The meeting starts at three this afternoon, please be on time.")):
        voice = best_voice(lang)
        if voice is None:
            ok_all &= _say(False, f"apple:{lang}", error="no system voice")
            continue
        t0 = time.monotonic()
        r = speech.get_engine().synthesize(text, voice, language=lang, seed=7)
        tts_s = time.monotonic() - t0
        heard, err, asr_s = "", None, None
        if apple_speech.on_device_locales():
            t0 = time.monotonic()
            got = apple_speech.AppleRecognizer().recognize(
                audio_io.resample(r.audio, r.sample_rate, 16000), 16000,
                [apple_speech.resolve_locale("zh" if lang == "chinese" else "en")])
            asr_s = time.monotonic() - t0
            heard = got.text
            err = tts_verify.error_rate(text, heard, lang)
        ok = r.duration > 1.0 and (err is None or err < 0.3)
        ok_all &= _say(ok, f"apple:{lang}", voice=voice, permission=status,
                       can_ask=apple_speech.can_request_permission(), seconds_audio=round(r.duration, 2),
                       tts_seconds=round(tts_s, 2), asr_seconds=None if asr_s is None else round(asr_s, 2),
                       heard=heard, read_back_error=None if err is None else round(err, 3))
    return ok_all


def check_voice(path: str) -> bool:
    """Only my voice: the voiceprint and the separation model run, and a speaker's own voice survives it."""
    import numpy as np
    from thundertalk.core import audio_io, speaker_check, voice_extract
    x = audio_io.decode_audio(path, 16000)
    if not (speaker_check.ensure() and voice_extract.ensure()):
        return _say(False, "voice", error="model not available")
    z = np.array(voice_extract.ExtractStream(speaker_check.embed(x, 16000))(x))
    kept_db = round(float(20 * np.log10(np.std(z) / (np.std(x) + 1e-9) + 1e-9)), 1)
    ok = len(z) == len(x) and bool(np.isfinite(z).all()) and -6 < kept_db < 3
    return _say(ok, "voice", seconds=round(len(x) / 16000, 1), kept_db=kept_db)


def check_vad(path: str) -> bool:
    """Bundled Silero VAD: hears the voice in --file, nothing in white noise."""
    import numpy as np
    from thundertalk.core import audio_io, speech_gate
    from thundertalk.core.itn import normalize_numbers
    speech = speech_gate.speech_seconds(audio_io.decode_audio(path, 16000)) if path else None
    noise = speech_gate.speech_seconds(np.random.default_rng(0).normal(0, .05, 16000 * 5).astype(np.float32))
    itn = normalize_numbers("一千三，一万三，两万五")
    # The rumble filter (scipy.signal) must survive packaging: a 50 Hz tone goes, 1 kHz stays.
    t = np.arange(16000) / 16000
    low = speech_gate._without_rumble(np.sin(2 * np.pi * 50 * t).astype(np.float32), 16000)
    high = speech_gate._without_rumble(np.sin(2 * np.pi * 1000 * t).astype(np.float32), 16000)
    rumble_db = round(float(20 * np.log10(np.std(low[4000:]) / np.std(high[4000:]))), 1)
    ok = noise is not None and noise < speech_gate.MIN_SPEECH_SECONDS and (not path or (speech or 0) > 1) \
        and itn == "1300，13000，25000" and rumble_db < -20
    return _say(ok, "vad", model=speech_gate._model_path(), speech_s=speech, noise_s=noise, itn=itn,
                rumble_db=rumble_db)


def check_start() -> bool:
    """The app comes up: every page is built, hidden, and Qt runs. The updater asks a new version
    this before it replaces the old one, so this name and its PASS line must stay in every release."""
    from PySide6.QtWidgets import QApplication
    qapp = QApplication.instance() or QApplication(["ThunderTalk"])
    from thundertalk import app as _app
    from thundertalk.core.history import HistoryStore
    from thundertalk.core.settings import Settings
    from thundertalk.core.state import AppState
    settings = Settings()
    pipe = _app.Pipeline(settings)
    window = _app.MainWindow(settings, HistoryStore(), AppState(settings.hotkey))
    for _ in range(5):
        qapp.processEvents()
    return _say(window.width() > 0 and pipe is not None, "start")


def check_soak(seconds: float, device: str = "", path: str = "", model_id: str = "") -> bool:
    """Hundreds of takes in a row on the sound library that ships (thundertalk/soak.py)."""
    import sounddevice as sd
    from thundertalk import soak
    shim = (Path(sd._libname).parent / "libttaudio.dylib").is_file()
    if getattr(sys, "frozen", False) and not shim:
        return _say(False, "soak", error="the PortAudio in this app is not patched (tools/patch_portaudio.py)")
    engine = recognise = None
    if path and model_id:
        from thundertalk.core import audio_io
        from thundertalk.core.asr import AsrEngine
        from thundertalk.core.models import BUILTIN_MODELS, get_model_path
        info = next((m for m in BUILTIN_MODELS if m.id == model_id), None)
        directory = get_model_path(model_id) if info else ""
        if not directory:
            return _say(False, "soak", error=f"Model not downloaded: {model_id}")     # never fetch one for a check
        engine, clip = AsrEngine(), audio_io.decode_audio(path, 16000)
        engine.load_model(directory, info.family, info.backend)

        def recognise() -> str:
            return engine.recognize(clip, 16000).text
    try:
        result = soak.run(seconds, device, recognise)
    finally:
        if engine is not None:
            engine.unload()
    wrong = soak.verdict(result)
    return _say(not wrong, "soak", patched=shim, **result, **({"wrong": wrong} if wrong else {}))


def check_runtime() -> bool:
    from thundertalk.core import runtime
    runtime.install(lambda pct, msg: _say(True, "runtime-progress", percent=pct, message=msg), component="music")
    runtime.require("music")
    import torch
    import torchaudio
    value = torchaudio.functional.melscale_fbanks(201, 0, 8000, 80, 16000)
    if runtime.installed("music"):
        runtime.activate("music")
        import loguru  # noqa: F401
        from diffusers import AutoencoderOobleck  # noqa: F401
        import vector_quantize_pytorch  # noqa: F401
        import pypinyin
        if pypinyin.lazy_pinyin("宋") != ["song"]:
            return _say(False, "runtime:music", error="pypinyin check failed")
        _say(True, "runtime:music", component=runtime._MUSIC_MANIFEST["id"])
    else:
        _say(True, "runtime:music", skipped="not installed (selftest installs nothing for music)")
    return _say(value.shape == (201, 80), "runtime", torch=torch.__version__,
                path=torch.__file__)


def check_music(model: str = "turbo", project: str = "", dit: str = "mlx") -> bool:
    import threading
    import soundfile as sf
    from thundertalk.core import music, runtime
    from thundertalk.core.music_metrics import PeakFootprint
    from thundertalk.core.music_process import MusicProcess
    from thundertalk.core.music_worker import MusicRequest
    runtime.require("music")
    m = music.XL if model == "xl" else music.TURBO
    if model not in ("turbo", "xl"):
        return _say(False, "music", error=f"Unknown music model: {model}")
    project_root = Path(project) if project else music.project_root()
    if not (project_root / "checkpoints" / m.folder).is_dir():
        return _say(False, "music", error=f"Model not downloaded: {m.folder}")
    catalog_downloaded = planner_downloaded = None
    if not project:
        catalog_downloaded = not music.missing(m, False)
        planner_downloaded = not music.missing(m, True)
        if not catalog_downloaded:
            return _say(False, "music", error="Music catalog download receipts are missing")
        if m.convert_bf16:
            from thundertalk.core.music_checkpoint import converted
            if not converted(project_root / "checkpoints" / m.folder):
                return _say(False, "music", error="XL is not marked as converted to bf16")
    process = MusicProcess()
    events = []
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="thundertalk-music-selftest-") as folder:
        request = MusicRequest(project_root=str(project_root), model_folder=m.folder, job_dir=folder,
                               caption="Gentle ambient instrumental, soft piano, warm pads.", instrumental=True,
                               duration=10, steps=12 if model == "xl" else 8, seeds=[42], dit_backend=dit)
        with PeakFootprint(process) as peak:
            outcome = process.run(request, lambda event: events.append((time.monotonic() - start, event)),
                                  threading.Event(), ram_need_mb=music.ram_need_mb(m, False, dit_backend=dit))
        wall = time.monotonic() - start
        takes = [event for _, event in events if event[0] == "take"]
        if not takes:
            return _say(False, "music", error="No take produced", outcome=outcome)
        x, sr = sf.read(takes[0][2], dtype="float32", always_2d=True)
        rms = float(np.sqrt(np.mean(x ** 2)))
        audio_peak = float(np.max(np.abs(x)))
        duration = len(x) / sr
        phase = next((t for t, event in events if event[:2] in (("phase", "plan"), ("phase", "compose"))), wall)
        ok = (outcome == "done" and process.pid is None and sr == 48000 and x.shape[1] == 2
              and 9 <= duration <= 11 and np.isfinite(x).all() and rms > 0.003 and 0 < audio_peak <= 1)
        return _say(bool(ok), "music", model=model, dit_backend=dit, wall_s=round(wall, 2), load_s=round(phase, 2),
                    generation_s=round(wall - phase, 2), peak_footprint_bytes=peak.peak,
                    project_root=str(project_root), catalog_downloaded=catalog_downloaded,
                    planner_downloaded=planner_downloaded,
                    duration=duration, sample_rate=sr, channels=x.shape[1], rms=rms,
                    audio_peak=audio_peak, child_exited=process.pid is None)


def run(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="ThunderTalk --selftest")
    ap.add_argument("what", choices=["audio", "tts", "asr", "moss", "clone", "link", "burn", "translate", "start", "runtime", "apple", "music", "vad", "voice", "soak", "all"])
    ap.add_argument("--file", default="")
    ap.add_argument("--text", default="")
    ap.add_argument("--model", default="", help="ASR model id, or turbo | xl for music")
    ap.add_argument("--dit", choices=["mlx", "mps"], default="mlx", help="Music diffusion backend")
    ap.add_argument("--model-dir", default="", help="ASR directory, or ACE-Step project root (read-only)")
    ap.add_argument("--engine", default="", help="kokoro | phonon | voxcpm2 | indextts | longcat | llada (default: all downloaded / the clone default)")
    ap.add_argument("--seconds", type=float, default=60.0, help="how long soak runs")
    ap.add_argument("--device", default="", help="microphone for soak (default: a virtual or the built-in one)")
    a = ap.parse_args(argv)
    ok = True
    try:
        if a.what == "start":
            ok &= check_start()
        if a.what in ("audio", "all"):
            ok &= check_audio()
        if a.what in ("tts", "all"):
            ok &= check_tts(a.engine)
        if a.what == "asr":
            ok &= check_asr(a.file, a.model, a.model_dir)
        if a.what == "apple":
            ok &= check_apple()
        if a.what == "moss":
            ok &= check_moss(a.file)
        if a.what == "music":
            ok &= check_music(a.model or "turbo", a.model_dir, a.dit)
        if a.what == "vad":
            ok &= check_vad(a.file)
        if a.what == "voice":
            ok &= check_voice(a.file)
        if a.what == "soak":
            ok &= check_soak(a.seconds, a.device, a.file, a.model)
        if a.what == "runtime":
            ok &= check_runtime()
        if a.what == "translate":
            ok &= check_translate()
        if a.what == "clone":
            ok &= check_clone(a.file, a.text, a.engine)
        if a.what == "link":
            ok &= check_link(a.file)
        if a.what == "burn":
            ok &= check_burn()
    except Exception as exc:                                    # noqa: BLE001
        import traceback
        traceback.print_exc()
        ok = _say(False, a.what, error=f"{type(exc).__name__}: {exc}")
    print("SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
