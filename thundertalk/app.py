"""Application orchestrator — wires hotkey → recording → ASR → paste."""

from __future__ import annotations

import os
import sys
import threading
import time
import traceback

from PySide6.QtCore import QObject, QPoint, QThread, QTimer, Signal, Slot, Qt, qInstallMessageHandler
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication


from thundertalk.core.asr import AsrEngine
from thundertalk.core.audio import AudioRecorder
from thundertalk.core.device_watcher import get_watcher
from thundertalk.core.history import HistoryStore
from thundertalk.core.hotkey import HotkeyListener
from thundertalk.core.gpu_lock import DICTATION_GPU
from thundertalk.core.live_preview import LivePreview, preview_wanted
from thundertalk.core.priority import DICTATION
from thundertalk.core.settings import Settings
from thundertalk.core.text_merge import merge_preview_terms
from thundertalk.core.recordings import new_recording_id, save_recording
from thundertalk.core.dictation import has_audio_energy, heard_voice, recover_final
from thundertalk.core.i18n import t
from thundertalk.core import state as st
from thundertalk.core.state import AppState
from thundertalk.core.auto_learn import on_text_pasted as notify_auto_learn
from thundertalk.core.auto_learn import set_callback as set_auto_learn_callback
from thundertalk.core.platform_utils import (
    activate_app, request_accessibility,
    request_microphone,
)
from thundertalk.core.system_audio import (
    mute_system_audio, recording_volume, recover_system_audio, shutdown_system_audio, stop_recording_and_restore,
    audio_diagnostic, playback_before_mic,
)
from thundertalk.core.text_output import paste_text, save_frontmost_app
from thundertalk.ui.main_window import MainWindow
from thundertalk.ui.overlay import VoiceOverlay
from thundertalk.ui import voice_sample
from thundertalk.ui.tray import TrayIcon

import numpy as np


def _exit_within(seconds: float, code: int) -> None:
    """Everything the user could lose is saved by now (aboutToQuit). What is left is
    interpreter teardown, where PortAudio's Pa_Terminate can wait for ever on a CoreAudio
    lock: 1.28.0 stayed behind as an invisible process, and an update could not replace it."""
    import os

    def leave() -> None:
        print(f"[App] exit was stuck for {seconds:.0f} s; leaving", flush=True)
        os._exit(code)
    timer = threading.Timer(seconds, leave)
    timer.daemon = True
    timer.start()


def _leave(code: int) -> None:
    """Quit without taking the interpreter apart. MLX frees its compiled functions as the main thread
    ends, after Python is gone, and every quit after a dictation crashed there: "ThunderTalk quit
    unexpectedly", with a Reopen button (seen on 1.28.0 and 1.31.1). The exit hooks still run."""
    import atexit
    import os

    from thundertalk.core import health
    from thundertalk.core.audio_executor import stuck_for
    _exit_within(8.0, code)
    if stuck_for():                           # PortAudio's own exit hook would wait on the same lock
        try:
            import sounddevice
            atexit.unregister(sounddevice._exit_handler)
        except (ImportError, AttributeError):
            pass
    try:
        threading._shutdown()                 # as Python would: background writes finish first
        atexit._run_exitfuncs()
    finally:
        try:
            health.quitting()
            for stream in (sys.stdout, sys.stderr):
                try:
                    stream.flush()
                except (AttributeError, OSError, ValueError):
                    pass
        finally:
            os._exit(code)                    # whatever went wrong above, never the crash


# Seconds of pure digital zeros before we call a microphone deaf.
SILENT_MIC_S = 0.8


_BENIGN_QT_NOISE = (
    "propagateSizeHints",                 # Cocoa plugin, harmless
    "Populating font family aliases",     # one-off font DB warm-up
)


def _qt_message_filter(mode, context, message) -> None:
    """Drop known-benign Qt chatter but let real warnings through.

    This used to hide every "Could not parse stylesheet" message, which is
    how twelve broken stylesheets shipped unnoticed. tests/test_qss_valid.py
    now guards against regressions, so those warnings stay visible."""
    if any(n in message for n in _BENIGN_QT_NOISE):
        return
    if sys.stderr is not None:          # None in the windowed (console=False) bundle
        sys.stderr.write(message + "\n")


def _save_recent_recording(recording, final_text: str, pasted_text: str, enabled: bool,
                           *, recognition_source: str = "final", force: bool = False):
    """Save a per-take snapshot off the UI thread, including failed recognition."""
    if not recording or (not force and (not recording["keep"] or not enabled)):
        return None
    import threading
    from pathlib import Path

    directory = Path.home() / ".thundertalk" / "recordings"
    if force:
        directory /= "recovery"
    rid = new_recording_id()
    recording["recording_path"] = str(directory / (rid + ".wav"))
    metadata = dict(model=recording["model"], language=recording["language"],
                    final_text=final_text, preview_text=recording["preview"],
                    pasted_text=pasted_text,
                    loop_detected=bool(recording["preview_stats"].get("loops", 0)),
                    hotwords=list(recording["hotwords"]), directory=directory,
                    recording_id=rid, recognition_source=recognition_source)
    samples = recording["samples"]

    def _save():
        try:
            save_recording(samples, **metadata)
        except Exception as exc:
            print(f"[Recordings] could not save dictation: {exc}")
    worker = threading.Thread(target=_save, daemon=True, name="dictation-save")
    worker.start()
    return worker


def _remember_dictation(history, recording, raw_text, pasted_text, duration, ms,
                        model, source, enabled):
    """Make the history entry durable before a paste can fail."""
    worker = _save_recent_recording(recording, raw_text, pasted_text, enabled,
                                    recognition_source=source,
                                    force=source in ("preview", "failed", "partial", "redecoded"))
    history.add(text=pasted_text, duration_secs=duration, inference_ms=ms, model=model,
                recognition_source=source,
                recording_path=recording.get("recording_path", "") if recording else "")
    return worker


def _journal_done(journal, recording) -> None:
    """The take reached its end (History entry written, or nothing to keep)."""
    tid = recording.get("journal") if recording else None
    if tid:
        journal.finish(tid)


class RecoverWorker(QThread):
    """Recognises takes a previous run left unfinished (see core/take_journal)."""

    done = Signal(object)        # [(Interrupted, text, how)]

    def __init__(self, takes, decode) -> None:
        super().__init__()
        self._takes, self._decode = takes, decode

    def run(self) -> None:
        from thundertalk.core.take_journal import recover_text
        self.done.emit([(tk, *recover_text(tk, self._decode)) for tk in self._takes])


class AsrWorker(QThread):
    """Runs ASR inference off the main thread."""

    done = Signal(str, int, float, str, float)  # text, inference_ms, duration_secs, backend, rtf
    error = Signal(str)
    waiting = Signal()      # the GPU is busy with a Studio job; the clip is kept and decoded after

    def __init__(self, engine: AsrEngine, samples: np.ndarray, wait_before=None, lock=None,
                 *, preview_text: str = "", initial=None, prepare=None) -> None:
        super().__init__()
        self._engine = engine
        self._samples = samples
        self._prepare = prepare         # e.g. "only my voice": runs here, off the UI thread
        self._wait_before = wait_before
        self._lock = lock
        self._preview_text = preview_text
        self._initial = initial
        self.result = None
        self.stages: dict = {}          # ms per step of the wait, for the diagnostic log

    def run(self) -> None:
        t = time.perf_counter()

        def stage(name: str) -> None:
            nonlocal t
            now = time.perf_counter()
            self.stages[name] = round((now - t) * 1000)
            t = now
        try:
            if self._wait_before is not None:
                self._wait_before()     # let a live-preview decode finish first
            stage("wait_ms")
            if self._prepare is not None:
                self._samples = self._prepare(self._samples)
            stage("voice_ms")
            lock = self._lock if getattr(self._engine, "uses_gpu", False) else None
            if lock is not None and not lock.acquire(blocking=False):
                # Studio jobs pause for dictation between units of work, so
                # this is at most one span (or MOSS's start-up pass).
                self.waiting.emit()
                lock.acquire()
            stage("gpu_ms")
            try:
                result = recover_final(self._engine, self._samples, self._preview_text, initial=self._initial)
                self.result = result
                stage("asr_ms")
            finally:
                if lock is not None:
                    lock.release()
            self.done.emit(result.text, result.inference_ms, result.duration_secs,
                           result.backend, result.rtf)
        except Exception as e:
            self.error.emit(str(e))


class TranslationWorker(QThread):
    """Runs SeamlessM4T translation off the main thread.

    Emits the same `done` signature as AsrWorker so the existing
    _on_asr_done handler can consume either result type without
    changes. The 'backend' field is reused to carry an identifier
    like 'seamless-torch:eng' for logging.
    """

    done = Signal(str, int, float, str, float)  # text, ms, dur, backend, rtf
    error = Signal(str)

    def __init__(self, engine, samples: np.ndarray, tgt_lang: str, prepare=None) -> None:
        super().__init__()
        self._engine = engine
        self._samples = samples
        self._tgt_lang = tgt_lang
        self._prepare = prepare

    def run(self) -> None:
        try:
            if self._prepare is not None:
                self._samples = self._prepare(self._samples)
            from thundertalk.core.priority import foreground_job
            with foreground_job():
                result = self._engine.translate(self._samples, self._tgt_lang)
            rtf = (result.inference_ms / 1000.0) / result.duration_secs \
                if result.duration_secs > 0 else 0.0
            backend = f"seamless-torch:{result.tgt_lang}"
            self.done.emit(
                result.text, result.inference_ms, result.duration_secs,
                backend, rtf,
            )
        except Exception as e:
            traceback.print_exc()
            self.error.emit(str(e))


class TextTranslateWorker(QThread):
    """Runs SeamlessM4T T2TT (text→text) off the main thread.

    Used by Review mode: ASR produces the original-language text, then
    this worker translates it through the same loaded SeamlessM4T model
    using the T2TT path (no audio re-pass, much faster than S2TT).
    """

    done = Signal(str, str, str)  # original_text, translated_text, tgt_lang
    error = Signal(str)

    def __init__(
        self,
        engine,
        original_text: str,
        src_lang: str,
        tgt_lang: str,
    ) -> None:
        super().__init__()
        self._engine = engine
        self._original_text = original_text
        self._src_lang = src_lang
        self._tgt_lang = tgt_lang

    def run(self) -> None:
        try:
            from thundertalk.core.priority import foreground_job
            with foreground_job():
                result = self._engine.translate_text(
                    self._original_text,
                    src_lang=self._src_lang,
                    tgt_lang=self._tgt_lang,
                )
            self.done.emit(self._original_text, result.text, result.tgt_lang)
        except Exception as e:
            traceback.print_exc()
            self.error.emit(str(e))


class LlmRewriteWorker(QThread):
    """Bounded provider work, followed by a guarded paste off the Qt thread."""

    done = Signal()
    proofread_ready = Signal(str, str, bool)
    proofread_failed = Signal(object)

    def __init__(self, provider, text, model, ticket, timeout, keep_clipboard,
                 hotwords=(), reference_text=None, effort=None):
        super().__init__()
        import threading
        self.cancel = threading.Event()
        self.provider, self.text, self.model = provider, text, model
        self.ticket, self.timeout, self.keep_clipboard = ticket, timeout, keep_clipboard
        self.hotwords, self.reference_text = list(hotwords or []), reference_text
        self.effort = effort

    def run(self):
        from thundertalk.core.ai_cleanup import cleanup
        from thundertalk.core.text_output import apply_if_unchanged
        try:
            result = cleanup(self.provider, self.text, self.model, timeout=self.timeout,
                             cancel=self.cancel, reference_text=self.reference_text,
                             hotwords=self.hotwords, effort=self.effort)
            if not self.cancel.is_set():
                applied = result == self.text or apply_if_unchanged(
                    self.ticket, result, self.keep_clipboard, self.cancel)
                self.proofread_ready.emit(self.text, result, bool(applied))
        except Exception as exc:
            if not self.cancel.is_set():
                self.proofread_failed.emit(exc)
        finally:
            self.done.emit()


class ModelLoadWorker(QThread):
    """Loads an ASR model off the main thread."""

    loaded = Signal(str)      # model_id — emitted from run() on success
    error = Signal(str, str)    # model_id, error_message

    def __init__(
        self,
        engine: AsrEngine,
        model_id: str,
        path: str,
        family: str,
        backend: str,
        memory_mode: str = "high",
    ) -> None:
        super().__init__()
        self._engine = engine
        self._model_id = model_id
        self._path = path
        self._family = family
        self._backend = backend
        self._memory_mode = memory_mode

    def run(self) -> None:
        try:
            print(f"[ModelLoad] Loading {self._model_id} ({self._backend}) memory={self._memory_mode}...")
            self._engine.load_model(
                self._path, self._family, self._backend,
                memory_mode=self._memory_mode,
            )
            print("[ModelLoad] load_model done")
            self.loaded.emit(self._model_id)
        except Exception as e:
            print(f"[ModelLoad] ERROR: {e}")
            self.error.emit(self._model_id, str(e))


class TranslatorLoadWorker(QThread):
    """Loads a TranslationEngine model off the main thread.

    Mirrors ModelLoadWorker's signal shape so the UI loading-state plumbing
    (set_loading / show_load_error) can reuse the same handlers, but the
    underlying engine and load_model() signature are different
    (single-arg path, no family/backend).
    """

    loaded = Signal(str)
    error = Signal(str, str)

    def __init__(self, engine, model_id: str, path: str) -> None:
        super().__init__()
        self._engine = engine
        self._model_id = model_id
        self._path = path

    def run(self) -> None:
        try:
            print(f"[ModelLoad] Loading {self._model_id} (seamless-torch translator)...")
            self._engine.load_model(self._path)
            print("[ModelLoad] translator load_model done")
            self.loaded.emit(self._model_id)
        except Exception as e:
            print(f"[ModelLoad] ERROR: {e}")
            traceback.print_exc()
            self.error.emit(self._model_id, str(e))


class ModelUpdater(QObject):
    """Fetches the revision of a downloaded model that this app version pins
    (core/models.py: HF_REVISIONS) while the user keeps dictating with the one
    on disk. ``updated`` fires when the new weights are complete. A daemon
    thread, so quitting never waits for a download; it resumes next launch."""

    updated = Signal(str)

    def start(self, model_id: str, repo_id: str) -> None:
        import threading

        def run() -> None:
            from thundertalk.core import models
            try:
                print(f"[ModelUpdate] Fetching {repo_id}@{models.HF_REVISIONS.get(repo_id)} in the background")
                if models.hf_update(repo_id):
                    print(f"[ModelUpdate] {repo_id} is up to date on disk")
                    self.updated.emit(model_id)
            except Exception as exc:          # offline, tag not uploaded yet, disk full: try again next launch
                print(f"[ModelUpdate] Not updated ({type(exc).__name__}); the current model stays")

        threading.Thread(target=run, name="model-update", daemon=True).start()


class Pipeline(QObject):
    """Bridges hotkey events (from a background thread) into Qt signals."""

    toggle_signal = Signal()
    press_signal = Signal()
    release_signal = Signal()
    chord_signal = Signal()
    escape_signal = Signal()
    shortcut_signal = Signal(object)
    shortcut_done = Signal(object)
    audio_ready = Signal(object)
    capture_ready = Signal(object)
    review_ready = Signal(str, str, str)    # original, translated, tgt_lang
    review_started = Signal(str, str)       # original, tgt_lang (popup loads now)

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        mic = settings.microphone
        self.recorder = AudioRecorder()
        self.asr = AsrEngine()
        self.translator = None  # lazy-instantiated TranslationEngine
        self._recording = False
        self._starting = False
        self._stopping = False
        self._ducking_session = None
        self._playback_percent = 0
        self._before_mic = None
        self._stopping_session = None
        self._take_id = 0               # one per dictation; Esc cancels by id (#13)
        self._cancelled_take = -1
        # All in-flight QThread workers are kept alive in this list. Each
        # worker's `.finished` signal removes it. Single-reference patterns
        # (e.g. `self._worker = worker`) are unsafe because reassigning to a
        # new worker drops the old QThread's Python wrapper while its C++
        # thread may still be running, causing "QThread: Destroyed while
        # thread is still running" SIGABRT.
        self._workers: list = []
        self._load_worker: ModelLoadWorker | TranslatorLoadWorker | None = None
        # Re-entrancy guard for translator auto-load. Two rapid signal
        # emissions (e.g. user clicks "Direct" → both translation_mode_changed
        # and translation_target_changed fire) would otherwise spawn two
        # parallel load threads, each calling load_model() which does
        # unload+load — producing nondeterministic state and a stuck spinner.
        self._translator_loading: bool = False
        self._mic_device = None if mic == "auto" else mic

    def toggle(self) -> None:
        self.toggle_signal.emit()

    # Hotkey events (listener thread) → main thread
    def press(self) -> None:
        self.press_signal.emit()

    def release(self) -> None:
        self.release_signal.emit()

    def chord(self) -> None:
        self.chord_signal.emit()

    def escape(self) -> None:
        self.escape_signal.emit()

    @property
    def dictation_active(self) -> bool:
        return self._starting or self._recording or self._stopping

    def stop_capture(self):
        """Quit owns the token even while a delayed microphone tail is pending."""
        session = self._ducking_session or self._stopping_session
        self._ducking_session = self._stopping_session = None
        self._starting = self._recording = False
        return stop_recording_and_restore(self.recorder, session)

    def get_translator(self):
        """Return a light proxy; torch and weights live only in its job process."""
        if self.translator is None:
            from thundertalk.core.translate_process import TranslationProcess
            self.translator = TranslationProcess()
        return self.translator


def _start_service(settings, pipe) -> None:
    import argparse
    from thundertalk import cli, service

    def dictation_engine(model_id: str, language: str):
        """The dictation engine, when a job asks for the model it holds and its
        language: no second copy, nothing to load. Never re-configured for a job."""
        asr = pipe.asr
        if not asr.is_loaded or model_id != settings.active_model_id:
            return None
        if language not in ("", "auto", None, getattr(asr, "_language_code", "auto")):
            return None
        return asr

    def runner(job, out):
        cli.JOB.cancel = job.cancel
        cli.JOB.asr = dictation_engine
        cli.JOB.readback = lambda: pipe.asr if pipe.asr.is_loaded else None
        cli.JOB.keep_models = True            # Speak's engine and its idle release stay in charge
        try:
            cli.execute(argparse.Namespace(**job.args), out, in_app=True)
        finally:
            for name in ("cancel", "asr", "readback", "keep_models"):
                setattr(cli.JOB, name, None)
        return None

    try:
        svc = service.JobService(runner)
        svc.start()
        from thundertalk.core import app_activity
        app_activity.register(svc.busy)
    except Exception as exc:                  # noqa: BLE001 - the app works without it
        print(f"[Service] not started: {exc}")
        return
    from PySide6.QtWidgets import QApplication
    QApplication.instance().aboutToQuit.connect(svc.stop)


USAGE = """ThunderTalk %s

Without options this opens the app. Options:
  --cli …         command line tools (--cli --help lists them)
  --mcp           MCP server over stdio
  --selftest …    checks of this copy of the app
  --version, --help"""


def _option_answer(argv: list[str]) -> tuple[int, str] | None:
    """(exit code, text) for an option that must not open the app, else None.

    An unknown option used to start a second, complete ThunderTalk. Only
    ``--words`` count: macOS itself passes ``-psn_…`` and ``-AppleLanguages``."""
    first = argv[0] if argv else ""
    if not first.startswith("--") or first.startswith("--multiprocessing"):
        return None
    from thundertalk import __version__
    usage = USAGE % __version__
    if first == "--version":
        return 0, __version__
    if first == "--help":
        return 0, usage
    return 2, f"Unknown option {first}\n\n{usage}"


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        from thundertalk import cli
        sys.exit(cli.main(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "--mcp":
        from thundertalk.mcp import server  # stdio MCP server; tools run --cli
        server.main()
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        from thundertalk import selftest
        code = selftest.run(sys.argv[2:])
        if sys.argv[2:3] in (["start"], ["soak"]):   # threads of their own, or an audio call that is stuck
            sys.stdout.flush()
            os._exit(code)
        sys.exit(code)
    answer = _option_answer(sys.argv[1:])
    if answer is not None:
        print(answer[1], file=sys.stderr if answer[0] else sys.stdout, flush=True)
        sys.exit(answer[0])
    qInstallMessageHandler(_qt_message_filter)
    app = QApplication(sys.argv)
    from thundertalk.ui import theme as _theme
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("ThunderTalk")
    recover_system_audio()
    import atexit
    atexit.register(shutdown_system_audio)

    from thundertalk.ui.tray import app_icon
    app.setWindowIcon(app_icon())

    settings = Settings()
    _theme.start_appearance(app, settings.get("appearance"))      # before any window takes its colours
    from thundertalk.core import health
    health.start(bool(settings.get("log_enabled")))
    history = HistoryStore()
    pipe = Pipeline(settings)
    # A take in flight survives the app going away (quit, update, crash, kill):
    # its audio and recognised text are journalled and recovered on next start.
    from thundertalk.core.take_journal import TakeJournal
    journal = TakeJournal(pipe.recorder.chunks)

    def _shutdown_recording():
        # Keep the journal of a take still recording or being recognised: the
        # next start recognises it and puts it in History.
        journal.stop_writing()
        session = pipe._ducking_session or pipe._stopping_session
        if session is not None:
            session.microphone_transition("close")
        voice_sample.interrupt()
        from thundertalk.ui.studio.clone_dialog import CloneDialog
        for widget in app.topLevelWidgets():
            if isinstance(widget, CloneDialog):
                widget.reject()  # close Studio input before publishing restores
        try:
            pipe.stop_capture()
        except Exception as exc:
            audio_diagnostic("quit_capture_failed", error=type(exc).__name__)
        finally:
            shutdown_system_audio()
    app.aboutToQuit.connect(_shutdown_recording)
    overlay = VoiceOverlay()
    overlay.set_position(settings.get("overlay_position") or "top", settings.get("overlay_custom"))

    def _bar_dragged(fx: float, fy: float) -> None:
        settings.set("overlay_custom", [round(fx, 4), round(fy, 4)])
        settings.set("overlay_position", "custom")
        window.settings_page.sync_bar_position()

    overlay.on_moved(_bar_dragged)

    def _dictation_screen():
        """The display with the window the user is typing into; None keeps the bar where it was.
        Runs each time the bar is about to appear, so a changed position applies to the next dictation."""
        overlay.set_position(settings.get("overlay_position") or "top", settings.get("overlay_custom"))
        if settings.get("overlay_follow_display") is False:
            return QGuiApplication.primaryScreen()
        from thundertalk.core import text_output as _to
        from thundertalk.core.active_display import window_center
        at = window_center(_to._previous_app_pid)
        return QGuiApplication.screenAt(QPoint(*at)) if at else None

    overlay.set_screen_finder(_dictation_screen)
    overlay.set_hotkey(settings.hotkey)
    from thundertalk.ui.review_overlay import ReviewOverlay
    review_overlay = ReviewOverlay()
    state = AppState(settings.hotkey)
    window = MainWindow(settings, history, state)
    tray = TrayIcon(state)

    # --- Startup permission state (macOS) ----------------------------------
    # Onboarding walks first-run users through permissions; returning users
    # get the same system prompts as before, and anything still missing shows
    # up as a fix-it banner on Home (no modal dialog, no hard-coded language).
    def _check_permissions() -> None:
        state.refresh_permissions()
        if not settings.get("onboarding_done"):
            return
        if state.mic_status == "not_determined":
            request_microphone()
        if not state.accessibility_ok:
            request_accessibility()

    QTimer.singleShot(800, _check_permissions)

    # --- Hotwords + Language → ASR engine ---
    from thundertalk.core.context_terms import ContextCapture
    context = ContextCapture(on_terms=lambda terms: pipe.asr.set_context_terms(terms))
    pipe.asr.set_hotwords(settings.hotwords)
    pipe.asr.set_builtin_terms(settings.get("builtin_terms") is not False)
    pipe.asr.set_auto_languages(settings.get("auto_languages") or ["zh", "en"])
    pipe.asr.set_language(settings.transcription_language)
    pipe.asr.set_speaker_labels(settings.get("moss_speaker_labels"))
    window.models_page.speaker_labels_toggled.connect(pipe.asr.set_speaker_labels)

    # --- Studio: the dictation model also serves file transcription, and reads
    # cloning references / generated speech back to catch mistakes ---
    window.studio_page.set_engine(pipe.asr)
    app.aboutToQuit.connect(window.studio_page.shutdown)

    # --- Local service: agents and scripts (`thundertalk`, the MCP server) hand
    # their heavy jobs to this process, which runs them one at a time with the
    # models it already holds, dictation first (core of thundertalk/service.py).
    _start_service(settings, pipe)
    app.aboutToQuit.connect(window.models_page.shutdown_downloads)
    app.aboutToQuit.connect(lambda: pipe.translator and pipe.translator.unload())

    # --- Live preview: words so far, shown under the indicator while recording.
    # The pasted text still comes from the full-clip recognition after stop.

    # --- Only my voice: other people's stretches are silenced before any
    # recognition (preview, finished pieces, cloud segments, the final).
    from thundertalk.core import my_voice
    _voice = {"t": None}

    def _my_voice(x):
        tr = _voice["t"]
        return tr.filter(x) if tr is not None and x is not None else x

    def _snapshot():
        return _my_voice(pipe.recorder.snapshot())

    def _learn_voice(recording) -> None:
        """A finished take teaches the profile (it is the user speaking): a new
        profile builds up from the first takes, an existing one follows new mics."""
        tr = recording.get("voice") if recording else None
        if tr is None or not settings.get("my_voice_only"):
            return
        samples = recording["samples"]

        def run() -> None:
            try:
                my_voice.learn(my_voice.load_profile(), tr.take_print(samples))
            except Exception as exc:
                print(f"[MyVoice] learning skipped ({type(exc).__name__})")
        threading.Thread(target=run, daemon=True, name="my-voice-learn").start()

    live = LivePreview(_snapshot,
                       lambda s: pipe.asr.recognize(s, preview=True).text,
                       voice=lambda s, sr: heard_voice(pipe.asr, s, sr))
    live.text_changed.connect(lambda text: overlay.set_preview_text(text))

    # --- Local engines: speech that is over is decoded while the user goes on,
    # with the final's own settings; at stop only the last stretch is left, so
    # the wait no longer grows with the length of the take (#15).
    # DICTATION_GPU for every engine: the live preview takes it without waiting too, so the two skip a
    # turn for each other instead of queueing (a preview that waits looks slow and switches itself off).
    from thundertalk.core.local_stream import DEFAULT_WINDOW_S, FAST_WINDOW_S, LocalStream
    local_live = LocalStream(_snapshot, pipe.asr.recognize_window,
                             lambda: pipe.asr.max_clip_seconds, pipe.asr.stream_token, lock=DICTATION_GPU)
    pipe.asr.attach_local_stream(local_live)
    local_live.on_piece = journal.note_text
    live.text_changed.connect(journal.note_preview)

    # --- Cloud dictation: each finished stretch of speech goes to the selected
    # cloud model while recording (sent once), so the preview is that model's
    # own text and the final only has to send the last few seconds.
    from thundertalk.core.cloud_stream import GROQ_SEGMENT_S, SEGMENT_S, CloudStream
    cloud_live = CloudStream(_snapshot,
                             lambda x, prev: pipe.asr.cloud_segment(x, prev).text)
    pipe.asr.attach_stream(cloud_live)
    cloud_live.text_changed.connect(journal.note_preview)
    cloud_live.text_changed.connect(
        lambda text: overlay.set_preview_text(text) if settings.get("live_preview") else None)

    # --- Model loading helpers -----------------------------------------
    def _clear_load_worker() -> None:
        # Runs on QThread's built-in finished signal, AFTER run() has fully
        # exited — so dropping the last Python ref here is safe.
        pipe._load_worker = None

    def _start_translator_load(model_id: str, path: str) -> None:
        """Load SeamlessM4T into the TranslationEngine on a background thread.

        Translation models are NOT set as active_model_id (that's ASR-specific
        and would crash _restore_model on next launch with 'Unknown model
        family'). They simply become the loaded translator engine.
        """
        translator = pipe.get_translator()

        # Idempotency: if already loaded with this model, just update UI.
        if translator.is_loaded and translator.current_model == model_id:
            print(f"[ModelLoad] Translator already loaded: {model_id}")
            window.models_page.set_loading(model_id, False)
            window.models_page.set_translator_active(model_id)
            return

        worker = TranslatorLoadWorker(translator, model_id, path)

        def _on_translator_loaded(mid: str) -> None:
            print(f"[ModelLoad] Translator ready: {mid}")
            window.models_page.set_loading(mid, False)
            window.models_page.set_translator_active(mid)

        def _on_translator_error(mid: str, msg: str) -> None:
            window.show_load_error(f"Failed to load {mid}: {msg}")
            window.models_page.set_loading(mid, False)

        worker.loaded.connect(_on_translator_loaded)
        worker.error.connect(_on_translator_error)
        worker.finished.connect(_clear_load_worker)
        pipe._load_worker = worker
        worker.start()

    def _start_model_load(model_id: str, path: str, family: str, backend: str) -> None:
        """Start loading a model in a background thread."""
        if pipe._load_worker and pipe._load_worker.isRunning():
            window.show_load_error("Another model is already loading, please wait.")
            return

        window.models_page.set_loading(model_id, True)
        if backend != "seamless-torch":
            state.set_model_loading(model_id)

        # Translation models load into TranslationEngine, not AsrEngine.
        # AsrEngine.load_model() does not understand the SeamlessM4T-v2 family
        # and would raise ValueError("Unknown model family").
        if backend == "seamless-torch":
            _start_translator_load(model_id, path)
            return

        worker = ModelLoadWorker(
            pipe.asr, model_id, path, family, backend,
            memory_mode=settings.memory_mode,
        )

        def _on_load_finished(mid: str) -> None:
            window.set_active_model(mid)
            tray.set_model_status(mid)
            settings.set("active_model_id", mid)
            window.models_page.set_loading(mid, False)
            state.set_model_ready(mid)
            window.show_toast(t("toast.model_ready").format(name=state.model_name), "success")

        def _on_load_error(mid: str, msg: str) -> None:
            window.show_load_error(f"Failed to load {mid}: {msg}")
            window.models_page.set_loading(mid, False)
            state.set_model_error(mid, msg[:160])
            window.show_toast(t("toast.model_failed"), "error")
            traceback.print_exc()

        worker.loaded.connect(_on_load_finished)
        worker.error.connect(_on_load_error)
        worker.finished.connect(_clear_load_worker)
        pipe._load_worker = worker
        worker.start()

    # --- Restore last active model (background thread) --------------------
    # Loading weights used to run synchronously on the UI thread right after
    # the window appeared, freezing it for seconds (and for the length of a
    # download if the weights were missing). Now it goes through the same
    # worker as a manual Activate, so the UI shows "Loading model…".
    def _restore_model() -> None:
        last_model = settings.active_model_id
        if not last_model:
            return
        from thundertalk.core.models import find, get_model_path, is_downloaded
        if not is_downloaded(last_model):
            return
        path = get_model_path(last_model)
        info = find(last_model)
        if not (path and info):
            return
        # Translation engine models go through _maybe_load_translator instead.
        if info.backend == "seamless-torch":
            return
        print(f"[Startup] Loading model in background: {last_model}")
        _start_model_load(last_model, path, info.family, info.backend)

    QTimer.singleShot(500, _restore_model)

    # --- Model update (background) -----------------------------------------
    # A launch loads the weights that are on disk. When this app version pins a
    # newer revision of the active model, it is downloaded here and loaded once
    # it is complete and no dictation is running.
    pipe._model_updater = None

    def _apply_model_update(mid: str) -> None:
        from thundertalk.core.models import find, get_model_path
        info = find(mid)
        if settings.active_model_id != mid or not info:
            return
        if pipe.dictation_active or (pipe._load_worker and pipe._load_worker.isRunning()):
            QTimer.singleShot(15000, lambda: _apply_model_update(mid))
            return
        print(f"[ModelUpdate] Loading the updated {mid}")
        _start_model_load(mid, get_model_path(mid), info.family, info.backend)

    def _update_model() -> None:
        from thundertalk.core import models
        mid = settings.active_model_id
        info = models.find(mid) if mid else None
        if not (info and info.backend == "mlx" and (info.download_url or "").startswith("hf://")):
            return
        repo = info.download_url[len("hf://"):]
        import threading                       # weights 1.23.0's update left behind (cheap, never blocks dictation)
        threading.Thread(target=models.sweep_leaked_weights, args=(repo,), name="model-sweep", daemon=True).start()
        if models._local_mlx_dir(mid) is not None or not models.hf_update_pending(repo):
            return
        pipe._model_updater = ModelUpdater()
        pipe._model_updater.updated.connect(_apply_model_update)
        pipe._model_updater.start(mid, repo)

    QTimer.singleShot(20000, _update_model)

    def _probe_sources() -> None:
        # Which download hosts answer on this network (core/netsource.py): on one that
        # cannot reach huggingface.co, model lookups go to the mirror from the start.
        import threading
        from thundertalk.core import netsource
        threading.Thread(target=netsource.warm_up, name="net-sources", daemon=True).start()

    QTimer.singleShot(3000, _probe_sources)
    from thundertalk.core.relocate import put_away_images
    QTimer.singleShot(4000, put_away_images)      # dragged in by hand: close the disk image it came from

    from thundertalk.core import text_output
    proofread = window.proofread_page
    QTimer.singleShot(1000, proofread.refresh_for_startup)
    text_output.activity.set_hotkey(settings.hotkey)
    text_output.activity.start()
    pipe._last_paste = None
    pipe._shortcut_serial = 0
    pipe._cleanup_worker = None

    def _cancel_cleanup():
        if pipe._cleanup_worker is not None:
            pipe._cleanup_worker.cancel.set()
        pipe._cleanup_worker = None

    def _shutdown_cleanup():
        _cancel_cleanup()
        for worker in list(pipe._workers):
            if isinstance(worker, LlmRewriteWorker):
                worker.cancel.set()
                worker.wait()
        proofread.shutdown()
        text_output.activity.stop()

    app.aboutToQuit.connect(_shutdown_cleanup)
    proofread.toggle.toggled_signal.connect(lambda _value: _cancel_cleanup())

    # --- Model loading from UI -----------------------------------------
    def on_load_model(model_id: str, path: str, family: str, backend: str) -> None:
        _start_model_load(model_id, path, family, backend)

    window.load_model_signal.connect(on_load_model)

    # --- Auto-learn hotwords -------------------------------------------
    def _on_auto_learned_word(word: str) -> None:
        print(f"[AutoLearn] New hotword: {word}")
        QTimer.singleShot(0, lambda: window.hotwords_page.add_hotword_external(word))
        QTimer.singleShot(0, lambda: window.show_toast(
            t("toast.hotword_learned").format(w=word), "success"))

    set_auto_learn_callback(_on_auto_learned_word)

    def _paste_and_learn(text: str) -> None:
        keep_clipboard = not settings.get("save_to_clipboard")
        paste_text(text, keep_clipboard=keep_clipboard)
        notify_auto_learn(text)

    # --- Voice pipeline ------------------------------------------------
    # DICTATION is raised when recording starts and lowered exactly once per
    # recording: here (after the paste is dispatched), in _on_asr_error, or on
    # an early exit in on_toggle. Studio jobs pause while it is raised.
    def _on_asr_done(text: str, ms: int, dur: float, backend: str, rtf: float,
                     recording=None) -> None:
        try:
            if _cancelled(recording):
                _keep_cancelled(recording, text, dur, ms)
                return
            _handle_asr_done(text, ms, dur, backend, rtf, recording)
        finally:
            DICTATION.end()

    def _cancelled(recording) -> bool:
        return recording is not None and recording.get("take") == pipe._cancelled_take

    def _keep_cancelled(recording, text: str = "", dur: float | None = None, ms: int = 0) -> None:
        """Esc discarded this take (#13): nothing is pasted, but its text goes
        to History marked as cancelled, so a slip of the finger loses nothing.
        The audio is saved only when "keep recent recordings" is on."""
        keep = settings.get("keep_recent_recordings")
        samples = recording["samples"] if recording else None
        text = (text or "").strip() or (recording or {}).get("preview", "").strip()
        audio_diagnostic("dictation_cancel_kept", audio=bool(keep), chars=len(text))
        if samples is None or len(samples) < 800 or not (text or keep):
            _journal_done(journal, recording)
            return
        _save_recent_recording(recording, text, "", keep, recognition_source="cancelled")
        history.add(text=text, duration_secs=dur if dur is not None else len(samples) / 16000,
                    inference_ms=ms, model=recording["model"], recognition_source="cancelled",
                    recording_path=recording.get("recording_path", ""))
        _journal_done(journal, recording)
        QTimer.singleShot(50, window.home_page.refresh)

    def _handle_asr_done(text: str, ms: int, dur: float, backend: str, rtf: float,
                         recording=None) -> None:
        # Audio is restored when recording stops (before ASR), not here.
        t_start = time.perf_counter()
        state.set_recording(st.REC_IDLE)
        print("[Toggle] _on_asr_done called")
        # Note: do NOT clear pipe._worker here — the QThread's run() hasn't
        # fully unwound yet when this handler fires. Clearing now can drop the
        # last Python ref and trigger dealloc of a still-running QThread, which
        # Qt aborts on with SIGABRT. _clear_asr_worker() handles it from the
        # built-in finished signal, after run() has returned.
        print(f'[ASR] Result: "{text}" ({ms}ms, backend={backend}, RTF={rtf:.3f})')
        reference = recording["preview"] if recording else ""
        speech = recording is not None and (heard_voice(pipe.asr, recording["samples"]) or (
            bool(reference.strip()) and not has_audio_energy(recording["samples"])))
        if (recording is not None and speech
                and (not text.strip() or recording.get("truncated", False))
                and not recording.get("recovery_attempted", False)):
            from thundertalk.core.asr import AsrResult
            recording["recovery_attempted"] = True
            recovery = AsrWorker(pipe.asr, recording["samples"], wait_before=live.wait_idle,
                                 lock=DICTATION_GPU, preview_text=reference, prepare=_my_voice,
                                 initial=AsrResult(text, dur, ms, recording["model"], backend,
                                                   truncated=recording.get("truncated", False)))

            def recovered(txt, elapsed, duration, be, ratio):
                recording["recovery_source"] = recovery.result.recovery_source
                _on_asr_done(txt, elapsed, duration, be, ratio, recording)

            recovery.done.connect(recovered)
            recovery.error.connect(lambda msg: _on_asr_error(msg, recording))
            recovery.waiting.connect(overlay.show_waiting)
            DICTATION.begin()  # the current completion relinquishes its own lease
            _track_worker(recovery)
            recovery.start()
            return
        source = recording.get("recovery_source", "final") if recording else "final"
        raw_text = "" if source == "preview" else text
        if not backend.startswith("seamless-torch") and backend != "cloud":
            # (a cloud final is not merged with the on-device preview: it is the better reading)
            text = merge_preview_terms(text, reference)
            if text != raw_text:
                print(f"[DictationMerge] {raw_text!r} → {text!r} (preview={reference!r})")
        if settings.get("tidy_dictation") is not False and text:
            from thundertalk.core.tidy import tidy
            tidied = tidy(text)
            if tidied != text:
                print(f"[DictationTidy] {len(text)} → {len(tidied)} chars")
                text = tidied

        def _remember(pasted):
            _save_recent_recording(recording, raw_text, pasted,
                                   settings.get("keep_recent_recordings"),
                                   recognition_source=source,
                                   force=source in ("preview", "failed", "partial", "redecoded"))

        # Persist even an unrecoverable take before dispatching its paste.
        if text or speech:
            if not text:
                source = "failed"
            _remember_dictation(history, recording, raw_text, text, dur, ms,
                                 pipe.asr.current_model or "unknown", source,
                                 settings.get("keep_recent_recordings"))
            QTimer.singleShot(50, window.home_page.refresh)
        if text:
            _learn_voice(recording)
        _journal_done(journal, recording)

        if text:
            overlay.hide_overlay()
            if window.accept_onboarding_dictation(text):
                return
            if recording and "return_target" in recording:
                # Final text is already durable. Do not queue an undo/rewrite
                # or a translation popup after an explicit send.
                target = recording["return_target"]
                if target and (source != "final" or recording.get("truncated")):
                    from dataclasses import replace
                    target = replace(target, can_send=False)
                _shortcut_paste(text, target, recording["take"], send=True)
                audio_diagnostic("dictation_done", shortcut=True)
                return
            # Dispatch the recovered/final text after its history entry is durable.
            ticket = text_output.paste_dictation(text, not settings.get("save_to_clipboard"))
            if pipe._last_paste is not None:
                pipe._last_paste.invalidate()
            pipe._last_paste = ticket
            if recording and "t_stop" in recording:
                # The whole wait as the user feels it, key to paste; inference_ms is recognition alone.
                audio_diagnostic("dictation_done", seconds=round(dur, 1), model=recording["model"],
                                 after_key_ms=round((time.perf_counter() - recording["t_stop"]) * 1000),
                                 mic_ms=recording["mic_ms"], **recording.get("stages", {}))
            notify_auto_learn(text)
            paste_dispatch_ms = int((time.perf_counter() - t_start) * 1000)
            print(f"[Toggle] Post-ASR dispatch took {paste_dispatch_ms}ms")
            # AI proofreading in the background; replaces the paste only if untouched.
            if (not backend.startswith("seamless-torch")
                    and settings.get("llm_rewrite_enabled")
                    and not (settings.translation_target != "off" and settings.translation_mode == "review")):
                _launch_rewrite(text, ticket, reference_text=reference or None)
            # Review mode: kick off T2TT translation in parallel; the popup
            # is shown when translated text comes back. Only triggers when
            # the result we just got was an ASR pass (not S2TT translator).
            is_asr_result = not backend.startswith("seamless-torch")
            tgt = settings.get("translation_target")
            mode = settings.get("translation_mode")
            translator = pipe.translator
            if (
                is_asr_result
                and tgt
                and tgt != "off"
                and mode == "review"
                and translator
                and translator.can_translate
            ):
                from thundertalk.core.translate import detect_src_lang
                src_lang = detect_src_lang(text)
                print(f"[Review] T2TT {src_lang}→{tgt} on {len(text)} chars")
                # Defer the popup briefly so the original paste actually
                # lands in the user's app first. Without this, the popup
                # races ahead of the async paste and the user sees the
                # translation before their original is even visible.
                _t2t_text = text
                _t2t_tgt = tgt
                QTimer.singleShot(
                    300,
                    lambda: pipe.review_started.emit(_t2t_text, _t2t_tgt),
                )
                t2t_worker = TextTranslateWorker(translator, text, src_lang, tgt)
                t2t_worker.done.connect(_on_t2tt_done)
                t2t_worker.error.connect(_on_t2tt_error)
                _track_worker(t2t_worker)
                t2t_worker.start()
        else:
            if not speech:
                _remember("")
            overlay.show_error(t("overlay.recognition_failed" if speech else "overlay.no_speech"))

    def _on_asr_error(msg: str, recording=None) -> None:
        if _cancelled(recording):
            DICTATION.end()
            _keep_cancelled(recording)
            return
        if getattr(pipe.asr, "is_cloud", False) is True:
            window.show_toast(t("cloud.dictation_failed").format(err=msg[:180]), "error")
        if recording is not None and (heard_voice(pipe.asr, recording["samples"]) or (
                recording["preview"].strip() and not has_audio_energy(recording["samples"]))):
            _on_asr_done("", 0, len(recording["samples"]) / 16000,
                         pipe.asr.active_backend, 0, recording)
            return
        DICTATION.end()
        print("[Toggle] _on_asr_error called")
        state.set_recording(st.REC_IDLE)
        print(f"[ASR] Error: {msg}")
        _save_recent_recording(recording, "", "", settings.get("keep_recent_recordings"))
        _journal_done(journal, recording)
        overlay.show_error(msg[:40])

    def _track_worker(w) -> None:
        """Keep `w` Python-side referenced until its QThread.finished fires.

        Replaces the older `pipe._worker = w` single-ref pattern, which broke
        when a second worker started before the first finished — assigning to
        `pipe._worker` dropped the running thread's wrapper.
        """
        pipe._workers.append(w)
        def _untrack() -> None:
            try:
                pipe._workers.remove(w)
            except ValueError:
                pass
            w.deleteLater()
        w.finished.connect(_untrack)

    def _on_t2tt_done(original: str, translated: str, tgt_lang: str) -> None:
        print(
            f'[Review] T2TT done: "{original[:30]}…" → "{translated[:30]}…" ({tgt_lang})'
        )
        # Backfill the translation onto the existing history entry so the
        # Home page can show / let the user copy it later.
        history.update_translation(original, translated, tgt_lang)
        QTimer.singleShot(50, window.home_page.refresh)
        pipe.review_ready.emit(original, translated, tgt_lang)

    def _on_t2tt_error(msg: str) -> None:
        print(f"[Review] T2TT error: {msg}")
        # Original text is already pasted; silently drop the translation.
        # No overlay needed — user has the original; the popup just doesn't appear.

    def _launch_rewrite(text, ticket, reference_text=None):
        provider = proofread.chosen_provider()
        if provider is None:
            return
        _cancel_cleanup()
        try:
            timeout = min(120.0, max(1.0, float(settings.get("cleanup_timeout"))))
        except (ValueError, TypeError):
            timeout = 60.0
        worker = LlmRewriteWorker(provider, text, proofread.chosen_model(provider),
                                  ticket, timeout, not settings.get("save_to_clipboard"),
                                  hotwords=settings.hotwords, reference_text=reference_text,
                                  effort=proofread.chosen_effort(provider) or None)
        pipe._cleanup_worker = worker
        overlay.show_cleanup(text)

        def _ready(original, corrected, applied):
            if pipe._cleanup_worker is worker and not worker.cancel.is_set() and not pipe._recording:
                if applied:
                    overlay.show_cleanup_diff(original, corrected)
                else:
                    overlay.show_result(t("cleanup.skipped"))

        def _failed(error):
            if pipe._cleanup_worker is worker and not worker.cancel.is_set() and not pipe._recording:
                from thundertalk.ui.pages.proofread_page import error_reason
                overlay.show_error(t("cleanup.error").format(reason=error_reason(error)))

        worker.proofread_ready.connect(_ready)
        worker.proofread_failed.connect(_failed)

        def _done():
            if pipe._cleanup_worker is worker:
                pipe._cleanup_worker = None
                if not pipe._recording and state.recording == st.REC_IDLE and overlay._state == overlay._CLEANUP:
                    overlay.hide_overlay()
        worker.done.connect(_done)
        _track_worker(worker)
        worker.start()

    # Grace period (ms) between stop-requested and stream-closed so the
    # audio callback can capture trailing speech that is still being spoken
    # as the user's fingers reach the hotkey. Without this, the OS driver /
    # PortAudio in-flight buffer (~50-150ms) plus any audio spoken during
    # keystroke reaction (~100-200ms) is lost, eating 1-2 trailing syllables.
    TAIL_GRACE_MS = 250

    from thundertalk.ui.mic_recovery import MicStartup, visualizer_running
    mic_startup = MicStartup(pipe.recorder, pipe)
    mic_recovery = None                             # set once the window and the updater exist

    @Slot()
    def on_toggle(*, send=False, target=None) -> None:
        audio_diagnostic("hotkey", recording=pipe._recording, starting=pipe._starting,
                         stopping=pipe._stopping)
        print(f"[Toggle] on_toggle called, _recording={pipe._recording}")
        if not pipe.dictation_active and mic_recovery is not None and mic_recovery.hotkey():
            return                                  # the microphone is stuck: said so, restarting
        if pipe._stopping:
            audio_diagnostic("hotkey_skipped", reason="microphone_tail")
            return  # the previous microphone stream still owns its tail
        if pipe._starting:
            audio_diagnostic("capture_cancelled", reason="hotkey_during_startup")
            pipe._starting = False
            mic_startup.cancel()
            DICTATION.end()
            state.set_recording(st.REC_IDLE)
            overlay.hide_overlay()
            _sync_escape()
            return
        if pipe._recording:
            # ---- STOP recording ----
            t_stop = time.perf_counter()
            live.stop()             # no new preview decodes; final takes priority
            cloud_live.stop()       # no new segments; the final takes what was sent
            local_live.stop()       # no new pieces; the final takes what is decoded
            if _voice["t"] is not None:
                _voice["t"].stop()  # the final brings it up to date itself
            print(f"[Toggle] Stop requested, capturing {TAIL_GRACE_MS}ms tail...")
            overlay.show_transcribing()
            state.set_recording(st.REC_TRANSCRIBING)
            pipe._recording = False
            pipe._stopping = True
            _sync_escape()
            session, pipe._ducking_session = pipe._ducking_session, None
            pipe._stopping_session = session
            take = pipe._take_id

            def _finalize_stop() -> None:
                journal.stop_writing()              # before the recorder lets go of its chunks
                try:
                    samples = stop_recording_and_restore(pipe.recorder, session)
                except Exception as exc:
                    DICTATION.end()
                    state.set_recording(st.REC_IDLE)
                    overlay.show_error(t("overlay.mic_unavailable"))
                    print(f"[Toggle] recorder.stop failed: {exc}")
                    return
                finally:
                    pipe._stopping = False
                    pipe._stopping_session = None
                    _sync_escape()
                journal.replace_audio(samples)       # the whole take, tail included
                stop_ms = int((time.perf_counter() - t_stop) * 1000)
                print(f"[Toggle] Restoring system audio ({stop_ms}ms total)")
                cancelled = take == pipe._cancelled_take   # Esc: recognise, keep, don't paste

                if samples is None or len(samples) < 800:
                    print("[Toggle] Too short (audio already restored on stop)")
                    journal.finish()
                    DICTATION.end()
                    if not cancelled:
                        state.set_recording(st.REC_IDLE)
                        overlay.show_error(t("overlay.too_short"))
                    return

                if pipe.recorder.silent_seconds >= SILENT_MIC_S:
                    # Nothing but digital zeros: no model can find words in it,
                    # and "No speech detected" would hide the real problem.
                    print(f"[Toggle] Mic gave digital silence: {pipe.recorder.device_name!r}")
                    audio_diagnostic("microphone_silent", lid=bool(pipe.recorder.lid_closed_builtin))
                    journal.finish()
                    DICTATION.end()
                    if not cancelled:
                        state.set_recording(st.REC_IDLE)
                        overlay.show_error(_silent_mic_text(hint=False), 6000)
                    return

                recording = _recording_of(samples, take)
                recording["t_stop"], recording["mic_ms"] = t_stop, stop_ms
                if send:
                    recording["return_target"] = target

                def _done(text, ms, dur, backend, rtf):
                    result = getattr(worker, "result", None)
                    if result is not None:
                        recording["recovery_attempted"] = True
                        recording["recovery_source"] = result.recovery_source or "final"
                        recording["truncated"] = result.truncated
                    recording["stages"] = getattr(worker, "stages", {})
                    _on_asr_done(text, ms, dur, backend, rtf, recording=recording)

                def _error(msg):
                    _on_asr_error(msg, recording=recording)

                tgt = settings.get("translation_target")
                mode = settings.get("translation_mode") or "direct"

                # Direct mode: SeamlessM4T S2TT (audio → translated text directly)
                if tgt and tgt != "off" and mode == "direct":
                    translator = pipe.get_translator()
                    if not translator.can_translate:
                        print("[Toggle] Direct translation but model not loaded")
                        journal.finish()
                        DICTATION.end()
                        state.set_recording(st.REC_IDLE)
                        overlay.show_error(t("overlay.no_translator"))
                        return
                    print(f"[Toggle] Starting Direct translation → {tgt} on {len(samples)} samples")
                    worker = TranslationWorker(translator, samples, tgt, prepare=_my_voice)
                    worker.done.connect(_done)
                    worker.error.connect(_error)
                    _track_worker(worker)
                    worker.start()
                    return

                # Off mode OR Review mode: route through ASR first.
                # Review mode adds T2TT in _on_asr_done after the ASR result
                # is pasted, then shows the review popup.
                if not pipe.asr.is_loaded:
                    print("[Toggle] No ASR model (audio already restored on stop)")
                    journal.finish()
                    DICTATION.end()
                    state.set_recording(st.REC_IDLE)
                    overlay.show_error(t("overlay.no_model"))
                    return

                if tgt and tgt != "off" and mode == "review":
                    print(f"[Toggle] Starting Review (ASR → T2TT → popup) on {len(samples)} samples")
                else:
                    print(f"[Toggle] Starting ASR on {len(samples)} samples")
                pipe.asr.set_context_terms(context.terms)
                def _settle() -> None:
                    live.wait_idle()            # a preview decode in flight
                    local_live.wait_idle()      # a piece in flight (it holds the GPU lock)

                worker = AsrWorker(pipe.asr, samples,
                                   wait_before=_settle, lock=DICTATION_GPU,
                                   preview_text=recording["preview"], prepare=_my_voice)
                worker.done.connect(_done)
                worker.error.connect(_error)
                if not cancelled:
                    worker.waiting.connect(overlay.show_waiting)
                _track_worker(worker)
                worker.start()

            QTimer.singleShot(TAIL_GRACE_MS, _finalize_stop)
        else:
            # ---- START recording ----
            if mic_startup.pending:
                overlay.show_error(t("overlay.mic_stuck.recovering"))
                return
            if not pipe.asr.is_loaded:
                audio_diagnostic("hotkey_skipped", reason="model_unavailable",
                                 loading=state.model_status == st.MODEL_LOADING)
                fetching = window.models_page.is_downloading(settings.get("pending_model") or "-")
                if state.model_status != st.MODEL_LOADING and not fetching:
                    window.show_model_setup()
                overlay.show_error(
                    t("status.loading") if state.model_status == st.MODEL_LOADING
                    else t("onb.model.still_downloading") if fetching
                    else t("onb.model.required")
                )
                return
            # A denied microphone doesn't raise — PortAudio just yields silence,
            # which used to surface as a baffling "No speech detected".
            state.refresh_permissions()
            if state.mic_status in ("denied", "restricted"):
                audio_diagnostic("hotkey_skipped", reason="microphone_denied")
                overlay.show_error(t("overlay.mic_denied"))
                return
            # Dismiss any leftover Review popup from a previous round
            review_overlay.hide_review()
            _cancel_cleanup()
            save_frontmost_app()
            # Names around the cursor become hotwords for this take; read off the UI thread.
            context.start(text_output._previous_app_pid if settings.get("context_hotwords") is not False else None)
            text_output.activity.set_hotkey(settings.hotkey)
            if not text_output.activity.available:
                text_output.activity.stop()
                text_output.activity.start()
            # Show overlay immediately so user gets instant visual feedback
            pipe._starting = True
            pipe._take_id += 1
            pipe._start_pid = text_output._frontmost_pid()
            _sync_escape()
            pipe._playback_percent = volume = recording_volume(settings)
            audio_diagnostic("recording_requested", ducking=volume < 100, volume_percent=volume)
            DICTATION.begin()
            overlay.show_connecting()
            voice_sample.interrupt()
            mic = settings.microphone
            pipe._before_mic = playback_before_mic() if volume < 100 else None
            mic_startup.begin(None if mic == "auto" else mic)

    def _recording_of(samples, take: int) -> dict:
        return {"samples": samples,
                "preview": cloud_live.text if pipe.asr.is_cloud else live.last_clean_text(),
                "preview_stats": live.stats,
                "model": settings.active_model_id or pipe.asr.current_model or "unknown",
                "language": settings.transcription_language,
                "hotwords": list(settings.hotwords),
                "keep": settings.get("keep_recent_recordings"),
                "take": take,
                "journal": journal.take_id,
                "voice": _voice["t"]}

    @Slot()
    def on_escape() -> None:
        """Esc during a dictation discards it without inserting text (#13)."""
        transcribing = state.recording == st.REC_TRANSCRIBING
        audio_diagnostic("dictation_cancel", starting=pipe._starting, recording=pipe._recording,
                         stopping=pipe._stopping, transcribing=transcribing)
        if pipe._starting:                      # microphone still opening
            pipe._starting = False
            mic_startup.cancel()
            DICTATION.end()
        elif pipe._recording:
            # Stop as usual so the take is still recognised (its text goes to
            # History); the result is dropped instead of pasted.
            pipe._cancelled_take = pipe._take_id
            on_toggle()
        elif pipe._stopping or transcribing:
            # _finalize_stop / the ASR worker see the id: the text goes to
            # History, nothing is pasted.
            pipe._cancelled_take = pipe._take_id
        else:
            _sync_escape()
            return
        state.set_recording(st.REC_IDLE)
        overlay.show_result(t("overlay.cancelled"))
        _sync_escape()

    def _sync_escape() -> None:
        listener = getattr(pipe, "hotkey_listener", None)
        if listener is not None:
            listener.set_escape_armed(pipe.dictation_active or state.recording != st.REC_IDLE)
            if sys.platform == "darwin":
                if not listener.arm_return(pipe._recording and settings.get("return_to_send") is True,
                                           _request_send):
                    overlay.show_error(t("shortcut.permission"))

    def _start_capture(error: str) -> None:
        if not pipe._starting:
            return
        pipe._starting = False
        if error:
            DICTATION.end()
            _sync_escape()
            key = "overlay.mic_unavailable"
            if error == "timeout":
                visualizer = visualizer_running()
                audio_diagnostic("mic_timeout_hint", visualizer=visualizer)
                key = "overlay.mic_stuck.visualizer" if visualizer else "overlay.mic_timeout"
            overlay.show_error(t(key), 6000)
            return
        pipe._recording = True
        overlay.show_recording()
        journal.begin(new_recording_id(), model=settings.active_model_id or pipe.asr.current_model or "unknown",
                      language=settings.transcription_language)
        if _voice["t"] is not None:
            _voice["t"].stop()
        _voice["t"] = None
        if settings.get("my_voice_only") and not pipe.asr.labels_speakers:
            from thundertalk.core import speaker_check, voice_extract
            if voice_extract.missing():
                threading.Thread(target=voice_extract.ensure, daemon=True, name="my-voice-extract").start()
            if speaker_check.available():
                prof = my_voice.load_profile()
                # until the profile is ready nothing is silenced; the take still teaches it
                _voice["t"] = my_voice.VoiceTracker(prof if my_voice.ready(prof) else None)
                if my_voice.ready(prof):
                    _voice["t"].follow(pipe.recorder.snapshot)
            else:
                threading.Thread(target=speaker_check.ensure, daemon=True, name="my-voice-model").start()
        state.set_recording(st.REC_RECORDING)
        live.reset()
        if pipe.asr.is_cloud:
            mid = pipe.asr.current_model or ""
            cloud_live.start(GROQ_SEGMENT_S if mid.startswith("groq:") else SEGMENT_S)
        elif preview_wanted(settings):
            live.start()
        direct = (settings.get("translation_target") or "off") != "off" and \
            (settings.get("translation_mode") or "direct") == "direct"     # no ASR pass at all
        if pipe.asr.streams_locally and not direct and settings.get("finish_while_speaking") is not False:
            local_live.start(FAST_WINDOW_S if settings.get("fast_finish") is True else DEFAULT_WINDOW_S)
        print("[Toggle] Recording started")
        # Use the preference from this keypress only after the microphone opened.
        if pipe._playback_percent < 100:
            try:
                session = mute_system_audio(pipe._playback_percent, before_open=pipe._before_mic)
            except Exception as exc:
                # Muting is a courtesy; it must never block dictation.
                print(f"[Toggle] speaker mute startup failed: {exc}")
                audio_diagnostic("mute_unavailable_continue", error=type(exc).__name__)
                return
            pipe._ducking_session = session
            session.ready.add_done_callback(lambda _future: pipe.audio_ready.emit(session))

    mic_startup.ready.connect(_start_capture)

    def _on_mute_ready(session) -> None:
        """Playback adjustment finished after capture began: let the session watch the
        microphone's output-graph change, then verify in the background.
        Results are logged only; the take is never interrupted or trimmed."""
        if session is not pipe._ducking_session or not pipe._recording:
            audio_diagnostic("mute_ready_after_stop")
            return
        try:
            session.ready.result()  # already done; never blocks the Qt thread
            session.microphone_transition("open")
            checked = session.synchronize()
            checked.add_done_callback(lambda future: pipe.capture_ready.emit((session, future)))
        except Exception as exc:
            audio_diagnostic("mute_unconfirmed_continue", error=type(exc).__name__)

    def _on_mute_checked(payload) -> None:
        session, checked = payload
        try:
            checked.result()
            session.diagnostic("mute_verified_during_capture")
        except Exception as exc:
            # Background audio may still be audible; record anyway and
            # restore at stop. Never abort a dictation over muting.
            audio_diagnostic("capture_check_failed_continue", error=type(exc).__name__)

    pipe.audio_ready.connect(_on_mute_ready, Qt.QueuedConnection)
    pipe.capture_ready.connect(_on_mute_checked, Qt.QueuedConnection)

    pipe.toggle_signal.connect(on_toggle, Qt.QueuedConnection)

    def _hotkey_is_modifier_only(combo: str) -> bool:
        from thundertalk.core.hotkey import _is_modifier_name, _parse_combo
        parts = _parse_combo(combo or "")
        return bool(parts) and all(_is_modifier_name(p) for p in parts)

    # Hold to Record (#11): see core/hold.py.
    from thundertalk.core.hold import HoldGate
    from thundertalk.core.hotkey import input_activity
    hold_gate = HoldGate(
        hold_mode=lambda: settings.get("press_mode") == "hold",
        delay_ms=lambda: int(settings.get("hold_delay_ms") or 300),
        busy=lambda: pipe._recording or pipe._starting,
        toggle=on_toggle,
        log=audio_diagnostic,
        modifier_only=lambda: _hotkey_is_modifier_only(settings.hotkey),
        activity=input_activity,
    )
    pipe.press_signal.connect(hold_gate.press, Qt.QueuedConnection)
    pipe.release_signal.connect(hold_gate.release, Qt.QueuedConnection)
    pipe.chord_signal.connect(hold_gate.chord, Qt.QueuedConnection)

    # --- Review overlay (translation confirm popup) -------------------
    # `review_started` fires the moment the original is pasted; popup
    # appears in loading state. `review_ready` fires when T2TT finishes
    # and fills in the translation.
    pipe.review_started.connect(review_overlay.show_review_loading)
    pipe.review_ready.connect(
        lambda _orig, translated, tgt: review_overlay.update_translation(
            translated, tgt
        )
    )

    def _on_replace_clicked(translated: str) -> None:
        from thundertalk.core.text_output import replace_pasted_text
        keep_clipboard = not settings.get("save_to_clipboard")
        replace_pasted_text(translated, keep_clipboard=keep_clipboard)

    review_overlay.replace_clicked.connect(_on_replace_clicked)

    def _on_review_lang_changed(original: str, new_lang: str) -> None:
        """User picked a different target language in the popup.
        Persist to settings and re-run T2TT immediately."""
        settings.set("translation_target", new_lang)
        translator = pipe.translator
        if translator is None or not translator.can_translate:
            print("[Review] Lang change requested but translator not loaded")
            return
        from thundertalk.core.translate import detect_src_lang
        src_lang = detect_src_lang(original)
        print(f"[Review] Re-translate {src_lang}→{new_lang}")
        worker = TextTranslateWorker(translator, original, src_lang, new_lang)
        worker.done.connect(_on_t2tt_done)
        worker.error.connect(_on_t2tt_error)
        _track_worker(worker)
        worker.start()

    review_overlay.lang_change_requested.connect(_on_review_lang_changed)

    # Feed live mic level into the overlay waveform — only runs while
    # recording so idle CPU stays near zero.
    _level_timer = QTimer()
    _level_timer.setInterval(40)
    def _silent_mic_text(hint: bool) -> str:
        rec = pipe.recorder
        mic = rec.device_name or t("settings.mic.label")
        lid = rec.lid_closed_builtin
        key = {(True, True): "overlay.mic_silent.hint_lid", (True, False): "overlay.mic_silent.hint",
               (False, True): "overlay.mic_silent.lid", (False, False): "overlay.mic_silent"}[(hint, lid)]
        return t(key).format(mic=mic)

    def _push_level() -> None:
        rms = pipe.recorder.current_rms
        overlay.set_audio_level(rms)
        state.push_level(rms)
        # A mic that gives pure digital zeros (closed MacBook lid, muted
        # interface) can't hear anyone: say which one, while still recording.
        if pipe._recording and pipe.recorder.silent_seconds >= SILENT_MIC_S:
            hint = _silent_mic_text(hint=True)
            if overlay.preview_text != hint:
                overlay.set_preview_text(hint)

    _level_timer.timeout.connect(_push_level)

    _orig_show_recording = overlay.show_recording
    def _show_recording_wrapped() -> None:
        _orig_show_recording()
        _level_timer.start()
    overlay.show_recording = _show_recording_wrapped

    _orig_show_transcribing = overlay.show_transcribing
    def _show_transcribing_wrapped() -> None:
        _level_timer.stop()
        _orig_show_transcribing()
    overlay.show_transcribing = _show_transcribing_wrapped

    _orig_hide = overlay.hide_overlay
    def _hide_wrapped() -> None:
        _level_timer.stop()
        _orig_hide()
    overlay.hide_overlay = _hide_wrapped

    # --- Audio device watcher -----------------------------------------
    # Listens for hot-plug, BT pairing, and A2DP↔HFP profile transitions
    # so the mic dropdown stays live and the saved input device is
    # rediscovered if it appears after launch (login-launch race).
    get_watcher().start(recorder=pipe.recorder)

    # The tap thread records only identifiers. AX and clipboard work never
    # runs inside the system event callback.
    def _request_shortcut(send):
        pipe.shortcut_signal.emit((send, pipe._take_id, text_output._frontmost_pid(),
                                   text_output.activity.generation))

    def _request_send():
        _request_shortcut(True)

    def _shortcut_paste(text, target, take, *, send):
        if take != pipe._take_id or (send and take == pipe._cancelled_take):
            return
        _cancel_cleanup()
        if pipe._last_paste:
            pipe._last_paste.invalidate()
        pipe._shortcut_serial += 1
        serial = pipe._shortcut_serial

        def current():
            return (pipe._shortcut_serial == serial and pipe._take_id == take
                    and (not send or (pipe._cancelled_take != take and settings.get("return_to_send") is True)))

        def done(result):
            pipe.shortcut_done.emit((serial, take, send, result))

        text_output.paste_here(text, target, not send or not settings.get("save_to_clipboard"), current, done)

    def _shortcut_done(info):
        serial, take, send, result = info
        audio_diagnostic("shortcut_output", requested_return=send, outcome=result)
        if serial != pipe._shortcut_serial or take != pipe._take_id or pipe.dictation_active:
            return
        if result == "skipped":
            overlay.show_error(t("shortcut.skipped"))
        elif send and result == "pasted":
            overlay.show_result(t("shortcut.manual"))

    def _shortcut_request(info):
        send, take, pid, generation = info
        if take != pipe._take_id:
            return
        if send:
            if not pipe._recording or settings.get("return_to_send") is not True:
                return
            # Pin the destination when Return is pressed, including edits
            # made during dictation. Later user input cancels the dispatch.
            target = None
            if pid == pipe._start_pid:
                target = text_output.capture_target(pid, generation, send=True)
            on_toggle(send=True, target=target)
        elif not pipe.dictation_active and state.recording == st.REC_IDLE:
            text = history.last_dictation()
            if not text:
                overlay.show_error(t("shortcut.empty"))
                return
            from thundertalk.core.hotkey import paste_shortcut
            binding = paste_shortcut(settings.get("paste_last_hotkey") or "", settings.hotkey)
            if binding:
                target = text_output.capture_target(pid, generation, replay_modifiers=binding[1])
                _shortcut_paste(text, target, take, send=False)

    pipe.shortcut_signal.connect(_shortcut_request, Qt.QueuedConnection)
    pipe.shortcut_done.connect(_shortcut_done, Qt.QueuedConnection)

    # --- Hotkey --------------------------------------------------------
    hotkey = HotkeyListener(on_toggle=pipe.press, key_name=settings.hotkey,
                            on_release=pipe.release, on_chord=pipe.chord,
                            on_escape=pipe.escape)
    hotkey.start()
    pipe.hotkey_listener = hotkey
    # Esc is only taken over while a dictation is in progress (#13).
    pipe.escape_signal.connect(on_escape, Qt.QueuedConnection)
    state.recording_changed.connect(lambda _s: _sync_escape())

    def _on_hotkey_setting_changed(key_name: str) -> None:
        hotkey.set_hotkey(key_name)
        state.set_hotkey(key_name)
        overlay.set_hotkey(key_name)

    window.settings_page.hotkey_changed.connect(_on_hotkey_setting_changed)
    if sys.platform == "darwin":
        def _bind_paste(key):
            return hotkey.configure_paste(key, lambda: _request_shortcut(False))

        window.settings_page.register_paste_key = _bind_paste
        window.settings_page.return_changed.connect(lambda _: _sync_escape())
        if not _bind_paste(settings.get("paste_last_hotkey") or ""):
            overlay.show_error(t("shortcut.permission"))

    # While the user is capturing a new hotkey, gate the global listener so
    # pressing the current hotkey doesn't trigger recording.
    window.settings_page.capture_started.connect(lambda: hotkey.set_enabled(False))
    window.settings_page.capture_ended.connect(lambda: hotkey.set_enabled(True))

    def _on_hotwords_changed(words: list[str]) -> None:
        pipe.asr.set_hotwords(words)
        if pipe.asr.needs_reload_for_hotwords and pipe.asr.is_loaded:
            mid = pipe.asr.current_model
            md = pipe.asr._model_dir
            mf = pipe.asr._model_family
            be = pipe.asr._active_backend
            if md and mf:
                _start_model_load(mid or "", md, mf, be)

    window.hotwords_page.hotwords_changed.connect(_on_hotwords_changed)
    window.hotwords_page.builtin_terms_changed.connect(pipe.asr.set_builtin_terms)

    # --- Language setting → ASR engine ---
    def _on_settings_changed() -> None:
        pipe.asr.set_language(settings.transcription_language)

    window.settings_page.settings_changed.connect(_on_settings_changed)

    # --- Translation engine (lazy load) --------------------------------
    def _maybe_load_translator() -> None:
        """Prepare SeamlessM4T for its next worker job when downloaded and enabled.

        Updates the inline translator-status row inside the TranslationModeCard
        with one of: hidden / missing / loading / ready / error so the user
        can see what's happening without guessing from spinners.
        """
        tgt = settings.get("translation_target")
        if not tgt or tgt == "off":
            # Free SeamlessM4T if it was previously loaded. Without this
            # the translator engine sits in RAM (~4 GB MPS + ~5 GB CPU)
            # until app quit even though the user has explicitly turned
            # translation off.
            if pipe.translator is not None and pipe.translator.can_translate:
                print("[Translate] Target=off — unloading SeamlessM4T")
                pipe.translator.unload()
                window.models_page.set_translator_active(None)
            window.models_page.set_translator_status("hidden")
            return

        from thundertalk.core.models import is_downloaded, get_model_path
        if not is_downloaded("seamless-m4t-v2-large"):
            print("[Translate] Target set but model not downloaded")
            window.models_page.set_translator_status("missing")
            return

        translator = pipe.get_translator()
        if translator.is_loaded:
            window.models_page.set_translator_status("ready")
            return
        if pipe._translator_loading:
            window.models_page.set_translator_status("loading")
            return

        model_path = get_model_path("seamless-m4t-v2-large")
        if not model_path:
            window.models_page.set_translator_status("missing")
            return

        translator.prepare(model_path)
        window.models_page.set_translator_status("ready", t("models.translator.on_demand"))

    QTimer.singleShot(1500, _maybe_load_translator)
    # The Translation Mode card on the Models page is the canonical control
    # for translation_target / translation_mode. Either signal triggers a
    # translation-readiness check (prepares downloaded weights for the next
    # worker request without holding the model in RAM).
    window.models_page.translation_target_changed.connect(
        lambda _code: _maybe_load_translator()
    )
    window.models_page.translation_mode_changed.connect(
        lambda _mode: _maybe_load_translator()
    )

    # User clicked the "Download" button on the translator-status row
    # (only visible when target ≠ off and model is missing on disk).
    def _on_download_translator_requested() -> None:
        from thundertalk.core.models import BUILTIN_MODELS, is_downloaded
        if is_downloaded("seamless-m4t-v2-large"):
            # Already on disk — prepare it for the next request.
            _maybe_load_translator()
            return
        info = next(m for m in BUILTIN_MODELS if m.id == "seamless-m4t-v2-large")
        # Reuse the Models-page download path so we get progress + completion.
        window.models_page._on_download(info.id)
        window.models_page.set_translator_status(
            "loading", "Downloading translation model… this can take a while."
        )

    window.models_page.download_translator_requested.connect(
        _on_download_translator_requested
    )

    # When the SeamlessM4T download finishes, auto-load it into the
    # translator engine so the user doesn't need to know to click Activate.
    def _on_model_download_completed(model_id: str) -> None:
        if model_id == "seamless-m4t-v2-large":
            _maybe_load_translator()
            return
        from thundertalk.core.models import BUILTIN_MODELS
        info = next((m for m in BUILTIN_MODELS if m.id == model_id), None)
        if info is not None:
            window.show_toast(t("models.downloaded").format(name=info.name), "success")
        # First model on a fresh install: switch it on for the user instead of
        # leaving them to find the Activate button.
        if state.model_status in (st.MODEL_NONE, st.MODEL_ERROR):
            if model_id == settings.get("pending_model"):
                _tell_when_ready["id"] = model_id
        if state.model_status in (st.MODEL_NONE, st.MODEL_ERROR) or model_id == settings.get("pending_model"):
            window.models_page.activate_model(model_id)
        if model_id == settings.get("pending_model"):
            settings.set("pending_model", "")

    # The model from first-run setup finishes in the background, maybe long after the
    # window was closed: say so once it can really be used.
    _tell_when_ready = {"id": ""}

    def _on_first_model_ready() -> None:
        if state.model_status == st.MODEL_READY and _tell_when_ready["id"] == state.model_id:
            _tell_when_ready["id"] = ""
            if not window.isActiveWindow():
                from thundertalk.ui.keys import display_combo
                tray.showMessage("ThunderTalk", t("onb.model.ready_notice").format(key=display_combo(state.hotkey)))

    state.model_changed.connect(_on_first_model_ready)

    def _on_pending_cancelled(model_id: str) -> None:
        if model_id == settings.get("pending_model") and not window.models_page.quitting:
            settings.set("pending_model", "")

    window.models_page.download_cancelled.connect(_on_pending_cancelled)

    window.models_page.model_download_completed.connect(
        _on_model_download_completed
    )
    window.models_page.cloud_changed.connect(window.studio_page.speak_tab.reload_engines)
    window.models_page.download_failed.connect(
        lambda _mid, _msg: window.show_toast(t("toast.download_failed"), "error")
    )

    # --- Tray ----------------------------------------------------------
    def _show_settings_window() -> None:
        activate_app()
        window.show()
        window.raise_()
        window.activateWindow()

    tray.open_action.triggered.connect(_show_settings_window)
    from thundertalk.core.platform_utils import on_reopen
    # Opened again while it sits in the menu bar. Once the event loop runs: AppKit sets its own handler as it starts.
    QTimer.singleShot(0, lambda: setattr(app, "_reopen", on_reopen(_show_settings_window)))
    tray.toggle_requested.connect(pipe.toggle)
    tray.quit_action.triggered.connect(app.quit)
    tray.show()

    # Opened by the Mac at login with Silent launch on: the menu bar only, no window to close.
    from thundertalk import __version__ as _version
    from thundertalk.core import launch
    _autostart, _last_start = settings.get("launch_at_startup"), float(settings.get("last_start_at") or 0)
    settings.set("last_start_at", launch.now())

    from thundertalk.ui.mic_recovery import MicRecovery, reopen_after_exit, restarted_as
    _mic_restart = restarted_as(settings)

    def _first_show(marked: bool) -> None:
        login = launch.by_login(marked, launch.now(), launch.login_time(), _last_start, _autostart)
        quiet = _mic_restart == "quiet" or launch.stays_quiet(settings, login, _version)
        print(f"[Launch] login item: {marked}, at login: {login}, window: {not quiet}")
        if quiet:
            from thundertalk.core.platform_utils import set_accessory_app
            set_accessory_app()                      # no Dock icon either, as after closing the window

            def _icon_or_dock() -> None:
                from thundertalk.core.platform_utils import menu_bar_icon_visible, show_dock_icon
                if not window.isVisible() and (settings.get("close_action") == "dock" or not menu_bar_icon_visible()):
                    show_dock_icon()                 # the menu bar is settled by now; never leave both icons away
            QTimer.singleShot(8000, _icon_or_dock)
            return
        window.show()
        window.raise_()

    if _mic_restart == "quiet" or launch.stays_quiet(settings, True, _version):
        app._launched = launch.when_launched(_first_show)
    else:
        window.show()
        window.raise_()

    # First run → guided setup. Anyone who already has a model (i.e. every
    # existing user) is marked done silently so upgrades don't nag.
    # Setup left half way (macOS asks for a restart after a permission) is not
    # such a user, even though its model may already be active.
    if not settings.get("onboarding_done"):
        if settings.active_model_id and not settings.get("onboarding_step"):
            settings.set("onboarding_done", True)
        else:
            window.show_onboarding()       # resumes an unfinished download itself
    else:
        from thundertalk.core.models import find, is_downloaded
        pending = settings.get("pending_model")
        if pending and find(pending) is not None:
            if is_downloaded(pending):
                window.models_page.activate_model(pending)
                settings.set("pending_model", "")
            else:
                window.models_page.start_download(pending)

    # Track the last running version in settings (used previously
    # to show a post-update permission hint dialog; the dialog was
    # too intrusive on every minor update so it's now silent).
    # Marker persists in case a less-intrusive surface is added
    # later — e.g. a one-line banner on the About page.
    def _record_run_version() -> None:
        import thundertalk
        settings.set("last_run_version", thundertalk.__version__)

    QTimer.singleShot(1500, _record_run_version)

    # Reconcile macOS Login Item state with the stored toggle. The
    # toggle was a no-op in v1.1.9 and earlier, so users who flipped
    # it on saw nothing register; this catches them up on first launch
    # of a build that includes thundertalk/core/autostart.py.
    def _sync_autostart() -> None:
        from thundertalk.core import autostart
        autostart.sync_with_setting(bool(settings.get("launch_at_startup")))

    QTimer.singleShot(2000, _sync_autostart)

    # Quiet updates (ASMO's way): checked ~8 s after launch and every 4 h, downloaded and
    # verified in the background, then a small "Restart to Update" in the sidebar, the tray
    # and About. Not clicked? It installs as the app quits. Never during a dictation or job.
    import thundertalk
    from thundertalk.core import app_activity
    from thundertalk.ui.auto_update import AutoUpdater

    def dictation_or_studio() -> bool:
        return (state.recording != st.REC_IDLE or bool(getattr(pipe, "_recording", False))
                or bool(getattr(pipe, "dictation_active", False))
                or window.studio_page.busy())
    app_activity.register(dictation_or_studio)
    app_activity.register(voice_sample.recording)
    # A newer copy double-clicked from its disk image quits this one by itself, but not mid-sentence.
    from thundertalk.core.relocate import BusyLock
    busy_lock, busy_poll = BusyLock(), QTimer(app)
    busy_poll.timeout.connect(lambda: busy_lock.set(app_activity.busy()))
    busy_poll.start(1000)
    auto_update = AutoUpdater(thundertalk.__version__, parent=app)
    window.bind_updater(auto_update)
    tray.bind_updater(auto_update)
    app.aboutToQuit.connect(auto_update.install_on_quit)
    auto_update.start()

    # A microphone CoreAudio never gave back: tell the user and restart when nothing is lost by it.
    def _say_mic(what: str) -> None:
        from thundertalk.ui.keys import display_combo
        overlay.show_error(t(f"overlay.mic_stuck.{what}").format(key=display_combo(state.hotkey)), 6000)

    def _reopen(path) -> None:
        if not auto_update.restart_instead():       # a downloaded update swaps and reopens the app itself
            reopen_after_exit(path)

    mic_recovery = MicRecovery(settings, say=_say_mic, window_open=window.isVisible, quit_app=app.quit,
                               log=audio_diagnostic, reopen=_reopen, parent=app)
    mic_recovery.start()
    if _mic_restart:
        _back = {"ticks": 0}

        def _say_back() -> None:                    # once the model is ready, the promise holds
            _back["ticks"] += 1
            if pipe.asr.is_loaded and not pipe.dictation_active:
                overlay.show_result(t("overlay.mic_stuck.back"))
            elif _back["ticks"] < 60:
                QTimer.singleShot(1000, _say_back)
        QTimer.singleShot(1000, _say_back)

    app.aboutToQuit.connect(hotkey.stop)

    # --- Takes a previous run never finished (quit, update, crash, kill
    # mid-dictation): recognise what is left and put them in History.
    from thundertalk.core.take_journal import MIN_RECOVER_S, interrupted_takes
    _orphans = interrupted_takes()
    _recover_wait = {"ticks": 0}

    def _recover_interrupted() -> None:
        engine_ready = pipe.asr.is_loaded and not pipe.asr.is_cloud
        _recover_wait["ticks"] += 1
        if not engine_ready and _recover_wait["ticks"] < 60:      # up to 2 min for the model
            QTimer.singleShot(2000, _recover_interrupted)
            return

        def _decode(x):
            from thundertalk.core.dictation import recover_final
            if settings.get("my_voice_only") and not pipe.asr.labels_speakers:
                prof = my_voice.load_profile()
                if my_voice.ready(prof):
                    x = my_voice.VoiceTracker(prof).filter(x)
            with DICTATION_GPU:
                return recover_final(pipe.asr, x, "").text

        worker = RecoverWorker(_orphans, _decode if engine_ready else None)

        def _done(results) -> None:
            kept = 0
            for tk, text, how in results:
                if not text and (len(tk.samples) < MIN_RECOVER_S * 16000 or not heard_voice(pipe.asr, tk.samples)):
                    tk.discard()
                    continue
                rec = {"samples": tk.samples, "preview": tk.preview, "preview_stats": {},
                       "model": tk.model or "unknown", "language": tk.language,
                       "hotwords": list(settings.hotwords), "keep": True}
                _save_recent_recording(rec, text, text, True, recognition_source="interrupted", force=True)
                history.add(text=text, duration_secs=len(tk.samples) / 16000, inference_ms=0,
                            model=tk.model or "unknown", recognition_source="interrupted",
                            recording_path=rec.get("recording_path", ""), timestamp=tk.started or None)
                tk.discard()
                kept += 1
                print(f"[Journal] recovered an interrupted take ({len(tk.samples) / 16000:.1f}s, {how})")
            if kept:
                window.home_page.refresh()
                window.show_toast(t("toast.take_recovered").format(n=kept), "success", 6000)

        worker.done.connect(_done)
        _track_worker(worker)
        worker.start()

    if _orphans:
        QTimer.singleShot(1500, _recover_interrupted)

    # SIGTERM (a script, an installer, `kill`) quits through Qt like the menu
    # does, so the take in flight is journalled and the speakers restored.
    import signal as _signal
    _signal.signal(_signal.SIGTERM, lambda *_: QTimer.singleShot(0, app.quit))
    _sig_tick = QTimer()                 # lets Python run its signal handlers inside Qt's loop
    _sig_tick.timeout.connect(lambda: None)
    _sig_tick.start(500)

    from thundertalk.core import updater as _updater
    QTimer.singleShot(0, _updater.mark_started)          # an update that got this far stays
    _taken_back = _updater.rolled_back_version()
    if _taken_back:
        QTimer.singleShot(2500, lambda: window.show_toast(
            t("toast.update_rolled_back").format(version=_taken_back), "info", 9000))

    health.watch(app)
    code = app.exec()
    _leave(code)
