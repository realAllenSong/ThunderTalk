"""Read a short text aloud and ThunderTalk knows your voice: used by setup and Settings."""
from __future__ import annotations

import threading
import time
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from thundertalk.core import voice_sample
from thundertalk.core.audio import AudioRecorder
from thundertalk.core.i18n import t
from thundertalk.core.system_audio import (
    mute_system_audio,
    recording_volume,
    stop_recording_and_restore,
)
from thundertalk.ui import theme
from thundertalk.ui.styled_dialog import paint_panel
from thundertalk.ui.widgets import ThinProgress, Waveform

IDLE, STARTING, RECORDING, CHECKING, DONE, FAILED = "idle", "starting", "recording", "checking", "done", "failed"
PAUSE_S = 3.0
_live: list["VoiceSample"] = []            # at most one records at a time


def recording() -> bool:
    """A sample is being recorded or checked (an update or installer waits for it)."""
    return any(w.phase in (STARTING, RECORDING, CHECKING) for w in _live)


def interrupt() -> None:
    """A dictation starts: it needs the microphone, and it always goes first."""
    for w in list(_live):
        w.cancel("interrupted")


class VoiceSample(QWidget):
    ready = Signal()                        # a voiceprint was saved
    changed = Signal()                      # the phase changed
    resized = Signal()                      # a longer line may need more room
    _muted = Signal(object)
    _result = Signal(int, object)

    def __init__(self, settings, busy=lambda: False) -> None:
        super().__init__()
        self._settings, self._busy = settings, busy
        self.phase, self._why = IDLE, ""
        self._rec: Optional[AudioRecorder] = None
        self._session = None
        self._audio = None                  # kept only until it is checked (a failed download can be retried)
        self._job = 0
        self._t0 = self._grew = 0.0         # when it started, when speech was last added
        self._got = 0.0

        ly = QVBoxLayout(self)
        ly.setContentsMargins(0, 0, 0, 0)
        ly.setSpacing(10)
        self._text = QLabel()
        self._text.setWordWrap(True)
        self._text.setTextFormat(Qt.TextFormat.RichText)
        self._text.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        self._text.setStyleSheet(
            f"background: transparent; border: none; color: {theme.TEXT_PRIMARY}; font-size: 16px;")
        page = QFrame()                     # the padding is the frame's: a label with its own cuts the last line
        page.setObjectName("sampleText")
        page.setStyleSheet(f"#sampleText {{ background: {theme.BG_CARD}; border: 1px solid {theme.BORDER_DEFAULT};"
                           " border-radius: 10px; }")
        inner = QVBoxLayout(page)
        inner.setContentsMargins(17, 14, 17, 16)
        inner.addWidget(self._text)
        ly.addWidget(page)
        self._wave = Waveform(56, 28)
        ly.addWidget(self._wave)
        self._bar = ThinProgress()
        keep = self._bar.sizePolicy()       # its place is kept while hidden: nothing moves when recording starts
        keep.setRetainSizeWhenHidden(True)
        self._bar.setSizePolicy(keep)
        ly.addWidget(self._bar)
        row = QHBoxLayout()
        row.setSpacing(12)
        self._btn = theme.make_button("", "primary", 36, font_px=13)
        self._btn.clicked.connect(self._on_button)
        row.addWidget(self._btn)
        self._status = QLabel()
        self._status.setWordWrap(True)
        row.addWidget(self._status, stretch=1)
        ly.addLayout(row)

        self._timer = QTimer(self)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._tick)
        self._muted.connect(self._open_mic, Qt.ConnectionType.QueuedConnection)
        self._result.connect(self._on_result, Qt.ConnectionType.QueuedConnection)
        _live.append(self)
        self.destroyed.connect(lambda *_: _live.remove(self) if self in _live else None)
        self.retranslate()

    # ── the button ──
    def _on_button(self) -> None:
        if self.phase == RECORDING:
            self._finish()
        elif self.phase == STARTING:
            self.cancel()
        elif self.phase == FAILED and self._why == "download" and self._audio is not None:
            self._check()                   # the recording is fine, only the download was not
        elif self.phase != CHECKING:
            self.start()

    def start(self) -> None:
        if recording():
            return
        if self._busy():
            self._fail("busy")
            return
        self._audio, self._why = None, ""
        self._set(STARTING)
        threading.Thread(target=_fetch_models, daemon=True, name="voice-sample-models").start()   # while they read
        volume = recording_volume(self._settings)
        if volume == 100:
            self._open_mic(None)
            return
        try:                                # music from the speakers is not their voice
            session = mute_system_audio(volume)
        except Exception as exc:            # noqa: BLE001 - a courtesy, never a reason not to record
            print(f"[VoiceSample] speaker mute failed: {exc}")
            self._open_mic(None)
            return
        self._session = session
        session.ready.add_done_callback(lambda _f: self._muted.emit(session))

    def _open_mic(self, session) -> None:
        if self.phase != STARTING or session is not self._session:
            return
        mic = self._settings.get("microphone") or "auto"
        try:
            if session is not None:
                try:
                    session.ready.result()
                    session.microphone_transition("open")
                except Exception as exc:     # noqa: BLE001 - recording matters more than muting
                    print(f"[VoiceSample] mute not confirmed: {type(exc).__name__}")
            self._rec = AudioRecorder(sample_rate=16000)
            self._rec.start(None if mic == "auto" else mic)
            ok = self._rec.is_recording
        except Exception as exc:            # noqa: BLE001 - no device, no permission
            print(f"[VoiceSample] microphone failed: {type(exc).__name__}")
            ok = False
        if not ok:
            self._release()
            self._fail("mic")
            return
        if session is not None:
            # Recheck the output after opening a headset microphone. Otherwise
            # the controller treats later user changes as part of the transition.
            try:
                session.synchronize()  # queued on the audio worker, never wait on the UI thread
            except Exception as exc:
                print(f"[VoiceSample] playback check unavailable: {type(exc).__name__}")
        self._t0 = self._grew = time.monotonic()
        self._got = 0.0
        self._wave.set_idle(False)
        self._set(RECORDING)
        self._timer.start()

    def _tick(self) -> None:
        if self._rec is None:
            return
        self._wave.push(min(1.0, self._rec.current_rms * 14))
        got = voice_sample.voiced_seconds(self._rec.snapshot())
        self._bar.set_value(100 * got / voice_sample.TARGET_S)
        now = time.monotonic()
        if got > self._got:
            self._got, self._grew = got, now
        # a fast reader reaches the end before there is enough: say so instead of waiting in silence
        self._say(t("vs.more" if got > 5 and now - self._grew > PAUSE_S else "vs.recording"))
        if got >= voice_sample.TARGET_S or time.monotonic() - self._t0 >= voice_sample.MAX_S:
            self._finish()

    def _release(self):
        self._timer.stop()
        self._wave.set_idle(True)
        rec, self._rec = self._rec, None
        session, self._session = self._session, None
        try:
            return stop_recording_and_restore(rec, session)
        except Exception as exc:            # noqa: BLE001
            print(f"[VoiceSample] stop failed: {type(exc).__name__}")
            return None

    def _finish(self) -> None:
        self._audio = self._release()
        self._check()

    def _check(self) -> None:
        self._set(CHECKING)
        self._job += 1
        job, audio = self._job, self._audio

        def run() -> None:
            try:
                got = voice_sample.check(audio) if _fetch_models() else voice_sample.Sample("download")
            except Exception as exc:        # noqa: BLE001
                print(f"[VoiceSample] check failed: {type(exc).__name__}: {exc}")
                got = voice_sample.Sample("failed")
            self._result.emit(job, got)
        threading.Thread(target=run, daemon=True, name="voice-sample-check").start()

    def _on_result(self, job: int, got) -> None:
        if job != self._job or self.phase != CHECKING:
            return
        if got.profile is None:
            if got.problem != "download":
                self._audio = None
            self._fail(got.problem)
            return
        from thundertalk.core import my_voice
        self._audio = None
        voice_sample.adopt(got.profile, my_voice.load_profile())
        self._settings.set("my_voice_only", True)
        self._set(DONE)
        self.ready.emit()

    def cancel(self, why: str = "") -> None:
        """Stop and forget: leaving the page, closing the window, a dictation starting."""
        if self.phase not in (STARTING, RECORDING, CHECKING):
            return
        self._job += 1
        self._release()
        self._audio = None
        self._why = why
        self._set(FAILED if why else IDLE)

    def _fail(self, why: str) -> None:
        self._why = why
        self._set(FAILED)

    def _set(self, phase: str) -> None:
        self.phase = phase
        self.retranslate()
        self.changed.emit()

    # ── what it says ──
    def _say(self, text: str) -> None:
        if text != self._status.text():
            self._status.setText(text)
            self.resized.emit()

    def retranslate(self) -> None:
        p = self.phase
        self._text.setText(f'<p style="line-height:26px; margin:0">{t("vs.text")}</p>')
        self._btn.setText(t({RECORDING: "vs.stop", STARTING: "vs.stop", DONE: "vs.again", FAILED: "vs.retry",
                             CHECKING: "vs.checking.btn"}.get(p, "vs.start")))
        theme.restyle_button(self._btn, "secondary" if p in (RECORDING, STARTING, DONE) else "primary", 36, 13)
        self._btn.setEnabled(p != CHECKING)
        self._bar.setVisible(p in (RECORDING, CHECKING))
        if p == CHECKING:
            self._bar.set_indeterminate(True)
        elif p != RECORDING:
            self._bar.set_value(0)
        text = t(f"vs.err.{self._why}") if p == FAILED else t(f"vs.{p}")
        color = theme.SUCCESS if p == DONE else theme.WARNING if p == FAILED else theme.TEXT_MUTED
        self._status.setStyleSheet(f"color: {color}; font-size: 13px; background: transparent;")
        self._say(("✓ " if p == DONE else "") + text)


def _fetch_models() -> bool:
    """The two small models that tell voices apart (33 MB, once). The second one only improves
    people talking at the same time, so doing without it is not a failure."""
    from thundertalk.core import speaker_check, voice_extract
    ok = speaker_check.available() or bool(speaker_check.ensure())
    if ok and voice_extract.missing():
        voice_extract.ensure()
    return ok


class VoiceSampleDialog(QDialog):
    """The same thing on its own, opened from Settings."""

    def __init__(self, parent: Optional[QWidget], settings, busy=lambda: False) -> None:
        super().__init__(parent)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setModal(True)
        self.setFixedWidth(560)
        ly = QVBoxLayout(self)
        ly.setContentsMargins(40, 34, 40, 40)
        ly.setSpacing(12)
        title = QLabel(t("vs.title"))
        title.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; background: transparent;")
        title.setFont(theme.font_display(24))
        ly.addWidget(title)
        sub = QLabel(t("vs.sub"))
        sub.setWordWrap(True)
        sub.setStyleSheet(f"color: {theme.TEXT_SECONDARY}; font-size: 13px; background: transparent;")
        ly.addWidget(sub)
        self.sample = VoiceSample(settings, busy)
        ly.addWidget(self.sample)
        self._close = theme.make_button(t("vs.close"), "ghost", 32, font_px=12)
        self._close.clicked.connect(self.accept)
        ly.addStretch(1)
        ly.addWidget(self._close, alignment=Qt.AlignmentFlag.AlignRight)
        self.sample.changed.connect(
            lambda: self._close.setText(t("vs.finish" if self.sample.phase == DONE else "vs.close")))

        self.sample.changed.connect(self._fit)
        self.sample.resized.connect(self._fit)
        self._fit()

    def _fit(self) -> None:
        """Grow with the text. It was measured once, when opened, and the text to read lost its last
        line as soon as recording added the progress bar."""
        ly = self.layout()
        ly.invalidate()
        ly.activate()
        need = ly.totalHeightForWidth(560)
        if need > self.height() or not self.isVisible():
            self.resize(560, need)

    def paintEvent(self, ev) -> None:
        paint_panel(self)

    def done(self, r: int) -> None:
        self.sample.cancel()
        super().done(r)
