"""Microphone recording — only holds the device while actively recording.

All PortAudio interactions are routed through ``AudioExecutor`` so a
hung CoreAudio HAL can never freeze the GUI thread.

Anti-pop measures:
  - Discards first 5 chunks (~50 ms) to skip device-activation transients.
  - Applies short linear fade-in/fade-out (10 ms) on returned samples.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import threading
import time
import wave
from typing import Optional

import numpy as np
import sounddevice as sd

from thundertalk.core.audio_diagnostics import audio_diagnostic
from thundertalk.core.audio_executor import AudioCallTimeout, get_executor

SAMPLE_RATE = 16_000
CHANNELS = 1

_FADE_SAMPLES = int(SAMPLE_RATE * 0.010)  # 10ms fade
_DIGITAL_SILENCE = 1e-7                    # below one 24-bit step: the device hears nothing
_SKIP_CHUNKS = 5                           # discard first N callback chunks (~50ms)

# Watchdog budgets (seconds). Generous enough that healthy CoreAudio
# completes in well under each, tight enough that the GUI never feels
# hung. Dictation waits off the GUI thread.
#
# _OPEN_TIMEOUT_S covers the worst-case start path:
# Pa_Terminate + Pa_Initialize (~100-300ms typical) + InputStream open
# (~50-200ms). 5.0s leaves headroom for slow USB / Bluetooth handshake.
_OPEN_TIMEOUT_S = 5.0
_CLOSE_TIMEOUT_S = 2.0
_QUERY_TIMEOUT_S = 2.0
_REINIT_TIMEOUT_S = 4.0


def visualizer_running() -> bool:
    """Check only on a slow open. No process list or names in logs."""
    if sys.platform != "darwin":
        return False
    try:
        return subprocess.run(
            ["/usr/bin/pgrep", "-f", r"^.*/Contents/Resources/native/system-audio-spectrum( |$)"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=0.25,
        ).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _wake_playback(finished: threading.Event) -> None:
    """An idle system playback tap can block AudioDeviceStart, even for input.

    A separate, bounded CoreAudio client starts the output clock without
    touching volume, route, or PortAudio (whose worker is waiting in start).
    Only silence goes to the temporary file, never microphone samples.
    """
    if finished.is_set() or not visualizer_running() or finished.is_set():
        return
    try:
        with tempfile.TemporaryFile() as silent:
            with wave.open(silent, "wb") as wav:
                wav.setparams((2, 2, 44100, 0, "NONE", ""))
                wav.writeframes(bytes(4 * 11025))
            silent.seek(0)
            if finished.is_set():
                return
            audio_diagnostic("mic_playback_wake")
            result = subprocess.run(["/usr/bin/afplay", f"/dev/fd/{silent.fileno()}"],
                                    pass_fds=(silent.fileno(),), timeout=2,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            audio_diagnostic("mic_playback_wake_done", code=result.returncode)
    except (OSError, subprocess.SubprocessError, wave.Error) as exc:
        audio_diagnostic("mic_playback_wake_failed", error=type(exc).__name__)


def _query_input_device_names() -> list[str]:
    """MUST run on the executor thread."""
    return [
        d["name"]
        for d in sd.query_devices()
        if d["max_input_channels"] > 0
    ]


def _lookup_device_idx(name: str) -> Optional[int]:
    """Search the cached PortAudio device list for an input device by exact
    name match. MUST run on the executor thread. Returns None if not found."""
    for i, d in enumerate(sd.query_devices()):
        if d["name"] == name and d["max_input_channels"] > 0:
            return i
    return None


def _resolve_device_idx(name: Optional[str]) -> Optional[int]:
    """Resolve a saved device name to a PortAudio index.

    MUST run on the executor thread. Returns None for system default.

    On a cache miss with a non-empty name, runs a single Pa_Terminate +
    Pa_Initialize cycle and retries — this catches the very common case
    where the saved device (USB mic, Bluetooth headset) wasn't yet
    registered with CoreAudio when the app first imported sounddevice
    (e.g. login-launch racing against Bluetooth pairing). Without the
    retry, every subsequent recording would silently use the system
    default mic and the user has no way to recover short of toggling
    the input device by hand.
    """
    if not name:
        return None
    idx = _lookup_device_idx(name)
    if idx is not None:
        return idx
    print(f"[Audio] Device '{name}' not in PortAudio cache; refreshing...")
    _full_reinit()
    idx = _lookup_device_idx(name)
    if idx is not None:
        print(f"[Audio] Device '{name}' found after refresh (idx={idx})")
        return idx
    print(
        f"[Audio] Device '{name}' STILL not found after refresh — "
        "falling back to system default. The device may be in an "
        "output-only Bluetooth profile (A2DP) with no microphone, or "
        "the OS hasn't enumerated it yet."
    )
    return None


def _auto_device_name() -> Optional[str]:
    """MUST run on the executor thread. Auto = macOS default input, except a
    MacBook's built-in mic while the lid is closed (it records pure zeros):
    then the best other real microphone. None = keep the system default."""
    try:
        from thundertalk.core.input_devices import auto_choice
        choice = auto_choice(_query_input_device_names())
    except Exception as exc:
        print(f"[Audio] auto device check failed: {type(exc).__name__}")
        return None
    if choice.name:
        print(f"[Audio] Auto: lid closed, '{choice.default}' is off; using '{choice.name}'")
    return choice.name


def _full_reinit() -> None:
    """MUST run on the executor thread. Catches hot-plugged hardware."""
    sd._terminate()
    sd._initialize()


def _close_stream(stream) -> None:
    """MUST run on the executor thread."""
    try:
        stream.stop()
    finally:
        stream.close()


class AudioRecorder:
    def __init__(self, sample_rate: int = SAMPLE_RATE) -> None:
        self._sr = int(sample_rate)          # dictation uses 16 kHz; voice cloning records at 24 kHz
        self._fade = int(self._sr * 0.010)
        self._lock = threading.RLock()
        self._stream: Optional[sd.InputStream] = None
        self._chunks: list[np.ndarray] = []
        self._recording = False
        self._skip_counter = 0
        self._current_rms: float = 0.0
        self._exec = get_executor()
        self._heard = False                  # any sample above digital silence this take
        self._captured = 0                   # samples captured this take
        self.device_name: Optional[str] = None   # what the stream actually opened
        self.lid_closed_builtin = False      # that device is a MacBook mic with the lid shut
        self._generation = 0                 # bumps whenever the captured audio is replaced

    @staticmethod
    def list_devices() -> list[str]:
        """Return current input device names. Uses PortAudio's cached list
        from the most recent ``Pa_Initialize``; call ``refresh_devices()``
        first if you need to pick up freshly-plugged hardware."""
        try:
            return get_executor().call(
                _query_input_device_names, timeout=_QUERY_TIMEOUT_S
            )
        except AudioCallTimeout:
            print("[Audio] list_devices timed out — CoreAudio HAL wedged")
            return []

    @staticmethod
    def refresh_devices() -> list[str]:
        """Force PortAudio to re-scan hardware (Pa_Terminate + Pa_Initialize),
        then return the new input device list. Heavy operation — only call
        in response to explicit user intent (e.g. a Refresh button)."""
        ex = get_executor()
        try:
            ex.call(_full_reinit, timeout=_REINIT_TIMEOUT_S)
        except AudioCallTimeout:
            print("[Audio] refresh_devices: re-init timed out — CoreAudio wedged")
            return []
        try:
            return ex.call(_query_input_device_names, timeout=_QUERY_TIMEOUT_S)
        except AudioCallTimeout:
            return []

    def start(self, device: Optional[str] = None, *, timeout: Optional[float] = None) -> None:
        with self._lock:
            self.stop()
            self._chunks.clear()
            self._skip_counter = 0
            self._heard = False
            self._captured = 0
            self.device_name = None
            self.lid_closed_builtin = False
            self._generation += 1
            self._recording = True
            token = self._stream_token = object()

            finished = threading.Event()
            phase = "queue"
            started = time.monotonic()

            def _open() -> sd.InputStream:
                nonlocal phase
                phase = "resolve"
                dev_idx = _resolve_device_idx(device or _auto_device_name())
                phase = "create"

                def capture(*args):
                    # A late stream may still be closing when the user tries again.
                    if token is self._stream_token:
                        self._audio_cb(*args)

                stream = sd.InputStream(
                    samplerate=self._sr,
                    channels=CHANNELS,
                    dtype="float32",
                    device=dev_idx,
                    callback=capture,
                )
                wake = None
                try:
                    phase = "start"
                    if sys.platform == "darwin":
                        wake = threading.Timer(0.25, _wake_playback, args=(finished,))
                        wake.daemon = True
                        try:
                            wake.start()
                        except RuntimeError:
                            pass  # resource pressure must not cost a working microphone
                    stream.start()
                    phase = "started"
                except Exception:
                    stream.close()
                    raise
                finally:
                    finished.set()
                    if wake is not None:
                        wake.cancel()
                return stream

            try:
                # Opened after we gave up: close it, or the microphone stays on with nobody listening.
                self._stream = self._exec.call(_open, timeout=_OPEN_TIMEOUT_S if timeout is None else timeout,
                                               late=_close_stream, mic_open=True)
            except AudioCallTimeout:
                audio_diagnostic("mic_open_timeout", phase=phase, ms=round((time.monotonic() - started) * 1000))
                print("[Audio] start: open stream timed out")
                self._stream = None
                self._recording = False
                return
            except Exception as exc:
                print(f"[Audio] start: stream open failed: {exc}")
                self._stream = None
                self._recording = False
                raise
            finally:
                finished.set()

            try:
                actual = self._exec.call(
                    lambda: sd.query_devices(self._stream.device),
                    timeout=_QUERY_TIMEOUT_S,
                )
                self.device_name = actual["name"]
                try:
                    from thundertalk.core import input_devices
                    self.lid_closed_builtin = self._exec.call(
                        lambda: input_devices.is_built_in(actual["name"]) and input_devices.lid_closed(),
                        timeout=_QUERY_TIMEOUT_S)
                except Exception:
                    self.lid_closed_builtin = False
                print(
                    f"[Audio] Recording on: {actual['name']}  "
                    f"sr={actual['default_samplerate']}  "
                    f"channels={actual['max_input_channels']}"
                )
            except AudioCallTimeout:
                pass  # Logging is best-effort; not worth failing the start.

    def stop(self) -> Optional[np.ndarray]:
        with self._lock:
            self._recording = False
            stream = self._stream
            self._stream = None

            if stream is not None:
                try:
                    self._exec.call(lambda: _close_stream(stream), timeout=_CLOSE_TIMEOUT_S, must_run=True)
                except AudioCallTimeout:
                    print(
                        f"[Audio] stop: close timed out after "
                        f"{_CLOSE_TIMEOUT_S:.1f}s — abandoning stream "
                        "to avoid GUI deadlock."
                    )

            if not self._chunks:
                return None
            samples = np.concatenate(self._chunks)
            self._chunks.clear()

            peak = float(np.max(np.abs(samples)))
            rms = float(np.sqrt(np.mean(samples ** 2)))
            print(
                f"[Audio] Recorded {len(samples)} samples "
                f"({len(samples)/self._sr:.1f}s)  "
                f"peak={peak:.4f}  rms={rms:.4f}"
            )

            if len(samples) < self._fade * 2:
                return samples

            fade_in = np.linspace(0.0, 1.0, self._fade, dtype=np.float32)
            samples[:self._fade] *= fade_in

            fade_out = np.linspace(1.0, 0.0, self._fade, dtype=np.float32)
            samples[-self._fade:] *= fade_out

            return samples

    def discard_pending(self) -> None:
        """Drop microphone startup samples until output silence is verified."""
        # Atomic list replacement keeps the PortAudio callback lock-free.
        self._chunks = []
        self._generation += 1
        self._current_rms = 0.0

    def snapshot(self) -> Optional[np.ndarray]:
        """Copy of the audio captured so far, without stopping (live preview).

        Lock-free on purpose: stop() holds the lock while it waits on the
        audio thread, and a preview must never stall behind that. Copying the
        list is atomic under the GIL and the callback only appends to it."""
        chunks = list(self._chunks)
        if not chunks:
            return None
        return np.concatenate(chunks)

    def chunks(self) -> tuple[int, list]:
        """(generation, captured chunks) for the take journal. Lock-free like
        snapshot(): the list object only grows until it is replaced, and a
        replacement bumps the generation."""
        gen = self._generation
        return gen, list(self._chunks)

    @property
    def silent_seconds(self) -> float:
        """Seconds captured so far in which the device gave nothing but digital
        silence (exact zeros, below one 24-bit step). A real mic in a silent
        room still has a noise floor far above this; a closed-lid MacBook mic,
        a muted interface or a dead device does not. 0 once anything is heard."""
        return 0.0 if self._heard else self._captured / self._sr

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def current_rms(self) -> float:
        return self._current_rms

    def _audio_cb(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        if self._recording:
            if self._skip_counter < _SKIP_CHUNKS:
                self._skip_counter += 1
                return
            chunk = indata[:, 0].copy()
            self._chunks.append(chunk)
            self._captured += len(chunk)
            if not self._heard and float(np.max(np.abs(chunk))) > _DIGITAL_SILENCE:
                self._heard = True
            self._current_rms = float(np.sqrt(np.mean(chunk ** 2)))
