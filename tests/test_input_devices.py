"""Auto mic choice with a closed MacBook lid, and spotting a deaf microphone."""
import numpy as np
import pytest

from thundertalk.core import input_devices as idev
from thundertalk.core.input_devices import InputDevice, auto_choice, _fourcc


def dev(name, tran, default=False):
    return InputDevice(name, _fourcc(tran), default)


BUILTIN = dev("MacBook Pro Microphone", "bltn", default=True)
BOSE = dev("Bose Mini II SE SoundLink", "blue")
USB = dev("CyberTrack H7", "usb ")
TEAMS = dev("Microsoft Teams Audio", "virt")
PHONE = dev("My iPhone Microphone", "ccwl")


def test_lid_open_keeps_system_default():
    c = auto_choice(devices=[BOSE, USB, BUILTIN], closed=False)
    assert c.name is None and c.default == "MacBook Pro Microphone"


def test_lid_closed_prefers_wired_over_bluetooth_and_skips_virtual():
    c = auto_choice(devices=[TEAMS, PHONE, BOSE, BUILTIN, USB], closed=True)
    assert c.name == "CyberTrack H7" and c.reason == "lid_closed"


def test_lid_closed_falls_back_to_bluetooth():
    assert auto_choice(devices=[TEAMS, BOSE, BUILTIN], closed=True).name == BOSE.name


def test_lid_closed_only_uses_devices_portaudio_can_open():
    c = auto_choice(["MacBook Pro Microphone", BOSE.name], devices=[USB, BOSE, BUILTIN], closed=True)
    assert c.name == BOSE.name


def test_lid_closed_with_no_other_mic_keeps_default():
    c = auto_choice(devices=[TEAMS, PHONE, BUILTIN], closed=True)
    assert c.name is None and c.reason == "lid_closed"


def test_external_default_is_never_overridden():
    usb_default = dev("CyberTrack H7", "usb ", default=True)
    assert auto_choice(devices=[dev("MacBook Pro Microphone", "bltn"), usb_default],
                       closed=True).name is None


def test_coreaudio_failure_means_no_opinion(monkeypatch):
    monkeypatch.setattr(idev, "list_inputs", lambda: [])
    assert auto_choice(["x"]).name is None


def _recorder():
    from thundertalk.core.audio import AudioRecorder
    rec = AudioRecorder.__new__(AudioRecorder)
    rec._sr = 16000
    rec._chunks, rec._recording, rec._skip_counter = [], True, 99
    rec._current_rms, rec._heard, rec._captured = 0.0, False, 0
    return rec


def _feed(rec, chunk, n):
    for _ in range(n):
        rec._audio_cb(chunk.reshape(-1, 1), len(chunk), None, None)


def test_pure_zeros_count_as_a_deaf_mic():
    rec = _recorder()
    _feed(rec, np.zeros(160, np.float32), 100)            # 1 s of exact zeros
    assert rec.silent_seconds == pytest.approx(1.0)


def test_quiet_room_noise_is_not_deaf():
    rec = _recorder()
    noise = (np.random.default_rng(0).standard_normal(160) * 3e-5).astype(np.float32)
    _feed(rec, np.zeros(160, np.float32), 50)
    _feed(rec, noise, 1)
    _feed(rec, np.zeros(160, np.float32), 50)
    assert rec.silent_seconds == 0.0


@pytest.mark.skipif(not idev.list_inputs(), reason="needs CoreAudio input devices")
def test_real_coreaudio_listing_has_one_default():
    assert sum(d.is_default for d in idev.list_inputs()) <= 1
    assert isinstance(idev.lid_closed(), bool)


@pytest.mark.parametrize("present,finished,fail", [(False,False,False),(True,True,False),
                                                    (True,False,False),(True,False,True)])
def test_only_slow_visualizer_opens_try_silence(monkeypatch, present, finished, fail):
    import os
    import subprocess
    import threading
    import wave
    from thundertalk.core import audio
    calls = []
    monkeypatch.setattr(audio, "visualizer_running", lambda: present)
    done = threading.Event()
    if finished:
        done.set()

    def play(cmd, *, pass_fds, timeout, **kw):
        assert cmd == ["/usr/bin/afplay", f"/dev/fd/{pass_fds[0]}"]
        assert timeout <= 2
        with os.fdopen(os.dup(pass_fds[0]), "rb") as f, wave.open(f) as w:
            assert w.getnframes() == 11025 and not any(w.readframes(11025))
        calls.append(cmd)
        if fail:
            raise subprocess.TimeoutExpired(cmd, timeout)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(audio.subprocess, "run", play)
    audio._wake_playback(done)
    assert len(calls) == int(present and not finished)


def test_blocked_device_start_wakes_once_and_never_leaks_into_next_take(monkeypatch):
    import threading
    from thundertalk.core import audio
    from thundertalk.core.audio_executor import AudioExecutor

    ex = AudioExecutor()
    callbacks, wakes = [], []
    wake = threading.Event()

    class Stream:
        device = 1

        def __init__(self, **kwargs):
            callbacks.append(kwargs["callback"])

        def start(self):
            if len(callbacks) == 1:
                assert wake.wait(2)

        def stop(self):
            pass

        def close(self):
            pass

    def silent_wake(finished):
        assert not finished.is_set()
        wakes.append(True)
        wake.set()

    monkeypatch.setattr(audio, "get_executor", lambda: ex)
    monkeypatch.setattr(audio, "_wake_playback", silent_wake)
    monkeypatch.setattr(audio, "_auto_device_name", lambda: None)
    monkeypatch.setattr(audio.sys, "platform", "darwin")
    monkeypatch.setattr(audio.sd, "InputStream", Stream)
    monkeypatch.setattr(audio.sd, "query_devices", lambda *a: dict(name="test", default_samplerate=16000,
                                                                 max_input_channels=1))
    monkeypatch.setattr(idev, "is_built_in", lambda name: False)
    rec = audio.AudioRecorder()
    try:
        rec.start()
        assert rec.is_recording and wakes == [True]
        rec.stop()
        wake.clear()
        rec.start()
        assert not wake.wait(.35)
        data = np.ones((160, 1), np.float32)
        for _ in range(10):
            callbacks[0](data, 160, None, None)
        assert rec.snapshot() is None
        for _ in range(10):
            callbacks[1](data, 160, None, None)
        assert rec.snapshot() is not None
    finally:
        rec.stop()
        ex.shutdown()
