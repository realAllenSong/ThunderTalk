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
