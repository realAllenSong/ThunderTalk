"""Exercise the platform bindings without changing the machine's playback level."""
import sys
import threading
from types import SimpleNamespace

import pytest

from thundertalk.core import system_audio as audio


@pytest.fixture
def worker(monkeypatch, tmp_path):
    monkeypatch.setattr(audio, "_system_audio_executor", None)
    monkeypatch.setattr(audio, "_journal_path", lambda: tmp_path / "audio.json")
    yield
    audio.shutdown_system_audio()
    assert not (tmp_path / "audio.json").exists()


def test_pulse_scales_each_sink_channel_and_preserves_manual_changes(worker, monkeypatch):
    sinks = {"a": [0.75, 0.25], "b": [0.5, 0.5]}
    selected = SimpleNamespace(default_sink_name="a")

    class Pulse:
        connected = False

        def connect(self, **kwargs):
            self.connected = True

        def server_info(self):
            return selected

        def get_sink_by_name(self, uid):
            if uid not in sinks:
                raise OSError
            return SimpleNamespace(name=uid, mute=False, volume=SimpleNamespace(values=sinks[uid].copy()))

        def volume_set(self, sink, volume):
            sinks[sink.name] = volume.values.copy()

        def close(self):
            self.connected = False

    client = Pulse()
    monkeypatch.setitem(sys.modules, "pulsectl", SimpleNamespace(Pulse=lambda *a, **k: client, PulseError=OSError))
    monkeypatch.setattr(audio, "_SYSTEM", "Linux")
    session = audio.mute_system_audio(20)
    session.ready.result(timeout=3)
    assert sinks["a"] == pytest.approx([0.15, 0.05])
    assert sinks["b"] == [0.5, 0.5]
    selected.default_sink_name = "b"
    session.refresh().result(timeout=3)
    assert sinks["b"] == pytest.approx([0.1, 0.1])
    sinks["b"] = [0.4, 0.3]
    session.restore().result(timeout=3)
    assert sinks == {"a": [0.75, 0.25], "b": [0.4, 0.3]}
    audio.shutdown_system_audio()
    assert not client.connected


def test_windows_restores_by_endpoint_id_and_releases_com_on_worker(worker, monkeypatch):
    calls = []

    class Endpoint:
        volume = 0.625
        muted = False

        def Activate(self, *args):
            return self

        def QueryInterface(self, interface):
            return self

        def GetMasterVolumeLevelScalar(self):
            return self.volume

        def SetMasterVolumeLevelScalar(self, value, context):
            self.volume = value

        def GetMute(self):
            return self.muted

        def SetMute(self, value, context):
            self.muted = bool(value)

    outputs = {"a": Endpoint(), "b": Endpoint()}

    class Devices:
        selected = "a"

        def GetDefaultAudioEndpoint(self, flow, role):
            assert (flow, role) == (0, 1)
            return SimpleNamespace(GetId=lambda: self.selected)

        def GetDevice(self, uid):
            return outputs[uid]

    devices = Devices()
    monkeypatch.setitem(sys.modules, "comtypes", SimpleNamespace(
        CLSCTX_ALL=23, COMError=OSError,
        CoInitialize=lambda: calls.append(("open", threading.get_ident())),
        CoUninitialize=lambda: calls.append(("close", threading.get_ident()))))
    monkeypatch.setitem(sys.modules, "pycaw.pycaw", SimpleNamespace(
        AudioUtilities=SimpleNamespace(GetDeviceEnumerator=lambda: devices),
        IAudioEndpointVolume=SimpleNamespace(_iid_="volume")))
    monkeypatch.setattr(audio, "_SYSTEM", "Windows")
    session = audio.mute_system_audio(20)
    session.ready.result(timeout=3)
    assert outputs["a"].volume == 0.125 and not outputs["a"].muted
    devices.selected = "b"
    session.refresh().result(timeout=3)
    assert outputs["b"].volume == 0.125
    session.restore().result(timeout=3)
    assert all(device.volume == 0.625 for device in outputs.values())
    audio.mute_system_audio().ready.result(timeout=3)
    assert outputs["b"].muted and not outputs["a"].muted
    audio.shutdown_system_audio()
    assert not outputs["b"].muted
    worker_id = calls[0][1]
    assert worker_id != threading.get_ident()
    assert calls == [("open", worker_id), ("close", worker_id)]


@pytest.mark.parametrize("percent", [0, 20])
def test_mute_only_fallback_never_silences_a_partial_request(worker, monkeypatch, percent):
    changes = []
    monkeypatch.setattr(audio, "_SYSTEM", "Linux")
    monkeypatch.setitem(sys.modules, "pulsectl", None)
    monkeypatch.setattr(audio, "_portable_mute", changes.append)
    sessions = [audio.mute_system_audio(percent) for _ in range(2)]
    for session in sessions:
        session.ready.result(timeout=3)
    sessions[0].restore().result(timeout=3)
    assert changes == ([True] if not percent else [])
    audio.shutdown_system_audio()
    assert changes == ([True, False] if not percent else [])
