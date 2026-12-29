"""Playback controls for the non-Mac recording paths. Used only on the audio worker."""
from __future__ import annotations


class _DesktopAudio:
    def route(self):
        uid = self.default()
        return [uid] if uid else []

    def devices(self):
        return {}  # No numeric Core Audio IDs for the diagnostics log.

    def apple_read(self):
        return None

    def writable(self, uid, key):
        return True  # Both APIs report rejected writes at operation time.


class PulseAudio(_DesktopAudio):
    """Use sink names across reconnects, including on PipeWire's Pulse server."""

    def __init__(self):
        import pulsectl

        self._errors = (pulsectl.PulseError, OSError)
        self._pulse = pulsectl.Pulse("ThunderTalk", connect=False)
        try:
            self._pulse.connect(autospawn=False, timeout=1)
        except pulsectl.PulseError as exc:
            self.close()
            raise OSError("PulseAudio unavailable") from exc

    def _client(self):
        if not self._pulse.connected:
            self._pulse.connect(autospawn=False, timeout=1)
        return self._pulse

    def default(self):
        try:
            return self._client().server_info().default_sink_name
        except self._errors:
            return None

    def controls(self, uid):
        try:
            sink = self._client().get_sink_by_name(uid)
            levels = {f"volm:{i}": v for i, v in enumerate(sink.volume.values, 1)}
            return {"mute:0": bool(sink.mute), **levels}
        except self._errors:
            return None

    def channels(self, uid):
        try:
            return len(self._client().get_sink_by_name(uid).volume.values)
        except self._errors:
            return 0

    def write(self, uid, key, value):
        try:
            pulse = self._client()
            sink = pulse.get_sink_by_name(uid)
            if key == "mute:0":
                pulse.mute(sink, value)
            else:
                # The server accepts a complete channel vector. Refresh it for
                # each write so we don't undo a previous channel's adjustment.
                index = int(key.split(":")[1]) - 1
                if not 0 <= index < len(sink.volume.values):
                    return False
                sink.volume.values[index] = value
                pulse.volume_set(sink, sink.volume)
            return True
        except self._errors:
            return False

    def close(self):
        self._pulse.close()


class WindowsAudio(_DesktopAudio):
    """Target the captured render endpoint even if the default device changes."""

    def __init__(self):
        import comtypes
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

        comtypes.CoInitialize()
        self._com = comtypes
        self._volume = IAudioEndpointVolume
        self._errors = (comtypes.COMError, OSError)
        try:
            self._devices = AudioUtilities.GetDeviceEnumerator()
        except self._errors as exc:
            comtypes.CoUninitialize()
            raise OSError("Windows audio endpoints unavailable") from exc

    def default(self):
        try:
            # eRender, eMultimedia
            return self._devices.GetDefaultAudioEndpoint(0, 1).GetId()
        except self._errors:
            return None

    def _endpoint(self, uid):
        device = self._devices.GetDevice(uid)
        interface = device.Activate(self._volume._iid_, self._com.CLSCTX_ALL, None)
        return interface.QueryInterface(self._volume)

    def controls(self, uid):
        try:
            endpoint = self._endpoint(uid)
            return {"volm:0": endpoint.GetMasterVolumeLevelScalar(), "mute:0": bool(endpoint.GetMute())}
        except self._errors:
            return None

    def channels(self, uid):
        return 1  # Only the endpoint master is exposed.

    def write(self, uid, key, value):
        try:
            endpoint = self._endpoint(uid)
            if key == "mute:0":
                endpoint.SetMute(int(value), None)
            else:
                endpoint.SetMasterVolumeLevelScalar(value, None)
            return True
        except self._errors:
            return False

    def close(self):
        self._devices = None
        self._com.CoUninitialize()
