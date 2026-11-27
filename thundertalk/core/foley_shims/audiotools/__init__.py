"""Import-time stand-in for descript-audiotools (see ../README.md)."""
from . import core, ml  # noqa: F401


class AudioSignal:
    """Only constructed by upstream training/compression code, never by DAC.decode."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError("audiotools.AudioSignal is not available in ThunderTalk's foley worker")

    @classmethod
    def load_from_file_with_ffmpeg(cls, *args, **kwargs):
        return cls(*args, **kwargs)


class STFTParams:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
