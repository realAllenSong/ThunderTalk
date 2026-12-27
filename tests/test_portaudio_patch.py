"""The stop that never returned (PortAudio issue 1174): the shim in native/ takes the cause away.

The real library runs here, playing silence. With the listener slowed down the deadlock happens on
every run; without the listener it cannot happen."""
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

from tools import patch_portaudio as pp

ROOT = pathlib.Path(__file__).resolve().parent.parent
LIB = pathlib.Path(sys.prefix) / "lib" / f"python3.{sys.version_info.minor}" / \
    "site-packages/_sounddevice_data/portaudio-binaries/libportaudio.dylib"

_PLAY = """
import ctypes.util, os, sys, threading, time
ctypes.util.find_library = lambda name: sys.argv[1]
import sounddevice as sd
try:
    sd.query_devices(kind="output")
except Exception:
    print("no output device"); os._exit(9)
def silence(out, frames, t, status): out[:] = 0
for i in range(int(sys.argv[2])):
    s = sd.OutputStream(samplerate=48000, channels=1, dtype="float32", callback=silence)
    s.start(); time.sleep((0.0, 0.03, 0.09, 0.15)[i % 4])
    t = threading.Thread(target=s.stop, daemon=True); t.start(); t.join(4)
    if t.is_alive():
        print("stop never returned"); sys.stdout.flush(); os._exit(3)
    s.close()
print("fine"); sys.stdout.flush(); os._exit(0)
"""


def _library(folder: pathlib.Path, slow: bool) -> pathlib.Path:
    if sys.platform != "darwin" or not LIB.is_file() or \
            subprocess.run(["xcrun", "--find", "clang"], capture_output=True).returncode:
        pytest.skip("needs macOS, the command line tools and the bundled PortAudio")
    copy = folder / "libportaudio.dylib"
    shutil.copy(LIB, copy)
    pp.patch(copy, slow_listener=slow)
    return copy


def _play(library: pathlib.Path, times: int) -> int:
    code = subprocess.run([sys.executable, "-c", _PLAY, str(library), str(times)], timeout=100,
                          capture_output=True).returncode
    if code == 9:
        pytest.skip("no output device")
    return code


def test_the_deadlock_is_real_with_the_listener_and_gone_without_it(tmp_path):
    for kind in ("slow", "shipped"):
        (tmp_path / kind).mkdir()
    slow, shipped = _library(tmp_path / "slow", True), _library(tmp_path / "shipped", False)
    assert _play(slow, 8) == 3, "the test no longer provokes the deadlock, so it proves nothing"
    assert _play(shipped, 24) == 0


def test_patching_is_checked_and_can_run_twice(tmp_path):
    copy = _library(tmp_path, False)
    assert pp.is_patched(copy)
    pp.patch(copy)
    assert pp.is_patched(copy)
    (tmp_path / pp.SHIM).unlink()
    assert not pp.is_patched(copy)                   # an app without the shim would not start audio at all


def test_an_unpatched_library_is_told_apart(tmp_path):
    if not LIB.is_file():
        pytest.skip("no bundled PortAudio")
    assert not pp.is_patched(LIB)


def test_an_app_without_portaudio_fails_the_build(tmp_path):
    with pytest.raises(RuntimeError, match="no PortAudio"):
        pp.patch_app(tmp_path)


def test_every_build_patches_before_signing():
    build = (ROOT / "build_macos.py").read_text()
    main = build[build.index("def main()"):]
    assert main.index("PyInstaller") < main.index("patch_app(") < main.index("sign_app()")


def test_nothing_relies_on_the_listener_we_removed():
    """It served finished_callback (and with it sd.play / sd.wait) and callbacks that end their own stream."""
    used = re.compile(r"finished_callback|\bsd\.(play|rec|playrec|wait|CallbackStop|CallbackAbort)\b")
    hits = [str(p) for d in ("thundertalk", "third_party") for p in (ROOT / d).rglob("*.py")
            if used.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert hits == []
