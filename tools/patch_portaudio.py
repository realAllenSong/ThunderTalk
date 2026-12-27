"""Keep PortAudio from deadlocking when a stream stops (native/audio_shim.c says why).

    python tools/patch_portaudio.py path/to/libportaudio.dylib

Compiles the shim next to the library and points the library's AudioToolbox import at it. Run on the
built app before it is signed. Raises if the library does not end up using the shim: an app without
it must never ship."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

SHIM = "libttaudio.dylib"
SOURCE = Path(__file__).resolve().parent.parent / "native" / "audio_shim.c"
_TOOLBOX = "/System/Library/Frameworks/AudioToolbox.framework/Versions/A/AudioToolbox"


def _run(*cmd: object) -> str:
    done = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{cmd[0]} failed: {done.stderr.strip()[-400:]}")
    return done.stdout


def is_patched(library: Path) -> bool:
    """The listener call goes to the shim, and the shim is there."""
    lines = [ln for ln in _run("nm", "-arch", "arm64", "-m", "-u", library).splitlines()
             if "_AudioUnitAddPropertyListener" in ln]
    return bool(lines) and all("(from libttaudio)" in ln for ln in lines) and (library.parent / SHIM).is_file()


def patch(library: Path, slow_listener: bool = False) -> None:
    """*slow_listener* builds the variant that deadlocks every time, for the test only."""
    library = Path(library).resolve()
    shim = library.parent / SHIM
    _run("xcrun", "clang", "-arch", "arm64", "-mmacosx-version-min=15.0", "-O2", "-Wall", "-Werror", "-dynamiclib",
         *(["-DTT_SLOW_LISTENER"] if slow_listener else []), SOURCE, "-framework", "AudioToolbox",
         "-Wl,-reexport_framework,AudioToolbox", "-install_name", f"@loader_path/{SHIM}", "-o", shim)
    _run("strip", "-x", shim)
    if not is_patched(library):
        thin = library.with_suffix(".arm64")
        if "x86_64" in _run("lipo", "-archs", library):         # the app is Apple silicon only
            _run("lipo", library, "-thin", "arm64", "-output", thin)
            thin.replace(library)
        _run("install_name_tool", "-change", _TOOLBOX, f"@loader_path/{SHIM}", library)
    for f in (shim, library):
        _run("codesign", "--force", "--sign", "-", f)           # runnable as is; sign_app() signs it for real
    if not is_patched(library):
        raise RuntimeError(f"{library} does not use {SHIM}")


def patch_app(app: Path) -> None:
    found = {p.resolve() for p in Path(app).rglob("libportaudio*.dylib")}
    if not found:
        raise RuntimeError(f"no PortAudio library in {app}")
    for library in sorted(found):
        patch(library)
        print(f"PortAudio patched: {library.relative_to(Path(app).resolve())}")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        patch(Path(name))
