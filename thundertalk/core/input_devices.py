"""Which microphone "Auto" really records from, and whether it can hear.

Auto used to follow the macOS default input blindly. With a MacBook's lid
closed (external display), macOS keeps "MacBook Pro Microphone" as the default
input but the built-in mic is switched off: it delivers exact digital zeros.
So Auto skips the built-in mic while the lid is closed and takes the best other
real microphone (wired before Bluetooth; never virtual meeting devices).

Everything here answers safely: any CoreAudio / ioreg failure means "no
opinion" and the caller keeps the system default.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import sys
from dataclasses import dataclass
from typing import Optional


def _fourcc(text: str) -> int:
    return int.from_bytes(text.encode("ascii"), "big")


# kAudioDeviceTransportType* values
BUILT_IN = _fourcc("bltn")
_VIRTUAL = {_fourcc("virt"), _fourcc("grup"), _fourcc("aggr")}
_CONTINUITY = {_fourcc("ccwd"), _fourcc("ccwl")}         # iPhone as a mic
_BLUETOOTH = {_fourcc("blue"), _fourcc("blea")}
_WIRED = {_fourcc(x) for x in ("usb ", "thun", "pci ", "1394", "hdmi", "dprt", "avb ")}


@dataclass(frozen=True)
class InputDevice:
    name: str
    transport: int
    is_default: bool = False

    @property
    def built_in(self) -> bool:
        return self.transport == BUILT_IN


class _Address(ctypes.Structure):
    _fields_ = [("mSelector", ctypes.c_uint32),
                ("mScope", ctypes.c_uint32),
                ("mElement", ctypes.c_uint32)]


_GLOBAL, _INPUT = _fourcc("glob"), _fourcc("inpt")
_ca = None
_cf = None


def _libs():
    global _ca, _cf
    if _ca is None:
        _ca = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreAudio"))
        _cf = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreFoundation"))
        for fn in (_ca.AudioObjectGetPropertyDataSize, _ca.AudioObjectGetPropertyData):
            fn.restype = ctypes.c_int32
        _cf.CFStringGetCString.restype = ctypes.c_bool
        _cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
        _cf.CFRelease.argtypes = [ctypes.c_void_p]
    return _ca, _cf


def _size(obj: int, selector: str, scope: int = _GLOBAL) -> int:
    ca, _ = _libs()
    addr = _Address(_fourcc(selector), scope, 0)
    size = ctypes.c_uint32(0)
    if ca.AudioObjectGetPropertyDataSize(ctypes.c_uint32(obj), ctypes.byref(addr), 0, None, ctypes.byref(size)):
        return 0
    return size.value


def _get(obj: int, selector: str, buf, scope: int = _GLOBAL) -> bool:
    ca, _ = _libs()
    addr = _Address(_fourcc(selector), scope, 0)
    size = ctypes.c_uint32(ctypes.sizeof(buf))
    return ca.AudioObjectGetPropertyData(ctypes.c_uint32(obj), ctypes.byref(addr), 0, None,
                                         ctypes.byref(size), ctypes.byref(buf)) == 0


def _u32(obj: int, selector: str) -> Optional[int]:
    v = ctypes.c_uint32(0)
    return v.value if _get(obj, selector, v) else None


def _name(obj: int) -> str:
    _, cf = _libs()
    ref = ctypes.c_void_p(0)
    if not _get(obj, "lnam", ref) or not ref.value:
        return ""
    try:
        buf = ctypes.create_string_buffer(512)
        return buf.value.decode("utf-8") if cf.CFStringGetCString(ref, buf, 512, 0x08000100) else ""
    finally:
        cf.CFRelease(ref)


def list_inputs() -> list[InputDevice]:
    """Every CoreAudio device with an input stream, in system order."""
    if sys.platform != "darwin":
        return []
    try:
        n = _size(1, "dev#") // 4
        ids = (ctypes.c_uint32 * n)()
        if not n or not _get(1, "dev#", ids):
            return []
        default = _u32(1, "dIn ")
        out = []
        for dev in ids:
            if _size(dev, "stm#", _INPUT) == 0:          # no input streams
                continue
            name = _name(dev)
            if name:
                out.append(InputDevice(name, _u32(dev, "tran") or 0, dev == default))
        return out
    except Exception as exc:                              # never break recording over this
        print(f"[InputDevices] CoreAudio query failed: {type(exc).__name__}")
        return []


def lid_closed() -> bool:
    """True when a MacBook's lid is closed (clamshell). Desktops / errors: False.
    Reads IOPMrootDomain's AppleClamshellState through IOKit (~0.2 ms)."""
    if sys.platform != "darwin":
        return False
    try:
        _, cf = _libs()
        io = ctypes.cdll.LoadLibrary(ctypes.util.find_library("IOKit"))
        io.IOServiceMatching.restype = ctypes.c_void_p
        io.IOServiceMatching.argtypes = [ctypes.c_char_p]
        io.IOServiceGetMatchingService.restype = ctypes.c_uint32
        io.IOServiceGetMatchingService.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        io.IORegistryEntryCreateCFProperty.restype = ctypes.c_void_p
        io.IORegistryEntryCreateCFProperty.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        io.IOObjectRelease.argtypes = [ctypes.c_uint32]
        cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        cf.CFBooleanGetValue.restype = ctypes.c_bool
        cf.CFBooleanGetValue.argtypes = [ctypes.c_void_p]
        svc = io.IOServiceGetMatchingService(0, io.IOServiceMatching(b"IOPMrootDomain"))
        if not svc:
            return False
        key = cf.CFStringCreateWithCString(None, b"AppleClamshellState", 0x08000100)
        try:
            val = io.IORegistryEntryCreateCFProperty(svc, key, None, 0)
            if not val:
                return False                               # no lid (desktop Mac)
            try:
                return bool(cf.CFBooleanGetValue(val))
            finally:
                cf.CFRelease(val)
        finally:
            cf.CFRelease(key)
            io.IOObjectRelease(svc)
    except Exception:
        return False


def _rank(dev: InputDevice) -> Optional[int]:
    if dev.built_in or dev.transport in _VIRTUAL or dev.transport in _CONTINUITY:
        return None
    if dev.transport in _WIRED:
        return 0
    if dev.transport in _BLUETOOTH:
        return 1
    return 2                                               # unknown transport: last resort


@dataclass(frozen=True)
class AutoChoice:
    name: Optional[str]          # device to open; None = system default
    default: Optional[str]       # the macOS default input's name
    reason: str = ""             # "lid_closed" when we stepped around the built-in mic


def auto_choice(available: Optional[list[str]] = None,
                devices: Optional[list[InputDevice]] = None,
                closed: Optional[bool] = None) -> AutoChoice:
    """What Auto should record from. ``available`` = names PortAudio can open."""
    devices = list_inputs() if devices is None else devices
    default = next((d for d in devices if d.is_default), None)
    if default is None or not default.built_in:
        return AutoChoice(None, default.name if default else None)
    if not (lid_closed() if closed is None else closed):
        return AutoChoice(None, default.name)
    ok = set(available) if available is not None else None
    ranked = sorted(
        ((r, i, d) for i, d in enumerate(devices)
         if (r := _rank(d)) is not None and (ok is None or d.name in ok)),
        key=lambda x: (x[0], x[1]))
    if not ranked:
        return AutoChoice(None, default.name, "lid_closed")   # nothing better; silence check will tell
    return AutoChoice(ranked[0][2].name, default.name, "lid_closed")


def is_built_in(name: Optional[str]) -> bool:
    return any(d.name == name and d.built_in for d in list_inputs()) if name else False
