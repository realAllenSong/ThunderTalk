"""Idle lifetime for on-demand models; dictation is deliberately not registered.

One daemon checks weak registrations every 15 seconds. Leases cover complete
jobs (including loads/cancellation), and restart the grace period on completion.
Under macOS memory pressure (warning or critical) the grace period drops to
PRESSURE_GRACE and the daemon checks every 3 seconds: an idle model gives its
memory back before the system swaps, and loads again on the next use.
Reclamation takes Metal first, never waits for it, and never imports a runtime.
Owner callbacks must not wait for a job's private lock: return False to retry.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
import ctypes
import gc
import logging
import platform
import subprocess
import sys
import threading
import time
import weakref

from thundertalk.core.gpu_lock import GPU_LOCK

IDLE_SECONDS = 180.0
PRESSURE_GRACE = 10.0   # under memory pressure: idle this long is enough (not 0: back-to-back jobs keep the model)
PRESSURE_WARNING = 2
MLX_CACHE_BYTES = 512 << 20
PRESSURE_CRITICAL = 4
log = logging.getLogger(__name__)


def _sysctl_int(name: str) -> int | None:
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        value, size = ctypes.c_int(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
        if libc.sysctlbyname(name.encode(), ctypes.byref(value), ctypes.byref(size), None, 0):
            return None
        return value.value
    except (OSError, AttributeError):
        return None


def free_percent() -> int | None:
    """macOS's "system-wide memory free percentage" (reclaimable pages count as
    free), read without spawning a process; ``None`` when unknown or off macOS."""
    if platform.system() != "Darwin":
        return None
    pct = _sysctl_int("kern.memorystatus_level")
    if pct is None:
        try:
            out = subprocess.run(["memory_pressure"], capture_output=True,
                                 text=True, timeout=2, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        for line in out.splitlines():
            if "free percentage" in line:
                try:
                    pct = int(line.rsplit(":", 1)[1].strip().rstrip("%"))
                except ValueError:
                    return None
                break
    return pct if pct is not None and 0 <= pct <= 100 else None


def swap_used_mb() -> int | None:
    """Swap in use (``vm.swapusage``), in MB; ``None`` when unknown or off macOS."""
    if platform.system() != "Darwin":
        return None
    try:
        import struct
        libc = ctypes.CDLL(None, use_errno=True)
        buf, size = ctypes.create_string_buffer(32), ctypes.c_size_t(32)
        if libc.sysctlbyname(b"vm.swapusage", buf, ctypes.byref(size), None, 0):
            return None
        _total, _avail, used = struct.unpack("QQQ", buf.raw[:24])
        return int(used >> 20)
    except (OSError, AttributeError, ValueError):
        return None


SWAP_SHARE = 0.5   # swap a job may grow into: half the RAM (Rosetta's default budget; macOS grows swap on demand)


def room_mb(total_mb: int, free: int | None = None) -> int | None:
    """Memory a new job may still take without hurting the Mac, RAM and swap together, the
    way Rosetta's "safe to use" figure counts it: RAM + a swap budget (half the RAM, never
    below the swap already in use) minus what is in use (RAM not free + swap used).
    ``None`` when the free percentage is unknown. ``free``: a reading already taken."""
    free = free_percent() if free is None else free
    if free is None or total_mb <= 0:
        return None
    swap = swap_used_mb() or 0
    budget = max(int(total_mb * SWAP_SHARE), swap)
    in_use = total_mb * (100 - free) / 100 + swap
    return int(total_mb + budget - in_use)


def pressure_level() -> int | None:
    """``kern.memorystatus_vm_pressure_level``: 1 normal, 2 warning, 4 critical."""
    return _sysctl_int("kern.memorystatus_vm_pressure_level") if platform.system() == "Darwin" else None


def trim_caches() -> None:
    """Collect model cycles and clear already-imported runtimes on shared streams."""
    with GPU_LOCK:
        mx = sys.modules.get("mlx.core")
        if mx is not None:
            from thundertalk.core.mlx_runtime import mlx_context
            with mlx_context():
                gc.collect()
                mx.clear_cache()
        else:
            gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.backends.mps.is_available():
            torch.mps.empty_cache()


@dataclass
class _Entry:
    release: str
    busy: str | None
    used: float
    active: int = 0
    armed: bool = False


class MemoryPolicy:
    def __init__(self, timeout=IDLE_SECONDS, clock=time.monotonic):
        self.timeout, self.clock = timeout, clock
        self._entries = weakref.WeakKeyDictionary()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None

    def register(self, owner, release="unload", busy=None) -> None:
        with self._lock:
            if owner not in self._entries:
                self._entries[owner] = _Entry(release, busy, self.clock())

    @contextmanager
    def using(self, owner):
        with self._lock:
            entry = self._entries[owner]
            entry.active += 1
            entry.armed = True
        try:
            yield
        finally:
            with self._lock:
                entry.active -= 1
                entry.used = self.clock()

    def owners(self) -> list:
        """Every model owner registered so far (loaded or released)."""
        with self._lock:
            return list(self._entries.keys())

    def sweep(self, pressure: int | None = None) -> list[str]:
        released = []
        timeout = self.timeout
        if pressure is not None and pressure >= PRESSURE_WARNING:
            timeout = min(timeout, PRESSURE_GRACE)
        if not GPU_LOCK.acquire(blocking=False):
            return released
        try:
            with self._lock:
                for owner, entry in list(self._entries.items()):
                    if (not entry.armed or entry.active or self.clock() - entry.used < timeout
                            or (entry.busy and getattr(owner, entry.busy)())):
                        continue
                    try:
                        if getattr(owner, entry.release)() is False:
                            continue
                        entry.armed = False
                        released.append(type(owner).__name__)
                    except Exception:
                        log.exception("Idle release failed for %s", type(owner).__name__)
                if released:
                    if timeout < self.timeout:
                        log.info("Memory pressure %s: released idle %s early", pressure, ", ".join(released))
                    trim_caches()
        finally:
            GPU_LOCK.release()
        return released

    def start(self) -> None:
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="idle-memory", daemon=True)
                self._thread.start()

    def _run(self):
        pressure = None
        while not self._stop.wait(3 if pressure and pressure >= PRESSURE_WARNING else 15):
            pressure = pressure_level()
            self.sweep(pressure)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)


POLICY = MemoryPolicy()


@contextmanager
def using(owner, release="unload", busy=None):
    POLICY.register(owner, release, busy)
    POLICY.start()
    with POLICY.using(owner):
        yield


def managed(release="unload", busy=None):
    """Lease a model method through loading, inference, failure and cancellation."""
    def decorate(fn):
        @wraps(fn)
        def call(self, *args, **kwargs):
            with using(self, release, busy):
                return fn(self, *args, **kwargs)
        return call
    return decorate
