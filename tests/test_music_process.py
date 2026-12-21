"""MusicProcess lifetime with a fake spawn context: no torch, no models."""
import threading
from types import SimpleNamespace

import pytest

from thundertalk.core import memory_policy as memory
from thundertalk.core import music_process as mp
from thundertalk.core import music_worker
from thundertalk.core.gpu_lock import GPU_LOCK
from thundertalk.core.priority import DICTATION, EXTRA_MODEL


class Child:
    """Scripted child: ``script(child)`` runs on every parent poll and may emit events."""

    def __init__(self, script):
        self.script = script
        self.queue = []
        self.polls = 0
        self.go = self.cancel = None
        self.alive = False
        self.terminated = self.killed = self.closed = False
        self.joins = []

    def emit(self, *event):
        self.queue.append(event)
        self.ended = self.ended or event[0] in ("done", "cancelled", "error")

    ended = False


@pytest.fixture
def env(monkeypatch):
    now = [0.0]
    policy = memory.MemoryPolicy(clock=lambda: now[0])
    monkeypatch.setattr(policy, "start", lambda: None)
    monkeypatch.setattr(memory, "POLICY", policy)
    monkeypatch.setattr(memory, "trim_caches", lambda: None)
    state = SimpleNamespace(free=[60], pressure=1, pressure_fn=None, released=True, child=None, now=now, step=0.1)

    def free():
        return state.free.pop(0) if len(state.free) > 1 else state.free[0]

    monkeypatch.setattr(memory, "free_percent", free)
    monkeypatch.setattr(memory, "pressure_level", lambda: state.pressure_fn() if state.pressure_fn else state.pressure)
    monkeypatch.setattr(mp, "_release_gpu", lambda: state.released)

    class Connection:
        def __init__(self, child):
            self.child = child
            self.closed = False

        def poll(self, timeout):
            c = self.child
            c.polls += 1
            now[0] += state.step
            if c.alive and not c.queue:
                c.script(c)
            return bool(c.queue)

        def recv(self):
            if not self.child.queue:
                raise EOFError
            return self.child.queue.pop(0)

        def close(self):
            self.closed = True

    class Process:
        def __init__(self, target, args, name, daemon):
            assert target is music_worker._serve and daemon and name == "music"
            state.child.request = args[1]
            state.child.go, state.child.cancel = args[2], args[3]
            self.c = state.child

        pid = 4321

        def start(self):
            self.c.alive = True

        def is_alive(self):
            return self.c.alive

        def join(self, timeout=None):
            self.c.joins.append(timeout)
            if self.c.ended:
                self.c.alive = False

        def terminate(self):
            self.c.terminated = True
            self.c.alive = False

        def kill(self):
            self.c.killed = True
            self.c.alive = False

        def close(self):
            self.c.closed = True

    class Ctx:
        def Pipe(self, duplex):
            assert duplex is False
            return Connection(state.child), SimpleNamespace(close=lambda: None)

        def Event(self):
            return threading.Event()

    Ctx.Process = Process
    contexts = []

    def get_context(kind):
        contexts.append(kind)
        return Ctx()

    monkeypatch.setattr(mp, "multiprocessing", SimpleNamespace(get_context=get_context))
    state.contexts = contexts
    return state


def _run(env, script, cancel=None, **kw):
    env.child = Child(script)
    events = []
    proc = mp.MusicProcess(clock=lambda: env.now[0])
    result = proc.run("request", events.append, cancel or threading.Event(),
                      ram_need_mb=kw.pop("ram_need_mb", 12000), total_mb=kw.pop("total_mb", 65536))
    return result, events, proc


def finishing(child):
    if child.polls == 1:
        child.emit("phase", "load", None)
        child.emit("step", 0, 8)
        child.emit("take", 0, "/tmp/take-1.wav", {"seed": 1})
        child.emit("done")


def test_job_forwards_events_in_order_and_exits(env):
    result, events, proc = _run(env, finishing)
    assert result == "done"
    assert env.contexts == ["spawn"]
    assert env.child.request == "request"
    assert events == [("phase", "load", None), ("step", 0, 8), ("take", 0, "/tmp/take-1.wav", {"seed": 1})]
    assert env.child.joins[0] == mp.EXIT_GRACE_S and env.child.closed
    assert proc.pid is None
    assert EXTRA_MODEL.acquire(blocking=False)
    EXTRA_MODEL.release()


def test_error_event_raises_with_code_after_keeping_takes(env):
    def script(child):
        child.emit("take", 0, "/tmp/a.wav", {})
        child.emit("error", "music:failed", "boom")

    with pytest.raises(mp.MusicError) as err:
        _run(env, script)
    assert err.value.code == "music:failed" and err.value.detail == "boom"


def test_crash_without_end_event_is_worker_stopped(env):
    def script(child):
        child.alive = False

    with pytest.raises(mp.MusicError) as err:
        _run(env, script)
    assert err.value.code == "worker_stopped"


def test_cancel_reaches_child_which_reports_cancelled(env):
    cancel = threading.Event()

    def script(child):
        if child.polls == 2:
            cancel.set()
        if child.cancel.is_set():
            child.emit("cancelled")

    result, _, _ = _run(env, script, cancel=cancel)
    assert result == "cancelled" and not env.child.terminated


def test_unresponsive_child_is_terminated_after_grace(env):
    cancel = threading.Event()
    cancel.set()
    env.step = 1.0
    result, _, _ = _run(env, lambda child: None, cancel=cancel)
    assert result == "cancelled"
    assert env.child.cancel.is_set() and env.child.terminated
    assert env.child.joins[0] == 0.0


def test_dictation_clears_go_and_end_sets_it(env):
    seen = []

    def script(child):
        if child.polls == 1:
            DICTATION.begin()
        elif child.polls == 3:
            DICTATION.end()
        seen.append(child.go.is_set())
        if child.polls == 5:
            child.emit("done")

    try:
        _run(env, script)
    finally:
        while DICTATION.active:
            DICTATION.end()
    # go is evaluated before each poll: set, cleared during dictation, set again.
    assert seen[:5] == [True, False, False, True, True]


def test_another_gpu_user_pauses_the_job(env):
    held, release = threading.Event(), threading.Event()

    def holder():
        with GPU_LOCK:
            held.set()
            release.wait(5)

    seen = []

    def script(child):
        if child.polls == 1:
            threading.Thread(target=holder, daemon=True).start()
            held.wait(5)
        elif child.polls == 3:
            release.set()
            while not GPU_LOCK.acquire(timeout=0.01):
                pass
            GPU_LOCK.release()
        seen.append(child.go.is_set())
        if child.polls == 5:
            child.emit("done")

    _run(env, script)
    assert seen[:5] == [True, False, False, True, True]


def test_two_low_memory_samples_abort(env):
    env.free = [60, 60, 14, 14]
    env.step = 0.5

    with pytest.raises(mp.MusicError) as err:
        _run(env, lambda child: None)
    assert err.value.code == "music:memory_low:14"
    assert env.child.terminated and env.child.joins[0] == 0.0


def test_one_low_sample_only_pauses_and_warns(env):
    env.free = [60, 60, 14, 20, 60]     # admission takes the first sample
    env.step = 1.0
    seen = []

    def script(child):
        seen.append(child.go.is_set())
        if child.polls == 4:
            child.emit("done")

    result, events, _ = _run(env, script)
    assert result == "done"
    assert seen[:4] == [True, False, True, True]
    assert events == [("memory_low_warn", 14)]


def test_critical_pressure_aborts(env):
    env.pressure = memory.PRESSURE_CRITICAL
    env.free = [50]
    with pytest.raises(mp.MusicError) as err:
        _run(env, lambda child: None)
    assert err.value.code == "music:memory_low:50"


def test_stall_watchdog_kills_a_silent_child(env, monkeypatch):
    env.step = 4.0
    monkeypatch.setattr(mp.MusicProcess, "_child_cpu", lambda self: 12.0)     # no CPU used: stuck
    with pytest.raises(mp.MusicError) as err:
        _run(env, lambda child: None)
    assert err.value.code == "music:stalled"
    assert env.child.terminated


def test_a_slow_load_that_still_uses_cpu_is_not_a_stall(env, monkeypatch):
    """Loading 10 GB while macOS swaps can take minutes without an event."""
    env.step = 4.0
    monkeypatch.setattr(mp.MusicProcess, "_child_cpu", lambda self: env.now[0] * 0.02)   # 2 % of a core
    result, _, _ = _run(env, lambda child: child.emit("done") if child.polls == 150 else None)    # 10 min silent
    assert result == "done"


def test_a_paused_process_is_not_a_stall(env, monkeypatch):
    """SIGSTOP from a job queue or a sleeping Mac freezes the worker too."""
    monkeypatch.setattr(mp.MusicProcess, "_child_cpu", lambda self: 12.0)

    def script(child):
        if child.polls == 5:
            env.now[0] += 1200                   # the whole job was paused for 20 minutes
        if child.polls == 10:
            child.emit("done")
    result, _, _ = _run(env, script)
    assert result == "done"


def test_pause_is_not_a_stall(env):
    env.step = 4.0

    def script(child):
        if child.polls == 1:
            DICTATION.begin()
        if child.polls == 60:
            DICTATION.end()
            child.emit("done")

    try:
        result, _, _ = _run(env, script)
    finally:
        while DICTATION.active:
            DICTATION.end()
    assert result == "done"


@pytest.mark.parametrize("free,total,need,code", [
    (39, 65536, 12000, "music:memory:39"),
    (45, 32768, 12000, "music:memory:45"),     # 14.7 GB free − 12 GB < 20 % of 32 GB
])
def test_admission_refuses_low_memory_before_spawn(env, free, total, need, code):
    env.free = [free]
    with pytest.raises(mp.MusicError) as err:
        _run(env, finishing, total_mb=total, ram_need_mb=need)
    assert err.value.code == code
    assert env.contexts == []


def test_busy_gpu_voice_model_is_model_busy(env):
    env.released = False
    with pytest.raises(mp.MusicError) as err:
        _run(env, finishing)
    assert err.value.code == "model_busy" and env.contexts == []


def test_extra_model_slot_taken_is_model_busy(env):
    assert EXTRA_MODEL.acquire(blocking=False)
    try:
        with pytest.raises(mp.MusicError) as err:
            _run(env, finishing)
    finally:
        EXTRA_MODEL.release()
    assert err.value.code == "model_busy" and env.contexts == []


def test_lease_armed_and_idle_release_kills_a_leftover(env):
    _, _, proc = _run(env, finishing)
    entry = memory.POLICY._entries[proc]
    assert entry.armed and not entry.active
    leftover = Child(lambda c: None)
    leftover.alive = True
    proc._process = SimpleNamespace(
        is_alive=lambda: leftover.alive, join=lambda timeout=None: None,
        terminate=lambda: setattr(leftover, "alive", False), kill=lambda: None,
        close=lambda: setattr(leftover, "closed", True))
    env.now[0] += memory.IDLE_SECONDS + 1
    assert memory.POLICY.sweep() == ["MusicProcess"]
    assert not leftover.alive and leftover.closed


def test_child_surviving_kill_is_kept_for_the_idle_sweep(env, monkeypatch):
    original = mp.MusicProcess._spawn

    def spawn(self, request):
        connection = original(self, request)
        self._process.terminate = lambda: None
        self._process.kill = lambda: setattr(env.child, "killed", True)
        return connection

    monkeypatch.setattr(mp.MusicProcess, "_spawn", spawn)
    env.free = [60, 10]
    env.child = Child(lambda child: None)
    proc = mp.MusicProcess(clock=lambda: env.now[0])
    with pytest.raises(mp.MusicError) as err:
        proc.run("request", lambda e: None, threading.Event(), ram_need_mb=12000, total_mb=65536)
    assert err.value.code == "music:memory_low:10"
    assert env.child.killed and not env.child.closed and proc._process is not None
    env.child.alive = False
    assert proc.release_idle() and env.child.closed and proc._process is None


def test_total_memory_reads_hw_memsize():
    assert mp.total_memory_mb() > 1024


class _Waiting(mp.MusicProcess):
    admit_wait_s = 60.0


def _run_waiting(env, script, cancel=None):
    env.child = Child(script)
    events = []
    result = _Waiting(clock=lambda: env.now[0]).run("request", events.append, cancel or threading.Event(),
                                                     ram_need_mb=12000, total_mb=65536)
    return result, events


def test_a_job_allowed_to_wait_starts_once_memory_frees(env, monkeypatch):
    monkeypatch.setattr(mp, "ADMIT_RETRY_S", 0.001)
    env.free = [20, 20, 20, 60]                  # three refusals, then room

    def done(child):
        child.emit("done")
    result, events = _run_waiting(env, done)
    assert result == "done" and events.count(("waiting_memory", 20)) == 1


def test_waiting_for_memory_can_be_cancelled_and_has_a_deadline(env, monkeypatch):
    monkeypatch.setattr(mp, "ADMIT_RETRY_S", 0.001)
    env.free = [20]
    cancel = threading.Event()
    cancel.set()
    assert _run_waiting(env, lambda child: None, cancel)[0] == "cancelled"
    assert not hasattr(env.child, "request")                                       # never spawned

    def tick(_):
        env.now[0] += 30.0                       # each retry: 30 s later
        return False
    monkeypatch.setattr(threading.Event, "wait", lambda self, timeout=None: tick(timeout))
    with pytest.raises(mp.MusicError) as err:
        _run_waiting(env, lambda child: None)
    assert err.value.code == "music:memory:20"


def test_compose_still_fails_at_once_when_memory_is_short(env):
    env.free = [20]
    with pytest.raises(mp.MusicError) as err:
        _run(env, lambda child: None)
    assert err.value.code == "music:memory:20"


class _Tolerant(mp.MusicProcess):
    critical_readings = 3


def test_a_moment_of_critical_pressure_is_tolerated_when_allowed(env):
    """Loading a 10 GB model can touch critical pressure for a second while
    macOS swaps other apps out; only a held critical state stops the job."""
    env.step = 0.5
    readings = iter([memory.PRESSURE_CRITICAL, memory.PRESSURE_CRITICAL] + [1] * 1000)
    env.pressure_fn = lambda: next(readings)

    def script(child):
        if child.polls == 20:
            child.emit("done")
    env.child = Child(script)
    result = _Tolerant(clock=lambda: env.now[0]).run("request", lambda e: None, threading.Event(),
                                                     ram_need_mb=12000, total_mb=65536)
    assert result == "done"


def test_held_critical_pressure_still_stops_a_tolerant_job(env):
    env.step = 0.5
    env.pressure = memory.PRESSURE_CRITICAL
    env.child = Child(lambda child: None)
    with pytest.raises(mp.MusicError) as err:
        _Tolerant(clock=lambda: env.now[0]).run("request", lambda e: None, threading.Event(),
                                                ram_need_mb=12000, total_mb=65536)
    assert err.value.code.startswith("music:memory_low:") and "critical for 3 s" in err.value.detail


def _run_swap(env, script, swap_mb, monkeypatch):
    monkeypatch.setattr(memory, "swap_used_mb", lambda: swap_mb[0])
    env.child = Child(script)
    events = []
    proc = mp.MusicProcess(clock=lambda: env.now[0])
    proc.swap_ok = True
    result = proc.run("request", events.append, threading.Event(), ram_need_mb=19000, total_mb=36864)
    return result, events


def test_swap_aware_job_keeps_running_where_free_ram_is_low(env, monkeypatch):
    """Swap-aware (dialogue): 10 % free RAM with little swap is still room (36+18-32.4 GB), so no abort."""
    env.free = [55, 10]
    env.step = 1.0

    def script(child):
        if child.polls == 4:
            child.emit("done")

    result, events = _run_swap(env, script, [0], monkeypatch)
    assert result == "done" and events == []


def test_swap_aware_job_stops_when_room_runs_out(env, monkeypatch):
    """... but once RAM and the swap budget are both used up (room < 512 MB twice) it stops."""
    swap = [0]
    env.free = [55, 3, 3, 3]
    env.step = 1.0

    def script(child):
        swap[0] = 19 * 1024              # 36 + 19 - 34.9 - 19 = ~1.1 GB, then less
        env.free[-1] = 1

    with pytest.raises(mp.MusicError) as err:
        _run_swap(env, script, swap, monkeypatch)
    assert err.value.code.startswith("music:memory_low:")
