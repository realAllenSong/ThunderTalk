"""Tests for AudioExecutor — the deadlock-bounded PortAudio dispatcher."""

from __future__ import annotations

import threading
import time

import pytest

from thundertalk.core.audio_executor import AudioCallTimeout, AudioExecutor


def test_call_runs_on_worker_thread() -> None:
    ex = AudioExecutor()
    main_tid = threading.get_ident()
    worker_tid = ex.call(threading.get_ident)
    assert worker_tid != main_tid


def test_call_returns_result() -> None:
    ex = AudioExecutor()
    assert ex.call(lambda: 21 * 2) == 42


def test_call_propagates_exception() -> None:
    ex = AudioExecutor()

    def boom() -> None:
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        ex.call(boom)


def test_timeout_unblocks_caller() -> None:
    ex = AudioExecutor()
    t0 = time.perf_counter()
    with pytest.raises(AudioCallTimeout):
        ex.call(lambda: threading.Event().wait(), timeout=0.3)
    elapsed = time.perf_counter() - t0
    # Watchdog must release within ~timeout + small slack; never block longer.
    assert 0.25 <= elapsed <= 0.6, f"watchdog took {elapsed:.3f}s"


def test_subsequent_calls_after_normal_completion() -> None:
    ex = AudioExecutor()
    assert ex.call(lambda: "first") == "first"
    assert ex.call(lambda: "second") == "second"


def test_serializes_calls_in_order() -> None:
    """All PA work happens on one thread; calls must observe FIFO ordering."""
    ex = AudioExecutor()
    log: list[int] = []
    for i in range(10):
        ex.call(lambda i=i: log.append(i))
    assert log == list(range(10))


# ── a call that never comes back, and one that is only late ──

def _stick(ex, monkeypatch, after=0.1):
    """Wedge the worker as CoreAudio does; returns the event that lets it go."""
    from thundertalk.core import audio_executor
    monkeypatch.setattr(audio_executor, "STUCK_AFTER_S", after)
    release = threading.Event()
    with pytest.raises(AudioCallTimeout):
        ex.call(release.wait, timeout=0.1)
    return release


def test_a_stuck_call_is_noticed_and_later_calls_fail_at_once(monkeypatch):
    ex = AudioExecutor()
    assert ex.stuck_for == 0
    release = _stick(ex, monkeypatch)
    time.sleep(0.15)
    assert ex.stuck_for > 0
    t0 = time.perf_counter()
    with pytest.raises(AudioCallTimeout):
        ex.call(lambda: 1, timeout=5.0)
    assert time.perf_counter() - t0 < 0.1            # was 5 s of silence at every key press
    release.set()
    time.sleep(0.05)
    assert ex.stuck_for == 0 and ex.call(lambda: 1) == 1


def test_a_slow_call_is_not_called_stuck(monkeypatch):
    """Between its timeout and STUCK_AFTER_S a Bluetooth handshake may still finish."""
    ex = AudioExecutor()
    release = _stick(ex, monkeypatch, after=30)
    assert ex.stuck_for == 0
    threading.Timer(0.1, release.set).start()
    assert ex.call(lambda: 7, timeout=2.0) == 7


def test_what_a_late_call_opened_is_closed_again(monkeypatch):
    ex, closed, go = AudioExecutor(), [], threading.Event()

    def open_slowly():
        go.wait()
        return "microphone"
    with pytest.raises(AudioCallTimeout):
        ex.call(open_slowly, timeout=0.1, late=closed.append)
    go.set()
    ex.call(lambda: None)
    assert closed == ["microphone"]
    assert ex.call(lambda: "x", late=closed.append) == "x" and closed == ["microphone"]    # in time: the caller owns it


def test_given_up_calls_do_not_run_later_but_closing_does(monkeypatch):
    ex, ran = AudioExecutor(), []
    release = _stick(ex, monkeypatch, after=30)
    for name, must in (("open", False), ("close", True)):
        with pytest.raises(AudioCallTimeout):
            ex.call(lambda name=name: ran.append(name), timeout=0.05, must_run=must)
    release.set()
    ex.call(lambda: None)
    assert ran == ["close"]


def test_a_failing_late_cleanup_does_not_end_the_worker():
    ex, go = AudioExecutor(), threading.Event()

    def bad(_):
        raise OSError("gone")
    with pytest.raises(AudioCallTimeout):
        ex.call(go.wait, timeout=0.05, late=bad)
    go.set()
    assert ex.call(lambda: 5) == 5


def test_retry_does_not_queue_behind_an_abandoned_open():
    ex, release, closed = AudioExecutor(), threading.Event(), []
    with pytest.raises(AudioCallTimeout):
        ex.call(lambda: release.wait(2), timeout=.05, mic_open=True, late=closed.append)
    assert ex.pending_mic_open
    with pytest.raises(AudioCallTimeout, match="previous microphone"):
        ex.call(lambda: pytest.fail("ghost take"), timeout=.1, mic_open=True)
    release.set()
    assert ex.call(lambda: "next") == "next" and closed == [True]
    assert not ex.pending_mic_open
    ex.shutdown()
