"""Audio ducking lifecycle against a fake CoreAudio/AppleScript boundary."""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import Future

import pytest

from thundertalk.core import system_audio as audio


class FakeAudio:
    def __init__(self):
        self.state = {"speakers": {"volm:1": 0.3125, "volm:2": 0.3125, "mute:0": False}}
        self.channel_counts = {"speakers": 2}
        self.selected = "speakers"
        self.members = []
        self.readonly = set()
        self.failed = set()
        self.calls = []
        self.apple = [31, False]
        self.apple_supported = True
        self.before_write = None

    def devices(self):
        return {uid: i for i, uid in enumerate(self.state)}

    def default(self):
        return self.selected

    def route(self):
        return [self.selected, *self.members]

    def channels(self, uid):
        return self.channel_counts.get(uid, 2)

    def controls(self, uid):
        return self.state[uid].copy() if uid in self.state else None

    def writable(self, uid, key):
        return (uid, key) not in self.readonly

    def write(self, uid, key, value):
        self.calls.append((uid, key, value))
        if self.before_write:
            self.before_write(uid, key, value)
        if (uid, key) in self.failed or not self.writable(uid, key):
            return False
        self.state[uid][key] = value
        return True

    def apple_read(self):
        return self.apple.copy() if self.apple_supported else None

    def apple_mute(self, muted):
        self.calls.append(("apple", "mute", muted))
        if self.apple_supported:
            self.apple[1] = muted
        return self.apple_supported

    def apple_volume(self, volume):
        self.calls.append(("apple", "volume", volume))
        self.apple[0] = volume
        # Reproduce why percentage restore must not override exact native scalars.
        for key in self.state.get(self.selected, {}):
            if key.startswith("volm:"):
                self.state[self.selected][key] = volume / 100
        return True


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(audio, "_CALL_SETTLE_S", 0.)
    backend = FakeAudio()
    controller = audio._DuckingController(backend, tmp_path / "audio-ducking.json")
    yield backend, controller
    controller.close()


@pytest.mark.parametrize("muted", [False, True])
def test_exact_scalar_and_mute_restore(setup, muted):
    backend, controller = setup
    backend.state["speakers"]["mute:0"] = muted
    original = backend.controls("speakers")
    controller.begin(1)
    assert backend.state["speakers"]["mute:0"] is True
    assert backend.state["speakers"]["volm:1"] == 0.3125
    controller.end(1)
    assert backend.controls("speakers") == original
    assert not any(c[:2] == ("apple", "volume") for c in backend.calls)
    assert not controller.path.exists()


def test_volume_fallback_preserves_channel_balance(setup):
    backend, controller = setup
    backend.state["speakers"] = {"volm:1": 0.3125, "volm:2": 0.28125}
    original = backend.controls("speakers")
    controller.begin(1)
    assert backend.controls("speakers") == {"volm:1": 0.0, "volm:2": 0.0}
    controller.end(1)
    assert backend.controls("speakers") == original


@pytest.mark.parametrize("muted, expected", [(True, 0), (False, 100)])
@pytest.mark.parametrize("system", ["Darwin", "Linux", "Windows"])
def test_recording_volume_inherits_old_switch(monkeypatch, muted, expected, system):
    settings = {"mute_speakers": muted}
    monkeypatch.setattr(audio, "_SYSTEM", system)
    assert audio.recording_volume(settings) == expected
    for bad in (None, -10, 110, "20", True):
        settings["recording_volume_percent"] = bad
        assert audio.recording_volume(settings) == expected
    for percent in audio.RECORDING_VOLUMES:
        settings["recording_volume_percent"] = percent
        assert audio.recording_volume(settings) == percent


def test_reduce_playback_scales_each_channel_once_and_restores_exactly(setup):
    backend, controller = setup
    backend.state["speakers"]["volm:2"] = 0.125
    original = backend.controls("speakers")
    controller.begin(1, 20)
    controller.transition(1, "open")
    controller.synchronize(1)
    controller.begin(2, 60)
    controller.end(1)
    assert backend.controls("speakers") == {"volm:1": 0.0625, "volm:2": pytest.approx(0.025), "mute:0": False}
    assert not controller.saved["speakers"]["user_changed"]
    # A new route gets the first session's percentage of its own level.
    backend.selected = "headphones"
    backend.state["headphones"] = {"vmvc:0": 0.25}
    controller.poll()
    assert backend.state["headphones"]["vmvc:0"] == pytest.approx(0.05)
    controller.end(2)
    assert backend.controls("speakers") == original
    assert backend.controls("headphones") == {"vmvc:0": 0.25}
    assert all(key.startswith(("volm:", "vmvc:")) and value > 0 for _, key, value in backend.calls)
    assert not controller.path.exists()


@pytest.mark.parametrize("controls", [{"mute:0": False}, {"mute:0": True, "volm:0": 1.0},
                                      {"volm:1": 0.5}, {"volm:0": 0.0, "mute:0": False}])
def test_partial_volume_never_falls_back_to_mute(setup, controls):
    backend, controller = setup
    backend.state["speakers"] = controls
    controller.begin(1, 20)
    controller.transition(1, "open")
    controller.synchronize(1)
    controller.end(1)
    assert not backend.calls
    assert not controller.path.exists()


def test_partial_volume_respects_manual_adjustments_after_crash(setup):
    backend, controller = setup
    original = backend.controls("speakers")
    controller.begin(1, 20)
    backend.state["speakers"].update({"volm:1": 0.45, "mute:0": True})
    controller._journal_lock.close()
    replacement = audio._DuckingController(backend, controller.path)
    try:
        replacement.recover()
        assert backend.controls("speakers") == {**original, "volm:1": 0.45, "mute:0": True}
        assert not replacement.path.exists()
    finally:
        replacement.close()
        controller.saved.clear()
        controller.sessions.clear()


def test_partial_volume_rechecks_after_microphone_rebuild(setup):
    backend, controller = setup
    original = backend.controls("speakers")
    controller.begin(1, 20)
    controller.transition(1, "open")
    backend.state["speakers"] = {"vmvc:0": 0.7}
    controller.poll()
    backend.state["speakers"] = original.copy()
    controller.synchronize(1)
    assert backend.controls("speakers") == {"volm:1": 0.0625, "volm:2": 0.0625, "mute:0": False}
    backend.state["speakers"].update({"volm:1": 0.25, "volm:2": 0.25})
    controller.poll()
    controller.end(1)
    assert backend.controls("speakers") == {"volm:1": 0.25, "volm:2": 0.25, "mute:0": False}
    assert not controller.path.exists()


def test_partial_volume_rounded_master_with_channel_mirrors(setup, monkeypatch):
    backend, controller = setup
    original = {"volm:0": 0.75, "volm:1": 0.75, "volm:2": 0.75}
    backend.state["speakers"] = original.copy()
    write = backend.write

    def rounded_master(uid, key, value):
        assert key == "volm:0"
        value = round(value * 64) / 64
        backend.state[uid].update({"volm:1": value, "volm:2": value})
        return write(uid, key, value)

    monkeypatch.setattr(backend, "write", rounded_master)
    controller.begin(1, 20)
    controller.poll()
    assert backend.controls("speakers")["volm:0"] == 10 / 64
    assert not controller.saved["speakers"]["user_changed"]
    controller.end(1)
    assert backend.controls("speakers") == original
    assert not controller.path.exists()


def test_refused_channel_on_a_new_route_rolls_back_without_muting_or_retrying(setup):
    backend, controller = setup
    controller.begin(1, 20)
    backend.selected = "headphones"
    original = {"volm:1": 1.0, "volm:2": 1.0, "mute:0": False}
    backend.state["headphones"] = original.copy()
    backend.failed.add(("headphones", "volm:2"))
    with pytest.raises(audio.AudioSilenceError):
        controller.poll()
    assert backend.controls("headphones") == original
    writes = len(backend.calls)
    controller.poll()
    assert len(backend.calls) == writes
    controller.end(1)
    assert all(key.startswith("volm:") for _, key, _ in backend.calls)
    assert not controller.path.exists()


def test_public_session_keeps_both_headphone_channels_audible_and_restores_on_cancel(setup, monkeypatch):
    backend, controller = setup
    original = {"volm:1": 1.0, "volm:2": 1.0, "mute:0": False}
    backend.state["speakers"] = original.copy()
    executor = audio._SystemAudioExecutor(controller)
    monkeypatch.setattr(audio, "_SYSTEM", "Darwin")
    monkeypatch.setattr(audio, "_get_system_audio_executor", lambda: executor)
    try:
        session = audio.mute_system_audio(20)
        session.ready.result(timeout=2)
        assert backend.controls("speakers") == {"volm:1": pytest.approx(0.2), "volm:2": pytest.approx(0.2),
                                                "mute:0": False}
        audio.stop_recording_and_restore(None, session)
        executor.submit(lambda: None).result(timeout=2)
        assert backend.controls("speakers") == original
        assert not controller.path.exists()
    finally:
        executor.shutdown()


def test_partial_channel_mute_falls_back_to_volume(setup):
    backend, controller = setup
    backend.state["speakers"] = {"volm:1": 0.3125, "volm:2": 0.25, "mute:1": False}
    original = backend.controls("speakers")
    controller.begin(1)
    assert controller._silenced("speakers", backend.controls("speakers"))
    controller.end(1)
    assert backend.controls("speakers") == original


def test_failed_native_mute_falls_back_to_volume(setup):
    backend, controller = setup
    backend.failed.add(("speakers", "mute:0"))
    controller.begin(1)
    assert backend.state["speakers"]["volm:1"] == 0
    controller.end(1)
    assert backend.state["speakers"]["volm:1"] == 0.3125
    assert not controller.saved


def test_rapid_overlapping_and_duplicate_sessions_keep_first_snapshot(setup):
    backend, controller = setup
    original = backend.controls("speakers")
    controller.begin(1)
    controller.begin(1)
    controller.begin(2)
    controller.end(1)
    controller.end(1)
    assert backend.state["speakers"]["mute:0"] is True
    assert controller.saved["speakers"]["original"] == original
    controller.end(2)
    controller.begin(3)
    controller.end(2)  # delayed old callback cannot release generation 3
    assert backend.state["speakers"]["mute:0"] is True
    controller.end(3)
    assert backend.controls("speakers") == original


def test_device_change_and_aggregate_members_restore_each_original(setup):
    backend, controller = setup
    backend.state["aggregate"] = {}
    backend.state["headphones"] = {"volm:0": 0.15625, "mute:0": False}
    original = {uid: c.copy() for uid, c in backend.state.items()}
    controller.begin(1)
    backend.selected = "aggregate"
    backend.members = ["headphones"]
    controller.poll()
    assert backend.state["headphones"]["mute:0"] is True
    assert backend.state["speakers"]["mute:0"] is True
    controller.end(1)
    assert backend.state == original


def test_fixed_volume_without_controls_reports_and_skips(setup, capsys):
    backend, controller = setup
    backend.state["speakers"] = {}
    backend.apple_supported = False
    controller.begin(1)
    assert "cannot be silenced" in capsys.readouterr().out
    assert backend.calls == []
    controller.end(1)
    assert not controller.saved


def test_readonly_controls_do_not_count_as_success(setup, capsys):
    backend, controller = setup
    backend.readonly = {("speakers", k) for k in backend.state["speakers"]}
    backend.apple_supported = False
    controller.begin(1)
    assert "cannot be silenced" in capsys.readouterr().out
    assert not backend.calls
    controller.end(1)


def test_applescript_fallback_mutes_without_rounding_native_volume(setup):
    backend, controller = setup
    backend.failed = {("speakers", k) for k in backend.state["speakers"]}
    controller.begin(1)
    assert backend.apple == [31, True]
    assert backend.state["speakers"]["volm:1"] == 0.3125
    controller.end(1)
    assert backend.apple == [31, False]
    assert backend.state["speakers"]["volm:1"] == 0.3125
    assert not controller.saved


def test_fallback_for_previous_route_never_sets_new_route_volume(setup):
    backend, controller = setup
    backend.state["speakers"] = {}
    controller.begin(1)
    backend.state["hdmi"] = {}
    backend.selected = "hdmi"
    backend.apple = [70, False]
    controller.end(1)
    assert backend.apple == [70, False]
    assert "speakers" in controller.saved  # retained until that UID becomes current
    backend.selected = "speakers"
    backend.apple = [31, True]
    controller.recover()
    assert backend.apple == [31, False]
    assert not controller.saved


@pytest.mark.parametrize("poll_first", [False, True])
def test_user_volume_change_is_kept_but_owned_mute_released(setup, poll_first):
    backend, controller = setup
    controller.begin(1)
    backend.state["speakers"]["volm:1"] = 0.125
    backend.state["speakers"]["volm:2"] = 0.125
    if poll_first:
        controller.poll()
    controller.end(1)
    assert backend.state["speakers"] == {"volm:1": 0.125, "volm:2": 0.125, "mute:0": False}


def test_user_unmute_is_kept_and_not_reasserted(setup):
    backend, controller = setup
    controller.begin(1)
    backend.state["speakers"]["mute:0"] = False
    controller.poll()
    assert backend.state["speakers"]["mute:0"] is False
    controller.end(1)
    assert backend.state["speakers"]["mute:0"] is False


def test_user_volume_change_with_zero_volume_fallback_is_kept(setup):
    backend, controller = setup
    del backend.state["speakers"]["mute:0"]
    controller.begin(1)
    backend.state["speakers"]["volm:1"] = 0.1875
    backend.state["speakers"]["volm:2"] = 0.1875
    controller.end(1)
    assert backend.controls("speakers") == {"volm:1": 0.1875, "volm:2": 0.1875}


def test_snapshot_is_persisted_before_every_mutation(setup):
    backend, controller = setup
    def check_journal(uid, key, value):
        saved = json.loads(controller.path.read_text())["devices"][uid]
        assert saved["original"]["volm:1"] == 0.3125
        assert key in saved["expected"]
    backend.before_write = check_journal
    controller.begin(1)
    controller.end(1)


def test_journal_write_failure_never_mutes(setup, monkeypatch):
    backend, controller = setup
    def fail():
        raise OSError("disk full")
    with monkeypatch.context() as local:
        local.setattr(controller, "_persist", fail)
        with pytest.raises(OSError):
            controller.begin(1)
        assert backend.state["speakers"]["mute:0"] is False
        assert not backend.calls


def test_crash_recovery_uses_uid_not_transient_device_id(setup):
    backend, controller = setup
    controller.begin(1)
    # Simulate process death: release the advisory lock without running close().
    controller._journal_lock.close()
    replacement = audio._DuckingController(backend, controller.path)
    try:
        replacement.recover()
        assert backend.state["speakers"]["mute:0"] is False
        assert backend.state["speakers"]["volm:1"] == 0.3125
        assert not replacement.path.exists()
    finally:
        replacement.close()
        controller.saved.clear()
        controller.sessions.clear()


def test_disconnected_device_journal_survives_and_recovers_on_return(setup):
    backend, controller = setup
    controller.begin(1)
    disconnected = backend.state.pop("speakers")
    controller.end(1)
    assert controller.path.exists()
    backend.state["speakers"] = disconnected
    controller.recover()
    assert backend.state["speakers"]["mute:0"] is False
    assert not controller.path.exists()


def test_changed_control_layout_releases_the_journal_after_it_lasts(setup):
    # A Bluetooth output shows vmvc:0 while the microphone is open and volm:1/2 afterwards.
    backend, controller = setup
    backend.state["speakers"] = {"vmvc:0": 0.73, "mute:0": False}
    controller.begin(1)
    assert backend.state["speakers"]["mute:0"] is True
    backend.state["speakers"] = {"volm:1": 0.44, "volm:2": 0.44, "mute:0": True}
    controller.end(1)
    assert controller.path.exists() and backend.state["speakers"]["mute:0"] is True   # could be a passing relayout
    for _ in range(audio._LAYOUT_PATIENCE):
        controller._restore()
    assert backend.state["speakers"] == {"volm:1": 0.44, "volm:2": 0.44, "mute:0": False}
    assert not controller.saved and not controller.path.exists()
    controller.begin(2)                      # muting works on this route again
    assert backend.state["speakers"]["mute:0"] is True
    controller.end(2)
    assert backend.state["speakers"]["mute:0"] is False


def test_changed_layout_without_the_controls_we_changed_keeps_the_journal_quietly(setup):
    backend, controller = setup
    backend.state["speakers"] = {"vmvc:0": 0.73, "mute:0": False}
    controller.begin(1)
    backend.state["speakers"] = {"volm:1": 0.44, "volm:2": 0.44}      # the mute control is gone
    controller.end(1)
    for _ in range(audio._LAYOUT_PATIENCE + 3):
        controller._restore()
    assert "speakers" in controller.saved and controller.path.exists()
    reads = []
    backend.controls = lambda uid, _c=backend.controls: reads.append(uid) or _c(uid)
    controller._restore()
    assert len(reads) == 1                   # one look at the device, then nothing: no settle polling
    backend.state["speakers"] = {"vmvc:0": 0.73, "mute:0": True}      # the old layout is back
    controller._restore()
    assert backend.state["speakers"]["mute:0"] is False and not controller.saved


def test_disconnected_device_is_not_polled_again_until_it_returns(setup):
    backend, controller = setup
    controller.begin(1)
    gone = backend.state.pop("speakers")
    controller.end(1)
    reads = []
    real = backend.controls
    backend.controls = lambda uid: reads.append(uid) or real(uid)
    for _ in range(3):
        controller._restore()
    assert len(reads) == 3 and controller.path.exists()
    backend.state["speakers"] = gone
    controller._restore()
    assert backend.state["speakers"]["mute:0"] is False and not controller.path.exists()


def test_second_instance_cannot_recover_a_live_recording(setup):
    backend, controller = setup
    controller.begin(1)
    other = audio._DuckingController(backend, controller.path)
    with pytest.raises(BlockingIOError):
        other.recover()
    assert backend.state["speakers"]["mute:0"] is True
    controller.end(1)


@pytest.mark.parametrize("error", [False, True])
def test_restore_after_recorder_stop_error_or_cancel(setup, error):
    backend, controller = setup
    executor = audio._SystemAudioExecutor(controller)
    try:
        session = audio.AudioDuckingSession(executor, 1)
        session.ready.result(timeout=1)
        class Recorder:
            def stop(self):
                if error:
                    raise RuntimeError("stop failed")
                return None
        if error:
            with pytest.raises(RuntimeError, match="stop failed"):
                audio.stop_recording_and_restore(Recorder(), session)
        else:
            audio.stop_recording_and_restore(None, session)
        executor.submit(lambda: None).result(timeout=1)
        assert backend.state["speakers"]["mute:0"] is False
    finally:
        executor.shutdown()


def test_executor_orders_restore_before_next_begin_and_quit_waits(setup, monkeypatch):
    backend, controller = setup
    executor = audio._SystemAudioExecutor(controller)
    monkeypatch.setattr(audio, "_system_audio_executor", executor)
    monkeypatch.setattr(audio, "_get_system_audio_executor", lambda: executor)
    try:
        for _ in range(10):
            session = audio.mute_system_audio()
            session.restore()  # no waiting: exercise FIFO serialization
        executor.submit(lambda: None).result(timeout=3)
        assert backend.state["speakers"]["mute:0"] is False
        session = audio.mute_system_audio()
        session.ready.result(timeout=1)
        audio.shutdown_system_audio()
        audio.shutdown_system_audio()  # atexit after aboutToQuit is harmless
        assert not executor._thread.is_alive()
        assert backend.state["speakers"]["mute:0"] is False
        assert not controller.path.exists()
    finally:
        executor.shutdown()


def test_executor_monitors_route_without_blocking_qt(setup):
    backend, controller = setup
    executor = audio._SystemAudioExecutor(controller)
    try:
        session = audio.AudioDuckingSession(executor, 1)
        session.ready.result(timeout=1)
        backend.state["new"] = {"volm:0": 0.125, "mute:0": False}
        backend.selected = "new"
        deadline = time.monotonic() + 1
        while not backend.state["new"]["mute:0"] and time.monotonic() < deadline:
            time.sleep(0.01)
        assert backend.state["new"]["mute:0"] is True
        session.restore().result(timeout=1)
        assert backend.state["new"]["mute:0"] is False
    finally:
        executor.shutdown()


def test_submit_does_not_wait_for_blocked_os_calls():
    executor = audio._SystemAudioExecutor()
    blocker, started = threading.Event(), threading.Event()
    try:
        def blocked_job():
            started.set()
            blocker.wait(timeout=1)
        first = executor.submit(blocked_job)
        assert started.wait(timeout=0.5)
        t0 = time.perf_counter()
        second = executor.submit(lambda: None)
        assert time.perf_counter() - t0 < 0.05
        assert not second.done()
        blocker.set()
        first.result(timeout=1)
        second.result(timeout=1)
    finally:
        blocker.set()
        executor.shutdown()


def test_public_restore_does_not_acquire_controller_lock(setup, monkeypatch):
    backend, controller = setup
    executor = audio._SystemAudioExecutor(controller)
    monkeypatch.setattr(audio, "_get_system_audio_executor", lambda: executor)
    session = audio.mute_system_audio()
    session.ready.result(timeout=1)
    try:
        with controller.lock:
            t0 = time.perf_counter()
            future = audio.unmute_system_audio(session)
            assert time.perf_counter() - t0 < 0.05
            assert isinstance(future, Future)
        future.result(timeout=1)
        assert backend.state["speakers"]["mute:0"] is False
    finally:
        executor.shutdown()


def test_restore_when_disk_fills_after_mute(setup, monkeypatch):
    backend, controller = setup
    controller.begin(1)
    def full_disk():
        raise OSError("disk full")
    with monkeypatch.context() as local:
        local.setattr(controller, "_persist", full_disk)
        controller.end(1)
        assert backend.state["speakers"]["mute:0"] is False
        assert backend.state["speakers"]["volm:1"] == 0.3125


def test_exception_mid_duck_restores_every_touched_channel(setup, monkeypatch):
    backend, controller = setup
    del backend.state["speakers"]["mute:0"]
    original = backend.controls("speakers")
    write = backend.write
    def fail_second_channel(uid, key, value):
        if key == "volm:2" and value == 0:
            raise RuntimeError("driver disconnected")
        return write(uid, key, value)
    monkeypatch.setattr(backend, "write", fail_second_channel)
    with pytest.raises(RuntimeError, match="driver disconnected"):
        controller.begin(1)
    assert backend.controls("speakers") == original
    assert not controller.sessions
    assert not controller.path.exists()


def test_crash_mid_duck_restores_partial_write(setup):
    backend, controller = setup
    del backend.state["speakers"]["mute:0"]
    controller.begin(1)
    saved = controller.saved["speakers"]
    saved["applying"] = True
    # Simulate termination after channel 1 write but before channel 2 write.
    backend.state["speakers"]["volm:2"] = saved["original"]["volm:2"]
    controller._persist()
    controller._journal_lock.close()
    replacement = audio._DuckingController(backend, controller.path)
    try:
        replacement.recover()
        assert backend.state["speakers"] == saved["original"]
        assert not replacement.path.exists()
    finally:
        replacement.close()
        controller.saved.clear()
        controller.sessions.clear()


def test_crash_mid_restore_retries_remaining_channels(setup):
    backend, controller = setup
    del backend.state["speakers"]["mute:0"]
    controller.begin(1)
    saved = controller.saved["speakers"]
    saved["restoring"] = True
    backend.state["speakers"]["volm:1"] = saved["original"]["volm:1"]
    controller._persist()
    controller._journal_lock.close()
    replacement = audio._DuckingController(backend, controller.path)
    try:
        replacement.recover()
        assert backend.state["speakers"] == saved["original"]
        assert not replacement.path.exists()
    finally:
        replacement.close()
        controller.saved.clear()
        controller.sessions.clear()


def test_failed_restore_of_one_device_still_restores_other_device(setup, monkeypatch):
    backend, controller = setup
    controller.begin(1)
    backend.state["new"] = {"volm:0": 0.25, "mute:0": False}
    backend.selected = "new"
    controller.poll()
    write = backend.write
    def fail_first_device(uid, key, value):
        if uid == "speakers" and value is False:
            raise RuntimeError("broken driver")
        return write(uid, key, value)
    with monkeypatch.context() as local:
        local.setattr(backend, "write", fail_first_device)
        controller.end(1)
        assert backend.state["new"]["mute:0"] is False
        assert "speakers" in controller.saved
    controller.recover()
    assert backend.state["speakers"]["mute:0"] is False
    assert not controller.saved


def test_restore_readback_failure_retains_journal_even_after_user_volume_change(setup, monkeypatch):
    backend, controller = setup
    controller.begin(1)
    backend.state["speakers"]["volm:1"] = 0.25
    backend.state["speakers"]["volm:2"] = 0.25
    write = backend.write
    def ignored_unmute(uid, key, value):
        if key == "mute:0" and value is False:
            return True  # driver accepts a write but does not apply it
        return write(uid, key, value)
    with monkeypatch.context() as local:
        local.setattr(backend, "write", ignored_unmute)
        controller.end(1)
        assert controller.path.exists()
    controller.recover()
    assert backend.state["speakers"]["mute:0"] is False
    assert backend.state["speakers"]["volm:1"] == 0.25
    assert not controller.path.exists()


def test_crash_recovery_preserves_user_volume_adjustment(setup):
    backend, controller = setup
    controller.begin(1)
    backend.state["speakers"]["volm:1"] = 0.25
    backend.state["speakers"]["volm:2"] = 0.25
    controller._journal_lock.close()
    replacement = audio._DuckingController(backend, controller.path)
    try:
        replacement.recover()
        assert backend.state["speakers"] == {"volm:1": 0.25, "volm:2": 0.25, "mute:0": False}
    finally:
        replacement.close()
        controller.saved.clear()
        controller.sessions.clear()


def test_unused_virtual_outputs_are_never_mutated(setup):
    backend, controller = setup
    backend.state["teams"] = {"volm:0": 0.0, "mute:0": True}
    backend.state["wemeet"] = {"volm:0": 0.0, "mute:0": True}
    controller.begin(1)
    controller.end(1)
    assert all(c[0] not in ("teams", "wemeet") for c in backend.calls)
    assert backend.state["teams"] == {"volm:0": 0.0, "mute:0": True}
    assert backend.state["wemeet"] == {"volm:0": 0.0, "mute:0": True}


def test_unused_virtual_output_is_restored_when_it_becomes_default(setup):
    backend, controller = setup
    backend.state["teams"] = {"volm:0": 0.375, "mute:0": False}
    controller.begin(1)
    backend.selected = "teams"
    controller.poll()
    assert backend.state["teams"]["mute:0"] is True
    controller.end(1)
    assert backend.state["teams"] == {"volm:0": 0.375, "mute:0": False}


def test_cancelled_future_never_discards_restore_or_kills_worker(setup):
    backend, controller = setup
    executor = audio._SystemAudioExecutor(controller)
    blocker, started = threading.Event(), threading.Event()
    try:
        session = audio.AudioDuckingSession(executor, 1)
        session.ready.result(timeout=1)
        def block():
            started.set()
            blocker.wait(timeout=1)
        executor.submit(block)
        assert started.wait(timeout=0.5)
        restore_result = session.restore()
        assert restore_result.cancel()
        blocker.set()
        executor.submit(lambda: None).result(timeout=1)
        assert backend.state["speakers"]["mute:0"] is False
        assert executor._thread.is_alive()
    finally:
        blocker.set()
        executor.shutdown()


def test_user_volume_change_during_mute_write_is_preserved(setup):
    backend, controller = setup
    def user_changes_volume(uid, key, value):
        if key == "mute:0" and value is True:
            backend.state[uid]["volm:1"] = 0.125
            backend.state[uid]["volm:2"] = 0.125
    backend.before_write = user_changes_volume
    controller.begin(1)
    controller.end(1)
    assert backend.state["speakers"] == {"volm:1": 0.125, "volm:2": 0.125, "mute:0": False}


def test_master_with_readonly_channel_mirrors_restores_exactly(setup, monkeypatch):
    backend, controller = setup
    backend.state["speakers"] = {"volm:0": 0.3125, "volm:1": 0.3125, "volm:2": 0.3125}
    backend.readonly = {("speakers", "volm:1"), ("speakers", "volm:2")}
    write = backend.write
    def master_write(uid, key, value):
        result = write(uid, key, value)
        if result and key == "volm:0":
            backend.state[uid]["volm:1"] = value
            backend.state[uid]["volm:2"] = value
        return result
    monkeypatch.setattr(backend, "write", master_write)
    controller.begin(1)
    assert backend.state["speakers"]["volm:1"] == 0.0
    controller.end(1)
    assert backend.state["speakers"] == {"volm:0": 0.3125, "volm:1": 0.3125, "volm:2": 0.3125}
    assert not controller.saved


def test_route_switch_inside_applescript_call_has_a_durable_native_snapshot(setup, monkeypatch):
    backend, controller = setup
    backend.state["speakers"] = {}  # must use global AppleScript fallback
    backend.state["new"] = {"volm:0": 0.5, "mute:0": False}
    def switch_and_mute(muted):
        # The switch happens after the caller's default check, inside the OS call.
        persisted = json.loads(controller.path.read_text())["devices"]
        assert persisted["new"]["original"]["mute:0"] is False
        backend.selected = "new"
        backend.apple = [50, muted]
        backend.state["new"]["mute:0"] = muted
        return True
    monkeypatch.setattr(backend, "apple_mute", switch_and_mute)
    controller.begin(1)
    assert backend.state["new"]["mute:0"] is True
    controller.end(1)
    assert backend.state["new"] == {"volm:0": 0.5, "mute:0": False}
    assert not any(c[:2] == ("apple", "volume") for c in backend.calls)
    # AppleScript-only original output is deferred safely until it is current.
    backend.selected = "speakers"
    backend.apple = [31, False]
    controller.recover()
    assert not controller.saved


def test_global_fallback_skips_when_alternate_route_cannot_be_snapshotted(setup, capsys):
    backend, controller = setup
    backend.state["speakers"] = {}
    backend.state["hdmi"] = {}  # no way to snapshot its hidden AppleScript mute
    controller.begin(1)
    assert "alternate output mute state is unreadable" in capsys.readouterr().out
    assert not backend.calls
    controller.end(1)
    assert not controller.saved


def test_crash_inside_global_mute_recovers_readonly_new_route(setup, monkeypatch):
    backend, controller = setup
    backend.state["speakers"] = {}
    backend.state["new"] = {"volm:0": 0.5, "mute:0": False}
    backend.readonly.add(("new", "mute:0"))
    def crash_inside_script(muted):
        backend.selected = "new"
        backend.apple = [50, muted]
        backend.state["new"]["mute:0"] = muted
        if muted:
            raise KeyboardInterrupt("simulated process termination")
        return True
    monkeypatch.setattr(backend, "apple_mute", crash_inside_script)
    # A killed process does not execute its exception/finally cleanup.
    monkeypatch.setattr(controller, "_restore", lambda: None)
    with pytest.raises(KeyboardInterrupt):
        controller.begin(1)
    controller._journal_lock.close()
    replacement = audio._DuckingController(backend, controller.path)
    try:
        replacement.recover()
        assert backend.state["new"] == {"volm:0": 0.5, "mute:0": False}
        assert "new" not in replacement.saved
        backend.selected = "speakers"
        backend.apple = [31, False]
        replacement.recover()
        assert not replacement.saved
    finally:
        replacement.close()
        controller.saved.clear()
        controller.sessions.clear()


class DelayedAudio(FakeAudio):
    """Accepted setters are not visible to getters until later reads."""
    def __init__(self, delay=6):
        super().__init__()
        self.delay = delay
        self.pending = []

    def write(self, uid, key, value):
        self.calls.append((uid, key, value))
        self.pending.append([self.delay, uid, key, value])
        return True

    def controls(self, uid):
        for item in list(self.pending):
            item[0] -= 1
            if item[0] <= 0:
                _, device, key, value = item
                self.state[device][key] = value
                self.pending.remove(item)
        return super().controls(uid)


def test_delayed_getter_never_overwrites_mute_intent_or_reports_early_ready(tmp_path):
    backend = DelayedAudio()
    controller = audio._DuckingController(backend, tmp_path / 'state.json')
    original = backend.controls('speakers')
    try:
        controller.begin(1)
        assert backend.controls('speakers')['mute:0'] is True
        assert controller.saved['speakers']['expected']['mute:0'] is True
        assert not controller.saved['speakers']['user_changed']
        controller.end(1)
        assert backend.controls('speakers') == original
        assert not any(item[2].startswith('mute:') for item in backend.pending)
        assert not controller.path.exists()
    finally:
        controller.close()


def test_accepted_but_ignored_mute_fails_ready_and_republishes_restore(setup, monkeypatch):
    backend, controller = setup
    write = backend.write
    def ignored_mute(uid, key, value):
        if key.startswith('mute:') and value is True:
            backend.calls.append((uid, key, value))
            return True
        return write(uid, key, value)
    monkeypatch.setattr(backend, 'write', ignored_mute)
    with pytest.raises(audio.AudioSilenceError):
        controller.begin(1)
    assert not controller.sessions
    assert not controller.saved
    assert ('speakers', 'mute:0', False) in backend.calls
    assert not any(key.startswith('volm:') and value == 0 for _, key, value in backend.calls)


def test_microphone_open_reset_is_reverified_before_capture(setup):
    backend, controller = setup
    controller.begin(1)
    controller.transition(1, 'open')
    backend.state['speakers']['mute:0'] = False
    controller.synchronize(1)
    assert backend.state['speakers']['mute:0'] is True
    assert not controller.saved['speakers']['user_changed']
    # Once graph verification finishes, a real user unmute wins again.
    backend.state['speakers']['mute:0'] = False
    controller.poll()
    assert controller.saved['speakers']['user_changed']
    controller.end(1)
    assert backend.state['speakers']['mute:0'] is False


@pytest.mark.parametrize('phase', ['open', 'close'])
def test_microphone_topology_reset_does_not_misclassify_user_change(setup, monkeypatch, phase):
    backend, controller = setup
    original = backend.controls('speakers')
    controller.begin(1)
    controller.transition(1, phase)
    read = backend.controls
    remaining = [6]
    def transient_controls(uid):
        if uid == 'speakers' and remaining[0]:
            remaining[0] -= 1
            # The real Mac transient: channels disappeared, master gain appeared.
            backend.state[uid] = {**original, 'mute:0': False,
                                  'volm:1': 0.4375, 'volm:2': 0.4375}
            return {'mute:0': False, 'vmvc:0': 0.7333333492279053}
        return read(uid)
    monkeypatch.setattr(backend, 'controls', transient_controls)
    controller.poll()
    assert not controller.saved['speakers']['user_changed']
    if phase == 'open':
        controller.synchronize(1)
        assert backend.controls('speakers') == {**original, 'mute:0': True}
        assert not controller.saved['speakers'].get('graph_reset')
    controller.end(1)
    assert backend.controls('speakers') == original
    assert not controller.path.exists()


def test_master_and_channel_mutes_all_release_after_mic_close_reset(setup):
    backend, controller = setup
    backend.state['speakers'].update({'mute:1': False, 'mute:2': False})
    original = backend.controls('speakers')
    controller.begin(1)
    controller.transition(1, 'close')
    # Getter says master is already clear; both channel mutes are still set.
    backend.state['speakers']['mute:0'] = False
    controller.end(1)
    assert backend.controls('speakers') == original
    assert all(('speakers', key, False) in backend.calls
               for key in ('mute:0', 'mute:1', 'mute:2'))


def test_restore_republishes_exact_gain_after_unmute_to_release_driver_latch(setup, monkeypatch):
    backend, controller = setup
    original = backend.controls('speakers')
    latched = [False]
    write = backend.write
    def latch_write(uid, key, value):
        if key == 'mute:0' and value is True:
            latched[0] = True
        elif key.startswith('volm:') and not backend.state[uid]['mute:0']:
            latched[0] = False  # volume-key-like publication releases hidden latch
        return write(uid, key, value)
    monkeypatch.setattr(backend, 'write', latch_write)
    controller.begin(1)
    controller.end(1)
    assert backend.controls('speakers') == original
    assert latched[0] is False
    unmute = backend.calls.index(('speakers', 'mute:0', False))
    assert backend.calls[unmute+1:] == [('speakers', 'volm:1', .3125),
                                       ('speakers', 'volm:2', .3125)]


def test_stale_journal_cannot_produce_ready_without_recovery(setup):
    backend, controller = setup
    controller.begin(1)
    backend.failed.add(('speakers', 'mute:0'))
    controller.end(1)
    assert controller.path.exists()
    with pytest.raises(audio.AudioSilenceError, match='restoration is still pending'):
        controller.begin(2)
    assert not controller.sessions
    assert controller.saved['speakers']['original']['volm:1'] == .3125
    backend.failed.clear()
    controller.begin(3)
    controller.end(3)
    assert backend.state['speakers']['mute:0'] is False


def test_stale_lock_file_alone_does_not_prevent_first_recording(setup):
    backend, controller = setup
    controller.path.with_suffix('.lock').write_bytes(b'old process')
    controller.begin(1)
    assert backend.state['speakers']['mute:0'] is True
    controller.end(1)
    assert not controller.path.exists()


def test_crash_with_unconfirmed_intent_republishes_even_original_getter(tmp_path):
    backend = DelayedAudio(delay=100)
    controller = audio._DuckingController(backend, tmp_path / 'state.json')
    controller._load()
    original = backend.controls('speakers')
    controller.saved['speakers'] = dict(original=original, expected={**original, 'mute:0': True},
                                       intent={'mute:0': True}, applying=True,
                                       apple_original=[31, False], apple_expected=[31, False],
                                       apple_owned=False, user_changed=False)
    controller._persist()
    controller._journal_lock.close()
    # Getter is still original, but an accepted mute was queued before the crash.
    backend.pending.append([2, 'speakers', 'mute:0', True])
    backend.delay = 2
    replacement = audio._DuckingController(backend, controller.path)
    try:
        replacement.recover()
        assert backend.controls('speakers') == original
        assert ('speakers', 'mute:0', False) in backend.calls
        assert not replacement.path.exists()
    finally:
        replacement.close()
        controller.saved.clear()
        controller.close()


def test_failed_microphone_mute_reassertion_keeps_previous_restore_ownership(setup, monkeypatch):
    backend, controller = setup
    original = backend.controls('speakers')
    controller.begin(1)
    controller.transition(1, 'open')
    backend.state['speakers']['mute:0'] = False
    write = backend.write
    def reject_reassertion(uid, key, value):
        if key == 'mute:0' and value is True:
            return False
        return write(uid, key, value)
    monkeypatch.setattr(backend, 'write', reject_reassertion)
    with pytest.raises(audio.AudioSilenceError):
        controller.synchronize(1)
    assert controller.saved['speakers']['intent']['mute:0'] is True
    controller.end(1)
    assert ('speakers', 'mute:0', False) in backend.calls
    assert backend.controls('speakers') == original
    assert not controller.path.exists()


@pytest.mark.parametrize("unavailable", [False, True])
def test_readback_wait_keeps_the_interval_even_when_poll_is_unavailable(monkeypatch, unavailable):
    calls = []

    class Poll:
        def poll(self, ms):
            calls.append(("poll", ms))
            if unavailable:
                raise OSError("unavailable")

    monkeypatch.setattr(audio, "_SYSTEM", "Darwin")
    monkeypatch.setattr(audio.select, "poll", Poll, raising=False)
    monkeypatch.setattr(audio.time, "sleep", lambda s: calls.append(("sleep", s)))
    audio._wait_for_readback()
    expected = [("poll", 20)]
    if unavailable:
        expected.append(("sleep", 0.02))
    assert calls == expected


def test_coarse_volume_steps_restore_after_unconfirmed_write(tmp_path):
    class SteppedOutput(FakeAudio):
        def write(self, uid, key, value):
            if key.startswith("volm:"):
                value = round(value * 16) / 16
            return super().write(uid, key, value)

    backend = SteppedOutput()
    backend.state["speakers"].update({"volm:1": 0.5, "volm:2": 0.5})
    original = backend.controls("speakers")
    controller = audio._DuckingController(backend, tmp_path / "audio-ducking.json")
    try:
        try:
            controller.begin(1, 20)
        except audio.AudioSilenceError:
            pass  # Refusing an unrepresentable target is fine if it rolls back.
        controller.end(1)
        assert backend.controls("speakers") == original
        assert not controller.path.exists()
    finally:
        controller.close()


def test_manual_change_after_delayed_layout_return_wins(tmp_path):
    backend = FakeAudio()
    controller = audio._DuckingController(backend, tmp_path / "audio-ducking.json")
    try:
        controller.begin(1, 20)
        controller.transition(1, "open")
        backend.state["speakers"] = {"vmvc:0": 0.7}
        controller.poll()
        controller.synchronize(1)  # original channels still unavailable
        backend.state["speakers"] = {"volm:1": 0.0625, "volm:2": 0.0625, "mute:0": False}
        controller.poll()
        backend.state["speakers"].update({"volm:1": 0.25, "volm:2": 0.25})
        manual = backend.controls("speakers")
        controller.poll()
        controller.end(1)
        assert backend.controls("speakers") == manual
        assert not controller.path.exists()
    finally:
        controller.close()


def test_default_playback_is_muted_and_malformed_levels_do_not_opt_in():
    from thundertalk.core.settings import DEFAULTS
    for settings in (None, {}, DEFAULTS, {"recording_volume_percent": 0}, {"recording_volume_percent": 35},
                     {"recording_volume_percent": False}, {"recording_volume_percent": "100"}):
        assert audio.recording_volume(settings) == 0


def test_manual_change_while_the_hardware_is_settling_is_preserved(setup, monkeypatch):
    backend, controller = setup
    settle = controller._settled

    def adjust(uid, *args, **kwargs):
        if kwargs.get("original_gains"):
            backend.state[uid]["volm:1"] = 0.1875
        return settle(uid, *args, **kwargs)

    monkeypatch.setattr(controller, "_settled", adjust)
    with pytest.raises(audio.AudioSilenceError):
        controller.begin(1, 20)
    assert backend.controls("speakers") == {"volm:1": 0.1875, "volm:2": 0.3125, "mute:0": False}
    assert not controller.path.exists()


# The actual order on a Bose speaker: stereo passes its first readback,
# then ~200 ms after mic open the same UID publishes a muted mono control.
_STEREO = {"volm:1": .375, "volm:2": .375, "mute:0": False}
_CALL = {"volm:0": .7333333492279053, "mute:0": True}


def _profile(backend, controls):
    backend.state["speakers"] = controls.copy()
    backend.channel_counts["speakers"] = 1 if "volm:0" in controls else 2


def _bose(setup, percent, *, muted=False):
    backend, ctrl = setup
    backend.is_bluetooth = lambda uid: uid == "speakers"
    _profile(backend, {**_STEREO, "mute:0": muted})
    ctrl.begin(1, percent)
    ctrl.transition(1, "open")
    ctrl.synchronize(1)
    return backend, ctrl, backend.controls("speakers")


@pytest.mark.parametrize("percent", [10, 50, 70, 90])
def test_bluetooth_call_change_after_first_verification(setup, percent):
    backend, ctrl, stereo = _bose(setup, percent)
    _profile(backend, _CALL)
    ctrl.poll()
    assert backend.controls("speakers") == {"mute:0": False, "volm:0": pytest.approx(.375 * percent / 100)}
    assert [k for _, k, _ in backend.calls[-2:]] == ["volm:0", "mute:0"]
    writes = list(backend.calls)
    ctrl.poll()
    assert backend.calls == writes
    ctrl.transition(1, "close")
    ctrl.end(1)
    assert backend.controls("speakers") == _CALL
    assert [k for _, k, _ in backend.calls[-2:]] == ["mute:0", "volm:0"]
    _profile(backend, stereo)
    ctrl._restore()
    assert backend.controls("speakers") == _STEREO
    assert not ctrl.path.exists()


@pytest.mark.parametrize("kind", ["muted", "readonly", "reject", "quiet", "not-bt", "manual", "closing", "rerouted"])
def test_bluetooth_never_unmute_without_authority_and_reduced_gain(setup, kind):
    backend, ctrl, stereo = _bose(setup, 70, muted=kind == "muted")
    if kind == "readonly":
        backend.readonly.add(("speakers", "volm:0"))
    if kind == "reject":
        backend.failed.add(("speakers", "volm:0"))
    if kind == "not-bt":
        backend.is_bluetooth = lambda uid: False
    if kind == "manual":
        backend.state["speakers"]["mute:0"] = True
        ctrl.poll()
    if kind == "closing":
        ctrl.transition(1, "close")
    if kind == "rerouted":
        backend.selected = "other"
        backend.state["other"] = {"mute:0": True, "volm:0": .55}
    mono = {**_CALL, "volm:0": 0.0 if kind == "quiet" else _CALL["volm:0"]}
    _profile(backend, mono)
    ctrl.poll()
    ctrl.poll()
    assert backend.controls("speakers") == mono
    assert ("speakers", "mute:0", False) not in backend.calls
    _profile(backend, stereo)
    ctrl.end(1)


def test_bluetooth_manual_call_mute_and_volume_win(setup):
    backend, ctrl, stereo = _bose(setup, 70)
    _profile(backend, _CALL)
    ctrl.poll()
    assert not backend.controls("speakers")["mute:0"]
    manual = {"volm:0": .15, "mute:0": True}
    _profile(backend, manual)
    ctrl.poll()
    ctrl.end(1)
    assert backend.controls("speakers") == manual
    _profile(backend, stereo)
    ctrl._restore()
    assert backend.controls("speakers") == _STEREO
    assert not ctrl.path.exists()


def test_bluetooth_default_mute_keeps_call_silent_and_restores_it(setup):
    backend, ctrl, stereo = _bose(setup, 0)
    mono = {**_CALL, "mute:0": False}
    _profile(backend, mono)
    ctrl.poll()
    assert backend.controls("speakers")["mute:0"]
    ctrl.end(1)
    assert backend.controls("speakers") == mono
    _profile(backend, stereo)
    ctrl._restore()
    assert backend.controls("speakers") == _STEREO
    assert not ctrl.path.exists()


def test_bluetooth_already_in_call_only_uses_a_valid_pre_open_snapshot(setup, monkeypatch):
    backend, ctrl = setup
    backend.is_bluetooth = lambda uid: uid == "speakers"
    executor = audio._SystemAudioExecutor(ctrl)
    monkeypatch.setattr(audio, "_SYSTEM", "Darwin")
    monkeypatch.setattr(audio, "_system_audio_executor", executor)
    try:
        _profile(backend, _STEREO)
        prior = audio.playback_before_mic()
        assert prior.result(timeout=1) == ("speakers", _STEREO)
        assert not backend.calls
        _profile(backend, _CALL)
        session = audio.mute_system_audio(50, before_open=prior)
        session.ready.result(timeout=1)
        assert backend.controls("speakers") == {"volm:0": .1875, "mute:0": False}
        session.microphone_transition("close")
        session.restore().result(timeout=1)
        assert backend.controls("speakers") == _CALL
        assert not ctrl.path.exists()
        session = audio.mute_system_audio(50)
        session.ready.result(timeout=1)
        assert backend.controls("speakers") == _CALL
        session.restore().result(timeout=1)
    finally:
        executor.shutdown()


def test_bluetooth_interrupted_call_recovery_does_not_raise_gain_before_remuting(setup):
    backend, ctrl, stereo = _bose(setup, 50)
    _profile(backend, _CALL)
    ctrl.poll()
    assert not backend.controls("speakers")["mute:0"]
    ctrl._journal_lock.close()
    replacement = audio._DuckingController(backend, ctrl.path)
    try:
        backend.failed.add(("speakers", "mute:0"))
        replacement.recover()
        assert backend.controls("speakers")["volm:0"] == .1875
        assert ctrl.path.exists()
        backend.failed.clear()
        replacement.recover()
        assert backend.controls("speakers") == _CALL
        _profile(backend, stereo)
        replacement.recover()
        assert backend.controls("speakers") == _STEREO
        assert not ctrl.path.exists()
    finally:
        ctrl._calls.clear()
        ctrl.sessions.clear()
        ctrl.saved.clear()
        replacement.close()


def test_bluetooth_manual_stereo_change_while_call_profile_is_missing_is_preserved(setup):
    backend, ctrl, stereo = _bose(setup, 50)
    _profile(backend, _CALL)
    ctrl.poll()
    ducked = backend.controls("speakers")
    manual = {**stereo, "volm:1": .15}
    _profile(backend, manual)
    ctrl.end(1)
    assert backend.controls("speakers") == {**_STEREO, "volm:1": .15}
    assert ctrl.path.exists()
    _profile(backend, ducked)
    ctrl.recover()
    assert backend.controls("speakers") == _CALL
    assert not ctrl.path.exists()


def test_bluetooth_rejected_unmute_rolls_back_and_does_not_keep_retrying(setup):
    backend, ctrl, stereo = _bose(setup, 50)
    _profile(backend, _CALL)
    backend.failed.add(("speakers", "mute:0"))
    ctrl.poll()
    assert backend.controls("speakers") == _CALL
    calls = backend.calls.copy()
    ctrl.poll()
    assert backend.calls == calls
    _profile(backend, stereo)
    ctrl.end(1)
    assert backend.controls("speakers") == _STEREO
    assert not ctrl.path.exists()


def test_bluetooth_waits_out_late_system_gain_before_unmuting(setup, monkeypatch):
    backend, ctrl, stereo = _bose(setup, 50)
    _profile(backend, _CALL)
    monkeypatch.setattr(audio, "_CALL_SETTLE_S", .55)
    ctrl.poll()
    assert backend.controls("speakers") == _CALL
    assert not [w for w in backend.calls if w[1] in ("volm:0", "mute:0")]
    # On the actual speaker, writes at this point were replaced by the
    # saved 73% gain. Model the delayed notification without sleeping.
    _profile(backend, _CALL)
    ctrl._call_pending = (time.monotonic() - .1, _CALL)
    ctrl.poll()
    assert backend.controls("speakers") == {"volm:0": .1875, "mute:0": False}
    ctrl.end(1)
    assert backend.controls("speakers") == _CALL
    _profile(backend, stereo)
    ctrl._restore()
    assert backend.controls("speakers") == _STEREO


def test_bluetooth_second_recording_inside_profile_release_uses_original_gain(setup):
    backend, ctrl, stereo = _bose(setup, 50)
    _profile(backend, _CALL)
    ctrl.poll()
    ctrl.end(1)
    assert backend.controls("speakers") == _CALL
    ctrl.begin(2, 70)
    assert backend.controls("speakers") == {"mute:0": False, "volm:0": pytest.approx(.2625)}
    ctrl.end(2)
    assert backend.controls("speakers") == _CALL
    _profile(backend, stereo)
    ctrl._restore()
    assert backend.controls("speakers") == _STEREO
    assert not ctrl.path.exists()
