"""Silent launch: no window at login, always a window when the user (or an installer) opens the app."""
import sys
import time

import pytest

from thundertalk.core import launch

READY = {"silent_launch": True, "onboarding_done": True, "active_model_id": "m", "last_run_version": "1"}


@pytest.mark.parametrize("marked,after_login,last_start,autostart,want", [
    (True, 9999, 0, False, True),            # macOS says it is a login item, however late
    (False, 20, -500, True, True),           # brought back after a restart, without the mark
    (False, 20, -500, False, False),         # not set to open at login: the user opened it
    (False, 100, 30, True, False),           # second start since the login: installer, update, the user
    (False, 900, -500, True, False),         # long after the login
])
def test_who_opened_it(marked, after_login, last_start, autostart, want):
    login = 1_000_000.0
    assert launch.by_login(marked, login + after_login, login, login + last_start, autostart) is want


def test_no_login_time_never_hides_the_window():
    assert launch.by_login(False, 1000.0, 0.0, 0.0, True) is False


@pytest.mark.parametrize("change,want", [({}, True), ({"silent_launch": False}, False),
                                         ({"onboarding_done": False}, False), ({"active_model_id": ""}, False),
                                         ({"last_run_version": "0"}, False)])
def test_the_window_stays_away_only_when_nothing_needs_the_user(change, want):
    assert launch.stays_quiet({**READY, **change}, True, "1") is want
    assert launch.stays_quiet({**READY, **change}, False, "1") is False


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS")
def test_macos_own_mark_is_read():
    from Foundation import NSAppleEventDescriptor
    four = lambda b: int.from_bytes(b, "big")                             # noqa: E731

    def opened(mark):
        e = NSAppleEventDescriptor.appleEventWithEventClass_eventID_targetDescriptor_returnID_transactionID_(
            four(b"aevt"), four(b"oapp"), None, -1, 0)
        if mark:
            e.setParamDescriptor_forKeyword_(NSAppleEventDescriptor.descriptorWithEnumCode_(four(mark)), four(b"prdt"))
        return launch._marked_as_login_item(e)
    assert opened(b"lgit") is True and opened(b"svcl") is False and opened(None) is False


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS")
def test_login_time_is_in_the_past():
    assert 0 <= launch.login_time() < time.time()


def test_the_answer_comes_once(qapp):
    got = []
    keep = launch.when_launched(got.append, wait_ms=50)
    end = time.time() + 0.4
    while time.time() < end:
        qapp.processEvents()
    assert got == [False], keep
