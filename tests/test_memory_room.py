"""Swap-aware memory admission (dialogue): RAM + swap counted like Rosetta's "safe to use"."""
import pytest
from thundertalk.core import memory_policy, music_process, dialogue
from thundertalk.core.music_process import MusicError

GB = 1024


@pytest.fixture
def mac(monkeypatch):
    state = dict(free=55, swap=0, pressure=1)
    monkeypatch.setattr(memory_policy, "free_percent", lambda: state["free"])
    monkeypatch.setattr(memory_policy, "swap_used_mb", lambda: state["swap"])
    monkeypatch.setattr(memory_policy, "pressure_level", lambda: state["pressure"])
    monkeypatch.setattr(music_process, "_release_gpu", lambda: True)
    return state


def test_room_counts_ram_and_half_ram_of_swap(mac):
    # 36 GB Mac, 55 % free, no swap: 36 + 18 - 16.2 = 37.8 GB
    assert memory_policy.room_mb(36 * GB) == pytest.approx(37.8 * GB, abs=2)
    mac["swap"] = 8 * GB                      # swap in use counts as used
    assert memory_policy.room_mb(36 * GB) == pytest.approx(29.8 * GB, abs=2)
    mac["swap"] = 25 * GB                     # the budget never falls below the swap in use
    assert memory_policy.room_mb(36 * GB) == pytest.approx(36 * GB + 25 * GB - 16.2 * GB - 25 * GB, abs=2)


def test_room_unknown_without_gauge(mac):
    mac["free"] = None
    assert memory_policy.room_mb(36 * GB) is None


def test_dialogue_starts_where_the_ram_only_rule_refused(mac):
    """The 2026-12-21 case: 55 % free on a 36 GB Mac (browser open) refused a 19 GB dialogue."""
    with pytest.raises(MusicError):
        music_process.admit(dialogue.RAM_NEED_MB, 36 * GB)                  # old RAM-only rule
    music_process.admit(dialogue.RAM_NEED_MB, 36 * GB, swap_ok=True)        # counts swap: starts


def test_swap_aware_admit_still_refuses_when_room_is_short(mac):
    mac["free"], mac["swap"] = 20, 14 * GB    # room = 36 + 18 - 28.8 - 14 = 11.2 GB
    with pytest.raises(MusicError) as e:
        music_process.admit(dialogue.RAM_NEED_MB, 36 * GB, swap_ok=True)
    assert e.value.code == "music:memory:20"


def test_swap_aware_admit_refuses_at_critical_pressure(mac):
    mac["pressure"] = memory_policy.PRESSURE_CRITICAL
    with pytest.raises(MusicError):
        music_process.admit(dialogue.RAM_NEED_MB, 36 * GB, swap_ok=True)


def test_admission_follows_room_on_any_size(mac):
    # 16 GB Mac (dialogue itself is offered only from 32 GB): 90 % free -> 22.4 GB room, starts;
    # 55 % free -> 16.8 GB room, waits.
    mac["free"] = 90
    music_process.admit(dialogue.RAM_NEED_MB, 16 * GB, swap_ok=True)
    mac["free"] = 55
    with pytest.raises(MusicError):
        music_process.admit(dialogue.RAM_NEED_MB, 16 * GB, swap_ok=True)


def test_only_dialogue_switches_to_swap_aware_rules():
    assert music_process.MusicProcess.swap_ok is False
    assert dialogue._process_class().swap_ok is True
