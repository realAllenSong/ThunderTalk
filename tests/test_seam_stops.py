"""A long take is cut at pauses; the recognizer ends each piece with a full stop, also in the middle of a sentence."""
import pytest

from thundertalk.core.dictation import join_chunks


@pytest.mark.parametrize("left, right, want", [
    ("发到Twitter上去的时候要。", "一个成品", "发到Twitter上去的时候要一个成品"),
    ("这个source的这一个。", "笔记里面", "这个source的这一个笔记里面"),
    ("你得给。", "给用户一些选项", "你得给用户一些选项"),
    ("dev tools 和。", "Playwright CLI", "dev tools 和Playwright CLI"),
    ("我觉得挺好，但是。", "没有做到完美", "我觉得挺好，但是，没有做到完美"),
    ("它直接是一个。", "我从日历里面跳转", "它直接是一个，我从日历里面跳转"),
    ("It is good because.", "We tested it", "It is good because, We tested it"),
])
def test_a_stop_in_the_middle_goes(left, right, want):
    assert join_chunks(left, right, overlap=False) == want


@pytest.mark.parametrize("left, right", [
    ("这是其中一个。", "下一个是设置"), ("暂时不需要。", "语音可以"), ("我觉得可以。", "下一步"), ("东西还存在。", "雨停了"), ("温度很平和。", "天气好"), ("你说的是这个。", "我再看"), ("And so on...", "Next"), ("请不让。", "他进来"),
    ("先这样吧！", "一个成品"), ("成就。", "很大"),
])
def test_a_real_end_stays(left, right):
    assert join_chunks(left, right, overlap=False).startswith(left)


def test_the_last_piece_is_left_alone():
    assert join_chunks("我只要一个。", "", overlap=False) == "我只要一个。"
