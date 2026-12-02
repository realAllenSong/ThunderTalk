import pytest

from thundertalk.core.tts_backends.en_numbers import cardinal, ordinal, spell_numbers, year


@pytest.mark.parametrize("text,want", [
    ("It was finished in 1889, for the World's Fair.", "It was finished in eighteen eighty-nine, for the World's Fair."),
    ("Order 5523 is cancelled.", "Order five thousand five hundred twenty-three is cancelled."),
    ("17 times 23 is 391.", "seventeen times twenty-three is three hundred ninety-one."),
    ("no earlier than December 10, 2026", "no earlier than December ten, twenty twenty-six"),
    ("in 2005 and 1900", "in two thousand five and nineteen hundred"),
    ("It costs $2.50, or $1.", "It costs two dollars fifty, or one dollar."),
    ("up 42% at 3:45, then 9:05", "up forty-two percent at three forty-five, then nine oh five"),
    ("the 1st and 22nd", "the first and twenty-second"),
    ("pi is 3.14", "pi is three point one four"),
    ("1,250,000 people", "one million two hundred fifty thousand people"),
    ("call 4155550123", "call four one five five five five zero one two three"),
    ("port 8765", "port eight thousand seven hundred sixty-five"),
])
def test_spell(text, want):
    assert spell_numbers(text) == want


def test_chinese_text_unchanged():
    assert spell_numbers("订单 5523 已取消") == "订单 5523 已取消"
    assert spell_numbers("no digits here") == "no digits here"


def test_words():
    assert cardinal(0) == "zero" and cardinal(101) == "one hundred one" and cardinal(-7) == "minus seven"
    assert ordinal(3) == "third" and ordinal(40) == "fortieth" and ordinal(112) == "one hundred twelfth"
    assert year(1905) == "nineteen oh five" and year(2026) == "twenty twenty-six"
