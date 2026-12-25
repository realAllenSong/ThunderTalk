"""Numbers in English text, spelled out for a TTS front end that would otherwise read them in another language.

Kokoro's sherpa-onnx front end applies the Chinese number, date and phone rules (number-zh.fst …) to every input, so
"1889" in an English sentence came out as "yi ba ba jiu". English text is spelled out here first, the way a person
reads it aloud:

    1889 -> eighteen eighty-nine        (a year: 1100-1999, 2010-2099)      2005 -> two thousand five
    5,523 / 5523 -> five thousand five hundred twenty-three                 391 -> three hundred ninety-one
    3.14 -> three point one four        42% -> forty-two percent            $5 -> five dollars, $2.50 -> two dollars fifty
    1st / 22nd -> first / twenty-second 3:45 -> three forty-five            9:05 -> nine oh five
    long digit strings (order and phone numbers, 7+ digits) -> digit by digit
"""
from __future__ import annotations

import re

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SCALES = [(10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")]
_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
        "twelve": "twelfth"}
_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


def cardinal(n: int) -> str:
    if n < 0:
        return "minus " + cardinal(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("-" + _ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return _ONES[n // 100] + " hundred" + (" " + cardinal(n % 100) if n % 100 else "")
    for size, name in _SCALES:
        if n >= size:
            return cardinal(n // size) + " " + name + (" " + cardinal(n % size) if n % size else "")
    return str(n)


def ordinal(n: int) -> str:
    words = cardinal(n)
    head, sep, last = words.rpartition(" ") if " " in words else ("", "", words)
    pre, dash, tail = last.rpartition("-")
    tail = _ORD.get(tail) or (tail[:-1] + "ieth" if tail.endswith("y") else tail + "th")
    return head + sep + pre + dash + tail


def year(n: int) -> str:
    if 2000 <= n <= 2009:
        return cardinal(n)
    hi, lo = divmod(n, 100)
    if lo == 0:
        return cardinal(hi) + " hundred"
    return cardinal(hi) + " " + ("oh " + _ONES[lo] if lo < 10 else cardinal(lo))


def digits(s: str) -> str:
    return " ".join(_ONES[int(c)] for c in s)


def _number(raw: str, *, as_year_ok: bool = True) -> str:
    plain = raw.replace(",", "")
    if "." in plain:
        whole, frac = plain.split(".", 1)
        return (cardinal(int(whole)) if whole else "zero") + " point " + digits(frac)
    if "," not in raw and (len(plain) >= 7 or (plain.startswith("0") and len(plain) > 1)):
        return digits(plain)                         # an id, a phone or order number: read digit by digit
    n = int(plain)
    if as_year_ok and "," not in raw and len(plain) == 4 and (1100 <= n <= 1999 or 2000 <= n <= 2099):
        return year(n)
    return cardinal(n)


_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_PATTERNS = [
    (re.compile(r"\$(" + _NUM + r")"), lambda m: _money(m.group(1))),
    (re.compile(r"\b(\d{1,2}):(\d{2})\b"), lambda m: _clock(int(m.group(1)), int(m.group(2)))),
    (re.compile(r"\b(\d+)(st|nd|rd|th)\b", re.I), lambda m: ordinal(int(m.group(1)))),
    (re.compile(r"(" + _NUM + r")\s?%"), lambda m: _number(m.group(1), as_year_ok=False) + " percent"),
    (re.compile(r"(?<![\w.])(" + _NUM + r")(?![\w])"), lambda m: _number(m.group(1))),
]


def _money(raw: str) -> str:
    plain = raw.replace(",", "")
    whole, _, cents = plain.partition(".")
    out = cardinal(int(whole)) + (" dollar" if whole == "1" else " dollars")
    if cents and int(cents[:2].ljust(2, "0")):
        out += " " + cardinal(int(cents[:2].ljust(2, "0")))
    return out


def _clock(h: int, m: int) -> str:
    if m == 0:
        return cardinal(h) + " o'clock"
    return cardinal(h) + " " + ("oh " + _ONES[m] if m < 10 else cardinal(m))


# ── words a speech model misreads ──
_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50}
_ROMAN_OK = re.compile(r"(?!L?$)(?:XL|L?X{0,3})(?:IX|IV|V?I{0,3})")         # 1-89, never a bare L
# "Chapter IV" -> four. A lone "I" counts only before punctuation or the end ("Part I liked" is not a numeral).
_NUMBERED = re.compile(r"\b(Chapter|Part|Section|Volume|Vol\.|Act|Scene|Book|Phase|Stage|Appendix|Article|Title|Type|Class|"
                       r"Level|Grade|Tier|Figure|World War|Super Bowl)\s+([IVXL]+)\b(?!['’.-]\w)")
# "Henry VIII" -> the eighth: names of kings, queens, popes and emperors only, and never a lone "I".
_RULER = re.compile(r"\b(Henry|Louis|Elizabeth|George|Edward|Charles|William|James|Richard|Philip|Napoleon|Catherine|"
                    r"Frederick|Peter|Nicholas|Alexander|Ferdinand|Francis|Leopold|Ramesses|Ptolemy|John Paul|Benedict|Pius|"
                    r"Leo|Gregory|Innocent|Clement|Urban)\s+([IVXL]+)\b(?!-\w)")
_CODE = re.compile(r"\b((?:code|pin|otp|passcode)(?:\s+is|\s+was|:)?\s+)(\d{4,6})\b(?![,.:]\d)", re.I)
_SPOON = re.compile(r"(?<=\d)\s?(tsp|tbsp)\b\.?(?=\s+[a-z])|(?<=\d)\s?(tsp|tbsp)\b")
_WORDS = ((re.compile(r"\be\.g\.,?(?=\s)", re.I), "for example,"), (re.compile(r"\bi\.e\.,?(?=\s)", re.I), "that is,"),
          (re.compile(r"(?<=\d)\s?fps\b", re.I), " frames per second"),
          (re.compile(r"\bApt\.?(?=\s*#?\d)"), "Apartment"), (re.compile(r"(?<![\w&])#(?=[A-Z]{0,3}\d)"), "number "))


def _roman(s: str) -> int:
    v = [_ROMAN[c] for c in s]
    return sum(-a if a < b else a for a, b in zip(v, v[1:] + [0]))


def _numbered(m: re.Match) -> str:
    if not _ROMAN_OK.fullmatch(m.group(2)) or (m.group(2) == "I" and re.match(r"\s+\w", m.string[m.end():])):
        return m.group(0)
    return m.group(1) + " " + cardinal(_roman(m.group(2)))


def _spoon(m: re.Match) -> str:
    before = m.string[:m.start()]
    one = re.search(r"(?:^|\s)1$", before) or re.search(r"(?:^|\s)\d+/\d+$", before)
    return " " + {"tsp": "teaspoon", "tbsp": "tablespoon"}[m.group(1) or m.group(2)] + ("" if one else "s")


def spell_words(text: str) -> str:
    """English abbreviations, Roman numerals and one-time codes the way a person says them; the rest is left alone."""
    if not text or _CJK.search(text):
        return text
    for rx, words in _WORDS:
        text = rx.sub(words, text)
    text = _NUMBERED.sub(_numbered, text)
    text = _RULER.sub(lambda m: m.group(0) if m.group(2) == "I" or not _ROMAN_OK.fullmatch(m.group(2)) else
                      m.group(1) + " the " + ordinal(_roman(m.group(2))), text)
    text = _CODE.sub(lambda m: m.group(1) + digits(m.group(2)), text)
    return _SPOON.sub(_spoon, text)


def has_cjk(text: str) -> bool:
    return bool(_CJK.search(text))


def spell_numbers(text: str) -> str:
    """English text with its numbers in words; text with any CJK in it is returned unchanged (the zh rules fit it)."""
    if not text or not any(c.isdigit() for c in text) or _CJK.search(text):
        return text
    for rx, fn in _PATTERNS:
        text = rx.sub(fn, text)
    return text
