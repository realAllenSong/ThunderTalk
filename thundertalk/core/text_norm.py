"""Numbers, dates, money and units written out as words before a speech model that cannot read
digits itself.

LongCat-AudioDiT reads text as it is (its official code only lowercases it), and digits come out as
nonsense: measured on our test set, "2026年3月15日 … 302会议室" was spoken as "资管办届年3月甲戌日 …
半座半" and "March 15th, 2026, at 2:30 p.m. in room 302" as "March 10th at Elbedex in Rumbutto".
VoxCPM2 and IndexTTS normalise text themselves and do not need this.

wetext (WeNet text normalisation, Apache-2.0, already shipped for IndexTTS) does the work; a small
pre-pass keeps product names readable: "RTX 4090" → "RTX forty ninety" / "RTX 四零九零", and
"GPT-4o" is not read as "minus four". English also gets two rules wetext lacks: an id or phone number
(seven or more digits) is read digit by digit, and "$2.50" is "two dollars fifty". Whatever wetext
leaves as digits, or a sentence it fails on ("order #2026"), is spelled out by ``en_numbers``.
"""
from __future__ import annotations

import re
import threading

_lock = threading.Lock()
_norm: dict[str, object] = {}

_ZH_DIGITS = "零一二三四五六七八九"
_EN_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
            "fifteen sixteen seventeen eighteen nineteen").split()
_EN_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
# a product-like word: has a capital after the first letter or a digit (RTX, GTX, MacBook, M3) …
_PRODUCT = r"(?:[A-Za-z]*[A-Z][A-Za-z]*[A-Z0-9][A-Za-z0-9]*|[A-Z]{2,})"
# … followed by a model number of three or four digits: "RTX 4090", "GTX 1080"
_MODEL_NO = re.compile(rf"\b({_PRODUCT})\s(\d{{3,4}})\b")
_HYPHEN = re.compile(r"(?<=[A-Za-z])-(?=\d)")            # GPT-4o: a joiner, not a minus sign
_NEEDS = re.compile(r"[0-9%$€£¥℃]")
_VERSION = re.compile(r"(?<![\w.])(?!\d{1,2}\.\d{1,2}\.\d{4}\b)\d+\.\d+\.\d+(?!\.?\d)")            # 2.0.1, not 12.04.2026 or an IP address
_ITEM_ID = re.compile(r"(?<!\w)#?([A-Z]{1,3}\d+)-(\d+)\b")               # #A7-3391
_LONG_DIGITS = re.compile(r"(?<![\d.,])\d{7,}(?![\d.,]\d)")        # 4155550123, 20261202
_DOLLARS_CENTS = re.compile(r"\$(\d+)\.(\d{2})(?!\d)")               # $2.50 (not $1.5 million)


def _two(n: int) -> str:
    if n < 20:
        return _EN_ONES[n]
    t, o = divmod(n, 10)
    return _EN_TENS[t] + ("" if o == 0 else "-" + _EN_ONES[o])


def _en_model_number(digits: str) -> str:
    """4090 → forty ninety, 3080 → thirty eighty, 1000 → one thousand, 305 → three oh five."""
    if len(digits) == 4:
        hi, lo = int(digits[:2]), int(digits[2:])
        if lo == 0:
            return _two(hi) + " hundred" if hi % 10 else _EN_ONES[hi // 10] + " thousand"
        return _two(hi) + " " + ("oh " + _EN_ONES[lo] if lo < 10 else _two(lo))
    return " ".join("oh" if d == "0" else _EN_ONES[int(d)] for d in digits)


def _normalizer(lang: str):
    with _lock:
        if lang not in _norm:
            from wetext import Normalizer
            _norm[lang] = Normalizer(lang=lang, operator="tn")
        return _norm[lang]


def normalize(text: str, language: str) -> str:
    """``text`` with numbers written out for ``language`` ("chinese" or anything else = English).
    Text without digits or currency signs is returned unchanged; on any normaliser failure the
    original text is returned."""
    zh = language in ("chinese", "zh", "cantonese")
    if text and not zh:
        from thundertalk.core.tts_backends.en_numbers import spell_words
        text = spell_words(text)
    if not text or not _NEEDS.search(text):
        return text
    if not zh:
        from thundertalk.core.tts_backends import en_numbers as en
        text = _VERSION.sub(lambda m: " point ".join(en.cardinal(int(n)) for n in m.group(0).split(".")), text)
        text = _ITEM_ID.sub(lambda m: m.group(1) + " " + en.digits(m.group(2)), text)
    t = _HYPHEN.sub(" ", text)
    if zh:
        t = _MODEL_NO.sub(lambda m: m.group(1) + " " + "".join(_ZH_DIGITS[int(d)] for d in m.group(2)), t)
        try:
            out = _normalizer("zh").normalize(t)
        except Exception:                                 # noqa: BLE001 - speak the text as written
            return text
        return out if out and out.strip() else text
    t = _MODEL_NO.sub(lambda m: m.group(1) + " " + _en_model_number(m.group(2)), t)
    t = _LONG_DIGITS.sub(lambda m: en.digits(m.group(0)), t)
    t = _DOLLARS_CENTS.sub(lambda m: en.spell_numbers("$" + m.group(1) + "." + m.group(2)), t)
    try:
        out = _normalizer("en").normalize(t)
    except Exception:                                     # noqa: BLE001
        out = ""
    if not out or not out.strip() or out == t:            # wetext gave up on the sentence
        out = t
    return en.spell_numbers(out)                          # any digits still left
