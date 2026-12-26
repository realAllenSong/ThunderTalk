"""Inverse Text Normalization (ITN) — convert spoken numbers to digits.

Lightweight, zero-dependency post-processor:
    "一千"             → "1000"
    "三百五十二"        → "352"
    "batch size为一"    → "batch size为1"
    "十六还是六十四"     → "16还是64"
    "两百G"            → "200G"
    "twenty five"      → "25"
    "two hundred"      → "200"
    "M B S"            → "MBS"
    "《一千零一夜》"     → "《一千零一夜》"  (preserved in titles)
"""

from __future__ import annotations

import re

# ── Chinese number mapping ───────────────────────────────────────────────

_ZH_DIGITS: dict[str, int] = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3,
    "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}

_ZH_UNITS: dict[str, int] = {
    "十": 10, "拾": 10,
    "百": 100, "佰": 100,
    "千": 1000, "仟": 1000,
    "万": 10_000,
    "亿": 100_000_000,
}

_ZH_UNIT_CHARS = set(_ZH_UNITS.keys())

_ZH_NO_CONVERT_SUFFIXES = frozenset(
    "下些起直定般样边旦共向味致贯概度番遍切而再且又并非但"
    "来去面路带辈阵子把个只条件层片块位场双节本张道口间"
    "种类份段组套批根台架坛所门座栋间扇期集首部册卷幅"
    "堆群排列名头只匹支枚颗粒滴缕丝股串捆扎簇束团伙帮拨"
)

_ZH_NO_CONVERT_PREFIXES = frozenset("第统")

# Counter / measure-word characters that strongly mark "the digit
# before me is a real number". When a single digit char is followed
# by one of these, conversion is forced through even if the broader
# idiom-density heuristic would otherwise skip — "上一次" → "上1次"
# / "一年" → "1年". Intentionally excludes 个/张/块/本/etc., which
# are already in _ZH_NO_CONVERT_SUFFIXES (preserve colloquial 一X
# spelling).
_ZH_MEASURE_WORDS = frozenset("次年月日号周岁元倍")

# "X 是 Y" reads as a numeric predication ("1 is not too low?") and
# the user expects digit form. Keep this small — only the copula 是.
_ZH_NUMERIC_PREDICATE_NEXT = frozenset("是")


# ── a lone 一 ──
# 一 is mostly a word (做一次, 最好一年, 看一眼, 主动一点, 唯一), so it stays 一 unless what is around it
# says it is a value: a date, a clock time, an amount, a label (Q一), or a word that introduces a number.
# (User report, 2026-12-25: "一" became "1" in places where only the context can tell.)
_ONE_AFTER_VALUE_WORD = re.compile(
    r"(?:等于|设为|设成|设置为|改为|改成|变成|写成|写|选|选项|版本|编号|序号|数字|参数|数值|级别|为|是|到|至|加|减|乘以|除以)\s?$")
_ONE_OCLOCK_BEFORE = re.compile(r"(?:凌晨|早上|早晨|上午|中午|下午|傍晚|晚上|夜里|半夜|今晚|明晚|昨晚)\s?$")
_ONE_OCLOCK_AFTER = re.compile(r"点(?:钟|整|半(?!点)|[零〇一二三四五]?十?[零〇一二三四五六七八九十]分(?!钟))")
_ONE_MONTH_AFTER = re.compile(r"月(?:份|初|底|中旬|上旬|下旬|\d|[一二三四五六七八九十]{1,3}[号日]|(?![\u4e00-\u9fff]))")
_ONE_LABEL_BEFORE = re.compile(r"(?<![A-Za-z])[A-Za-z]\s?$")
_LATIN_WORD_BEFORE = re.compile(r"[A-Za-z]\s?$")
_FLOOR_OR_DEGREES = re.compile(r"楼(?!梯|盘|市|房|宇|主)|度(?!过|假|量|日)|公里|千米|厘米|毫米|公斤|千克|毫升")
_TEMPERATURE_BEFORE = re.compile(r"(?:零下|零上|温度|气温|体温|室温)[^，。！？,.!?]{0,4}$")
_AFTER_A_VALUE = frozenset("的吧吗呢呀啊或和还")


def _one_is_a_number(text: str, start: int, end: int) -> bool:
    before, after = text[max(0, start - 8):start], text[end:end + 8]
    prev, nxt = before[-1:], after[:1]
    if nxt and nxt in _ZH_NO_CONVERT_SUFFIXES:                 # 7B 一路, 一直, 一些
        return False
    if _ONE_LABEL_BEFORE.search(before):                       # Q一, V 一版本
        return True
    if nxt == "月":
        return bool(_ONE_MONTH_AFTER.match(after)) or prev == "年"
    if nxt == "日":
        return prev == "月"
    if nxt in ("号", "岁") or after.startswith("倍速"):
        return True
    if nxt == "元":
        return after[1:2] not in ("化", "论", "一", "二")       # 一元化, 一元论, 一元二次方程
    if nxt == "点":
        return bool(_ONE_OCLOCK_BEFORE.search(before) or _ONE_OCLOCK_AFTER.match(after))
    if after.startswith("是不是"):
        return True
    if nxt and _is_cjk(nxt) and nxt not in _AFTER_A_VALUE:
        return False
    if _ONE_AFTER_VALUE_WORD.search(before) or _LATIN_WORD_BEFORE.search(before):
        return True
    return not (prev and _is_cjk(prev))                        # 唯一, 之一, 统一, 大一 stay


_WEEKDAY_LIST_BEFORE = re.compile(
    r"(?:周|星期|礼拜)[一二三四五六日天](?:[、，,和及到至][一二三四五六日])*[、，,和及到至]$")


def _is_weekday_or_grade(text: str, start: int, end: int) -> bool:
    """下周二, 星期三, 大三, 高二, 研一: names, not counts. 一周三次 and 最大三倍 are counts."""
    prev, nxt = text[start - 1:start], text[end:end + 1]
    if nxt in _ZH_MEASURE_WORDS or nxt in ("天", "个"):
        return False
    if prev == "周" or text[max(0, start - 2):start] in ("星期", "礼拜"):
        return True
    if _WEEKDAY_LIST_BEFORE.search(text[max(0, start - 16):start]):      # 每周一、三、五
        return True
    return prev in ("大", "高", "初", "研") and text[start - 2:start - 1] != "最"


def _is_cjk(ch: str) -> bool:
    return bool(ch) and "一" <= ch <= "鿿"


def _has_digit_only_adjacency(s: str) -> bool:
    """True if `s` contains two consecutive _ZH_DIGITS chars with no
    unit separator between.

    Real Chinese numbers always have a unit between digits at any
    place above the singles (三十五 has 十 between 三 and 五; 一百二十
    has 百 then 十). Bare adjacency — 三七 / 一五 / 三三 / 七零 — is
    almost never a number; it signals an idiom (三七二十一, 一五一十,
    三三两两, 七零八落) or a math-result phrase that the literal
    integer parser silently mangles.
    """
    for i in range(len(s) - 1):
        # 零X is how a skipped place is spoken (一千零三), not adjacency
        if s[i] in _ZH_DIGITS and s[i + 1] in _ZH_DIGITS and s[i] not in "零〇":
            return True
    return False


def _cjk_density_around(text: str, start: int, end: int) -> int:
    """Total contiguous CJK chars within 3 positions on each side of
    a single-char number match. Used as a 4-char-idiom (成语) signal:
    if the match is wedged in 3+ CJK runs, it's almost always part of
    a fixed phrase rather than a real number."""
    cjk_after = 0
    for i in range(end, min(end + 3, len(text))):
        if _is_cjk(text[i]):
            cjk_after += 1
        else:
            break
    cjk_before = 0
    for i in range(start - 1, max(start - 4, -1), -1):
        if _is_cjk(text[i]):
            cjk_before += 1
        else:
            break
    return cjk_before + cjk_after

_ZH_NUM_RE = re.compile(
    r"[负負]?"
    r"[零〇一二两三四五六七八九十拾百佰千仟万亿]+"
    r"(?:点[零〇一二两三四五六七八九]+(?![零〇一二两三四五六七八九十拾]|点[零〇一二两三四五六七八九十]))?"      # no decimals: 一点二十多岁, 三点四点五点
)

_ZH_TITLE_RE = re.compile(r"《[^》]*》")
# Set phrases with number characters in them: never digits, wherever they stand.
_ZH_PHRASES_RE = re.compile(
    r"十有八九|十全十美|十字(?!节)|十足|十万火急|十恶不赦|十年如一日|十里八乡|十拿九稳|五光十色|一五一十|一目十行|以一当十|神气十足|"
    r"十分(?=[\u4e00-\u9fff])(?!满分|[钟之制到左的])|三三两两|二次元|五月天|三令五申|三番五次|隔三差五|丢三落四|颠三倒四|朝三暮四|"
    r"五十步笑百步|不管三七二十一|合二为一|三合一|二合一|九九归一|七零八落|[零五六七八九]零后|十万八千里|三十而立|四十不惑|五十知天命|六十花甲|一二三四五(?=[，,]?\s?上山)|"
    r"(?<!月)初(?:十[一二三四五]?|[一二三四五六七八九])(?:十五)?(?!步|级)|三百六十行|八九不离十|九九八十一难|一百八十度大转弯|百分百|千千万万|成千上万|千言万语|千方百计")

# "百分之X" → "X%". Handled BEFORE the general number sub so the
# whole spoken phrase is treated as one unit ("百分之百" must collapse
# to "100%", not be fragmented into "百" + "分之" + "百"). The
# numerator can be either Chinese spelled-out (with optional decimal
# part) OR already-digitized form that the ASR may emit.
_ZH_PERCENT_RE = re.compile(
    r"百分之("
    r"[负負]?"
    r"(?:[零〇一二两三四五六七八九十拾百佰千仟万亿]+(?:点[零〇一二两三四五六七八九]+)?"
    r"|\d+(?:\.\d+)?)"
    r")"
)


# 一两万, 三五百, 二三十: "about", said with two digits in a row. As one number it lost the first digit (2万).
_ROUGHLY = re.compile(r"[一二两三四五六七八九]{2}[十百千万亿]")
_ZH_PERCENT_RANGE_RE = re.compile(
    r"百分之([零〇一二两三四五六七八九十百]+(?:点[零〇一二三四五六七八九]+)?|\d+(?:\.\d+)?)\s*([到至])\s*"
    r"([零〇一二两三四五六七八九十百]+(?:点[零〇一二三四五六七八九]+)?|\d+(?:\.\d+)?)(?=\s*(?:[，。！？、,.!?;；]|$|的|了|吧|之间|左右|以上|以下))")


def _build_title_ranges(text: str) -> list[tuple[int, int]]:
    """Find all 《…》 spans so we can skip number conversion inside titles."""
    return sorted((m.start(), m.end()) for rx in (_ZH_TITLE_RE, _ZH_PHRASES_RE) for m in rx.finditer(text))


def _in_title(pos: int, ranges: list[tuple[int, int]]) -> bool:
    return any(s <= pos < e for s, e in ranges)


def _should_convert_zh(match: re.Match, original_text: str, title_ranges: list[tuple[int, int]]) -> bool:
    if _in_title(match.start(), title_ranges):
        return False

    text = match.group()
    core = text.lstrip("负負")

    if "点" in core and re.search(r"[零〇一二两三四五六七八九十]点$", original_text[max(0, match.start() - 2):match.start()]):
        return False                                             # 三点四点五点: hours in a row, no decimal in them
    if core == "一点一" and original_text[match.end():match.end() + 1] in ("点", "滴"):    # 一点一点来, 一点一滴
        return False

    # Bare unit-only matches like "百" / "千" / "万" / "亿" (no digits,
    # no decimal point) are almost always parts of fixed phrases —
    # 百分之, 百年, 百货, 千克, 千万, 万分之 — rather than standalone
    # numbers. Without a leading digit, _parse_zh_integer returns 0
    # (because current * 100 = 0 * 100), so passing them through
    # would corrupt "百分之五" into "0分之5". 十/拾 IS the exception
    # because it's idiomatically spoken as the number 10
    # (十块钱 / 数十), and _parse_zh_integer special-cases it.
    if _ROUGHLY.search(core) or any(part.count("十") > 1 for part in re.split("[万亿]", core)):
        return False                                             # 一两万, 二三十; 二十二十五 (two numbers run together)
    has_digit = any(c in _ZH_DIGITS for c in core)
    has_decimal = "点" in core
    if not has_digit and not has_decimal:
        # 十 alone is idiomatically "ten" (十块 / 数十). 拾 was previously
        # included here too, but in modern Chinese 拾 only appears in
        # words like 收拾 / 拾遗 / 拾级, never as a standalone "10"
        # (the formal 10 is 壹拾, not 拾). Letting it through made
        # "一发不可收拾" emit "一发不可收10".
        if not all(c == "十" for c in core):
            return False

    # Two-char "[unit][digit]" idioms (万一, 千一, 百一, 亿一) read in
    # speech as fixed phrases — 万一 = "in case", not the number 1 —
    # but _parse_zh_integer treats them as (current=0 × magnitude) +
    # digit, dropping the unit entirely. Skip them.
    # 十X is exempt: that IS how Chinese spells 11-19 and the parser
    # handles it correctly via the bare-十 special case.
    if (
        len(core) == 2
        and core[0] in ("百", "佰", "千", "仟", "万", "亿")
        and core[1] in _ZH_DIGITS
    ):
        return False

    # Multi-char number-run idiom guard: a digit-only adjacency
    # (consecutive 一-九 with no unit between) embedded in CJK
    # context. _parse_zh_integer silently overwrites `current` when
    # the second digit lands without a magnitude separator —
    # 三七二十一 parses as (0+0+0+20+1)=21, dropping the 三七 head.
    # Adjacency itself is the dominant signal (real Chinese numbers
    # never have it — see _has_digit_only_adjacency); just one CJK
    # char on either side is enough to call it idiomatic. Catches
    # 三七二十一, 一五一十, 三三两两, 七零八落 …
    if (
        len(core) >= 2
        and _has_digit_only_adjacency(core)
        and _cjk_density_around(original_text, match.start(), match.end()) >= 1
    ):
        return False

    if any(c in _ZH_UNIT_CHARS for c in core):
        return True

    if "点" in core:
        return True

    digit_count = sum(1 for c in core if c in _ZH_DIGITS)
    if digit_count >= 2:
        return True

    if digit_count == 1 and len(core) == 1:
        if original_text[match.start() - 1:match.start()] in _ZH_NO_CONVERT_PREFIXES:
            return False
        if _is_weekday_or_grade(original_text, match.start(), match.end()):
            return False
        before, following = original_text[:match.start()], original_text[match.end():match.end() + 2]
        if ((following[:1] in ("比", "乘") and following[1:] and (following[1:] in _ZH_DIGITS or following[1:] == "十"))
                or (before[-1:] == "比" and (before[-2:-1] in _ZH_DIGITS or before[-2:-1] == "十"))):
            return True                                                      # 四比三, 九比十六, 七乘二十四
        if core == "一":
            return _one_is_a_number(original_text, match.start(), match.end())
        # 二是…, 三是… count the points of a list; "二是不是太低" asks about a value.
        after = original_text[match.end():]
        if (after.startswith("是") and not after.startswith("是不是")
                and not _LATIN_WORD_BEFORE.search(original_text[:match.start()][-3:])):
            return False
        if _ONE_LABEL_BEFORE.search(original_text[:match.start()][-3:]):    # Q三
            return True
        if _FLOOR_OR_DEGREES.match(after) and (after[0] != "度" or _TEMPERATURE_BEFORE.search(original_text[:match.start()])):
            return True                                                      # 3楼, 零下5度
        # 四川, 三角形, 二维码, 五金: a word, unless a unit follows or a value is being named.
        if _is_cjk(after[:1]) and after[:1] not in _ZH_MEASURE_WORDS and after[:1] not in "是点" and not (
                after[:1] in _AFTER_A_VALUE and _ONE_AFTER_VALUE_WORD.search(original_text[:match.start()][-8:])):
            return False
        if not _is_cjk(after[:1]) and _ONE_AFTER_VALUE_WORD.search(original_text[:match.start()][-8:]):    # 选一或选二
            return True

    # Single Chinese digit char in 4-char-idiom (成语) context.
    # User report: "一发不可收拾" → "1发不可收10". Generalising:
    # almost any single 一-九 wedged in a CJK run of 3+ surrounding
    # chars is part of a fixed phrase, not a literal number —
    # 一鸣惊人 / 一蹴而就 / 一帆风顺 / 万无一失 / 一举两得 …
    # Two escape hatches preserve the user's existing conversions:
    #   * Next char is a clear measure word → "上一次" / "一年" / "一日".
    #   * Next char is the copula 是, signalling the predicate
    #     pattern "X 是 Y" ("1 is not too low?") — rare construction
    #     but the user uses it for config-value questions.
    if digit_count == 1 and len(core) == 1:
        next_idx = match.end()
        next_char = original_text[next_idx] if next_idx < len(original_text) else ""
        if (
            next_char not in _ZH_MEASURE_WORDS
            and next_char not in _ZH_NUMERIC_PREDICATE_NEXT
            and _cjk_density_around(
                original_text, match.start(), match.end()
            ) >= 3
        ):
            return False

    end = match.end()
    if end < len(original_text):
        next_char = original_text[end]
        if next_char in _ZH_NO_CONVERT_SUFFIXES:
            return False

    start = match.start()
    if start > 0:
        prev_char = original_text[start - 1]
        if prev_char in _ZH_NO_CONVERT_PREFIXES:
            return False

    if core in ("零", "〇"):
        return False

    return True


def _parse_zh_integer(s: str) -> int | None:
    if not s:
        return None

    if all(c in _ZH_DIGITS for c in s) and len(s) > 1:
        return int("".join(str(_ZH_DIGITS[c]) for c in s))

    result = 0
    current = 0
    yi_part = 0
    wan_part = 0
    prev = ""

    for ch in s:
        prev_ch, prev = prev, ch
        if ch in _ZH_DIGITS:
            current = _ZH_DIGITS[ch]
        elif ch == "十" or ch == "拾":
            if current == 0 and result == 0 and wan_part == 0 and yi_part == 0:
                current = 1
            result += current * 10
            current = 0
        elif ch == "百" or ch == "佰":
            result += current * 100
            current = 0
        elif ch == "千" or ch == "仟":
            result += current * 1000
            current = 0
        elif ch == "万":
            result += current
            wan_part = result * 10_000
            result = 0
            current = 0
        elif ch == "亿":
            result += current
            yi_part = (yi_part + wan_part + result) * 100_000_000
            wan_part = 0
            result = 0
            current = 0

    # Spoken shorthand drops the last unit: 一千三 = 1300, 两万五 = 25000,
    # 一百五 = 150, 一亿二 = 1.2亿. A final digit right after a unit (no 零
    # between) counts in the next unit down; 一千零三 stays 1003.
    if current and prev_ch in _ZH_UNITS and len(s) >= 3:
        current *= _ZH_UNITS[prev_ch] // 10 if _ZH_UNITS[prev_ch] > 10 else 1
    result += current
    return yi_part + wan_part + result


_DIGIT_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _convert_percent(match: re.Match) -> str:
    """Turn '百分之X' (X = Chinese number or digit) into 'X%'.

    Special case: in this fixed phrase the *value* of a bare unit
    char like 百 is its literal magnitude — '百分之百' means 100%, not
    0%. Without that override the bare-unit fix from the previous
    patch would emit '0%' here.
    """
    body = match.group(1)

    if _ROUGHLY.search(body):                                    # 百分之二三十
        return match.group()
    if _DIGIT_NUM_RE.fullmatch(body):
        return f"{body}%"

    negative = False
    if body and body[0] in ("负", "負"):
        negative = True
        body = body[1:]

    if "点" in body:
        int_part, _, dec_part = body.partition("点")
        int_val = _parse_zh_integer(int_part) if int_part else 0
        if int_val is None:
            return match.group()
        decimal_str = "".join(
            str(_ZH_DIGITS[c]) for c in dec_part if c in _ZH_DIGITS
        )
        out = f"{int_val}.{decimal_str}" if decimal_str else str(int_val)
    else:
        val = _parse_zh_integer(body)
        if val is None:
            return match.group()
        # Bare-unit override (only meaningful in percent context).
        if val == 0:
            if body in ("百", "佰"):
                val = 100
            elif body in ("千", "仟"):
                val = 1000
            elif body in ("万",):
                val = 10000
        out = str(val)

    if negative:
        out = "-" + out
    return f"{out}%"


def _in_wan(value: int, spoken: str) -> str:
    """一百万 → 100万, 一亿两千万 → 1亿2000万: said in 万 or 亿, written in 万 or 亿 (not a row of zeros)."""
    if spoken[-1:] not in ("万", "亿") or value < 10000 or value % 10000:
        return str(value)
    yi, wan = divmod(value // 10000, 10000)
    if yi >= 10000 and yi % 10000 == 0 and not wan:
        return f"{yi // 10000}万亿"
    return (f"{yi}亿" if yi else "") + (f"{wan}万" if wan else "")


# Read digit by digit: a year (二零二七年), a room, extension or code with a zero in it (一零二室, 零零七).
_ZH_READ_OUT_RE = re.compile(r"(?<![零〇一二三四五六七八九十百千万亿点两幺])(?:[一二][零〇一二三四五六七八九]{3}(?=年)|"
                             r"(?=[一二三四五六七八九幺]*[零〇])[零〇一二三四五六七八九幺]{3,})(?![十百千万亿点零〇一二三四五六七八九两幺后])")
_ZH_HEIGHT_RE = re.compile(r"(?<![零〇一二三四五六七八九十百千万亿两])([一二两])米([一二三四五六七八九]{1,2})(?![十百千万个])")


# Clock times. A decimal is read digit by digit (三点一四), so 十 after 点 means minutes: 九点四十 is 9:40. Read as a
# decimal it came out as "9.410" (a take of 2026-12-25). 七点零五 can be either, so it needs 分 or a time of day.
_DAY = r"(?:早上|上午|中午|下午|晚上|凌晨|傍晚|半夜|清晨|今早|明早|今晚|明晚|昨晚)"
_ZH_CLOCK_RE = re.compile(
    rf"(?P<day>{_DAY}(?:的|大概|大约|差不多|是|在)?)?"
    r"(?<![零〇一二两三四五六七八九十百千万亿点第这那有几])"
    r"(?P<h>二十[一二三四]?|十[一二三四五六七八九]?|[零一二两三四五六七八九])点"
    r"(?:(?P<quarter>[一三]刻)|(?P<m>[二三四五]?十[一二三四五六七八九]?|[零〇][一二三四五六七八九]|[五](?=分))(?P<fen>分(?![之钟]))?)"
    r"(?![零〇一二两三四五六七八九十百千万亿点])")
# 晚一点十五号再说, 大一点二十块: 一点 is "a bit" there, not one o'clock.
# A version or a price, not a time: Python 三点十二, 版本号是一点三十一, 四点二十块钱.
_VERSION_BEFORE = re.compile(
    r"(?:版本号?|升级到|更新到|回退到|降级到|(?<![A-Za-z])(?:version|ver|v|python|node|swift|xcode|macos|ios|ipados|cuda|java|go|rust|ruby|php|react|vue|"
    r"next\.?js|django|ubuntu|android|gpt|qwen|claude|opus|sonnet|haiku|fable|gemini|grok|kimi|glm|deepseek|llama|codex|whisper|thunder\s?talk))"
    r"\s*(?:版本|号)?\s*(?:是|为|到|的)?\s*$", re.IGNORECASE)
_VERSION_AFTER = re.compile(r"\s*(?:这个|那个)?\s*(?:版本|版(?!权|面|块|图)|version)", re.IGNORECASE)
_PRICE_AFTER = re.compile(r"\s*(?:块|元|美元|美金|美刀|刀|欧元|英镑)")
_VERSION_PART = r"(?:[二三四五六七八九]?十[一二三四五六七八九]?|[零〇]?[零〇一二三四五六七八九])"      # not 五点二五点三: that is 5.2 and 5.3
_ZH_VERSION_RE = re.compile(rf"(?<![零〇一二两三四五六七八九十百千万亿点])({_VERSION_PART})点({_VERSION_PART})点({_VERSION_PART})(?![零〇一二两三四五六七八九十百千万亿点个])")


def _convert_version(m: re.Match) -> str:
    """升级到一点三十一点一 → 1.31.1. Only where a version is being named: 三点四点五个人 is not one."""
    if not (_VERSION_BEFORE.search(m.string[:m.start()][-24:]) or _VERSION_AFTER.match(m.string, m.end())):
        return m.group()
    return ".".join(str(_parse_zh_integer(p)) if "十" in p else _digits_only(p) for p in m.groups())


_A_BIT_BEFORE = "早晚快慢多少大小高低差好便宜贵长短近远轻重"


def _convert_clock(m: re.Match) -> str:
    text, day, minutes = m.string, m.group("day") or "", m.group("m")
    nxt = text[m.end():m.end() + 1]
    if m.group("h") == "一" and not day and text[max(0, m.start("h") - 1):m.start("h")] in tuple(_A_BIT_BEFORE):
        return m.group()
    if nxt == "分":                                             # 早一点十五分钟: a length of time
        return m.group()
    if not day and not m.group("quarter") and not m.group("fen") and "十" in minutes and (
            _VERSION_BEFORE.search(text[:m.start("h")][-24:]) or _VERSION_AFTER.match(text, m.end()) or _PRICE_AFTER.match(text, m.end())):
        return f"{_parse_zh_integer(m.group('h'))}.{_parse_zh_integer(minutes):02d}"      # Python 3.12, 4.20块
    hour = _parse_zh_integer(m.group("h"))
    if hour is None or hour > 24:
        return m.group()
    if m.group("quarter"):
        return f"{day}{hour}点{m.group('quarter')}"
    if not m.group("fen") and (nxt in tuple("个多几来余倍月号") or nxt in _ZH_MEASURE_WORDS):      # 两点二十个人
        return m.group()
    if "十" not in minutes and not (day or (m.group("fen") and minutes[0] in "零〇")):
        return m.group()
    value = _parse_zh_integer(minutes.lstrip("零〇"))
    return f"{day}{hour}点{value:02d}分" if m.group("fen") else f"{day}{hour}:{value:02d}"


def _digits_only(s: str) -> str:
    return "".join("1" if c == "幺" else str(_ZH_DIGITS[c]) for c in s)


def _convert_zh_number(match: re.Match, original_text: str) -> str:
    text = match.group()
    if not text:
        return text

    negative = False
    core = text
    if core[0] in "负負":
        negative = True
        core = core[1:]

    if "点" in core:
        parts = core.split("点", 1)
        integer_part = _parse_zh_integer(parts[0]) if parts[0] else 0
        decimal_str = ""
        for ch in parts[1]:
            if ch in _ZH_DIGITS:
                decimal_str += str(_ZH_DIGITS[ch])
        if integer_part is None:
            integer_part = 0
        result = f"{integer_part}.{decimal_str}" if decimal_str else str(integer_part)
    else:
        val = _parse_zh_integer(core)
        if val is None:
            return match.group()
        result = _in_wan(val, core)

    if negative:
        result = "-" + result
    return result


# ── English number mapping ───────────────────────────────────────────────

_EN_ONES: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}

_EN_TENS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

_EN_POWERS: dict[str, int] = {
    "hundred": 100, "thousand": 1000, "million": 1_000_000,
    "billion": 1_000_000_000, "trillion": 1_000_000_000_000,
}

_EN_ALL_WORDS = set(_EN_ONES) | set(_EN_TENS) | set(_EN_POWERS) | {"a", "and"}

_EN_NUM_RE = re.compile(
    r"\b(?:(?:one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
    r"eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|zero|hundred|thousand|million|billion|trillion|and|a)"
    r"(?:\s+|-))+"
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
    r"eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|zero|hundred|thousand|million|billion|trillion)\b",
    re.IGNORECASE,
)


def _parse_en_number(s: str) -> int | None:
    """Parse English number words. Returns None if structure is invalid
    (e.g., same power level appears twice → two numbers run together).
    """
    words = re.split(r"[\s-]+", s.lower().strip())
    words = [w for w in words if w and w != "and"]

    if not words:
        return None
    if not all(w in _EN_ALL_WORDS for w in words):
        return None

    # One number has one shape: a ones word or a teen ends a group (only "hundred" or a power may follow it),
    # a tens word may be followed by a ones word. "one two three" or "eight eight" are digits read one by one,
    # and "nineteen eighty nine" is a year read in pairs: neither is a sum (they came out as 6, 16 and 108).
    prev = ""
    for w in words:
        kind = ("power" if w in _EN_POWER_WORDS else "tens" if w in _EN_TENS
                else "small" if w in _EN_ONES else "a")
        if prev == "small" and kind in ("small", "tens"):
            return None
        if prev == "tens" and (kind == "tens" or (kind == "small" and _EN_ONES[w] >= 10)):
            return None
        if prev == "a" and kind != "power":     # "a hundred", "a million"; not "a fifty" (that came out as 51)
            return None
        prev = kind

    result = 0
    current = 0
    last_power = float("inf")

    for w in words:
        if w == "a":
            current = 1
        elif w in _EN_ONES:
            current += _EN_ONES[w]
        elif w in _EN_TENS:
            current += _EN_TENS[w]
        elif w == "hundred":
            if current == 0:
                current = 1
            current *= 100
        elif w in ("thousand", "million", "billion", "trillion"):
            power = _EN_POWERS[w]
            if power >= last_power:
                return None
            last_power = power
            if current == 0:
                current = 1
            current *= power
            result += current
            current = 0

    return result + current


_EN_POWER_WORDS = {"hundred", "thousand", "million", "billion", "trillion"}


def _split_en_numbers(span: str) -> str:
    """Try parsing as one number; if ambiguous, split at the best boundary."""
    val = _parse_en_number(span)
    if val is not None:
        return str(val)

    parts = re.split(r"([\s-]+)", span)
    words = [parts[i] for i in range(0, len(parts), 2)]
    seps = [parts[i] for i in range(1, len(parts), 2)]

    num_words = [w.lower() for w in words]

    best = None
    for i in range(2, len(num_words)):
        left = num_words[:i]
        # "between nine and five": an "and" between two whole numbers is a word of the sentence, kept as is
        joined = num_words[i - 1] == "and" and len(left) > 1
        lv = _parse_en_number(" ".join(left[:-1] if joined else left))
        rv = _parse_en_number(" ".join(num_words[i:]))
        if lv is None or rv is None:
            continue
        if num_words[i] in _EN_POWER_WORDS:
            continue
        best = (i, lv, rv, joined)

    if best:
        idx, lv, rv, joined = best
        if joined:
            return f"{lv}{seps[idx - 2]}{words[idx - 1]}{seps[idx - 1]}{rv}"
        sep = seps[idx - 1] if idx - 1 < len(seps) else " "
        return f"{lv}{sep}{rv}"

    return span


_EN_BIG_SCALES = ("million", "billion", "trillion")


def _scaled(value: int, last_word: str) -> str | None:
    """'four billion' → '4 billion': whole millions and up keep their word,
    as written English does, instead of a long run of zeros."""
    word = last_word.lower()
    if word not in _EN_BIG_SCALES:
        return None
    power = _EN_POWERS[word]
    if value % power or not 0 < value // power < 1000:
        return None
    return f"{value // power} {last_word}"


def _en_digits_or_pairs(span: str) -> str | None:
    """'one two three' -> '123' (an id, a phone or order number read digit by digit); 'nineteen eighty nine' ->
    '1989' and 'twenty twenty six' -> '2026' (a year read in pairs). None for anything else."""
    words = [w for w in re.split(r"[\s-]+", span.lower().strip()) if w]
    if len(words) >= 2 and all(w in _EN_DIGIT_WORDS for w in words):
        return "\x01" + "".join(_EN_DIGIT_WORDS[w] for w in words)   # \x01: read digit by digit
    if len(words) in (2, 3) and "and" not in words and "a" not in words:
        for i in range(1, len(words)):
            hi, lo = _parse_en_number(" ".join(words[:i])), _parse_en_number(" ".join(words[i:]))
            if hi is not None and lo is not None and 10 <= hi <= 99 and 10 <= lo <= 99:
                return f"{hi}{lo}"
    return None


def _convert_en_number(match: re.Match) -> str:
    span = match.group()
    lead = re.match(r"((?:and[\s-]+)+)(.*)$", span, re.IGNORECASE | re.DOTALL)
    if lead:                                    # "wrong, and one is right": the "and" joins clauses, not digits
        rest = _EN_NUM_RE.fullmatch(lead.group(2))
        return lead.group(1) + (_convert_en_number(rest) if rest else lead.group(2))
    head = re.match(r"(a[\s-]+)(?!(?:hundred|thousand|million|billion|trillion)\b)", span, re.IGNORECASE)
    if head and _EN_NUM_RE.fullmatch(span[head.end():]):
        # "a fifty fifty chance": the article stays, the number after it is read on its own
        return head.group(1) + _convert_en_number(_EN_NUM_RE.fullmatch(span[head.end():]))
    run = _en_digits_or_pairs(span)
    if run is not None and _parse_en_number(span) is None:
        return run
    value = _parse_en_number(span)
    if value is not None:
        scaled = _scaled(value, re.split(r"[\s-]+", span.strip())[-1])
        if scaled:
            # "a million thanks" is an idiom, not a quantity to rewrite.
            return span if span.lower().startswith("a ") else scaled
    return _split_en_numbers(span)


_EN_DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                   "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_EN_NUM_WORD = (r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
                r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|"
                r"fifty|sixty|seventy|eighty|ninety|zero|hundred)")
_EN_DIGIT_WORD = r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)"
# "twelve point four billion", "3 point one four", "zero point five percent".
# The whole part must be a number (words or digits), so "at that point two
# people left" is untouched.
_EN_DECIMAL_RE = re.compile(
    rf"\b(?P<whole>\d+|{_EN_NUM_WORD}(?:[\s-]+(?:and[\s-]+)?{_EN_NUM_WORD})*)"
    rf"\s+point\s+(?P<frac>{_EN_DIGIT_WORD}(?:\s+{_EN_DIGIT_WORD})*)"
    rf"(?:\s+(?P<scale>thousand|million|billion|trillion)\b)?\b",
    re.IGNORECASE,
)


# "one point thirty one point zero" is a version number
_EN_PART = rf"(?:\d+|{_EN_NUM_WORD}(?:[\s-]+{_EN_NUM_WORD})?|oh)"
_EN_VERSION_RE = re.compile(rf"\b({_EN_PART})\s+point\s+({_EN_PART})\s+point\s+({_EN_PART})\b", re.IGNORECASE)


def _convert_en_version(match: re.Match) -> str:
    parts = []
    for part in match.groups():
        words = re.split(r"[\s-]+", part.lower())
        if part.isdigit():
            parts.append(part)
        elif len(words) == 1 and words[0] in _EN_DIGIT_WORDS:
            parts.append(_EN_DIGIT_WORDS[words[0]])
        elif all(w in _EN_DIGIT_WORDS for w in words):
            parts.append("".join(_EN_DIGIT_WORDS[w] for w in words))
        else:
            value = _parse_en_number(part)
            if value is None:
                return match.group()
            parts.append(str(value))
    return ".".join(parts)


def _convert_en_decimal(match: re.Match) -> str:
    whole = match.group("whole")
    value = int(whole) if whole.isdigit() else _parse_en_number(whole)
    if value is None:
        return match.group()
    frac = "".join(_EN_DIGIT_WORDS[w.lower()] for w in match.group("frac").split())
    scale = match.group("scale")
    return f"{value}.{frac}" + (f" {scale}" if scale else "")


# ── Letter merging (M B S → MBS) ─────────────────────────────────────────

# Boundary guards use [^\W\d_] (any Unicode letter) rather than [A-Za-z]:
# with ASCII-only guards, accented neighbours like "für nächste" made the
# inner "r n" look like isolated letters and merged them ("fürnächste").
_LETTER_SPACES_RE = re.compile(
    r"(?<![^\W\d_])"
    r"([A-Za-z])"
    r"(?:\s([A-Za-z]))"
    r"(?:\s([A-Za-z]))*"
    r"(?![^\W\d_])"
)


def _merge_spaced_letters(text: str) -> str:
    """Merge isolated single letters separated by spaces: 'M B S' → 'MBS'."""
    def _replacer(m: re.Match) -> str:
        span = m.group()
        letters = re.findall(r"[A-Za-z]", span)
        if len(letters) >= 2:
            return "".join(letters) + "\x00"
        return span

    # A code spelled letter by letter keeps the digits read after it one by one:
    # 'A B C one two three' → 'ABC123' (but 'I B M 5 stars' stays 'IBM 5 stars').
    text = _LETTER_SPACES_RE.sub(_replacer, text)
    return re.sub(r"\x00\s\x01", "", text).replace("\x00", "").replace("\x01", "")


# ── Public API ───────────────────────────────────────────────────────────

def normalize_numbers(text: str) -> str:
    """Apply Inverse Text Normalization: convert spoken numbers to digits,
    merge spaced single letters. Preserves text inside 《》 titles.
    """
    if not text:
        return text

    title_ranges = _build_title_ranges(text)

    # Percent first — "百分之X" collapses to "X%" as one unit. Done
    # before the general number sub so the whole phrase is matched
    # against the original input (so "百分之百" reaches _convert_percent
    # intact instead of being fragmented by the bare-unit number sub).
    def _percent_replacer(m: re.Match) -> str:
        if _in_title(m.start(), title_ranges):
            return m.group()
        return _convert_percent(m)

    # 百分之三到五 → 3%到5%: the sign belongs to both ends.
    text = _ZH_PERCENT_RANGE_RE.sub(lambda m: m.group() if _in_title(m.start(), title_ranges) else f"百分之{m.group(1)}{m.group(2)}百分之{m.group(3)}", text)
    title_ranges = _build_title_ranges(text)
    result = _ZH_PERCENT_RE.sub(_percent_replacer, text)

    # Title ranges may have shifted after the percent substitution
    # (replaced span widths differ from original); recompute against
    # the post-percent string before the main number pass.
    title_ranges = _build_title_ranges(result)

    def _zh_replacer(m: re.Match) -> str:
        # "一千三一个月": the regex swallows the 一 of 一个月, and the 三一
        # adjacency then reads as an idiom. Convert the number, keep the 一.
        core = m.group()
        nxt = result[m.end()] if m.end() < len(result) else ""
        if (len(core) >= 3 and core[-1] == "一" and core[-2] in _ZH_DIGITS
                and any(c in _ZH_UNIT_CHARS for c in core[:-1])
                and not _has_digit_only_adjacency(core[:-1])
                and (nxt in _ZH_NO_CONVERT_SUFFIXES or nxt in _ZH_MEASURE_WORDS)
                and not _in_title(m.start(), title_ranges)):
            head = _ZH_NUM_RE.fullmatch(core[:-1])
            if head is not None:
                return _convert_zh_number(head, result) + "一"
        if _should_convert_zh(m, result, title_ranges):
            return _convert_zh_number(m, result)
        return m.group()

    result = _ZH_READ_OUT_RE.sub(lambda m: m.group() if _in_title(m.start(), title_ranges) else _digits_only(m.group()), result)
    result = _ZH_HEIGHT_RE.sub(lambda m: f"{_digits_only(m.group(1))}米{_digits_only(m.group(2))}", result)
    title_ranges = _build_title_ranges(result)
    result = _ZH_VERSION_RE.sub(lambda m: m.group() if _in_title(m.start(), title_ranges) else _convert_version(m), result)
    title_ranges = _build_title_ranges(result)
    result = _ZH_CLOCK_RE.sub(lambda m: m.group() if _in_title(m.start(), title_ranges) else _convert_clock(m), result)
    title_ranges = _build_title_ranges(result)
    result = _ZH_NUM_RE.sub(_zh_replacer, result)
    result = _EN_VERSION_RE.sub(_convert_en_version, result)
    result = _EN_DECIMAL_RE.sub(_convert_en_decimal, result)
    result = _EN_NUM_RE.sub(_convert_en_number, result)
    result = _merge_spaced_letters(result)

    return result
