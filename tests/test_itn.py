"""ITN regression tests.

Origin of the suite: a user reported that "百分之五" was being
post-processed to "0分之5" instead of either "百分之五" or "5%". Root
cause: `_parse_zh_integer("百")` returns 0 because there is no leading
digit and the parser does `current * 100 = 0 * 100`, while
`_should_convert_zh` still routes the bare unit through conversion.
The same defect affected every bare-unit-only token where the unit
isn't 十/拾 (which IS special-cased to mean 10): 百, 佰, 千, 仟,
万, 亿.

These tests pin both the broken cases (now fixed) and a panel of
regressions to make sure the fix doesn't break valid number
conversion.
"""

from __future__ import annotations

import pytest

from thundertalk.core.itn import normalize_numbers


# ── Bug repro: bare unit chars must NOT collapse to 0 ──────────────
# (百分之X cases removed from this panel — they're now expected to
# convert all the way to "X%"; see test_percent_conversion below.)

@pytest.mark.parametrize(
    "spoken, expected",
    [
        ("百年", "百年"),
        ("百货", "百货"),
        ("百姓", "百姓"),
        ("千克", "千克"),
        ("千万别这样", "千万别这样"),
        # "万分之一" is itself a 4-char idiom ("extremely small chance");
        # the new idiom-density rule preserves the trailing 一 along
        # with the bare 万. Both stay Chinese, matching the phrase's
        # idiomatic reading.
        ("万分之一", "万分之一"),
        ("百", "百"),
        ("千", "千"),
        ("万", "万"),
    ],
)
def test_bare_unit_not_converted(spoken: str, expected: str) -> None:
    assert normalize_numbers(spoken) == expected


# ── 百分之X → X% (full conversion, not just "百分之5") ─────────────

@pytest.mark.parametrize(
    "spoken, expected",
    [
        # Plain Chinese numerator
        ("百分之五", "5%"),
        ("百分之十", "10%"),
        ("百分之二十五", "25%"),
        ("百分之零", "0%"),
        # Unit-only numerator (special case: 百 in denominator-position
        # of 百分之百 means 100, not 0)
        ("百分之百", "100%"),
        ("百分之一百", "100%"),
        # Decimal numerator
        ("百分之零点五", "0.5%"),
        ("百分之八十一点五", "81.5%"),
        # ASR pre-digitized (some models emit digits already)
        ("百分之5", "5%"),
        ("百分之100", "100%"),
        ("百分之0.5", "0.5%"),
        # In a sentence
        ("我有百分之百的把握", "我有100%的把握"),
        ("增长了百分之五", "增长了5%"),
        ("百分之十五的概率", "15%的概率"),
        # Two separate occurrences
        ("百分之十和百分之二十", "10%和20%"),
        # Non-numeric tail must NOT match (no number after 之)
        ("百分之多少", "百分之多少"),
        ("百分之几", "百分之几"),
    ],
)
def test_percent_conversion(spoken: str, expected: str) -> None:
    assert normalize_numbers(spoken) == expected


# ── Regression: digit + unit combos must still convert ─────────────

@pytest.mark.parametrize(
    "spoken, expected",
    [
        ("一百", "100"),
        ("两百G", "200G"),
        ("三百五十二", "352"),
        ("一千", "1000"),
        ("两千零三", "2003"),
        ("一万", "1万"),
        ("一亿", "1亿"),
    ],
)
def test_digit_plus_unit_still_converts(spoken: str, expected: str) -> None:
    assert normalize_numbers(spoken) == expected


# ── Regression: 十/拾 standalone stays the documented 10 ───────────

@pytest.mark.parametrize(
    "spoken, expected",
    [
        ("十", "10"),
        ("二十", "20"),
        ("十六还是六十四", "16还是64"),
    ],
)
def test_ten_special_case_unchanged(spoken: str, expected: str) -> None:
    assert normalize_numbers(spoken) == expected


# ── "万一" idiom (and friends): unit + bare digit must NOT collapse ──
# User report: speaking "万一" came out as "1" — the 万 was dropped
# entirely. _parse_zh_integer treats 万一 as (current=0)*10000 + 1 = 1
# because there's no leading digit before the unit. The phrase 万一
# means "in case", not the number 1; 千一/百一/亿一 are similar
# patterns that should also be left alone. 十X stays special-cased to
# 1X (十一=11, 十六=16) since that IS how Chinese spells 11-19.

@pytest.mark.parametrize(
    "spoken, expected",
    [
        ("万一", "万一"),
        ("千一", "千一"),
        ("百一", "百一"),
        ("亿一", "亿一"),
        ("万一发生", "万一发生"),
        ("假如万一", "假如万一"),
        ("万一中奖了", "万一中奖了"),
    ],
)
def test_unit_plus_bare_digit_idiom_not_converted(
    spoken: str, expected: str
) -> None:
    assert normalize_numbers(spoken) == expected


@pytest.mark.parametrize(
    "spoken, expected",
    [
        # 十X must STILL convert (10s family is real number spelling)
        ("十一", "11"),
        ("十二", "12"),
        ("十六还是六十四", "16还是64"),
        # And longer compounds still work
        ("一万", "1万"),
        ("一万一", "11000"),  # spoken shorthand: 一万一千
        ("一万零一", "10001"),
    ],
)
def test_ten_family_and_compounds_still_convert(
    spoken: str, expected: str
) -> None:
    assert normalize_numbers(spoken) == expected


# ── 4-char 成语 (idioms): single digit chars wedged in CJK runs ─────
# User report: "一发不可收拾" came out as "1发不可收10" — both the
# leading 一 and the trailing 拾 (which gets parsed as 10 like 十)
# were converted. Generalizing: any single-char number embedded in
# 3+ surrounding CJK chars is almost certainly part of a Chinese
# idiom, not a digit. Bare 拾 is also never modern 10 — only 十 is.

@pytest.mark.parametrize(
    "spoken, expected",
    [
        # The user's report
        ("一发不可收拾", "一发不可收拾"),
        # Other common 4-char idioms with leading 一
        ("一鸣惊人", "一鸣惊人"),
        ("一蹴而就", "一蹴而就"),
        ("一帆风顺", "一帆风顺"),
        ("一目了然", "一目了然"),
        ("一举两得", "一举两得"),  # both 一 and 两 must be skipped
        # Idiom with the digit in the middle
        ("万无一失", "万无一失"),
        # Bare 拾 (modern Chinese — 10 is 十, not 拾)
        ("拾", "拾"),
        ("收拾", "收拾"),
        ("打扫收拾", "打扫收拾"),
    ],
)
def test_idiom_protection(spoken: str, expected: str) -> None:
    assert normalize_numbers(spoken) == expected


# ── Multi-char digit-only-adjacency idioms ─────────────────────────
# User report: "不管三七二十一" → "不管21". Class of bugs:
# multi-char number runs that contain adjacent digit chars with NO
# unit between them — real Chinese numbers always have a unit
# separator (三十五, 一百二十), so adjacent digits + CJK context
# strongly signal an idiom or set phrase.

@pytest.mark.parametrize(
    "spoken, expected",
    [
        # The user's report
        ("不管三七二十一", "不管三七二十一"),
        ("他不管三七二十一就冲", "他不管三七二十一就冲"),
        ("管它三七二十一", "管它三七二十一"),
        ("别管三七二十一就上", "别管三七二十一就上"),
        # Same defect in other set phrases
        ("一五一十地说", "一五一十地说"),
        ("他们三三两两走着", "他们三三两两走着"),
        ("七零八落", "七零八落"),
    ],
)
def test_multichar_idiom_adjacency(spoken: str, expected: str) -> None:
    assert normalize_numbers(spoken) == expected


# ── Real numbers MUST still convert (no digit-only adjacency) ──────

@pytest.mark.parametrize(
    "spoken, expected",
    [
        ("我有三十五岁", "我有35岁"),
        ("他三十二岁", "他32岁"),
        ("二十一岁", "21岁"),
        ("三百五十二", "352"),
        ("一百二十块", "120块"),
        ("两万五千", "25000"),
    ],
)
def test_unit_separated_numbers_still_convert(
    spoken: str, expected: str
) -> None:
    assert normalize_numbers(spoken) == expected


# ── Counters / measure words / numeric predicates STILL convert ──
# The idiom-density heuristic must defer to clear "this is a number"
# signals so the user keeps getting "3次" / "1号" / "1是不是太低".

@pytest.mark.parametrize(
    "spoken, expected",
    [
        ("一月", "1月"),
        ("一号", "1号"),
        ("一岁", "1岁"),
        # Predicate "X 是 Y" — the user often says "1 is not too low?"
        ("一是不是太低", "1是不是太低"),
        ("一是不是有点太低了", "1是不是有点太低了"),
        # Stop-suffix list still wins (preserve colloquial form)
        ("一个", "一个"),
        ("三个苹果", "三个苹果"),
        ("一块钱", "一块钱"),
        # Multi-char compounds keep working
        ("三十五", "35"),
        ("一百", "100"),
        ("三百五十二", "352"),
        # 二拾 (formal-ish, with leading digit) — still 20
        ("二拾", "20"),
    ],
)
def test_counter_and_compounds_unchanged(
    spoken: str, expected: str
) -> None:
    assert normalize_numbers(spoken) == expected


@pytest.mark.parametrize("spoken,written", [
    ("twelve point four billion dollars", "12.4 billion dollars"),
    ("revenue was four billion", "revenue was 4 billion"),
    ("two million users", "2 million users"),
    ("one hundred twenty million", "120 million"),
    ("one point two three trillion", "1.23 trillion"),
    ("three point one four", "3.14"),
    ("0 point five", "0.5"),
    ("version two point oh", "version 2.0"),
    ("it grew by twelve point five percent", "it grew by 12.5 percent"),
    ("a million thanks", "a million thanks"),
    ("at that point two people left", "at that point two people left"),
    ("five thousand people", "5000 people"),
])
def test_english_decimals_and_large_scales(spoken, written):
    assert normalize_numbers(spoken) == written


# ── Spoken shorthand drops the last unit (user report: 一千三 → 1003) ──

@pytest.mark.parametrize(
    "spoken, expected",
    [
        ("一千三", "1300"),
        ("一万三", "13000"),
        ("一万三千", "13000"),
        ("一千三百", "1300"),
        ("两万五", "25000"),
        ("一百五", "150"),
        ("五千二", "5200"),
        ("一万三千五", "13500"),
        ("十万八", "108000"),
        ("一亿二", "120000000"),
        ("三千五的预算", "3500的预算"),
        ("这个月工资一万三，房租四千五", "这个月工资13000，房租4500"),
        ("一千三一个月", "1300一个月"),
        # 零 keeps the place value
        ("一千零三", "1003"),
        ("我们需要一千零三个", "我们需要1003个"),
        ("一百零五块", "105块"),
        ("一万零三", "10003"),
        ("一百零五", "105"),
        # full forms unchanged
        ("三十五", "35"),
        ("一百一十五", "115"),
        ("三千五百万", "3500万"),
        ("一千二百三十四", "1234"),
    ],
)
def test_spoken_shorthand_numbers(spoken: str, expected: str) -> None:
    assert normalize_numbers(spoken) == expected


# ── Digits read one by one are not a sum ─────────────────────────────────
import pytest as _pytest


@_pytest.mark.parametrize("spoken,written", [
    ("The order ID is A B C one two three.", "The order ID is ABC123."),
    ("ID is X Y Z eight eight.", "ID is XYZ88."),
    ("B O B one two", "BOB12"),
    ("order FAST nine nine", "order FAST 99"),
    ("call one two three", "call 123"),
    ("nineteen eighty nine", "1989"),
    ("twenty twenty six", "2026"),
    ("twenty five", "25"),
    ("one hundred twenty three", "123"),
    ("three thousand five hundred", "3500"),
    ("I B M 5 stars", "IBM 5 stars"),
    ("I have two dogs", "I have two dogs"),
])
def test_digit_runs_and_years_are_read_as_written(spoken, written):
    from thundertalk.core.itn import normalize_numbers
    assert normalize_numbers(spoken) == written


@_pytest.mark.parametrize("spoken,written", [
    ("between nine and five", "between 9 and 5"),
    ("one hundred and five", "105"),
    ("two thousand and twenty", "2020"),
    ("a fifty fifty chance", "a 5050 chance"),
    ("a hundred", "100"),
    ("a million thanks", "a million thanks"),
])
def test_and_between_numbers_and_a_before_tens(spoken, written):
    from thundertalk.core.itn import normalize_numbers
    assert normalize_numbers(spoken) == written


# ── A lone 一 follows its context (user report 2026-12-25) ──

@pytest.mark.parametrize("text", [
    "做一次全面的检查", "上一次", "最好一年是多少，最差的一年是多少", "一周重复一次", "涨了一倍", "proactive 一点，对吧",
    "去 look 一眼", "看一看", "换一行，换一行。", "大一是找不到实习的", "高一的时候", "研一。", "下周一。", "星期一", "这是唯一。", "其中之一",
    "统一，然后", "一是贵，二是慢", "一元化", "免费版加一次性买断", "最近一日盈亏", "一月一次", "点一点就行", "这里有一个你的一个什么东西", "三分之一",
    "一一对应", "第一次", "大三的时候", "下周二。", "一起 test 一下", "再给我一杯", "一点一点来", "加一起", "是一样的", "每周一、三、五，该", "周二和四",
    "合二为一", "十分重要", "这个十分重要。", "十有八九是网络", "十全十美", "十字路口", "三三两两", "一五一十", "三角形", "去四川。", "四季", "二维码", "三明治", "五金店",
    "三亚", "二手车", "三星", "二次元", "One of them is wrong, and one is right.", "the first one, and one more", "someone and one another",
])
def test_one_as_a_word_stays(text):
    assert normalize_numbers(text) == text


@pytest.mark.parametrize("spoken,written", [
    ("十二月一号", "12月1号"), ("一月份", "1月份"), ("从一月二十七号", "从1月27号"), ("十一月一日", "11月1日"), ("长江一号", "长江1号"),
    ("一元", "1元"), ("batch size 为一", "batch size 为1"), ("batch size为一", "batch size为1"), ("设成一。", "设成1。"), ("改成一的话", "改成1的话"),
    ("Q一", "Q1"), ("Q一的答案", "Q1的答案"), ("V 一版本", "V 1版本"), ("版本一", "版本1"), ("选一或选二", "选1或选2"), ("一比一", "1比1"),
    ("一点五倍", "1.5倍"), ("下午一点", "下午1点"), ("一点半开会", "1点半开会"), ("一点钟", "1点钟"), ("一", "1"), ("一周三次", "一周3次"),
    ("最大三倍", "最大3倍"), ("阿拉伯数字一", "阿拉伯数字1"), ("二是不是太低", "2是不是太低"),
])
def test_one_as_a_value_becomes_a_digit(spoken, written):
    assert normalize_numbers(spoken) == written


@pytest.mark.parametrize("spoken,written", [
    ("十分钟", "10分钟"), ("四比三", "4比3"), ("从七B一路训到", "从7B一路训到"), ("考了十分。", "考了10分。"), ("三次", "3次"), ("九月", "9月"), ("十个人", "10个人"), ("Q三的结果", "Q3的结果"), ("第三方", "第三方"),
    ("Version one point thirty one point zero is out.", "Version 1.31.0 is out."), ("one point three one point zero", "1.31.0"),
    ("a hundred and fifty", "150"), ("cats and twenty five dogs", "cats and 25 dogs"),
])
def test_units_dates_and_versions_still_become_digits(spoken, written):
    assert normalize_numbers(spoken) == written


@pytest.mark.parametrize("spoken,written", [
    ("一百万用户，一亿收入。", "100万用户，1亿收入。"), ("一亿两千万", "1亿2000万"), ("七十亿参数", "70亿参数"), ("一百二十万", "120万"), ("七万亿美元", "7万亿美元"),
    ("一万五千", "15000"), ("两万五", "25000"), ("一点五亿", "1.5亿"), ("二零二七年一月一号", "2027年1月1号"), ("一九九八年", "1998年"),
    ("我住在十一楼一零二室。", "我住在11楼102室。"), ("零零七", "007"), ("零零后", "零零后"), ("他一米八，体重一百四十斤。", "他1米8，体重140斤。"),
    ("一米七五", "1米75"), ("从三楼搬到十二楼", "从3楼搬到12楼"), ("温度是零下五度。", "温度是零下5度。"), ("三度登上春晚", "三度登上春晚"),
    ("初一十五要吃素。", "初一十五要吃素。"), ("三十而立，四十不惑。", "三十而立，四十不惑。"), ("十万八千里", "十万八千里"), ("几十万人", "几十万人"),
])
def test_amounts_years_rooms_and_heights(spoken, written):
    assert normalize_numbers(spoken) == written


@pytest.mark.parametrize("spoken, written", [
    ("定到九点四十，能不能定到九点四十五？", "定到9:40，能不能定到9:45？"),
    ("九点四十分出发", "9点40分出发"),
    ("九点一刻", "9点一刻"),
    ("早上七点零五", "早上7:05"),
    ("下午三点五分", "下午3点05分"),
    ("九点四十到十点二十", "9:40到10:20"),
    # decimals, scores and "a bit" are not times
    ("七点零五", "7.05"), ("三点五倍", "3.5倍"), ("打了九点五分", "打了9.5分"),
    ("早一点二十块", "早一点20块"), ("我有两点二十个人都同意", "我有两点20个人都同意"),
    ("一点一点来", "一点一点来"), ("《九点四十》", "《九点四十》"),
])
def test_clock_times_are_not_decimals(spoken, written):
    assert normalize_numbers(spoken) == written
