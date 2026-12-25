"""Numbers written out before LongCat (core/text_norm.py)."""
from thundertalk.core.text_norm import _en_model_number, normalize


def test_chinese_dates_rooms_money_and_percent():
    assert normalize("会议定在2026年3月15日，地点在302会议室。", "chinese") == "会议定在二零二六年三月十五日，地点在三百零二会议室。"
    assert normalize("增长了12.5%，达到4.7亿元。", "chinese") == "增长了百分之十二点五，达到四点七亿元。"


def test_english_dates_times_and_money():
    out = normalize("The meeting is on March 15th, 2026, at 2:30 p.m. in room 302.", "english")
    assert "fifteenth" in out and "twenty twenty six" in out and "two thirty" in out and "three hundred" in out
    assert normalize("Revenue grew 12.5 percent to $4.7 billion.", "english") == \
        "Revenue grew twelve point five percent to four point seven billion dollars."


def test_product_names_stay_readable():
    assert "RTX forty ninety" in normalize("an RTX 4090 with CUDA 12", "english")
    assert "RTX 四零九零" in normalize("RTX 4090 要 1.5 万元", "chinese")
    assert "负" not in normalize("跑 GPT-4o", "chinese")
    assert [_en_model_number(d) for d in ("4090", "1080", "2000", "1900", "305")] == \
        ["forty ninety", "ten eighty", "two thousand", "nineteen hundred", "three oh five"]


def test_text_without_numbers_is_untouched():
    for s in ("Plain text, nothing to do.", "今天天气不错。", ""):
        assert normalize(s, "english") == s


def test_longcat_speaks_normalized_text(monkeypatch):
    import numpy as np

    from thundertalk.core.tts_backends import longcat
    seen = []

    class _Model:
        vae = None

        def generate(self, text, **kw):
            seen.append(text)

            class R:
                audio = np.zeros(10, np.float32)
            return [R()]
    b = longcat.LongCatBackend()
    b._model = _Model()
    monkeypatch.setattr(b, "_reference", lambda v: (np.zeros(longcat.SR * 3, np.float32), "参考文本。"))
    monkeypatch.setattr(b, "load", lambda: None)
    b.generate("房间302。", "longcat:x", "chinese")
    assert seen == ["房间三百零二。"]


def test_english_ids_and_cents():
    # an id or phone number is read digit by digit, dollars and cents the way people say them
    assert normalize("call 4155550123", "english") == "call four one five five five five zero one two three"
    assert normalize("It costs $2.50, or $1.", "english") == "It costs two dollars fifty, or one dollar."
    assert "one point five million dollars" in normalize("$1.5 million", "english")


def test_english_digits_never_survive_a_wetext_failure():
    # wetext gives up on a sentence with "#2026" in it; the fallback still spells the number out
    out = normalize("order #2026 and #17", "english")
    assert not any(c.isdigit() for c in out), out


def test_kokoro_writes_english_numbers_out_and_leaves_chinese_alone(monkeypatch):
    from types import SimpleNamespace

    from thundertalk.core.tts_backends.kokoro import KokoroBackend
    said = []

    class FakeTts:
        def generate(self, text, sid, speed):
            said.append(text)
            return SimpleNamespace(samples=[0.0] * 10, sample_rate=24000)

    b = KokoroBackend()
    monkeypatch.setattr(b, "load", lambda: None)
    b._tts = FakeTts()
    b.generate("It was finished in 1889.", "kokoro:0", "english")
    b.generate("订单 5523 已取消", "kokoro:3", "chinese")
    assert said[0] == "It was finished in eighteen eighty nine."
    assert said[1] == "订单 5523 已取消"                 # sherpa's zh rules read it


def test_english_words_a_model_misreads():
    from thundertalk.core.tts_backends.en_numbers import spell_words as w
    for text, want in {
        "Chapter IV covers the reign of Henry VIII.": "Chapter four covers the reign of Henry the eighth.",
        "World War II and Super Bowl XLIX": "World War two and Super Bowl forty-nine",
        "See Part I.": "See Part one.", "The Part I liked": "The Part I liked", "George I think": "George I think",
        "Louis XIV's court": "Louis the fourteenth's court", "Type L": "Type L", "Charles IIX": "Charles IIX",
        "George I's": "George I's", "Pope John Paul II spoke": "Pope John Paul the second spoke",
        "Henry invited me.": "Henry invited me.", "Section C": "Section C", "I moved it.": "I moved it.",
        "Your code is 482913.": "Your code is four eight two nine one three.",
        "PIN: 0420": "PIN: zero four two zero", "The code is 12.5 KB": "The code is 12.5 KB",
        "Add 2 tsp of salt and 1 tbsp of oil.": "Add 2 teaspoons of salt and 1 tablespoon of oil.",
        "3/4 tsp of salt": "3/4 teaspoon of salt", "60fps, e.g. games": "60 frames per second, for example, games",
        "Apt. 4B, ticket #42": "Apartment 4B, ticket number 42", "in C#7": "in C#7",
        "数到 60 fps": "数到 60 fps", "": "",
    }.items():
        assert w(text) == want


def test_english_versions_ids_and_dates():
    assert normalize("Version 2.0.1 is out", "english") == "Version two point zero point one is out"
    assert normalize("Order #A7-3391 shipped on Dec. 19.", "english") == \
        "Order number A seven three three nine one shipped on the nineteenth of december."
    assert normalize("at 127.0.0.1 now", "english") == "at one two seven dot zero dot zero dot one now"
    assert "point four point" not in normalize("on 12.04.2026", "english")


def test_numbers_and_abbreviations_are_never_cut_apart():
    from thundertalk.api.speech_stream import plan_pieces
    from thundertalk.core.tts import split_sentences
    text = {"The invoice is $1,249.50, due on March 3rd, 2027.": ["The invoice is $1,249.50,", "due on March 3rd, 2027."],
            "The ratio is 16:9 at 1080p and 60 fps.": None, "We need 1,000,000 rows, not 100,000.": None,
            "Your flight UA 482 leaves at 6:45 a.m. from gate B17.": None}
    for t, want in text.items():
        got = [p for p, _ in plan_pieces(t, "english")]
        assert " ".join(got) == t and not any(p[-2:-1].isdigit() and p[-1] in ",:" and n[0].isdigit()
                                              for p, n in zip(got, got[1:])), got
        assert want is None or got == want
    assert len(split_sentences("Order 7 shipped on Dec. 19. It is at Apt. 4B.")) == 2
    assert len(split_sentences("It opened in Dec. We went twice.")) == 2
