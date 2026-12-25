"""Sound-alikes picked by what the rest of the take says: cloud/Claude, 100道/100刀."""
import pytest

from thundertalk.core.terms import normalize


@pytest.mark.parametrize("heard, meant", [
    ("我已经schedule了cloud的降级，我的GPT呢升级到100道的plan", "我已经schedule了Claude的降级，我的GPT呢升级到100刀的plan"),
    ("从100到的 max plan 到20道的 pro plan", "从100刀的 max plan 到20刀的 pro plan"),
    ("因为我们的 cloud 会变成20道的，GPT 会变成100道的，plan 就这样", "因为我们的 Claude 会变成20刀的，GPT 会变成100刀的，plan 就这样"),
    ("这个 pro plan 200道一个月", "这个 pro plan 200刀一个月"),
    ("我开 ChatGPT 的这个100到的 pro plan，问题不大", "我开 ChatGPT 的这个100刀的 pro plan，问题不大"),
    ("Pro plan 要200道，没问题，菜单里能改", "Pro plan 要200刀，没问题，菜单里能改"),
    ("这个问题是，Pro plan 每个月200道，你看菜单", "这个问题是，Pro plan 每个月200刀，你看菜单"),
    ("Cloud Opus 和 cloud sonnet 哪个好", "Claude Opus 和 Claude sonnet 哪个好"),
    ("I Cloud 21块钱是固定支出", "iCloud 21块钱是固定支出"),
])
def test_the_take_says_which_word_it_is(heard, meant):
    assert normalize(heard) == meant


@pytest.mark.parametrize("text", [
    "我要做100道题，这个 plan 不错", "这100道我都会做，plan 是每天10道。", "Codex 有一个 cloud 版本。", "刷题刷了200道，会员没续", "点菜点了20道，套餐另算", "这100道工序的 plan", "会员买了200道菜", "我从3点到的，plan 不变", "他是8号到的，会员没续",
    "我住到100到的时候 plan 变了", "一共100道的", "I run Codex in the cloud", "把 Codex 部署在 cloud 上", "Google Cloud 和 GPT",
    "Codex Cloud 很好用", "cloud 和本地都能跑 GPT", "本地和 cloud 的 GPT 哪个快", "use a cloud GPU for GPT training",
    "cloud storage for Gemini", "My cloud costs went up since GPT-5", "用 Claude 在 cloud 环境里跑", "cloud 这个词是云的意思",
    "算什么iCloud的那种，GPT 也一样",
])
def test_without_a_clear_sign_nothing_changes(text):
    assert normalize(text) == text
