"""Sentences found by trying to break the text rules (2026-12-26): each one came out wrong before."""
import pytest

from thundertalk.core import terms
from thundertalk.core.itn import normalize_numbers
from thundertalk.core.spoken_symbols import write_symbols
from thundertalk.core.tidy import tidy


def written(text):
    return tidy(terms.normalize(write_symbols(normalize_numbers(text))))


@pytest.mark.parametrize("spoken, want", [
    # versions and prices are not clock times
    ("python 三点十二", "python 3.12"), ("版本号是一点三十一", "版本号是1.31"), ("升级到一点三十一点一", "升级到1.31.1"),
    ("四点二十块钱", "4.20块钱"), ("GLM 五点二五点三", "GLM 五点二五点三"),
    ("我们九点四十开会", "我们9:40开会"), ("下午三点二十人到齐", "下午3:20人到齐"),
    ("早一点十五分钟就够", "早一点15分钟就够"), ("三点四点五点都行", "三点四点五点都行"),
    # rough numbers keep both digits
    ("一两万", "一两万"), ("百分之二三十", "百分之二三十"), ("市盈率十六十七倍", "市盈率十六十七倍"), ("二十万五千", "205000"),
    # a range of percentages, ratios
    ("百分之三到五", "3%到5%"), ("百分之五十到六十的人", "50%到60%的人"), ("百分之五十到六个", "50%到六个"),
    ("九比十六的竖屏", "9比16的竖屏"), ("七乘二十四小时", "7乘24小时"), ("一倍速", "1倍速"),
    ("十分满意", "十分满意"), ("十分满分", "10分满分"),
    # fillers and restarts
    ("给你一个呃 reference 而已", "给你一个 reference 而已"), ("“呃，好。”", "“好。”"), ("打呃怎么办", "打呃怎么办"),
    ("我我觉得可以", "我觉得可以"), ("你告诉我我就去", "你告诉我我就去"), ("额度够了", "额度够了"),
])
def test_numbers_and_fillers(spoken, want):
    assert written(spoken) == want


@pytest.mark.parametrize("heard, want", [
    ("我用 cloud 和 Codex 写代码", "我用 Claude 和 Codex 写代码"), ("Codex 跟 cloud 来打分", "Codex 跟 Claude 来打分"),
    ("ask cloud to fix it, then Codex reviews", "ask Claude to fix it, then Codex reviews"), ("cloud 呢我会降级，GPT 留着", "Claude 呢我会降级，GPT 留着"),
    ("这个月花了300道 API credit", "这个月花了300刀 API credit"), ("从 100 到 max plan", "从 100刀的 max plan"),
])
def test_changes_with_a_sign_next_to_it(heard, want):
    assert terms.normalize(heard) == want


@pytest.mark.parametrize("text", [
    "point cloud 用 Codex 处理", "tag cloud made with Codex", "我让 Codex 买 cloud credits", "cloud credits 用完了，Codex 停了",
    "cloud security 让 Codex 查一下", "cloud SQL 用 Gemini 查", "move it to a different cloud with Codex", "用 Gemini 生成一朵 cloud",
    "cloud 费用太高了，Codex 也贵", "光标在 cloud 图标上，GPT 看一下", "RunPod cloud 跟 Codex 都要钱",
    "今天的 plan 是每天做20道", "复习 plan 一天30道", "plan 里面还剩50道", "数学 plan 先刷100道吧", "从版本 2 到 pro plan 都看一下",
])
def test_no_sign_no_change(text):
    assert terms.normalize(text) == text
