"""Spoken symbols become symbols only where the words around them ask for it."""
import pytest

from thundertalk.core.spoken_symbols import write_symbols


@pytest.mark.parametrize("said,typed", [
    ("帮我运行一下 Slash Compact。", "帮我运行一下 /compact。"), ("先 / clear 再 / review。", "先 /clear 再 /review。"),
    ("你先 slash clear，然后再继续。", "你先 /clear，然后再继续。"), ("输入斜杠 help，看看有什么命令。", "输入 /help，看看有什么命令。"),
    ("斜杠 compact。", "/compact"), ("Slash sh.", "/sh"), ("Slash compact.", "/compact"), ("用 slash code review 检查一下", "用 /code-review 检查一下"),
    ("Use slash code review on this branch.", "Use /code-review on this branch."), ("Please run / compact and then / clear.", "Please run /compact and then /clear."),
    ("Type slash review to start.", "Type /review to start."), ("Slash loop five minutes check the deploy.", "/loop five minutes check the deploy."),
    ("这个 and slash or 的写法", "这个 and/or 的写法"), ("打开 readme 点 md 这个文件", "打开 readme.md 这个文件"), ("去 github 点 com 看一下", "去 github.com 看一下"),
    ("My email is allen at example dot com.", "My email is allen@example.com."), ("邮箱是 allen 艾特 example 点 com", "邮箱是 allen@example.com"),
    ("go to audible dot com slash pods or", "go to audible.com/pods or"), ("github dot com slash openai slash whisper", "github.com/openai/whisper"),
    ("变量叫 user 下划线 id", "变量叫 user_id"), ("the user underscore id field", "the user_id field"), ("npm run build 杠杠 watch", "npm run build --watch"),
])
def test_written_as_typed(said, typed):
    assert write_symbols(said) == typed


@pytest.mark.parametrize("text", [
    "They plan to slash prices by half.", "我正常说 slash 这个单词的时候，它还是要写出来。", "中间用斜杠隔开就行。", "Add a slash after the folder name.",
    "He wants to slash costs and review the plan.", "看 https://github.com/a/b 这个", "路径是 a/b/c", "either/or", "两点 com", "他点了一个外卖。", "look at github.com",
    "Let's meet at noon dot dot dot", "an underscore character", "3/4 的人", "Use the word slash model carefully", "和/或", "1 / 2", "", "你好。", "We slash and burn.", "Please slash memory usage in half.", "Slash memory usage in half.", "They slash and review budgets.", "he said dot net is fine", "3点 md 文件", "Slash costs now.",
])
def test_ordinary_words_stay(text):
    assert write_symbols(text) == text
