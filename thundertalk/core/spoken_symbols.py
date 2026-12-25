"""Spoken symbols, written the way they are typed: "slash compact" -> /compact, "allen at example dot com" -> an address.

Only when what is around them says so. "They plan to slash prices" and "我说 slash 这个单词" stay words: a wrong symbol is
worse than a spelled-out one, so every rule needs a command name, a file ending or an address next to it."""

from __future__ import annotations

import re

# Commands of coding agents and chat apps people dictate into (Claude Code, Codex, Cursor, Slack, Discord).
_COMMANDS = frozenset("""add-dir agents bug clear code-review compact config context cost diff doctor exit export fast feedback
help hooks ide init login logout loop mcp memory model new output-style permissions plan plugin pr-comments quit release-notes
remind rename resume review rewind sandbox schedule security-review sh simplify skills status statusline steward terminal-setup
theme todos undo upgrade usage vim voice""".split())
_TWO_WORDS = {c.replace("-", " "): c for c in _COMMANDS if "-" in c}
_TWO = "|".join(re.escape(k).replace(r"\ ", r"[\s-]?") for k in sorted(_TWO_WORDS, key=len, reverse=True))
_SAID = r"(?:slash|斜杠|/)"
_NAME = rf"(?P<name>{_TWO}|[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)"
_SLASH = re.compile(rf"(?<![A-Za-z0-9_/.:-]){_SAID}(?P<gap>\s*){_NAME}(?![A-Za-z0-9_/])", re.IGNORECASE)
_NOT_A_COMMAND_BEFORE = re.compile(r"\b(?:to|will|would|could|can|should|they|we|a|an|the|and|or|this|that|word)\s*$", re.IGNORECASE)
_TALKS_ABOUT_IT = re.compile(r"(?:单词|这个词|字母|符号|叫)\s*$")
_CJK = re.compile(r"[\u4e00-\u9fff]")

_ENDINGS = "com|org|net|io|ai|dev|app|cn|edu|gov|co|me|md|py|js|ts|tsx|jsx|json|yaml|yml|toml|txt|csv|sh|html|css|swift|pdf|png|jpg|mp3|mp4|wav"
_DOT = re.compile(rf"(?<![A-Za-z0-9_])([A-Za-z0-9][\w-]*)\s*(?:\bdot\b|点)\s*({_ENDINGS})(?![A-Za-z0-9])", re.IGNORECASE)
_AT = re.compile(r"(?<![\w.@])([A-Za-z0-9][\w.+-]*)\s*(?:\bat\b|艾特|@)\s*([A-Za-z0-9][\w-]*(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})(?![\w@])", re.IGNORECASE)
_MAIL_BEFORE = re.compile(r"(?:e-?mail|\bmail|address|邮箱|邮件|发给|write to|send (?:it )?to)", re.IGNORECASE)
_UNDERSCORE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_]*)\s*(下划线|underscore)\s*([A-Za-z0-9]+)(?![A-Za-z0-9])", re.IGNORECASE)
_NOT_AN_IDENTIFIER = frozenset("a an the this that one word use with and or your my its is".split())
_FLAG = re.compile(r"(?<=[A-Za-z0-9]) *(?:杠杠|(?:\bdash dash\b)) *([A-Za-z][A-Za-z0-9-]*)", re.IGNORECASE)
_URL_PATH = re.compile(rf"(?<![\w@])((?:[A-Za-z0-9-]+\.)+(?:com|org|net|io|ai|dev|app|cn|edu|gov|co|me)(?:/[\w-]+)*)\s*(?:slash|斜杠)\s*([A-Za-z0-9][\w-]*)", re.IGNORECASE)
_AND_OR = re.compile(r"\band\s*(?:slash|斜杠|/)\s*or\b", re.IGNORECASE)


_COMMAND_CUE = re.compile(r"(?:\b(?:run|type|use|enter|try|call|do|send|then|with|via|execute|invoke|press|say)|[\u4e00-\u9fff，。：、,.:;!?])\s*$", re.IGNORECASE)
_ALSO_A_VERBS_OBJECT = frozenset(("memory", "cost", "context", "plan", "review", "usage", "export", "fast"))   # "slash memory usage in half"
_NOT_A_FILE = frozenset("a an the said says is was are and or but that this it not no me my we you he she they to of in on".split())


def _dot(m: re.Match) -> str:
    left = m.group(1)
    return m.group() if left.lower() in _NOT_A_FILE or left.isdigit() else f"{left}.{m.group(2).lower()}"


def _slash(m: re.Match) -> str:
    text, said = m.string, m.group()[:1]
    before, after = text[:m.start()], text[m.end():]
    spoken = m.group("name")
    name = _TWO_WORDS.get(re.sub(r"[\s-]+", " ", spoken.lower()), spoken.lower() if spoken.lower() in _COMMANDS else spoken)
    known = name in _COMMANDS
    if said == "/" and not m.group("gap"):                       # already written as a command: only the hyphen of code-review
        return "/" + name if known and " " in spoken else m.group()
    if _TALKS_ABOUT_IT.search(before) or (_NOT_A_COMMAND_BEFORE.search(before) and not (known and said == "/")):
        return m.group()
    alone = not before.strip() and not after.strip(" .。!！")
    chinese = (not after.strip() or not re.match(r"\s*[A-Za-z]", after)) and bool(_CJK.search(before[-4:] or after[:4]))
    if known and not (alone or chinese) and re.match(r"\s*[A-Za-z]", after) and not _COMMAND_CUE.search(before):
        # English prose going on after it: a command only at the very start, and not when "slash" can be the verb.
        if before.strip() or name in _ALSO_A_VERBS_OBJECT:
            return m.group()
    if not (known or alone or chinese):
        return m.group()
    glue = " " if before and re.search(r"[A-Za-z0-9\u4e00-\u9fff]$", before) else ""
    return f"{glue}/{name if known or not alone else name.lower()}"


def _underscore(m: re.Match) -> str:
    if m.group(2).lower() == "underscore" and (m.group(1).lower() in _NOT_AN_IDENTIFIER or m.group(3).lower() in _NOT_AN_IDENTIFIER):
        return m.group()
    return f"{m.group(1)}_{m.group(3)}"


def _at(m: re.Match) -> str:
    if "at" == re.sub(r"[^a-z]", "", m.group()[len(m.group(1)):].strip().lower()[:3]) and not _MAIL_BEFORE.search(m.string[max(0, m.start() - 40):m.start()]):
        return m.group()                                         # "look at github.com" is not an address
    return f"{m.group(1)}@{m.group(2)}"


def write_symbols(text: str) -> str:
    """Commands, file names, addresses and flags as they are typed; everything else untouched."""
    if not text or not re.search(r"[A-Za-z]", text):
        return text
    out = _AND_OR.sub("and/or", text)
    out = _DOT.sub(_dot, out)
    out = _AT.sub(_at, out)
    while (step := _URL_PATH.sub(r"\1/\2", out)) != out:
        out = step
    out = _UNDERSCORE.sub(_underscore, out)
    out = _FLAG.sub(r" --\1", out)
    out = _SLASH.sub(_slash, out)
    # A command alone is sent as it is: no full stop after it.
    return re.sub(r"^(/[\w-]+)[.。]$", r"\1", out.strip()) if out != text or text.startswith("/") else out
