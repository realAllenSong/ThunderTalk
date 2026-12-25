"""Built-in vocabulary for the AI era, and safe spelling fixes for it.

``BUILTIN_TERMS`` are product, company and tool names people dictate every day
but recognizers often mangle (Claude Code, ChatGPT, MCP…). They are appended
after the user's own hotwords wherever the engine has room for a longer list
(cloud engines and Apple Speech; see ``asr.AsrEngine._hotword_list``), so the
user's words always come first.

``normalize`` only fixes how an already-recognized term is written: case and
the space inside compound brand names ("chat gpt" → "ChatGPT", "github" →
"GitHub"). It never turns one word into a different word, so it is safe on
every engine's output.

``_MISHEARD`` is the one exception: a few fixed mishearings measured on the
tech-dictation eval (2026-11-18) that are practically never meant literally
("Cloud Code" for Claude Code, "SuperBase" for Supabase). Each was checked
against every reference transcript in the eval and training corpora.
``by_context`` handles pairs where both words are real ("cloud"/Claude,
100道/100刀): the rest of the take has to say which one it is.
"""

from __future__ import annotations

import re

BUILTIN_TERMS: tuple[str, ...] = (
    # AI companies, models and assistants
    "Claude", "Claude Code", "Anthropic", "OpenAI", "ChatGPT", "Codex", "GPT", "Gemini",
    "DeepMind", "DeepSeek", "Qwen", "Kimi", "Grok", "xAI", "Mistral", "Llama", "Perplexity",
    "Midjourney", "Sora", "Whisper", "ElevenLabs", "Groq", "Hugging Face", "Ollama",
    "Claude Desktop", "Fable", "Opus", "Sonnet", "Haiku", "Argon", "Astra", "Antigravity",
    "NVIDIA", "CUDA", "MLX", "PyTorch", "LangChain",
    # developer tools
    "Cursor", "Copilot", "GitHub", "VS Code", "Xcode", "Homebrew", "Docker", "Kubernetes",
    "Vercel", "Supabase", "Cloudflare", "Next.js", "Node.js", "TypeScript", "JavaScript",
    "Python", "React", "SwiftUI", "macOS", "iOS", "PyInstaller",
    # acronyms
    "MCP", "CLI", "API", "SDK", "LLM", "RAG", "JSON", "YAML", "TTS", "ASR", "UI", "PR",
    # apps
    "Notion", "Figma", "Slack", "Discord", "Telegram", "Obsidian", "Markdown", "ThunderTalk",
    # Chinese products
    "豆包", "通义千问", "文心一言", "智谱", "小红书", "抖音", "哔哩哔哩",
)

# (pattern, replacement). Whole words only; case-insensitive unless noted.
# "\b" would not split "用ios" (CJK counts as a word character), so the
# boundaries are "not an ASCII letter or digit".
# Identifiers, paths, URLs and emails ("qwen3-asr", "github.com", "a/ios/b")
# are left alone too.
_B0, _B1 = r"(?<![A-Za-z0-9_\-./@])", r"(?![A-Za-z0-9_\-/@]|\.[A-Za-z0-9])"
_FIXES: list[tuple[re.Pattern, str]] = [
    (re.compile(_B0 + p.removeprefix(r"\b").removesuffix(r"\b") + _B1, re.IGNORECASE), r) for p, r in (
    (r"\bchat\s?gpt\b", "ChatGPT"),
    (r"\bopen\s?ai\b", "OpenAI"),
    (r"\bgit\s?hub\b", "GitHub"),
    (r"\bhugging\s?face\b", "Hugging Face"),
    (r"\beleven\s?labs\b", "ElevenLabs"),
    (r"\bdeep\s?seek\b", "DeepSeek"),
    (r"\bdeep\s?mind\b", "DeepMind"),
    (r"\bpy\s?torch\b", "PyTorch"),
    (r"\blang\s?chain\b", "LangChain"),
    (r"\btype\s?script\b", "TypeScript"),
    (r"\bjava\s?script\b", "JavaScript"),
    (r"\bnext\.?js\b", "Next.js"),
    (r"\bnode\.?js\b", "Node.js"),
    (r"\bmac\s?os\b", "macOS"),
    (r"\bvs\s?code\b", "VS Code"),
    (r"\bclaude\s+code\b", "Claude Code"),
    (r"\bthunder\s?talk\b", "ThunderTalk"),
    (r"\bswift\s?ui\b", "SwiftUI"),
    (r"\bxcode\b", "Xcode"),
    (r"\bios\b", "iOS"),
    (r"\bi\s+cloud\b", "iCloud"),
    (r"\banthropic\b", "Anthropic"),
    (r"\bnvidia\b", "NVIDIA"),
    (r"\bsupabase\b", "Supabase"),
    (r"\bcloudflare\b", "Cloudflare"),
    (r"\bollama\b", "Ollama"),
    (r"\bqwen\b", "Qwen"),
    (r"\bcodex\b", "Codex"),
)]
# Known mishearings → the term (see the module docstring). Not after "Google"
# ("Google Cloud Code" is a real product).
_MISHEARD: list[tuple[re.Pattern, str]] = [
    (re.compile(_B0 + p + _B1, re.IGNORECASE), r) for p, r in (
    (r"(?<!google )cloud\s+code", "Claude Code"),
    (r"super\s?base", "Supabase"),
    (r"quinn\s?3", "Qwen3"),
    (r"code\s?ex|codax", "Codex"),
    (r"rebot", "rebuttal"),                 # not a word; seen once in 40 real dictations with the second model
)] + [(re.compile(_B0 + r"gbt(?=[\s-]?\d)", re.IGNORECASE), "GPT")]   # "GBT5.6" (digit follows)

# Lower-case acronyms become upper case only when they stand alone (so "api"
# → "API" but "rapid" and "qwen3-asr" are untouched). Mixed-case input is
# left alone ("Api" may be a name).
_ACRONYMS = ("mcp", "cli", "api", "sdk", "llm", "json", "yaml", "cuda", "mlx", "gpt", "tts", "asr")
_ACRONYM_RE = re.compile(_B0 + "(" + "|".join(_ACRONYMS) + ")" + _B1)


# ── Two words that sound the same: what the rest of the take is about decides (2026-12-25) ──
# "cloud" is Claude when the take also names AI assistants, unless it reads as the cloud (在 cloud 上, the cloud,
# Google Cloud, Codex Cloud, cloud storage). Next to a Claude model or app name it needs no other sign.
_ASSISTANTS = re.compile(_B0 + r"(?:chat\s?gpt|gpt(?:[\s-]?\d[\d.]*)?|codex|claude|anthropic|opus|sonnet|haiku|gemini|cursor|copilot)" + _B1, re.IGNORECASE)
_CLOUD_MODEL = re.compile(_B0 + r"cloud(?=[\s,，、]+(?:opus|sonnet|haiku|fable)" + _B1 + ")", re.IGNORECASE)
_CLOUD_APP = re.compile(_B0 + r"cloud(?=\s*(?:的\s*)?(?:desktop|cli|max|pro)" + _B1 + ")", re.IGNORECASE)
_CLOUD = re.compile(_B0 + r"cloud" + _B1, re.IGNORECASE)
_THE_CLOUD_BEFORE = re.compile(
    r"(?:(?<![A-Za-z])(?:the|a|in|on|to|from|via|our|your|my|local|google|alibaba|ali|aws|amazon|azure|tencent|huawei|oracle|ibm|i|new|neo|private|"
    r"public|hybrid|multi|sovereign|codex|cursor|sound|word|tt)|本地|云端?|公有|私有|阿里|腾讯|华为|谷歌|各种|这种|放到?|传到?|上传|部署[在到]?)[\s-]*(?:和|跟|或者?|or|and|vs\.?)?\s*$", re.IGNORECASE)
_THE_CLOUD_AFTER = re.compile(
    r"\s*(?:(?:platform|computing|storage|run|servers?|services?|providers?|native|functions?|asr|tts|engines?|models?|voices?|sync|backup|"
    r"drive|gpus?|api|based|hosting|company|companies|infra|infrastructure|agents?|environment|session)\b|[上端里]|版本|计算|服务|存储|环境|模型|引擎|平台|厂商|公司|同步|备份|"
    r"(?:和|跟|or|and|vs\.?)\s*(?:本地|local))", re.IGNORECASE)
# 100道 / 100到 is 100刀 (dollars) in a take about plans and credits: 100道的 pro plan. 100道题 stays.
_PLAN = r"(?:plan|credits?|subscription|订阅|套餐|会员|额度|月费|年费)"
_DOLLARS_OF_PLAN = re.compile(rf"(?<=\d)\s*[道到](?=的\s*(?:这个|那个|那种)?\s*[A-Za-z ]{{0,12}}{_PLAN})", re.IGNORECASE)
_DOLLARS_ALONE = re.compile(r"(?<!每天)(?<!每天\d)(?<!每天\d\d)(?<=\d)\s*道(?=的?\s*(?:[，。！？,.!?]|$|吧|了|左右|美|每个?月|一个?月|/月))")
_ABOUT_PLANS = re.compile(_PLAN, re.IGNORECASE)
_THINGS_IN_DAO = re.compile(r"\d\s*道\s*的?[^，。！？,.!?]{0,6}?(?:题|菜|工序|手续|防线|关卡|门|坎|光|疤|伤|裂|程序|考)|题目|[做刷考试习例答]题|考试|[做点上炒烧]菜")


def by_context(text: str) -> str:
    """Pick between words that sound alike by what else the take says; without a clear sign nothing changes."""
    if _ABOUT_PLANS.search(text):
        text = _DOLLARS_OF_PLAN.sub("刀", text)              # "100道的 plan" says it by itself
        if not _THINGS_IN_DAO.search(text):
            text = _DOLLARS_ALONE.sub("刀", text)
    if not _CLOUD.search(text):
        return text
    text = _CLOUD_MODEL.sub("Claude", text)
    assistants = bool(_ASSISTANTS.search(text))

    def pick(m: re.Match) -> str:
        before, after = m.string[max(0, m.start() - 16):m.start()], m.string[m.end():m.end() + 20]
        if not assistants or _THE_CLOUD_BEFORE.search(before) or _THE_CLOUD_AFTER.match(after):
            return m.group()
        return "Claude"
    if assistants:
        text = _CLOUD_APP.sub(lambda m: m.group() if re.search(r"(?:google|codex|cursor|云)\s*$", m.string[:m.start()], re.I) else "Claude", text)
    return _CLOUD.sub(pick, text)


def normalize(text: str) -> str:
    """Fix the spelling of known terms in recognized text, and pick between sound-alikes by context."""
    if text:
        text = by_context(text)
    if not text or not any(c.isascii() and c.isalpha() for c in text):
        return text
    for pat, rep in _MISHEARD + _FIXES:
        text = pat.sub(rep, text)
    return _ACRONYM_RE.sub(lambda m: m.group(1).upper(), text)


def merged(user_words: list[str], include_builtin: bool = True) -> list[str]:
    """User words first, then built-in terms not already present (case-insensitive)."""
    out, seen = [], set()
    for w in list(user_words or []) + (list(BUILTIN_TERMS) if include_builtin else []):
        w = (w or "").strip()
        if w and w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
    return out
