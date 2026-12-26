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
# Both words are real, so a word changes only where the text next to it says which one it is; a list of exceptions
# would never be complete (point cloud, cloud credits, 每天做20道). No sign: nothing changes.
#
# "cloud" is Claude when the take names an AI assistant AND it stands where an assistant would: listed with one
# (Codex 跟 cloud), asked or used like one (问 cloud, ask cloud to), owned (我的 cloud), acting (cloud 呢, cloud 会).
_ASSISTANT = r"(?:chat\s?gpt|gpt(?:[\s-]?\d[\d.]*)?|code\s?x|codex|claude(?:\s+code)?|anthropic|opus|sonnet|haiku|gemini|copilot|cursor)"
_ASSISTANTS = re.compile(_B0 + _ASSISTANT + _B1, re.IGNORECASE)
_CLOUD_MODEL = re.compile(_B0 + r"cloud(?=[\s,，、]+(?:opus|sonnet|haiku|fable)" + _B1 + ")", re.IGNORECASE)
_CLOUD_APP = re.compile(_B0 + r"cloud(?=\s*(?:的\s*)?(?:desktop|cli|max|pro)" + _B1 + ")", re.IGNORECASE)
_CLOUD = re.compile(_B0 + r"cloud" + _B1, re.IGNORECASE)
_JOIN = r"\s*(?:以及|还是|还有|或者?是?|和|跟|与|、|,|，|\band\b|\bor\b|\bvs\.?|\bversus\b|\bthan\b)\s*"
_SAID_BETWEEN = r"(?:(?:呃|嗯|这个|那个|用|说|是|再是|然后|就是|the)[，,\s]*)*"
_BESIDE_BEFORE = re.compile(_B0 + _ASSISTANT + rf"(?:\s*(?:的|cli|api))?{_JOIN}{_SAID_BETWEEN}$", re.IGNORECASE)
_BESIDE_AFTER = re.compile(rf"\s*{_JOIN}{_SAID_BETWEEN}" + _ASSISTANT + _B1, re.IGNORECASE)
_TREATED_AS_ONE = re.compile(
    r"(?:用|问|让|叫|找|请|告诉|通过|订阅|升级|我的|你的|我们的|你们的|他的|这个|那个|既然|再是|或者是?|以及|比如说?|本地的这个|"
    r"(?<![A-Za-z])(?:ask|asked|asking|tell|told|telling|let|use|using|used|prefer|like|i mean),?)\s*$", re.IGNORECASE)
_ACTS_LIKE_ONE = re.compile(
    r"\s*(?:呃|嗯)?[，,]?\s*(?:呢|会(?!议)|能|可以|自己|它|他|说|写|回答|帮|觉得|认为|现在|目前|计续|继续|为什么|给|都|比|来(?!回)|均分|单独|在跑|"
    r"的(?:这个|一些|那个)?\s*(?:订阅|额度|降级|会员|账号|套餐|回答|skill|插件|话|时候|max|pro)|之前的|开源的|"
    r"(?:is|was|can|could|will|would|has|had|does|did|said|says|to|thinks?|wrote|writes|gave)\b)", re.IGNORECASE)
_THE_CLOUD_BEFORE = re.compile(
    r"(?:(?<![A-Za-z])(?:the|a|in|on|to|from|via|our|your|local|google|alibaba|ali|aws|amazon|azure|tencent|huawei|oracle|ibm|i|new|neo|private|"
    r"public|hybrid|multi|sovereign|sound|word|tt)|本地|云端?|公有|私有|阿里|腾讯|华为|谷歌|各种|这种|一[朵片团个]|放到?|传到?|上传|部署[在到]?)[\s-]*(?:和|跟|或者?|or|and|vs\.?)?\s*$", re.IGNORECASE)
# A Latin word right before or after it makes a compound (point cloud, cloud SQL), unless that word is one of these.
_COMPOUND_BEFORE = re.compile(
    r"(?<![A-Za-z])(?!(?:and|or|vs|versus|than|ask|asked|asking|tell|told|telling|let|use|using|used|prefer|like|mean|but|so|then|my|because|if|when|trigger)\s)[A-Za-z][\w.+-]*\s+$", re.IGNORECASE)
_COMPOUND_AFTER = re.compile(
    r"\s+(?!(?:and|or|vs|versus|than|is|was|can|could|will|would|has|had|does|did|said|says|to|thinks?|wrote|writes|gave|desktop|cli|max|pro|opus|sonnet|haiku|fable)\b)[A-Za-z]", re.IGNORECASE)
_THE_CLOUD_AFTER = re.compile(
    r"\s*(?:-|[上端里]|版本|计算|服务|存储|环境|模型|引擎|平台|厂商|公司|同步|备份|这个词|那个词|单词|这个单词|那个单词|图标|(?:和|跟|or|and|vs\.?)\s*(?:本地|local|边缘|edge))", re.IGNORECASE)

# 100道 / 100到 is 100刀 (dollars) where a price is being named: 100道的 pro plan, 会员每个月20道, 300道 API credit.
_PLAN = r"(?:plan|credits?|subscription|订阅|套餐|会员|额度|月费|年费)"
_ABOUT_PLANS = re.compile(_PLAN, re.IGNORECASE)
_DOLLARS_OF_PLAN = re.compile(rf"(?<=\d)\s*[道到](?=的\s*(?:这个|那个|那种)?\s*[A-Za-z ]{{0,12}}{_PLAN})", re.IGNORECASE)
_DOLLARS_OF_CREDIT = re.compile(r"(?<=\d)\s*道(?=\s*(?:的\s*)?(?:[A-Za-z]+\s+)?credits?" + _B1 + ")", re.IGNORECASE)
_DOLLARS_OF_TIER = re.compile(r"(?<![\d.])(?<!第)(20|100|200)\s*[道到](?=\s*(?:max|pro|plus|ultra)\s*(?:plan|订阅|套餐|会员))", re.IGNORECASE)
_DOLLARS_EACH_MONTH = re.compile(r"(?:(?<=每月)|(?<=每个月)|(?<=一个月))(\s*\d+)\s*道(?=\s*(?:[，。！？,.!?的吧了左右]|$))|(\d+)\s*道(?=\s*(?:每个?月|一个?月|/月|[一每]年))")
_DOLLARS_AFTER_A_PRICE_VERB = re.compile(r"((?:变成|升级?到|降到|涨到|花了?|付了?|充了?|收费?|只要|要|月费是?|年费是?|价格是?)\s*\d+)\s*道(?=\s*(?:的?\s*[，。！？,.!?]|的?$|吧|了|左右|美))")
_THINGS_IN_DAO = re.compile(r"\d\s*道\s*的?[^，。！？,.!?]{0,6}?(?:题|菜|工序|手续|防线|关卡|门|坎|光|疤|伤|裂|程序|考)|题目|[做刷考试习例答]题|考试|[做点上炒烧]菜|复习|练习|作业|数学")


def by_context(text: str) -> str:
    """Pick between words that sound alike by what else the take says; without a clear sign nothing changes."""
    if _ABOUT_PLANS.search(text):
        for named in (_DOLLARS_OF_PLAN, _DOLLARS_OF_CREDIT):     # "100道的 plan" says it by itself
            text = named.sub("刀", text)
        text = _DOLLARS_OF_TIER.sub(r"\1刀的", text)              # 从 100 到 max plan
        if not _THINGS_IN_DAO.search(text):
            text = _DOLLARS_EACH_MONTH.sub(lambda m: f"{m.group(1) or m.group(2)}刀", text)
            text = _DOLLARS_AFTER_A_PRICE_VERB.sub(r"\1刀", text)
    if not _CLOUD.search(text):
        return text
    text = _CLOUD_MODEL.sub("Claude", text)
    if not _ASSISTANTS.search(text):
        return text
    text = _CLOUD_APP.sub(lambda m: m.group() if re.search(r"(?:google|codex|cursor|云)\s*$", m.string[:m.start()], re.I) else "Claude", text)

    def pick(m: re.Match) -> str:
        before, after = m.string[max(0, m.start() - 30):m.start()], m.string[m.end():m.end() + 30]
        if _THE_CLOUD_BEFORE.search(before) or _THE_CLOUD_AFTER.match(after) or _COMPOUND_AFTER.match(after):
            return m.group()
        listed = _BESIDE_BEFORE.search(before)
        if not listed and _COMPOUND_BEFORE.search(before):
            return m.group()
        return "Claude" if listed or _BESIDE_AFTER.match(after) or _TREATED_AS_ONE.search(before) or _ACTS_LIKE_ONE.match(after) else m.group()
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
