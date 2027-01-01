"""What each local speech engine is for, in the app's two languages: Studio, the command line and the MCP server show
this one text. Numbers were measured on an M3 Max; "no" means the engine cannot do it at all."""

from __future__ import annotations

GUIDE: dict[str, dict[str, dict[str, str]]] = {
    "voxcpm2": {
        "best": {"en": "finished voice-overs, and speaking in your own cloned voice", "zh": "正式配音，用你自己的声音朗读"},
        "good": {"en": "48 kHz sound, many built-in voices, cloning, five tones or a tone in your own words",
                 "zh": "48 kHz 音质，内置音色多，能克隆，有五种语气，也可以自己写语气"},
        "weak": {"en": "about 3 s before it starts, uses about 5.6 GB of memory; with a tone, a voice cloned from under 10 s "
                       "may sound like someone else", "zh": "约 3 秒后才开口，约占 5.6 GB 内存；克隆录音不到 10 秒时，加语气可能不像本人"},
    },
    "indextts": {
        "best": {"en": "a cloned voice that has to sound happy, sad or angry", "zh": "让克隆的声音带上情绪"},
        "good": {"en": "faithful cloning, five clear emotions, many built-in voices; Chinese, English, Japanese, Spanish, Arabic",
                 "zh": "克隆还原度高，五种情绪明显，内置音色多；支持中、英、日、西、阿语"},
        "weak": {"en": "the slowest engine here, slower than real time with its checks on; no tone in your own words",
                 "zh": "这里最慢的一个，加上读音检查后慢于实时；不能自己写语气"},
    },
    "longcat": {
        "best": {"en": "long sentences in a cloned voice", "zh": "用克隆的声音读长句"},
        "good": {"en": "cloning, many built-in voices, a long sentence takes no longer than a short one",
                 "zh": "能克隆，内置音色多，长句和短句一样快"},
        "weak": {"en": "Chinese and English only, uses about 6.3 GB of memory; no tones", "zh": "只有中文和英文，约占 6.3 GB 内存；没有语气"},
    },
    "llada": {
        "best": {"en": "voice assistants and quick replies", "zh": "语音助手、一问一答"},
        "good": {"en": "starts in about 0.1 s once loaded, mixes Chinese and English, eight tones and Cantonese, acts out "
                       "[laugh] and [sigh]", "zh": "载入后约 0.1 秒开口，中英混说自然，有八种语气和粤语，[laugh]、[sigh] 会真的笑和叹气"},
        "weak": {"en": "one woman's voice, no cloning; tones are weaker in English", "zh": "只有一个女声，不能克隆；英文的语气较弱"},
    },
    "kokoro": {
        "best": {"en": "light everyday reading on any Mac", "zh": "日常朗读，配置低的 Mac 也能用"},
        "good": {"en": "small, runs on the CPU, about 4 times faster than real time", "zh": "体积小，用 CPU，约为实时的 4 倍"},
        "weak": {"en": "flatter, and misreads more than the larger engines; no cloning, no tones", "zh": "声音较平，读错比大引擎多；不能克隆，没有语气"},
    },
    "phonon": {
        "best": {"en": "instant English", "zh": "需要马上开口的英文"},
        "good": {"en": "starts in about 30 ms, 74 MB, runs on the CPU, American and British voices", "zh": "约 30 毫秒开口，只有 74 MB，用 CPU，有美音和英音"},
        "weak": {"en": "English only; no cloning, no tones", "zh": "只有英文；不能克隆，没有语气"},
    },
    "apple": {
        "best": {"en": "trying things out without a download", "zh": "不想下载，先试试"},
        "good": {"en": "already on your Mac, runs on the CPU", "zh": "Mac 自带，用 CPU"},
        "weak": {"en": "the plainest sound; no cloning, no tones", "zh": "声音最普通；不能克隆，没有语气"},
    },
}
PARTS = ("best", "good", "weak")


def guide(engine: str, lang: str = "en") -> dict[str, str]:
    """``{"best", "good", "weak"}`` of a local engine in ``lang``; {} for one without a text (the cloud engines)."""
    return {part: GUIDE[engine][part][lang] for part in PARTS} if engine in GUIDE else {}
