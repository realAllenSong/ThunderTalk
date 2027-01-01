"""The voice of LLaDA3.0-Live (inclusionAI, Apache-2.0) on MLX, through the vendored ``third_party/llada_talker``.

LLaDA3.0-Live is a full-duplex speech model; only its Talker (text to speech) is fetched here. One woman's voice reads
Chinese, English and the two mixed. No cloning. It makes 80 ms of audio at a time, so the speech API sends the sound
while the sentence is still being made (``stream``).

The model takes a delivery direction (``speak --style``) and sounds written into the text, such as ``[laugh]``.
"""
from __future__ import annotations

import re
import sys
import threading
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from thundertalk.core.gpu_lock import GPU_LOCK, URGENT
from thundertalk.core.mlx_runtime import mlx_context, preemptible, serialized_mlx
from thundertalk.core.tts_backends.base import BackendInfo, BackendVoice, Download, TtsBackend

REPO, REVISION = "mlx-community/LLaDA3.0-Live-8bit", "8688472fb96410694ea09a6700433eba2302a849"
MODEL_DIR = "llada3-live-8bit"
MODEL_FILES = ("talker/config.json", "talker/model.safetensors", "talker/tokenizer.json", "talker/tokenizer_config.json")
SR = 24000
FRAMES_PER_S = 12.5
BASE_SEED = 43           # the model's own default seed
QUIET_FRAMES = 20        # 1.6 s of silence after the last word ends a line; pauses inside one are shorter
# The model card reads at most 148 Chinese characters or 480 English ones in one go. The pipeline's hard limits are
# 80 and 200 characters times this.
MAX_CHUNK_SCALE = 1.85
TAGS = ("laugh", "cry", "sigh", "cough", "throat_clean", "exhale", "awkward_smile", "sneeze", "burp", "break", "prolong")
_TAG = re.compile(rf"\[(?:{'|'.join(TAGS)})\]")

VOICE = BackendVoice(id="llada:live", name="LLaDA", language="multi", gender="f",
                     blurb_en="Chinese and English · female", blurb_zh="中英文 · 女声")


def _third_party() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[3]))
    return base / "third_party"


def speakable(text: str) -> bool:
    """False when ``text`` has letters outside Latin, Greek and Chinese (kana, hangul, Cyrillic …): the model does not
    refuse them, it says something else."""
    return not any(c >= "\u0400" and c.isalpha() and not ("\u3400" <= c <= "\u9fff" or "\uf900" <= c <= "\ufaff"
                                                         or "\uff21" <= c <= "\uff5a" or c in "〇々") for c in text)


_CJK = re.compile("[\u4e00-\u9fff]")
_ZH_DIGIT = dict(zip("0123456789", "零一二三四五六七八九"))
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_FOLDERS = re.compile(r"(?<![\w./:~])~?/(?:[\w.\-]+/)*(?=[\w.\-])")                      # ~/.config/app.json: its last name
_WEB = re.compile(r"\b(?:https?://)?(?:www\.)?((?:[A-Za-z0-9\-]+\.)+(?:com|org|net|io|ai|dev|app|cn|co|edu|gov|me|tv|cc|uk|jp|de|fr|eu|us|xyz|info|tech|site))(/[\w\-./]*)?(?![\w@])")
_FILE_TYPES = ("pdf|docx?|xlsx?|pptx?|txt|md|csv|json|ya?ml|html?|css|jsx?|tsx?|py|sh|zip|dmg|png|jpe?g|gif|svg|mp3|mp4|"
               "mov|wav|m4a|srt|vtt|log|toml|xml")
_FILE = re.compile(rf"(?<=[A-Za-z0-9_\-])\.({_FILE_TYPES})\b", re.I)
_WORD_FILE_TYPES = {"zip", "gif", "log"}       # said as words, the others letter by letter
_DECADE = re.compile(r"\b(1[1-9]|20)([1-9])0['’]?s\b")
_TENS = dict(zip("123456789", "tens twenties thirties forties fifties sixties seventies eighties nineties".split()))


_LONG_DATE = re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+"
                        r"(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s+((?:1[5-9]|20)\d\d)\b)?(?!:)")
_ISO_DATE = re.compile(r"(?<![\w\-])((?:19|20)\d\d)-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?![\w\-])")
_MONTHS = "January February March April May June July August September October November December".split()


def is_chinese(text: str, language: str = "") -> bool:
    """The script decides; ``language`` only for a text without letters ("¥3,500", "-3℃")."""
    return bool(_CJK.search(text)) or (language in ("chinese", "zh") and not re.search("[A-Za-z]", text))


def _digits(s: str) -> str:
    return "".join(_ZH_DIGIT[c] for c in s)


def _names(text: str, dot: str) -> str:
    """File names and web addresses the way people read them out."""
    def ext(m):
        e = m[1].lower()
        return f" {dot} " + (e if e in _WORD_FILE_TYPES else " ".join(e.upper()))

    def web(m):
        return re.sub(r"\s+", " ", (m[1] + (m[2] or "")).rstrip("./").replace(".", f" {dot} ").replace("/", " ")).strip()
    text = _FOLDERS.sub("", text)
    text = _WEB.sub(web, text)
    text = _FILE.sub(ext, text)
    return re.sub(r"(\[\w+\])|(?<=[A-Za-z0-9])_(?=[A-Za-z0-9])", lambda m: m[1] or " ", text)      # [throat_clean] stays


def prepare(text: str, language: str = "") -> str:
    """Digits, dates, prices, codes and file names written the way they are said. The Talker guesses at some of them:
    in our test it read "¥12,999" as "一晚 2999" and "2027-01-08" as "1 月 21 日". The script decides the language, so an
    English line inside a Chinese text is read as English."""
    from thundertalk.core.text_norm import normalize
    zh = is_chinese(text, language)
    text = _names(_THOUSANDS.sub("", text), "点" if zh else "dot")
    if zh:
        text = re.sub(r"(?<![\d/])24/7(?![\d/])", "二十四七", text)
        text = re.sub(r"(?<![\w.])[vV]?(\d+(?:\.\d+){2,})(?![\w.])", lambda m: "点".join(_digits(p) for p in m[1].split(".")), text)
        text = re.sub(r"(?<![\w/.])(0?[1-9]|1[0-2])/(1[3-9]|2\d|3[01])(?![\d/.])", lambda m: f"{int(m[1])}月{int(m[2])}日", text)
        text = re.sub(r"(?<![A-Za-z0-9])([A-Z]{1,3})(\d*)-(\d{2,})(?![\w.])",            # an order number, not "minus"
                      lambda m: f"{' '.join(m[1])} {_digits(m[2])} {_digits(m[3])}", text)
        text = re.sub(r"((?:码|单号|编号|尾号|卡号|账号|工号|学号)\s*(?:是|为|：|:)?\s*)(\d{3,})(?!\d*[.%])", lambda m: m[1] + _digits(m[2]), text)
        text = re.sub(r"(?<![\d.])(\d{3,4})(?=\s*(?:会议室|教室|房间|号房|室))", lambda m: _digits(m[1]), text)
    else:
        from thundertalk.core.tts_backends import en_numbers as en
        text = re.sub(r"(?<![\d/])24/7(?![\d/])", "twenty-four seven", text)
        text = _ISO_DATE.sub(lambda m: f"{_MONTHS[int(m[2]) - 1]} {int(m[3])}, {m[1]}", text)
        text = _LONG_DATE.sub(lambda m: f"{m[1]} {en.ordinal(int(m[2]))}" + (f", {en.year(int(m[3]))}" if m[3] else "")
                              if 1 <= int(m[2]) <= 31 else m[0], text)
        text = re.sub(r"(?<![\w/.])(0?[1-9]|1[0-2])/(1[3-9]|2\d|3[01])(?![\d/.])",
                      lambda m: f"{_MONTHS[int(m[1]) - 1]} {en.ordinal(int(m[2]))}", text)
        text = re.sub(r"\$(\d{4,9})(?![\d.])(?!\s*(?:thousand|million|billion|trillion|[kKmMbB]\b))",
                      lambda m: en.cardinal(int(m[1])) + " dollars", text)
        text = _DECADE.sub(lambda m: f"{en.cardinal(int(m[1]))} {_TENS[m[2]]}", text)
        text = re.sub(r"(?<![\d.,\-:/])(1)(\d{3})(?=\s+[a-z])(?!\s+(?:am|pm)\b)",
                      lambda m: m[0] if 1100 <= int(m[0]) else en.cardinal(int(m[0])), text)
    return normalize(text, "chinese" if zh else "english")


# The model knows its delivery directions in Chinese; an English one ("excited, fast") changes next to nothing.
_HEDGE = r"(?:a (?:bit|little|touch)|slightly|somewhat)\s+"
_DIRECTIONS = tuple((re.compile(rf"(?<!not )(?<!less )(?<!no )(?<!never )\b(?:{words})\b", re.I), said) for words, said in (
    (_HEDGE + r"(?:fast(?:er)?|quick(?:er)?|brisk)", "语速快一点"),
    (_HEDGE + r"slow(?:er)?", "语速慢一点"),
    (r"fast(?:er)?|quick(?:er|ly)?|rapid(?:ly)?|brisk", "语速非常快"),
    (r"slow(?:er|ly)?|unhurried", "语速非常慢"),
    (r"high(?:er)?[- ](?:pitch(?:ed)?|voice|tone)", "语调高"),
    (r"(?:low(?:er)?|deep(?:er)?)[- ](?:pitch(?:ed)?|voice|tone)", "语调低"),
    (r"loud(?:er|ly)?|shout(?:ing)?", "音量大"),
    (r"quiet(?:er|ly)?|soft(?:er|ly)?|whisper(?:ing|ed)?", "音量小"),
    (r"happy|happily|cheerful(?:ly)?|excited(?:ly)?|joyful(?:ly)?|upbeat|delighted|enthusiastic(?:ally)?", "喜悦"),
    (r"sad(?:ly)?|sorrowful(?:ly)?|melanchol(?:y|ic)|heartbroken", "悲伤"),
    (r"angry|angrily|furious(?:ly)?|annoyed", "愤怒"),
    (r"scared|afraid|fearful(?:ly)?|frightened|terrified", "恐惧"),
    (r"comforting|soothing|gentle|gently|warm(?:ly)?|tender(?:ly)?|reassuring|caring", "安慰"),
    (r"hurt|wronged|aggrieved", "委屈"),
    (r"playful(?:ly)?|cute|flirty|coy(?:ly)?", "撒娇"),
))


# Dialects by the names the model was taught (from the MLX port's list).
_DIALECTS = (("四川话|重庆话|sichuan(?:ese)?", "西南官话"), ("粤语|广东话|cantonese", "粤语"), ("上海话|shanghainese", "吴语"),
             ("湖南话|长沙话", "长沙话"), ("山东话", "胶辽官话"), ("东北话", "东北官话"), ("陕西话", "中原官话"),
             ("河北话", "冀鲁官话"), ("安徽话", "江淮官话"), ("闽南语|闽南话|hokkien", "闽南语"))


def direction(style: str) -> str:
    """The delivery direction in the model's own words. Chinese goes through as written; an English one becomes the
    Chinese labels it names, or stays as it is when it names none. A dialect goes alone."""
    style = (style or "").strip()
    for names, said in _DIALECTS:
        if re.search(names, style, re.I):
            return said
    if not style or _CJK.search(style):
        return style
    rest, found = style, []
    for pattern, said in _DIRECTIONS:
        if pattern.search(rest):
            found.append(said)
            rest = pattern.sub(" ", rest)
    return "，".join(found) or style


class LladaBackend(TtsBackend):
    preemptible = True
    streams = True
    info = BackendInfo(
        params="2.4B", language_codes=("zh", "en"), speed="llada",
        id="llada",
        name="LLaDA3.0-Live",
        blurb_en=("The voice of inclusionAI's LLaDA3.0-Live (8-bit MLX). One woman's voice for Chinese, English and "
                  "the two mixed. Starts speaking almost at once. No cloning. Apache-2.0."),
        blurb_zh=("inclusionAI LLaDA3.0-Live 的声音（8-bit MLX）。一个女声，中文、英文和中英混说都行，"
                  "几乎立刻开口。不支持克隆。Apache-2.0 许可。"),
        languages=("chinese", "english"),
        supports_presets=True,
        supports_clone=False,
        needs_gpu=True,
        downloads=(Download(kind="hf-dir", source=REPO, dest=MODEL_DIR, size_mb=2870, allow=MODEL_FILES,
                            revision=REVISION),),
    )
    sample_rate = SR
    tones = ("happy", "gentle", "sad", "angry", "afraid", "hurt", "playful", "whisper", "cantonese")

    def __init__(self, root: Optional[Path] = None) -> None:
        self._root = Path(root) if root is not None else None
        self._model = None
        self._lock = threading.Lock()

    # ── contract ─────────────────────────────────────────────────────────
    @property
    def model_dir(self) -> Path:
        if self._root is not None:
            return self._root
        from thundertalk.core.models import get_models_dir
        return get_models_dir() / MODEL_DIR

    def is_ready(self) -> bool:
        if self._root is None:
            from thundertalk.core.speech import download_ready
            if not all(download_ready(d) for d in self.info.downloads):
                return False
        return all((self.model_dir / f).is_file() for f in MODEL_FILES)

    def voices(self) -> list[BackendVoice]:
        return [VOICE]

    def supports_style(self, model: str = "") -> bool:
        return True

    def free_style(self) -> bool:
        return False            # it was taught a set of labels, not descriptions

    def words(self, text: str) -> str:
        return _TAG.sub("", text)

    def chunk_scale(self, voice, language: str, default: float) -> float:
        return min(default, MAX_CHUNK_SCALE)

    @serialized_mlx
    def load(self) -> None:
        if self._model is not None:
            return
        if not self.is_ready():
            from thundertalk.core.tts import TtsModelMissing
            raise TtsModelMissing(REPO)
        tp = str(_third_party())
        if tp not in sys.path:
            sys.path.insert(0, tp)
        from llada_talker import Talker
        with self._lock:
            if self._model is None:
                self._model = Talker(self.model_dir)

    @serialized_mlx
    def unload(self) -> None:
        with self._lock:
            self._model = None
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass

    def _frames(self, text: str, voice, language: str, seed: int, style: str):
        """(talker, its frame iterator, the most frames this text can need), or None when there is nothing to say."""
        if voice != VOICE.id:
            raise ValueError(f"not a LLaDA voice: {voice!r}" if isinstance(voice, str)
                             else "LLaDA has no voice cloning; use its built-in voice")
        if not speakable(text):
            raise ValueError("LLaDA speaks Chinese and English only; pick another voice for this text")
        zh = is_chinese(text, language)
        text = prepare(text, language).strip()
        if not any(c.isalnum() for c in text):
            return None
        self.load()
        talker = self._model
        if talker is None:                      # unloaded between load() and here
            raise RuntimeError("LLaDA was unloaded during generation")
        from thundertalk.core.tts import expected_seconds
        lang = "zh" if zh else "en"
        most = int(FRAMES_PER_S * (4 + 3 * expected_seconds(text, "chinese" if lang == "zh" else "english")))
        # one frame more than is taken: the talker raises at its own limit, this stops before it
        it = talker.stream(text, lang, instruct=direction(style), seed=(BASE_SEED + int(seed)) & 0x7FFFFFFF,
                           max_frames=min(most + 1, 8000), quiet=QUIET_FRAMES)
        return talker, it, min(most, 7999)

    def stream(self, text: str, voice, language: str = "chinese", *, seed: int = 0, style: str = "") -> Iterator[np.ndarray]:
        """Float32 chunks of 80 ms as they are made. The GPU is taken for one frame at a time, so a listener who is
        slow to fetch the next one never keeps it from dictation. Closing the iterator stops the synthesis."""
        got = self._frames(text, voice, language, seed, style)
        if got is None:
            return
        _, frames, most = got
        try:
            for _ in range(most):
                URGENT.wait_none()              # dictation goes first
                with GPU_LOCK, mlx_context():
                    frame = next(frames, None)
                if frame is None:
                    return
                yield np.asarray(frame, dtype=np.float32).reshape(-1)
        finally:
            frames.close()

    @serialized_mlx
    def generate(self, text: str, voice, language: str, *, seed: int = 0,
                 speed: float = 1.0, context: Optional[dict] = None) -> np.ndarray:
        got = self._frames(text, voice, language, seed, str((context or {}).get("style") or ""))
        if got is None:
            return np.zeros(0, dtype=np.float32)
        talker, frames, most = got
        out: list[np.ndarray] = []
        try:
            with GPU_LOCK, preemptible((talker, "backbone")):       # steps aside for dictation between frames
                for frame in frames:
                    out.append(np.asarray(frame, dtype=np.float32).reshape(-1))
                    if len(out) >= most:
                        break
        finally:
            frames.close()
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
