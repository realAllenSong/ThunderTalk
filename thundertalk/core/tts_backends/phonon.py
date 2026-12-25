"""Phonon 31M (Gradium, Apache-2.0): small, fast English TTS on the CPU, through its own Rust runtime (``ptts``).

A flow-matching transformer makes 80 ms of audio at a time, so speech starts about 20 ms after the request (M3 Max)
instead of after a whole sentence. English only, no cloning here. The 30 voices come from the gradium/phonon-voices
catalogue (Apache-2.0, designed voices, no recordings of real people).

Only the 31M English model is Apache-2.0. The smaller English ones and the other languages are CC BY-NC: do not swap
them in.
"""
from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from thundertalk.core.tts_backends import en_numbers
from thundertalk.core.tts_backends.base import BackendInfo, BackendVoice, Download, TtsBackend

REPO, REVISION = "gradium/phonon-31m-en", "a924866d9e6e2ad91fc3c797d3ef28587f021026"
VOICES_REPO, VOICES_REVISION = "gradium/phonon-voices", "6eb682034a8b7ddf8b0cc14664975b93f1bcb403"
MODEL_DIR, VOICES_DIR = "phonon-31m-en", "phonon-voices"
MODEL_FILES = ("config.json", "model.q8.gguf", "tokenizer.json", "tokenizer.5.0.0.json", "tokenizer.model",
               "tokenizer_config.json", "default-voice.safetensors", "LICENSE")
SAMPLE_RATE = 24000

# (catalogue id, name, gender, accent); the first one is the default voice
_CATALOGUE = (
    ("4SZHfMpw-p46Ywgs", "Harper", "f", "us"),
    ("NIWIOv5vTi5eRMj8", "Juniper", "f", "us"),
    ("NbpkqMVS3CJeq2j8", "Zoey", "f", "us"),
    ("vjFyp2BcCyTlUmYb", "Everly", "f", "us"),
    ("bXwrkHhURL1VFJdG", "Hadley", "f", "us"),
    ("nGzMHMPAWGaJFHOo", "Delia", "f", "us"),
    ("Bla6SbVMczYnOhfK", "Marlowe", "f", "us"),
    ("D6COLz20Hw7uh3UK", "Brooklyn", "f", "us"),
    ("LMDIYE0Oa377Qh6Z", "Easton", "m", "us"),
    ("40QrMVgAxFiUnP9f", "Micah", "m", "us"),
    ("0zLApsZfVLLNaEGl", "Trevor", "m", "us"),
    ("_6Aslh2DxfmnRLmP", "Russell", "m", "us"),
    ("qIxlZ7Ei8KvWlyQH", "Preston", "m", "us"),
    ("d9XCyhjo4JhkHF1d", "Miles", "m", "us"),
    ("6MFfc37kq0sBjBjy", "Sterling", "m", "us"),
    ("6PWnV0Nq4wu7RVBT", "Maeve", "f", "gb"),
    ("GgfEkEJtxZR7gnpy", "Freya", "f", "gb"),
    ("uem82D50GRv2Dwma", "Pippa", "f", "gb"),
    ("y9bQqIDnyxwqK01t", "Elodie-Rose", "f", "gb"),
    ("gDT1nz7Ie36ZhL-C", "Imogen", "f", "gb"),
    ("m9MxpY6IUGXtWp76", "Lottie", "f", "gb"),
    ("gfP44RlHwr2kEwk7", "Bryony", "f", "gb"),
    ("4rdlkbxRv4m3UQTW", "Tilly", "f", "gb"),
    ("X6NceqF285Gr04gb", "Alfie", "m", "gb"),
    ("YyKcxPG7iIgS3jsK", "Hugh", "m", "gb"),
    ("zUCxzrOrugTSis03", "Edwin", "m", "gb"),
    ("JOW0vchyswkQUMDS", "Spencer", "m", "gb"),
    ("dME3IWyZBvmh1n1q", "Toby", "m", "gb"),
    ("Zn7g6NxLqXlJb7Qi", "Teddy", "m", "gb"),
    ("CF0NgaMwHMMrHZn0", "Reuben", "m", "gb"),
)
_FILES = {name.lower(): vid for vid, name, _, _ in _CATALOGUE}
_EN = {("f", "us"): "American female", ("m", "us"): "American male", ("f", "gb"): "British female", ("m", "gb"): "British male"}
_ZH = {("f", "us"): "美式女声", ("m", "us"): "美式男声", ("f", "gb"): "英式女声", ("m", "gb"): "英式男声"}
_VOICES = [BackendVoice(id=f"phonon:{name.lower()}", name=name, language="english", gender=g,
                        blurb_en=_EN[g, a], blurb_zh=_ZH[g, a]) for _, name, g, a in _CATALOGUE]

# A whole number right before a full stop or a comma ("… a 404, then a 503.") got a stray syllable after it in many
# takes ("503 point"). With that number in words it never did. Fractions were misread too ("1/2 cup" as "100 cups").
# Everything else is left to the runtime's own reading of numbers, dates and units, which handles more than ours does.
_MONTH = (r"(?:Jan(?:uary|\.)?|Feb(?:ruary|\.)?|Mar(?:ch|\.)?|Apr(?:il|\.)?|May|June?\.?|July?\.?|Aug(?:ust|\.)?|"
          r"Sept?(?:ember|\.)?|Oct(?:ober|\.)?|Nov(?:ember|\.)?|Dec(?:ember|\.)?)")
_LAST_NUMBER = re.compile(r"(\b" + _MONTH + r"\s)?(?<![\w.,:$£€/#-])(\d{1,3}(?:,\d{3})+|\d+)"
                          r"(?=[.,;][\"')\]]*(?:\s|$)|[\"')\]]*\s*$)")
_FRACTION = re.compile(r"(?<![\w./$-])(\d+ )?(1/2|1/3|2/3|1/4|3/4|1/8|3/8|5/8|7/8)(?![\w/]|\.\d)")
_PARTS = {"2": "half", "3": "third", "4": "quarter", "8": "eighth"}


# Names and terms Phonon gets wrong, spelled the way they sound. Each one was tried in three voices and read back by
# two recognizers; only spellings that came out clearly better are here (2026-12-25: 100 words tried, 22 kept).
_SOUNDS = {"Saoirse": "Sersha", "Niamh": "Neeve", "Aoife": "Eefa", "Björn": "Be-yorn", "Bjorn": "Be-yorn", "Zoë": "Zoey",
           "Joaquin": "Wah-keen", "Joaquín": "Wah-keen", "Wojciech": "Voy-check", "Gloucester": "Gloster",
           "Zhang": "Jong", "Xiaoming": "Shao-ming", "Xu": "Shu", "Yichen": "Yee-chen", "Xiaomi": "Shao-mee",
           "Hermès": "Air-mez", "Vite": "Veet", "Qt": "cute", "nginx": "engine-ex", "Nginx": "engine-ex", "NGINX": "engine-ex",
           "regex": "reg-ex", "stdout": "standard out", "localhost": "local host", "gnocchi": "nyohkey", "Gnocchi": "nyohkey",
           "acai": "ah-sah-ee", "açaí": "ah-sah-ee"}
# whole words only, and not inside an address, a path or an identifier (localhost:8765, vite.config, my_regex)
_SOUND = re.compile(r"(?<![\w@/.\\-])(" + "|".join(sorted(_SOUNDS, key=len, reverse=True)) + r")(?![\w@/\\]|[.:-]\w)")
_DURATION = re.compile(r"(?<![\d:.])(\d{1,2}):([0-5]\d):([0-5]\d)(?![\d:.]*\d)")


def _duration(m: re.Match) -> str:
    """3:42:18 -> 3 hours, 42 minutes and 18 seconds."""
    h, mins, secs = (int(g) for g in m.groups())
    parts = [f"{n} {unit}{'' if n == 1 else 's'}" for n, unit in ((h, "hour"), (mins, "minute"), (secs, "second")) if n]
    return ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1] if parts else "0 seconds"


def _last_number(m: re.Match) -> str:
    if m.group(1) and m.group(2).isdigit() and 1 <= int(m.group(2)) <= 31:
        return m.group(1) + en_numbers.ordinal(int(m.group(2)))              # Dec. 19. -> Dec. nineteenth.
    return (m.group(1) or "") + en_numbers._number(m.group(2))


def _fraction(m: re.Match) -> str:
    top, bottom = m.group(2).split("/")
    words = en_numbers.cardinal(int(top)) + " " + _PARTS[bottom] + ("s" if top != "1" else "")
    return (m.group(1) + "and " if m.group(1) else "") + ("a half" if m.group(1) and bottom == "2" else words)


def prepare(text: str) -> str:
    """``text`` with the few things Phonon misreads written out."""
    text = en_numbers.spell_words(text)
    text = _SOUND.sub(lambda m: _SOUNDS[m.group(1)], text)
    text = _DURATION.sub(_duration, text)
    text = _FRACTION.sub(_fraction, text)
    return _LAST_NUMBER.sub(_last_number, text)


def speakable(text: str) -> bool:
    """False when ``text`` has letters outside the Latin script (Chinese, kana, hangul, Cyrillic, Arabic …):
    Phonon does not refuse them, it says nonsense."""
    return not any(c >= "\u0400" and c.isalpha() for c in text)


def _voice_name(voice) -> str:
    if not isinstance(voice, str):
        raise ValueError("Phonon has no voice cloning here; pick one of its built-in voices")
    prefix, _, name = voice.partition(":")
    if prefix != "phonon" or name not in _FILES:
        raise ValueError(f"not a Phonon voice: {voice!r}")
    return name


class PhononBackend(TtsBackend):
    streams = True                  # audio arrives while the sentence is still being made (see ``stream``)
    info = BackendInfo(
        params="31M", language_codes=("en",), speed="phonon",
        id="phonon",
        name="Phonon",
        blurb_en="Small, fast English voices on the CPU. Starts speaking almost at once. No cloning.",
        blurb_zh="小巧快速的英文声音，只用 CPU，几乎立刻开口。不支持克隆。",
        languages=("english",),
        supports_presets=True,
        supports_clone=False,
        needs_gpu=False,
        downloads=(Download(kind="hf-dir", source=REPO, dest=MODEL_DIR, size_mb=66, allow=MODEL_FILES,
                            revision=REVISION),
                   Download(kind="hf-dir", source=VOICES_REPO, dest=VOICES_DIR, size_mb=8, revision=VOICES_REVISION,
                            allow=tuple(f"voices/{vid}.safetensors" for vid, *_ in _CATALOGUE))),
    )
    sample_rate = SAMPLE_RATE

    def __init__(self, root: Optional[Path] = None) -> None:
        self._root = Path(root) if root is not None else None
        self._tts = None
        self._added: set[str] = set()
        self._lock = threading.Lock()

    @property
    def root(self) -> Path:
        if self._root is not None:
            return self._root
        from thundertalk.core.models import get_models_dir
        return get_models_dir()

    def _voice_file(self, name: str) -> Path:
        return self.root / VOICES_DIR / "voices" / f"{_FILES[name]}.safetensors"

    def is_ready(self) -> bool:
        if self._root is None:
            from thundertalk.core.speech import download_ready
            if not all(download_ready(d) for d in self.info.downloads):
                return False
        return (self.root / MODEL_DIR / "model.q8.gguf").is_file() and all(self._voice_file(n).is_file() for n in _FILES)

    def voices(self) -> list[BackendVoice]:
        return list(_VOICES)

    def load(self) -> None:
        with self._lock:
            if self._tts is not None:
                return
            if not self.is_ready():
                from thundertalk.core.tts import TtsModelMissing
                raise TtsModelMissing(REPO)
            import ptts
            tts = ptts.TTS(str(self.root / MODEL_DIR), lang="en", quant="q8", device="cpu")
            if tts.sample_rate != SAMPLE_RATE:
                raise RuntimeError(f"Phonon speaks at {tts.sample_rate} Hz, expected {SAMPLE_RATE}")
            self._added.clear()
            self._tts = tts

    def unload(self) -> None:
        with self._lock:
            self._tts = None
            self._added.clear()

    def stream(self, text: str, voice, language: str = "english", *, seed: int = 0) -> Iterator[np.ndarray]:
        """Float32 chunks of about 80 ms as they are made. Closing the iterator stops the synthesis."""
        name = _voice_name(voice)               # validate before any heavy work
        if not speakable(text):
            raise ValueError("Phonon speaks English only; pick another voice for this text")
        text = prepare(text).strip()
        if not any(c.isalnum() for c in text):  # nothing to say ("…", an emoji): the runtime raises on it
            return
        self.load()
        with self._lock:
            tts = self._tts
            if tts is None:                     # unloaded between load() and here
                raise RuntimeError("Phonon was unloaded during generation")
            if name not in self._added:
                tts.add_voice(name, str(self._voice_file(name)))
                self._added.add(name)
            with tts.stream(text, voice=name, seed=int(seed)) as chunks:
                for c in chunks:
                    yield np.asarray(c, dtype=np.float32).reshape(-1)

    def generate(self, text: str, voice, language: str, *, seed: int = 0,
                 speed: float = 1.0, context: Optional[dict] = None) -> np.ndarray:
        parts = list(self.stream(text, voice, language, seed=seed))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
