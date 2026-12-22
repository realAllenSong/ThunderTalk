"""Only my voice: keep the user's speech in a take, silence other people's.

On a train or in an open office the people next to you talk too, and a
recognizer writes down whatever it hears. With a voiceprint of the user,
each stretch of a take is checked against it and stretches spoken by someone
else are silenced before recognition.

How a take is judged
--------------------
A voiceprint made on one microphone and room matches the same person on
another one only loosely (the user's own takes on three mics scored a median
0.44 against a profile made from five other takes, other people at most 0.29).
Within one take the mic and room are the same, and the same voice scores far
higher. So the profile is only used to find the user in the take; the take's
own windows that match it best become an in-take voiceprint, and every window
is then judged against that:

1. Cut the voiced part of the take into 1.5 s windows, 0.5 s apart, and
   embed each (CAM++, 3D-Speaker, the model speaker_check already uses).
2. Windows that match the profile (``ANCHOR``) are the user; if none does,
   nothing is silenced: the take is decoded as it is (an unknown mic or a
   cold must never cost the user their words).
3. The anchors' mean is the in-take voiceprint. A window is someone else
   only when it is far from both the in-take print and the profile.
4. Half-second cells covered only by such windows, in runs of at least
   ``MIN_OTHER_S``, are silenced with short fades; a margin around the
   user's speech is always kept.

Speech of two people at once is kept by that step (it holds the user's
words). Lifting the user's voice out from under the other one is the job of
``voice_extract``; ``own_voice`` decides when its result is used:

* The extracted take counts only when it matches the profile clearly better
  than the recording does (``EXTRACT_GAIN``, the mean of the three windows that
  gain most). One voice alone gains almost nothing, so it is left as it is
  (447 of 452 speakers, half of them in train noise; none of the user's own
  takes changed).
* It is then used around the windows that did not lose by it and where only
  someone else talks; the recording itself stays everywhere else.
* A stretch is silenced only if the extractor, too, finds none of the user's
  voice in it (``CONFIRM_DB``), or the two voices are plainly different
  (``PLAIN_GAP``, ``PLAIN_ALIKE``).

The profile is a few unit vectors (no audio), stored with 0600 permissions
under ~/.thundertalk/voiceprint.
"""

from __future__ import annotations

import json
import os
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np

SR = 16000
WIN_S = 1.5
HOP_S = 0.5
ANCHOR = 0.30          # profile match that shows the user is in the take
SEPARATE = 0.60        # two groups of windows this alike or more are one voice
PROFILE_GAP = 0.10     # the other group matches the profile at least this much worse
MARGIN = 0.05          # a window is someone else's when this much closer to them
MIN_OTHER_WINDOWS = 3
PEEL_ROUNDS = 3
GROUP_GAP = 0.30       # the other group scores this much lower against the profile, on average
PROTECT = 0.45         # profile match at or above which a window is always the user's
MIN_OTHER_S = 1.0      # shorter runs of someone else are kept
MARGIN_S = 0.25        # always kept around the user's speech
FADE_S = 0.03
EXTRACT_GAIN = 0.12    # the extracted take must match the profile this much better to be used
EXTRACT_PAD_S = 0.5    # … and is used this far around the windows it helps
CONFIRM_DB = -10.0     # extracted voice this far below the recording: the user is not talking there
PLAIN_GAP = 0.50       # two voices this far apart against the profile …
PLAIN_ALIKE = 0.20     # … and this unlike each other are silenced without asking the extractor
MIN_ENROLL_S = 20.0    # voiced seconds a profile needs


def profile_dir() -> Path:
    from thundertalk.core.models import get_models_dir
    return get_models_dir().parent / "voiceprint"


def profile_path() -> Path:
    return profile_dir() / "profile.json"


@dataclass
class Profile:
    prints: list = field(default_factory=list)       # unit vectors (lists of float)
    seconds: float = 0.0                             # voiced audio it was made from
    created: float = 0.0
    source: str = ""                                 # "recorded" | "history"

    @property
    def matrix(self) -> np.ndarray:
        return np.asarray(self.prints, dtype=np.float32).reshape(len(self.prints), -1)

    def save(self, path: Optional[Path] = None) -> Path:
        path = path or profile_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(path.parent, 0o700)
        except OSError:
            pass
        tmp = path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"v": 1, "prints": [[round(float(v), 6) for v in p] for p in self.prints],
                       "seconds": round(self.seconds, 1), "created": self.created, "source": self.source}, f)
        os.replace(tmp, path)
        return path


def load_profile(path: Optional[Path] = None) -> Optional[Profile]:
    try:
        d = json.loads((path or profile_path()).read_text("utf-8"))
        if not d.get("prints"):
            return None
        return Profile(d["prints"], float(d.get("seconds", 0)), float(d.get("created", 0)), d.get("source", ""))
    except (OSError, ValueError, TypeError):
        return None


def delete_profile(path: Optional[Path] = None) -> bool:
    try:
        (path or profile_path()).unlink()
        return True
    except FileNotFoundError:
        return False


# ── windows ──────────────────────────────────────────────────────────────

def _voiced_windows(x: np.ndarray, sr: int = SR) -> list[tuple[int, int]]:
    """(start, end) sample spans of WIN_S windows, HOP_S apart, that carry sound
    well above the take's quiet floor (silence is never judged)."""
    win, hop = int(WIN_S * sr), int(HOP_S * sr)
    if len(x) < win:
        return [(0, len(x))] if len(x) >= int(0.8 * sr) else []
    frame = int(0.02 * sr)
    n = len(x) // frame
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    floor, loud = float(np.percentile(rms, 10)), float(np.percentile(rms, 95))
    thr = max(min(floor * 3.0, 0.3 * loud), 1e-4)
    out = []
    for s in range(0, len(x) - win + 1, hop):
        a, b = s // frame, (s + win) // frame
        if np.mean(rms[a:b] > thr) >= 0.3:
            out.append((s, s + win))
    return out


def _embed_all(x: np.ndarray, spans, embed: Callable) -> np.ndarray:
    if not spans:
        return np.zeros((0, 192), np.float32)
    return np.stack([embed(x[a:b]) for a, b in spans]).astype(np.float32)


def _default_embed(w: np.ndarray) -> np.ndarray:
    from thundertalk.core import speaker_check
    return speaker_check.embed(w, SR)


# ── deciding ─────────────────────────────────────────────────────────────

def label_windows(E: np.ndarray, P: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """(me, other) masks over the window embeddings ``E``, or None when the
    profile ``P`` matches nowhere in the take.

    Absolute scores move with the room: loud rumble is the same in every
    window and pulls all of them together (another speaker scored 0.4–0.6
    against the user's in-take print under rumble, the user ~0.8). So the take
    is split in two groups by the windows themselves, seeded with the windows
    that match the profile best and the window least like them; the second
    group is someone else only when the two groups are clearly two voices
    (``SEPARATE``) and it matches the profile clearly worse (``PROFILE_GAP``).
    A take of one voice splits into two near-identical groups and is left alone."""
    sp = (E @ P.T).max(axis=1)
    if not len(sp) or float(sp.max()) < ANCHOR:
        return None
    nothing = (np.ones(len(E), bool), np.zeros(len(E), bool))
    if len(E) < 3:
        return nothing
    anchors = sp >= max(ANCHOR, float(sp.max()) - 0.15)
    unit = lambda v: v / (float(np.linalg.norm(v)) + 1e-9)
    live = np.ones(len(E), bool)        # windows still in play; outliers are peeled off
    for _ in range(PEEL_ROUNDS):
        idx = np.flatnonzero(live)
        if len(idx) < 3:
            return nothing
        F = E[idx]
        c_me = unit(F[anchors[idx]].mean(axis=0)) if anchors[idx].any() else unit(F.mean(axis=0))
        c_o = F[int(np.argmin(F @ c_me))].copy()
        mine = np.ones(len(F), bool)
        for _ in range(8):
            mine = (F @ c_me) >= (F @ c_o)
            if mine.all() or not mine.any():
                break
            c_me, c_o = unit(F[mine].mean(axis=0)), unit(F[~mine].mean(axis=0))
        if mine.all() or not mine.any():
            return nothing
        if float((P @ c_o).max()) > float((P @ c_me).max()):
            c_me, c_o, mine = c_o, c_me, ~mine
        if (~mine).sum() < MIN_OTHER_WINDOWS:
            # a stray window or two (a cough, a bump, rumble alone) won the split:
            # set them aside and look again at the rest
            live[idx[~mine]] = False
            continue
        if float(c_me @ c_o) > SEPARATE or float((P @ c_me).max()) - float((P @ c_o).max()) < PROFILE_GAP:
            return nothing
        other = np.zeros(len(E), bool)
        other[idx] = (F @ c_o) - (F @ c_me) > MARGIN
        other &= sp < PROTECT           # a window that sounds like the profile is never silenced
        if other.any() and float(sp[~other].mean()) - float(sp[other].mean()) < GROUP_GAP:
            # "less like the user" is not "someone else": the user's own words in
            # loud rumble or trailing off scored 0.13–0.26 below the rest of the take,
            # another speaker 0.29 or more (p5 of 152 mixes; median 0.55)
            return nothing
        return ~other, other
    return nothing


@dataclass
class Decision:
    samples: np.ndarray          # the take with other people's stretches silenced
    silenced_s: float            # seconds silenced
    found_me: bool               # the profile matched somewhere in the take
    spans: list                  # (start_s, end_s) silenced
    windows: int
    ms: float
    extracted_s: float = 0.0     # seconds taken from the extracted voice


def keep_my_voice(x: np.ndarray, profile: Profile, *, sr: int = SR,
                  embed: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                  extracted: Optional[np.ndarray] = None) -> Decision:
    """Silence the stretches of ``x`` spoken by someone other than ``profile``.
    ``extracted`` (the user's voice in ``x``, from voice_extract) has a veto."""
    t0 = time.perf_counter()
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    embed = embed or _default_embed
    spans = _voiced_windows(x, sr)
    E = _embed_all(x, spans, embed)
    P = profile.matrix
    keep = Decision(x, 0.0, False, [], len(spans), 0.0)
    if not len(E) or not len(P):
        keep.ms = (time.perf_counter() - t0) * 1000
        return keep
    lab = label_windows(E, P)
    if lab is None:
        keep.ms = (time.perf_counter() - t0) * 1000
        return keep                                  # the user is not found: touch nothing
    me, other = lab
    veto = extracted if other.any() and not _plainly_two(E, P, me, other) else None

    hop = int(HOP_S * sr)
    n_cells = (len(x) + hop - 1) // hop
    votes_other = np.zeros(n_cells, bool)
    votes_keep = np.zeros(n_cells, bool)
    for (a, b), o in zip(spans, other):
        cells = range(a // hop, min(n_cells, (b + hop - 1) // hop))
        for k in cells:
            if o:
                votes_other[k] = True
            else:
                votes_keep[k] = True
    silence = votes_other & ~votes_keep
    # a margin around the user's speech is always kept
    m = int(round(MARGIN_S / HOP_S))
    keep_cells = np.zeros(n_cells, bool)
    for (a, b), is_me in zip(spans, me):
        if is_me:
            keep_cells[max(0, a // hop - m): min(n_cells, (b + hop - 1) // hop + m)] = True
    silence &= ~keep_cells
    # only runs long enough to be someone else's sentence
    runs, k = [], 0
    while k < n_cells:
        if silence[k]:
            j = k
            while j < n_cells and silence[j]:
                j += 1
            a, b = k * hop, min(len(x), j * hop)
            if (j - k) * HOP_S >= MIN_OTHER_S and (veto is None or _absent(x[a:b], veto[a:b])):
                runs.append((a, b))
            k = j
        else:
            k += 1
    y = x.copy()
    fade = max(1, int(FADE_S * sr))
    for a, b in runs:
        g = np.zeros(b - a, np.float32)
        r = min(fade, (b - a) // 2)
        if r:
            g[:r] = np.linspace(1, 0, r, dtype=np.float32)
            g[-r:] = np.linspace(0, 1, r, dtype=np.float32)
        y[a:b] *= g
    return Decision(y, sum(b - a for a, b in runs) / sr, True,
                    [(a / sr, b / sr) for a, b in runs], len(spans), (time.perf_counter() - t0) * 1000)


def _plainly_two(E: np.ndarray, P: np.ndarray, me: np.ndarray, other: np.ndarray) -> bool:
    """The two groups of windows are so unlike that no second opinion is needed."""
    unit = lambda v: v / (float(np.linalg.norm(v)) + 1e-9)
    sp = (E @ P.T).max(axis=1)
    return (float(sp[me].mean()) - float(sp[other].mean()) >= PLAIN_GAP
            and float(unit(E[me].mean(axis=0)) @ unit(E[other].mean(axis=0))) <= PLAIN_ALIKE)


def _absent(x: np.ndarray, z: np.ndarray) -> bool:
    """The extractor finds nothing of the user in this stretch: even its louder
    20 ms frames are almost gone (the upper quartile, so a pause inside the
    user's own sentence does not count as "gone")."""
    n = len(x) // 320
    if n < 4:
        return False
    level = lambda v: np.sqrt(np.mean(np.square(v[: n * 320].reshape(n, 320)), axis=1) + 1e-12)
    a, b = level(x), level(z)
    loud = a > np.median(a)
    if not loud.any():
        return False
    return float(np.percentile(20 * np.log10(b[loud] / a[loud]), 75)) <= CONFIRM_DB


def own_voice(x: np.ndarray, profile: Profile, extract: Callable[[np.ndarray], np.ndarray], *,
              embed: Optional[Callable] = None, embed_out: Optional[Callable] = None) -> Decision:
    """``x`` with other people silenced, and lifted off where they talk over the
    user. ``extract(x)`` returns the user's voice in ``x``, same length."""
    t0 = time.perf_counter()
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    embed = embed or _default_embed
    embed_out = embed_out or embed
    spans = _voiced_windows(x)
    E, P = _embed_all(x, spans, embed), profile.matrix
    if not len(E) or not len(P) or label_windows(E, P) is None:
        return Decision(x, 0.0, False, [], len(spans), (time.perf_counter() - t0) * 1000)
    z = extract(x)
    gains = (_embed_all(z, spans, embed_out) @ P.T).max(axis=1) - (E @ P.T).max(axis=1)
    d = keep_my_voice(x, profile, embed=embed, extracted=z)
    if float(np.sort(gains)[-3:].mean()) > EXTRACT_GAIN:
        use = np.zeros(len(x), bool)
        for a, b in d.spans:
            use[int(a * SR): int(b * SR)] = True
        pad = int(EXTRACT_PAD_S * SR)
        for (a, b), g in zip(spans, gains):
            if g >= 0:
                use[max(0, a - pad): b + pad] = True
        k = int(FADE_S * SR) | 1
        c = np.cumsum(np.concatenate([np.zeros(k // 2 + 1), use, np.zeros(k // 2)]))
        w = ((c[k:] - c[:-k]) / k).astype(np.float32)          # moving average: 30 ms cross-fades
        d.samples = np.where(w > 0, x * (1 - w) + z * w, x).astype(np.float32)
        d.extracted_s = float(use.sum()) / SR
    d.ms = (time.perf_counter() - t0) * 1000
    return d


# ── enrolling ────────────────────────────────────────────────────────────

def make_profile(takes: Iterable[np.ndarray], *, source: str = "recorded",
                 embed: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> Optional[Profile]:
    """A profile from takes of the user speaking. Several prints are kept (one per
    take, up to 8), so a profile covers more than one mic. When takes come from
    history, other people in them are left out: only windows that agree with the
    takes' main voice count. None when there is too little speech."""
    embed = embed or _default_embed
    per_take, seconds = [], 0.0
    for x in takes:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        spans = _voiced_windows(x)
        if not spans:
            continue
        E = _embed_all(x, spans, embed)
        per_take.append(E)
        seconds += len(spans) * HOP_S + (WIN_S - HOP_S)
    if not per_take or seconds < MIN_ENROLL_S:
        return None
    allE = np.concatenate(per_take)
    main = allE.mean(axis=0)
    main /= float(np.linalg.norm(main)) + 1e-9
    for _ in range(3):                                # the main voice, others out
        near = allE @ main >= np.percentile(allE @ main, 40)
        main = allE[near].mean(axis=0)
        main /= float(np.linalg.norm(main)) + 1e-9
    prints = []
    for E in sorted(per_take, key=len, reverse=True):
        mine = E[E @ main >= 0.35]
        if len(mine) >= 4:
            p = mine.mean(axis=0)
            prints.append((p / (float(np.linalg.norm(p)) + 1e-9)).tolist())
        if len(prints) >= 8:
            break
    if not prints:
        prints = [main.tolist()]
    return Profile(prints, seconds, time.time(), source)


def history_takes(limit: int = 40) -> list[np.ndarray]:
    """The user's kept recordings, newest first, for a profile made without
    recording anything new."""
    from thundertalk.core import audio_io
    base = Path.home() / ".thundertalk" / "recordings"
    files = sorted(list(base.glob("*.wav")) + list(base.glob("recovery/*.wav")),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for f in files[:limit]:
        try:
            out.append(audio_io.decode_audio(str(f), SR))
        except Exception:
            continue
    return out


# ── during a take ────────────────────────────────────────────────────────

def audio_sig(x: np.ndarray, upto: int) -> int:
    """Tells whether ``x[:upto]`` is still the audio it was: which samples are
    positive, negative or silenced. Raising the level does not change it."""
    v = x[1024:upto]             # the recorder fades the first samples of a finished take
    return zlib.crc32(np.packbits(v < 0).tobytes(), zlib.crc32(np.packbits(v > 0).tobytes()))


_EMBED_LOCK = __import__("threading").Lock()     # one CAM++ extractor, shared by threads


TICK_S = 0.4


class VoiceTracker:
    """One take's filter. ``filter`` is called with the whole recording so far
    (live preview, finish-while-speaking, the final) and computes only what it
    has not seen; ``follow`` keeps it up to date during the take, so the stop
    costs the last half second, not the take.

    What it returns for earlier audio can change: another voice may only become
    clear later. Whoever decodes pieces early checks them with ``audio_sig``."""

    def __init__(self, profile: Optional[Profile], extract: Optional[Callable] = None) -> None:
        import threading
        self.profile = profile
        self._extract = extract
        if extract is None and profile is not None and len(profile.prints):
            from thundertalk.core import voice_extract
            if voice_extract.available():
                spk = profile.matrix.mean(axis=0)
                self._extract = voice_extract.ExtractStream(spk / (float(np.linalg.norm(spk)) + 1e-9))
        self._cache: dict = {}
        self._lock = threading.Lock()
        self._busy = threading.Lock()
        self._stop = threading.Event()
        self._stop.set()
        self.last: Optional[Decision] = None

    # ── keeping up during the take ──
    def follow(self, snapshot: Callable[[], Optional[np.ndarray]]) -> None:
        import threading
        self._stop = stop = threading.Event()

        def run() -> None:
            seen = 0
            while not stop.wait(TICK_S):
                x = snapshot()
                n = 0 if x is None else len(x)
                if n < seen:
                    return                       # the take ended or was cancelled
                seen = n
                if x is not None and len(x) >= SR and not stop.is_set():
                    self.filter(x)
        threading.Thread(target=run, daemon=True, name="my-voice").start()

    def stop(self) -> None:
        """The take is over: ``filter`` is only called once more, and is waited for."""
        self._stop.set()
        if hasattr(self._extract, "settled"):
            self._extract.settled = True

    # ── voiceprints of windows, each made once ──
    def embed(self, w: np.ndarray, kind: str = "in") -> np.ndarray:
        # The first samples are skipped: the recorder fades the finished take in.
        key = (kind, len(w), hash(np.ascontiguousarray(w[1024:-1024:61], dtype=np.float32).tobytes()))
        with self._lock:
            hit = self._cache.get(key)
        if hit is not None:
            return hit
        with _EMBED_LOCK:
            v = _default_embed(w)
        with self._lock:
            self._cache[key] = v
        return v

    def filter(self, x: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if x is None or self.profile is None or not len(x):
            return x
        with self._busy:
            try:
                if self._extract is not None:
                    try:
                        d = own_voice(x, self.profile, self._extract, embed=self.embed,
                                      embed_out=lambda w: self.embed(w, "out"))
                    except Exception as exc:     # noqa: BLE001 — go on with silencing alone
                        print(f"[MyVoice] extraction off for this take ({type(exc).__name__})")
                        self._extract = None
                        d = keep_my_voice(x, self.profile, embed=self.embed)
                else:
                    d = keep_my_voice(x, self.profile, embed=self.embed)
            except Exception as exc:             # the filter never costs the user a take
                print(f"[MyVoice] filter failed ({type(exc).__name__}); take kept as is")
                return x
            before, self.last = self.last, d
        now = (round(d.silenced_s), round(d.extracted_s))
        if any(now) and (before is None or now != (round(before.silenced_s), round(before.extracted_s))):
            print(f"[MyVoice] someone else: {d.silenced_s:.1f}s silenced, {d.extracted_s:.1f}s lifted off "
                  f"({d.windows} windows, {d.ms:.0f} ms)")
        return d.samples

    def take_print(self, x: np.ndarray) -> Optional[tuple[np.ndarray, float]]:
        """(voiceprint of the user's part of the take, voiced seconds), for
        learning the profile; None when the take says nothing reliable."""
        spans = _voiced_windows(np.asarray(x, dtype=np.float32))
        if len(spans) < LEARN_MIN_WINDOWS:
            return None
        E = _embed_all(x, spans, self.embed)
        mine = _main_voice(E)               # with no profile yet: whoever talks most
        if self.profile is not None and len(self.profile.prints):
            P = self.profile.matrix
            if float((E @ P.T).max()) < LEARN_MIN_MATCH:
                return None                      # probably not the user at all
            lab = label_windows(E, P)
            if lab is not None:
                mine = lab[0]
        if mine.sum() < LEARN_MIN_WINDOWS:
            return None
        p = E[mine].mean(axis=0)
        return p / (float(np.linalg.norm(p)) + 1e-9), mine.sum() * HOP_S + (WIN_S - HOP_S)


def _main_voice(E: np.ndarray) -> np.ndarray:
    """Windows of the voice that talks most in a take. Before there is a profile
    a take is learned from as the user's, but on a train the first takes may
    hold other people too: when the windows clearly fall into two voices
    (``SEPARATE``), only the larger group is kept, and a take where neither
    voice clearly leads (``MAIN_SHARE``) teaches nothing."""
    unit = lambda v: v / (float(np.linalg.norm(v)) + 1e-9)
    if len(E) < 4:
        return np.ones(len(E), bool)
    c1 = unit(E.mean(axis=0))
    c2 = E[int(np.argmin(E @ c1))].copy()
    a = np.ones(len(E), bool)
    for _ in range(8):
        a = (E @ c1) >= (E @ c2)
        if a.all() or not a.any():
            return np.ones(len(E), bool)
        c1, c2 = unit(E[a].mean(axis=0)), unit(E[~a].mean(axis=0))
    if float(c1 @ c2) > SEPARATE or min(a.sum(), (~a).sum()) < MIN_OTHER_WINDOWS:
        return np.ones(len(E), bool)         # one voice (or one voice and a few stray windows)
    big = a if a.sum() >= (~a).sum() else ~a
    if big.sum() < MAIN_SHARE * len(E):
        return np.zeros(len(E), bool)        # two voices, neither clearly the user's
    return big


MAIN_SHARE = 0.65          # the main voice holds at least this share of a take's windows
LEARN_MIN_WINDOWS = 6      # ~4 s of voice before a take teaches the profile anything
LEARN_MIN_MATCH = 0.20     # a take that matches the profile less than this is not learned from
MAX_PRINTS = 8


def learn(profile: Optional[Profile], tp: Optional[tuple[np.ndarray, float]],
          path: Optional[Path] = None) -> Optional[Profile]:
    """Add one take's print to the profile (newest first, at most MAX_PRINTS),
    and save it. A new profile is started from takes the same way; it is used
    once MIN_ENROLL_S of voice has gone into it."""
    if tp is None:
        return profile
    v, secs = tp
    prof = profile or Profile([], 0.0, time.time(), "dictation")
    prints = [list(map(float, v))] + list(prof.prints)
    if len(prints) > 2:
        # keep the prints that agree with the majority (a take where someone
        # else did most of the talking must not drift the profile)
        M = np.asarray(prints, np.float32)
        agree = (M @ M.T).mean(axis=1)
        prints = [p for p, a in zip(prints, agree) if a >= float(np.median(agree)) - 0.15]
    prof = Profile(prints[:MAX_PRINTS], prof.seconds + secs, prof.created or time.time(), prof.source or "dictation")
    prof.save(path)
    return prof


def ready(profile: Optional[Profile]) -> bool:
    return profile is not None and bool(profile.prints) and profile.seconds >= MIN_ENROLL_S
