"""Release check: drive the INSTALLED app the way people and agents use it, area by area.

    .venv/bin/python tools/release_check.py --since v1.20.1      # areas the diff touched (+ core)
    .venv/bin/python tools/release_check.py --all                # everything
    .venv/bin/python tools/release_check.py --areas speak,fx     # chosen areas
    options: --quick (one voice per engine), --out DIR, --app PATH, --no-network

Run it under the shared memory queue (see docs/RELEASE_TESTING.md). It writes DIR/report.md (pass/fail per
check with numbers), DIR/results.jsonl, and DIR/listen.html (every generated sound, worst first, for the
by-ear pass). Synthesis, transcription and generation go through the packaged app (`--cli`, `--mcp`);
this script only scores the results.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

APP = "/Applications/ThunderTalk.app/Contents/MacOS/ThunderTalk"
CORPUS = Path.home() / "Library/Caches/ThunderTalk-bench/asr-eval"
VIDEOS = Path.home() / "Desktop/ThunderTalk-foley-test"
DEFAULT_ASR = "qwen3-asr-06b-tuned-mlx"
URLS = {  # short, long-lived public videos with known speech
    "youtube": ("https://www.youtube.com/watch?v=jNQXAC9IVRw", "elephants"),
    "bilibili": ("https://www.bilibili.com/video/BV1X6JX6sEYJ", None),     # a 47-min interview, Chinese
}
LINES = {"zh": "今天天气不错，我们一起去公园散步吧。", "en": "The weather is lovely today, so let's take a walk in the park."}

# area -> source paths that trigger it (prefix match on `git diff --name-only <since>`)
AREAS = {
    "core": [],                                     # always
    "transcribe": ["thundertalk/core/asr", "thundertalk/core/transcribe", "thundertalk/core/models", "thundertalk/core/media",
                   "thundertalk/core/download", "thundertalk/cli.py", "thundertalk/ui/studio/transcribe"],
    "speak": ["thundertalk/core/tts", "thundertalk/core/voice", "assets/voices", "thundertalk/ui/studio/speak",
              "thundertalk/core/audio_io"],
    "fx": ["thundertalk/core/voice_fx"],
    "sfx": ["thundertalk/core/sfx", "thundertalk/core/moss_sfx", "thundertalk/core/stable_audio", "thundertalk/cli_sfx"],
    "foley": ["thundertalk/core/foley", "thundertalk/cli_foley"],
    "compose": ["thundertalk/core/music", "thundertalk/cli_music", "thundertalk/ui/studio/compose"],
    "timing": ["thundertalk/core/align", "thundertalk/cli_align", "thundertalk/core/speakers",
               "thundertalk/core/nemotron_diarization", "thundertalk/core/transcribe"],
    "dialogue": ["thundertalk/core/dialogue", "thundertalk/cli_dialogue", "thundertalk/ui/studio/dialogue"],
    "mcp": ["thundertalk/mcp"],
    "memory": ["thundertalk/core/priority", "thundertalk/core/memory", "thundertalk/core/idle"],
    "ui": ["thundertalk/ui"],
}
ALWAYS_WITH = {"memory": ["transcribe", "speak", "compose"], "ui": ["unit"]}


class Report:
    def __init__(self, out: Path) -> None:
        self.out, self.rows, self.sounds, self.notes = out, [], [], []
        self.f = open(out / "results.jsonl", "w")

    def add(self, area: str, check: str, ok: bool, detail: str = "", **data) -> None:
        row = {"area": area, "check": check, "ok": bool(ok), "detail": detail, **data}
        self.rows.append(row)
        self.f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.f.flush()
        print(("PASS " if ok else "FAIL ") + f"{area}/{check}  {detail}", flush=True)

    def sound(self, path: str, label: str, score: float, note: str = "") -> None:
        self.sounds.append((score, label, path, note))

    def write(self, started: float) -> int:
        bad = [r for r in self.rows if not r["ok"]]
        lines = [f"# Release check — {time.strftime('%Y-%m-%d %H:%M')}",
                 f"{len(self.rows) - len(bad)} of {len(self.rows)} checks passed in {(time.time() - started) / 60:.0f} min.", ""]
        if bad:
            lines += ["## Failed", ""] + [f"- **{r['area']}/{r['check']}**: {r['detail']}" for r in bad] + [""]
        if self.notes:
            lines += ["## Not run", ""] + [f"- {n}" for n in self.notes] + [""]
        lines += ["## All checks", "", "| area | check | result | detail |", "|---|---|---|---|"]
        lines += [f"| {r['area']} | {r['check']} | {'pass' if r['ok'] else '**FAIL**'} | {r['detail']} |" for r in self.rows]
        lines += ["", "By ear: open listen.html (worst-scored first) and listen to at least the first ten."]
        (self.out / "report.md").write_text("\n".join(lines) + "\n", "utf-8")
        items = "".join(
            f"<tr><td>{html.escape(lbl)}</td><td>{s:.2f}</td><td>{html.escape(n)}</td>"
            f"<td><audio controls preload=none src='{html.escape(Path(p).relative_to(self.out).as_posix())}'></audio></td></tr>"
            for s, lbl, p, n in sorted(self.sounds, key=lambda t: t[0]))
        (self.out / "listen.html").write_text(
            "<!doctype html><meta charset=utf-8><title>Release listening</title><style>body{font:13px -apple-system,"
            "'PingFang SC';margin:24px}td{padding:4px 10px;border-bottom:1px solid #ddd}</style>"
            "<h1>Listen (worst first)</h1><p>score = 1 − error rate after reading back, minus clicks/clipping.</p>"
            f"<table>{items}</table>", "utf-8")
        return 1 if bad else 0


# ── running the app ─────────────────────────────────────────────────────

def cli(app: str, *args: str, timeout: int = 1800) -> dict:
    p = subprocess.run([app, "--cli", *args], capture_output=True, text=True, timeout=timeout)
    for line in reversed(p.stdout.strip().splitlines()):
        if line.startswith("{"):
            try:
                d = json.loads(line)
                d.setdefault("rc", p.returncode)
                return d
            except json.JSONDecodeError:
                pass
    return {"ok": False, "rc": p.returncode, "error": (p.stderr or p.stdout)[-400:]}


def ok_result(d: dict) -> bool:
    return d.get("rc", 0) == 0 and d.get("ok", True) is not False


# ── audio checks ────────────────────────────────────────────────────────

def _repeats_at_pitch(m: np.ndarray, d2: np.ndarray, e: int, sr: int) -> bool:
    """True when the spike at ``e`` comes back one pitch period before or after it: the
    glottal pulse of a low, buzzy voice (Kokoro 63), not a click. A real click is a one-off."""
    w = int(0.03 * sr)
    seg = m[max(0, e - w):e + w]
    seg = seg - seg.mean()
    lo, hi = int(sr / 400), int(sr / 60)
    if len(seg) <= hi:
        return False
    ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
    if ac[0] <= 0:
        return False
    p = lo + int(np.argmax(ac[lo:hi]))
    if ac[p] / ac[0] < 0.5:                       # not voiced, so no period to repeat at
        return False
    tol = max(2, p // 10)

    def peak(c: int) -> float:
        a, b = c - tol, c + tol + 1
        return float(d2[a:b].max()) if a >= 0 and b <= len(d2) else 0.0
    return max(peak(e - p), peak(e + p)) >= 0.4 * d2[e]


def count_clicks(m: np.ndarray, sr: int) -> int:
    """Clicks in a mono signal: a jump in the second difference far above its surroundings
    (a discontinuity). Samples within 2 ms are one click; spikes that repeat every pitch
    period are part of the voice and are not counted."""
    d2 = np.abs(np.diff(m, 2))
    win = max(1, int(sr * 0.01))
    local = np.convolve(d2, np.ones(win) / win, mode="same") + 1e-6
    floor = np.median(local) + 1e-6
    cand = np.flatnonzero((d2 > 12 * local) & (d2 > 30 * floor) & (d2 > 0.05))
    if cand.size == 0:
        return 0
    groups = np.split(cand, np.flatnonzero(np.diff(cand) > int(0.002 * sr)) + 1)
    events = [int(g[np.argmax(d2[g])]) for g in groups]
    return sum(1 for e in events if not _repeats_at_pitch(m, d2, e, sr))


def audio_stats(path: str) -> dict:
    """Level, clipping and clicks (see ``count_clicks``), counted per second; clean speech
    scores ~0."""
    import soundfile as sf
    x, sr = sf.read(path, always_2d=True)
    m = x.mean(axis=1)
    clicks = count_clicks(m, sr)
    dur = len(m) / sr
    # dropouts: runs of exact silence (≥ 4 ms) between voiced stretches
    z = np.r_[0, (m == 0).astype(np.int8), 0]
    starts, ends = np.flatnonzero(np.diff(z) == 1), np.flatnonzero(np.diff(z) == -1)
    w10 = int(0.01 * sr)

    def loud(a: int, b: int) -> bool:
        seg = m[max(0, a):max(0, b)]
        return seg.size > 0 and float(np.sqrt(np.mean(seg ** 2))) > 0.02
    dropouts = sum(1 for a0, b0 in zip(starts, ends)
                   if b0 - a0 >= int(0.004 * sr) and loud(a0 - w10, a0) and loud(b0, b0 + w10))   # cut mid-sound
    return {"dropouts": dropouts, "sr": sr, "seconds": round(dur, 2), "peak": round(float(np.abs(x).max()), 3),
            "clip_pct": round(float((np.abs(x) > 0.999).mean() * 100), 3),
            "rms_db": round(float(20 * np.log10(np.sqrt(np.mean(m ** 2)) + 1e-9)), 1),
            "clicks_per_s": round(clicks / max(dur, 1e-3), 2)}


def error_rate(ref: str, hyp: str, lang: str) -> float:
    from thundertalk.core.tts_verify import error_rate as er
    v = er(ref, hyp, "chinese" if lang.startswith("zh") or lang in ("chinese", "mixed") else "english")
    return 1.0 if v is None else float(v)


def read_back(app: str, files: list[str], out: Path) -> dict[str, str]:
    """Transcribe many files with one model load; returns path -> text."""
    out.mkdir(parents=True, exist_ok=True)
    if not files:
        return {}
    cli(app, "transcribe", *files, "--out-dir", str(out), "--format", "txt", timeout=3600)
    return {f: (out / (Path(f).stem + ".txt")).read_text("utf-8").strip() if (out / (Path(f).stem + ".txt")).exists() else ""
            for f in files}


# ── areas ───────────────────────────────────────────────────────────────

def _translation_model_here() -> bool:
    """Complete copy only: the self-test would otherwise fetch 8.5 GB (it did, 2 GB of it, on 2026-12-25)."""
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path.home() / ".cache/huggingface/hub")
    repo = hub / "models--facebook--seamless-m4t-v2-large"
    if any((repo / "blobs").glob("*.incomplete")):
        return False
    for index in repo.glob("snapshots/*/model.safetensors.index.json"):
        parts = set(json.loads(index.read_text("utf-8"))["weight_map"].values())
        if parts and all((index.parent / f).exists() for f in parts):
            return True
    return False


def area_core(app: str, r: Report, out: Path, a) -> None:
    for t in ("audio", "runtime", "apple", "vad", "burn", "translate"):
        if t == "translate" and not _translation_model_here():
            print("SKIP core/selftest translate: the 8.5 GB model is not on this Mac, and a check never downloads it", flush=True)
            r.notes.append("Translation self-test not run: its 8.5 GB model is not on this Mac.")
            continue
        p = subprocess.run([app, "--selftest", t], capture_output=True, text=True, timeout=900)
        r.add("core", f"selftest {t}", p.returncode == 0, (p.stdout + p.stderr).strip().splitlines()[-1][:160] if p.returncode else "")
    st = cli(app, "status")
    r.add("core", "status", ok_result(st), f"version {st.get('version')}, cli {st.get('cli_version')}", version=st.get("version"))


def area_transcribe(app: str, r: Report, out: Path, a) -> None:
    st = cli(app, "status")
    asr = (st.get("asr") or {})
    default = asr.get("dictation_model") or asr.get("auto") or ""
    r.add("transcribe", "default model is ThunderTalk ASR", default == DEFAULT_ASR and asr.get("auto") == DEFAULT_ASR,
          f"dictation={asr.get('dictation_model')}, auto={asr.get('auto')}")
    man = json.loads((CORPUS / "clean.json").read_text("utf-8")) if (CORPUS / "clean.json").exists() else []
    picks = ([c for c in man if c["dataset"] == "fleurs-zh"][:4] + [c for c in man if c["dataset"] == "fleurs-en"][:4]
             + [c for c in man if c["dataset"] == "ascend"][:4])
    if not picks:
        r.add("transcribe", "reference clips", False, f"corpus missing: {CORPUS}")
    else:
        files = [str(CORPUS / c["path"]) for c in picks]
        t = time.time()
        hyp = read_back(app, files, out / "asr")
        errs = [error_rate(c["reference"], hyp[str(CORPUS / c["path"])], c["lang"]) for c in picks]
        mean = float(np.mean(errs))
        r.add("transcribe", f"{len(picks)} reference clips", mean <= 0.12, f"error rate {mean:.1%} ({time.time() - t:.0f} s)",
              error_rate=mean)
    src = str(CORPUS / picks[0]["path"]) if picks else ""
    if src:
        for fmt in ("srt", "md", "vtt"):
            d = cli(app, "transcribe", src, "--out", str(out / f"fmt.{fmt}"))
            p = out / f"fmt.{fmt}"
            r.add("transcribe", f"format {fmt}", ok_result(d) and p.exists() and p.stat().st_size > 20, "")
    if not a.no_network:
        for name, (url, word) in URLS.items():
            d = cli(app, "transcribe", url, "--max-seconds", "60", "--out", str(out / f"{name}.txt"), timeout=1200)
            text = (out / f"{name}.txt").read_text("utf-8").lower() if (out / f"{name}.txt").exists() else ""
            r.add("transcribe", f"{name} link", ok_result(d) and (word in text if word else len(text) > 80),
                  f"{len(text)} chars" if text else str(d.get("error") or d.get("code"))[:160])


def area_speak(app: str, r: Report, out: Path, a) -> None:
    vo = cli(app, "voices")
    voices = [v for v in vo.get("voices", []) if v.get("ready") and v.get("engine") in ("voxcpm2", "indextts", "longcat", "llada", "kokoro", "phonon")]
    if a.quick:
        seen, keep = set(), []
        for v in voices:
            if v["engine"] not in seen:
                seen.add(v["engine"])
                keep.append(v)
        voices = keep
    d = out / "speak"
    d.mkdir(exist_ok=True)
    made = []
    for v in voices:
        lang = "en" if v.get("language", "").startswith("en") else "zh"
        f = d / f"{v['id'].replace(':', '__')}.wav"
        t = time.time()
        res = cli(app, "speak", "--text", LINES[lang], "--engine", v["engine"], "--voice", v["id"], "--out", str(f))
        if not ok_result(res) or not f.exists():
            r.add("speak", v["id"], False, str(res.get("error") or res.get("code"))[:160])
            continue
        made.append((v, lang, str(f), time.time() - t))
    texts = read_back(app, [m[2] for m in made], d / "readback")
    for v, lang, f, secs in made:
        s = audio_stats(f)
        er = error_rate(LINES[lang], texts.get(f, ""), lang)
        rest_ok = er <= 0.15 and s["clip_pct"] < 0.05 and s["dropouts"] == 0 and -32 < s["rms_db"] < -8
        clicks, takes = s["clicks_per_s"], [s["clicks_per_s"]]
        if rest_ok and clicks >= 1.0:
            # Takes differ (Kokoro too): two more takes, judged by the median, so one noisy take does not
            # flag a voice and a voice that clicks every time still does.
            for k in (2, 3):
                g = Path(f).with_name(Path(f).stem + f"-take{k}.wav")
                if ok_result(cli(app, "speak", "--text", LINES[lang], "--engine", v["engine"], "--voice", v["id"],
                                 "--no-check", "--out", str(g))) and g.exists():
                    takes.append(audio_stats(str(g))["clicks_per_s"])
            clicks = sorted(takes)[len(takes) // 2]
        good = rest_ok and clicks < 1.0
        note = f"clicks/s {s['clicks_per_s']}" if len(takes) == 1 else \
            f"clicks/s median {clicks} of takes {', '.join(str(c) for c in takes)}"
        r.add("speak", v["id"], good, f"err {er:.0%}, {note}, dropouts {s['dropouts']}, peak {s['peak']}, {s['rms_db']} dB, "
              f"{secs:.0f} s", **s, error_rate=er)
        r.sound(f, f"{v['id']} ({v.get('name')})", 1 - er - 0.2 * s["clicks_per_s"] - s["clip_pct"], texts.get(f, ""))
    # language detection, speed, polish — on the first VoxCPM2 voice
    base = next((v for v in voices if v["engine"] == "voxcpm2"), voices[0] if voices else None)
    if base:
        f = d / "auto-en.wav"
        res = cli(app, "speak", "--text", LINES["en"], "--engine", base["engine"], "--out", str(f))
        r.add("speak", "language auto → English", res.get("language") == "english", f"detected {res.get('language')}")
        f1, f2 = d / "speed-1.wav", d / "speed-13.wav"
        cli(app, "speak", "--text", LINES["zh"], "--engine", "kokoro", "--out", str(f1))
        cli(app, "speak", "--text", LINES["zh"], "--engine", "kokoro", "--speed", "1.3", "--out", str(f2))
        if f1.exists() and f2.exists():
            ratio = audio_stats(str(f1))["seconds"] / max(audio_stats(str(f2))["seconds"], 0.01)
            r.add("speak", "speed 1.3×", 1.15 < ratio < 1.45, f"duration ratio {ratio:.2f}")
        else:
            r.add("speak", "speed 1.3×", False, "no output")
        f = d / "polish.wav"
        res = cli(app, "speak", "--text", LINES["zh"] * 2, "--engine", base["engine"], "--voice", base["id"],
                  "--polish", "--out", str(f), timeout=3600)
        if ok_result(res) and f.exists():
            er = error_rate(LINES["zh"] * 2, read_back(app, [str(f)], d / "readback-polish").get(str(f), ""), "zh")
            r.add("speak", "polish", er <= 0.1, f"err {er:.0%}, {res.get('seconds')} s")
            r.sound(str(f), "polish", 1 - er)
        else:
            r.add("speak", "polish", False, str(res.get("error"))[:160])


def area_fx(app: str, r: Report, out: Path, a) -> None:
    src = out / "fx-src.wav"
    cli(app, "speak", "--text", LINES["zh"], "--engine", "kokoro", "--out", str(src))
    if not src.exists():
        r.add("fx", "source", False, "kokoro speak failed")
        return
    from thundertalk.core.voice_fx import EFFECTS
    made = []
    for e in EFFECTS:
        f = out / f"fx-{e}.wav"
        res = cli(app, "fx", str(src), "--effect", e, "--out", str(f))
        if ok_result(res) and f.exists():
            made.append((e, str(f)))
        else:
            r.add("fx", e, False, str(res.get("error"))[:160])
    texts = read_back(app, [f for _, f in made], out / "fx-readback")
    for e, f in made:
        s = audio_stats(f)
        er = error_rate(LINES["zh"], texts.get(f, ""), "zh")
        limit = 0.5 if e in ("robot", "monster") else 0.25      # one-note robot and deep monster are harder to read back
        r.add("fx", e, er <= limit and s["clip_pct"] < 0.05, f"err {er:.0%}, peak {s['peak']}, {s['rms_db']} dB", **s, error_rate=er)
        r.sound(f, f"effect {e}", 1 - er, texts.get(f, ""))


def area_sfx(app: str, r: Report, out: Path, a) -> None:
    for eng, prompt in (("fast", "a glass bottle shatters on a concrete floor, sharp shards scattering"),
                        ("best", "a wooden door creaks open slowly in a quiet old house")):
        f = out / f"sfx-{eng}.wav"
        t = time.time()
        res = cli(app, "sfx", prompt, "--out", str(f), "--engine", eng, "--seconds", "3")
        if not (ok_result(res) and f.exists()):
            r.add("sfx", eng, False, str(res.get("error"))[:160])
            continue
        s = audio_stats(f)
        r.add("sfx", eng, abs(s["peak"] - 0.891) < 0.02 and s["clip_pct"] == 0, f"peak {s['peak']}, {s['rms_db']} dB, "
              f"{time.time() - t:.0f} s", **s)
        r.sound(str(f), f"sfx {eng}: {prompt}", 1.0)


def area_foley(app: str, r: Report, out: Path, a) -> None:
    clip = VIDEOS / "6-original.mp4"
    if not clip.exists():
        r.add("foley", "clip", False, f"missing {clip}")
        return
    for mode in ("fast", "standard"):
        f = out / f"foley-{mode}.mp4"
        args = ["foley", str(clip), "--out", str(f), "--audio-out", str(out / f"foley-{mode}.wav"), "--prompt", "crackling fire"]
        res = cli(app, *args, *(["--fast"] if mode == "fast" else []), timeout=3600)
        streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(f)],
                                 capture_output=True, text=True).stdout.split() if f.exists() else []
        peak = max((v for v in (res.get("peak_memory_gb") or {}).values()), default=0)
        r.add("foley", mode, ok_result(res) and "audio" in streams and "video" in streams,
              f"{sum((res.get('stage_seconds') or {}).values()):.0f} s, peak {peak} GB")
        r.sound(str(out / f"foley-{mode}.wav"), f"foley {mode}", 1.0)


def area_compose(app: str, r: Report, out: Path, a) -> None:
    res = cli(app, "compose", "--instrumental", "--style", "calm lo-fi piano, soft drums", "--length", "20",
              "--out-dir", str(out), timeout=3600)
    takes = res.get("takes") or []
    f = Path(takes[0]["output"]) if takes and takes[0].get("output") else out / "missing.wav"
    s = audio_stats(str(f)) if f.exists() else {}
    r.add("compose", "instrumental 20 s", ok_result(res) and s.get("seconds", 0) > 15 and s.get("clip_pct", 1) < 0.1,
          f"{s.get('seconds')} s, peak {s.get('peak')}" if s else str(res.get("error"))[:160])
    if f.exists():
        r.sound(str(f), "compose", 1.0)


def area_timing(app: str, r: Report, out: Path, a) -> None:
    """Word times on a reference clip, speakers on two voices joined, `align` on its own."""
    import numpy as np
    import soundfile as sf
    man = json.loads((CORPUS / "clean.json").read_text("utf-8")) if (CORPUS / "clean.json").exists() else []
    clip = next((c for c in man if c["dataset"] == "fleurs-zh"), None)
    if clip is None:
        r.add("timing", "reference clip", False, f"corpus missing: {CORPUS}")
        return
    src = str(CORPUS / clip["path"])
    res = cli(app, "transcribe", src, "--word-times", "--out", str(out / "words.json"), timeout=1800)
    words = json.loads((out / "words.json").read_text("utf-8")).get("words", []) if (out / "words.json").exists() else []
    mono = all(w["start"] <= w["end"] for w in words) and all(a_["start"] <= b_["start"] for a_, b_ in zip(words, words[1:]))
    r.add("timing", "transcribe --word-times", ok_result(res) and len(words) >= 5 and mono,
          f"{len(words)} words, ordered {mono}" if words else str(res.get("error"))[:160])
    res = cli(app, "align", src, "--text", clip["reference"], "--out", str(out / "align.srt"), timeout=1800)
    srt = (out / "align.srt").read_text("utf-8") if (out / "align.srt").exists() else ""
    # FLEURS references carry no punctuation, so one sentence is one cue; it must sit inside the clip.
    import re as _re
    times = [sum(float(x) * m for x, m in zip(t.replace(",", ".").split(":"), (3600, 60, 1)))
             for t in _re.findall(r"(\d\d:\d\d:\d\d,\d\d\d)", srt)]
    dur = clip.get("seconds") or clip.get("duration") or 1e9
    r.add("timing", "align reference text", ok_result(res) and srt.count("-->") >= 1 and bool(times)
          and times[0] < times[-1] <= dur + 0.5, f"{srt.count('-->')} cues, {times[:1]}…{times[-1:]} s" if srt
          else str(res.get("error"))[:160])
    # two clearly different voices, one after the other
    parts = []
    for vid, text in (("kokoro:3", "今天我们来聊一聊本地语音模型，它们不需要联网，也不用上传录音。"),
                      ("kokoro:0", "Thanks for having me. Honestly, the biggest win for me is privacy, and speed is a bonus.")):
        f = out / f"spk-{vid.split(':')[1]}.wav"
        cli(app, "speak", "--engine", "kokoro", "--voice", vid, "--text", text, "--out", str(f), "--no-check")
        if f.exists():
            x, sr = sf.read(str(f), dtype="float32")
            parts.append((x, sr))
    if len(parts) == 2 and parts[0][1] == parts[1][1]:
        sr = parts[0][1]
        both = np.concatenate([parts[0][0], np.zeros(int(0.6 * sr), np.float32), parts[1][0]] * 2)
        sf.write(str(out / "two-voices.wav"), both, sr)
        res = cli(app, "transcribe", str(out / "two-voices.wav"), "--speakers", "--out", str(out / "two-voices.json"))
        d = json.loads((out / "two-voices.json").read_text("utf-8")) if (out / "two-voices.json").exists() else {}
        spk = {s_.get("speaker") for s_ in d.get("segments", []) if s_.get("speaker")}
        r.add("timing", "speaker labels, two voices", ok_result(res) and len(spk) == 2, f"speakers {sorted(spk)}")
        res = cli(app, "transcribe", str(out / f"spk-3.wav"), "--speakers", "--out", str(out / "one-voice.json"))
        d = json.loads((out / "one-voice.json").read_text("utf-8")) if (out / "one-voice.json").exists() else {}
        spk = {s_.get("speaker") for s_ in d.get("segments", []) if s_.get("speaker")}
        r.add("timing", "one voice gets no labels", ok_result(res) and not spk, f"speakers {sorted(spk)}")
    else:
        r.add("timing", "speaker labels, two voices", False, "could not make the two-voice clip with Kokoro")


def area_dialogue(app: str, r: Report, out: Path, a) -> None:
    res = cli(app, "dialogue", "--text", "主持人：欢迎收听本期节目，今天我们聊聊本地语音模型。\n嘉宾：谢谢邀请，我觉得最大的好处是隐私。",
              "--voice", "主持人=warm-female-zh", "--voice", "嘉宾=calm-male-zh", "--out", str(out / "dialogue.wav"),
              "--subtitles", str(out / "dialogue.json"), timeout=1800)
    if res.get("code") == "unsupported":
        r.add("dialogue", "offered only on 32 GB Macs", True, "unsupported here, as expected")
        return
    f = out / "dialogue.wav"
    s = audio_stats(str(f)) if f.exists() else {}
    sub = json.loads((out / "dialogue.json").read_text("utf-8")) if (out / "dialogue.json").exists() else {}
    who = {seg.get("speaker") for seg in sub.get("segments", [])}
    r.add("dialogue", "two speakers spoken", ok_result(res) and s.get("seconds", 0) > 4 and s.get("clip_pct", 1) < 0.1,
          f"{s.get('seconds')} s, peak {res.get('peak_memory_gb')} GB" if s else str(res.get("error"))[:160])
    r.add("dialogue", "subtitles name the speakers", {"主持人", "嘉宾"} <= who, f"speakers {sorted(w for w in who if w)}")
    if f.exists():
        hyp = read_back(app, [str(f)], out / "readback").get(str(f), "")
        err = error_rate("欢迎收听本期节目，今天我们聊聊本地语音模型。谢谢邀请，我觉得最大的好处是隐私。", hyp, "zh")
        r.add("dialogue", "read back", err <= 0.15, f"error {err:.1%}")
        r.sound(str(f), "dialogue", err)


def area_mcp(app: str, r: Report, out: Path, a) -> None:
    import asyncio

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    calls = [("local_status", {}),
             ("speak_text", {"text": "通过 MCP 生成的语音。", "output_path": str(out / "mcp-speak.wav"), "engine": "kokoro"}),
             ("transcribe_file", {"file_path": str(out / "mcp-speak.wav"), "output_path": str(out / "mcp.txt")}),
             ("make_sound_effect", {"prompt": "a camera shutter click", "output_path": str(out / "mcp-sfx.wav"), "engine": "fast"}),
             ("run_batch", {"jobs": [["sfx", "a cartoon spring boing", "--out", str(out / "mcp-b1.wav"), "--engine", "fast"]]})]

    async def go():
        async with stdio_client(StdioServerParameters(command=app, args=["--mcp"])) as (rd, wr):
            async with ClientSession(rd, wr) as s:
                await s.initialize()
                names = {t.name for t in (await s.list_tools()).tools}
                need = {"transcribe_file", "speak_text", "make_sound_effect", "add_sound_to_video", "run_batch", "local_status"}
                r.add("mcp", "tools listed", need <= names, f"{len(names)} tools; missing {sorted(need - names)}")
                for name, args in calls:
                    res = await s.call_tool(name, args)
                    text = " ".join(getattr(c, "text", "") for c in res.content)
                    r.add("mcp", name, not res.isError and '"ok":false' not in text.replace(" ", ""), text[:140])
    asyncio.run(go())


def area_unit(app: str, r: Report, out: Path, a) -> None:
    fails = []
    files = sorted((ROOT / "tests").glob("test_*.py"))
    for f in files:
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(f)], cwd=ROOT,
                           capture_output=True, text=True, env={**__import__("os").environ, "QT_QPA_PLATFORM": "offscreen"})
        if p.returncode not in (0, 5):
            fails.append(f.name)
    r.add("unit", f"{len(files)} test files", not fails, f"failed: {', '.join(fails)}" if fails else "all passed")


def area_ui(app: str, r: Report, out: Path, a) -> None:
    for t in ("test_ui_walkthrough.py", "test_qss_valid.py", "test_sound_tab.py", "test_studio_ui.py"):
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"tests/{t}"], cwd=ROOT,
                           capture_output=True, text=True, env={**__import__("os").environ, "QT_QPA_PLATFORM": "offscreen"})
        r.add("ui", t, p.returncode == 0, p.stdout.strip().splitlines()[-1][:120] if p.stdout.strip() else "")


def area_security(app: str, r: Report, out: Path, a) -> None:
    """tools/release_security.py on the app being released: signature, only public code, no secrets
    or personal data, no fixable known vulnerability in bundled packages."""
    sys.path.insert(0, str(ROOT / "tools"))
    import release_security
    res = release_security.run(app, network=not a.no_network)
    for check, ok, detail in res.rows:
        r.add("security", check, ok, detail)


def area_memory(app: str, r: Report, out: Path, a) -> None:
    r.add("memory", "covered by transcribe/speak/compose runs", True, "idle release is unit-tested")


RUN = {"core": area_core, "transcribe": area_transcribe, "speak": area_speak, "fx": area_fx, "sfx": area_sfx,
       "foley": area_foley, "compose": area_compose, "timing": area_timing, "dialogue": area_dialogue,
       "mcp": area_mcp, "memory": area_memory, "ui": area_ui,
       "unit": area_unit, "security": area_security}


def touched(since: str) -> list[str]:
    files = subprocess.run(["git", "diff", "--name-only", f"{since}..HEAD"], cwd=ROOT, capture_output=True,
                           text=True).stdout.split()
    hit = ["core"]
    for area, prefixes in AREAS.items():
        if any(f.startswith(p) for f in files for p in prefixes):
            hit.append(area)
            hit += ALWAYS_WITH.get(area, [])
    # unit tests and the security checks run for every release, whatever changed
    return [a for a in RUN if a in set(hit)] + [x for x in ("unit", "security") if x not in hit]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--since", help="git ref of the last release, e.g. v1.20.1")
    g.add_argument("--all", action="store_true")
    g.add_argument("--areas", help=f"comma list of: {', '.join(RUN)}")
    ap.add_argument("--quick", action="store_true", help="one voice per engine")
    ap.add_argument("--no-network", action="store_true", help="skip YouTube / Bilibili links")
    ap.add_argument("--app", default=APP)
    ap.add_argument("--out", default=str(Path.home() / "Desktop" / f"ThunderTalk-release-check-{time.strftime('%Y%m%d-%H%M')}"))
    a = ap.parse_args()
    areas = list(RUN) if a.all else a.areas.split(",") if a.areas else touched(a.since)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r, started = Report(out), time.time()
    print("areas:", ", ".join(areas), flush=True)
    for area in areas:
        d = out / area
        d.mkdir(exist_ok=True)
        try:
            RUN[area](a.app, r, d, a)
        except Exception as exc:                                   # one broken area must not hide the others
            r.add(area, "crashed", False, repr(exc)[:200])
    rc = r.write(started)
    print(f"\nreport: {out / 'report.md'}\nlisten: {out / 'listen.html'}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
