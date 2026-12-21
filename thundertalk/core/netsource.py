"""Where downloads come from, so the app works on any network.

Hugging Face and GitHub are slow or blocked on some networks (mainland China most of
all). Every download therefore has more than one source, tried in order:

* Hugging Face models: huggingface.co, then hf-mirror.com (the community mirror that
  sherpa-onnx, Xinference and most Chinese guides point to), then ModelScope.
* GitHub release files and PyPI wheels: the original host, then our own mirror on
  Cloudflare R2 (``dl.entropinia.com``; a Worker copies GitHub releases there) or the
  TUNA / Aliyun PyPI mirrors.
* ThunderTalk's own installers (app updates): also ModelScope, and in mainland China
  (by time zone) ModelScope goes first (``app_release_urls``).

Nothing from a mirror is trusted on its own: release files and wheels are checked
against the sha256 the app ships with, and Hugging Face files fetched through a mirror
against ``model_manifest.json`` (sizes and hashes read from huggingface.co when the
app was built). A file that does not match is deleted and the next source is tried.

Order: a quick probe decides: if huggingface.co / github.com answer within a few
seconds they go first, otherwise the mirrors do. The result is remembered for the session and redone
after a failure.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import subprocess
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Optional

HF_OFFICIAL = "https://huggingface.co"
HF_MIRROR = "https://hf-mirror.com"
MODELSCOPE = "https://www.modelscope.cn"
R2 = "https://dl.entropinia.com"
# ThunderTalk's own installers on ModelScope's CDN inside mainland China, copied from
# GitHub Releases by .github/workflows/modelscope.yml (tools/mirror_modelscope.py).
MS_RELEASES = "https://modelscope.cn/models/oulasong/ThunderTalk-Releases/resolve/master"
PYPI_MIRRORS = ("https://pypi.tuna.tsinghua.edu.cn", "https://mirrors.aliyun.com/pypi")

# GitHub files the app downloads, with the sha256 GitHub reports for them. The R2 mirror
# holds the same bytes under github/<owner>/<repo>/<tag>/<name>.
GITHUB_SHA256 = {
    "k2-fsa/sherpa-onnx/asr-models/sherpa-onnx-funasr-nano-int8-2025-12-30.tar.bz2":
        "eb43d7ccc2e86b243f6a03b7df361033dda66db9523d1a92bf6aca2b50c9476b",
    "k2-fsa/sherpa-onnx/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2":
        "6fc4426b54aa549a0019b8a75b8dea59164e71790a37ac56a045ad57f915f714",
    "k2-fsa/sherpa-onnx/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2":
        "1495e91b59d7fc53ddca91f3431758ec99f8fa253fdb0e1e851be0f72b14b0f9",
    "k2-fsa/sherpa-onnx/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2":
        "393f8a14e2f5fb96746aaab342997a40641001fbd5bf9592a080a8329178ee96",
    "k2-fsa/sherpa-onnx/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2":
        "7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e",
    "k2-fsa/sherpa-onnx/tts-models/kokoro-multi-lang-v1_1.tar.bz2":
        "b78e1ac42b852e839cceaafbe88f66806bf5860992d1d7b9a3f2ad1198427aed",
    "k2-fsa/sherpa-onnx/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx":
        "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
}

_PROBES = {"hf": (HF_OFFICIAL + "/api/models/Qwen/Qwen3-ASR-0.6B", HF_MIRROR + "/api/models/Qwen/Qwen3-ASR-0.6B"),
           "github": ("https://github.com/k2-fsa/sherpa-onnx/releases", R2 + "/app/latest.json")}
_lock = threading.Lock()
_order: dict[str, tuple[bool, float]] = {}      # group -> (official first?, when decided)



def _answers(url: str, timeout: float = 4.0) -> bool:
    try:
        r = subprocess.run(["curl", "-s", "-o", "/dev/null", "-L", "-w", "%{http_code}",
                            "--connect-timeout", str(timeout), "--max-time", str(timeout + 2), url],
                           capture_output=True, text=True, timeout=timeout + 4)
        return r.stdout.strip().startswith(("2", "3"))
    except Exception:
        return False


def official_first(group: str) -> bool:
    """Whether the official host goes first for ``group`` ("hf" or "github")."""
    with _lock:
        hit = _order.get(group)
        if hit and time.monotonic() - hit[1] < 3600:
            return hit[0]
    official, mirror = _PROBES[group]
    with cf.ThreadPoolExecutor(2) as ex:
        a, b = ex.submit(_answers, official), ex.submit(_answers, mirror)
        first = a.result() or not b.result()
    with _lock:
        _order[group] = (first, time.monotonic())
    return first


def forget(group: str) -> None:
    """A download from the first source failed: probe again next time."""
    with _lock:
        _order.pop(group, None)


def hf_endpoints() -> list[str]:
    """Hugging Face endpoints in the order to try (ModelScope is handled separately)."""
    if os.environ.get("HF_ENDPOINT"):                      # the user set one themselves
        return [os.environ["HF_ENDPOINT"].rstrip("/")]
    return [HF_OFFICIAL, HF_MIRROR] if official_first("hf") else [HF_MIRROR, HF_OFFICIAL]


# Mainland China time zones (IANA names macOS uses, plus old aliases).
CN_TIMEZONES = {"Asia/Shanghai", "Asia/Chongqing", "Asia/Chungking", "Asia/Harbin",
                "Asia/Urumqi", "Asia/Kashgar", "PRC"}


def system_timezone() -> str:
    """IANA name of the Mac's time zone, e.g. "Asia/Shanghai" ("" if unknown)."""
    try:
        target = os.readlink("/etc/localtime")
    except OSError:
        return os.environ.get("TZ", "")
    return target.split("zoneinfo/", 1)[-1] if "zoneinfo/" in target else ""


def in_mainland_china() -> bool:
    """Whether to treat this Mac as being in mainland China, for ThunderTalk's own
    installers. THUNDERTALK_REGION=cn|global overrides; otherwise the time zone decides."""
    forced = os.environ.get("THUNDERTALK_REGION", "").strip().lower()
    if forced in ("cn", "china"):
        return True
    if forced in ("global", "intl"):
        return False
    return system_timezone() in CN_TIMEZONES


def app_release_urls(tag: str, name: str) -> list[str]:
    """Where to download ThunderTalk's own release file ``name`` of ``tag``, best first.

    Mainland China: ModelScope (CDN in China), then R2, then GitHub. Elsewhere: GitHub,
    then R2, then ModelScope; mirrors first when github.com does not answer. Every source
    serves the same bytes; callers check the sha256 and, for app updates, the signature.
    """
    gh = f"https://github.com/realAllenSong/ThunderTalk/releases/download/{tag}/{name}"
    ms, r2 = f"{MS_RELEASES}/{tag}/{name}", f"{R2}/app/{tag}/{name}"
    if in_mainland_china():
        return [ms, r2, gh]
    return [gh, r2, ms] if official_first("github") else [r2, ms, gh]


def github_key(url: str) -> Optional[str]:
    """``owner/repo/tag/name`` for a GitHub release download URL, else None."""
    p = "https://github.com/"
    if not url.startswith(p) or "/releases/download/" not in url:
        return None
    owner_repo, rest = url[len(p):].split("/releases/download/", 1)
    return f"{owner_repo}/{rest}"


def candidates(url: str) -> list[str]:
    """Every URL that serves the same bytes as ``url``, best first."""
    key = github_key(url)
    if key and key.startswith("realAllenSong/ThunderTalk/"):
        tag, name = key.split("/", 2)[2].split("/", 1)
        return app_release_urls(tag, name)
    elif key:
        alts = [f"{R2}/github/{key}"]
    elif url.startswith("https://codeload.github.com/"):
        owner, repo, _zip, ref = url[len("https://codeload.github.com/"):].split("/")[:4]
        alts = [f"{R2}/github/{owner}/{repo}/{ref}.zip"]
    elif url.startswith("https://files.pythonhosted.org/"):
        path = url[len("https://files.pythonhosted.org/"):]
        alts = [f"{m}/{path}" for m in PYPI_MIRRORS]
        return [url, *alts] if official_first("github") else [*alts, url]
    else:
        return [url]
    return [url, *alts] if official_first("github") else [*alts, url]


def expected_sha256(url: str) -> Optional[str]:
    key = github_key(url)
    return GITHUB_SHA256.get(key) if key else None


def sha256_of(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── Hugging Face manifest (files and hashes at a known commit) ──────────────

@lru_cache(maxsize=1)
def manifest() -> dict:
    p = Path(__file__).with_name("model_manifest.json")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def manifest_entry(repo_id: str) -> Optional[dict]:
    """{"commit": ..., "files": {path: {"size": n, "sha256"|"git": hex}}} or None."""
    return manifest().get(repo_id)


def git_blob_sha1(path: Path) -> str:
    import hashlib
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def verify_file(path: Path, meta: dict) -> bool:
    if not path.is_file() or path.stat().st_size != meta.get("size", -1):
        return False
    if "sha256" in meta:
        return sha256_of(path) == meta["sha256"]
    if "git" in meta:
        return git_blob_sha1(path) == meta["git"]
    return True


def prefer_hf(endpoint: str) -> None:
    """``endpoint`` just worked: try it first for the rest of the session, and point
    huggingface_hub there too, so loaders that look a repo up by name (mlx-audio and
    others) do not wait on a host this network cannot reach."""
    with _lock:
        _order["hf"] = (endpoint == HF_OFFICIAL, time.monotonic())
    if os.environ.get("HF_ENDPOINT"):
        return
    try:
        from huggingface_hub import constants
        constants.ENDPOINT = endpoint
        constants.HUGGINGFACE_CO_URL_TEMPLATE = endpoint + "/{repo_id}/resolve/{revision}/{filename}"
    except Exception:
        pass


def warm_up() -> None:
    """Probe once in the background at launch (never on the UI thread)."""
    try:
        if not official_first("hf"):
            prefer_hf(HF_MIRROR)
        official_first("github")
    except Exception:
        pass


# Our Hugging Face repos live under a lower-case namespace on ModelScope.
MODELSCOPE_REPOS = {
    "Oulasong/ThunderTalk-ASR-0.6B": "oulasong/ThunderTalk-ASR-0.6B",
    "Oulasong/IndexTTS-2.5-MLX": "oulasong/IndexTTS-2.5-MLX",
    "Oulasong/MOSS-Audio-Tokenizer-fp16": "oulasong/MOSS-Audio-Tokenizer-fp16",
}


def modelscope_repo(repo_id: str) -> str:
    """The same repo's name on ModelScope (Qwen and mlx-community keep theirs)."""
    return MODELSCOPE_REPOS.get(repo_id, repo_id)
