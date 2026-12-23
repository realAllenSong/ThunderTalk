"""In-app auto-updater for ThunderTalk.

Workflow:
  1. check_for_update() hits the GitHub Releases API and returns
     UpdateInfo if a strictly-newer version with a macOS zip asset
     is published. None if you're already on the latest, or on any
     network error (silent — we never block the UI).
  2. download_update() streams the asset to ~/Library/Caches/
     thundertalk/updates/ with progress callbacks.
  3. install_update() writes a tiny bash helper next to the zip,
     spawns it detached, and exits the app. The helper waits for
     the running process to terminate, swaps the .app in place,
     strips the quarantine xattr, and relaunches.

Direct overwrite of the running .app fails on macOS (the OS holds
the executable open), so the spawn-helper-then-exit dance is the
standard pattern; Sparkle does the same thing under the hood.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import ssl
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional

from thundertalk.core import netsource


_API_URL = "https://api.github.com/repos/realAllenSong/ThunderTalk/releases/latest"
# The same release, copied from GitHub to Cloudflare R2 by a Worker and to ModelScope by
# .github/workflows/modelscope.yml (core/netsource.py). Asked when GitHub does not answer;
# in mainland China the download itself also goes to ModelScope first.
_MIRROR_URL = "https://dl.entropinia.com/app/latest.json"
_MS_MIRROR_URL = netsource.MS_RELEASES + "/latest.json"
_USER_AGENT = "ThunderTalk-Updater"

_CACHE_DIR = pathlib.Path.home() / "Library" / "Caches" / "thundertalk" / "updates"


@dataclass
class UpdateInfo:
    version: str        # e.g. "1.1.0" (no leading "v")
    zip_url: str        # browser_download_url of the macOS zip asset
    release_url: str    # https://github.com/.../releases/tag/v1.1.0
    notes: str          # Markdown body of the release
    sha256: str = ""    # of the zip, as GitHub reports it (checked after download)
    mirror_url: str = ""  # the same zip on dl.entropinia.com
    tag: str = ""         # e.g. "v1.1.0", for netsource.app_release_urls
    asset: str = ""       # e.g. "ThunderTalk-v1.1.0-macOS.zip"


# ── version comparison ────────────────────────────────────────────


def _parse_version(v: str) -> tuple[int, ...]:
    """'v1.0.3' / '1.0.3' → (1, 0, 3). Non-numeric segments raise
    ValueError to caller — handled at call site."""
    cleaned = v.lstrip("vV").strip()
    return tuple(int(p) for p in cleaned.split("."))


def _is_newer(remote: str, local: str) -> bool:
    try:
        return _parse_version(remote) > _parse_version(local)
    except (ValueError, AttributeError):
        return False


# ── public API ────────────────────────────────────────────────────


def check_for_update(current_version: str) -> Optional[UpdateInfo]:
    """The newest release that GitHub, the R2 mirror or ModelScope knows of, if it is newer
    than ``current_version``; else None. All three are asked (a mirror may lag behind, or
    GitHub may not answer from mainland China). For the same version GitHub's description
    wins (it carries the release notes). Never raises: background polls must not crash the app."""
    from concurrent.futures import ThreadPoolExecutor
    checks = [_check_github, *[(lambda v, u=u: _check_manifest(u, v)) for u in _manifest_order()]]
    with ThreadPoolExecutor(max_workers=len(checks)) as pool:
        found = [f.result() for f in [pool.submit(_safe, c, current_version) for c in checks]]
    best: Optional[UpdateInfo] = None
    for info in found:                       # GitHub first: it keeps ties
        if info is not None and (best is None or _is_newer(info.version, best.version)):
            best = info
    return best


def _safe(check, current_version: str) -> Optional[UpdateInfo]:
    try:
        return check(current_version)
    except Exception as exc:                 # noqa: BLE001
        print(f"[Updater] check failed: {exc}")
        return None


def _manifest_order() -> list[str]:
    return [_MS_MIRROR_URL, _MIRROR_URL] if netsource.in_mainland_china() else [_MIRROR_URL, _MS_MIRROR_URL]


def _check_github(current_version: str) -> Optional[UpdateInfo]:
    """GitHub Releases' latest release, if newer and it has the macOS zip."""
    req = urllib.request.Request(_API_URL, headers={"User-Agent": _USER_AGENT})
    try:
        ctx = ssl.create_default_context()
        with urllib.request.urlopen(req, context=ctx, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"[Updater] GitHub check failed ({exc})")
        return None

    tag = data.get("tag_name") or ""
    if not tag or not _is_newer(tag, current_version):
        return None

    zip_url = sha = name_found = ""
    for asset in data.get("assets", []) or []:
        name = asset.get("name", "").lower()
        if "macos" in name and name.endswith(".zip"):
            zip_url = asset.get("browser_download_url", "")
            sha = (asset.get("digest") or "").removeprefix("sha256:")
            name_found = asset.get("name", "")
            break
    if not zip_url:
        # Newer tag exists but no macOS asset — treat as not-yet-published.
        return None

    return UpdateInfo(
        version=tag.lstrip("vV"),
        zip_url=zip_url,
        release_url=data.get("html_url", ""),
        notes=data.get("body", "") or "",
        sha256=sha,
        mirror_url=f"https://dl.entropinia.com/app/{tag}/{name_found}" if name_found else "",
        tag=tag,
        asset=name_found,
    )


def _check_mirror(current_version: str) -> Optional[UpdateInfo]:
    """The release as our mirrors describe it (no release notes there): ModelScope first
    in mainland China, R2 first elsewhere; the first one with a newer release is used."""
    for manifest_url in _manifest_order():
        info = _check_manifest(manifest_url, current_version)
        if info is not None:
            return info
    return None


def _check_manifest(manifest_url: str, current_version: str) -> Optional[UpdateInfo]:
    """One mirror's ``latest.json``, if it lists a newer release with the macOS zip."""
    req = urllib.request.Request(manifest_url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, context=ssl.create_default_context(), timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"[Updater] mirror check failed ({manifest_url.split('/')[2]}): {exc}")
        return None
    tag = data.get("tag") or ""
    if not tag or not _is_newer(tag, current_version):
        return None     # this mirror may simply not have the new release yet
    for name, a in (data.get("assets") or {}).items():
        if "macos" in name.lower() and name.lower().endswith(".zip") and a.get("url"):
            return UpdateInfo(version=tag.lstrip("vV"), zip_url=a["url"],
                              release_url=data.get("html_url") or data.get("source", ""),
                              notes="", sha256=a.get("sha256", ""), mirror_url=a["url"],
                              tag=tag, asset=name)
    return None


def download_update(
    info: UpdateInfo,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> pathlib.Path:
    """Stream the zip to the cache dir. progress_cb(downloaded, total)
    fires every 64 KB chunk. Returns the path of the saved zip."""
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = _CACHE_DIR / f"ThunderTalk-v{info.version}-macOS.zip"

    # Every mirror serves the same zip; the order follows the region (netsource.app_release_urls).
    ordered = netsource.app_release_urls(info.tag, info.asset) if info.tag and info.asset else []
    sources = [u for u in dict.fromkeys([*ordered, info.zip_url, info.mirror_url]) if u]
    last: Optional[Exception] = None
    for url in sources:
        try:
            _download_from(url, target, progress_cb)
        except Exception as exc:
            print(f"[Updater] download from {url.split('/')[2]} failed: {exc}")
            last = exc
            continue
        if info.sha256 and _sha256(target) != info.sha256:
            target.unlink(missing_ok=True)
            last = ValueError("downloaded update does not match its sha256")
            print(f"[Updater] {url.split('/')[2]} served a zip with the wrong sha256")
            continue
        return target
    raise last or RuntimeError("no download source")


def _sha256(path: pathlib.Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_from(url: str, target: pathlib.Path, progress_cb) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        tmp = target.with_suffix(target.suffix + ".part")
        with open(tmp, "wb") as f:
            while True:
                chunk = resp.read(64 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if progress_cb:
                    progress_cb(downloaded, total)
        tmp.replace(target)


def prepare_update(zip_path: pathlib.Path) -> pathlib.Path:
    """Extract and check the downloaded bundle; returns the new .app.

    Slow (about 15 s for the ~950 MB bundle), so it runs on the download
    thread right after the download. The later "install" click then only
    has to quit: running it on the UI thread froze the window.
    """
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for stale in _CACHE_DIR.glob("thundertalk-update-*"):   # earlier, never installed
        shutil.rmtree(stale, ignore_errors=True)
    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="thundertalk-update-", dir=_CACHE_DIR))
    try:
        # IMPORTANT: don't use zipfile.extractall here. Python's zipfile
        # ignores the Unix permission bits stored in the ZIP's extra
        # data, so it strips the +x bit on Contents/MacOS/ThunderTalk
        # and silently drops the AppleDouble (._*) sidecars that carry
        # resource forks for signed Qt frameworks. ditto -x -k is the
        # symmetric Mac-aware extractor for the archive we build with
        # ditto; it preserves perms, xattrs, and AppleDouble metadata.
        subprocess.run(
            ["/usr/bin/nice", "-n", "15", "/usr/bin/ditto", "-x", "-k", str(zip_path), str(tmpdir)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise

    # The zip ditto produces normally has ThunderTalk.app at the
    # root, but accept any depth as a defensive read.
    candidates = list(tmpdir.glob("ThunderTalk.app")) or list(tmpdir.rglob("ThunderTalk.app"))
    if not candidates:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise RuntimeError("ThunderTalk.app not found in update zip")
    new_app = candidates[0]

    # The extracted binary must be executable, else the helper would
    # faithfully install a broken bundle. Fail here instead — the running
    # app is still intact.
    new_binary = new_app / "Contents" / "MacOS" / "ThunderTalk"
    if not new_binary.is_file() or not os.access(new_binary, os.X_OK):
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise RuntimeError(
            "Extracted bundle's executable is missing or not +x — refusing "
            "to install a broken bundle. Re-download manually from Releases."
        )
    # The zip may come from a mirror (dl.entropinia.com) and its sha256 from that same mirror,
    # so the bytes alone don't prove who built it. Install only an app signed by our own
    # Developer ID team, intact and notarized; anything else stays out.
    problem = verify_signature(new_app)
    if problem:
        shutil.rmtree(tmpdir, ignore_errors=True)
        zip_path.unlink(missing_ok=True)
        raise RuntimeError(f"Update refused: {problem}. Re-download manually from Releases.")
    if not starts(new_app):
        note_bad_version(bundle_version(new_app))
        shutil.rmtree(tmpdir, ignore_errors=True)
        zip_path.unlink(missing_ok=True)
        raise RuntimeError("Update refused: the new version does not start on this Mac.")
    zip_path.unlink(missing_ok=True)   # extracted; no need to keep ~300 MB around
    return new_app


# Apple Developer ID team that signs every ThunderTalk release (public: it is in each signature).
TEAM_ID = "VA85NH6QKH"


def _team_id(app: pathlib.Path) -> str:
    out = subprocess.run(["/usr/bin/codesign", "-dv", "--verbose=2", str(app)],
                         capture_output=True, text=True, timeout=60).stderr
    for line in out.splitlines():
        if line.startswith("TeamIdentifier="):
            return line.split("=", 1)[1].strip()
    return ""


def verify_signature(app: pathlib.Path) -> str:
    """'' when ``app`` is intact, signed by our team and notarized; otherwise what is wrong."""
    try:
        v = subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(app)],
                           capture_output=True, text=True, timeout=600)
        if v.returncode != 0:
            return "its code signature is broken or missing"
        team = _team_id(app)
        if team != TEAM_ID:
            return f"it is signed by another developer ({team or 'none'})"
        a = subprocess.run(["/usr/sbin/spctl", "--assess", "--type", "execute", "-vv", str(app)],
                           capture_output=True, text=True, timeout=600)
        if a.returncode != 0 or "Notarized" not in a.stderr:
            return "Apple has not notarized it"
    except (OSError, subprocess.SubprocessError) as exc:
        return f"its signature could not be checked ({type(exc).__name__})"
    return ""


# ── rollback: an update that does not start never costs the user their app ──
# 1. Before it is offered, the new version starts once, hidden, in an empty home (``starts``).
# 2. After "Restart to Update" the helper keeps the old app until the new one says it is up
#    (``mark_started``); if it goes away before that, the old one is put back and opened.
# Either way the version is remembered and not installed by itself again.

def _started_file() -> pathlib.Path:
    return _CACHE_DIR / "started"


def _bad_file() -> pathlib.Path:
    return _CACHE_DIR / "did-not-start"


def bundle_version(app: pathlib.Path) -> str:
    import plistlib
    try:
        return str(plistlib.loads((app / "Contents/Info.plist").read_bytes()).get("CFBundleShortVersionString", ""))
    except (OSError, ValueError):
        return ""


def starts(app: pathlib.Path, timeout: float = 300) -> bool:
    """Run the new version's own ``--selftest start``: hidden, no arguments of the user's, an empty
    home. Every release from 1.29 on has it. Too slow to answer is not a failure (a busy Mac
    checks a new app for a long time); the helper still watches the real start."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="thundertalk-start-") as home:
        env = {**os.environ, "HOME": home, "QT_QPA_PLATFORM": "offscreen"}
        try:
            r = subprocess.run(["/usr/bin/nice", "-n", "15", str(app / "Contents/MacOS/ThunderTalk"),
                                "--selftest", "start"], capture_output=True, text=True, timeout=timeout, env=env,
                               stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            print("[Updater] the new version's start check took too long; going on")
            return True
        except OSError as exc:
            print(f"[Updater] the new version cannot run: {exc}")
            return False
    if "SELFTEST PASS" in r.stdout:
        return True
    print(f"[Updater] the new version did not start (exit {r.returncode}): {(r.stdout + r.stderr)[-600:]}")
    return False


def mark_started() -> None:
    """The app is up and its event loop runs: the update helper can drop the old copy."""
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _started_file().write_text(str(os.getpid()), encoding="utf-8")
    except OSError as exc:
        print(f"[Updater] {exc}")


def note_bad_version(version: str) -> None:
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _bad_file().write_text(version, encoding="utf-8")
    except OSError as exc:
        print(f"[Updater] {exc}")


def bad_version() -> str:
    """The version that did not start here, or ''."""
    try:
        return _bad_file().read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def rolled_back_version() -> str:
    """Said once: the version the helper took back out, on the first start after it did."""
    told = _CACHE_DIR / "rolled-back"
    try:
        version = told.read_text(encoding="utf-8").strip()
        told.unlink()
        return version
    except OSError:
        return ""


def install_update(new_app: pathlib.Path, app_path: pathlib.Path, relaunch: bool = True) -> None:
    """Schedule a detached helper that swaps the running .app once this
    process exits, then (``relaunch``) opens the new one. *new_app* comes
    from ``prepare_update``. After this call returns the caller quits
    (or is already quitting: install on quit passes ``relaunch=False``).

    The helper waits for this process only, by pid: ``ThunderTalk --mcp``
    servers and CLI jobs run from the same bundle under the same name and
    are never waited on or killed (they keep the old code until they end).
    """
    open_new = "open \"$OLD\"\n" if relaunch else "echo 'not relaunching (installed on quit)'\n"
    watch = _WATCH.replace("@STARTED@", shlex_quote(str(_started_file()))).replace(
        "@BAD@", shlex_quote(str(_bad_file()))).replace("@ROLLED@", shlex_quote(str(_CACHE_DIR / "rolled-back"))).replace(
        "@VERSION@", shlex_quote(bundle_version(new_app))) if relaunch else ""
    forget = f"rm -f {shlex_quote(str(_started_file()))}\n" if relaunch else ""
    tmpdir = new_app.parent
    helper = tmpdir / "install.sh"
    helper.write_text(
        "#!/bin/bash\n"
        "set -u\n"
        "# All output goes to /tmp/thundertalk-install.log so post-mortem\n"
        "# debugging works (the parent process is gone by the time the\n"
        "# helper runs, so the user can't see stderr otherwise).\n"
        "LOG=/tmp/thundertalk-install.log\n"
        "exec >> \"$LOG\" 2>&1\n"
        "echo \"=== install start: $(date) ===\"\n"
        f"OLD={shlex_quote(str(app_path))}\n"
        f"NEW={shlex_quote(str(new_app))}\n"
        "echo \"OLD=$OLD\"\n"
        "echo \"NEW=$NEW\"\n"
        f"APP_PID={os.getpid()}\n"
        "# Wait for this app (by pid, never by name: MCP servers and CLI jobs\n"
        "# share the name) to exit. Bound at 30 s, then end it so the\n"
        "# install isn't a permanent hang.\n"
        "for i in {1..150}; do\n"
        "    if ! kill -0 \"$APP_PID\" 2>/dev/null; then break; fi\n"
        "    sleep 0.2\n"
        "done\n"
        "if kill -0 \"$APP_PID\" 2>/dev/null; then kill \"$APP_PID\"; sleep 1; fi\n"
        "if [ ! -d \"$NEW\" ]; then\n"
        "    echo 'ERROR: new bundle missing'\n"
        "    exit 1\n"
        "fi\n"
        "BAK=\"${OLD}.update-old.$$\"\n"
        "echo \"backing up old to $BAK\"\n"
        "mv \"$OLD\" \"$BAK\" || { echo 'mv failed'; exit 1; }\n"
        "# The update is extracted under ~/Library/Caches, normally on the\n"
        "# same volume as /Applications, so a rename swaps it instantly.\n"
        "# Otherwise copy with ditto — never cp -R, which can strip the +x\n"
        "# bit on Contents/MacOS/ThunderTalk and break the signature.\n"
        "if mv \"$NEW\" \"$OLD\" 2>/dev/null; then\n"
        "    echo 'swapped by rename'\n"
        "elif ditto \"$NEW\" \"$OLD\"; then\n"
        "    echo 'swapped by ditto copy'\n"
        "else\n"
        "    echo 'swap failed; rolling back'\n"
        "    rm -rf \"$OLD\" 2>/dev/null || true\n"
        "    mv \"$BAK\" \"$OLD\"\n"
        + open_new +
        "    exit 1\n"
        "fi\n"
        "xattr -dr com.apple.quarantine \"$OLD\" 2>/dev/null || true\n"
        + forget + open_new + watch +
        "# Housekeeping after the relaunch, off the critical path.\n"
        "rm -rf \"$BAK\"\n"
        "echo 'codesign verify:'\n"
        "codesign --verify --verbose=2 \"$OLD\" 2>&1 | tail -3 || true\n"
        f"rm -rf {shlex_quote(str(tmpdir))}\n"
        "echo \"=== install done: $(date) ===\"\n"
    )
    helper.chmod(0o755)

    # Detach so the helper outlives this Python process.
    subprocess.Popen(
        ["/bin/bash", str(helper)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


# Runs after the new version was opened. It ends as soon as that version says it is up. Gone
# before that (a crash, or force-quit because it hung): the previous version comes back. Only a
# process without arguments counts, so MCP servers and CLI jobs do not; nothing is ever killed.
# (The path goes to awk through its environment: as `-v p=…` macOS shows it at the end of awk's own
# command line, and awk then found itself.)
_WATCH = r"""STARTED=@STARTED@
BIN="$OLD/Contents/MacOS/ThunderTalk"
running() { ps -axwwo command= | BIN="$BIN" awk 'BEGIN { p = ENVIRON["BIN"] } length($0) >= length(p) && substr($0, length($0) - length(p) + 1) == p { f = 1 } END { exit !f }'; }
up=""
watch() {
gone=0; seen=""
for i in $(seq 1 ${THUNDERTALK_WATCH_TICKS:-1200}); do
    if [ -f "$STARTED" ]; then up=1; break; fi
    if running; then seen=1; gone=0; else gone=$((gone + 1)); fi
    if [ -n "$seen" ] && [ "$gone" -ge 6 ]; then break; fi
    if [ -z "$seen" ] && [ "$gone" -ge 20 ]; then break; fi
    sleep 0.5
done
}
watch
# macOS can end the first start after a swap by mistake (its scan of the new app failed to read it);
# the same app passes a moment later. Only a version that goes away three times is taken back out.
for again in 1 2; do
    if [ -n "$up" ] || running; then break; fi
    echo 'the new version went away; opening it again'
    sleep "${THUNDERTALK_REOPEN_S:-3}"
    open "$OLD"
    watch
done
if [ -z "$up" ] && ! running; then
    echo 'the new version did not start; putting the previous one back'
    printf %s @VERSION@ > @BAD@
    printf %s @VERSION@ > @ROLLED@
    rm -rf "$OLD" && mv "$BAK" "$OLD" && open "$OLD"
    exit 1
fi
"""


def shlex_quote(s: str) -> str:
    """Single-quote-escape for bash. Local copy to avoid pulling in shlex
    just for this; we only quote known-safe absolute paths."""
    return "'" + s.replace("'", "'\"'\"'") + "'"


def installed_app_path() -> Optional[pathlib.Path]:
    """Resolve the path to the running ThunderTalk.app, if we're in
    one. Returns None when running from source (``.venv/bin/python
    run.py``) — auto-update is meaningless in that case."""
    # PyInstaller-bundled apps put the executable under
    # /path/to/ThunderTalk.app/Contents/MacOS/ThunderTalk and set
    # sys._MEIPASS to the bundle's _internal dir.
    import sys
    meipass = getattr(sys, "_MEIPASS", "")
    if not meipass:
        return None
    p = pathlib.Path(meipass)
    while p != p.parent:
        if p.suffix == ".app":
            return p
        p = p.parent
    return None
