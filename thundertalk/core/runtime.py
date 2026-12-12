"""Pinned optional PyTorch wheels, installed without pip into a frozen app.

Transformers and SciPy stay bundled: MLX speech uses them too. Wheel source,
metadata and relative native-library layout are preserved (torch JIT needs
source). No user Python, shell activation or DYLD environment is needed.

Named components: ``torch`` (translation, IndexTTS), ``music`` (ACE-Step's
small pure-Python dependencies) and ``foley`` (HunyuanVideo-Foley), both of
which require ``torch``. Music and foley only run in a freshly spawned worker,
so installing them never needs an app restart.

A manifest may also list ``sources``: an upstream source archive pinned to a
commit, of which only ``include`` (under the archive's ``strip`` prefix) is
unpacked. Archive bytes are not stable across re-packing, so the check is a
hash over the unpacked files (``tree_sha256``), not over the archive.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import platform
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

_HERE = Path(__file__).parent
_MANIFEST = json.loads((_HERE / "runtime_manifest.json").read_text())
_MUSIC_MANIFEST = json.loads((_HERE / "runtime_music_manifest.json").read_text())
_FOLEY_MANIFEST = json.loads((_HERE / "runtime_foley_manifest.json").read_text())
RUNTIME_ID = _MANIFEST["id"]
SIZE_MB = round(sum(w["size"] for w in _MANIFEST["wheels"]) / 1e6)
COMPONENTS = ("torch", "music", "foley")


def _manifest(component: str) -> dict:
    if component == "torch":
        return _MANIFEST
    if component == "music":
        return _MUSIC_MANIFEST
    if component == "foley":
        return _FOLEY_MANIFEST
    raise ValueError(component)


def _entries(manifest: dict) -> list[dict]:
    """Everything a component downloads: wheels, then pinned source archives."""
    return [*manifest["wheels"], *manifest.get("sources", ())]


def closure(component: str = "torch") -> tuple[str, ...]:
    """``component`` and everything it requires, dependencies first."""
    out: list[str] = []
    for dep in _manifest(component).get("requires", ()):
        out += [c for c in closure(dep) if c not in out]
    return (*out, component)


def root() -> Path:
    return Path.home() / ".thundertalk" / "runtime"


def path(component: str = "torch") -> Path:
    return root() / _manifest(component)["id"]


def _has_package(base: Path, wheel: dict) -> bool:
    name = wheel.get("package", wheel["name"])
    return (base / name / "__init__.py").is_file() or (base / f"{name}.py").is_file()


def _installed(component: str) -> bool:
    manifest = _manifest(component)
    base = path(component)
    try:
        return ((base / "complete.json").read_text() == json.dumps(manifest, sort_keys=True)
                and all(_has_package(base, w) for w in _entries(manifest)))
    except OSError:
        return False


def installed(component: str = "torch") -> bool:
    return all(_installed(c) for c in closure(component))


def needed(component: str = "torch") -> bool:
    """Source checkouts keep using the developer's environment."""
    return bool(getattr(sys, "frozen", False)) and not installed(component)


def size_mb(component: str = "torch") -> int:
    """Download still missing for ``component`` and its requirements."""
    return round(sum(w["size"] for c in closure(component) if not _installed(c)
                     for w in _entries(_manifest(c))) / 1e6)


def activate(component: str = "torch") -> None:
    for component in closure(component):
        if _installed(component):
            entry = str(path(component))
            if entry not in sys.path:
                sys.path.insert(0, entry)
                importlib.invalidate_caches()


def require(component: str = "torch") -> None:
    if not getattr(sys, "frozen", False):
        return
    from thundertalk.core.i18n import t
    if needed(component):
        raise RuntimeError(t("runtime.required").format(size=size_mb(component)))
    # Transformers caches lazy class availability when first imported. Changing
    # that graph underneath a running MLX model is unsafe; restart once instead.
    if restart_needed(component):
        raise RuntimeError(t("runtime.restart"))
    activate(component)


def restart_needed(component: str = "torch") -> bool:
    if component != "torch":
        return False
    return bool(getattr(sys, "frozen", False) and _installed("torch")
                and "transformers" in sys.modules
                and str(path("torch")) not in sys.path)


def status(component: str = "torch") -> str:
    from thundertalk.core.i18n import t
    if restart_needed(component):
        return t("runtime.restart")
    return t("runtime.required").format(size=size_mb(component)) if needed(component) else ""


def _check_cancel(cancel) -> None:
    from thundertalk.core.models import DownloadCancelled
    if cancel is not None and cancel.is_set():
        raise DownloadCancelled()


def _unpack(wheel: Path, target: Path, cancel) -> None:
    with zipfile.ZipFile(wheel) as z:
        for member in z.infolist():
            _check_cancel(cancel)
            parts = PurePosixPath(member.filename)
            if (parts.is_absolute() or ".." in parts.parts or "\\" in member.filename
                    or (member.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError("Unsafe wheel path")
            # Wheel .data directories use installation schemes (SymPy ships
            # share/man here). Mirror pip --target without executing scripts.
            rel = parts
            if parts.parts and parts.parts[0].endswith(".data"):
                if len(parts.parts) < 3 and member.is_dir():
                    continue
                if len(parts.parts) < 3 or parts.parts[1] not in ("purelib", "platlib", "data", "headers"):
                    raise ValueError("Unsupported wheel installation scheme")
                rel = PurePosixPath(*parts.parts[2:])
                if parts.parts[1] == "headers":
                    rel = PurePosixPath("include") / rel
            dest = target.joinpath(*rel.parts)
            if member.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, dest.open("wb") as dst:
                while chunk := src.read(1024 * 1024):
                    _check_cancel(cancel)
                    dst.write(chunk)


def tree_sha256(files: dict[str, bytes]) -> str:
    """Hash of a file tree: sorted ``path NUL sha256(content)`` lines."""
    lines = sorted(f"{name}\0{hashlib.sha256(data).hexdigest()}\n" for name, data in files.items())
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def _unpack_source(archive: Path, src: dict, target: Path, cancel) -> str:
    """Unpack ``include`` from a pinned source archive; return its tree hash."""
    strip, include = src["strip"], tuple(src["include"])
    files: dict[str, bytes] = {}
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            _check_cancel(cancel)
            if member.is_dir() or not member.filename.startswith(strip):
                continue
            rel = member.filename[len(strip):]
            if not any(rel == inc or (inc.endswith("/") and rel.startswith(inc)) for inc in include):
                continue
            parts = PurePosixPath(rel)
            if (parts.is_absolute() or ".." in parts.parts or "\\" in rel
                    or (member.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError("Unsafe source path")
            data = z.read(member)
            files[rel] = data
            dest = target.joinpath(*parts.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    return tree_sha256(files)


def install(progress=None, cancel=None, component: str = "torch") -> None:
    """Resume wheels, verify lockfile SHA-256, then publish atomically.

    Missing requirements of ``component`` are installed first. Interrupted
    downloads are retained. Incomplete extraction is never visible on
    sys.path. flock serializes installations across multiple app processes.
    Activation happens at next launch if Transformers is already imported.
    """
    from thundertalk.core.i18n import t
    if not getattr(sys, "frozen", False) or installed(component):
        return
    if sys.version_info[:2] != (3, 12) or platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError(t("runtime.unsupported"))
    import fcntl
    import time
    base = root()
    base.mkdir(parents=True, exist_ok=True)
    with (base / ".install.lock").open("a") as lock:
        while True:
            _check_cancel(cancel)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.1)
        parts = [c for c in closure(component) if not _installed(c)]
        if not parts:
            return
        total = sum(w["size"] for c in parts for w in _entries(_manifest(c)))
        done = 0
        for part in parts:
            done = _install_one(part, progress, cancel, done, total)
        if component == "torch" and "transformers" not in sys.modules:
            activate()
        if progress:
            progress(100, t("runtime.restart") if restart_needed(component) else t("runtime.ready"))


def _install_one(component: str, progress, cancel, done: int, total: int) -> int:
    from thundertalk.core import models
    from thundertalk.core.i18n import t
    manifest = _manifest(component)
    base = root()
    cache = base / ".downloads" / manifest["id"]
    cache.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".install-", dir=base))
    try:
        for w in manifest["wheels"]:
            _check_cancel(cancel)
            wheel = cache / w["url"].rsplit("/", 1)[-1]
            lo, hi = int(done * 90 / total), int((done + w["size"]) * 90 / total)
            if wheel.exists() and wheel.stat().st_size > w["size"]:
                wheel.unlink()
            if not wheel.exists() or wheel.stat().st_size != w["size"]:
                models._curl_download(w["url"], wheel, progress, cancel, lo, hi,
                                      resume=True, total_bytes=w["size"], sha256=w["sha256"])
            if progress:
                progress(hi, t("runtime.verifying").format(name=w["name"]))
            digest = hashlib.sha256()
            with wheel.open("rb") as f:
                while chunk := f.read(1024 * 1024):
                    _check_cancel(cancel)
                    digest.update(chunk)
            if digest.hexdigest() != w["sha256"]:
                wheel.unlink(missing_ok=True)
                raise ValueError(t("runtime.integrity"))
            _unpack(wheel, stage, cancel)
            done += w["size"]
        for src in manifest.get("sources", ()):
            _check_cancel(cancel)
            archive = cache / f"{src['name']}.zip"
            lo, hi = int(done * 90 / total), int((done + src["size"]) * 90 / total)
            if not archive.exists():
                # No resume or size check: codeload streams without a fixed length.
                models._curl_download(src["url"], archive, progress, cancel, lo, hi, resume=False)
            if progress:
                progress(hi, t("runtime.verifying").format(name=src["name"]))
            try:
                if _unpack_source(archive, src, stage, cancel) != src["tree_sha256"]:
                    raise ValueError(t("runtime.integrity"))
            except Exception:
                archive.unlink(missing_ok=True)
                raise
            done += src["size"]
        _check_cancel(cancel)
        (stage / "complete.json").write_text(json.dumps(manifest, sort_keys=True))
        target = path(component)
        if target.exists():
            shutil.rmtree(target)
        stage.rename(target)
        shutil.rmtree(cache)
        return done
    finally:
        shutil.rmtree(stage, ignore_errors=True)
