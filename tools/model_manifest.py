"""Write thundertalk/core/model_manifest.json: for every Hugging Face repo the app can
download, the commit it uses and each file's size and hash, read from huggingface.co.

The app checks files it fetched through a mirror (hf-mirror.com, ModelScope) against
this list (core/netsource.py), and mirrors are asked for exactly this commit when the
app does not pin one itself. Run before each release:

    .venv/bin/python tools/model_manifest.py         # rewrite the manifest
    .venv/bin/python tools/model_manifest.py --check    # fail if a repo is missing
"""
from __future__ import annotations

import argparse
import fnmatch
import gc
import importlib
import json
import pkgutil
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "thundertalk" / "core" / "model_manifest.json"


def repos() -> dict[str, str | None]:
    """repo_id -> pinned revision (None: whatever main is now)."""
    import thundertalk.core as core
    from thundertalk.core import models
    from thundertalk.core.speech import Download
    for m in pkgutil.walk_packages(core.__path__, "thundertalk.core."):
        if any(s in m.name for s in (".tests", "moss_sfx.", "_mlx_ops")):
            continue
        try:
            importlib.import_module(m.name)
        except Exception:
            pass
    try:
        from thundertalk.core import speech
        for b in speech.BACKEND_ORDER:
            speech.backend(b)
    except Exception:
        pass
    out: dict[str, str | None] = {}
    for info in models.BUILTIN_MODELS:
        if info.download_url.startswith("hf://"):
            r = info.download_url[5:]
            out[r] = models.HF_REVISIONS.get(r)
    for o in gc.get_objects():
        if isinstance(o, Download) and o.kind in ("hf", "hf-dir") and o.source:
            out[o.source] = o.revision or out.get(o.source) or models.HF_REVISIONS.get(o.source)
    from thundertalk.core.moss_sfx.utils.weights import DEFAULT_REPO_ID
    out.setdefault(DEFAULT_REPO_ID, None)
    return out


def entry(repo: str, revision: str | None, allow: tuple[str, ...] = ()) -> dict:
    from huggingface_hub import HfApi
    info = HfApi(endpoint="https://huggingface.co").model_info(repo, revision=revision or "main", files_metadata=True)
    files = {}
    for s in info.siblings:
        meta = {"size": s.size}
        if s.lfs:
            meta["sha256"] = s.lfs.sha256 if hasattr(s.lfs, "sha256") else s.lfs["sha256"]
        elif s.blob_id:
            meta["git"] = s.blob_id
        if len(info.siblings) > 200 and allow and not any(fnmatch.fnmatch(s.rfilename, g) for g in allow):
            continue                            # a catalogue (thousands of voices): only what the app fetches
        files[s.rfilename] = meta
    return {"commit": info.sha, "revision": revision, "files": files}


def allowed(repo: str) -> tuple[str, ...]:
    """The allow list of the speech engine download that fetches ``repo``."""
    from thundertalk.core import speech
    return next((d.allow for b in speech.BACKEND_ORDER for d in speech.backend(b).info.downloads
                 if d.source == repo), ())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--repo", action="append", help="refresh only this repo (repeatable); the others stay as they are")
    a = ap.parse_args()
    want = repos()
    have = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    if a.check:
        missing = sorted(r for r in want if r not in have
                         or (want[r] and want[r] not in (have[r]["commit"], have[r].get("revision"))))
        print("missing or stale:", missing or "none")
        sys.exit(1 if missing else 0)
    out = {r: have[r] for r in want if r in have} if a.repo else {}
    for r, rev in sorted(want.items()):
        if a.repo and r not in a.repo:
            continue
        out[r] = entry(r, rev, allowed(r))
        print(f"{r}@{out[r]['commit'][:10]}  {len(out[r]['files'])} files", flush=True)
    OUT.write_text(json.dumps(out, indent=0, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(out)} repos → {OUT}")


if __name__ == "__main__":
    main()
