#!/usr/bin/env python3
"""Copy the latest GitHub release's macOS installers to ModelScope (China mirror).

Mainland visitors of thundertalk.entropinia.com download from
https://modelscope.cn/models/oulasong/ThunderTalk-Releases, which is served from
ModelScope's CDN inside China. The site reads `latest.json` there and only uses
the mirror when its sha256 entries exist, so a release still uploading falls
back to R2 (dl.entropinia.com) and then GitHub.

Auth: MODELSCOPE_TOKEN (CI) or the ModelScope login already on this Mac.
Usage: python tools/mirror_modelscope.py [--tag vX.Y.Z] [--force]
"""
import argparse, hashlib, json, os, sys, tempfile, urllib.request

REPO_GH = "realAllenSong/ThunderTalk"
REPO_MS = "oulasong/ThunderTalk-Releases"
RESOLVE = f"https://modelscope.cn/models/{REPO_MS}/resolve/master/"
KEEP = 2  # releases kept on the mirror, like R2


def gh(path):
    req = urllib.request.Request(f"https://api.github.com/repos/{REPO_GH}/{path}",
                                 headers={"Accept": "application/vnd.github+json", "User-Agent": "thundertalk-mirror"})
    if os.environ.get("GITHUB_TOKEN"):
        req.add_header("Authorization", "Bearer " + os.environ["GITHUB_TOKEN"])
    return json.load(urllib.request.urlopen(req, timeout=60))


def current_manifest():
    try:
        return json.load(urllib.request.urlopen(RESOLVE + "latest.json", timeout=30))
    except Exception:
        return {}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    rel = gh(f"releases/tags/{a.tag}") if a.tag else gh("releases/latest")
    tag = rel["tag_name"]
    assets = [x for x in rel["assets"] if x["name"].endswith((".dmg", ".zip"))]
    if not assets:
        sys.exit(f"{tag}: no .dmg/.zip assets")
    old = current_manifest()
    if old.get("tag") == tag and not a.force:
        print(f"{tag} already on ModelScope; nothing to do")
        return

    from modelscope.hub.api import HubApi
    api = HubApi()
    if os.environ.get("MODELSCOPE_TOKEN"):
        api.login(os.environ["MODELSCOPE_TOKEN"])

    manifest = {"tag": tag, "source": rel["html_url"], "assets": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for x in assets:
            local = os.path.join(tmp, x["name"])
            print(f"download {x['name']} ({x['size']} bytes)", flush=True)
            urllib.request.urlretrieve(x["browser_download_url"], local)
            digest = sha256(local)
            want = (x.get("digest") or "").removeprefix("sha256:")
            if os.path.getsize(local) != x["size"] or (want and want != digest):
                sys.exit(f"{x['name']}: size or sha256 does not match GitHub; not uploading")
            remote = f"{tag}/{x['name']}"
            print(f"upload {remote}", flush=True)
            api.upload_file(repo_id=REPO_MS, path_or_fileobj=local, path_in_repo=remote,
                            commit_message=f"{tag}: {x['name']}")
            manifest["assets"][x["name"]] = {"url": RESOLVE + remote, "size": x["size"], "sha256": digest}

        # latest.json goes last, so the site only points at files that are fully uploaded.
        mpath = os.path.join(tmp, "latest.json")
        with open(mpath, "w") as f:
            json.dump(manifest, f, indent=2)
        api.upload_file(repo_id=REPO_MS, path_or_fileobj=mpath, path_in_repo="latest.json",
                        commit_message=f"latest.json -> {tag}")

    # Drop releases older than the newest KEEP, to keep the repo small.
    try:
        recent = [r["tag_name"] for r in gh("releases?per_page=20") if not r["draft"] and not r["prerelease"]][:KEEP]
        files = api.get_model_files(REPO_MS, recursive=True)
        stale = sorted({f["Path"].split("/")[0] for f in files
                        if "/" in f["Path"] and f["Path"].split("/")[0].startswith("v")} - set(recent) - {tag})
        for t in stale:
            paths = [f["Path"] for f in files if f["Path"].startswith(t + "/") and f.get("Type") != "tree"]
            if paths:
                api.delete_files(REPO_MS, file_paths=paths, commit_message=f"remove {t}")
            print(f"removed {t}")
    except Exception as e:  # pruning is housekeeping; never fail the mirror for it
        print(f"prune skipped: {e!r}")
    print(f"{tag} mirrored: {RESOLVE}latest.json")


if __name__ == "__main__":
    main()
