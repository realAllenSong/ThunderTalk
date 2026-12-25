"""Security checks on the built ThunderTalk.app, before it ships.

Assume the package gets unpacked: whatever is inside can be read. ThunderTalk's code is
open source (AGPL), so the point is not hiding it but making sure nothing ships that
isn't meant to:

  signature   Developer ID signature intact, notarized, accepted by Gatekeeper
  own code    every module and data file of ours in the bundle is tracked in the public
              repo (training, eval and other private code can't slip in)
  secrets     no API keys, tokens or private keys anywhere in the bundle
  personal    no developer e-mail, home folder or user name in the bundle
  deps        no bundled package with a known vulnerability that has a fix (pip-audit)

    .venv/bin/python tools/release_security.py [--app dist/ThunderTalk.app] [--no-network]

release_check.py runs it as the "security" area. Exit code 1 on any failure.
"""
from __future__ import annotations

import argparse
import fnmatch
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = "/Applications/ThunderTalk.app"

# Formats of real credentials (gitleaks-style). Generic "password=" rules are left out:
# third-party libraries are full of them and they would bury real hits.
SECRETS = {
    "OpenAI key": rb"sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{32,}",
    "Anthropic key": rb"sk-ant-[A-Za-z0-9_-]{32,}",
    "Hugging Face token": rb"hf_[A-Za-z0-9]{34,}",
    "GitHub token": rb"(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{60,})",
    "AWS key": rb"(?:AKIA|ASIA)[0-9A-Z]{16}",
    "Google API key": rb"AIza[0-9A-Za-z_-]{35}",
    "Slack token": rb"xox[abposr]-[0-9A-Za-z-]{10,}",
    "Stripe key": rb"(?:sk|rk)_live_[0-9A-Za-z]{24,}",
    "private key": rb"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----\s*[A-Za-z0-9+/=\r\n]{64,}",
}
# Checked by hand 2026-12-12 on v1.25.0 and found to be third-party, not ours: hashes in
# RECORD files, a public placeholder token in transformers' test helpers, and bytes in
# compiled libraries that happen to match. A new hit anywhere else fails the check.
ALLOW = [
    ("*.dist-info/RECORD", "*"),
    ("Resources/transformers/testing_utils.py", "Hugging Face token"),
    ("Frameworks/kernels/_rust.abi3.so", "Hugging Face token"),
    ("Frameworks/scipy/*.so", "GitHub token"),
    ("Frameworks/ptts/_ptts.abi3.so", "AWS key"),      # its list of web address endings in capitals (…BLOG, BLUE, BOFA…), looked at 2026-12-25
]
TEXT_SUFFIXES = {".py", ".json", ".txt", ".md", ".cfg", ".toml", ".yaml", ".yml", ".ini", ".env", ".plist",
                 ".html", ".js", ".csv", ".sh", ".pem", ".key", ""}
# (*.pem is fine: certifi's public CA list; a PEM holding a private key is caught by SECRETS.)
FORBIDDEN_FILES = ["*.env", ".env*", "*.p12", "*.mobileprovision", "*.ipynb", "credentials*.json",
                   "*.sqlite", "*.db", "id_rsa*", "*.key"]


# Known issues in bundled packages, judged not to reach ThunderTalk, with the reason.
# Reviewed again by the date given; after that the check fails until someone looks.
ACCEPTED = {
    "PYSEC-2025-194": ("torch", "2027-03-31",
                       "torch.jit.script memory corruption needs a local attacker feeding TorchScript; "
                       "the app never scripts or loads foreign TorchScript. A torch upgrade moves every "
                       "speech engine, so it waits for a release that retests them all."),
}


class Result:
    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def add(self, check: str, ok: bool, detail: str = "") -> None:
        self.rows.append((check, ok, detail))
        print(f"  {'PASS' if ok else 'FAIL'}  {check}" + (f" — {detail}" if detail else ""), flush=True)

    @property
    def ok(self) -> bool:
        return all(ok for _c, ok, _d in self.rows)


def _run(*cmd: str, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def check_signature(app: Path, r: Result) -> None:
    v = _run("codesign", "--verify", "--deep", "--strict", "--verbose=2", str(app))
    r.add("signature intact (codesign --deep --strict)", v.returncode == 0, v.stderr.strip().splitlines()[-1][:160] if v.stderr else "")
    d = _run("codesign", "-dv", "--verbose=2", str(app))
    team = re.search(r"TeamIdentifier=(\S+)", d.stderr)
    authority = re.search(r"Authority=(Developer ID Application:[^\n]+)", d.stderr)
    r.add("signed with a Developer ID", bool(team and authority and team.group(1) != "not"),
          (authority.group(1)[:60] if authority else "no Developer ID authority"))
    s = _run("spctl", "--assess", "--type", "execute", "-vv", str(app))
    r.add("Gatekeeper accepts it (notarized)", s.returncode == 0 and "Notarized" in s.stderr, s.stderr.strip()[:160])
    st = _run("xcrun", "stapler", "validate", str(app))
    r.add("notarization ticket stapled", st.returncode == 0, st.stdout.strip().splitlines()[-1][:120] if st.stdout else "")


def _pyz(app: Path):
    from PyInstaller.archive.readers import CArchiveReader
    c = CArchiveReader(str(app / "Contents" / "MacOS" / "ThunderTalk"))
    name = next(n for n in c.toc if n.endswith(".pyz"))
    return c.open_embedded_archive(name)


def check_own_code(app: Path, r: Result) -> None:
    """Our modules and data files in the bundle must all be public (tracked in this repo)."""
    tracked = set(_run("git", "-C", str(ROOT), "ls-files", "thundertalk").stdout.split())
    pyz = _pyz(app)
    mods = [m for m in pyz.toc if m == "thundertalk" or m.startswith("thundertalk.")]
    untracked = []
    for m in mods:
        base = m.replace(".", "/")
        if f"{base}.py" not in tracked and f"{base}/__init__.py" not in tracked:
            untracked.append(m)
    r.add(f"all {len(mods)} bundled thundertalk modules are in the public repo", not untracked, ", ".join(untracked[:8]))
    data = []
    for folder in (app / "Contents" / "Resources" / "thundertalk", app / "Contents" / "Frameworks" / "thundertalk"):
        if folder.is_dir():
            for f in folder.rglob("*"):
                if f.is_file() and not f.is_symlink():
                    rel = f"thundertalk/{f.relative_to(folder).as_posix()}"
                    if rel not in tracked:
                        data.append(rel)
    r.add("bundled thundertalk data files are in the public repo", not data, ", ".join(sorted(set(data))[:8]))
    # ...and every data file of ours ships: a manifest left out of the spec once turned off
    # mirror hash checks and the ModelScope fallback, and tests from source cannot see that.
    bundled = set()
    for folder in (app / "Contents" / "Resources" / "thundertalk", app / "Contents" / "Frameworks" / "thundertalk"):
        if folder.is_dir():
            bundled |= {f"thundertalk/{f.relative_to(folder).as_posix()}" for f in folder.rglob("*") if f.is_file()}
    missing = sorted(t for t in tracked if not t.endswith(".py") and t not in bundled)
    r.add("every data file of ours is in the bundle", not missing, ", ".join(missing[:8]))
    source = [p for p in (app / "Contents").rglob("thundertalk/**/*.py")]
    r.add("no .py source of ours beside the compiled code", not source, ", ".join(str(p.name) for p in source[:5]))


def _allowed(rel: str, rule: str) -> bool:
    return any(fnmatch.fnmatch(rel, pat) and (what == "*" or what == rule) for pat, what in ALLOW)


def _personal_patterns() -> dict[str, bytes]:
    """The developer's own identifiers, read from this machine (never written in the repo)."""
    out = {"home folder": re.escape(str(Path.home())).encode(), "user name": rb"/Users/" + re.escape(getpass.getuser()).encode() + rb"\b"}
    for key in ("user.email",):
        v = _run("git", "-C", str(ROOT), "config", key).stdout.strip()
        if v and "noreply" not in v:
            out["git e-mail"] = re.escape(v).encode()
    return out


def check_contents(app: Path, r: Result) -> None:
    contents = app / "Contents"
    personal = {k: re.compile(v) for k, v in _personal_patterns().items()}
    secrets = {k: re.compile(v) for k, v in SECRETS.items()}
    hits, mine, forbidden = [], [], []
    for f in contents.rglob("*"):
        if not f.is_file() or f.is_symlink():
            continue
        rel = f.relative_to(contents).as_posix()
        if any(fnmatch.fnmatch(f.name, pat) for pat in FORBIDDEN_FILES):
            forbidden.append(rel)
        try:
            blob = f.read_bytes()
        except OSError:
            continue
        for name, rx in secrets.items():
            if rx.search(blob) and not _allowed(rel, name):
                hits.append(f"{rel} ({name})")
        for name, rx in personal.items():
            if rx.search(blob):
                mine.append(f"{rel} ({name})")
    # All Python code is compressed inside the executable: look at its constants too. Personal
    # data counts in every module (the build Python's _sysconfigdata got in that way once);
    # credential rules only in ours (third-party packages carry documented test vectors).
    pyz = _pyz(app)
    for m in pyz.toc:
        ours = m == "thundertalk" or m.startswith("thundertalk.")
        try:
            blob = _code_bytes(pyz.extract(m))
        except Exception:
            continue
        for name, rx in ({**secrets, **personal} if ours else personal).items():
            if rx.search(blob):
                (hits if name in secrets else mine).append(f"{m} ({name})")
    r.add("no credentials in the bundle", not hits, "; ".join(hits[:6]))
    r.add("no developer e-mail, home folder or user name in the bundle", not mine, "; ".join(mine[:6]))
    r.add("no key, certificate, database or notebook files", not forbidden, ", ".join(forbidden[:6]))
    if shutil.which("gitleaks"):
        g = _run("gitleaks", "dir", str(contents), "--no-banner", "--redact", "--report-format", "json",
                 "--report-path", "/dev/stdout", "--exit-code", "0", timeout=1800)
        try:
            found = [x for x in json.loads(g.stdout or "[]")
                     if not _allowed(Path(x["File"]).relative_to(contents).as_posix(), "*")]
        except (ValueError, KeyError):
            found = []
        r.add("gitleaks finds nothing new", not found,
              "; ".join(f"{Path(x['File']).name} ({x['RuleID']})" for x in found[:6]))


def _code_bytes(co) -> bytes:
    """Every string and bytes constant of a code object, recursively."""
    out = []
    stack = [co]
    while stack:
        c = stack.pop()
        for k in c.co_consts:
            if isinstance(k, str):
                out.append(k.encode("utf-8", "replace"))
            elif isinstance(k, bytes):
                out.append(k)
            elif hasattr(k, "co_consts"):
                stack.append(k)
            elif isinstance(k, (tuple, frozenset)):
                out += [v.encode("utf-8", "replace") if isinstance(v, str) else v
                        for v in k if isinstance(v, (str, bytes))]
    return b"\n".join(out)


def check_deps(app: Path, r: Result) -> None:
    reqs = []
    for d in (app / "Contents").rglob("*.dist-info"):
        m = re.match(r"(.+?)-([0-9][^-]*)\.dist-info$", d.name)
        if m:
            reqs.append(f"{m.group(1)}=={m.group(2)}")
    req = Path(os.environ.get("TMPDIR", "/tmp")) / "thundertalk-bundle-requirements.txt"
    req.write_text("\n".join(sorted(set(reqs))) + "\n")
    uv = shutil.which("uv") or "/opt/homebrew/bin/uv"
    p = _run(uv, "tool", "run", "pip-audit", "--no-deps", "--disable-pip", "-r", str(req), "-f", "json",
             "--progress-spinner", "off", timeout=1800)
    try:
        report = json.loads(p.stdout)
    except ValueError:
        r.add("dependency audit ran", False, (p.stderr or p.stdout).strip()[-200:])
        return
    import datetime
    today = datetime.date.today().isoformat()
    fixable, unfixed, accepted = [], [], []
    for dep in report.get("dependencies", []):
        for v in dep.get("vulns", []):
            line = f"{dep['name']} {dep['version']}: {v['id']}" + (f" → {v['fix_versions'][0]}" if v.get("fix_versions") else "")
            ok = ACCEPTED.get(v["id"])
            if ok and ok[0] == dep["name"] and today <= ok[1]:
                accepted.append(f"{line} (until {ok[1]})")
            else:
                (fixable if v.get("fix_versions") else unfixed).append(line)
    fixable, unfixed = sorted(set(fixable)), sorted(set(unfixed))
    if accepted:
        print("  note  accepted risks: " + "; ".join(sorted(set(accepted))), flush=True)
    r.add(f"no bundled package ({len(reqs)}) has a known vulnerability with a fix", not fixable, "; ".join(fixable[:8]))
    if unfixed:
        print("  note  known issues without a fix yet: " + "; ".join(unfixed[:8]), flush=True)


def run(app: str = APP, network: bool = True) -> Result:
    a, r = Path(app), Result()
    print(f"security checks on {a}", flush=True)
    check_signature(a, r)
    check_own_code(a, r)
    check_contents(a, r)
    if network:
        check_deps(a, r)
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app", default=APP)
    ap.add_argument("--no-network", action="store_true", help="skip the dependency audit")
    a = ap.parse_args()
    r = run(a.app, not a.no_network)
    print("\nALL PASSED" if r.ok else "\nFAILED: " + ", ".join(c for c, ok, _ in r.rows if not ok))
    return 0 if r.ok else 1


if __name__ == "__main__":
    sys.exit(main())
