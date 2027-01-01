"""Build and sign ThunderTalk.app.

Signing identity, in order: SIGN_IDENTITY (use '-' to force ad-hoc), a
"Developer ID Application" certificate in the keychain, ThunderTalk Local
Signing (tools/make_signing_identity.sh), else ad-hoc.

Developer ID builds sign every nested binary with the hardened runtime and a
secure timestamp, and keep Apple's team-based designated requirement so
macOS permissions survive certificate renewals. NOTARIZE=1 submits the app
with the notarytool keychain profile NOTARY_PROFILE (default
"ThunderTalk-notary") and staples the ticket.
The self-signed local identity pins its leaf certificate instead
(SIGN_REQUIREMENT overrides that requirement).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import re
from pathlib import Path
import subprocess
import sys
import time

from tools.patch_portaudio import patch_app

LOCAL_IDENTITY = "ThunderTalk Local Signing"
APP_ID = "com.thundertalk.app"
APP_PATH = "dist/ThunderTalk.app"
ENTITLEMENTS = "entitlements.plist"
NOTARY_PROFILE = os.environ.get("NOTARY_PROFILE", "ThunderTalk-notary")
_MACHO = {b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"}


def acestep_data(root: Path = Path("third_party/acestep")) -> list[tuple[str, str]]:
    """Vendor the runtime and its licence. Test imports leave bytecode with absolute paths."""
    files = []
    for src in sorted(root.rglob("*")):
        relative = src.relative_to(root)
        if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
            continue
        if (src.suffix == ".py" or relative == Path("LICENSE")) and src.is_file() and not src.is_symlink():
            files.append((str(src), str(Path("third_party/acestep") / relative.parent)))
    return files


def signing_identities() -> dict[str, str]:
    keychain = Path.home() / "Library/Keychains/ThunderTalkLocalSigning.keychain-db"
    password_file = Path.home() / ".thundertalk/signing/keychain-password"
    if keychain.is_file() and password_file.is_file():
        # Unlock only our dedicated keychain, never the user's login keychain.
        subprocess.run(["security", "unlock-keychain", "-p", password_file.read_text().strip(),
                        str(keychain)], check=True, capture_output=True)
    result = subprocess.run(["security", "find-identity", "-p", "codesigning"],
                            capture_output=True, text=True, check=True)
    return {name: digest for digest, name in re.findall(r'\b([A-Fa-f0-9]{40}) "([^"]+)"', result.stdout)}


def _choose_identity(identities: dict[str, str]) -> str:
    if os.environ.get("SIGN_IDENTITY"):
        return os.environ["SIGN_IDENTITY"]
    developer = sorted(n for n in identities if n.startswith("Developer ID Application:"))
    if developer:
        return developer[0]
    return LOCAL_IDENTITY if LOCAL_IDENTITY in identities else "-"


def _nested_code(app_path: str) -> list[Path]:
    """Every Mach-O file and bundle inside the app, deepest first."""
    contents = Path(app_path) / "Contents"
    main_exe = contents / "MacOS" / "ThunderTalk"
    files = []
    for p in contents.rglob("*"):
        if p.is_symlink() or not p.is_file() or p == main_exe:
            continue
        try:
            with open(p, "rb") as f:
                if f.read(4) in _MACHO:
                    files.append(p)
        except OSError:
            pass
    bundles = [p for p in contents.rglob("*") if not p.is_symlink() and p.is_dir()
               and p.suffix in (".framework", ".app", ".bundle", ".appex", ".xpc")]
    return sorted(files, key=lambda p: -len(p.parts)) + sorted(bundles, key=lambda p: -len(p.parts))


def _codesign(args: list[str], tries: int = 5) -> None:
    """Run codesign, again when Apple's timestamp server did not answer: one miss in hundreds of files is common."""
    for n in range(1, tries + 1):
        r = subprocess.run(args, capture_output=True, text=True)
        if not r.returncode:
            return
        if "timestamp" not in (r.stderr or "").lower() or n == tries:
            raise RuntimeError(r.stderr)
        time.sleep(3 * n)


def sign_app(app_path: str = APP_PATH) -> str:
    identities = signing_identities()
    identity = _choose_identity(identities)
    print(f"Signing {app_path} (identity: {identity})")
    if identity == "-":
        subprocess.run(["codesign", "--force", "--deep", "--sign", "-", app_path], check=True)
        print("Ad-hoc fallback: permission grants may need resetting after updates.")
    else:
        digest = identities.get(identity)
        if digest is None:
            digest = next((h for h in identities.values() if h.lower() == identity.lower()), None)
        if digest is None:
            raise RuntimeError(f"Signing identity is unavailable: {identity}")
        apple = identity.startswith("Developer ID Application:")
        if apple:
            # Inside-out: each nested binary, then bundles, then the app.
            # Notarization requires the hardened runtime and a secure
            # timestamp on every Mach-O file, which --deep can miss.
            base = ["codesign", "--force", "--sign", identity, "--options", "runtime", "--timestamp"]
            nested = _nested_code(app_path)
            files = [p for p in nested if p.is_file()]
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(lambda p: _codesign([*base, str(p)]), files))
            for bundle in (p for p in nested if p.is_dir()):
                _codesign([*base, str(bundle)])
            # Apple's default designated requirement is team based, so macOS
            # permissions survive a renewed Developer ID certificate.
            _codesign([*base, "--entitlements", ENTITLEMENTS, "--identifier", APP_ID, app_path])
        else:
            requirement = os.environ.get("SIGN_REQUIREMENT") or (
                f'designated => identifier "{APP_ID}" and certificate leaf = H"{digest}"')
            # Nested code retains its own identifier/requirement. Only the outer
            # app is pinned to APP_ID and our stable leaf certificate.
            common = ["codesign", "--force", "--sign", identity, "--options", "runtime",
                      "--entitlements", ENTITLEMENTS]
            subprocess.run([*common, "--deep", app_path], check=True)
            subprocess.run([*common, "--identifier", APP_ID, "--requirements", "=" + requirement, app_path],
                           check=True)
    subprocess.run(["codesign", "--verify", "--deep", "--strict", app_path], check=True)
    subprocess.run(["codesign", "-dr", "-", app_path], check=True)
    return identity


def notarize(app_path: str = APP_PATH) -> None:
    zip_path = "dist/ThunderTalk-notarize.zip"
    subprocess.run(["ditto", "-c", "-k", "--keepParent", app_path, zip_path], check=True)
    try:
        subprocess.run(["xcrun", "notarytool", "submit", zip_path, "--keychain-profile", NOTARY_PROFILE,
                        "--wait"], check=True)
    finally:
        os.remove(zip_path)
    subprocess.run(["xcrun", "stapler", "staple", app_path], check=True)
    # Gatekeeper can lag a few seconds behind a freshly stapled ticket.
    for attempt in range(6):
        if subprocess.run(["spctl", "--assess", "--type", "execute", "-vv", app_path]).returncode == 0:
            return
        time.sleep(10)
    raise RuntimeError("Gatekeeper did not accept the notarized app")


DMGBUILD = "dmgbuild==1.6.5"       # lays the window out without opening Finder


def _uv() -> str:
    import shutil
    for uv in ("/opt/homebrew/bin/uv", shutil.which("uv")):
        if uv and os.path.exists(uv):
            return uv
    raise RuntimeError("uv is needed to build the disk images (brew install uv)")


def _version() -> str:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import thundertalk
    return thundertalk.__version__


def _developer_id() -> str:
    identity = _choose_identity(signing_identities())
    if not identity.startswith("Developer ID Application:"):
        raise RuntimeError("The website downloads must be signed with a Developer ID Application identity")
    return identity


def lay_out_dmg(app_path: str, out: str, volume: str) -> str:
    """An unsigned disk image with our background and one icon: the app.

    Laid out under a one-time volume name and renamed at the end: once an app has run from
    /Volumes/<volume>, macOS (App Management) refuses to write an app to that path again."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="thundertalk-dmg-") as work:
        subprocess.run([sys.executable, "tools/dmg_background.py", work], check=True)
        draft, once = f"{work}/draft.dmg", f"ThunderTalk {os.urandom(4).hex()}"
        subprocess.run([_uv(), "tool", "run", "--from", DMGBUILD, "dmgbuild", "-s", "tools/dmg_settings.py",
                        "-D", f"app={os.path.abspath(app_path)}", "-D", f"background={work}/dmg.png", once, draft], check=True)
        # By device, never by name: an older image of the same version may be open on this Mac.
        said = subprocess.run(["hdiutil", "attach", "-nobrowse", "-readwrite", draft], check=True, capture_output=True, text=True)
        disk = next(line.split()[0] for line in said.stdout.splitlines() if "/Volumes/" in line)
        try:
            subprocess.run(["diskutil", "rename", disk, volume], check=True, capture_output=True)
        finally:
            subprocess.run(["hdiutil", "detach", "-quiet", disk], check=True)
        if os.path.exists(out):
            os.remove(out)
        # LZFSE: 7% smaller than zlib, and the first open takes 7.4 s instead of 10.9
        subprocess.run(["hdiutil", "convert", draft, "-quiet", "-format", "ULFO", "-o", out], check=True)
    _check_dmg(app_path, out)
    return out


def _check_dmg(app_path: str, out: str) -> None:
    """The image must hold the very app we built: dmgbuild ignores a failed copy, and Apple
    notarizes an empty image without a word (2026-12-23)."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="thundertalk-check-") as mount:
        subprocess.run(["hdiutil", "attach", "-quiet", "-nobrowse", "-readonly", "-mountpoint", mount, out], check=True)
        try:
            inside = Path(mount) / Path(app_path).name
            if not inside.is_dir():
                raise RuntimeError(f"{out} is incomplete: {sorted(os.listdir(mount))}")
            subprocess.run(["diff", "-rq", "--no-dereference", app_path, str(inside)], check=True)
        finally:
            subprocess.run(["hdiutil", "detach", "-quiet", mount], check=True)


def _seal_dmg(out: str, identity: str) -> str:
    subprocess.run(["codesign", "--force", "--sign", identity, "--timestamp", out], check=True)
    subprocess.run(["xcrun", "notarytool", "submit", out, "--keychain-profile", NOTARY_PROFILE, "--wait"], check=True)
    subprocess.run(["xcrun", "stapler", "staple", out], check=True)
    for attempt in range(6):
        if subprocess.run(["spctl", "--assess", "--type", "open", "--context", "context:primary-signature",
                           "-vv", out]).returncode == 0:
            return out
        time.sleep(10)
    raise RuntimeError("Gatekeeper did not accept the disk image")


def make_dmg(app_path: str = APP_PATH, version: str = "") -> str:
    """The website download, complete: nothing is fetched later. A double-click there
    installs it and opens it (mover/Mover.swift). The zip stays for the in-app updater and Homebrew."""
    version = version or _version()
    identity = _developer_id()
    out = lay_out_dmg(app_path, f"dist/ThunderTalk-v{version}-macOS.dmg", f"ThunderTalk {version}")
    return _seal_dmg(out, identity)


def add_mover(app_path: str = APP_PATH) -> None:
    """Compile mover/Mover.swift into the app: the window that moves it out of the disk image."""
    out = Path(app_path) / "Contents/MacOS/Mover"
    subprocess.run(["xcrun", "swiftc", "-O", "-parse-as-library", "-target", "arm64-apple-macos15.0",
                    "mover/Mover.swift", "-o", str(out)], check=True)
    subprocess.run(["strip", "-x", str(out)], check=True)


def main() -> None:
    subprocess.run([sys.executable, "-m", "PyInstaller", "ThunderTalk.spec", "--noconfirm", "--clean"], check=True)
    add_mover()
    patch_app(Path(APP_PATH))
    identity = sign_app()
    if os.environ.get("NOTARIZE") == "1":
        if not identity.startswith("Developer ID Application:"):
            raise RuntimeError("Notarization needs a Developer ID Application identity")
        notarize()
    print(f"Build complete: {APP_PATH}")


if __name__ == "__main__":
    main()
