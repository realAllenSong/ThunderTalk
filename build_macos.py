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

LOCAL_IDENTITY = "ThunderTalk Local Signing"
APP_ID = "com.thundertalk.app"
APP_PATH = "dist/ThunderTalk.app"
ENTITLEMENTS = "entitlements.plist"
NOTARY_PROFILE = os.environ.get("NOTARY_PROFILE", "ThunderTalk-notary")
_MACHO = {b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"}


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
                for r in pool.map(lambda p: subprocess.run([*base, str(p)], capture_output=True, text=True), files):
                    if r.returncode:
                        raise RuntimeError(r.stderr)
            for bundle in (p for p in nested if p.is_dir()):
                subprocess.run([*base, str(bundle)], check=True, capture_output=True)
            # Apple's default designated requirement is team based, so macOS
            # permissions survive a renewed Developer ID certificate.
            subprocess.run([*base, "--entitlements", ENTITLEMENTS, "--identifier", APP_ID, app_path],
                           check=True)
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


def lay_out_dmg(app_path: str, out: str, volume: str, kind: str) -> str:
    """An unsigned disk image with our background: "full" (drag to Applications) or "installer"."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="thundertalk-dmg-") as art:
        subprocess.run([sys.executable, "tools/dmg_background.py", art], check=True)
        if os.path.exists(out):
            os.remove(out)
        subprocess.run([_uv(), "tool", "run", "--from", DMGBUILD, "dmgbuild", "-s", "installer/dmg_settings.py",
                        "-D", f"app={os.path.abspath(app_path)}", "-D", f"background={art}/dmg-{kind}.png",
                        "-D", f"link={int(kind == 'full')}", volume, out], check=True)
    return out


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
    """The complete download: the notarized app beside a shortcut to Applications, with an
    arrow between them. Works offline. The zip stays for the installer, the in-app updater
    and Homebrew."""
    version = version or _version()
    identity = _developer_id()
    out = lay_out_dmg(app_path, f"dist/ThunderTalk-v{version}-macOS.dmg", f"ThunderTalk {version}", "full")
    return _seal_dmg(out, identity)


def build_installer_app(folder: str = "dist/installer") -> str:
    """Compile installer/Installer.swift into "Install ThunderTalk.app" (unsigned). Universal and
    back to macOS 12, so a Mac that cannot run ThunderTalk is told so in words."""
    import plistlib
    import shutil
    version = _version()
    app = Path(folder) / "Install ThunderTalk.app"
    shutil.rmtree(folder, ignore_errors=True)
    (app / "Contents/MacOS").mkdir(parents=True)
    res = app / "Contents/Resources"
    exe = app / "Contents/MacOS/Installer"
    slices = []
    for arch in ("arm64", "x86_64"):
        slices.append(f"{folder}/{arch}")
        subprocess.run(["xcrun", "swiftc", "-O", "-parse-as-library", "-target", f"{arch}-apple-macos12.0",
                        "installer/Installer.swift", "-o", slices[-1]], check=True)
    subprocess.run(["lipo", "-create", *slices, "-output", str(exe)], check=True)
    for s in slices:
        os.remove(s)
    subprocess.run(["strip", "-x", str(exe)], check=True)
    for lang, name in (("en", "Install ThunderTalk"), ("zh-Hans", "安装 ThunderTalk"), ("zh-Hant", "安裝 ThunderTalk")):
        (res / f"{lang}.lproj").mkdir(parents=True)
        (res / f"{lang}.lproj/InfoPlist.strings").write_text(
            f'"CFBundleDisplayName" = "{name}";\n"CFBundleName" = "{name}";\n', encoding="utf-8")
    shutil.copy("assets/icon.icns", res / "icon.icns")
    with open(app / "Contents/Info.plist", "wb") as f:
        plistlib.dump({
            "CFBundleIdentifier": INSTALLER_ID, "CFBundleName": "Install ThunderTalk",
            "CFBundleDisplayName": "Install ThunderTalk", "LSHasLocalizedDisplayName": True,
            "CFBundleExecutable": "Installer", "CFBundlePackageType": "APPL", "CFBundleIconFile": "icon",
            "CFBundleDevelopmentRegion": "en", "CFBundleShortVersionString": version, "CFBundleVersion": version,
            "LSMinimumSystemVersion": "12.0", "NSHighResolutionCapable": True,
            "NSHumanReadableCopyright": "© 2024–2026 Zhiyuan Song · AGPL-3.0",
        }, f)
    return str(app)


INSTALLER_ID = "com.thundertalk.installer"


def make_installer() -> str:
    """The small website download: a disk image with one icon, whose app fetches the rest."""
    identity = _developer_id()
    app = build_installer_app()
    subprocess.run(["codesign", "--force", "--sign", identity, "--options", "runtime", "--timestamp", app], check=True)
    notarize(app)
    return _seal_dmg(lay_out_dmg(app, "dist/ThunderTalk-Installer.dmg", "Install ThunderTalk", "installer"), identity)


def main() -> None:
    subprocess.run([sys.executable, "-m", "PyInstaller", "ThunderTalk.spec", "--noconfirm", "--clean"], check=True)
    identity = sign_app()
    if os.environ.get("NOTARIZE") == "1":
        if not identity.startswith("Developer ID Application:"):
            raise RuntimeError("Notarization needs a Developer ID Application identity")
        notarize()
    print(f"Build complete: {APP_PATH}")


if __name__ == "__main__":
    main()
