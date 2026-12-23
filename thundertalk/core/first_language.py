"""The language before anyone has chosen one. No Qt here: the command line reads settings too."""
from __future__ import annotations

import os
import plistlib
import sys
from pathlib import Path

SETUP_LANGUAGE = Path.home() / ".thundertalk" / "setup-language"      # written by the small installer


def system_languages() -> list[str]:
    """The Mac's preferred languages, first choice first."""
    if sys.platform == "darwin":
        try:
            with open(Path.home() / "Library/Preferences/.GlobalPreferences.plist", "rb") as f:
                return [str(x) for x in plistlib.load(f).get("AppleLanguages") or []]
        except Exception:      # noqa: BLE001 - unreadable: English
            return []
    return [os.environ.get("LC_ALL") or os.environ.get("LANG") or ""]


def first_language() -> str:
    """What the installer was used in, else the Mac's language, else English."""
    try:
        code = SETUP_LANGUAGE.read_text(encoding="utf-8").strip()
        if code in ("en", "zh"):
            return code
    except (OSError, ValueError):
        pass
    names = system_languages()
    return "zh" if names and names[0].lower().startswith("zh") else "en"
