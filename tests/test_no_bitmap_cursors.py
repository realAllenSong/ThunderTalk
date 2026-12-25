"""Issue #24: Qt draws some cursors from a bitmap on macOS, and that path crashed the app. Use only the system's own."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "thundertalk"
BITMAP = re.compile(r"\b(?:Wait|Busy|SizeVer|SizeHor|SizeBDiag|SizeFDiag|SizeAll|UpArrow|Bitmap)Cursor\b|setOverrideCursor")


def test_no_cursor_is_drawn_from_a_bitmap():
    found = [f"{p.relative_to(ROOT)}:{i}" for p in ROOT.rglob("*.py")
             for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if BITMAP.search(line.split("#")[0])]
    assert not found, found
