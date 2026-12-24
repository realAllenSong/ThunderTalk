"""The website's pages: the Chinese home page matches the English one it is written from, and no link inside the
site leads nowhere (the Chinese guides once pointed at a /zh/ that did not exist)."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
DOCS = ROOT / "docs"
SITE = "https://thundertalk.entropinia.com"


def test_the_chinese_home_page_is_current():
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "build_zh_home.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_every_link_inside_the_site_exists():
    broken = []
    for page in [*DOCS.rglob("*.html"), DOCS / "sitemap.xml", DOCS / "llms.txt"]:
        text = page.read_text(encoding="utf-8")
        links = re.findall(re.escape(SITE) + r'(/[^\s"<>)?#]*)', text)
        if page.suffix == ".html":
            links += re.findall(r'(?:href|src|poster)="((?!https?:|mailto:|data:|#)[^"?#]+)', text)
        for link in links:
            target = DOCS / link.lstrip("/") if link.startswith("/") else page.parent / link
            if not (target / "index.html" if target.is_dir() or link.endswith("/") else target).exists():
                broken.append(f"{page.relative_to(DOCS)} -> {link}")
    assert not broken, "\n".join(sorted(set(broken)))
