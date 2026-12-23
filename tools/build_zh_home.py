#!/usr/bin/env python3
"""Write docs/zh/index.html: the home page in Chinese as plain HTML.

    python3 tools/build_zh_home.py          write it
    python3 tools/build_zh_home.py --check  fail if it is not what docs/index.html gives today

The words come from the ZH table in docs/index.html, so that file stays the only one to edit. Without this page,
anything that doesn't run scripts (most search and AI crawlers) sees the home page in English only.
cloudflare/stage.sh runs this before each deploy. Standard library only.
"""
import html
import json
import re
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
SITE = "https://thundertalk.entropinia.com"
KEYED = re.compile(r'(<(\w+)[^>]*\sdata-i18n="([^"]+)"[^>]*>)(.*?)(</\2>)', re.S)
LD = re.compile(r'(<script type="application/ld\+json">\n)(.*?)(\n  </script>)', re.S)
SCRIPT = "\n  <script>\n  (function () {"


def words(page: str, table: str) -> dict:
    """The page script's own `var NAME = { "key": "text", … };`, read entry by entry so nothing is skipped quietly."""
    start = f"var {table} = {{"
    at, found = page.index(start) + len(start), {}
    entry = re.compile(r'(?:\s|//[^\n]*\n|/\*.*?\*/)*"?([\w.]+)"?\s*:\s*("(?:[^"\\\n]|\\.)*")\s*,?', re.S)
    while m := entry.match(page, at):
        found[m[1]], at = json.loads(m[2]), m.end()
    if not page[at:].lstrip().startswith("}"):
        sys.exit(f"cannot read the {table} table in docs/index.html at: {page[at:at + 80].strip()!r}")
    return found


def swap(text: str, old: str, new: str) -> str:
    if old not in text:
        sys.exit("docs/index.html changed; build_zh_home.py no longer finds: " + old)
    return text.replace(old, new)


def plain(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def build(page: str) -> str:
    zh, title, desc = words(page, "ZH"), words(page, "TITLES")["zh"], None
    if m := re.search(r'var DESC = \{.*?\n\s*zh: ("(?:[^"\\\n]|\\.)*")', page, re.S):
        desc = json.loads(m[1])
    else:
        sys.exit("no Chinese description (DESC) in docs/index.html")
    at = page.index(SCRIPT)
    body, script = page[:at], page[at:]
    english = {m[3]: m[4] for m in KEYED.finditer(body)}
    missing = sorted(set(re.findall(r'data-i18n="([^"]+)"', body)) - set(zh))
    if missing:
        sys.exit("no Chinese in docs/index.html for: " + ", ".join(missing))

    # Structured data: the app's description, and the same questions as the English page.
    answers = {plain(english[k]): k for k in english if re.fullmatch(r"faq\.\d+q", k)}

    def data(m):
        d = json.loads(m[2])
        d["inLanguage"] = "zh-CN"
        if d["@type"] == "FAQPage":
            for q in d["mainEntity"]:
                key = answers.get(q["name"]) or sys.exit("FAQ data without a visible question: " + q["name"])
                q["name"], q["acceptedAnswer"]["text"] = plain(zh[key]), plain(zh[key[:-1] + "a"])
        else:
            d["description"] = desc
        return m[1] + json.dumps(d, ensure_ascii=False, indent=2).replace("</", "<\\/") + m[3]
    body = LD.sub(data, body)
    body = KEYED.sub(lambda m: m[1] + zh[m[3]] + m[5], body)

    for old, new in [
        ('<html lang="en">', '<html lang="zh-CN">'),
        (f'<link rel="canonical" href="{SITE}/" />', f'<link rel="canonical" href="{SITE}/zh/" />'),
        (f'property="og:url" content="{SITE}/"', f'property="og:url" content="{SITE}/zh/"'),
        ('property="og:locale" content="en_US"', 'property="og:locale" content="zh_CN"'),
        ('property="og:locale:alternate" content="zh_CN"', 'property="og:locale:alternate" content="en_US"'),
        ('data-lang="en" aria-pressed="true"', 'data-lang="en" aria-pressed="false"'),
        ('data-lang="zh" aria-pressed="false"', 'data-lang="zh" aria-pressed="true"'),
        ('href="guides/"', 'href="/zh/guides/"'),
        ('<a href="/zh/" lang="zh-CN" hreflang="zh-CN">中文</a>', '<a href="/?lang=en" lang="en" hreflang="en">English</a>'),
        ('aria-label="Sections"', 'aria-label="本页内容"'), ('aria-label="Footer"', 'aria-label="页脚"'),
    ]:
        body = swap(body, old, new)
    body = re.sub(r"<title>.*?</title>", lambda m: f"<title>{title}</title>", body, count=1)
    body = re.sub(r'(<meta (?:property="og:title"|name="twitter:title") content=")[^"]*', lambda m: m[1] + html.escape(title), body)
    body = re.sub(r'(<meta (?:name="description"|property="og:description"|name="twitter:description") content=")[^"]*',
                  lambda m: m[1] + html.escape(desc), body)
    body = re.sub(r'((?:src|href|poster)=")assets/', r"\1/assets/", body)

    # Same script, already in Chinese. EN goes to the English page, which remembers the choice.
    script = swap(script, '      b.addEventListener("click", function () { setLang(b.getAttribute("data-lang"), true); });\n',
                  '      b.addEventListener("click", function () {\n'
                  '        if (b.getAttribute("data-lang") === "zh") return;\n'
                  '        try { localStorage.setItem("tt-lang", "en"); } catch (e) {}\n'
                  '        location.href = "/?lang=en";\n'
                  "      });\n")
    script = swap(script, "    setLang(saved, false);", '    setLang("zh", false);')
    page = body + script
    return page.replace("<!DOCTYPE html>\n", "<!DOCTYPE html>\n<!-- Written by tools/build_zh_home.py from docs/index.html. Edit that one. -->\n", 1)


def main() -> int:
    out, text = DOCS / "zh" / "index.html", build((DOCS / "index.html").read_text(encoding="utf-8"))
    current = out.exists() and out.read_text(encoding="utf-8") == text
    if "--check" in sys.argv:
        print("docs/zh/index.html is up to date" if current else "docs/zh/index.html is out of date: run python3 tools/build_zh_home.py")
        return 0 if current else 1
    out.write_text(text, encoding="utf-8")
    print("docs/zh/index.html", "unchanged" if current else "written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
