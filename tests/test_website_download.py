"""The website's Download buttons fetch the app itself, in the version this tree is: the disk
image, which people drag into Applications. The zip beside it in each release is for the in-app
updater and Homebrew, which look for that name."""
import re
from pathlib import Path

import thundertalk

PAGE = (Path(__file__).parent.parent / "docs" / "index.html").read_text(encoding="utf-8")


def test_download_buttons_point_at_this_versions_disk_image():
    v = thundertalk.__version__
    want = f"https://github.com/realAllenSong/ThunderTalk/releases/download/v{v}/ThunderTalk-v{v}-macOS.dmg"
    links = re.findall(r'href="(https://github\.com/realAllenSong/ThunderTalk/releases/[^"]*)"[^>]*class="btn|class="btn[^"]*" href="(https://github\.com/realAllenSong/ThunderTalk/releases/[^"]*)"', PAGE)
    buttons = [a or b for a, b in links]
    assert len(buttons) == 3 and set(buttons) == {want}      # nav, hero, closing call: none sends people to a list of releases
    assert f'"downloadUrl": "{want}"' in PAGE and f'"softwareVersion": "{v}"' in PAGE
    assert want.endswith("-macOS.dmg")
    assert ".zip" not in PAGE.split("<body")[1].split("md.runtime")[0]           # no button left on the zip


def test_the_updater_never_mistakes_the_disk_image_for_its_zip(monkeypatch):
    import io
    import json

    from thundertalk.core import updater
    release = {"tag_name": "v99.0.0", "html_url": "", "body": "", "assets": [
        {"name": "ThunderTalk-v99.0.0-macOS.dmg", "browser_download_url": "https://x/dmg"},   # listed first
        {"name": "ThunderTalk-v99.0.0-macOS.zip", "browser_download_url": "https://x/zip"}]}

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(updater.urllib.request, "urlopen",
                        lambda *a, **k: Resp(json.dumps(release).encode()))
    assert updater.check_for_update("1.0.0").zip_url == "https://x/zip"


def test_stale_mirror_cannot_downgrade_the_download():
    import json
    import shutil
    import subprocess
    import pytest

    node = shutil.which("node")
    if not node:
        pytest.skip("Node is needed to run the site's download code")
    for path in ("index.html", "zh/index.html"):
        page = (Path(__file__).parents[1] / "docs" / path).read_text(encoding="utf-8")
        start = page.index("(function () {", page.index("// Download links:"))
        script = page[start:page.index("})();", start) + 5]
        links = re.findall(r'<a [^>]*href="([^"]+\.dmg)"[^>]*data-dl', page)
        assert len(links) == 3
        harness = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const gh = links[0], file = gh.split("/").pop();
const ms = "https://modelscope.cn/models/oulasong/ThunderTalk-Releases/";
const r2 = "https://dl.entropinia.com/";
function feed(host, name = file, target = name, hash = "a".repeat(64)) {
  return {assets: {[name]: {url: host + target, sha256: hash}}};
}
async function check(tz, china, global, expected) {
  const buttons = links.map(href => ({href}));
  const loaded = [];
  vm.runInNewContext(script, {
    window: {}, setTimeout, clearTimeout,
    Intl: {DateTimeFormat: () => ({resolvedOptions: () => ({timeZone: tz})})},
    document: {querySelector: () => buttons[0], querySelectorAll: () => buttons},
    fetch: async url => {
      loaded.push(url);
      return {ok: true, json: () => url.startsWith(ms) ? china : global};
    }
  });
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(loaded.length);
  for (const button of buttons) assert.equal(button.href, expected);
}
(async () => {
  const old = "ThunderTalk-v0.0.1-macOS.dmg";
  await check("UTC", null, feed(r2, old), gh);
  await check("UTC", null, feed(r2, file, old), gh);
  await check("UTC", null, feed(ms), gh);
  await check("UTC", null, feed(r2, file, file, ""), gh);
  await check("UTC", null, feed(r2), r2 + file);
  await check("Asia/Shanghai", feed(ms), feed(r2), ms + file);
  await check("Asia/Shanghai", feed(ms, old), feed(r2), r2 + file);
  await check("Asia/Shanghai", feed(ms, old), feed(r2, old), gh);
})().catch(error => {console.error(error); process.exitCode = 1;});
"""
        code = f"const script={json.dumps(script)}, links={json.dumps(links)};\n" + harness
        subprocess.run([node, "-"], input=code, text=True, check=True, timeout=15)
