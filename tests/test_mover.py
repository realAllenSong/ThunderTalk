"""Leaving the disk image: the native mover window and what hands over to it."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import build_macos
from thundertalk.core import relocate, updater

ROOT = Path(__file__).resolve().parent.parent
SRC = (ROOT / "mover/Mover.swift").read_text(encoding="utf-8")
IMAGE = Path("/Volumes/ThunderTalk 1.30.0/ThunderTalk.app")
HIDDEN = Path("/private/var/folders/a/b/T/AppTranslocation/X/d/ThunderTalk.app")


@pytest.fixture(scope="module")
def tool(tmp_path_factory):
    if sys.platform != "darwin" or subprocess.run(["xcrun", "--find", "swiftc"], capture_output=True).returncode:
        pytest.skip("needs the Swift compiler")
    out = tmp_path_factory.mktemp("mover") / "Mover"
    subprocess.run(["xcrun", "swiftc", "-parse-as-library", "-target", "arm64-apple-macos15.0",
                    str(ROOT / "mover/Mover.swift"), "-o", str(out)], check=True)
    return out


def move(tool, app, into):
    return subprocess.run([str(tool), "--app", str(app), "--into", str(into), "--headless"],
                          capture_output=True, text=True, timeout=120)


def bundle(folder, mark):
    exe = folder / "ThunderTalk.app/Contents/MacOS/ThunderTalk"
    exe.parent.mkdir(parents=True)
    exe.write_text(mark)
    return folder / "ThunderTalk.app"


def test_same_team_and_bundle_as_the_updater():
    team = re.search(r'teamID = "(\w+)"', SRC).group(1)
    assert team in Path(updater.__file__).read_text(encoding="utf-8")
    assert 'bundleID = "com.thundertalk.app"' in SRC


def test_every_word_has_both_languages():
    table = SRC.split("let words")[1].split("\n]\n")[0]
    keys = re.findall(r'^    "([a-z.]+)": \["[^"]+", "[^\n]+"\],$', table, re.M)
    assert len(keys) >= 17
    for used in set(re.findall(r'\bw\("([a-z.]+)"\)', SRC)) | {"e." + t for t in ("space", "trust", "running", "copy")}:
        assert used in keys, used


def test_nothing_is_downloaded():
    assert "http" not in SRC and "URLSession" not in SRC


def test_an_app_that_is_not_ours_never_replaces_the_working_one(tool, tmp_path):
    new, apps = bundle(tmp_path / "vol", "new"), tmp_path / "apps"
    bundle(apps, "old")
    r = move(tool, new, apps)
    assert r.returncode == 1 and "e.trust" in r.stdout
    assert (apps / "ThunderTalk.app/Contents/MacOS/ThunderTalk").read_text() == "old"
    assert os.listdir(apps) == ["ThunderTalk.app"]


def test_a_missing_source_changes_nothing(tool, tmp_path):
    apps = tmp_path / "apps"
    bundle(apps, "old")
    r = move(tool, tmp_path / "gone.app", apps)
    assert r.returncode == 1 and "failed" in r.stdout and os.listdir(apps) == ["ThunderTalk.app"]


@pytest.mark.parametrize("path,want", [
    (IMAGE, True), (HIDDEN, True),
    (Path("/Applications/ThunderTalk.app"), False), (Path("/Users/x/Applications/ThunderTalk.app"), False), (None, False),
])
def test_only_a_copy_that_cannot_stay_is_moved(path, want):
    assert relocate.needs_move(path) is want


def test_hands_over_only_a_plain_double_click(tmp_path, monkeypatch):
    app = bundle(tmp_path, "x")
    mover = app / "Contents/MacOS/Mover"
    became = []
    go = lambda argv: relocate.hand_over(app, argv, lambda exe, args: became.append((exe, args)))  # noqa: E731
    monkeypatch.setattr(relocate, "needs_move", lambda a: True)
    go(["ThunderTalk"])
    assert not became                                   # a build without the window starts as usual
    mover.write_text("m")
    go(["ThunderTalk", "--mcp"])
    go(["ThunderTalk", "--cli", "status"])
    assert not became
    go(["ThunderTalk"])
    assert became == [(str(mover), [str(mover)])]


def test_the_hook_hands_over_before_anything_heavy():
    hook = (ROOT / "tools/runtime_hook.py").read_text(encoding="utf-8")
    assert hook.index("hand_over()") < hook.index("runtime_stdlib") < hook.index("activate()")
    r = subprocess.run([sys.executable, "-c", "import sys, thundertalk.core.relocate; "
                        "print([m for m in ('PySide6', 'numpy', 'mlx', 'torch') if m in sys.modules])"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.stdout.strip() == "[]", r.stderr


def test_only_our_own_disk_image_is_put_away(tmp_path, monkeypatch):
    def volume(name, app=True):
        v = tmp_path / name
        v.mkdir()
        if app:
            (v / "ThunderTalk.app").mkdir()
        return v
    ours = [volume("ThunderTalk 1.30.0"), volume("ThunderTalk 1.30.0 1")]
    volume("ThunderTalk backup")
    volume("ThunderTalk 2.0", app=False)
    volume("Photos")
    gone = []
    assert sorted(relocate.put_away_images(tmp_path, gone.append, lambda v: True)) == ours == sorted(gone)
    assert relocate.put_away_images(tmp_path, gone.append, lambda v: False) == []       # a writable disk is not an image
    monkeypatch.setattr(relocate, "needs_move", lambda a: True)
    assert relocate.put_away_images(tmp_path, gone.append, lambda v: True) == []


def test_the_disk_image_shows_one_icon_and_nothing_to_drag():
    said = {"app": "/x/ThunderTalk.app", "background": "b.png"}
    window = {"defines": said}
    exec((ROOT / "tools/dmg_settings.py").read_text(encoding="utf-8"), window)
    assert window["files"] == [said["app"]] and "symlinks" not in window
    assert list(window["icon_locations"]) == ["ThunderTalk.app"]


@pytest.mark.skipif(sys.platform != "darwin", reason="disk images")
def test_an_incomplete_disk_image_stops_the_build(tmp_path):
    app = bundle(tmp_path / "built", "x")

    def image(name, fill):
        src = tmp_path / name
        src.mkdir()
        fill(src)
        out = str(tmp_path / f"{name}.dmg")
        subprocess.run(["hdiutil", "create", "-quiet", "-fs", "HFS+", "-srcfolder", str(src), out], check=True)
        return out
    build_macos._check_dmg(str(app), image("good", lambda d: bundle(d, "x")))
    with pytest.raises(RuntimeError, match="incomplete"):
        build_macos._check_dmg(str(app), image("empty", lambda d: None))
    with pytest.raises(subprocess.CalledProcessError):
        build_macos._check_dmg(str(app), image("other", lambda d: bundle(d, "y")))


# ── the double-click is the yes: an open ThunderTalk is replaced without another click ──
def test_the_installer_starts_by_itself_wherever_it_was_opened():
    assert "if it.phase == .welcome { after(0.75) { install() } }" in SRC
    assert "fromImage" not in SRC and "mouseDragged" not in SRC and '"later"' not in SRC


def test_the_installer_has_no_question_about_quitting():
    assert "quitinstall" not in SRC and "askQuit" not in SRC
    copied, asked = SRC.index("copy(app, staged)"), SRC.index("try await quitOld()")
    assert copied < SRC.index("throw Trouble.trust", copied) < asked < SRC.index("replaceItemAt")


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS")
def test_a_copy_that_fails_its_check_leaves_the_open_app_alone(tool, tmp_path):
    new, apps = bundle(tmp_path / "vol", "new"), tmp_path / "apps"
    apps.mkdir()
    old = subprocess.Popen(["/bin/sleep", "60"])
    try:
        r = subprocess.run([str(tool), "--app", str(new), "--into", str(apps), "--headless", "--old", str(old.pid)],
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 1 and "e.trust" in r.stdout and old.poll() is None
    finally:
        old.kill()


def test_busy_lock_is_seen_by_others_and_goes_with_its_owner(tmp_path):
    path = tmp_path / "c/busy.lock"
    probe = ("import fcntl,os,sys\nf=os.open(sys.argv[1],os.O_RDONLY)\n"
             "try: fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB); print('free')\nexcept OSError: print('busy')")

    def seen():
        return subprocess.run([sys.executable, "-c", probe, str(path)], capture_output=True, text=True).stdout.strip()
    lock = relocate.BusyLock(path)
    lock.set(False)
    assert not path.exists()
    lock.set(True)
    lock.set(True)
    other = relocate.BusyLock(path)
    other.set(True)                                   # a second copy of the app: no error, still one owner
    assert seen() == "busy"
    lock.set(False)
    assert seen() == "free"
    holder = subprocess.Popen([sys.executable, "-c", "import sys; from pathlib import Path; from thundertalk.core.relocate import BusyLock\n"
                               "l=BusyLock(Path(sys.argv[1])); l.set(True); print('up', flush=True); sys.stdin.read()", str(path)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT)
    assert holder.stdout.readline().strip() == "up" and seen() == "busy"
    holder.kill()
    holder.wait()
    assert seen() == "free"


def test_no_update_on_quit_while_an_installer_is_putting_its_copy_there(tmp_path):
    app = bundle(tmp_path / "apps", "old")
    assert not relocate.being_replaced(app)
    (tmp_path / "apps/.ThunderTalk-moving-42.app").mkdir()
    assert relocate.being_replaced(app)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS")
@pytest.mark.parametrize("dies,said", [(0, "1"), (2, "3")])
def test_a_first_start_that_macos_ends_is_made_again(tool, tmp_path, dies, said):
    """2026-12-23: the swap was right, but Gatekeeper ended the first start after 50 ms and the
    installer waited 15 s for a window and closed without a word."""
    app = tmp_path / "Dummy.app"
    exe = app / "Contents/MacOS/dummy"
    exe.parent.mkdir(parents=True)
    (app / "Contents/Info.plist").write_text(
        '<?xml version="1.0"?><plist version="1.0"><dict><key>CFBundleIdentifier</key>'
        f"<string>test.thundertalk.dummy{dies}.{os.getpid()}</string><key>CFBundleExecutable</key><string>dummy</string>"
        "<key>CFBundlePackageType</key><string>APPL</string><key>LSUIElement</key><true/></dict></plist>")
    code = tmp_path / "dummy.m"                            # a real app: macOS waits for one to check in
    code.write_text("""#import <AppKit/AppKit.h>
int main(void) { @autoreleasepool {
  NSString *log = @"%s/starts"; NSMutableString *t = [NSMutableString stringWithContentsOfFile:log encoding:4 error:nil] ?: [NSMutableString new];
  [t appendString:@"x"]; [t writeToFile:log atomically:YES encoding:4 error:nil];
  if (t.length <= %d) return 1;
  [NSApplication sharedApplication];
  dispatch_after(dispatch_time(0, 6 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{ exit(0); });
  [NSApp run]; } }""" % (tmp_path, dies))
    subprocess.run(["xcrun", "clang", "-fobjc-arc", "-framework", "AppKit", str(code), "-o", str(exe)], check=True)
    r = subprocess.run([str(tool), "--open", str(app)], capture_output=True, text=True, timeout=60)
    assert r.stdout.split() == ["opened", "at", "try", said], r.stdout + r.stderr
    assert (tmp_path / "starts").read_text().count("x") == int(said)


def test_an_app_that_does_not_open_is_said_and_never_called_not_installed():
    assert 'phase = .failed("e.open")' in SRC
    assert 'case .failed("e.open"): return (w("done"), w("sub"))' in SRC


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS")
def test_opening_the_running_app_again_shows_its_window():
    """The window is closed and it sits in the menu bar: a double-click used to show nothing."""
    from Foundation import NSAppleEventDescriptor, NSAppleEventManager

    from thundertalk.core.platform_utils import on_reopen
    shown = []
    keep = on_reopen(lambda: shown.append(1))
    four = lambda b: int.from_bytes(b, "big")                             # noqa: E731
    event = NSAppleEventDescriptor.appleEventWithEventClass_eventID_targetDescriptor_returnID_transactionID_(
        four(b"aevt"), four(b"rapp"), NSAppleEventDescriptor.currentProcessDescriptor(), -1, 0)
    keep.handle_reply_(event, None)
    assert shown == [1]
    NSAppleEventManager.sharedAppleEventManager().removeEventHandlerForEventClass_andEventID_(four(b"aevt"), four(b"rapp"))
    assert "on_reopen(_show_settings_window)" in (ROOT / "thundertalk/app.py").read_text(encoding="utf-8")
