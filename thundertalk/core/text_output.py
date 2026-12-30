"""Paste recognised text into the user's previously-active application.

Core workflow:
1. When recording starts -> save the name of the frontmost app (SYNCHRONOUS).
2. When ASR finishes -> restore that app -> clipboard -> Cmd+V / Ctrl+V.

Reliability improvements:
- Clipboard write-back verification with retry.
- Full mutual exclusion on the paste sequence.
- Focus confirmation before simulating keystroke.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import platform
import subprocess
import threading
import time

import pyperclip

if platform.system() == "Darwin":
    from AppKit import (
        NSApplicationActivateIgnoringOtherApps,
        NSRunningApplication,
        NSWorkspace,
    )
    from Quartz import (
        CGEventCreateKeyboardEvent,
        CGEventPost,
        CGEventSetFlags,
        kCGEventFlagMaskCommand,
        kCGHIDEventTap,
    )

_previous_app: str | None = None
_previous_app_pid: int | None = None
_lock = threading.Lock()
_paste_lock = threading.Lock()
_SYSTEM = platform.system()
log = logging.getLogger(__name__)

_MAX_CLIPBOARD_RETRIES = 3
_CLIPBOARD_RETRY_DELAY = 0.015
_CLIPBOARD_WRITE_SETTLE = 0.01
_POST_CLIPBOARD_SETTLE = 0.01
_FRONTMOST_POLL_INTERVAL = 0.01
_FRONTMOST_ACTIVATION_TIMEOUT = 0.30


def save_frontmost_app() -> None:
    """Synchronously snapshot the currently active app BEFORE overlay shows."""
    global _previous_app, _previous_app_pid
    if _SYSTEM == "Darwin":
        try:
            app = NSWorkspace.sharedWorkspace().frontmostApplication()
            name = str(app.localizedName() or "").strip() if app else ""
            if name and name.lower() not in ("thundertalk", "python", "python3"):
                _previous_app = name
                _previous_app_pid = int(app.processIdentifier()) if app else None
                print(f"[Focus] Saved frontmost app: {name}")
            else:
                print(f"[Focus] Frontmost is self ({name}), keeping previous: {_previous_app}")
        except Exception:
            pass


def paste_text(text: str, keep_clipboard: bool = False) -> None:
    """Copy text to clipboard, restore user's app, simulate Cmd+V.

    If *keep_clipboard* is True, the user's original clipboard content
    is saved before pasting and restored afterward so the paste operation
    is transparent to the user.

    Runs in a background thread with full mutual exclusion.
    """
    if not text:
        return
    threading.Thread(target=_do_paste, args=(text, keep_clipboard), daemon=True).start()


def replace_pasted_text(new_text: str, keep_clipboard: bool = False, ticket=None) -> None:
    """Undo the most recently pasted text, then paste *new_text*.

    Used by Translation Review's "Replace" button to swap original →
    translation without selection trickery. Relies on the active app
    honoring standard Cmd+Z (undo). If the user has typed/clicked
    between the original paste and clicking Replace, Cmd+Z will undo
    the wrong action — the popup auto-dismisses after a few seconds
    to keep this window narrow.

    AI callers MUST supply a PasteTicket (fails closed on user activity).
    The no-ticket path retains the existing explicit Translation Review action.
    Runs in a background thread; non-blocking.
    """
    if ticket is not None:
        threading.Thread(target=apply_if_unchanged,
                         args=(ticket, new_text, keep_clipboard), daemon=True).start()
        return
    if not new_text:
        return

    def _undo_and_paste() -> None:
        # Re-activate the previously focused app before sending Cmd+Z so
        # the undo lands on the user's target app, not on ThunderTalk.
        # _do_paste also re-activates, but we need it BEFORE the undo.
        if _SYSTEM == "Darwin":
            try:
                _activate_previous_app()
                with _lock:
                    prev = _previous_app
                if prev:
                    _wait_for_frontmost_app(prev)
            except Exception:
                pass

        # Send Cmd+Z to undo the original paste
        try:
            subprocess.run(
                [
                    "osascript",
                    "-e",
                    'tell application "System Events" to keystroke "z" using command down',
                ],
                check=False,
                capture_output=True,
                timeout=2,
            )
        except Exception:
            pass

        # Brief settle so the undo lands before we kick off the paste
        time.sleep(0.05)

        # Now paste the translation via the existing paste path
        _do_paste(new_text, keep_clipboard)

    threading.Thread(target=_undo_and_paste, daemon=True).start()


def _prepare_private_pasteboard(board) -> None:
    """Exclude temporary writes from Spotlight history, before publishing text.

    AppKit has no public no-history API. Like Chromium, feature-detect the
    private selector; older macOS can exclude expiring pasteboard contents.
    Community markers alone do not guarantee exclusion from Spotlight.
    Reference: chromium/src/ui/base/clipboard/clipboard_mac.mm (PrivacyTypes).
    """
    import objc
    if board.respondsToSelector_(b"_setShouldExcludeFromHistory:"):
        objc.registerMetaDataForSelector(
            b"NSPasteboard", b"_setShouldExcludeFromHistory:",
            {"arguments": {2: {"type": objc._C_NSBOOL}}})
        board._setShouldExcludeFromHistory_(True)
        log.debug("Clipboard history exclusion: native")
    elif board.respondsToSelector_(b"_setExpirationDate:"):
        from Foundation import NSDate
        board._setExpirationDate_(NSDate.dateWithTimeIntervalSinceNow_(300))
        log.debug("Clipboard history exclusion: expiration fallback")
    else:
        log.warning("Native clipboard history exclusion unavailable; using transient markers only")


def _write_clipboard(text: str, transient: bool = False) -> None:
    if _SYSTEM != "Darwin" or not transient:
        pyperclip.copy(text)
        return
    from AppKit import NSPasteboardItem, NSPasteboardTypeString
    item = NSPasteboardItem.alloc().init()
    if not item.setString_forType_(text, NSPasteboardTypeString):
        raise RuntimeError("Could not prepare clipboard text")
    _publish_item(item, transient=True)


def _publish_item(item, transient):
    from AppKit import NSPasteboard, NSPasteboardContentsCurrentHostOnly
    board = NSPasteboard.generalPasteboard()
    if transient:
        for kind in ("org.nspasteboard.TransientType", "org.nspasteboard.ConcealedType"):
            if not item.setString_forType_("", kind):
                raise RuntimeError("Could not prepare clipboard history marker")
        board.prepareForNewContentsWithOptions_(NSPasteboardContentsCurrentHostOnly)
        _prepare_private_pasteboard(board)
    else:
        board.clearContents()
    if not board.writeObjects_([item]):
        raise RuntimeError("Could not write clipboard item")


if _SYSTEM == "Darwin":
    import objc
    from Foundation import NSObject

    class TTDictationPasteProvider(NSObject, protocols=[objc.protocolNamed("NSPasteboardItemDataProvider")]):
        """Lazy plain text for apps with no readable editor. A read is a
        weaker signal than insertion: it doesn't identify the reader."""
        def pasteboard_item_provideDataForType_(self, board, item, kind):
            if item.setString_forType_(self.text, kind):
                self.requested.set()


def _offer_text(text, keep):
    from AppKit import NSPasteboardItem, NSPasteboardTypeString
    item = NSPasteboardItem.alloc().init()
    provider = TTDictationPasteProvider.alloc().init()
    provider.text = text
    provider.requested = threading.Event()
    if not item.setDataProvider_forTypes_(provider, [NSPasteboardTypeString]):
        raise RuntimeError("Could not offer clipboard text")
    _publish_item(item, keep)
    return provider


def _clipboard_write_verified(text: str, transient: bool = False) -> bool:
    """Write to clipboard and verify. Returns True if verified."""
    for attempt in range(_MAX_CLIPBOARD_RETRIES):
        try:
            _write_clipboard(text, transient)
            time.sleep(_CLIPBOARD_WRITE_SETTLE)
            readback = pyperclip.paste()
            if readback == text:
                return True
        except Exception:
            pass
        if attempt < _MAX_CLIPBOARD_RETRIES - 1:
            time.sleep(_CLIPBOARD_RETRY_DELAY)
    return False


def _get_frontmost_app() -> str:
    """Return the name of the currently frontmost application."""
    if _SYSTEM == "Darwin":
        try:
            app = NSWorkspace.sharedWorkspace().frontmostApplication()
            return str(app.localizedName() or "").strip() if app else ""
        except Exception:
            return ""
    return ""


def _activate_previous_app() -> bool:
    """Bring the previously active app back to front on macOS."""
    if _SYSTEM != "Darwin":
        return False

    with _lock:
        prev = _previous_app
        prev_pid = _previous_app_pid

    try:
        if prev_pid:
            app = NSRunningApplication.runningApplicationWithProcessIdentifier_(prev_pid)
            if app:
                return bool(app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps))
    except Exception:
        pass

    if not prev:
        return False

    try:
        for app in NSWorkspace.sharedWorkspace().runningApplications():
            name = str(app.localizedName() or "").strip()
            if name and name.lower() == prev.lower():
                return bool(app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps))
    except Exception:
        pass
    return False


def _send_cmd_v_darwin() -> None:
    """Simulate Cmd+V using Quartz instead of spawning osascript."""
    v_keycode = 9
    key_down = CGEventCreateKeyboardEvent(None, v_keycode, True)
    key_up = CGEventCreateKeyboardEvent(None, v_keycode, False)
    CGEventSetFlags(key_down, kCGEventFlagMaskCommand)
    CGEventSetFlags(key_up, kCGEventFlagMaskCommand)
    CGEventPost(kCGHIDEventTap, key_down)
    CGEventPost(kCGHIDEventTap, key_up)


def _wait_for_frontmost_app(target_app: str, timeout: float = _FRONTMOST_ACTIVATION_TIMEOUT) -> bool:
    """Poll until the requested app is actually frontmost."""
    deadline = time.perf_counter() + timeout
    target = target_app.lower().strip()
    while time.perf_counter() < deadline:
        current = _get_frontmost_app()
        if current and current.lower() == target:
            return True
        time.sleep(_FRONTMOST_POLL_INTERVAL)
    return False


def _do_paste(text: str, keep_clipboard: bool = False) -> None:
    started_at = time.perf_counter()
    with _paste_lock:
        # Save original clipboard if we need to restore it later
        original_clipboard = None
        if keep_clipboard:
            try:
                original_clipboard = _save_clipboard()
            except Exception:
                log.warning("Could not save original clipboard", exc_info=True)
                original_clipboard = None

        try:
            with _lock:
                prev = _previous_app

            if _SYSTEM == "Darwin" and prev:
                current = _get_frontmost_app()
                try:
                    if current.lower() != prev.lower():
                        _activate_previous_app()
                        if not _wait_for_frontmost_app(prev):
                            _activate_previous_app()
                            _wait_for_frontmost_app(prev)
                except Exception:
                    pass

            verified = (_clipboard_write_verified(text, transient=True) if keep_clipboard
                        else _clipboard_write_verified(text))
            if not verified:
                _write_clipboard(text, transient=keep_clipboard)
                print("[Paste] Clipboard verification failed — wrote anyway")

            time.sleep(_POST_CLIPBOARD_SETTLE)

            if _SYSTEM == "Darwin":
                _send_cmd_v_darwin()
            elif _SYSTEM == "Linux":
                subprocess.run(["xdotool", "key", "ctrl+v"], check=False, timeout=3)
            elif _SYSTEM == "Windows":
                try:
                    from pynput.keyboard import Controller, Key
                    kb = Controller()
                    kb.press(Key.ctrl_l)
                    kb.press("v")
                    kb.release("v")
                    kb.release(Key.ctrl_l)
                except Exception:
                    pass

            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            print(f"[Paste] Submitted to target app in {elapsed_ms}ms (target={prev or 'current'})")

        finally:
            # Restore original clipboard after paste completes
            if keep_clipboard and original_clipboard is not None:
                time.sleep(0.15)
                try:
                    _restore_clipboard(original_clipboard)
                    print("[Paste] Restored original clipboard")
                except Exception:
                    log.warning("Could not restore original clipboard", exc_info=True)


# Guard delayed AI output with actual user activity, not an elapsed-time guess.
# Synthetic events posted by this process and the dictation hotkey are excluded.


class InputActivity:
    def __init__(self):
        self.generation = 0
        self.available = False
        self._monitors = []
        self._observer = None
        self._hotkey_codes = set()
        self._hotkey_flags = 0

    def set_hotkey(self, combo: str):
        from thundertalk.core.hotkey import _MAC_VK_MAP, _MAC_MODIFIER_FLAGS
        parts = combo.split("+")
        self._hotkey_codes = {_MAC_VK_MAP[p] for p in parts if p in _MAC_VK_MAP}
        self._hotkey_flags = 0
        for part in parts:
            self._hotkey_flags |= _MAC_MODIFIER_FLAGS.get(part, 0)

    def start(self):
        if _SYSTEM != "Darwin":
            return
        try:
            from AppKit import (NSEvent, NSKeyDownMask, NSLeftMouseDownMask,
                                NSRightMouseDownMask, NSOtherMouseDownMask, NSScrollWheelMask,
                                NSWorkspaceDidActivateApplicationNotification)
            mask = (NSKeyDownMask | NSLeftMouseDownMask | NSRightMouseDownMask |
                    NSOtherMouseDownMask | NSScrollWheelMask)
            gm = NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(mask, self._event)
            lm = NSEvent.addLocalMonitorForEventsMatchingMask_handler_(mask, self._local_event)
            self._monitors = [m for m in (gm, lm) if m is not None]
            self._observer = NSWorkspace.sharedWorkspace().notificationCenter().addObserverForName_object_queue_usingBlock_(
                NSWorkspaceDidActivateApplicationNotification, None, None, self._focus_changed)
            from ApplicationServices import AXIsProcessTrusted
            self.available = (bool(AXIsProcessTrusted()) and gm is not None
                              and lm is not None and self._observer is not None)
        except Exception:
            self.available = False

    def _event(self, event):
        try:
            from Quartz import CGEventGetIntegerValueField, kCGEventSourceUnixProcessID
            cg = event.CGEvent()
            if cg and CGEventGetIntegerValueField(cg, kCGEventSourceUnixProcessID) == os.getpid():
                return
            if (int(event.type()) == 10 and int(event.keyCode()) in self._hotkey_codes
                    and int(event.modifierFlags()) & self._hotkey_flags == self._hotkey_flags):
                return
        except Exception:
            pass  # unknown event => invalidate conservatively
        self.generation += 1

    def _local_event(self, event):
        self._event(event)
        return event

    def _focus_changed(self, _notification):
        self.generation += 1

    def stop(self):
        if _SYSTEM == "Darwin":
            from AppKit import NSEvent
            for monitor in self._monitors:
                NSEvent.removeMonitor_(monitor)
            if self._observer is not None:
                NSWorkspace.sharedWorkspace().notificationCenter().removeObserver_(self._observer)
        self._monitors = []
        self._observer = None
        self.available = False


activity = InputActivity()


def frontmost_app() -> str:
    return _previous_app or ""


def _frontmost_pid() -> int | None:
    try:
        return int(NSWorkspace.sharedWorkspace().frontmostApplication().processIdentifier())
    except Exception:
        return None


def supports_undo(app: str) -> bool:
    # Terminal command input has no standard paste undo transaction.
    return not any(s in app.casefold() for s in ("terminal", "iterm", "warp", "ghostty", "alacritty"))


@dataclass
class PasteTicket:
    app: str
    pid: int | None
    generation: int
    ready: threading.Event = field(default_factory=threading.Event)
    valid: bool = True
    successor: PasteTicket | None = None

    def invalidate(self):
        self.valid = False
        if self.successor is not None:
            self.successor.invalidate()

    def unchanged(self) -> bool:
        return (self.valid and self.ready.is_set() and activity.available and
                self.generation == activity.generation and self.pid is not None and
                self.pid == _frontmost_pid() and self.app == _get_frontmost_app())


def paste_dictation(text: str, keep_clipboard=False) -> PasteTicket:
    """Paste raw text immediately and return a ticket for conditional replacement."""
    ticket = PasteTicket(frontmost_app(), _previous_app_pid, activity.generation)

    def run():
        try:
            _do_paste(text, keep_clipboard)
            # Never absorb user activity that happened during paste into baseline.
            ticket.valid = ticket.valid and ticket.generation == activity.generation and supports_undo(ticket.app)
        except Exception:
            ticket.valid = False
        finally:
            ticket.ready.set()
    threading.Thread(target=run, daemon=True).start()
    return ticket


def _send_cmd_key(keycode: int):
    down = CGEventCreateKeyboardEvent(None, keycode, True)
    up = CGEventCreateKeyboardEvent(None, keycode, False)
    CGEventSetFlags(down, kCGEventFlagMaskCommand)
    CGEventSetFlags(up, kCGEventFlagMaskCommand)
    CGEventPost(kCGHIDEventTap, down)
    CGEventPost(kCGHIDEventTap, up)


def apply_if_unchanged(ticket: PasteTicket, text: str, keep_clipboard=False, cancel=None) -> bool:
    """Synchronous worker-side guarded replacement; never restores stale focus.

    Undoes the untouched paste with standard macOS Cmd+Z, then pastes *text*.
    """
    while ticket.successor is not None:
        ticket = ticket.successor
    ticket.ready.wait(2)
    with _paste_lock:
        if (cancel is not None and cancel.is_set()) or not ticket.unchanged() or _SYSTEM != "Darwin":
            return False
        if not text:
            return False
        original = _save_clipboard() if keep_clipboard else None
        try:
            # Prepare clipboard before final guard to minimize the key-event race.
            verified = (_clipboard_write_verified(text, transient=True) if keep_clipboard
                        else _clipboard_write_verified(text))
            if not verified:
                return False
            if (cancel is not None and cancel.is_set()) or not ticket.unchanged():
                return False
            ticket.valid = False  # exactly once; reject any competing result
            _send_cmd_key(6)  # Z
            time.sleep(0.05)
            _send_cmd_v_darwin()
            successor = PasteTicket(ticket.app, ticket.pid, ticket.generation)
            successor.ready.set()
            ticket.successor = successor
            return True
        finally:
            if original is not None:
                time.sleep(0.15)
                _restore_clipboard(original)


def _save_clipboard():
    """Save all macOS pasteboard formats, including rich text/images."""
    if _SYSTEM == "Darwin":
        from AppKit import NSPasteboard
        board = NSPasteboard.generalPasteboard()
        return [[(str(kind), bytes(item.dataForType_(kind))) for kind in item.types()
                 if item.dataForType_(kind) is not None] for item in board.pasteboardItems() or []]
    return pyperclip.paste()


def _restore_clipboard(saved):
    if _SYSTEM == "Darwin":
        from AppKit import NSPasteboard, NSPasteboardItem
        from Foundation import NSData
        board = NSPasteboard.generalPasteboard()
        items = []
        for entry in saved:
            item = NSPasteboardItem.alloc().init()
            for kind, data in entry:
                item.setData_forType_(NSData.dataWithBytes_length_(data, len(data)), kind)
            items.append(item)
        # The user's own clipboard goes back as it was: no host-only, no expiry. (On macOS
        # without the history selector the fallback expiry would empty it 5 minutes later.)
        board.clearContents()
        if items:
            if not board.writeObjects_(items):
                raise RuntimeError("Could not restore clipboard items")
    else:
        pyperclip.copy(saved)


# Explicit shortcuts target the field where the user pressed the key. Never
# reactivate a previous dictation target or issue a global Return.
@dataclass(frozen=True)
class PasteTarget:
    pid: int
    generation: int
    element: object
    window: object
    can_send: bool
    replay_modifiers: int = 0


def _focused_field(pid):
    from ApplicationServices import (AXUIElementCopyAttributeValue, AXUIElementCreateApplication,
                                     AXUIElementSetMessagingTimeout)
    app = AXUIElementCreateApplication(pid)
    AXUIElementSetMessagingTimeout(app, 0.12)

    def read(obj, attr):
        err, val = AXUIElementCopyAttributeValue(obj, attr, None)
        return None if err else val

    field = read(app, "AXFocusedUIElement")
    window = read(app, "AXFocusedWindow")
    if field is None:
        return None, window
    AXUIElementSetMessagingTimeout(field, 0.12)
    if read(field, "AXSubrole") == "AXSecureTextField":
        raise ValueError("Secure field")
    return field, window


def capture_target(pid, generation, *, send=False, replay_modifiers=0):
    if not pid or pid != _frontmost_pid() or generation != activity.generation:
        return None
    try:
        field, window = _focused_field(pid)
        return PasteTarget(pid, generation, field, window, send, 0 if send else replay_modifiers)
    except Exception:
        return None


def _post_to(pid, key, flags=0):
    from Quartz import CGEventPostToPid
    for down in (True, False):
        event = CGEventCreateKeyboardEvent(None, key, down)
        CGEventSetFlags(event, flags)
        CGEventPostToPid(pid, event)


def _mods_held():
    import Quartz as q
    flags = q.CGEventSourceFlagsState(q.kCGEventSourceStateHIDSystemState)
    return flags & (q.kCGEventFlagMaskCommand | q.kCGEventFlagMaskControl |
                    q.kCGEventFlagMaskAlternate | q.kCGEventFlagMaskShift)


def _board_version():
    from AppKit import NSPasteboard
    return NSPasteboard.generalPasteboard().changeCount()


def _editor_state(field):
    """A bounded, in-memory snapshot only for a readable text control."""
    if field is None:
        return None
    from ApplicationServices import (AXUIElementCopyAttributeValue, AXValueGetValue,
                                     kAXValueCFRangeType)

    def read(key):
        err, value = AXUIElementCopyAttributeValue(field, key, None)
        return None if err else value

    if read("AXRole") not in ("AXTextArea", "AXTextField") or read("AXSubrole") == "AXSecureTextField":
        return None
    count = read("AXNumberOfCharacters")
    if count is not None and count > 65536:
        return None
    value = read("AXValue")
    if not isinstance(value, str):
        return None
    selection = read("AXSelectedTextRange")
    if selection is not None:
        ok, rng = AXValueGetValue(selection, kAXValueCFRangeType, None)
        if ok:
            start, length = rng
            return str(value), int(start), int(length)
    return str(value), None, None


def _inserted(before, after, text):
    """AX ranges count UTF-16 units. A rich editor can expose a trailing
    paragraph break even when the composer is empty."""
    if after is None or before[0] == after[0]:
        return False
    old, start, length = before
    new = after[0]
    if old in ("", "\n", "\r\n"):
        return new in (text, text + "\n", text + "\r\n")
    if start is None:
        # Without a caret, accept only an exact insertion preserving the draft.
        delta = len(new) - len(old)
        if delta != len(text):
            return False
        i = 0
        while i < len(old) and old[i] == new[i]:
            i += 1
        pos = new.rfind(text, 0, i + delta)
        return pos >= 0 and new[:pos] + new[pos + delta:] == old
    raw = old.encode("utf-16-le")
    if min(start, length) < 0 or 2 * (start + length) > len(raw):
        return False
    expected = raw[:2 * start] + text.encode("utf-16-le") + raw[2 * (start + length):]
    return new.encode("utf-16-le") == expected


def _guarded_paste(text, target, keep, current):
    """One explicit Return, only in the same destination and after paste evidence."""
    if not target or not text.strip():
        return "skipped"

    def active():
        return (current() and target.generation == activity.generation
                and target.pid == _frontmost_pid())

    def same_destination():
        if not active():
            return False
        field, window = _focused_field(target.pid)
        return (active() and (target.window is None or window == target.window)
                and (target.element is None or field == target.element))

    # A replay posts a PID-targeted event with exactly the Command flag.
    # Waiting for the triggering shortcut to be released adds the user's
    # key hold time. Other modifiers and Return still require a clean state.
    def conflicting_modifiers():
        return _mods_held() & ~target.replay_modifiers

    with _paste_lock:
        deadline = time.monotonic() + 1.5
        while conflicting_modifiers():
            if not active() or time.monotonic() >= deadline:
                return "skipped"
            time.sleep(.015)
        if not same_destination():
            return "skipped"
        before = _editor_state(target.element) if target.can_send else None
        initial = _board_version()
        original = _save_clipboard() if keep else None
        if (keep and original is None) or initial != _board_version():
            return "skipped"
        version = None
        posted = False
        provider = None
        try:
            if target.can_send and before is None:
                provider = _offer_text(text, keep)
            else:
                _write_clipboard(text, transient=keep)
            version = _board_version()
            if provider is not None or target.can_send:
                time.sleep(_POST_CLIPBOARD_SETTLE)
            if provider is None and pyperclip.paste() != text:
                # Retry a lagging pasteboard once without writing over a new copy.
                if version != _board_version():
                    return "skipped"
                time.sleep(_POST_CLIPBOARD_SETTLE)
                if pyperclip.paste() != text:
                    return "skipped"
            if not same_destination() or conflicting_modifiers() or version != _board_version():
                return "skipped"
            if before is not None and _editor_state(target.element) != before:
                return "skipped"
            if not active() or version != _board_version():
                return "skipped"
            # A clipboard manager may have read the offer before Cmd+V. That
            # is not evidence for this paste. Never read our own offer here.
            early = provider is not None and provider.requested.is_set()
            _post_to(target.pid, 9, kCGEventFlagMaskCommand)
            posted = True
            if not target.can_send:
                return "pasted"
            deadline = time.monotonic() + .85
            if provider is not None:
                if early or not provider.requested.wait(.75):
                    return "pasted"
                time.sleep(.06)  # let the reader finish handling Cmd+V
            else:
                while True:
                    time.sleep(.025)
                    if not active() or time.monotonic() >= deadline:
                        return "pasted"
                    after = _editor_state(target.element)
                    if _inserted(before, after, text):
                        break
                    if after is not None and after[0] != before[0]:
                        return "pasted"
            if (same_destination() and not _mods_held() and active()
                    and version == _board_version() and time.monotonic() < deadline):
                _post_to(target.pid, 36)
                return "sent"
            return "pasted"
        finally:
            if version is not None and keep:
                if posted:
                    time.sleep(.15)
                if version == _board_version():
                    _restore_clipboard(original)
            elif provider is not None and version == _board_version() and not provider.requested.is_set():
                # Save to Clipboard stays useful even if the target never pasted.
                _write_clipboard(text)


def paste_here(text, target, keep, current, done):
    def run():
        result = "skipped"
        try:
            result = _guarded_paste(text, target, keep, current)
        except Exception as exc:
            log.warning("Shortcut paste stopped (%s)", type(exc).__name__)
        finally:
            done(result)

    threading.Thread(target=run, name="shortcut-paste", daemon=True).start()
