"""JSON-backed persistent settings at ~/.thundertalk/settings.json."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "hotkey": "cmd_r",
    "paste_last_hotkey": "",
    "paste_last_configured": False,
    "return_to_send": False,
    "press_mode": "toggle",
    "hold_delay_ms": 300,     # Hold to Record: how long the hotkey must be held to start
    "microphone": "auto",
    "mute_speakers": True,
    "recording_volume_percent": None,  # inherit mute_speakers until a level is chosen
    "language": "en",
    "appearance": "system",       # "system" (follow the Mac) | "light" | "dark"
    "launch_at_startup": False,
    "silent_launch": True,
    "close_action": "menu_bar",   # closing the window: "menu_bar" | "dock" (keep the Dock icon too) | "quit"
    "mic_restart_at": 0,      # when the app last restarted itself to free a stuck microphone (ui/mic_recovery.py)
    "mic_restart_as": "",     # "quiet" | "window": how that start should look, used once
    "last_start_at": 0,       # tells the first start after a login from later ones (core/launch.py)
    "transcription_language": "auto",
    "save_to_clipboard": True,
    "hotwords": [],
    "builtin_terms": True,
    "tidy_dictation": True,
    "auto_languages": ["zh", "en"],
    "active_model_id": "",
    "translation_target": "off",
    "translation_mode": "direct",  # "direct" (S2TT) or "review" (Pipeline + popup)
    "log_enabled": True,
    # ASR memory profile.
    #   "high" (default) — max_total_len=4096, max_new_tokens=2048, full
    #     thread count. Supports very long single utterances and decoder
    #     output. ~3.8 GB physical footprint on M3 Max.
    #   "low" — max_total_len=1024, max_new_tokens=256, capped to 4 threads.
    #     Sufficient for ~40s utterances and ~150-char outputs. ~1 GB
    #     physical footprint.
    # Takes effect on next ASR model load (typically next app launch).
    "memory_mode": "high",
    # Last running version, recorded each launch. When this differs
    # from the current __version__ we know the user just upgraded
    # (likely via the in-app updater) and surface a one-time hint
    # about macOS permissions resetting under ad-hoc code signing.
    "last_run_version": "",
    # The two one-time popups (core/promo.py): the highest "time saved" milestone
    # the user has acknowledged, the never-again switch, and the version whose
    # "what's new" note they closed.
    "promo_milestone_hours": 0,
    "promo_off": False,
    "whats_new_seen": "",
    "tts_model": "",
    # AI proofreading. Removed v1.7.0 keys (cleanup_app_overrides,
    # cleanup_model_overrides, voice_commands_enabled) are ignored on load and
    # dropped on the next save.
    "llm_rewrite_enabled": False,
    "cleanup_provider": "",
    "cleanup_efforts": {},          # provider id -> selected reasoning effort
    "cleanup_models": {},           # provider id -> chosen model
    "cleanup_checks": {},           # provider id -> {model: seconds} that passed a real call
    "cleanup_extra_models": {},     # provider id -> validated "Other…" model IDs
    "cleanup_base_url": "",
    "cleanup_api_key": "",
    "cleanup_cherry_key": "",
    "cleanup_timeout": 60.0,
    # MOSS dictation: prefix each speaker turn with S01:/S02: labels when
    # two or more speakers are detected in the utterance.
    "moss_speaker_labels": False,
    # Show the words recognized so far under the indicator while dictating.
    "overlay_position": "top",         # dictation bar: "top" | "bottom", or "custom" once it was dragged (#14)
    "overlay_custom": [0.5, 0.0],      # where it was dropped: fractions of the room on the display
    "overlay_follow_display": True,    # show the bar on the display being typed into, not where it last was
    "live_preview": True,
    "finish_while_speaking": True,     # local engines decode finished speech during the take (core/local_stream.py)
    "my_voice_only": False,            # opt-in: silence other people's speech before recognition (core/my_voice)
    "fast_finish": False,              # opt-in: shorter pieces, less left to decode at stop, a little less context (#15)
    "context_hotwords": True,          # names in the box being typed into are checked like hotwords (read on this Mac only; nothing there, nothing done)
    "keep_recent_recordings": True,    # audio of the last 20; History keeps the text either way
    # First-run setup flow (welcome → permissions → model → try it).
    "onboarding_done": False,
    "onboarding_step": 0,              # where first-run setup was left, to carry on there
    "pending_model": "",               # a model the user agreed to download, not finished yet
    # Studio ▸ Speak: last voice ("" = default), language and speed.
    "studio_voice": "",
    "studio_language": "auto",
    "studio_speed": 1.0,
    "studio_polish": False,
    "studio_effect": "none",         # Speak: a fun effect on the finished voice (core/voice_fx.py)
    "studio_scene": "auto",
    "studio_tone": "",               # Speak: the delivery, one of the engine's tones | custom | "" (as it comes)
    "studio_tone_text": "",          # Speak: the delivery in the user's own words (studio_tone = custom)
    "studio_favorites": [],          # Speak: starred built-in voices ("voxcpm2:<slug>", …), shown first
    "studio_cloud_voices": False,    # Speak lists cloud voices too (needs an API key); local only by default        # Speak, own voices: auto | main | one of voices.SCENES        # Speak: best of several takes per sentence (slower)
    "studio_engine": "",            # Speak engine: voxcpm2 | indextts | longcat | llada | kokoro ("" = from the voice)
    # Studio ▸ Compose: last model ("" = the tier's recommendation), mode, length, takes, language.
    "compose_model": "",
    "speak_mode": "single",          # Speak: "single" | "dialogue" (dialogue only on 32 GB+ Macs)
    "dialogue_script": "",
    "compose_mode": "song",         # song | bgm
    "compose_seconds": 120,
    "compose_takes": 0,             # 0 = the tier's default
    "compose_language": "",         # "" = the UI language
    "compose_planner": None,        # None = pre-ticked by memory and disk space
    # Studio ▸ Sound: mode, sound-effect engine (fast = Stable Audio 3, best = MOSS), video speed, last prompt.
    "sound_mode": "text",           # text | video
    "sound_engine": "fast",
    "foley_quality": "best",        # best (50 steps) | fast (AB2, 30 steps)
    "sound_prompt": "",
    "sound_seconds": 3,
    "sound_takes": 3,
    # Cloud engines (core/cloud.py): provider id -> {base_url, asr_model, tts_model, voice}.
    # Never keys: those live in the Keychain.
    "cloud": {},
    "cloud_dictation_ok": False,    # the "audio leaves this Mac" notice was accepted
}

_WRITE_LOCK = threading.RLock()
_PATH = Path.home() / ".thundertalk" / "settings.json"


class Settings:
    def __init__(self) -> None:
        self._data: dict[str, Any] = dict(DEFAULTS)
        self._data["language"] = ""
        self.load()
        if self._data.get("language") not in ("en", "zh"):      # nobody has chosen one yet
            from thundertalk.core.first_language import first_language
            self._data["language"] = first_language()

    def load(self) -> None:
        if _PATH.exists():
            try:
                with open(_PATH, "r", encoding="utf-8") as f:
                    stored = json.load(f)
                for k, v in stored.items():
                    if k in DEFAULTS:
                        self._data[k] = v
                # A prior build already let users combine replay and saving.
                if stored.get("paste_last_hotkey"):
                    self._data["paste_last_configured"] = True
                # An old local-MLX opt-in is not consent to send text to a CLI.
                if "llm_rewrite_enabled" in stored and "cleanup_provider" not in stored:
                    self._data["llm_rewrite_enabled"] = False
            except (json.JSONDecodeError, OSError):
                pass

        self._normalize_model_preferences()

    def _normalize_model_preferences(self) -> None:
        """Retired catalog IDs resolve to defaults on the next launch."""
        from thundertalk.core import cloud
        from thundertalk.core.models import BUILTIN_MODELS, get_recommended_id
        from thundertalk.core.speech import BACKEND_ORDER, DEFAULT_CLONE_BACKEND

        active = self._data["active_model_id"]
        if active and active not in {m.id for m in BUILTIN_MODELS} and not cloud.is_cloud_id(active):
            self._data["active_model_id"] = get_recommended_id("Qwen3-ASR") or ""
        engine = self._data["studio_engine"]
        if engine and engine not in BACKEND_ORDER and engine not in cloud.TTS_PROVIDERS:
            self._data["studio_engine"] = DEFAULT_CLONE_BACKEND
        voice = self._data["studio_voice"]
        if (voice and not voice.startswith("my:") and voice.split(":", 1)[0] not in BACKEND_ORDER
                and voice.split(":", 1)[0] not in cloud.TTS_PROVIDERS):
            self._data["studio_voice"] = DEFAULTS["studio_voice"]

    def save(self) -> None:
        """Atomic write: a crash mid-save cannot corrupt the existing file."""
        _PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix=".settings-",
                                             suffix=".tmp", dir=_PATH.parent, delete=False) as f:
                tmp = Path(f.name)
                if hasattr(os, "fchmod"):
                    os.fchmod(f.fileno(), 0o600)
                json.dump(self._data, f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, _PATH)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def get(self, key: str) -> Any:
        return self._data.get(key, DEFAULTS.get(key))

    def set(self, key: str, value: Any) -> None:
        # The GUI keeps one instance alive while CLI management uses another.
        # Merge from disk under one process/thread lock before changing a key.
        from thundertalk.core.file_lock import lock_exclusive

        with _WRITE_LOCK:
            _PATH.parent.mkdir(parents=True, exist_ok=True)
            with _PATH.with_suffix(".lock").open("a+") as lock:
                lock_exclusive(lock)
                self.load()
                if key == "paste_last_hotkey" and value and not self.get("paste_last_configured"):
                    # One atomic first binding. Later edits, including clearing
                    # and rebinding, respect an explicit clipboard preference.
                    self._data.update(save_to_clipboard=False, paste_last_configured=True)
                self._data[key] = value
                self.save()

    @property
    def hotkey(self) -> str:
        return self._data["hotkey"]

    @property
    def press_mode(self) -> str:
        return self._data["press_mode"]

    @property
    def microphone(self) -> str:
        return self._data["microphone"]

    @property
    def hotwords(self) -> list[str]:
        return self._data.get("hotwords", [])

    @property
    def active_model_id(self) -> str:
        return self._data.get("active_model_id", "")

    @property
    def transcription_language(self) -> str:
        return self._data.get("transcription_language", "auto")

    @property
    def translation_target(self) -> str:
        return self._data.get("translation_target", "off")

    @property
    def memory_mode(self) -> str:
        """'high' (default) — bigger ONNX KV cache + full thread count.
        'low' — slimmer KV cache + 4 threads, ~3 GB less RAM."""
        m = self._data.get("memory_mode", "high")
        return m if m in ("high", "low") else "high"

    @property
    def translation_mode(self) -> str:
        """'direct' — S2TT, paste translated text directly.
        'review' — Pipeline (Qwen3-ASR + SeamlessM4T T2TT), popup for confirm.
        Only meaningful when translation_target != 'off'.
        """
        mode = self._data.get("translation_mode", "direct")
        return mode if mode in ("direct", "review") else "direct"

