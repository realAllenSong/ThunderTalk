"""Lightweight i18n with live switching.

Usage:
    from thundertalk.core.i18n import t, bus, set_language
    label.setText(t("home.speaking_time"))
    bus.language_changed.connect(self.retranslate)
    set_language("zh")  # switches instantly and notifies listeners
"""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from thundertalk.core.first_language import first_language

_SETTINGS_PATH = Path.home() / ".thundertalk" / "settings.json"


def _read_language() -> str:
    try:
        with open(_SETTINGS_PATH, "r", encoding="utf-8") as f:
            lang = json.load(f).get("language")
    except Exception:
        lang = None
    return lang if lang in ("en", "zh") else first_language()


LANG = _read_language()


class _I18nBus(QObject):
    language_changed = Signal()


bus = _I18nBus()


def set_language(code: str) -> None:
    """Switch UI language at runtime and notify listeners."""
    global LANG
    if code not in ("en", "zh") or code == LANG:
        return
    LANG = code
    bus.language_changed.emit()


_STRINGS: dict[str, dict[str, str]] = {
    # ── Sidebar ─────────────────────────────────────────────────────
    "nav.home": {"en": "Home", "zh": "主页"},
    "nav.models": {"en": "Models", "zh": "模型"},
    "nav.hotwords": {"en": "Hotwords", "zh": "热词"},
    "nav.settings": {"en": "Settings", "zh": "设置"},
    "nav.about": {"en": "About", "zh": "关于"},

    # ── Home ────────────────────────────────────────────────────────
    "home.speaking_time": {"en": "Speaking Time", "zh": "发声时长"},
    "home.characters": {"en": "Characters", "zh": "字符数"},
    "home.sessions": {"en": "Sessions", "zh": "次数"},
    "home.recent": {"en": "Recent", "zh": "最近"},
    "home.preview_recovered": {"en": "Recovered from live preview", "zh": "已从实时预览恢复"},
    "home.recognition_failed": {"en": "Recognition failed — recording kept for retry", "zh": "识别失败，已保留录音以便重试"},
    "home.recognition_partial": {"en": "Partial recognition — recording kept for retry", "zh": "识别不完整，已保留录音以便重试"},
    "home.cancelled": {"en": "Cancelled with Esc — not inserted", "zh": "已按 Esc 取消，未插入"},
    "home.interrupted": {
        "en": "ThunderTalk closed during this dictation — recovered, not inserted",
        "zh": "听写时 ThunderTalk 被关闭了，已恢复，未插入",
    },
    "toast.take_recovered": {
        "en": "Recovered {n} interrupted dictation(s) — see Home",
        "zh": "已恢复 {n} 段被中断的听写，在主页查看",
    },
    "home.open_recording": {"en": "Open recording folder", "zh": "打开录音所在文件夹"},
    "overlay.recognition_failed": {"en": "Recognition failed · audio kept in History", "zh": "识别失败 · 已在历史记录中保留录音"},
    "home.clear": {"en": "Clear", "zh": "清空"},
    "home.clear.confirm_title": {
        "en": "Clear all history?",
        "zh": "确认清空全部历史记录？",
    },
    "home.clear.confirm_body": {
        "en": "This permanently deletes every transcription on this page and the totals above. This can't be undone.",
        "zh": "此操作会永久删除上方统计与下方所有转录记录，无法恢复。",
    },
    "home.clear.confirm_yes": {"en": "Clear", "zh": "清空"},
    "home.clear.confirm_cancel": {"en": "Cancel", "zh": "取消"},
    "home.ready": {"en": "Ready to go", "zh": "准备就绪"},
    "home.ready_sub": {"en": "Press your hotkey to start recording",
                       "zh": "按下快捷键开始录音"},
    "home.today": {"en": "Today", "zh": "今天"},
    "home.yesterday": {"en": "Yesterday", "zh": "昨天"},
    "home.copy": {"en": "Copy", "zh": "复制"},
    "home.copy_translation": {"en": "Copy ↗", "zh": "复制译文"},
    "home.copied": {"en": "Copied!", "zh": "已复制！"},

    # ── Models ──────────────────────────────────────────────────────
    "models.title": {"en": "Models", "zh": "模型"},
    "models.hardware": {"en": "Hardware", "zh": "硬件"},
    "models.detecting_hw": {"en": "Detecting hardware…", "zh": "正在检测硬件…"},
    "models.active": {"en": "Active", "zh": "当前"},
    "models.use": {"en": "Use", "zh": "使用"},
    "models.download": {"en": "Download", "zh": "下载"},
    "models.delete": {"en": "Delete", "zh": "删除"},
    "models.downloading": {"en": "Downloading…", "zh": "下载中…"},
    # Translation settings (inside the SeamlessM4T card on the Models page)
    "models.translation": {"en": "Translate while dictating", "zh": "听写时翻译"},
    "models.translation_subtitle": {
        "en": "Direct pastes the translation; Review transcribes first, then lets you replace or keep the original.",
        "zh": "直译：直接粘贴译文；审阅：先识别原文再翻译，由你选择替换或保留原文。",
    },
    "models.translate_into": {"en": "Into", "zh": "译成"},
    "models.mode_off": {"en": "Off", "zh": "关闭"},
    "models.mode_direct": {"en": "Direct", "zh": "直译"},
    "models.mode_review": {"en": "Review", "zh": "审阅"},
    # Translator status row
    "models.translator.missing": {
        "en": "Translation model not downloaded.",
        "zh": "翻译模型未下载。",
    },
    "models.translator.loading": {
        "en": "Loading translation model…",
        "zh": "正在加载翻译模型…",
    },
    "models.translator.downloading": {
        "en": "Downloading translation model… this can take a while.",
        "zh": "正在下载翻译模型…可能需要一段时间。",
    },
    "models.translator.ready": {
        "en": "Translation model ready.",
        "zh": "翻译模型已就绪。",
    },
    "models.translator.on_demand": {
        "en": "Loads when needed; frees memory after 3 minutes idle.",
        "zh": "需要时加载，空闲 3 分钟后释放内存。",
    },
    "models.translator.worker_stopped": {
        "en": "Translation worker stopped; try again",
        "zh": "翻译工作进程已停止，请重试",
    },
    "models.translator.error": {
        "en": "Translation model failed to load.",
        "zh": "翻译模型加载失败。",
    },
    # Variant row buttons / labels
    "models.recommended": {"en": "Recommended", "zh": "推荐"},
    "models.languages": {"en": "languages", "zh": "种语言"},
    "models.hotwords_supported": {"en": "Hotwords", "zh": "支持热词"},
    "models.variants_available": {
        "en": "{n} variants available",
        "zh": "可用变体 {n} 个",
    },
    "models.btn.activate": {"en": "Use", "zh": "使用"},
    "models.moss.labels": {
        "en": "Speaker labels in dictation",
        "zh": "听写时保留说话人标签",
    },
    "models.moss.labels_desc": {
        "en": "Prefix turns with S01:/S02: when 2+ speakers are detected. Solo speech stays plain.",
        "zh": "检测到 2 人以上说话时按 S01:/S02: 分行输出；单人语音保持纯文本。",
    },
    "models.btn.active": {"en": "In use", "zh": "使用中"},
    "models.btn.translator": {"en": "✓ Translator", "zh": "✓ 翻译器"},
    "models.btn.loading": {"en": "Loading…", "zh": "加载中…"},
    "models.btn.download": {"en": "Download", "zh": "下载"},
    "models.btn.coming_soon": {"en": "Coming Soon", "zh": "即将推出"},
    "models.btn.needs_apple_silicon": {
        "en": "Needs Apple Silicon",
        "zh": "需要 Apple Silicon",
    },
    "models.btn.needs_nvidia": {"en": "Needs NVIDIA GPU", "zh": "需要 NVIDIA GPU"},
    "models.btn.direct_uses_seamless": {
        "en": "Direct uses SeamlessM4T",
        "zh": "直译需 SeamlessM4T",
    },
    "models.btn.direct_review_only": {
        "en": "Direct / Review only",
        "zh": "仅直译 / 审阅模式",
    },
    "models.review_needs_asr": {
        "en": "Review mode needs an active ASR model. "
              "Activate Qwen3-ASR or SenseVoice below.",
        "zh": "审阅模式需要先激活一个 ASR 模型，请在下方激活 Qwen3-ASR 或 SenseVoice。",
    },

    # ── Hotwords ────────────────────────────────────────────────────
    "hotwords.title": {"en": "Hotwords", "zh": "热词"},
    "hotwords.desc": {
        "en": "Add terms the model should favor when transcribing.",
        "zh": "添加转录时需要优先识别的词汇。",
    },
    "hotwords.add": {"en": "Add", "zh": "添加"},
    "hotwords.placeholder": {"en": "Type a word and press Add",
                              "zh": "输入词汇后点击添加"},
    "hotwords.add_word": {"en": "Add Word", "zh": "添加词汇"},
    "hotwords.add_hint": {
        "en": "Press Enter or click Add. Words are saved automatically.",
        "zh": "按回车或点击添加，词汇会自动保存。",
    },
    "hotwords.custom_vocab": {"en": "Custom Vocabulary", "zh": "自定义词汇表"},
    "hotwords.empty": {
        "en": "No hotwords added yet. Add words above to get started.",
        "zh": "还没有热词，请在上方添加。",
    },
    "hotwords.count": {"en": "{n} words", "zh": "{n} 个词"},

    # ── Settings ────────────────────────────────────────────────────
    "settings.title": {"en": "Settings", "zh": "设置"},
    "settings.tab_general": {"en": "General", "zh": "通用"},
    "settings.tab_transcription": {"en": "Transcription", "zh": "转录"},
    "settings.tab_hotkey": {"en": "Hotkey", "zh": "快捷键"},
    "settings.tab_audio": {"en": "Audio", "zh": "音频"},
    "settings.tab_advanced": {"en": "Advanced", "zh": "高级"},
    "settings.tab_translation": {"en": "Translation", "zh": "翻译"},
    "settings.translation.title": {"en": "Speech Translation", "zh": "语音翻译"},
    "settings.translation.desc": {
        "en": "Speak in any supported language; output text is translated to your target language. Requires SeamlessM4T v2 model.",
        "zh": "用任何支持的语言说话，输出文本会翻译为目标语言。需要下载 SeamlessM4T v2 模型。",
    },
    "settings.translation.target": {"en": "Translate to", "zh": "翻译为"},
    "settings.translation.off": {"en": "Off (pure transcription)", "zh": "关闭（纯转录）"},
    "settings.translation.mode": {"en": "Mode", "zh": "模式"},
    "settings.translation.mode_direct": {
        "en": "Direct (replace text)",
        "zh": "直接（替换文本）",
    },
    "settings.translation.mode_review": {
        "en": "Review (popup confirm)",
        "zh": "确认（弹窗预览）",
    },
    "settings.translation.mode_desc": {
        "en": "Direct: replaces text immediately. Review: pastes original first, shows a popup with the translation; click Replace to swap.",
        "zh": "直接：直接替换文字。确认：先粘贴原文，弹窗显示译文；点击「替换」可切换到译文。",
    },

    # ── Translation Review popup ────────────────────────────────────
    "review.title": {"en": "Translation: {lang}", "zh": "翻译为：{lang}"},
    "review.original": {"en": "Original", "zh": "原文"},
    "review.translated": {"en": "Translated", "zh": "译文"},
    "review.keep": {"en": "Keep", "zh": "保留"},
    "review.replace": {"en": "Replace", "zh": "替换"},
    "review.translating": {"en": "TRANSLATING…", "zh": "翻译中…"},
    "review.translation_label": {"en": "TRANSLATION", "zh": "译文"},
    "review.rewriting": {"en": "CORRECTING…", "zh": "修正中…"},
    "review.rewrite_label": {"en": "GRAMMAR FIX", "zh": "语法修正"},
    "settings.translation.review_needs_asr": {
        "en": "Review mode needs an active ASR model. Activate Qwen3-ASR or SenseVoice in the Models page first.",
        "zh": "Review 模式需要先在 Models 页面激活一个 ASR 模型（Qwen3-ASR 或 SenseVoice）。",
    },

    "settings.language": {"en": "Language", "zh": "语言"},
    "settings.language_desc": {
        "en": "Interface language (restart required).",
        "zh": "界面语言（需重启生效）。",
    },
    "settings.theme": {"en": "Appearance", "zh": "外观"},
    "settings.theme_desc": {
        "en": "Match the Mac's appearance, or always use one.",
        "zh": "跟着这台 Mac 变，或者固定一种。",
    },
    "settings.theme_system": {"en": "System", "zh": "跟随系统"},
    "settings.theme_dark": {"en": "Dark", "zh": "深色"},
    "settings.theme_light": {"en": "Light", "zh": "浅色"},

    "settings.launch_at_startup": {"en": "Launch at startup", "zh": "开机自启"},
    "settings.launch_at_startup_desc": {
        "en": "Start ThunderTalk when you log in.",
        "zh": "登录时自动启动 ThunderTalk。",
    },
    "settings.show_in_dock": {"en": "Show in Dock", "zh": "在程序坞显示"},
    "settings.show_in_dock_desc": {
        "en": "Display icon in the macOS Dock (restart required).",
        "zh": "在 macOS 程序坞显示图标（需重启生效）。",
    },

    "settings.hotkey": {"en": "Hotkey", "zh": "快捷键"},
    "settings.hotkey_desc": {
        "en": "Global key to start and stop recording. Press Esc while dictating to cancel without inserting anything.",
        "zh": "用于全局启停录音的按键。听写时按 Esc 可取消，不插入任何文字。",
    },
    "settings.press_mode": {"en": "Press mode", "zh": "按键模式"},
    "settings.press_mode_desc": {
        "en": "Toggle = press to start, press to stop. Hold = press and hold while speaking.",
        "zh": "切换 = 按一次开始，再按停止。长按 = 按住说话。",
    },
    "settings.press_mode_toggle": {"en": "Toggle", "zh": "切换"},
    "settings.press_mode_hold": {"en": "Hold", "zh": "长按"},

    "settings.microphone": {"en": "Microphone", "zh": "麦克风"},
    "overlay.audio_unavailable": {"en": "Could not mute speakers", "zh": "无法静音扬声器"},
    "settings.mute_speakers": {"en": "Mute speakers while recording", "zh": "录音时静音扬声器"},
    "settings.mute_speakers_desc": {
        "en": "Prevents the mic from picking up playback. Volume changes during recording are kept.",
        "zh": "防止麦克风拾取扬声器声音。录音期间的音量调整会被保留。",
    },

    "settings.transcription_language": {"en": "Transcription language", "zh": "转录语言"},
    "settings.transcription_language_desc": {
        "en": "Language the model should expect.",
        "zh": "模型要识别的语言。",
    },
    "settings.auto": {"en": "Auto", "zh": "自动"},
    "settings.english": {"en": "English", "zh": "英文"},
    "settings.chinese": {"en": "Chinese", "zh": "中文"},

    "settings.log_enabled": {"en": "Log to file", "zh": "写入日志文件"},
    "settings.log_enabled_desc": {
        "en": "Save logs to ~/.thundertalk/thundertalk.log for debugging.",
        "zh": "将日志保存到 ~/.thundertalk/thundertalk.log 用于调试。",
    },

    # ── Settings page sections / fields ─────────────────────────────
    "settings.section.activation_hotkey": {
        "en": "Activation hotkey", "zh": "激活快捷键",
    },
    "settings.section.activation_mode": {
        "en": "Activation Mode", "zh": "激活模式",
    },
    "settings.section.activation_mode_desc": {
        "en": "Toggle: press to start, press again to stop. Hold: record while the key is held, release to finish. "
              "A modifier key such as Left ⌥ toggles when you let go, so shortcuts like ⌥Tab or ⌥-click don't start a recording.",
        "zh": "切换：按一次开始，再按一次结束。按住：按住时录音，松开结束。"
              "用 Left ⌥ 这类修饰键时，松开才切换，⌥Tab、⌥+点击等组合不会开始录音。",
    },
    "settings.section.input_device": {"en": "Input Device", "zh": "输入设备"},
    "settings.section.recording": {"en": "Recording", "zh": "录音"},
    "settings.section.language": {"en": "Language", "zh": "语言"},
    "settings.section.output": {"en": "Output", "zh": "输出"},
    "settings.section.appearance": {"en": "Appearance", "zh": "外观"},
    "settings.section.startup": {"en": "Startup", "zh": "启动"},
    "settings.section.logs": {"en": "Logs", "zh": "日志"},
    "settings.section.performance": {"en": "Performance", "zh": "性能"},
    "settings.memory.label": {"en": "Memory profile", "zh": "内存模式"},
    "settings.memory.desc": {
        "en": "High keeps a 4096-token KV cache and full thread count for the longest possible single utterances; Low caps at 1024 tokens / 4 threads and saves ≈ 3 GB RAM. Takes effect on next app launch.",
        "zh": "高质量保留 4096 个 token 的 KV 缓存与全部推理线程，支持最长的单次录音；省内存档限制为 1024 token / 4 线程，可省 3 GB 左右内存。下次启动应用时生效。",
    },
    "settings.memory.high": {"en": "High (default)", "zh": "高质量（默认）"},
    "settings.memory.low": {"en": "Low (≈ 3 GB less RAM)", "zh": "省内存（少占 ~3 GB）"},
    "settings.memory.restart_hint": {
        "en": "Setting saved. Restart ThunderTalk for the new profile to take effect.",
        "zh": "已保存，下次启动 ThunderTalk 时生效。",
    },
    "settings.mode.toggle_click": {"en": "Toggle (Click)", "zh": "切换（点击）"},
    "shortcut.paste": {"en": "Paste last dictation", "zh": "粘贴上次听写"},
    "shortcut.set": {"en": "Set shortcut", "zh": "点击设置快捷键"},
    "shortcut.help": {"en": "How to use", "zh": "怎么用"},
    "shortcut.paste.desc": {"en": "Missed a paste? Insert the last dictation again and keep your clipboard.",
                            "zh": "刚才没贴上？把上一次听写再粘贴一遍，保留原剪贴板。"},
    "shortcut.paste.help": {
        "en": "1. Click the box on the right and press a shortcut, for example Option + Shift + V.\n2. Click where you want the text and press that shortcut. No need to dictate again.\n3. Setting a shortcut for the first time turns off Save to Clipboard. Turn it back on below if you prefer. Click × to clear the shortcut.",
        "zh": "1. 点右侧的按键框，同时按下你想用的组合键，例如 ⌥ + ⇧ + V。\n2. 把光标放到要输入的地方，按刚设好的组合键，就能贴上次听写的文字，不用重说。\n3. 首次设置会关掉下方的「保存到剪贴板」，你可以随时再打开。点 × 可清除快捷键。"},
    "shortcut.unavailable": {"en": "Check Accessibility", "zh": "请检查辅助功能权限"},
    "shortcut.clipboard.both": {"en": "After dictation, both ⌘V and {key} paste the dictation. Turn this off to keep what you copied.",
                                "zh": "听写后，⌘V 和 {key} 都会粘贴听写内容。关闭后可保留原剪贴板。"},
    "shortcut.clipboard.separate": {"en": "⌘V pastes what you copied. {key} pastes your last dictation.",
                                    "zh": "⌘V 粘贴你复制的内容，{key} 粘贴上次听写。"},
    "shortcut.clipboard.saved": {"en": "After dictation, ⌘V pastes your dictation in place of what you copied.",
                                 "zh": "听写后，⌘V 会粘贴听写文字，覆盖之前复制的内容。"},
    "shortcut.clipboard.original": {"en": "⌘V still pastes what you copied before dictating.",
                                    "zh": "听写后，⌘V 仍然粘贴你之前复制的内容。"},
    "shortcut.clear": {"en": "Remove shortcut", "zh": "清除快捷键"},
    "shortcut.conflict": {"en": "Already used for paste", "zh": "与粘贴快捷键冲突"},
    "shortcut.invalid": {"en": "Try another shortcut", "zh": "请换一个组合键"},
    "shortcut.return": {"en": "Paste and press Return", "zh": "回车结束并发送"},
    "shortcut.return.desc": {"en": "During dictation, Return pastes the text and sends one Return keystroke. This can run commands in a terminal.",
                             "zh": "录音时按回车，粘贴后再自动按一次回车。终端里可能会执行命令。"},
    "shortcut.return.help": {
        "en": "Start dictation, speak, then press Enter or Return. ThunderTalk pastes the text and presses Return once. Chat apps may send your draft, editors may add a line, and terminals may run a command. If the paste cannot be detected, check the text and send manually. Use the usual dictation shortcut to paste only. Esc cancels.",
        "zh": "按听写快捷键开始说话，说完按 Enter 或 Return。ThunderTalk 会粘贴文字，再模拟一次回车。聊天框里可能会发送整条草稿，编辑器里通常会换行，终端里可能会执行命令。未检测到粘贴时，请核对文字后手动发送。只想粘贴就用原听写快捷键结束，取消按 Esc。"},
    "shortcut.empty": {"en": "No dictation to paste", "zh": "暂无可粘贴的听写"},
    "shortcut.skipped": {"en": "Not pasted. Find the text in History.", "zh": "未粘贴，可从历史记录找回"},
    "shortcut.manual": {"en": "Press Return yourself to send", "zh": "请自行按回车发送"},
    "shortcut.permission": {"en": "Allow Accessibility for shortcuts in System Settings", "zh": "请在系统设置中允许辅助功能权限"},
    "settings.mode.hold_record": {"en": "Hold to Record", "zh": "按住录音"},
    "settings.hold_delay": {"en": "Hold Before Recording", "zh": "按住多久开始录音"},
    "settings.hold_delay_desc": {
        "en": "Recording starts once the hotkey has been held this long. Quick taps and shortcuts like ⌃C are ignored.",
        "zh": "按住快捷键达到这个时长才开始录音。快速轻点或 ⌃C 这类组合键都不会触发。",
    },
    "settings.hold_delay.value": {"en": "{s:g} s", "zh": "{s:g} 秒"},
    "settings.hold_delay.custom": {"en": "Custom…", "zh": "自定义…"},
    "settings.hold_delay.unit": {"en": " s", "zh": " 秒"},
    "settings.mic.auto": {
        "en": "Auto (System Default)", "zh": "自动（系统默认）",
    },
    "settings.mic.auto_now": {"en": "Auto (now: {mic})", "zh": "自动（当前：{mic}）"},
    "settings.mic.label": {"en": "Microphone", "zh": "麦克风"},
    "settings.mic.desc": {
        "en": "Select recording device. Auto follows the macOS default, and skips the MacBook mic while the lid is closed.",
        "zh": "选择录音设备。自动模式跟随系统默认，合盖时跳过 MacBook 内置麦克风。",
    },
    "settings.mute.label": {
        "en": "Mute Speakers During Recording", "zh": "录音时静音扬声器",
    },
    "settings.mute.desc": {
        "en": "Automatically mute system speakers to avoid feedback from playback.",
        "zh": "录音时自动静音系统扬声器，防止扬声器声音被麦克风拾取。",
    },
    "settings.recording_volume.label": {"en": "Playback During Recording", "zh": "录音时的播放音量"},
    "settings.recording_volume.desc": {
        "en": "Playback is muted by default. Choose a percentage to keep some sound while recording.",
        "zh": "默认完全静音。也可以选择保留当前播放音量的比例，录音结束后恢复。",
    },
    "settings.recording_volume.mute": {"en": "Mute", "zh": "静音"},
    "settings.recording_volume.unchanged": {"en": "Unchanged", "zh": "保持不变"},
    "settings.recog.label": {
        "en": "Recognition Language", "zh": "识别语言",
    },
    "settings.recog.desc": {
        "en": "Force a specific language or let the model auto-detect.",
        "zh": "指定识别语言，或让模型自动检测。",
    },
    "settings.recog.auto": {"en": "Auto Detect", "zh": "自动检测"},
    "settings.recog.en": {"en": "English", "zh": "英文"},
    "settings.recog.zh": {"en": "Chinese", "zh": "中文"},
    "settings.recog.ja": {"en": "Japanese", "zh": "日文"},
    "settings.recog.ko": {"en": "Korean", "zh": "韩文"},
    "settings.recog.es": {"en": "Spanish", "zh": "西班牙文"},
    "settings.recog.fr": {"en": "French", "zh": "法文"},
    "settings.recog.de": {"en": "German", "zh": "德文"},
    "settings.recog.ar": {"en": "Arabic", "zh": "阿拉伯文"},
    "settings.recog.hi": {"en": "Hindi", "zh": "印地文"},
    "settings.recog.it": {"en": "Italian", "zh": "意大利文"},
    "settings.recog.pt": {"en": "Portuguese", "zh": "葡萄牙文"},
    "settings.recog.ru": {"en": "Russian", "zh": "俄文"},
    "settings.recog.nl": {"en": "Dutch", "zh": "荷兰文"},
    "settings.recog.tr": {"en": "Turkish", "zh": "土耳其文"},
    "settings.clipboard.label": {
        "en": "Save to Clipboard", "zh": "保存到剪贴板",
    },
    "settings.clipboard.desc": {
        "en": "Keep transcribed text on the clipboard after pasting. When off, restore the previous clipboard; on macOS, also request exclusion from clipboard history.",
        "zh": "粘贴后将转录文字保留在剪贴板。关闭后恢复原内容；在 macOS 上还会请求不记录到剪贴板历史。",
    },
    "settings.my_voice.label": {"en": "Only my voice", "zh": "只识别我的声音"},
    "settings.my_voice.desc": {
        "en": "When people near you talk too (a train, an open office), only your words are written. "
              "Your voiceprint is made from your own voice and stays on this Mac. "
              "Turn it off to dictate someone else's words or a recording you play.",
        "zh": "身边有人说话时（火车上、开放办公室），只写下你说的话。声纹只用你自己的声音建立，只保存在这台 Mac 上。"
              "要听写别人说的话或外放的录音时，先关掉它。",
    },
    "settings.my_voice.building": {"en": "Making your voiceprint from your recordings…", "zh": "正在用你的录音建立声纹…"},
    "settings.my_voice.ready": {"en": "Voiceprint ready (from about {s} s of your voice)",
                                "zh": "声纹已就绪（来自约 {s} 秒你的声音）"},
    "settings.my_voice.learning": {"en": "Learning your voice: about {s} s more of dictation and it starts working",
                                   "zh": "正在学习你的声音：再听写约 {s} 秒就开始生效"},
    "settings.my_voice.none": {"en": "No voiceprint yet. Record a short text now, or it is learned from your next dictations.",
                               "zh": "还没有声纹。现在读一段话就能建好，或者从你接下来的听写中慢慢学。"},
    "settings.my_voice.download": {"en": "Downloading the voice model ({mb} MB)…", "zh": "正在下载声纹模型（{mb} MB）…"},
    "settings.my_voice.download_failed": {"en": "Could not download the voice model; it is tried again at the next dictation",
                                          "zh": "声纹模型没能下载，下次听写时会再试"},
    "settings.my_voice.no_extract": {
        "en": "People talking at the same time as you are not separated yet: that model has not downloaded. It is tried again at the next dictation.",
        "zh": "暂时分不开和你同时说话的人：分离模型还没下载好，下次听写时会再试。"},
    "settings.my_voice.labels": {"en": "Not applied now: your dictation model writes down every speaker (speaker labels are on)",
                                 "zh": "当前不生效：你的听写模型开着「说话人标签」，会记下每一位说话人"},
    "settings.my_voice.rebuild": {"en": "Rebuild from my recordings", "zh": "从我的录音重建"},
    "settings.my_voice.delete": {"en": "Delete voiceprint", "zh": "删除声纹"},
    "settings.fast_finish.label": {"en": "Fast finish", "zh": "快速出字"},
    "settings.fast_finish.desc": {
        "en": "ThunderTalk already recognizes what you have said while you keep talking, so the wait after you "
              "stop does not grow with the length of the dictation. With this on, it works in shorter pieces: "
              "the text arrives a little sooner (about 0.3 s instead of 0.5 s after you stop), and each piece is "
              "recognized with less context, which can cost a little accuracy. Local models only.",
        "zh": "ThunderTalk 本来就会在你说话的同时识别已经说完的部分，所以停下后的等待不会随时长变长。"
              "打开后改用更短的片段：出字再快一点（停下后约 0.3 秒，原来约 0.5 秒），"
              "但每段参考的上下文更少，准确率可能略低。仅本地模型。",
    },
    "settings.bar.label": {"en": "Dictation bar position", "zh": "听写条位置"},
    "settings.bar.desc": {
        "en": "Top or bottom of the screen, or drag the bar to where you want it while it is showing: "
              "it stays there. Choose Top or Bottom to put it back.",
        "zh": "屏幕顶部或底部；也可以在听写条出现时直接把它拖到想要的位置，之后就停在那里。选回顶部或底部即可复位。",
    },
    "settings.bar.top": {"en": "Top", "zh": "顶部"},
    "settings.bar.bottom": {"en": "Bottom", "zh": "底部"},
    "settings.bar.custom": {"en": "Where I put it", "zh": "我拖到的位置"},
    "settings.bar_follow.label": {"en": "Bar follows the display you type on", "zh": "听写条跟随正在输入的屏幕"},
    "settings.bar_follow.desc": {
        "en": "With several displays, show the bar on the one that holds the window you are dictating into. "
              "Off: always on the main display.",
        "zh": "多个显示器时，听写条出现在你正在输入的窗口所在的那块屏幕上。关闭后固定在主显示器。",
    },
    "settings.live_preview.label": {
        "en": "Live Preview", "zh": "实时预览",
    },
    "settings.live_preview.desc": {
        "en": "Show the words recognized so far under the indicator while you speak. "
              "The pasted text is recognized separately, in longer pieces with more context. With a cloud model "
              "the preview is that model's own text: each stretch of speech is sent once while you talk, "
              "so the final arrives almost as soon as you stop, at no extra cost.",
        "zh": "说话时在录音指示条下方显示已识别的文字。粘贴的文字是另外按更长的片段、带更多上下文识别的。"
              "使用云端模型时，预览就是该云端模型的结果：边说边把每段话发送一次，"
              "松开后几乎立刻出结果，不额外计费。",
    },
    "settings.tidy.label": {"en": "Remove fillers and restarts", "zh": "去掉语气词和重复"},
    "settings.tidy.desc": {
        "en": "Drop “um”, “uh”, “呃” and phrases you restart (“你可以你可以你可以”) from dictated text. "
              "Studio transcripts stay word for word.",
        "zh": "从听写结果中去掉“呃”“嗯”“um”等语气词和重复起头（“你可以你可以你可以”）。Studio 转写保持逐字。",
    },
    "settings.keep_recent_recordings.label": {
        "en": "Keep recent recordings", "zh": "保留最近录音",
    },
    "settings.keep_recent_recordings.desc": {
        "en": "Also keep the audio of the last 20 dictations on this Mac (History always keeps the text). The last 20 failed or preview-recovered takes are kept for retry either way.",
        "zh": "额外在本机保留最近 20 次听写的音频（历史记录始终保留文字）。最近 20 次识别失败或从预览恢复的录音无论如何都会保留，以便重试。",
    },
    "settings.llm_rewrite.label": {
        "en": "Grammar Correction", "zh": "语法修正",
    },
    "settings.llm_rewrite.desc": {
        "en": "Use a local LLM to silently fix grammar and punctuation after transcription.",
        "zh": "转录后用本地小模型静默修正语法与标点，不影响粘贴速度。",
    },
    "settings.llm_rewrite.model_label": {
        "en": "Correction Model", "zh": "修正模型",
    },
    "settings.llm_rewrite.model_hint": {
        "en": "HuggingFace model ID (mlx-community/Qwen2.5-*-Instruct-*bit recommended)",
        "zh": "HuggingFace 模型 ID，推荐 mlx-community/Qwen2.5-*-Instruct-*bit",
    },
    "settings.startup.launch.label": {
        "en": "Launch at Login", "zh": "登录时启动",
    },
    "settings.startup.launch.desc": {
        "en": "ThunderTalk will start automatically when you log in.",
        "zh": "登录系统时自动启动 ThunderTalk。",
    },
    "settings.startup.silent.label": {
        "en": "Silent launch", "zh": "静默启动",
    },
    "settings.startup.silent.desc": {
        "en": "At login it stays in the menu bar, no window. Opening it yourself always shows the window.",
        "zh": "开机自动启动时只待在状态栏，不弹窗口；你自己打开时照常显示。",
    },
    "settings.close.label": {"en": "When I close the window", "zh": "关闭窗口后"},
    "settings.close.desc": {
        "en": "Dictation keeps working in the background. If the menu bar has no room for the icon, the Dock icon stays.",
        "zh": "听写在后台照常可用。菜单栏放不下图标时，会自动保留程序坞图标。",
    },
    "settings.close.menu_bar": {"en": "Keep in the menu bar", "zh": "留在菜单栏"},
    "settings.close.dock": {"en": "Keep in menu bar and Dock", "zh": "留在菜单栏和程序坞"},
    "settings.close.quit": {"en": "Quit ThunderTalk", "zh": "退出 ThunderTalk"},
    "settings.diag.label": {"en": "Export Diagnostics", "zh": "导出诊断信息"},
    "settings.diag.desc": {
        "en": "Crash reports, logs and this Mac's model in one zip on the Desktop. No text or recordings. Nothing is sent.",
        "zh": "把崩溃报告、日志和电脑型号打成一个压缩包放到桌面。不含文字和录音，也不会自动发送。",
    },
    "settings.diag.go": {"en": "Export", "zh": "导出"},
    "settings.diag.done": {"en": "Saved to Desktop", "zh": "已存到桌面"},
    "settings.diag.failed": {"en": "Could not save", "zh": "没能保存"},
    "settings.logs.enable.label": {
        "en": "Enable Logging", "zh": "启用日志",
    },
    "settings.logs.enable.desc": {
        "en": "Notes crashes and freezes on this Mac. Never what you said. Takes effect at the next start.",
        "zh": "在这台电脑上记下崩溃和卡顿，不记你说的内容。重启应用后生效。",
    },
    "settings.logs.dir": {"en": "Data Directory", "zh": "数据目录"},
    "settings.logs.open": {"en": "Open Folder", "zh": "打开文件夹"},
    "settings.hotkey.click_to_change": {
        "en": "✏ Click to change", "zh": "✏ 点击修改",
    },
    "settings.hotkey.press_keys": {"en": "Press keys…", "zh": "按下按键…"},

    # ── About page — update flow ────────────────────────────────────
    "about.update.checking": {
        "en": "Checking for updates…",
        "zh": "正在检查更新…",
    },
    "about.update.up_to_date": {
        "en": "You're on the latest version.",
        "zh": "当前已是最新版本。",
    },
    "about.update.available": {
        "en": "Update available: v{version}",
        "zh": "发现新版本：v{version}",
    },
    "about.update.notes_link": {
        "en": "Release notes",
        "zh": "发布说明",
    },
    "about.update.download": {
        "en": "Download Update",
        "zh": "下载更新",
    },
    "about.update.downloading": {
        "en": "Downloading… {pct}%",
        "zh": "下载中…  {pct}%",
    },
    "about.update.download_failed": {
        "en": "Download failed. Try again, or download manually from Releases.",
        "zh": "下载失败，请稍后重试或前往 Releases 手动下载。",
    },
    "about.update.install_restart": {
        "en": "Install & Restart",
        "zh": "安装并重启",
    },
    "about.update.preparing": {
        "en": "Preparing the update…",
        "zh": "正在准备更新…",
    },
    "about.update.installing": {
        "en": "Installing — ThunderTalk will relaunch in a moment.",
        "zh": "正在安装，ThunderTalk 将自动重启。",
    },
    "about.update.dev_mode": {
        "en": "Auto-update disabled (running from source).",
        "zh": "开发模式：自动更新已禁用。",
    },
    "about.update.check_failed": {
        "en": "Couldn't reach GitHub. Check your network and try again.",
        "zh": "无法连接 GitHub，请检查网络后重试。",
    },


    # Post-update permission hint — shown ONCE on first launch
    # after the version on disk changes. Ad-hoc code signing
    # changes the cdhash on every build, which resets macOS
    # permission grants tied to the old bundle.
    "post_update.title": {
        "en": "Updated to ThunderTalk v{version}",
        "zh": "已更新到 ThunderTalk v{version}",
    },
    "post_update.body": {
        "en": (
            "macOS may have cleared this version's permissions "
            "because the app signature changed.\n\n"
            "If the hotkey doesn't trigger recording or you see "
            "\"no audio\", open System Settings → Privacy & "
            "Security and:\n"
            "  • Remove the old ThunderTalk entry under "
            "Accessibility, then re-add this one.\n"
            "  • Re-grant Microphone access on the next recording "
            "attempt."
        ),
        "zh": (
            "由于应用签名变化，macOS 可能已经清除了上一版的权限授权。\n\n"
            "如果按下快捷键没反应或者录音报 \"no audio\"，"
            "请打开「系统设置」→「隐私与安全性」：\n"
            "  • 在「辅助功能」里删掉旧的 ThunderTalk 条目，"
            "再把当前这个版本添加进去。\n"
            "  • 下次录音时按提示重新授予「麦克风」权限。"
        ),
    },
    "post_update.open_settings": {
        "en": "Open System Settings",
        "zh": "打开系统设置",
    },
    "post_update.dismiss": {
        "en": "Got it",
        "zh": "知道了",
    },

    # ── About page ──────────────────────────────────────────────────
    "about.tagline": {
        "en": "« Lightning-fast, privacy-first voice-to-text »",
        "zh": "« 极速本地化、隐私优先的语音转文字 »",
    },
    "about.check_updates": {"en": "Check for Updates", "zh": "检查更新"},
    "about.website": {"en": "Website", "zh": "官网"},
    "about.report_issue": {"en": "Report Issue", "zh": "反馈问题"},
    "about.license": {"en": "License", "zh": "许可证"},
    "about.copyright": {
        "en": "© 2024–2026 realAllenSong · AGPL-3.0",
        "zh": "© 2024–2026 realAllenSong · AGPL-3.0",
    },

    # ── Tray ────────────────────────────────────────────────────────
    "tray.open": {"en": "Open Settings", "zh": "打开设置"},
    "tray.quit": {"en": "Quit", "zh": "退出"},

    # ── Overlay ─────────────────────────────────────────────────────
    "overlay.listening": {"en": "Listening…", "zh": "正在聆听…"},
    "overlay.cancelled": {"en": "Cancelled · not inserted, text kept in History", "zh": "已取消 · 未插入，文字留在历史记录里"},
    "overlay.transcribing": {"en": "Transcribing…", "zh": "正在转写…"},

    # ── Capture ─────────────────────────────────────────────────────
    "capture.press_key": {"en": "Press any key…", "zh": "按任意键…"},
    "capture.change": {"en": "Change", "zh": "更改"},
    "capture.cancel": {"en": "Cancel", "zh": "取消"},
}


# UI v2 strings live in their own module to keep this table reviewable.
from thundertalk.core.i18n_extra import EXTRA as _EXTRA  # noqa: E402
from thundertalk.core.i18n_studio import STUDIO as _STUDIO  # noqa: E402
from thundertalk.core.i18n_sound import SOUND as _SOUND  # noqa: E402

from thundertalk.core.i18n_cleanup import CLEANUP as _CLEANUP  # noqa: E402

from thundertalk.core.i18n_models import MODELS as _MODELS  # noqa: E402
from thundertalk.core.i18n_apple import APPLE as _APPLE  # noqa: E402

_STRINGS.update(_MODELS)
_STRINGS.update(_APPLE)
_STRINGS.update(_CLEANUP)
_STRINGS.update(_EXTRA)
_STRINGS.update(_STUDIO)
_STRINGS.update(_SOUND)


def t(key: str) -> str:
    entry = _STRINGS.get(key)
    if not entry:
        return key
    return entry.get(LANG) or entry.get("en") or key
