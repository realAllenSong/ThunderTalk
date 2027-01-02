"""UI v2 strings (sidebar status, home hero, onboarding, toasts, overlay).

Merged into ``i18n._STRINGS`` at import time so ``t("key")`` finds them.
Keep {placeholders} identical across languages.
"""

from __future__ import annotations

EXTRA: dict[str, dict[str, str]] = {
    "runtime.required": {"en": "PyTorch component download needed ({size} MB), shared by translation and IndexTTS. Restart after installation.", "zh": "需要下载 PyTorch 组件（{size} MB），翻译与 IndexTTS 共用。安装后请重启。"},
    "runtime.restart": {"en": "Component installed. Restart ThunderTalk to enable translation and IndexTTS.", "zh": "组件已安装。请重启 ThunderTalk 以启用翻译和 IndexTTS。"},
    "runtime.restart_short": {"en": "Restart needed", "zh": "需要重启"},
    "runtime.ready": {"en": "Component ready", "zh": "组件已就绪"},
    "runtime.unsupported": {"en": "This component requires Python 3.12 on Apple Silicon macOS.", "zh": "此组件需要 Apple Silicon macOS 和 Python 3.12。"},
    "runtime.verifying": {"en": "Verifying and installing {name}…", "zh": "正在验证并安装 {name}…"},
    "runtime.integrity": {"en": "Component checksum failed. Please download again.", "zh": "组件校验失败，请重新下载。"},
    # ── Sidebar status card ─────────────────────────────────────────
    "status.ready": {"en": "Ready", "zh": "已就绪"},
    "status.setup": {"en": "Setup needed", "zh": "需要设置"},
    "status.loading": {"en": "Loading model…", "zh": "正在加载模型…"},
    "status.error": {"en": "Model failed to load", "zh": "模型加载失败"},
    "status.listening": {"en": "Listening…", "zh": "正在聆听…"},
    "status.transcribing": {"en": "Transcribing…", "zh": "正在转写…"},
    "status.no_model": {"en": "No model installed", "zh": "尚未安装模型"},
    "status.to_dictate": {"en": "to dictate", "zh": "开始听写"},
    "status.tap_to_fix": {"en": "Click to choose a model", "zh": "点击选择模型"},

    # ── Home hero ───────────────────────────────────────────────────
    "home.hero.ready.title": {"en": "Ready to dictate", "zh": "随时可以听写"},
    "home.hero.ready.sub": {
        "en": "Press {key} in any app, speak, then press it again. Your words land right at the cursor.",
        "zh": "在任意应用里按 {key}，说话，再按一次结束。文字会直接出现在光标处。",
    },
    "home.hero.ready.sub.hold": {
        "en": "Hold {key} in any app while you speak, then release. Your words land right at the cursor.",
        "zh": "在任意应用里按住 {key} 说话，松开即结束。文字会直接出现在光标处。",
    },
    "home.hero.nomodel.title": {"en": "Download a model to get started", "zh": "下载一个模型，马上开始"},
    "home.hero.nomodel.sub": {
        "en": "ThunderTalk runs 100% on your device — your voice never leaves it. Pick a speech model; it takes about a minute.",
        "zh": "ThunderTalk 完全在本机运行，声音不会离开你的设备。选一个语音模型，大约一分钟就绪。",
    },
    "home.hero.nomodel.cta": {"en": "Choose a model", "zh": "选择模型"},
    "home.hero.loading.title": {"en": "Warming up your model…", "zh": "正在预热模型…"},
    "home.hero.loading.sub": {
        "en": "First load can take a few seconds. You can dictate as soon as this turns green.",
        "zh": "首次加载可能需要几秒。状态变绿后即可使用。",
    },
    "home.hero.error.title": {"en": "Couldn't load the model", "zh": "无法加载模型"},
    "home.hero.error.cta": {"en": "Open Models", "zh": "打开模型页"},
    "home.hero.rec.title": {"en": "Listening…", "zh": "正在聆听…"},
    "home.hero.rec.sub": {"en": "Press {key} again to finish.", "zh": "再按一次 {key} 结束。"},
    "home.hero.rec.sub.hold": {"en": "Release {key} to finish.", "zh": "松开 {key} 结束。"},
    "home.hero.trans.title": {"en": "Transcribing…", "zh": "正在转写…"},
    "home.hero.trans.sub": {"en": "Almost there.", "zh": "马上就好。"},
    "home.hero.try": {"en": "Try it in the box below", "zh": "在下方输入框里试一试"},

    # ── Home permissions banner ─────────────────────────────────────
    "home.perm.mic": {
        "en": "Microphone access is off — ThunderTalk can't hear you.",
        "zh": "麦克风权限未开启，ThunderTalk 听不到你的声音。",
    },
    "home.perm.mic_prompt": {
        "en": "ThunderTalk needs microphone access to hear you.",
        "zh": "ThunderTalk 需要麦克风权限才能听到你的声音。",
    },
    "home.perm.acc": {
        "en": "Accessibility access is off — ThunderTalk can't type text for you.",
        "zh": "辅助功能权限未开启，ThunderTalk 无法替你输入文字。",
    },
    "home.perm.fix": {"en": "Fix", "zh": "去开启"},

    # ── Home stats / history ────────────────────────────────────────
    "home.words": {"en": "Words dictated", "zh": "已听写字数"},
    "home.time_saved": {"en": "Est. time saved", "zh": "预计节省时间"},
    "home.time_saved.tip": {
        "en": "Compared with typing the same text at 40 words per minute.",
        "zh": "与以每分钟 40 字的速度打字相比。",
    },
    "home.search": {"en": "Search transcripts", "zh": "搜索转写记录"},
    "home.no_results": {"en": "No transcripts match “{q}”", "zh": "没有匹配“{q}”的记录"},
    "home.delete": {"en": "Delete", "zh": "删除"},
    "home.delete.confirm_title": {"en": "Delete this transcript?", "zh": "删除这条转写记录？"},
    "home.delete.confirm_body": {
        "en": "It will be removed from your history. This can't be undone from the app.",
        "zh": "它将从历史记录中移除，且无法在应用内恢复。",
    },
    "home.deleted": {"en": "Transcript deleted", "zh": "已删除该记录"},
    "home.copied_toast": {"en": "Copied to clipboard", "zh": "已复制到剪贴板"},
    "home.empty.title": {"en": "Your transcripts will appear here", "zh": "你的转写记录会显示在这里"},
    "home.empty.sub": {
        "en": "Nothing yet — say something and it shows up in seconds.",
        "zh": "还没有记录——说点什么，几秒后就会出现在这里。",
    },
    "home.show_more": {"en": "Show more", "zh": "展开"},
    "home.show_less": {"en": "Show less", "zh": "收起"},
    "home.min_short": {"en": "{m}m", "zh": "{m} 分钟"},
    "home.sec_short": {"en": "{s}s", "zh": "{s} 秒"},
    "home.hr_min_short": {"en": "{h}h {m}m", "zh": "{h} 小时 {m} 分"},

    # ── Toasts ──────────────────────────────────────────────────────
    "toast.model_ready": {"en": "{name} is ready", "zh": "{name} 已就绪"},
    "toast.model_failed": {"en": "Couldn't load the model", "zh": "模型加载失败"},
    "toast.download_failed": {"en": "Download failed", "zh": "下载失败"},
    "toast.hotkey_saved": {"en": "Hotkey set to {key}", "zh": "快捷键已设为 {key}"},
    "toast.hotword_added": {"en": "Added “{w}”", "zh": "已添加“{w}”"},
    "toast.hotword_learned": {"en": "Learned a new word: “{w}”", "zh": "学会了新词：“{w}”"},
    "toast.setup_done": {"en": "You're all set — happy dictating!", "zh": "全部就绪，尽情听写吧！"},

    # ── Overlay (was hard-coded English) ────────────────────────────
    "overlay.no_speech": {"en": "No speech detected", "zh": "没有检测到语音"},
    "overlay.too_short": {"en": "Too short", "zh": "录音太短"},
    "overlay.load_model": {"en": "Load a model first", "zh": "请先加载模型"},
    "overlay.no_model": {"en": "No model loaded", "zh": "尚未加载模型"},
    "overlay.mic_connecting": {"en": "Connecting mic (Esc to cancel)", "zh": "正在连接麦克风（Esc 取消）"},
    "overlay.mic_timeout": {"en": "Mic timed out. Pause audio capture and retry", "zh": "麦克风启动超时，请暂停其他音频采集后重试"},
    "overlay.mic_stuck.visualizer": {
        "en": "Try turning off Audio visualizer in Codex → General",
        "zh": "请尝试关闭 Codex 设置 → 通用 → Audio visualizer",
    },
    "overlay.mic_stuck.recovering": {"en": "Waiting for audio to recover…", "zh": "正在等待系统音频恢复…"},
    "overlay.mic_unavailable": {"en": "Mic unavailable", "zh": "麦克风不可用"},
    "overlay.mic_stuck.restarting": {
        "en": "The microphone got stuck. Restarting ThunderTalk…",
        "zh": "麦克风卡住了，正在重启 ThunderTalk…",
    },
    "overlay.mic_stuck.press": {
        "en": "The microphone got stuck. Press {key} to restart ThunderTalk",
        "zh": "麦克风卡住了，按 {key} 重启 ThunderTalk",
    },
    "overlay.mic_stuck.waiting": {
        "en": "Microphone stuck. ThunderTalk restarts when this job is done",
        "zh": "麦克风卡住了，手上的任务做完就重启 ThunderTalk",
    },
    "overlay.mic_stuck.again": {
        "en": "The microphone got stuck again. Unplug it or restart the Mac",
        "zh": "麦克风又卡住了，请重新插拔它，或重启这台 Mac",
    },
    "overlay.mic_stuck.reopen": {
        "en": "The microphone got stuck. Quit ThunderTalk and open it again",
        "zh": "麦克风卡住了，请退出 ThunderTalk 再打开",
    },
    "overlay.mic_stuck.back": {"en": "Restarted. You can dictate again", "zh": "已重启，可以继续听写了"},
    "overlay.mic_silent": {"en": "“{mic}” hears nothing", "zh": "「{mic}」没有声音"},
    "overlay.mic_silent.lid": {
        "en": "“{mic}” is off while the lid is closed",
        "zh": "「{mic}」没有声音：合盖时它不工作",
    },
    "overlay.mic_silent.hint": {
        "en": "No sound at all from “{mic}”. Is it muted? Pick another mic in Settings › Microphone.",
        "zh": "「{mic}」一直没有声音。检查一下是否静音，或到「设置 › 麦克风」换一个。",
    },
    "overlay.mic_silent.hint_lid": {
        "en": "“{mic}” is off while the lid is closed. Open the lid, or pick another mic in Settings › Microphone.",
        "zh": "「{mic}」没有声音：合盖时内置麦克风不工作。打开盖子，或到「设置 › 麦克风」选另一个。",
    },
    "overlay.no_translator": {"en": "Translation model not loaded", "zh": "翻译模型尚未加载"},
    "overlay.press_to_stop": {"en": "{key} to finish", "zh": "按 {key} 结束"},
    "overlay.done": {"en": "Pasted", "zh": "已粘贴"},
    "overlay.waiting_studio": {"en": "Waiting for Studio…", "zh": "正在等待工作室…"},
    "overlay.mic_denied": {
        "en": "Microphone access is off — see Home",
        "zh": "麦克风权限未开启，请查看主页",
    },

    # ── Models page ─────────────────────────────────────────────────
    "models.subtitle": {
        "en": "Pick the speech model that fits your machine. Everything runs locally.",
        "zh": "选择适合你设备的语音模型。所有识别都在本机完成。",
    },
    "models.subtitle.in_use": {
        "en": "Dictating with {name}. Everything runs on this Mac.",
        "zh": "正在使用 {name} 听写。所有识别都在本机完成。",
    },
    "models.best_for_you": {"en": "Recommended", "zh": "推荐"},
    "models.format_one": {"en": "1 format", "zh": "1 种格式"},
    "models.formats": {"en": "{n} formats", "zh": "{n} 种格式"},
    "models.hw.ram": {"en": "{gb} GB memory", "zh": "{gb} GB 内存"},
    "models.hw.mlx_ready": {"en": "models run on the Apple GPU (Metal / MLX)", "zh": "模型跑在 Apple GPU 上（Metal / MLX）"},
    "models.hw.cpu_mode": {"en": "CPU mode", "zh": "CPU 模式"},
    "models.hw.nvidia": {"en": "NVIDIA GPU", "zh": "NVIDIA GPU"},
    "models.cancel": {"en": "Cancel", "zh": "取消"},
    "models.cancelling": {"en": "Cancelling…", "zh": "正在取消…"},
    "models.downloading_pct": {"en": "Downloading… {pct}%", "zh": "下载中… {pct}%"},
    "models.connecting": {"en": "Connecting…", "zh": "正在连接…"},
    "models.extracting": {"en": "Extracting…", "zh": "正在解压…"},
    "models.downloaded": {"en": "{name} downloaded", "zh": "{name} 下载完成"},
    "models.download_failed": {"en": "Download failed: {err}", "zh": "下载失败：{err}"},
    "models.btn.resume": {"en": "Resume", "zh": "继续下载"},
    "models.partial": {"en": "{done} of {total} downloaded", "zh": "已下载 {done} / {total}"},
    "models.download_incomplete": {
        "en": "the download didn't finish. Check your connection and try again; what arrived is kept.",
        "zh": "下载没有完成。请检查网络后重试，已下载的部分会保留。",
    },
    "models.dismiss": {"en": "Dismiss", "zh": "关闭"},
    "models.big_download_title": {"en": "Large download", "zh": "较大的下载"},
    "models.big_download_body": {
        "en": "{name} is about {size}. Keep ThunderTalk open until it finishes — you can cancel any time.",
        "zh": "{name} 约 {size}。下载期间请保持 ThunderTalk 运行，随时可以取消。",
    },
    "models.big_download_go": {"en": "Download", "zh": "开始下载"},
    "models.delete_title": {"en": "Delete {name}?", "zh": "删除 {name}？"},
    "models.delete_body": {
        "en": "This removes the {variant} build and frees {size} on this Mac. "
              "You can download it again from this page any time.",
        "zh": "将删除 {variant} 版本，释放这台 Mac 上的 {size}。之后随时可以在这个页面重新下载。",
    },
    "models.deleted": {"en": "{name} deleted · {size} freed", "zh": "已删除 {name} · 释放了 {size}"},
    "models.delete_failed": {"en": "Couldn't delete {name}: {err}", "zh": "无法删除 {name}：{err}"},
    "models.delete.in_use": {
        "en": "Dictation is using this model. Switch to another one first.",
        "zh": "听写正在使用这个模型，请先换用其他模型。",
    },
    "models.delete.studio": {
        "en": "Studio is using this model. Pick another one in Studio first.",
        "zh": "工作室正在使用这个模型，请先在工作室里换一个。",
    },
    "models.delete.busy": {
        "en": "This model is working right now. Try again when it finishes.",
        "zh": "这个模型正在运行，等它结束后再删除。",
    },
    "models.delete.downloading": {"en": "Still downloading.", "zh": "仍在下载中。"},
    "models.delete.updating": {
        "en": "A newer version of this model is downloading. Try again when it finishes.",
        "zh": "这个模型的新版本正在下载，等它完成后再删除。",
    },

    "model.blurb.qwen3-asr-06b-mlx": {
        "en": "30 languages and 22 Chinese dialects.",
        "zh": "支持 30 种语言及 22 种中文方言。",
    },
    "model.blurb.qwen3-asr-06b-tuned-mlx": {
        # v4, the revision models.HF_REVISIONS pins (model card, "v4 results"); keep in step when the pin moves
        "en": "ThunderTalk's own fine-tune of Qwen3-ASR-0.6B, 8-bit: the most accurate and fastest dictation "
              "model here (fewer errors than the original, about 3× faster, 84% of names and technical terms written right).",
        "zh": "ThunderTalk 自己微调并 8 位量化的 Qwen3-ASR-0.6B：这里最准也最快的听写模型"
              "（错误比原版少，速度约为原版 3 倍，人名和技术名词 84% 能写对）。",
    },
    "model.blurb.qwen3-asr-06b-int8": {
        "en": "Runs on the CPU, at about the same speed as the GPU build.",
        "zh": "在 CPU 上运行，速度与 GPU 版相当。",
    },
    "model.blurb.qwen3-asr-17b-mlx": {
        "en": "Higher accuracy. Needs about 5 GB of free memory.",
        "zh": "精度更高，需要约 5 GB 可用内存。",
    },
    "model.blurb.parakeet-tdt-06b-v3-int8": {
        "en": "25 European languages, punctuation and casing built in.",
        "zh": "支持 25 种欧洲语言，自带标点与大小写。",
    },
    "model.blurb.parakeet-tdt-06b-v2-int8": {
        "en": "English only — the fastest and most accurate English model here.",
        "zh": "仅英文——这里速度最快、英文最准的模型。",
    },
    "model.blurb.sensevoice-small-int8": {
        "en": "Tiny and fast: Chinese, English, Japanese, Korean, Cantonese.",
        "zh": "小巧快速：中、英、日、韩、粤语。",
    },
    "model.blurb.moss-transcribe-diarize-mlx": {
        "en": "Multi-speaker transcription with speaker labels (see Studio).",
        "zh": "多人对话转写并标注说话人（见工作室）。",
    },
    "model.blurb.seamless-m4t-v2-large": {
        "en": "100+ source speech languages; translation targets vary by language.",
        "zh": "支持 100 多种源语音语言；翻译目标的支持范围有所不同。",
    },

    # ── Settings page ───────────────────────────────────────────────
    "settings.subtitle": {
        "en": "Tune how ThunderTalk listens, types and behaves.",
        "zh": "调整 ThunderTalk 如何聆听、输入与运行。",
    },
    "settings.hotkey.needs_modifier": {
        "en": "Add ⌘, ⌥, ⌃ or ⇧ — a bare key would trigger while you type.",
        "zh": "请加上 ⌘、⌥、⌃ 或 ⇧——单独的按键会在你打字时误触发。",
    },
    "settings.mic.rescan": {"en": "Rescan devices", "zh": "重新扫描设备"},

    # ── Hotwords page ───────────────────────────────────────────────
    "hotwords.unsupported": {
        "en": "The active model ({name}) doesn't use hotwords. Switch to a Qwen3-ASR model on the Models page to apply them.",
        "zh": "当前模型（{name}）不使用热词。请在“模型”页切换到 Qwen3-ASR 模型后再生效。",
    },
    "hotwords.remove": {"en": "Remove", "zh": "移除"},
    "hotwords.screen_title": {"en": "Names on screen", "zh": "屏幕上的名字"},
    "hotwords.screen_note": {
        "en": "A dictation reads the text already in the box you are typing into, on this "
              "Mac, and spells the names in it (products, people, projects) the way they are written there. It applies "
              "by itself when you add to a document or a long prompt; in an empty box it does nothing. For "
              "ThunderTalk ASR and the Qwen3 MLX models.",
        "zh": "听写时会在本机读取你正在输入的框里已有的文字，其中出现的名字（产品、人名、项目名）按那里的写法来拼。"
              "在文档或长 prompt 里接着说时自动起作用；空白输入框里什么都不做。适用于 ThunderTalk ASR 和 Qwen3 MLX 模型。",
    },
    "hotwords.builtin_title": {"en": "Built-in AI & tech terms", "zh": "内置 AI 与科技词汇"},
    "hotwords.builtin_note": {
        "en": "About 80 names people dictate every day (Claude Code, ChatGPT, Codex, MCP, GitHub, "
              "DeepSeek, 豆包…). Their spelling is fixed in every model's output, and cloud models "
              "and Apple Speech also get them as hints after your own words.",
        "zh": "约 80 个日常会说的名称（Claude Code、ChatGPT、Codex、MCP、GitHub、DeepSeek、豆包…）。"
              "所有模型的结果都会修正这些词的写法；云端模型和 Apple 语音还会在你的热词之后把它们作为提示。",
    },
    "hotwords.add_hint2": {
        "en": "Press Enter to add. Separate several words with commas or new lines.",
        "zh": "按回车添加。多个词可用逗号或换行分隔。",
    },

    # ── Onboarding ──────────────────────────────────────────────────
    "keys.right": {"en": "Right", "zh": "右侧"},
    "onb.next": {"en": "Continue", "zh": "继续"},
    "onb.back": {"en": "Back", "zh": "返回"},
    "onb.continue_anyway": {"en": "Continue anyway", "zh": "仍然继续"},
    "onb.skip": {"en": "Skip", "zh": "跳过设置"},
    "onb.finish": {"en": "Start using ThunderTalk", "zh": "开始使用"},


    "onb.lang.title": {"en": "Hello. Pick a language", "zh": "你好，先选个语言"},
    "onb.lang.sub": {"en": "You can change it any time in Settings.", "zh": "之后随时可以在设置里改。"},

    "onb.perm.title": {"en": "Let it hear, and let it type", "zh": "让它听见，也让它打字"},
    "onb.perm.sub": {"en": "macOS asks you once for each.", "zh": "macOS 会各问你一次。"},
    "onb.perm.mic.title": {"en": "Microphone", "zh": "麦克风"},
    "onb.perm.mic.why": {"en": "To hear you. Audio is processed on this Mac.", "zh": "听你说话。声音只在这台 Mac 上处理。"},
    "onb.perm.acc.title": {"en": "Accessibility", "zh": "辅助功能"},
    "onb.perm.acc.why": {"en": "To notice your shortcut and place the text.", "zh": "识别快捷键，把文字放到光标处。"},
    "onb.perm.granted": {"en": "Granted", "zh": "已授权"},
    "onb.perm.allow": {"en": "Allow", "zh": "允许"},
    "onb.perm.open": {"en": "Open Settings", "zh": "打开系统设置"},
    "onb.perm.reset": {"en": "Reset and grant again", "zh": "重置并重新授权"},
    "onb.perm.reset_failed": {
        "en": "macOS could not reset this permission. Open System Settings and remove and re-add ThunderTalk.",
        "zh": "macOS 无法重置此权限。请在系统设置中移除 ThunderTalk 后重新添加。",
    },
    "onb.perm.hint": {
        "en": "Not in the list? Click + and choose ThunderTalk in Applications. Switch already on? Turn it off and on again.",
        "zh": "列表里没有？点 +，选“应用程序”里的 ThunderTalk。开关已经开着？关掉再打开一次。",
    },
    "onb.perm.review_hint": {
        "en": "ThunderTalk still needs Microphone and Accessibility. Go back two steps to allow them.",
        "zh": "还缺麦克风或辅助功能权限，返回前两步打开即可。",
    },

    "onb.model.title": {"en": "Give it ears", "zh": "给它一双耳朵"},
    "onb.model.sub": {
        "en": "Speech is recognized on your Mac, so it needs a model first. Keep going while it downloads.",
        "zh": "语音识别在你的 Mac 上完成，所以要先下载一个模型。你可以一边下载一边继续。",
    },
    "onb.model.for": {"en": "Recommended for this Mac", "zh": "为这台 Mac 推荐"},
    "onb.model.sub.here": {"en": "Speech is recognized on your Mac. This model is already here, so there is nothing to download.",
                           "zh": "语音识别在你的 Mac 上完成。这个模型已经在这里了，不用下载。"},
    "onb.model.chosen": {"en": "Your choice", "zh": "你选的模型"},
    "onb.model.tag": {"en": "Recommended", "zh": "推荐"},
    "onb.model.pick": {"en": "Pick a model", "zh": "选一个模型"},
    "onb.model.more": {"en": "More versions and cloud models are on the Models page, any time after setup.",
                       "zh": "更多版本和云端模型在“模型”页，设置完随时可以换。"},
    "onb.model.builtin": {"en": "Built into macOS", "zh": "系统自带"},
    "onb.model.no_chinese": {"en": "no Chinese", "zh": "不支持中文"},
    "onb.model.fact.here": {"en": "On this Mac", "zh": "已在这台 Mac 上"},
    "onb.model.fact.size": {"en": "Size", "zh": "大小"},
    "onb.model.fact.languages": {"en": "Languages", "zh": "语言"},
    "onb.model.fact.network": {"en": "Download once", "zh": "下载一次"},
    "onb.model.fact.offline": {"en": "Works offline", "zh": "离线可用"},
    "onb.model.background": {"en": "Download in background", "zh": "后台下载并继续"},
    "onb.model.in_use": {"en": "✓ In use: {name}", "zh": "✓ 正在使用：{name}"},
    "onb.model.download": {"en": "Download {size}", "zh": "下载 {size}"},
    "onb.model.use": {"en": "Use this model", "zh": "使用此模型"},
    "onb.model.other": {"en": "Choose a different model…", "zh": "选择其他模型…"},
    "onb.model.ready": {"en": "Model ready", "zh": "模型已就绪"},
    "onb.model.loading": {"en": "Getting it ready…", "zh": "正在准备…"},
    "onb.model.failed": {
        "en": "The download was interrupted. Check your connection and retry; most of what arrived is kept.",
        "zh": "下载中断了。检查网络后重试，已下载的大部分内容会保留。",
    },
    "onb.model.retry": {"en": "Retry", "zh": "重试"},
    "onb.model.disk_full": {
        "en": "Not enough disk space. Free space on this Mac, then Retry. Allow extra space for temporary download files and extraction.",
        "zh": "磁盘空间不足。请释放此 Mac 的空间后重试，并为临时下载文件和解压预留额外空间。",
    },
    "onb.model.load_failed": {
        "en": "The model could not start. Close memory-heavy apps and Retry, or choose a different model. Downloaded files are kept.",
        "zh": "模型无法启动。请关闭占用大量内存的应用后重试，或选择其他模型。已下载的文件会保留。",
    },
    "onb.model.required": {"en": "Choose Download or Activate in Models to start dictating.", "zh": "请在“模型”页选择下载或启用，即可开始听写。"},
    "onb.model.still_downloading": {
        "en": "The model is still downloading. Dictation works as soon as it is done.",
        "zh": "模型还在下载，下载好就能听写。",
    },
    "onb.model.ready_notice": {"en": "ThunderTalk is ready. Press {key} and speak.", "zh": "ThunderTalk 准备好了，按 {key} 就能说话。"},
    "onb.line.downloading": {"en": "Downloading the model in the background", "zh": "正在后台下载模型"},
    "onb.line.failed": {"en": "The model did not finish downloading", "zh": "模型没有下载完"},
    "onb.line.load_failed": {"en": "The model could not start", "zh": "模型无法启动"},

    "onb.tour.title": {"en": "What it can do", "zh": "它能做这些"},
    "onb.tour.dictate.title": {"en": "Dictate anywhere", "zh": "在任何地方听写"},
    "onb.tour.dictate.sub": {"en": "Chat, mail, documents: text lands at your cursor.", "zh": "微信、邮件、文档，光标在哪，字就到哪。"},
    "onb.tour.mine.title": {"en": "Only my voice", "zh": "只识别我的声音"},
    "onb.tour.mine.sub": {"en": "Leaves out other people. Set it up in a moment.", "zh": "旁边有人说话，也只写你说的。等会儿就能设好。"},
    "onb.tour.files.title": {"en": "Recordings to text", "zh": "录音和视频转文字"},
    "onb.tour.files.sub": {"en": "Drop a file into Studio for text and subtitles.", "zh": "拖进工作室，得到文字稿和字幕。"},
    "onb.tour.voices.title": {"en": "Read text aloud", "zh": "把文字读出来"},
    "onb.tour.voices.sub": {"en": "Pick a voice in Studio, or use your own.", "zh": "在工作室选一个声音，或者用你自己的。"},

    "onb.art.lines": {
        "en": "The meeting is at three tomorrow, bring the plan.|Tell Lin I will be ten minutes late.|Speak. It types.",
        "zh": "明天下午三点开会，记得带上方案。|告诉小林，我晚到十分钟。|开口，即成文字。",
    },
    "onb.art.privacy": {"en": "Privacy & Security", "zh": "隐私与安全性"},
    "onb.art.privacy_how": {"en": "In System Settings, turn on the switch next to ThunderTalk.", "zh": "在系统设置里，打开 ThunderTalk 旁边的开关。"},
    "onb.art.privacy_done": {"en": "Both are on. That was the only setup macOS needs.", "zh": "都打开了，macOS 这边就全部设好了。"},
    "onb.art.chat1": {"en": "Dinner tonight?", "zh": "今晚一起吃饭吗"},
    "onb.art.chat2": {"en": "Yes, seven at the usual place", "zh": "好啊，七点老地方见"},
    "onb.art.other1": {"en": "Next stop, Union Square", "zh": "下一站，人民广场"},
    "onb.art.mine": {"en": "I'll call you when I arrive", "zh": "我到了给你打电话"},
    "onb.art.other2": {"en": "Look at this, so funny", "zh": "你看这个，好好笑"},
    "onb.art.script": {
        "en": "Let's start with last week's numbers.|Growth came mostly from new users.|Next week we focus on retention.",
        "zh": "我们先看上周的数据。|增长主要来自新用户。|那下周重点放在留存。",
    },
    "onb.art.voices": {"en": "Warm female voice|Calm male voice|Your own voice", "zh": "温柔女声|沉稳男声|你自己的声音"},

    "onb.try.title": {"en": "Say something", "zh": "说一句试试"},
    "onb.try.sub": {"en": "Press {key}, say a sentence, then press it again.", "zh": "按一下 {key}，说一句话，再按一下。"},
    "onb.try.hold": {"en": "Hold {key}, say a sentence, then release.", "zh": "按住 {key} 说一句话，再松开。"},
    "onb.try.right_cmd": {"en": "It is just to the right of Space.", "zh": "它就在空格键右边。"},
    "onb.try.waiting": {
        "en": "The model is still on its way. Carry on; we will tell you when it is ready.",
        "zh": "模型还在路上，好了会告诉你。先点“继续”也没关系。",
    },
    "onb.try.no_model": {"en": "ThunderTalk needs a model before it can listen.", "zh": "要先有模型，ThunderTalk 才能听懂你说的话。"},
    "onb.try.later": {"en": "Try later", "zh": "稍后试用"},
    "onb.try.placeholder": {"en": "Your words will appear here…", "zh": "你说的话会出现在这里…"},
    "onb.try.success": {"en": "It works — that's all there is to it.", "zh": "成功了——就是这么简单。"},
    "onb.try.tip": {
        "en": "Said the wrong thing? Press Esc while recording and nothing is typed.",
        "zh": "说错了？录音时按 Esc，什么都不会输入。",
    },

    "onb.done.title": {"en": "You are ready", "zh": "可以开始了"},
    "onb.done.almost": {"en": "Almost there", "zh": "快好了"},
    "onb.done.ready": {
        "en": "ThunderTalk lives in your menu bar. Press {key} in any text field and speak.",
        "zh": "ThunderTalk 住在菜单栏里。在任何输入框按 {key} 就能说话。",
    },
    "onb.done.waiting": {
        "en": "The model is still downloading. You can close this window: a notification tells you when it is ready.",
        "zh": "模型还在后台下载，窗口可以关掉。下载好会通知你，按 {key} 就能说话。",
    },
    "onb.done.permissions": {
        "en": "Microphone or Accessibility is still off. Home shows what is missing, one click from fixed.",
        "zh": "麦克风或辅助功能还没打开。主页会提示缺哪一项，点一下就能去打开。",
    },
    "onb.done.no_model": {
        "en": "There is no speech model yet. Choose one on the Models page to start dictating.",
        "zh": "还没有语音模型。在“模型”页选一个，就能开始听写。",
    },
    "onb.tips.long.title": {"en": "Speak as long as you like", "zh": "想说多久就说多久"},
    "onb.tips.long.sub": {"en": "Even after minutes, text arrives about a second after you stop.", "zh": "说上几分钟，停下后也在一秒左右出字。"},
    "onb.tips.esc.title": {"en": "Esc cancels", "zh": "按 Esc 取消"},
    "onb.tips.esc.sub": {"en": "Nothing is typed. The text is still kept on Home.", "zh": "什么都不会输入，文字仍保存在主页。"},
    "onb.tips.bar.title": {"en": "Put the bar where you like", "zh": "听写条可以挪"},
    "onb.tips.bar.sub": {"en": "Drag it anywhere and it stays there.", "zh": "拖到顺手的位置，它就停在那里。"},
    "onb.tips.names.title": {"en": "Teach it names", "zh": "教它认名字"},
    "onb.tips.names.sub": {"en": "Add names it gets wrong under Hotwords.", "zh": "老是写错的名字，加到「热词」里。"},
    "onb.rerun": {"en": "Run setup again", "zh": "重新运行设置向导"},
    "onb.rerun.desc": {
        "en": "Walk through permissions, model and a test dictation again.",
        "zh": "重新走一遍权限、模型与试用流程。",
    },

    # ── Recommend / what's new (core/promo.py) ──────────────────────
    "promo.milestone.title": {
        "en": "ThunderTalk has saved you about {n} hours of typing.",
        "zh": "ThunderTalk 已帮你省下约 {n} 小时的打字时间。",
    },
    "promo.milestone.sub": {
        "en": "If it has earned its place on your Mac, tell someone who types a lot.",
        "zh": "如果它确实帮到了你，欢迎推荐给同样每天要打很多字的人。",
    },
    "promo.recommend": {"en": "Recommend…", "zh": "推荐给朋友…"},
    "promo.star": {"en": "Star on GitHub", "zh": "去 GitHub 点星"},
    "promo.off": {"en": "Don't show these", "zh": "不再提示"},
    "promo.later": {"en": "Not now", "zh": "以后再说"},
    "promo.dialog.title": {"en": "Recommend ThunderTalk", "zh": "推荐 ThunderTalk"},
    "promo.dialog.sub": {
        "en": "Pick where you will share it and edit the text as you like. It is copied for you to paste; "
              "nothing is posted for you.",
        "zh": "选一个要发的地方，文字可以直接改。复制后由你自己粘贴发出，应用不会替你发布任何内容。",
    },
    "promo.dialog.link_yes": {"en": "Link included", "zh": "带链接"},
    "promo.dialog.link_none": {"en": "No link", "zh": "不带链接"},
    "promo.dialog.link_no": {
        "en": "This place does not allow links, so the text says how to find the app instead.",
        "zh": "这个平台不让放链接，所以文字里写的是怎么找到它。",
    },
    "promo.dialog.copy": {"en": "Copy", "zh": "复制"},
    "promo.dialog.copy_open": {"en": "Copy and open {place}", "zh": "复制并打开 {place}"},
    "promo.dialog.copied": {"en": "Copied", "zh": "已复制"},
    "promo.dialog.close": {"en": "Close", "zh": "关闭"},
    "about.recommend": {"en": "Recommend", "zh": "推荐给朋友"},
    "about.star": {"en": "Star on GitHub", "zh": "GitHub 点星"},
    "about.agents": {"en": "Your AI assistant can use ThunderTalk too.", "zh": "你的 AI 助手也能用 ThunderTalk。"},
    "about.agents.copy": {"en": "Copy one line to send it", "zh": "复制一句话发给它"},
    "about.agents.copied": {"en": "Copied", "zh": "已复制"},
    "whatsnew.title": {"en": "What's new in ThunderTalk", "zh": "ThunderTalk 的新功能"},
    "whatsnew.notes": {"en": "Full release notes", "zh": "完整更新说明"},
    "whatsnew.ok": {"en": "Got it", "zh": "知道了"},
    "whatsnew.finish": {"en": "Long dictations no longer make you wait.", "zh": "长听写不用再等。"},
    "whatsnew.finish.detail": {
        "en": "Earlier speech is recognized while you keep talking, so only the last stretch is left when you stop.",
        "zh": "你还在说的时候，前面的话已经识别好了，停下时只剩最后一小段。",
    },
    "whatsnew.bar": {"en": "Put the dictation bar where you want it.", "zh": "听写条可以放到你想要的位置。"},
    "whatsnew.bar.detail": {
        "en": "Top or bottom in Settings, or just drag it. It appears on the display you are typing on.",
        "zh": "在设置里选顶部或底部，也可以直接拖动；它会出现在你正在打字的那块屏幕上。",
    },
    "whatsnew.esc": {"en": "Esc cancels a dictation.", "zh": "按 Esc 取消听写。"},
    "whatsnew.esc.detail": {
        "en": "Changed your mind mid-sentence? Press Esc and nothing is pasted.",
        "zh": "说到一半不想要了？按 Esc，什么都不会粘贴。",
    },
    "whatsnew.voices": {"en": "Seven new Chinese voices.", "zh": "新增七个中文音色。"},
    "whatsnew.voices.detail": {
        "en": "A calm explainer, culture talk, a witty lecturer, late-night radio, a food vlogger and a woman's "
              "documentary narration, in Studio ▸ Speak.",
        "zh": "冷静讲解、人文讲述、幽默讲堂、深夜电台、美食探店、纪录片女声等，在工作室 ▸ 朗读里。",
    },
    "whatsnew.speakers": {"en": "Transcripts now say who spoke.", "zh": "转写现在会标出谁在说话。"},
    "whatsnew.speakers.detail": {
        "en": "Studio ▸ Transcribe labels speakers with any model, and Word timing cuts subtitles on words.",
        "zh": "工作室 ▸ 转写用任何模型都能标注说话人，打开「逐字时间」字幕会按词切分。",
    },
    "whatsnew.dialogue": {"en": "Dialogue with up to five voices.", "zh": "多人对话，最多五个声音。"},
    "whatsnew.dialogue.detail": {
        "en": "Write Name: line, pick a voice for each speaker, and get the whole conversation in one go. "
              "Studio ▸ Speak ▸ Dialogue, on Macs with 32 GB or more.",
        "zh": "按「名字：台词」写好，给每个人选一个音色，一次生成整段对话。在工作室 ▸ 朗读 ▸ 多人对话，32 GB 及以上内存的 Mac 可用。",
    },
    "whatsnew.instrumental": {"en": "Faster, better instrumentals.", "zh": "纯音乐更快、更好听。"},
    "whatsnew.instrumental.detail": {
        "en": "Compose makes instrumentals with Stable Audio 3: a 30-second bed in about a second.",
        "zh": "作曲的纯音乐改用 Stable Audio 3，30 秒的背景音乐约一秒生成。",
    },
    "whatsnew.kokoro_en": {"en": "Kokoro now pronounces English correctly.", "zh": "Kokoro 的英文发音修好了。"},
    "whatsnew.kokoro_en.detail": {
        "en": "It used to drop the \"-er\" sound (\"teacher\" came out as \"teach\"). English words now come from "
              "its pronunciation dictionary, in Studio ▸ Speak and for agents.",
        "zh": "以前它会吞掉 \"-er\" 的音（\"teacher\" 读成 \"teach\"）。现在英文单词按它的发音词典来读，工作室 ▸ 朗读和 Agent 都一样。",
    },
    "whatsnew.queue": {"en": "Agents now wait for your dictation.", "zh": "Agent 的任务现在会给听写让路。"},
    "whatsnew.queue.detail": {
        "en": "While ThunderTalk is open, jobs from Claude Code, Codex and scripts run one at a time inside the app, "
              "with the models it already has, and never while you dictate.",
        "zh": "ThunderTalk 开着时，Claude Code、Codex 和脚本交来的任务在应用里排队，一次一个，用已经加载的模型，你听写时不会开始。",
    },
    "whatsnew.polish": {"en": "Polish, for voice-overs.", "zh": "精修模式，做配音用。"},
    "whatsnew.polish.detail": {
        "en": "Tick Polish in Speak: each sentence is made several times and the most natural take is kept, "
              "with pauses set by meaning. Slower, so it is off for everyday reading.",
        "zh": "在朗读页勾选「精修」：每句生成几遍，留下最自然的那一遍，停顿也按意思安排。速度会慢一些，所以平时朗读默认不开。",
    },
    "whatsnew.loudness": {"en": "Every spoken clip now comes out equally loud.", "zh": "每条配音的音量现在一致了。"},
    "whatsnew.loudness.detail": {
        "en": "Whatever the voice, the result is brought to the same loudness, so clips for one video match.",
        "zh": "不管用哪个音色，成品都调到同一个响度，同一个视频里的几段不会忽大忽小。",
    },
    "toast.update_rolled_back": {
        "en": "v{version} could not start on this Mac, so your previous version is back. Nothing was lost.",
        "zh": "v{version} 在这台 Mac 上没能打开，已换回之前的版本，内容都在。"},
    "update.restart": {"en": "Restart to Update", "zh": "重启以更新"},
    "update.ready": {"en": "v{version} is downloaded and verified. Or it installs when you quit.",
                     "zh": "v{version} 已下载并校验。不重启的话，退出时会自动安装。"},
    "update.waiting": {"en": "Restarts as soon as the current task finishes.", "zh": "当前任务结束后马上重启。"},
    "update.tray": {"en": "Restart to Update ({version})", "zh": "重启以更新（{version}）"},
    "whatsnew.title_v": {"en": "Updated to {version}", "zh": "已更新到 {version}"},
    "whatsnew.changelog": {"en": "Full changelog", "zh": "完整更新记录"},
    "whatsnew.ok_short": {"en": "OK", "zh": "好"},
    "about.whats_new": {"en": "What's new", "zh": "新功能"},
    "whatsnew.asr_v3": {"en": "Dictation is more accurate.", "zh": "听写更准了。"},
    "whatsnew.asr_v3.detail": {
        "en": "ThunderTalk ASR v3 gets names, terms and numbers right more often: on the reference clips the "
              "error rate went from 8.1 % to 7.0 %.",
        "zh": "ThunderTalk ASR v3 更常把人名、术语和数字识别对：参考录音的错误率从 8.1% 降到 7.0%。",
    },
    "whatsnew.downloads": {"en": "Model downloads you can stop and resume.", "zh": "模型下载可以暂停、继续，也能删除。"},
    "whatsnew.downloads.detail": {
        "en": "Cancel at any stage, pick up where it stopped, and delete models you no longer use in Models.",
        "zh": "在模型页里，任何阶段都能取消，断了可以接着下，不用的模型可以删掉。",
    },
    "whatsnew.cohere": {"en": "Two more recognition models.", "zh": "多了两个识别模型可选。"},
    "whatsnew.cohere.detail": {
        "en": "Cohere Transcribe 2B (strong in English) and Nano (very fast) are optional downloads in Models.",
        "zh": "Cohere Transcribe 2B（英文强）和 Nano（非常快），在模型页按需下载。",
    },
    "whatsnew.cn_models": {"en": "Models download in mainland China.", "zh": "在中国大陆也能下载模型了。"},
    "whatsnew.cn_models.detail": {
        "en": "When Hugging Face or GitHub can't be reached, downloads switch to mirrors, and every file is "
              "checked before it is used.",
        "zh": "连不上 Hugging Face 或 GitHub 时会自动换到国内镜像，每个文件用之前都会校验。",
    },
    "whatsnew.loud_places": {"en": "Dictation hears you on trains and in loud places.", "zh": "火车上、嘈杂的地方也能听写了。"},
    "whatsnew.loud_places.detail": {
        "en": "Loud low rumble no longer makes ThunderTalk think nobody is speaking.",
        "zh": "很响的低频轰鸣不会再让 ThunderTalk 以为没人说话。",
    },
    "whatsnew.take_safe": {"en": "A dictation survives the app quitting.", "zh": "听写到一半应用退出，内容也不会丢。"},
    "whatsnew.take_safe.detail": {
        "en": "If ThunderTalk quits, updates or crashes mid-dictation, what you said is recognized on the next "
              "start and added to History.",
        "zh": "听写时如果应用退出、更新或崩溃，下次打开会把你说过的话识别出来，放进历史记录。",
    },
    "whatsnew.lid": {"en": "Lid closed? Auto picks your other microphone.", "zh": "合上屏幕时，自动选择会换用外接麦克风。"},
    "whatsnew.lid.detail": {
        "en": "Settings shows which microphone Auto is using, and the dictation bar tells you when a mic hears nothing.",
        "zh": "设置里会显示自动选择用的是哪个麦克风；麦克风没声音时，听写条会提示你。",
    },
    "whatsnew.cn_updates": {"en": "Faster updates in mainland China.", "zh": "中国大陆的更新下载更快。"},
    "whatsnew.cn_updates.detail": {
        "en": "In mainland China, updates download from ModelScope first, and are checked the same way before they install.",
        "zh": "在中国大陆，更新会先从魔搭下载，安装前照样校验。",
    },
    "whatsnew.dialogue_busy": {"en": "Dialogue starts even when your Mac is busy.", "zh": "Mac 忙的时候也能生成多人对话。"},
    "whatsnew.dialogue_busy.detail": {
        "en": "It no longer waits for most of the memory to be free; it still stops before your Mac would slow to a crawl.",
        "zh": "不用再等大部分内存空出来才开始；快要拖慢电脑之前仍会自动停下。",
    },
    "whatsnew.voice_sample": {"en": "Read a few lines and it knows your voice.", "zh": "读几句话，它就认识你的声音。"},
    "whatsnew.voice_sample.detail": {
        "en": "Only my voice works at once: Settings ▸ Voice ▸ Record my voice, about 30 seconds.",
        "zh": "“只识别我的声音”马上能用：设置 ▸ 声音 ▸ 录一段我的声音，约 30 秒。"},
    "whatsnew.my_voice": {"en": "Only my voice.", "zh": "只识别我的声音。"},
    "whatsnew.my_voice.detail": {
        "en": "People talking near you are left out of your dictation. Turn it on in Settings; it learns your voice from your own dictations, on this Mac.",
        "zh": "身边有人说话时，只写下你说的话。在设置里打开即可，它会在这台 Mac 上从你自己的听写里认识你的声音。"},
    "whatsnew.auto_update": {"en": "Updates arrive on their own.", "zh": "更新会自己准备好。"},
    "whatsnew.auto_update.detail": {
        "en": "ThunderTalk checks quietly, downloads and verifies a new version in the background, then shows "
              "Restart to Update. Not now? It installs when you quit. Never during a dictation.",
        "zh": "ThunderTalk 会在后台悄悄检查，下载并校验新版本，然后显示「重启以更新」。不想现在重启？退出时会自动装好。听写时绝不打扰。",
    },
    "whatsnew.longcat": {"en": "A fourth local voice engine: LongCat.", "zh": "第四个本地语音引擎：LongCat。"},
    "whatsnew.longcat.detail": {
        "en": "Clones in Chinese and English, and a long sentence takes no longer than a short one. A 2.1 GB download in Speak.",
        "zh": "支持中文和英文克隆，长句和短句耗时差不多。在朗读页下载，2.1 GB。",
    },

    # ── Tray ────────────────────────────────────────────────────────
    "tray.status.ready": {"en": "Ready · {name}", "zh": "已就绪 · {name}"},
    "tray.status.setup": {"en": "Setup needed — open ThunderTalk", "zh": "需要设置——打开 ThunderTalk"},
    "tray.status.loading": {"en": "Loading model…", "zh": "正在加载模型…"},
    "tray.status.recording": {"en": "Listening…", "zh": "正在聆听…"},
    "tray.toggle": {"en": "Start / Stop Dictation", "zh": "开始 / 停止听写"},
    "tray.open_app": {"en": "Open ThunderTalk", "zh": "打开 ThunderTalk"},
    # ── a voiceprint made on the spot (setup, Settings) ──
    "vs.title": {"en": "Let it know your voice", "zh": "让它认识你的声音"},
    "vs.sub": {"en": "Read this aloud, about 30 seconds. After that, when people near you talk too, only your words are written. The recording is not kept.",
               "zh": "读一遍这段话，约 30 秒。之后旁边有人说话，也只写你说的。录音不保存。"},
    "vs.text": {
        "en": "I had my coffee a little late today, and that is fine. I am teaching ThunderTalk what my voice sounds like. Later, on a busy train or in a loud office, other people can talk as much as they want, and it will still write only what I say. This weekend I would like to walk by the sea, listen to the waves, take a few pictures, and find a small place for a bowl of hot noodles. If the weather is bad, I will stay at home, open a book, and call an old friend.",
        "zh": "今天的咖啡喝得有点晚，不过没关系。我正在教 ThunderTalk 认识我的声音：等会儿就算在地铁上、在热闹的办公室里，旁边的人聊得再起劲，它也只写我说的话。周末我想去海边走走，听听浪，拍几张照片，再找一家小店，吃一碗热腾腾的汤面。要是下雨就待在家里，翻翻书，给老朋友打个电话。"},
    "vs.start": {"en": "Start reading", "zh": "开始朗读"},
    "vs.stop": {"en": "Stop", "zh": "停止"},
    "vs.again": {"en": "Record again", "zh": "重新录"},
    "vs.retry": {"en": "Try again", "zh": "再试一次"},
    "vs.checking.btn": {"en": "Checking…", "zh": "正在核对…"},
    "vs.close": {"en": "Close", "zh": "关闭"},
    "vs.finish": {"en": "Done", "zh": "完成"},
    "vs.later": {"en": "Maybe later", "zh": "以后再说"},
    "vs.idle": {"en": "Somewhere quiet works best. It stops by itself.", "zh": "找个安静的地方效果最好，录够了会自动停。"},
    "vs.starting": {"en": "Opening the microphone…", "zh": "正在打开麦克风…"},
    "vs.recording": {"en": "Listening. Read at your usual pace.", "zh": "正在听，按平时的语速读就好。"},
    "vs.more": {"en": "Almost there. Say a few more words, anything you like.", "zh": "快好了，再随便说几句就行。"},
    "vs.checking": {"en": "Making your voiceprint. The first time downloads 33 MB.", "zh": "正在生成声纹，第一次要下载 33 MB。"},
    "vs.done": {"en": "It knows your voice. Only my voice is on; Settings turns it off.", "zh": "认识你了。“只识别我的声音”已打开，在设置里可以关。"},
    "vs.known": {"en": "It already knows your voice. Record again only if you want to.", "zh": "它已经认识你的声音，不用再录。"},
    "vs.err.short": {"en": "That was a little short. Read the whole text once.", "zh": "有点短，把整段读完就够了。"},
    "vs.err.silent": {"en": "No sound came in. Check the microphone in System Settings ▸ Sound.", "zh": "没有收到声音。请在系统设置 ▸ 声音里检查麦克风。"},
    "vs.err.quiet": {"en": "Too quiet to tell. Come closer to the microphone.", "zh": "声音太小，听不清。离麦克风近一点。"},
    "vs.err.two_voices": {"en": "Another voice was in there too. Try again when it is quieter.", "zh": "里面还有别人的声音。等安静一点再录一次。"},
    "vs.err.download": {"en": "The download did not finish. Your reading is still here, no need to read it again.", "zh": "没有下载完。刚才读的还在，不用重读。"},
    "vs.err.mic": {"en": "The microphone could not be opened. Is ThunderTalk allowed to use it?", "zh": "打不开麦克风。请确认已允许 ThunderTalk 使用。"},
    "vs.err.busy": {"en": "A dictation is running. Try again when it is done.", "zh": "正在听写，结束后再录。"},
    "vs.err.interrupted": {"en": "Stopped, because a dictation started.", "zh": "开始听写了，所以这次录音停了。"},
    "vs.err.failed": {"en": "Something went wrong. Please try again.", "zh": "出了点问题，请再试一次。"},
    "settings.my_voice.record": {"en": "Record my voice", "zh": "录一段我的声音"},
    # ── shorter lines and tabs ──
    "settings.tab.dictation": {"en": "Dictation", "zh": "听写"},
    "settings.tab.voice": {"en": "Voice", "zh": "声音"},
    "settings.tab.general": {"en": "General", "zh": "通用"},
    "settings.section.words": {"en": "Text", "zh": "文字"},
    "settings.section.bar": {"en": "Dictation bar", "zh": "听写条"},
    "settings.section.app": {"en": "App", "zh": "应用"},
    "settings.section.upkeep": {"en": "Advanced", "zh": "高级"},
    "settings.mic.from": {"en": "Record from", "zh": "录音设备"},
    "onb.rerun.go": {"en": "Start", "zh": "开始"},
    "settings.section.activation_mode_desc.short": {"en": "Click to start and click to stop, or hold while you talk.", "zh": "点一下开始、再点一下结束，或者按住说话。"},
    "settings.clipboard.desc.short": {"en": "Keep the text on the clipboard after it is pasted.", "zh": "粘贴之后，文字也留在剪贴板里。"},
    "settings.live_preview.desc.short": {"en": "Show the words under the bar while you talk.", "zh": "边说边在听写条下面显示文字。"},
    "settings.fast_finish.desc.short": {"en": "About 0.2 s sooner, sometimes a little less accurate.", "zh": "出字快约 0.2 秒，准确率可能略低。"},
    "settings.bar.desc.short": {"en": "Or drag the bar anywhere while it is showing.", "zh": "也可以在它出现时直接拖到想要的地方。"},
    "settings.bar_follow.desc.short": {"en": "With several displays, it appears where you are typing.", "zh": "有多块屏幕时，出现在你正在输入的那块上。"},
    "settings.tidy.desc.short": {"en": "Drop “um”, “uh” and words you started twice.", "zh": "去掉“呃”“嗯”和说重了的开头。"},
    "settings.keep_recent_recordings.desc.short": {"en": "The sound of the last 20 dictations, on this Mac only.", "zh": "最近 20 次听写的声音，只留在这台 Mac 上。"},
    "settings.my_voice.desc.short": {"en": "People talking near you are left out. Turn it off to dictate someone else or a recording.", "zh": "旁边人说的话不会写进来。要听写别人或外放的录音时，先关掉。"},
    "settings.memory.desc.short": {"en": "Low uses about 3 GB less, for shorter single recordings. From the next start.", "zh": "省内存少占约 3 GB，单次录音不能太长。下次启动生效。"},
    "models.tab.dictation": {"en": "Dictation", "zh": "听写"},
    "models.tab.translate": {"en": "Translation", "zh": "翻译"},
    "models.tab.cloud": {"en": "Cloud", "zh": "云端"},
    "models.group.best": {"en": "Recommended", "zh": "推荐"},
    "models.group.MOSS": {"en": "MOSS (tells speakers apart)", "zh": "MOSS（区分说话人）"},
    "models.group.Cohere": {"en": "Cohere Transcribe", "zh": "Cohere Transcribe"},
    "models.group.Apple": {"en": "Built into macOS", "zh": "系统自带"},
    "models.group.translate": {"en": "Translate while dictating", "zh": "听写时翻译"},
    "settings.language_desc.short": {"en": "The language of the app.", "zh": "界面显示的语言。"},
    "model.blurb.parakeet-tdt-06b-v2-int8.short": {"en": "English only, and very quick.", "zh": "只支持英文，速度很快。"},
    "model.blurb.qwen3-asr-06b-tuned-mlx.short": {"en": "Made for ThunderTalk: the fewest mistakes with names and mixed Chinese and English, and the text is there when you stop.", "zh": "为 ThunderTalk 专门训练：人名、术语和中英混说错得最少，说完就出字。"},
    "model.blurb.qwen3-asr-06b-mlx.short": {"en": "The original our model started from.", "zh": "我们的模型就是在它的基础上训练的。"},
    "model.blurb.qwen3-asr-06b-int8.short": {"en": "The same model, on the processor instead of the graphics chip.", "zh": "同一个模型，用处理器而不是显卡来跑。"},
    "model.blurb.apple-speech.short": {"en": "Comes with macOS, nothing to download. Good for clear speech close to the microphone.", "zh": "macOS 自带，不用下载。适合离麦克风近、说得清楚的时候。"},
    "model.blurb.cohere-transcribe-2-8bit-mlx.short": {"en": "Mostly English? It makes fewer mistakes there. Weaker on Chinese and names.", "zh": "主要说英文就选它，错得更少；中文和人名较弱。"},
    "model.blurb.cohere-transcribe-2-nano-8bit-mlx.short": {"en": "Small and very quick for English. Clearly weaker on Chinese.", "zh": "小而快，适合英文；中文明显较弱。"},
    "whatsnew.recording_volume": {"en": "Playback during recording", "zh": "录音时的播放音量"},
    "whatsnew.recording_volume.detail": {
        "en": "Playback stays muted by default. In Settings → Voice, choose how much to keep. At 20%, a volume of 50% drops to 10% while you record.",
        "zh": "默认仍是完全静音。在「设置 → 声音」里可以选择保留多少播放音量。比如原来是 50%，选择保留 20%，录音时就是 10%。"},
    "whatsnew.dark": {"en": "Dark mode", "zh": "深色模式"},
    "whatsnew.dark.detail": {"en": "ThunderTalk now follows your Mac's light or dark appearance. To keep one: Settings → General → Appearance.",
                             "zh": "现在会跟着 Mac 的浅色、深色外观一起变。想固定一种：设置 → 通用 → 外观。"},
    "whatsnew.tones": {"en": "Choose a tone for speech", "zh": "朗读可以选语气"},
    "whatsnew.tones.detail": {"en": "Studio → Speak: happy, gentle, sad, angry and more with VoxCPM2, IndexTTS and LLaDA.",
                              "zh": "工作室 → 朗读：VoxCPM2、IndexTTS 和 LLaDA 可以选高兴、温柔、难过、生气等语气。"},
    "whatsnew.llada": {"en": "A new voice, LLaDA", "zh": "新声音 LLaDA"},
    "whatsnew.llada.detail": {"en": "One woman's voice for Chinese and English that starts almost at once. An optional download.",
                              "zh": "一个中英文女声，几乎立刻开口。可选下载。"},
    "whatsnew.engines": {"en": "Which voice engine to use", "zh": "该用哪个语音引擎"},
    "whatsnew.engines.detail": {"en": "Studio now says what each one is best for, its strengths and its limits.",
                                "zh": "工作室现在写着每个引擎适合什么、优势和不足。"},
    "whatsnew.replay": {"en": "Paste last dictation", "zh": "粘贴上次听写"},
    "whatsnew.replay.detail": {"en": "Set a shortcut in Settings → Dictation. The first time, Save to Clipboard turns off so ⌘V keeps what you copied.",
                               "zh": "在「设置 → 听写」里设置快捷键。首次设置会关闭「保存到剪贴板」，让 ⌘V 继续粘贴你复制的内容。"},
    "whatsnew.return_key": {"en": "Return to send", "zh": "回车结束并发送"},
    "whatsnew.return_key.detail": {"en": "Press Return while recording to paste and press Return in the active app. In terminals this can run commands.",
                                   "zh": "开启后，录音时按回车会粘贴再按一次回车。终端里可能会执行命令。"},
    "whatsnew.modifier": {"en": "The first tap after switching windows", "zh": "切换窗口后的第一次按键"},
    "whatsnew.modifier.detail": {"en": "A system shortcut no longer leaves the dictation modifier stuck.",
                                 "zh": "修复了使用系统组合键后，第一次轻按听写修饰键可能失效的问题。"},
    "whatsnew.mic_start": {"en": "When the microphone is slow to start", "zh": "麦克风迟迟打不开时"},
    "whatsnew.mic_start.detail": {
        "en": "ThunderTalk can now wake a microphone stalled by the Codex audio visualizer. Press Esc to cancel while it connects.",
        "zh": "遇到 Codex 音频可视化让麦克风卡住的情况，ThunderTalk 会尝试唤醒它。连接期间可以按 Esc 取消。"},
    "whatsnew.fan": {"en": "Fewer mistakes when the fan is loud.", "zh": "风扇声大的时候，错得更少。"},
    "whatsnew.fan.detail": {"en": "The default dictation model was trained again with fan noise. The new version (1.2 GB) downloads in the background, and you can keep dictating meanwhile.",
                            "zh": "默认的听写模型加入风扇声重新训练过。新模型 1.2 GB，在后台下载，不耽误你继续听写。"},
    "whatsnew.context": {"en": "Dictation tells Claude from cloud.", "zh": "听写分得清 Claude 和 cloud、100刀和100道。"},
    "whatsnew.context.detail": {"en": "It goes by the words around it. Clock times come out as 9:40, and long dictations no longer get a full stop in the middle of a sentence.",
                                "zh": "看前后的词来判断。九点四十会写成 9:40，长听写也不会在一句话中间冒出句号。"},
    "whatsnew.close": {"en": "Choose what closing the window does.", "zh": "关闭窗口后做什么，可以自己选。"},
    "whatsnew.close.detail": {"en": "Keep ThunderTalk in the menu bar, in the Dock as well, or quit. If the menu bar has no room for the icon, the Dock icon stays. It is in Settings › General.",
                              "zh": "留在菜单栏、同时留在程序坞，或者直接退出。菜单栏放不下图标时，会保留程序坞图标。在“设置 › 通用”里改。"},
    "whatsnew.phonon": {"en": "30 new English voices that answer at once: Phonon.", "zh": "30 个新的英文声音，几乎立刻开口：Phonon。"},
    "whatsnew.phonon.detail": {"en": "American and British, a 74 MB download on the Speak page. Voice agents that use thundertalk serve get them for English automatically.",
                               "zh": "美式英式都有，在“朗读”页下载，74 MB。用 thundertalk serve 的语音助手说英文时会自动用它。"},
    "whatsnew.tabs": {"en": "Settings and Models, easier to find your way in.", "zh": "设置和模型更好找了。"},
    "whatsnew.tabs.detail": {"en": "Both are in tabs now. The recommended model comes first, and each one says what it is good for.",
                             "zh": "两页都分成了标签。推荐的模型在最前面，每个都写明适合什么。"},
}
