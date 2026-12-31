"""Studio strings (transcribe · speak · clone a voice). Merged into
``i18n._STRINGS`` at import time. Keep {placeholders} identical across languages."""

from __future__ import annotations

STUDIO: dict[str, dict[str, str]] = {
    "common.cancel": {"en": "Cancel", "zh": "取消"},
    "nav.studio": {"en": "Studio", "zh": "工作室"},

    # ── page ─────────────────────────────────────────────────────────
    "studio.title": {"en": "Studio", "zh": "工作室"},
    "studio.subtitle": {
        "en": "Turn recordings into text, text into natural speech, ideas into music, and silent clips into sound — all on this Mac.",
        "zh": "把录音变成文字，把文字读成自然的语音，把想法写成音乐，给无声的画面配上声音——全部在这台 Mac 上完成。",
    },
    "studio.tab.transcribe": {"en": "Transcribe", "zh": "转写"},
    "studio.tab.speak": {"en": "Speak", "zh": "朗读"},
    "studio.tab.compose": {"en": "Compose", "zh": "作曲"},
    "studio.busy_elsewhere": {
        "en": "Wait until Compose finishes — one heavy model runs at a time.",
        "zh": "请等「作曲」完成——同一时间只运行一个大模型。",
    },
    "studio.cancelling": {"en": "Cancelling…", "zh": "正在取消…"},
    "studio.cancelling_hint": {"en": "Cancelling — finishing the current step…", "zh": "正在取消——等当前这一步结束…"},
    "studio.cancelled": {"en": "Cancelled.", "zh": "已取消。"},
    "studio.download": {"en": "Download", "zh": "下载"},
    "studio.choose_model": {"en": "Choose a model", "zh": "选择模型"},
    "studio.save": {"en": "Save…", "zh": "保存…"},
    "studio.saved": {"en": "Saved {name}", "zh": "已保存 {name}"},

    # ── errors ───────────────────────────────────────────────────────
    "studio.err.no_speech": {"en": "No speech was found in this file.", "zh": "这个文件里没有检测到语音。"},
    "studio.err.no_model": {
        "en": "No dictation model is loaded yet. Pick one on the Models page.",
        "zh": "还没有加载听写模型，请先到「模型」页选择一个。",
    },
    "studio.err.zh_en_only": {
        "en": "This voice speaks Chinese and English only. Pick another voice for this text.",
        "zh": "这个声音只会说中文和英文，请给这段文字换一个声音。",
    },
    "studio.err.english_only": {
        "en": "This voice speaks English only. Pick another voice for this text.",
        "zh": "这个声音只会说英文，请给这段文字换一个声音。",
    },
    "studio.err.tts_missing": {
        "en": "The voice engine isn't downloaded yet.", "zh": "语音引擎还没有下载。",
    },
    "studio.err.memory": {
        "en": "Not enough memory for this. Close other apps, or try a shorter passage.",
        "zh": "内存不足。请关闭其他应用，或换一段短一点的内容。",
    },
    "studio.err.model_busy": {
        "en": "Another Studio job is using an extra model. Try again when it finishes.",
        "zh": "另一项工作室任务正在使用额外模型，请等它完成后重试。",
    },
    "studio.err.decode": {"en": "Couldn't read this file: {msg}", "zh": "无法读取这个文件：{msg}"},
    "studio.err.other": {"en": "Something went wrong: {msg}", "zh": "出错了：{msg}"},

    # ── transcribe ───────────────────────────────────────────────────
    "studio.drop.hint": {"en": "Drop a recording here", "zh": "把录音拖到这里"},
    "studio.drop.another": {"en": "Drop another file or click to browse", "zh": "拖入下一个文件，或点击选择"},
    "studio.drop.sub": {
        "en": "or click to choose — audio or video: MP3, M4A, WAV, MP4, MOV and more. Several at once make a queue.",
        "zh": "或点击选择——音频或视频：MP3、M4A、WAV、MP4、MOV 等。一次选多个会排成队列。",
    },
    "studio.drop.change": {"en": "click to choose another", "zh": "点击更换文件"},
    "studio.drop.dialog": {"en": "Choose a recording", "zh": "选择录音文件"},
    "studio.drop.filter": {"en": "Audio and video", "zh": "音频和视频"},
    "studio.model": {"en": "Model", "zh": "模型"},
    "studio.model.active": {"en": "Active dictation model", "zh": "当前听写模型"},
    "studio.model.desc": {
        "en": "Runs on this Mac. Your dictation model is the fast default.",
        "zh": "在本机运行。默认使用你的听写模型，速度最快。",
    },
    "studio.model.moss.desc": {
        "en": "Can label who said what — also the faster, more accurate choice for long recordings.",
        "zh": "可以标出谁说了什么——处理长录音时也更快、更准。",
    },
    "studio.label_speakers": {"en": "Label speakers", "zh": "标注说话人"},
    "studio.word_times": {"en": "Word timing", "zh": "逐字时间"},
    "studio.compose.sa3_note": {
        "en": "Instrumentals use Stable Audio 3; songs with vocals and lyrics use ACE-Step. Powered by Stability AI.",
        "zh": "纯音乐用 Stable Audio 3，带人声和歌词的歌曲用 ACE-Step。Powered by Stability AI。",
    },
    "studio.speakers.tip": {
        "en": "Label who spoke. MOSS does it itself; any other model gets speaker turns from Nemotron diarization "
              "(with Word timing, a turn splits at the right word).",
        "zh": "标出谁在说话。MOSS 自带；其他模型由 Nemotron 说话人分离来判断（开启逐字时间时能精确到字切换说话人）。",
    },
    "studio.speakers.fetching": {
        "en": "Downloading the speaker model ({size}) in the background; from the next transcript on, speakers are "
              "told apart. Untick Label speakers to skip it.",
        "zh": "正在后台下载说话人分离模型（{size}），下次转写起会自动区分说话人；不需要的话取消勾选“标注说话人”。",
    },
    "studio.speakers.ready": {"en": "Speaker labels are ready: the next transcript tells speakers apart",
                              "zh": "说话人分离已就绪：下次转写起会自动区分说话人"},
    "studio.speakers.downloading": {"en": "Downloading the speaker model", "zh": "正在下载说话人分离模型"},
    "studio.progress.speakers": {"en": "Finding who spoke when…", "zh": "正在判断谁在说话…"},
    "studio.word_times.tip": {
        "en": "Time every word after transcribing: subtitles start when speech starts and cut in pauses; "
              "JSON exports carry per-word times (for animated captions).",
        "zh": "转写后给每个字标上时间：字幕在开口时出现、在停顿处切开；导出 JSON 时带逐字时间（可做逐字动态字幕）。",
    },
    "studio.align.missing": {
        "en": "Word timing needs the aligner model ({size}, Apache-2.0), downloaded once.",
        "zh": "逐字时间需要先下载对齐模型（{size}，Apache-2.0），只需下载一次。",
    },
    "studio.align.ready": {"en": "Word timing is ready", "zh": "逐字时间已就绪"},
    "studio.align.downloading": {"en": "Downloading the aligner", "zh": "正在下载对齐模型"},
    "studio.progress.words": {"en": "Timing every word…", "zh": "正在给每个字标时间…"},
    "studio.progress.words_part": {"en": "Timing words · {i}/{n}", "zh": "逐字对齐 · {i}/{n}"},
    "studio.moss.missing": {
        "en": "The speaker model needs a one-time {size} download.",
        "zh": "说话人模型需要一次性下载 {size}。",
    },
    "studio.moss.downloading": {"en": "Downloading the speaker model", "zh": "正在下载说话人模型"},
    "studio.moss.ready": {"en": "Speaker model is ready", "zh": "说话人模型已就绪"},
    "studio.transcribe.go": {"en": "Transcribe", "zh": "开始转写"},
    "studio.progress.decode": {"en": "Reading the audio…", "zh": "正在读取音频…"},
    "studio.progress.load_moss": {"en": "Loading the speaker model…", "zh": "正在加载说话人模型…"},
    "studio.progress.load_model": {"en": "Loading the selected model…", "zh": "正在加载所选模型…"},
    "studio.progress.memory_fallback": {
        "en": "Not enough free memory for another model. Using your dictation model instead.",
        "zh": "可用内存不足，无法加载额外模型。本次改用你的听写模型。",
    },
    "studio.progress.model_busy_fallback": {
        "en": "Another Studio job is using an extra model. Using your dictation model instead.",
        "zh": "另一项工作室任务正在使用额外模型。本次改用你的听写模型。",
    },
    "studio.progress.diarize": {
        "en": "Listening for speakers — long recordings take a while…",
        "zh": "正在识别说话人——较长的录音需要一些时间…",
    },
    "studio.progress.eta": {"en": "about {t} left", "zh": "约剩 {t}"},
    "studio.progress.yield": {
        "en": "Paused while you dictate…",
        "zh": "你正在听写，转写已暂停…",
    },
    "studio.progress.part": {"en": "Transcribing part {i} of {n}…", "zh": "正在转写第 {i} / {n} 段…"},
    "studio.stats": {
        "en": "{dur} of audio in {took} — {x}× faster than real time",
        "zh": "{dur} 的音频，用时 {took}，比实时快 {x} 倍",
    },
    "studio.speaker_count": {"en": "{n} speakers", "zh": "{n} 位说话人"},
    "studio.timestamps": {"en": "Timestamps", "zh": "时间戳"},
    "studio.text_only": {"en": "Text only", "zh": "纯文本"},
    "studio.copy": {"en": "Copy", "zh": "复制"},
    "studio.copied": {"en": "Copied", "zh": "已复制"},
    "studio.export": {"en": "Export…", "zh": "导出…"},
    "studio.export.txt": {"en": "Plain text (.txt)", "zh": "纯文本（.txt）"},
    "studio.export.md": {"en": "Markdown (.md)", "zh": "Markdown（.md）"},
    "studio.export.srt": {"en": "Subtitles (.srt)", "zh": "字幕（.srt）"},
    "studio.export.vtt": {"en": "Web subtitles (.vtt)", "zh": "网页字幕（.vtt）"},
    "studio.export.json": {"en": "JSON (.json)", "zh": "JSON（.json）"},
    "studio.rename_speaker": {"en": "Rename speaker", "zh": "重命名说话人"},
    "studio.rename_speaker.prompt": {"en": "Name for “{name}”:", "zh": "“{name}”的名字："},
    "studio.summary": {"en": "AI meeting notes", "zh": "AI 会议纪要"},
    "studio.notes.queue": {"en": "Generate notes after each transcription", "zh": "每项转写完成后生成会议纪要"},
    "studio.notes.queue_hint": {"en": "Also saves a Markdown transcript with notes. Items run one at a time.",
                                "zh": "同时保存含纪要的 Markdown 文稿，逐项处理。"},
    "studio.notes.settings": {"en": "Open AI Proofread", "zh": "打开 AI 校对"},
    "studio.notes.no_provider": {
        "en": "Choose a ready provider and model on the AI Proofread page: sign in to an installed CLI or start your model server. No model is downloaded. Dictation proofreading can stay off.",
        "zh": "请在「AI 校对」页选择已就绪的服务与模型：登录已安装的 CLI，或启动模型服务。不会下载模型，听写校对开关可保持关闭。"},
    "studio.notes.local": {"en": "Notes use {provider} · {model}. Transcript text stays on this Mac.",
                           "zh": "纪要使用 {provider} · {model}，文稿内容留在本机。"},
    "studio.notes.cloud": {"en": "Notes use {provider} · {model}. Transcript text is sent to this provider, which may process it in the cloud.",
                           "zh": "纪要使用 {provider} · {model}。文稿内容会发送给此服务，可能在云端处理。"},
    "studio.notes.copy": {"en": "Copy notes", "zh": "复制纪要"},
    "studio.notes.collapse": {"en": "Hide notes", "zh": "收起纪要"},
    "studio.notes.expand": {"en": "Show notes", "zh": "展开纪要"},
    "studio.notes.save": {"en": "Save notes (Markdown)…", "zh": "保存纪要（Markdown）…"},
    "studio.notes.part": {"en": "Writing notes · part {i} of {n}…", "zh": "正在生成纪要 · 第 {i} / {n} 段…"},
    "studio.notes.merge": {"en": "Merging meeting notes…", "zh": "正在合并会议纪要…"},
    "studio.notes.done": {"en": "Meeting notes ready", "zh": "会议纪要已生成"},
    "studio.notes.err.no_provider": {"en": "No ready notes provider. Open the AI Proofread page.",
                                     "zh": "没有已就绪的纪要服务，请打开「AI 校对」页。"},
    "studio.notes.err.too_long": {"en": "This transcript exceeds the 16-part notes limit. Split the recording and try again.",
                                  "zh": "文稿超出纪要的 16 段上限，请拆分录音后重试。"},
    "studio.notes.err.empty": {"en": "There is no transcript text to summarize.", "zh": "没有可生成纪要的文稿内容。"},
    "studio.notes.err.failed": {"en": "Notes request failed or timed out (60 seconds per call). Check the provider on the AI Proofread page. The transcript is kept.",
                                "zh": "纪要请求失败或超时（每次请求限 60 秒）。请在「AI 校对」页检查服务，文稿已保留。"},
    "studio.notes.err.invalid": {"en": "The provider returned empty, oversized or wrong-language notes. Try again. The transcript is kept.",
                                 "zh": "服务返回的纪要为空、过长或语言不符，请重试。文稿已保留。"},

    # ── transcribe: links ────────────────────────────────────────────
    "studio.link.placeholder": {
        "en": "Or paste a video link — YouTube, Bilibili and more",
        "zh": "或粘贴视频链接——YouTube、B 站等",
    },
    "studio.link.add": {"en": "Add", "zh": "添加"},
    "studio.link.not_link": {"en": "That doesn't look like a link.", "zh": "这看起来不是一个链接。"},
    "studio.link.sub": {
        "en": "Link · {site} — only the audio is downloaded, and deleted afterwards",
        "zh": "链接 · {site}——只下载音频，用完即删",
    },
    "studio.progress.fetch": {"en": "Getting the video info…", "zh": "正在获取视频信息…"},
    "studio.progress.download": {"en": "Downloading the audio… {done} of {total}", "zh": "正在下载音频… {done} / {total}"},
    "studio.progress.download_nosize": {"en": "Downloading the audio… {done}", "zh": "正在下载音频… {done}"},
    "studio.link.err.missing": {
        "en": "Link downloads aren't available in this build.", "zh": "这个版本不支持链接下载。",
    },
    "studio.link.err.unsupported": {
        "en": "This site isn't supported. Try the page link of a single video.",
        "zh": "暂不支持这个网站。请试试单个视频的页面链接。",
    },
    "studio.link.err.playlist": {
        "en": "That's a playlist or channel. Paste the link of a single video.",
        "zh": "这是播放列表或频道，请粘贴单个视频的链接。",
    },
    "studio.link.err.live": {
        "en": "Live streams can't be transcribed. Try again once it has ended.",
        "zh": "直播无法转写，请等直播结束后再试。",
    },
    "studio.link.err.private": {"en": "This video is private.", "zh": "这是私密视频，无法访问。"},
    "studio.link.err.login": {
        "en": "This video needs a signed-in account (members-only, age-restricted, or the site asked to "
              "confirm you're not a bot). ThunderTalk doesn't sign in for you.",
        "zh": "这个视频需要登录账号才能观看（会员专享、年龄限制，或网站要求验证不是机器人）。ThunderTalk 不会代你登录。",
    },
    "studio.link.err.geo": {
        "en": "This video isn't available in your region.", "zh": "这个视频在你所在的地区不可用。",
    },
    "studio.link.err.unavailable": {
        "en": "This video is unavailable — it may have been deleted, or be blocked in your region.",
        "zh": "这个视频无法访问——可能已被删除，或在你所在的地区不可用。",
    },
    "studio.link.err.no_audio": {
        "en": "The site didn't offer a downloadable audio track for this video — it may need a "
              "signed-in account. Try again later, or use another link.",
        "zh": "网站没有为这个视频提供可下载的音频——可能需要登录账号。请稍后再试，或换一个链接。",
    },
    "studio.link.partial": {
        "en": "Only {got} of {total} could be downloaded — the site serves a preview of this video "
              "without signing in. The transcript covers that part only.",
        "zh": "只下载到 {total} 中的 {got}——未登录时网站只提供这个视频的试看片段，文稿只包含这一部分。",
    },
    "studio.link.err.blocked": {
        "en": "The site refused the download for now (rate limit). Wait a minute and try again.",
        "zh": "网站暂时拒绝了下载（访问过于频繁），请稍等一分钟再试。",
    },
    "studio.link.err.network": {
        "en": "Couldn't reach the site. Check your internet connection.",
        "zh": "无法连接到网站，请检查网络连接。",
    },
    "studio.link.err.other": {"en": "Couldn't download this link: {msg}", "zh": "无法下载这个链接：{msg}"},

    # ── transcribe: queue ────────────────────────────────────────────
    "studio.batch.title": {"en": "Queue · {n}", "zh": "队列 · {n}"},
    "studio.batch.go": {"en": "Transcribe all ({n})", "zh": "全部转写（{n}）"},
    "studio.batch.cancel_all": {"en": "Cancel all", "zh": "全部取消"},
    "studio.batch.clear": {"en": "Clear", "zh": "清空"},
    "studio.batch.save_to": {"en": "Save to", "zh": "保存到"},
    "studio.batch.next_to": {"en": "Next to each file", "zh": "原文件旁"},
    "studio.batch.folder": {"en": "Folder…", "zh": "文件夹…"},
    "studio.batch.next_to_hint": {"en": "Results from links go to Downloads.", "zh": "链接的结果保存到「下载」文件夹。"},
    "studio.batch.formats": {"en": "Formats: {list}", "zh": "格式：{list}"},
    "studio.batch.waiting": {"en": "Waiting", "zh": "等待中"},
    "studio.batch.running": {"en": "Working…", "zh": "处理中…"},
    "studio.batch.saved": {"en": "Saved · {files}", "zh": "已保存 · {files}"},
    "studio.batch.failed": {"en": "Failed — {msg}", "zh": "失败——{msg}"},
    "studio.batch.view": {"en": "View", "zh": "查看"},
    "studio.batch.remove": {"en": "Remove from the queue", "zh": "从队列中移除"},
    "studio.batch.cancel_item": {"en": "Cancel this one", "zh": "取消这一项"},
    "studio.batch.finished": {"en": "Queue finished: {ok} of {n} saved", "zh": "队列完成：{n} 项中已保存 {ok} 项"},

    # ── transcribe: history ──────────────────────────────────────────
    "studio.history": {"en": "History", "zh": "历史记录"},
    "studio.history.search": {"en": "Search titles and transcript text…", "zh": "搜索标题和文稿内容…"},
    "studio.history.more": {"en": "Load more", "zh": "加载更多"},
    "studio.history.rename": {"en": "Rename", "zh": "重命名"},
    "studio.history.delete": {"en": "Delete", "zh": "删除"},
    "studio.history.title": {"en": "Transcript title", "zh": "文稿标题"},
    "studio.history.delete_body": {
        "en": "Delete this saved transcript and its notes from this Mac?",
        "zh": "从本机删除这份文稿及其纪要？",
    },
    "studio.history.error": {"en": "Could not save or open history: {msg}", "zh": "无法保存或打开历史记录：{msg}"},

    # ── transcribe: burn subtitles into a video ──────────────────────
    "studio.burn": {"en": "Add subtitles to video…", "zh": "给视频加字幕…"},
    "studio.burn.hard": {"en": "Burn subtitles into the video (always visible)", "zh": "把字幕直接印在画面上（始终可见）"},
    "studio.burn.soft": {"en": "Add a subtitle track (viewer can turn on/off)", "zh": "添加字幕轨（观看时可以开关）"},
    "studio.burn.dialog": {"en": "Save the subtitled video", "zh": "保存带字幕的视频"},
    "studio.burn.need_ffmpeg": {"en": "Burning subtitles needs ffmpeg", "zh": "烧录字幕需要 ffmpeg"},
    "studio.burn.need_ffmpeg_body": {
        "en": "ffmpeg is a free video tool that ThunderTalk uses to write the new video. Install it with "
              "Homebrew by running “brew install ffmpeg” in Terminal, then try again.",
        "zh": "ffmpeg 是一个免费的视频工具，ThunderTalk 用它来写出新视频。请在「终端」里运行"
              "“brew install ffmpeg”通过 Homebrew 安装，然后再试一次。",
    },
    "studio.burn.copy_cmd": {"en": "Copy the command", "zh": "复制命令"},
    "studio.burn.close": {"en": "Close", "zh": "关闭"},
    "studio.progress.probe": {"en": "Reading the video…", "zh": "正在读取视频…"},
    "studio.progress.render": {"en": "Drawing the subtitles…", "zh": "正在绘制字幕…"},
    "studio.progress.encode": {"en": "Writing the video… {pct}%", "zh": "正在写入视频… {pct}%"},
    "studio.burn.saved": {"en": "Saved {name} ({size})", "zh": "已保存 {name}（{size}）"},
    "studio.burn.err.no_ffmpeg": {"en": "ffmpeg wasn't found.", "zh": "没有找到 ffmpeg。"},
    "studio.burn.err.no_video": {"en": "This file has no video picture.", "zh": "这个文件没有视频画面。"},
    "studio.burn.err.failed": {"en": "Couldn't write the video: {msg}", "zh": "无法写出视频：{msg}"},

    # ── speak: engine ────────────────────────────────────────────────
    "studio.engine.title": {"en": "Voice engine", "zh": "语音引擎"},
    "studio.engine.title_clone": {"en": "Voice engine for cloned voices", "zh": "克隆声音所需的语音引擎"},
    "studio.engine.body": {
        "en": "The built-in voices need a one-time {size} download. After that everything runs on this Mac, offline.",
        "zh": "内置音色需要一次性下载 {size}，之后完全在本机离线运行。",
    },
    "studio.engine.body_clone": {
        "en": "Speaking in your own voice uses a second model — a one-time {size} download. It runs on this Mac, offline.",
        "zh": "用你自己的声音朗读需要另一个模型——一次性下载 {size}，在本机离线运行。",
    },
    "studio.engine.title_named": {"en": "{name} voice engine", "zh": "{name} 语音引擎"},
    "studio.engine.size": {"en": "One-time download: {size}.", "zh": "一次性下载 {size}。"},
    "studio.engine.download_named": {"en": "Download {name} ({size})", "zh": "下载 {name}（{size}）"},
    "studio.engine.tag.voxcpm2": {"en": "studio quality, designed voices, cloning · Apple GPU",
                                  "zh": "录音棚音质、按描述设计音色、可克隆 · Apple GPU"},
    "studio.engine.tag.kokoro": {"en": "small and fast, many Chinese voices · runs on the CPU",
                                 "zh": "小巧快速、中文音色多 · CPU 运行"},
    "studio.engine.tag.indextts": {"en": "cloning with emotion control · Apple GPU",
                                   "zh": "克隆并可控制情感 · Apple GPU"},
    "studio.engine.tag.longcat": {"en": "cloning in Chinese and English, long sentences as fast as short ones · Apple GPU",
                                  "zh": "中英文克隆，长句和短句一样快 · Apple GPU"},
    "studio.engine.tag.llada": {"en": "one voice for Chinese and English, starts at once, takes a delivery direction · Apple GPU",
                                "zh": "一个中英文女声，几乎立刻开口，可指定语气 · Apple GPU"},
    "studio.engine.download": {"en": "Download voice engine", "zh": "下载语音引擎"},
    "studio.engine.connecting": {"en": "Connecting…", "zh": "正在连接…"},
    "studio.engine.ready": {"en": "Voice engine is ready", "zh": "语音引擎已就绪"},

    # ── speak: voices ────────────────────────────────────────────────
    "studio.voices.builtin": {"en": "Built-in voices", "zh": "内置音色"},
    "studio.voices.favorites": {"en": "Favourites", "zh": "收藏"},
    "studio.voices.star": {"en": "Keep this voice in Favourites", "zh": "收藏这个音色"},
    "studio.voices.unstar": {"en": "Remove from Favourites", "zh": "取消收藏"},
    "studio.voices.mine": {"en": "My voices", "zh": "我的声音"},
    "studio.voices.mine_sub": {"en": "cloned · {sec} s", "zh": "已克隆 · {sec} 秒"},
    "studio.voices.mine_hint": {
        "en": "Record 5–15 seconds of your own voice and it can read anything you type.",
        "zh": "录 5–15 秒你自己的声音，它就能朗读你输入的任何内容。",
    },
    "studio.voices.clone": {"en": "Clone my voice", "zh": "克隆我的声音"},
    "studio.engine.pick": {"en": "Engine", "zh": "引擎"},
    "studio.voices.no_clone": {"en": "{name} has built-in voices only. Switch to VoxCPM2, IndexTTS or LongCat to use your own voice.",
                               "zh": "{name} 只有内置音色。想用你自己的声音，请切换到 VoxCPM2、IndexTTS 或 LongCat。"},
    "studio.voices.select": {"en": "Select", "zh": "选择"},
    "studio.voices.select_all": {"en": "Select all", "zh": "全选"},
    "studio.voices.done": {"en": "Done", "zh": "完成"},
    "studio.voices.delete_picked": {"en": "Delete selected ({n})", "zh": "删除所选（{n}）"},
    "studio.voices.delete_many_title": {"en": "Delete {n} voices?", "zh": "删除 {n} 个声音？"},
    "studio.voices.rename": {"en": "Rename", "zh": "重命名"},
    "studio.voices.name": {"en": "Voice name", "zh": "声音名称"},
    "studio.voices.edit_text": {"en": "Edit what was said", "zh": "修改朗读内容"},
    "studio.voices.delete": {"en": "Delete", "zh": "删除"},
    "studio.voices.delete_title": {"en": "Delete “{name}”?", "zh": "删除“{name}”？"},
    "studio.voices.delete_body": {
        "en": "The saved recording is removed from this Mac. You can clone the voice again any time.",
        "zh": "保存的录音会从这台 Mac 上删除，之后可以随时重新克隆。",
    },
    "studio.voices.saved": {"en": "Saved voice “{name}”", "zh": "已保存声音“{name}”"},
    "studio.voices.need_text": {
        "en": "This voice has no transcript. Click ⋯ on the voice ▸ Edit what was said.",
        "zh": "这个声音缺少对应文字，请点声音右侧的 ⋯ ▸ 修改朗读内容。",
    },

    # ── speak: text & generation ─────────────────────────────────────
    "studio.text.placeholder": {"en": "Type or paste what you want to hear…", "zh": "输入或粘贴想听的文字…"},
    "studio.text.count": {"en": "{n} characters · about {est}", "zh": "{n} 字 · 约 {est}"},
    "studio.polish.label": {"en": "Polish", "zh": "精修"},
    "studio.polish.tip": {
        "en": "Each sentence is generated four times; the take that reads back correctly and best matches its "
              "neighbours' pitch is kept, and every pause is set by meaning. About four times slower: for voice-overs.",
        "zh": "每句生成 4 遍，留下念得对、和前后句音高最协调的那一遍，句间停顿也按意思逐句安排。大约慢 4 倍，适合做视频配音。",
    },
    "studio.polish.na": {"en": "This engine says a text the same way every time, so there is nothing to choose between.",
                         "zh": "这个引擎每次生成的结果都一样，没有可挑的。"},
    "studio.lang.label": {"en": "Language", "zh": "语言"},
    "studio.lang.auto": {"en": "Detect automatically", "zh": "自动识别"},
    "studio.lang.chinese": {"en": "Chinese", "zh": "中文"},
    "studio.lang.english": {"en": "English", "zh": "英语"},
    "studio.lang.japanese": {"en": "Japanese", "zh": "日语"},
    "studio.lang.korean": {"en": "Korean", "zh": "韩语"},
    "studio.lang.french": {"en": "French", "zh": "法语"},
    "studio.lang.german": {"en": "German", "zh": "德语"},
    "studio.lang.spanish": {"en": "Spanish", "zh": "西班牙语"},
    "studio.lang.italian": {"en": "Italian", "zh": "意大利语"},
    "studio.lang.portuguese": {"en": "Portuguese", "zh": "葡萄牙语"},
    "studio.lang.russian": {"en": "Russian", "zh": "俄语"},
    "studio.speed.label": {"en": "Speed", "zh": "语速"},
    "studio.effect.label": {"en": "Effect", "zh": "效果"},
    "studio.effect.tip": {"en": "A fun effect on the finished voice", "zh": "给读好的声音加一个好玩的效果"},
    "studio.effect.none": {"en": "None", "zh": "无"},
    "studio.effect.cartoon": {"en": "Cartoon", "zh": "卡通"},
    "studio.effect.monster": {"en": "Monster", "zh": "怪兽"},
    "studio.effect.robot": {"en": "Robot", "zh": "机器人"},
    "studio.effect.telephone": {"en": "Telephone", "zh": "电话"},
    "studio.effect.megaphone": {"en": "Megaphone", "zh": "喇叭"},
    "studio.effect.hall": {"en": "Hall", "zh": "大厅"},
    "studio.effect.echo": {"en": "Echo", "zh": "回声"},
    "studio.speak.go": {"en": "Generate speech", "zh": "生成语音"},
    "studio.speak.loading": {"en": "Loading the voice engine…", "zh": "正在加载语音引擎…"},
    "studio.speak.preparing": {"en": "Preparing the voice engine…", "zh": "正在准备语音引擎…"},
    "studio.speak.ready": {"en": "Voice engine ready", "zh": "语音引擎已就绪"},
    "studio.speak.ready_tip": {
        "en": "The voice engine is loaded — speech starts right away.",
        "zh": "语音引擎已加载，点击后立即开始生成。",
    },
    "studio.speak.piece": {"en": "Speaking part {i} of {n}…", "zh": "正在生成第 {i} / {n} 段…"},
    "studio.speak.done": {
        "en": "{dur} of speech, made in {took} · {voice}",
        "zh": "{dur} 的语音，用时 {took} · {voice}",
    },
    "studio.speak.warn": {
        "en": "Part of this passage may sound off — {snippet}. Generating again usually fixes it.",
        "zh": "其中一段可能听起来不自然——{snippet}。再生成一次通常就能解决。",
    },
    "studio.player.keys": {"en": "Space: play / pause · ← →: back / forward 5 s", "zh": "空格：播放 / 暂停 · ← →：后退 / 前进 5 秒"},
    "studio.voices.preview": {"en": "Click ▶ on the right to hear this voice",
                              "zh": "点右侧 ▶ 试听这个声音"},
    "studio.play_failed": {"en": "Couldn't play — check your output device", "zh": "无法播放——请检查输出设备"},
    "studio.save.wav": {"en": "lossless", "zh": "无损"},
    "studio.save.m4a": {"en": "small file", "zh": "体积小"},

    # ── clone dialog ─────────────────────────────────────────────────
    "studio.clone.title": {"en": "Clone a voice", "zh": "克隆声音"},
    "studio.clone.intro": {
        "en": "Record 5–15 seconds of natural speech in a quiet room, or import a clean recording of one person. "
              "It stays on this Mac.",
        "zh": "在安静的环境里录 5–15 秒自然的说话，或导入一段只有一个人、干净的录音。内容只保存在这台 Mac 上。",
    },
    "studio.clone.record": {"en": "Record", "zh": "录音"},
    "studio.clone.import": {"en": "Choose a file…", "zh": "选择文件…"},
    "studio.clone.try_reading": {"en": "Try reading: {text}", "zh": "可以试着朗读：{text}"},
    "studio.clone.sample_en": {
        "en": "“The morning light comes slowly through the window, and I make a cup of tea before the day begins.”",
        "zh": "“The morning light comes slowly through the window, and I make a cup of tea before the day begins.”",
    },
    "studio.clone.sample_zh": {
        "en": "“今天天气很好，我打算先去咖啡店坐一会儿，然后沿着河边慢慢走回家。”",
        "zh": "“今天天气很好，我打算先去咖啡店坐一会儿，然后沿着河边慢慢走回家。”",
    },
    "studio.clone.length": {"en": "{sec} seconds", "zh": "{sec} 秒"},
    "studio.scene.label": {"en": "Way of speaking", "zh": "说法"},
    "studio.scene.auto": {"en": "Auto", "zh": "自动"},
    "studio.scene.main": {"en": "Main recording", "zh": "主录音"},
    "studio.scene.explain": {"en": "Explaining", "zh": "讲解"},
    "studio.scene.chat": {"en": "Chatting", "zh": "聊天"},
    "studio.scene.story": {"en": "Storytelling", "zh": "讲故事"},
    "studio.scene.mixed": {"en": "Chinese–English mix", "zh": "中英夹杂"},
    "studio.scene.opener": {"en": "Opening", "zh": "开场"},
    "studio.scene.tip": {
        "en": "Which of this voice's recordings to clone from. Auto uses the Chinese–English one for mixed text, "
              "the main one otherwise.",
        "zh": "用这个声音的哪一段录音来克隆。自动：中英混合的内容用「中英夹杂」那段，其他用主录音。",
    },
    "studio.scene.add": {"en": "Add a way of speaking…", "zh": "加一种说法…"},
    "studio.scene.remove": {"en": "Remove a way of speaking", "zh": "删除一种说法"},
    "studio.scene.title": {"en": "Another way of speaking for “{name}”", "zh": "给「{name}」加一种说法"},
    "studio.scene.intro": {
        "en": "A clone copies the manner of its recording as much as the voice: one read like an explainer makes a "
              "chat sound like an explainer too. Record this voice once more, speaking the way you will use it.",
        "zh": "克隆不光学音色，也学录音里的讲法：用讲解的语气录的，读聊天内容也会像在讲解。用你要用的那种讲法再录一段。",
    },
    "studio.scene.save": {"en": "Save this recording", "zh": "保存这段录音"},
    "studio.scene.saved": {"en": "Added “{scene}” to {name}", "zh": "已给 {name} 加上「{scene}」"},
    "studio.scene.line.explain": {
        "en": "“You may never have noticed, but a phone charges much more slowly after eighty percent. It isn't "
              "broken: the battery is protecting itself.”",
        "zh": "“你可能没注意过，手机充到百分之八十以后，速度会明显慢下来。这不是坏了，是电池在保护自己。”",
    },
    "studio.scene.line.chat": {
        "en": "“Oh, I have to tell you, I finally tried that new place yesterday. Honestly? Better than I expected, "
              "but the queue was ridiculous.”",
        "zh": "“哎，我跟你说，昨天我去那家新开的店了。说实话，比我想的好吃，就是排队排得有点久。”",
    },
    "studio.scene.line.story": {
        "en": "“It was raining that night, and I was walking home alone. Just before I reached my building, I noticed "
              "someone standing by the door.”",
        "zh": "“那天晚上下着雨，我一个人走在回家的路上。快到楼下的时候，我忽然发现，门口站着一个人。”",
    },
    "studio.scene.line.mixed": {
        "en": "“我今天用 Claude Code 写了一个小工具，然后 push 到 GitHub 上，整个过程也就半个小时。”",
        "zh": "“我今天用 Claude Code 写了一个小工具，然后 push 到 GitHub 上，整个过程也就半个小时。”",
    },
    "studio.scene.line.opener": {
        "en": "“Hey everyone! In this video I'm going to show you something you have definitely never seen before. "
              "Ready? Let's go!”",
        "zh": "“大家好！今天这期视频，我要带你看一个你绝对没见过的东西。准备好了吗？我们开始！”",
    },
    "studio.clone.warn.clipping": {"en": "too loud — move back from the mic", "zh": "音量过大——离麦克风远一点"},
    "studio.clone.warn.trimmed_long": {"en": "only the first ~20 s are used", "zh": "只使用前约 20 秒"},
    "studio.clone.warn.too_quiet": {"en": "too quiet to clone from", "zh": "声音太轻，无法克隆"},
    "studio.clone.warn.short": {"en": "under 5 s — 5–15 s clones better", "zh": "不足 5 秒——5–15 秒效果更好"},
    "studio.clone.warn.noisy": {"en": "background noise is high: record somewhere quieter, with noise suppression off",
                                "zh": "底噪偏高——换个安静的地方录，并关掉设备的降噪"},
    "studio.clone.warn.cut_end": {"en": "the recording stops in the middle of a word: leave a moment of silence at the end",
                                  "zh": "录音停在了一个字的中间——结尾请留一点空白"},
    "studio.clone.said": {"en": "What is said in the recording", "zh": "录音里说的内容"},
    "studio.clone.said_ph": {"en": "The words spoken in the clip…", "zh": "录音里说的话…"},
    "studio.clone.said_hint": {
        "en": "Check the words — a wrong transcript makes the clone worse.",
        "zh": "请核对文字——文字有误会让克隆效果变差。",
    },
    "studio.clone.transcribing": {"en": "Writing out what was said…", "zh": "正在自动识别录音内容…"},
    "studio.clone.name_ph": {"en": "Name this voice", "zh": "给这个声音起个名字"},
    "studio.clone.save": {"en": "Save voice", "zh": "保存声音"},
    "studio.clone.err_mic": {"en": "Couldn't open the microphone: {msg}", "zh": "无法打开麦克风：{msg}"},
    "studio.clone.err_short_rec": {"en": "That was too short — try again.", "zh": "录音太短，请重试。"},
    "studio.clone.err_silent": {
        "en": "Nothing was recorded. Check microphone permission in System Settings ▸ Privacy & Security.",
        "zh": "没有录到声音。请在「系统设置 ▸ 隐私与安全性」里检查麦克风权限。",
    },

    # ── compose (music) ──────────────────────────────────────────────
    "studio.music.progress.load": {"en": "Loading the music model…", "zh": "正在加载作曲模型…"},
    "studio.music.progress.plan": {"en": "Planning the song · {done} / ~{total}", "zh": "正在构思歌曲 · {done} / ~{total}"},
    "studio.music.progress.compose": {"en": "Composing · step {done} / {total}", "zh": "正在作曲 · 第 {done} / {total} 步"},
    "studio.music.progress.render": {"en": "Rendering audio…", "zh": "正在渲染音频…"},
    "studio.music.progress.write": {"en": "Saving the take…", "zh": "正在保存这一版…"},
    "studio.music.progress.take": {"en": "Take {i} of {n}", "zh": "第 {i} / {n} 版"},
    "studio.music.progress.paused": {
        "en": "Paused while you dictate…", "zh": "你正在听写，作曲已暂停…",
    },
    "studio.music.progress.memory_low": {
        "en": "Memory is getting low ({pct} % free)", "zh": "可用内存偏低（剩余 {pct}%）",
    },
    "studio.music.err.memory": {
        "en": "Not enough free memory to compose right now ({pct} % free). Close other apps and try again.",
        "zh": "当前可用内存不足（剩余 {pct}%），暂时无法作曲。请关闭其他应用后重试。",
    },
    "studio.music.err.memory_low": {
        "en": "Stopped to protect your Mac: free memory fell to {pct} %. Finished takes are kept.",
        "zh": "为保护你的 Mac 已停止：可用内存降到了 {pct}%。已完成的版本会保留。",
    },
    "studio.music.err.stalled": {
        "en": "The composer stopped responding and was closed. Finished takes are kept.",
        "zh": "作曲进程没有响应，已被关闭。已完成的版本会保留。",
    },
    "studio.music.err.worker_stopped": {
        "en": "The composer quit unexpectedly. Finished takes are kept.",
        "zh": "作曲进程意外退出。已完成的版本会保留。",
    },
    "studio.music.err.load_failed": {"en": "Couldn't load the music model: {msg}", "zh": "无法加载作曲模型：{msg}"},
    "studio.music.err.failed": {"en": "Composing failed: {msg}", "zh": "作曲失败：{msg}"},
    "studio.compose.take.line": {"en": "Take {i} · seed {seed} · {dur}", "zh": "第 {i} 版 · 种子 {seed} · {dur}"},
    "studio.compose.take.play": {"en": "Play this take", "zh": "播放这一版"},
    "studio.compose.take.export": {"en": "Export WAV…", "zh": "导出 WAV…"},
    "studio.compose.take.repaint": {"en": "Repaint a range…", "zh": "重新生成一段…"},
    "studio.compose.take.delete": {"en": "Delete", "zh": "删除"},
    "studio.compose.take.delete_title": {"en": "Delete take {i}?", "zh": "删除第 {i} 版？"},
    "studio.compose.take.delete_body": {
        "en": "The audio file and its settings are removed from this Mac. Exported copies are kept.",
        "zh": "这一版的音频文件和设置会从这台 Mac 上删除，已导出的副本不受影响。",
    },
    "studio.compose.check.clear": {"en": "{clear} / {total} lines clear", "zh": "{clear} / {total} 行清晰"},
    "studio.compose.check.flagged": {"en": "Check {n} lines", "zh": "有 {n} 行需检查"},
    "studio.compose.model": {"en": "Model", "zh": "模型"},
    "studio.compose.repaint_memory": {
        "en": "Repainting needs more memory on this Mac. Use New take instead.",
        "zh": "这台 Mac 的内存不足以重绘片段，请改用“再生成一版”。",
    },
    "studio.compose.memory": {
        "en": "Uses about {gb} GiB of memory while composing; it is freed when the job ends.",
        "zh": "作曲时约占用 {gb} GiB 内存，任务结束后立即释放。",
    },
    "studio.compose.needs": {"en": "{name} needs a Mac with {gb} GB or more.", "zh": "{name} 需要 {gb} GB 及以上内存的 Mac。"},
    "studio.compose.experimental": {
        "en": "Experimental on this Mac: one take at a time, up to 4 minutes.",
        "zh": "在这台 Mac 上为实验功能：每次一版，最长 4 分钟。",
    },
    "studio.compose.planner": {
        "en": "Plan the song first — better structure (+{size})",
        "zh": "先构思整首歌——结构更好（+{size}）",
    },
    "studio.compose.installed": {"en": "Installed", "zh": "已安装"},
    "studio.compose.mode.song": {"en": "Song with vocals", "zh": "带人声的歌曲"},
    "studio.compose.mode.bgm": {"en": "Background music", "zh": "背景音乐"},
    "studio.compose.style": {"en": "Style", "zh": "风格"},
    "studio.compose.style_ph": {
        "en": "e.g. warm indie pop, acoustic guitar, soft female vocal, 90s feel",
        "zh": "例如：温暖的独立流行，木吉他，柔和女声，90 年代感觉",
    },
    "studio.compose.lyrics": {"en": "Lyrics", "zh": "歌词"},
    "studio.compose.lyrics_ph": {
        "en": "[verse]\nYour own words, one line per sung line\n\n[chorus]\n…",
        "zh": "[verse]\n你自己写的歌词，每行一句\n\n[chorus]\n…",
    },
    "studio.compose.insert": {"en": "Insert section", "zh": "插入段落"},
    "studio.compose.odd_tags": {
        "en": "{tags}: not a usual section name", "zh": "{tags}：不是常见的段落名",
    },
    "studio.compose.length": {"en": "Length", "zh": "时长"},
    "studio.compose.bpm": {"en": "BPM", "zh": "速度 BPM"},
    "studio.compose.auto": {"en": "Auto", "zh": "自动"},
    "studio.compose.language": {"en": "Sung in", "zh": "演唱语言"},
    "studio.compose.takes": {"en": "Takes", "zh": "版本数"},
    "studio.compose.seed": {"en": "Seed", "zh": "种子"},
    "studio.compose.random": {"en": "Random", "zh": "随机"},
    "studio.compose.estimate": {
        "en": "M3 Max reference: about {each} per take ({total} in all), plus model loading.",
        "zh": "M3 Max 参考：每版约 {each}（共约 {total}），另需加载模型的时间。",
    },
    "studio.compose.go": {"en": "Compose", "zh": "开始作曲"},
    "studio.compose.blocked": {
        "en": "Waiting for the other Studio job to finish.", "zh": "请等工作室里的另一项任务完成。",
    },
    "studio.compose.done": {"en": "{n} takes ready · took {took}", "zh": "已生成 {n} 版 · 用时 {took}"},
    "studio.compose.takes_title": {"en": "Takes", "zh": "生成的版本"},
    "studio.compose.footer": {
        "en": "Describe style by genre, mood and instruments. Don't name real artists or reuse existing lyrics"
              " or melodies. When sharing, disclose AI-generated music through your platform or distributor.",
        "zh": "请用流派、情绪和乐器来描述风格。不要写真实歌手的名字，也不要使用现有的歌词或旋律。"
              "发布时，请通过平台或发行商标注 AI 生成的音乐。",
    },
    'studio.music.err.no_asr': {"en": 'Install Qwen3-ASR to check the sung lyrics.', "zh": '请下载 Qwen3-ASR 来检查演唱的歌词。'},
    'studio.compose.long': {"en": 'Allow up to 10 minutes (see the time estimate)', "zh": '允许最长 10 分钟（请查看预计耗时）'},
    'studio.compose.sung.title': {"en": 'Sung lyrics ▾', "zh": '演唱歌词 ▾'},
    'studio.compose.sung.advice': {"en": 'Suggestions — listen and adjust. Only the sung text goes to the model.', "zh": '建议读音，请试听后调整。模型只使用右侧的演唱歌词。'},
    'studio.compose.sung.reset': {"en": 'Reset', "zh": '重置'},
    'studio.compose.check.advice': {"en": 'Lyric check is advice: words may be unclear over the music. Listen before changing a take.', "zh": '歌词检查仅供参考：伴奏可能影响识别。请先试听再修改。'},
    'studio.compose.check.approximate': {"en": 'Line timing is approximate; review the range before repainting.', "zh": '行时间为粗略范围；重绘前请确认起止时间。'},
    'studio.compose.check.heard': {"en": 'Heard: {text}', "zh": '听到：{text}'},
    'studio.compose.check.not_heard': {"en": 'not heard', "zh": '未听到'},
    'studio.compose.check.play_line': {"en": 'Play line', "zh": '试听这一行'},
    'studio.compose.check.edit_sung': {"en": 'Edit sung lyrics', "zh": '编辑演唱歌词'},
    'studio.compose.check.repaint_line': {"en": 'Repaint this line…', "zh": '重绘这一行…'},
    'studio.compose.check.new_take': {"en": 'New take', "zh": '再生成一版'},
    'studio.compose.check.details': {"en": 'Lyric check ▾', "zh": '歌词检查 ▾'},
    'studio.compose.check.running': {"en": 'Checking sung lyrics…', "zh": '正在检查演唱歌词…'},
    'studio.compose.check.finished': {"en": 'Lyric check ready', "zh": '歌词检查已完成'},
    'studio.compose.check.retry': {"en": 'Retry lyric check', "zh": '重新检查歌词'},
    'studio.compose.check.download': {"en": 'Download Qwen3-ASR · 879 MB', "zh": '下载 Qwen3-ASR · 879 MB'},
    'studio.compose.check.range_advice': {"en": 'Choose the range in seconds. The transitions at the edges are blended.', "zh": '请以秒为单位选择范围，边缘会平滑衔接。'},
    'studio.compose.check.start': {"en": 'Start (s)', "zh": '开始（秒）'},
    'studio.compose.check.end': {"en": 'End (s)', "zh": '结束（秒）'},

    "studio.compose.rules.warning": {"en": "Artist reference: {names}. Describe genre, mood and instruments instead.", "zh": "艺人相关描述：{names}。建议改用流派、情绪和乐器。"},
    "studio.compose.rules.remove": {"en": "Remove", "zh": "移除"},


    "studio.compose.check.flagged_one": {"en": "Check {n} line", "zh": "有 {n} 行需检查"},

    "studio.compose.converting": {"en": "Preparing XL bf16 checkpoint · {pct}%", "zh": "正在准备 XL bf16 模型 · {pct}%"},


    # ── Speak ▸ dialogue (MOSS-TTSD) ──
    "studio.speak.mode.single": {"en": "One voice", "zh": "单人"},
    "studio.speak.mode.dialogue": {"en": "Dialogue", "zh": "多人对话"},
    "studio.dialogue.title": {"en": "Multi-speaker dialogue", "zh": "多人对话"},
    "studio.dialogue.body": {
        "en": "Write the script one turn per line, as “Name: what they say”. Up to five speakers, spoken in one pass with natural turn-taking.",
        "zh": "每行写一句，格式是「名字：台词」。最多五人，一次生成，轮流说话很自然。"},
    "studio.dialogue.memory": {
        "en": "Heavy on memory: it uses about 18 GB while speaking, so other apps may slow down until it finishes. Offered on Macs with 32 GB or more.",
        "zh": "内存压力较大：生成时约占 18 GB，期间其他应用可能变慢，生成结束后释放。仅在 32 GB 及以上内存的 Mac 上提供。"},
    "studio.dialogue.download": {"en": "Download dialogue model ({size})", "zh": "下载对话模型（{size}）"},
    "studio.dialogue.ready": {"en": "Dialogue model is ready", "zh": "对话模型已就绪"},
    "studio.dialogue.downloading": {"en": "Downloading the dialogue model", "zh": "正在下载对话模型"},
    "studio.dialogue.placeholder": {
        "en": "Host: Welcome back to the show.\nGuest: Thanks for having me.\nHost: Let's get started.",
        "zh": "主持人：欢迎回到节目。\n嘉宾：谢谢邀请，很高兴来。\n主持人：那我们开始吧。"},
    "studio.dialogue.voices": {"en": "Voices", "zh": "音色"},
    "studio.dialogue.no_speakers": {"en": "Speakers appear here as you write the script.", "zh": "写好台词后，这里会列出每个角色。"},
    "studio.dialogue.go": {"en": "Generate dialogue", "zh": "生成对话"},
    "studio.dialogue.loading": {"en": "Loading the dialogue model…", "zh": "正在加载对话模型…"},
    "studio.dialogue.speaking": {"en": "Speaking the dialogue…", "zh": "正在生成对话…"},
    "studio.dialogue.playing": {"en": "Playing while the rest is made…", "zh": "边生成边播放…"},
    "studio.dialogue.waiting": {"en": "Waiting for memory to free up…", "zh": "正在等待内存释放…"},
    "studio.dialogue.done": {"en": "{dur} · {n} speakers · took {took}", "zh": "{dur} · {n} 人 · 用时 {took}"},
    "studio.dialogue.err.empty": {"en": "Write a script first.", "zh": "请先写台词。"},
    "studio.dialogue.err.format": {"en": "Write one turn per line, as “Name: what they say”.", "zh": "请每行写一句，格式是「名字：台词」。"},
    "studio.dialogue.err.too_many": {"en": "Up to five speakers.", "zh": "最多五个角色。"},
    "studio.dialogue.err.too_long": {"en": "The script is too long; keep it under 4,000 characters.", "zh": "台词太长了，请控制在 4000 字以内。"},
    "studio.dialogue.err.voice": {"en": "Pick a voice for every speaker.", "zh": "请给每个角色选一个音色。"},
    "studio.dialogue.err.not_found": {"en": "A chosen voice is no longer available; pick another.", "zh": "选中的音色已不存在，请换一个。"},
    "studio.dialogue.err.transcript_required": {
        "en": "That saved voice has no reference transcript; add one in its settings.",
        "zh": "这个音色没有参考文本，请先在音色设置里补上。"},
    "studio.dialogue.err.unsupported": {"en": "Dialogue needs a Mac with 32 GB of memory or more.", "zh": "多人对话需要 32 GB 及以上内存的 Mac。"},
    "studio.dialogue.err.no_model": {"en": "Download the dialogue model first.", "zh": "请先下载对话模型。"},
    "studio.dialogue.err.memory": {
        "en": "Not enough free memory for dialogue right now ({pct} % free). Close some apps and try again.",
        "zh": "当前可用内存不足（剩余 {pct}%），暂时无法生成对话。请关闭一些应用后重试。"},
    "studio.dialogue.err.memory_low": {
        "en": "Stopped to protect your Mac: free memory fell to {pct} %.",
        "zh": "为保护你的 Mac 已停止：可用内存降到了 {pct}%。"},
    "studio.dialogue.err.stalled": {"en": "The dialogue process stopped responding and was closed.", "zh": "对话进程没有响应，已被关闭。"},
    "studio.dialogue.err.worker_stopped": {"en": "The dialogue process quit unexpectedly.", "zh": "对话进程意外退出。"},
    "studio.dialogue.err.failed": {"en": "Dialogue failed: {msg}", "zh": "生成对话失败：{msg}"},

}
