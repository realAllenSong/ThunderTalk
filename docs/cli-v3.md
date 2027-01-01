# CLI v3 / 命令行 v3

`ThunderTalk --cli <command> …` or `PYTHONPATH=$PWD python -m thundertalk --cli …`.
The packaged binary never starts the GUI, requests permissions, or takes the GUI
instance lock. It can run while the app is open. `status` reports `cli_version: 3`
and `capabilities`. `--help` is available on every command.

打包程序不会打开窗口、弹出权限请求或占用 GUI 单实例锁，可与应用同时运行。
`status` 返回 `cli_version: 3` 和能力列表；各命令均支持 `--help`。

## Commands / 命令

| Command | Inputs, options and outputs / 输入、选项、输出 |
| --- | --- |
| `transcribe INPUT… --out FILE` | One file or URL. `--out-dir DIR` selects batch mode, including one item. / 单文件或网址；`--out-dir` 启用批处理。 |
| `transcribe INPUT… --out-dir DIR` | Mixed files/URLs, sequential, continue on errors; title-based unique filenames. `--format txt\|md\|srt\|vtt\|json`, or `--formats md srt json`. / 文件和网址混合，顺序处理、失败后继续，按标题生成不重名文件。 |
| `notes INPUT --out notes.md` | Media/URL or existing txt/json/md/srt/vtt. Uses the AI Proofread page's configured ready provider/model; `--provider ID --model ID` override this call. The same provider may be local or remote. / 媒体、网址或已有文稿；沿用 AI 校对的服务和模型，也可单次覆盖。 |
| `burn VIDEO --out video.mp4` | Transcribe first; `--subtitles FILE.srt\|vtt\|json` uses existing cues. Default burns pixels with Studio's font renderer; `--soft` muxes a selectable track. MP4/MOV/M4V output; ffmpeg required. / 默认先转写，也可提供字幕；`--soft` 为可选字幕轨，需 ffmpeg。 |
| `translate INPUT --target cmn --out t.txt` | SeamlessM4T speech→text translation, local media or URL. Long audio runs in 30 s units. / 本地媒体或网址的语音翻译，长音频按 30 秒处理。 |
| `translate --text TEXT --source-language eng --target cmn --out t.txt` | Text→text translation; `--text-file FILE` alternative. Use ISO-639-3 codes (`eng`, `cmn`, `jpn`, …). No translated speech generation is offered by the app. / 文字翻译，也可读文件；语言使用三字母代码。应用没有译文语音生成功能。 |
| `speak --text TEXT --out hi.wav` | Or `--text-file FILE`; `.wav`, `.m4a`, `.mp3`. `--engine auto\|best\|apple\|kokoro\|phonon\|voxcpm2\|indextts\|longcat\|llada`, `--voice ID`, `--language auto\|zh\|en`, `--speed 0.5…2`, `--style "warm, a bit fast"` (delivery direction for `--engine voxcpm2`, `llada`, `gemini` and OpenAI `gpt-*-tts`; `indextts` takes the emotion it names: happy, angry, sad, afraid, disgusted, melancholic, surprised, calm; ignored with a warning elsewhere), `--model` (cloud engines: TTS model for this call). / 朗读选项与 v2 相同，并支持保存的克隆声音；`--style` 用自然语言指定语气（VoxCPM2、LLaDA、Gemini、OpenAI gpt-*-tts；IndexTTS 只认其中的情绪词）。 |
| `voices [list] --engine auto` | Built-in `voices` and saved `my_voices`; legacy `voices --engine …` still works. / 内置与“我的声音”；兼容旧语法。 |
| `voices add AUDIO --name NAME [--transcript TEXT]` | Prepare the same 24 kHz reference as Studio (3–20 s, silence/level checks). `--transcript-file FILE` alternative. Returns `my:<id>` and quality warnings. No weights are trained. / 与应用相同的参考音频处理和质量检查；返回保存的声音 ID，不训练权重。 |
| `voices rename my:ID --name NAME` | Rename a saved voice. / 重命名。 |
| `voices edit my:ID --transcript TEXT` | Edit reference text, or `--transcript-file FILE`. Cloned synthesis requires reference text: `speak --voice my:ID --engine voxcpm2 …` (or `indextts`). / 修改参考文稿；克隆朗读需提供文稿。 |
| `voices remove my:ID` | Remove a saved reference. / 删除保存的参考声音。 |
| `history list [--query TEXT --offset 0 --limit 50]` | Search Studio transcript titles/text, paginated; distinct from dictation history. / 分页搜索工作室文稿，区别于听写历史。 |
| `history show ID` | Full transcript and metadata, including notes and speaker names. / 完整文稿、笔记和说话人名。 |
| `history export ID --out FILE [--format FORMAT]` | Any of the five transcript formats; Markdown includes notes. / 五种格式，Markdown 包含笔记。 |
| `history rename ID --title TITLE` | Rename a transcript. / 重命名文稿。 |
| `history edit ID --speaker-name S01=NAME [--notes-file notes.md]` | Repeat `--speaker-name` for more speakers; update saved notes. / 可多次指定说话人名，也可更新笔记。 |
| `history delete ID` | Delete one Studio transcript by its validated ID. / 按 ID 删除文稿。 |
| `models list [--kind asr\|translation\|tts\|music]` | Catalog IDs, readiness, compatibility, download size. / 模型目录、可用状态、兼容性和大小。 |
| `models download ID [--planner]` | Explicit online download, including optional runtime components; progress events. Planner is for music. / 显式联网下载，含所需运行组件；作曲可含规划模型。 |
| `models activate ID` | Persist the ASR, Speak engine/voice or Compose default; already-running GUI picks settings up on restart. The single translation model is usable immediately by `translate`. / 保存默认模型；已打开的 GUI 重启后读取。翻译只有一个固定模型，CLI 可直接使用。 |
| `batch JOBS [--redo] [--stop-on-error]` | Many jobs from one file, one per line: a JSON argv array, `{"argv": [...]}` or a plain command line; `#` comments. Jobs whose `--out` exists are skipped, so a stopped batch resumes. One failure does not stop the rest. / 一个文件里的多条任务；已有输出的跳过，可断点续跑；一条失败不影响其余。 |
| `jobs` | The running app's queue: id, command, client, state, seconds; `service: false` when the app is not running. / 应用中的任务队列；应用未运行时 `service: false`。 |
| `serve [--port 8765 --host 127.0.0.1 --asr ID --tts auto]` | Local speech API until Ctrl-C: `WS /v1/realtime/transcribe` (streaming recognition, VAD segments, partial + final), `POST /v1/audio/speech` (streamed speech: Phonon for English when it is downloaded, else Kokoro), `GET /v1/audio/voices`, `POST /v1/audio/transcriptions`, `GET /health`. See below. / 本地语音接口：流式识别（WebSocket）、流式朗读、声音列表、文件转写。 |
| `foley VIDEO --out OUT [--prompt TEXT --audio-out SFX.wav --steps 50 --seed N]` | Sound effects in sync with the picture (HunyuanVideo-Foley XXL, Tencent): `.mp4/.mov/.m4v` writes the video with the new sound (picture copied, original sound replaced), `.wav` the sound alone (48 kHz; mono .wav, stereo track in the video); clips over 15 s run in overlapping windows. Needs `models download hunyuanvideo-foley --accept-license` (~15 GB; Tencent Hunyuan Community License, not valid in the EU, UK or South Korea). / 按画面自动配音效：输出视频则替换原声，输出 .wav 只有音效；超过 15 秒分段生成。需先下载约 15 GB 并接受腾讯许可协议（不适用于欧盟、英国、韩国）。 |
| `status` | App/CLI versions, capabilities, models, TTS engines, permissions, ffmpeg, cloud providers (key present, never the key). / 版本、能力、模型、权限、ffmpeg 及云端服务商。 |
| `cloud list` | Providers, whether a key is set (`keychain`/`env`/`none`), base URL, models. / 服务商、是否有密钥、接口地址、模型。 |
| `cloud set-key PROVIDER` | Reads the key from stdin (never argv) and stores it in the macOS Keychain. Refused over MCP. / 从标准输入读取密钥并存入钥匙串；MCP 不接受。 |
| `cloud remove-key PROVIDER` · `cloud test PROVIDER` | Delete the key; one cheap authenticated call. / 删除密钥；一次低成本的验证调用。 |
| `cloud set PROVIDER [--base-url URL --asr-model M --tts-model M --voice V]` | Non-secret settings; `custom` needs `--base-url`. / 非机密设置；`custom` 需要接口地址。 |

Cloud engines are opt-in: ASR `--engine PROVIDER:MODEL` (`openai:gpt-transcribe`,
`gemini:gemini-3.8-flash`, `groq:whisper-large-v3-turbo`, `elevenlabs:scribe_v2`,
`custom:<model>`), TTS `--engine openai|gemini|elevenlabs|custom --voice PROVIDER:VOICE`.
`auto` and `best` never pick one. Errors: `cloud_no_key`, `cloud_auth`, `cloud_quota`,
`cloud_network`, `cloud_timeout`, `cloud_too_large`, `cloud_bad_request`,
`cloud_bad_response`, `cloud_unsupported`; messages never contain a key.
云端引擎需显式指定，`auto`/`best` 不会选择；错误信息不含密钥。

ASR commands accept `--engine auto|best|apple|MODEL_ID`, `--language auto|zh|en|…`,
and `--speakers` (MOSS). `auto` uses the dictation setting then Apple; `best`
chooses the most accurate downloaded ASR (Qwen3 1.7B first). Inference never
implicitly downloads weights. For TTS, `best` tries VoxCPM2, IndexTTS, LongCat, LLaDA,
Phonon (English only), Kokoro (these two skipped for mixed Chinese/English), then Apple.

ASR 命令支持引擎、语言及 `--speakers`；`auto` 沿用听写设置，`best` 优先已下载的
Qwen3 1.7B。推理不会隐式下载模型；朗读的 `best` 依次尝试 VoxCPM2、IndexTTS、
LongCat、LLaDA、Phonon（只说英文）、Kokoro（这两个在中英混合时跳过）、Apple。

`transcribe`, `notes` and speech `translate` accept `--start SECONDS`,
`--end SECONDS`, `--max-seconds SECONDS` (ffmpeg required). The download is still
complete; only decoding/inference is limited. Transcript times are relative to
the selected clip, and the result's `start` records the offset. `transcribe`
also accepts `--timestamps` for TXT, repeatable `--speaker-name S01=NAME`,
`--save-history` (opt-in), and `--notes [--provider ID --model ID]` for each input.
If notes fail after ASR, transcripts/history are retained; the result has
`code: notes_failed`, `notes_error`, output paths and exit status 1.
Without `--save-history`, CLI v2's no-history-write behavior is preserved.

笔记失败时仍保留已完成文稿和历史，返回 `notes_failed` 及 `notes_error`。
以上三个媒体命令可设置起止时间或最长秒数（需 ffmpeg）；下载仍为完整音频，字幕时间
相对所选片段。转写还支持 TXT 时间戳、说话人改名、可选保存历史和逐项生成笔记。

## Compose / 作曲

```sh
"$TT" --cli compose --instrumental --style "warm piano, acoustic guitar" --length 10 --model turbo --planner off
"$TT" --cli compose --song --style "Mandarin pop" --lyrics-file song.txt --sung-lyrics sung.json --language zh --length 120 --bpm 100 --takes 2 --seed 42 --model xl --planner on --out-dir ./songs
"$TT" --cli compose lyrics --lyrics-file song.txt --language zh --remember 'ThunderTalk=桑德托克'
"$TT" --cli compose lyrics --forget ThunderTalk
"$TT" --cli compose check ./songs/JOB/take-1.wav
"$TT" --cli compose another ./songs/JOB/take-1.wav --sung-lyrics revised.json
"$TT" --cli compose repaint ./songs/JOB/take-1.wav --start 2 --end 8 --sung-lyrics revised.json
"$TT" --cli compose list --out-dir ./songs
"$TT" --cli compose show ./songs/JOB/take-1.wav
"$TT" --cli compose export ./songs/JOB/take-1.wav --out ./chosen.wav
"$TT" --cli compose delete ./songs/JOB/take-1.wav
```

Lyrics can be inline (`--lyrics`) or a UTF-8 file, with `[Verse]`, `[Chorus]`,
and other section tags. `sung.json` maps whole shown lines to their sung form;
section tags remain intact. `compose lyrics` previews automatic Chinese/English
pronunciation suggestions and manages remembered words. Omitting an override
restores automatic suggestions. Artist mentions produce a nonblocking `warning`
array in stage and result events. Generation uses a unique job directory under
`~/Music/ThunderTalk` by default and preserves WAV + JSON metadata + repaint
latents. Export copies WAV and JSON; repaint needs the original latents beside
the original take. Delete removes that take's three predictable files.

歌词支持内联或 UTF-8 文件及段落标签；`sung.json` 按整行覆盖实际演唱文本。
`compose lyrics` 预览自动发音建议并管理记忆词。艺人名只产生 `warning`，不会阻止生成。
默认保存在 `~/Music/ThunderTalk` 下的独立任务文件夹；重绘需原始隐变量文件。

Studio's hardware tiers and memory admission/watchdog apply: minimum 16 GB,
XL ≥32 GB, planner ≥24 GB, 10–600 s (≤240 s and one take below 24 GB), 1–5 takes,
BPM 30–300, seed 0…4294967295. Default CLI generation is one 30 s take, planner
off; model is the saved Compose choice or Turbo. `--dit-backend auto|mlx|mps`
defaults to Studio's hardware choice. `another` inherits the source style,
lyrics, model and duration with a fresh seed; use `--seed` to reproduce it.
Lyric checks run after the music worker exits and are advisory. Without Qwen ASR,
the take succeeds with `lyric_check.status: unavailable` and `code: music:no_asr`.
Instrumentals report `status: instrumental`. Completed takes are returned even
when a later take fails. SIGINT cancels a job and the worker is terminated/reaped.

硬件分档、内存准入和运行时保护与工作室相同。默认生成一个 30 秒版本、不规划；
另一个版本继承原参数并使用新种子。歌词检查在作曲进程退出后进行，结果仅供参考；
没有 ASR 时仍保留成品。后续失败也会返回已完成版本。SIGINT 取消并清理子进程。

## JSON-lines protocol / JSON 行协议

Stdout is UTF-8 JSON objects, one per line; native/model logs go to stderr.
Normal invocation exits 0 on complete success, 1 on any failure. `--help` is
human-readable. Unknown arguments produce `bad_args` with exit 1.

```json
{"type":"stage","label":"download"}
{"type":"progress","label":"download","value":0.42,"bytes_done":420,"bytes_total":1000}
{"type":"progress","label":"planning","value":0.5,"done":16,"total":32}
{"type":"progress","label":"diffusion","value":0.125,"done":1,"total":8}
{"type":"result","ok":true,"output":"/absolute/path.md","title":"Video title"}
{"type":"result","ok":false,"code":"no_provider","error":"Choose a ready provider…"}
```

`value` is 0…1, or `null` for unknown-size progress; labels identify the phase
and progress can restart between phases/takes. Batch events include zero-based
`item` and original `input`. Each item emits a result, followed by a final summary
(`ok`, `items`, `succeeded`, `failed`; `code: batch_failed` if any failed).
Compose emits a result per zero-based `take` with `metadata` and `lyric_check`,
then a summary with `takes`. Do not assume that the first result is the final
one: consume until process exit. Result objects are additive; callers should
ignore unknown fields. `transcribe` returns output(s), format(s), engine,
duration, processing seconds, entries, title, source URL/duration and start.
No success is reported for a members-only preview served as a complete video.

标准输出仅含 JSON 行，日志写 stderr。`value` 为 0…1 或未知总量时的 `null`。
批处理逐项返回结果，最后汇总；作曲逐版本返回，再汇总。必须读到进程退出，
不要把第一条 result 当作最终结果。字段会扩展，调用方应忽略未知字段。

| Stable `code` | Meaning / 含义 |
| --- | --- |
| `bad_args`, `not_found`, `permission_denied`, `disk_full`, `failed`, `cancelled` | Arguments, paths, OS access/storage, other failure, SIGINT / 参数、路径、权限、磁盘、其他失败、取消。 |
| `no_model`, `tts_missing`, `no_speech`, `decode`, `locale_unsupported`, `unavailable`, `memory`, `model_busy` | Model, decoding, Apple locale/availability or admission / 模型、解码、系统语言或内存准入。 |
| `missing`, `unsupported`, `playlist`, `live`, `private`, `login`, `geo`, `unavailable`, `no_audio`, `blocked`, `network`, `other` | Unchanged `links.LinkError` codes (including Bilibili membership/preview → `login`) / 原有网址错误码，会员预览为 `login`。 |
| `no_provider`, `empty`, `too_long`, `invalid`, `failed` | Notes provider/configuration, empty/oversized input, invalid provider response, provider failure / 笔记服务、输入及响应错误。 |
| `ffmpeg_missing`, `burn_no_video`, `burn_failed`, `bad_transcript` | Subtitle dependency, video, encoding or transcript import / 字幕依赖、视频、编码或文稿导入。 |
| `bad_reference`, `transcript_required` | Unusable clone clip or missing reference text / 克隆参考音频或文稿问题。 |
| `music:memory`, `music:memory_low`, `music:stalled`, `music:load_failed`, `music:failed`, `worker_stopped`, `bad_take` | Same Compose admission/abort causes as the app; memory errors include `free_percent` / 同应用的作曲准入和中止原因。 |
| `batch_failed`, `notes_failed` | At least one item or optional notes failed; inspect `items` / 至少一项失败，查看逐项结果。 |

## Batch and the job service / 批处理与任务队列

While the app runs it is also a local job service. `transcribe`, `speak`,
`translate`, `notes`, `burn` and `compose` hand their work to it over a Unix
socket in `$TMPDIR` that only your user can open (the MCP server runs the same
command line, so agents get this too):

- **One job at a time, in order.** Ten agents calling at once queue instead of
  loading ten models; memory stays bounded. The first event is
  `{"type":"queued","position":n}`.
- **One copy of each model.** A transcription with the dictation model uses the
  app's loaded engine (`stage: engine_shared`); voice engines stay loaded between jobs.
- **Dictation first.** No job starts while you dictate or within 1.5 s after
  (`stage: yield`); long jobs also pause between units of work.
- **Cancel by hanging up.** Ctrl-C or a killed agent cancels its job, queued or running.
- **Wait, don't fail.** When memory or the shared model slot is taken, a job
  emits `stage: waiting` with a `reason` and retries for up to `THUNDERTALK_WAIT`
  seconds (default 900) before failing with `memory` or `model_busy`.

Without the app, commands run in their own process as before; the waiting
rules still apply. `THUNDERTALK_LOCAL=1` always runs in the calling process.
Relative paths are resolved before a job is handed over.

`batch` runs each line as one of these jobs. Through the app every job goes to
the queue; without it, a recognizer or voice engine is loaded once for the whole
file. Events carry a zero-based `item`; the final result lists `items` and
counts `succeeded`, `failed`, `skipped` and `not_run`.

```text
# jobs.txt
transcribe ~/talks/a.m4a --out ~/talks/a.md
["speak", "--text-file", "intro.txt", "--voice", "voxcpm2:lively-explainer-zh", "--out", "intro.wav"]
{"argv": ["translate", "--text", "Hello", "--source-language", "eng", "--target", "cmn", "--out", "t.txt"]}
```

应用运行时即本地任务服务：重任务经仅限当前用户的套接字排队，一次一个、按先后执行；
听写模型直接复用，不重复加载；听写时及结束后 1.5 秒内不开始任务；调用方断开即取消；
内存或模型槽被占时等待（`THUNDERTALK_WAIT`，默认 900 秒）而不是立刻失败。
未打开应用时照旧在本进程运行；`THUNDERTALK_LOCAL=1` 强制本进程。`batch` 每行一条任务。

## Studio capability audit / 工作室功能对照

Inspected `studio_page.py`, every module in `ui/studio/`, Models and AI Proofread,
plus the core translation APIs. All processing and persisted-library operations
are exposed above. The following interactive affordances intentionally remain
in the GUI; their data is available to the CLI caller:

已检查工作室全部模块、模型页、AI 校对页及翻译核心 API。处理与库管理均已提供命令。
以下交互保留在 GUI，相关数据仍可由调用方读取：

| Studio capability | CLI mapping or reason / 命令或未提供的原因 |
| --- | --- |
| Drop/pick/paste files and share links, model/language choice, speakers, timestamps, exports | `transcribe`, flags and five formats. / 输入参数与五种导出格式。 |
| Batch formats/destination, notes per item, history | `transcribe --out-dir --formats --notes --save-history`. / 批量导出、逐项笔记和历史。 |
| Search/open/rename/delete history; rename speakers; save/copy notes | `history` CRUD/edit/export; `notes --out`, `history show` includes notes. / 历史管理及笔记输出。 |
| Burn/selectable subtitles | `burn` and `--soft`, existing or newly transcribed cues. / 烧录或软字幕。 |
| Speak text/language/speed, built-in and My voices, audio formats | `speak`, `voices add/list/rename/edit/remove`. / 朗读及声音库。 |
| Record a cloning reference with the microphone | Import a recording with `voices add`; headless commands do not start capture or request microphone permission. / 导入录音；不在无界面命令里启动麦克风或请求权限。 |
| Compose song/BGM, tagged lyrics, sung text suggestions/overrides/reset/remember, model/planner/length/BPM/language/takes/seed, artist advisory | `compose` and `compose lyrics`. / 作曲及演唱发音管理。 |
| Take lyric check/retry/details, another take, full/line-range repaint, export/delete | `compose check/another/repaint/show/export/delete`; check returns per-line ranges. / 逐行检查结果和时间范围支持调用方重绘。 |
| Engine/model downloads and cancellation | `models list/download/activate`; SIGINT cancels active work. / 模型管理与 SIGINT。 |
| Speech/text translation and Review edits | `translate INPUT` / `--text` / `--text-file`; caller reviews/edits text before translation. The confirmation popup is GUI-only. / 调用方审阅文字，确认弹窗仅在 GUI。 |
| Playback/preview voices or takes, seek/play one lyric line | Output audio and check ranges are returned; caller owns playback. CLI does not open a player/window. / 返回音频与范围，由调用方播放。 |
| Clipboard buttons, reveal/export dialogs, expandable panels, section insertion menu, format checkboxes, select-all | Files/JSON/flags replace these widgets; caller can use `pbcopy`, editors and its own UI. / 用文件、JSON、参数替代控件。 |
| Add/remove/cancel/retry individual live queue rows during a running batch | Batch argv is a fixed job; rerun chosen inputs, or SIGINT the job. No interactive queue protocol. / 批处理输入固定，可重跑选定项或中止整个任务。 |
| Warm-up/idle unload, elapsed/ETA display, persistent last UI choices | Workers unload on exit; stage/progress/timing fields let callers display status. CLI changes defaults only via explicit management. / 进程退出即卸载；调用方显示状态，显式管理才保存默认选择。 |

Neural TTS and translation also use the shared core job lease and check free
memory before loading. Resident GUI heaps still count against Compose admission.
Shared dictation priority and alternate-model slots coordinate CLI v3 with an app
running this version of the code. Older installed apps have no shared-priority
signal; updating/restarting the app is required for cross-process yielding.
Activation updates settings on disk and cannot hot-swap an older GUI's resident
model. No inference uses the benchmark lock automatically: that machine-specific
lock belongs to the test harness, not installed ThunderTalk.

跨进程优先级需应用也运行此版本；旧安装包没有共享信号，需更新并重启。
激活写入磁盘配置，不热切换旧 GUI 的驻留模型。测试机专用的 benchmark 锁不属于产品。

## MCP

`ThunderTalk --mcp` (packaged app) or `python -m thundertalk --mcp` (checkout) runs a
stdio server whose 18 tools are thin CLI wrappers: `transcribe_file` (also URLs; `speakers`, `word_times`),
`transcribe_inputs`, `meeting_notes`, `subtitle_video`, `translate_local`, `compose_music`, `speak_text`
(`subtitles_path`, `style`, `model`), `speak_dialogue`, `align_text`, `make_sound_effect`, `add_sound_to_video`,
`list_local_voices`, `manage_local_voice`, `transcript_history`, `manage_models`,
`local_status`, `run_batch` (a list of argv arrays → `batch`). Partial batch/Compose results are returned intact even when `ok` is false.
`studio_command(command, arguments)` exposes every CLI option
as an argv array without shell interpolation. Inside the app the server runs the
app binary itself; elsewhere set `THUNDERTALK_BIN` or the current Python is used.
Tools return one line of compact JSON with no structured duplicate; `local_status`
and `list_local_voices` (optional `language` filter) are trimmed to keep agents'
token use low. The old HTTP tools for the :8765 ASR API and mlx-tts-server
(`transcribe_audio`, `synthesize_speech`, `get_asr_status`, `get_tts_voices`)
were removed. Register once for every project:

    claude mcp add -s user thundertalk -- /Applications/ThunderTalk.app/Contents/MacOS/ThunderTalk --mcp

MCP 由 `ThunderTalk --mcp` 启动，18 个工具都是 CLI 薄包装；`studio_command` 可传递所有
命令参数，不经过 shell。结果为单行紧凑 JSON，状态和声音列表已精简以节省 token；
旧的 :8765 / mlx-tts-server HTTP 工具已移除。

## Speech API (`serve`) / 语音接口

`thundertalk serve` (or `python -m thundertalk.api.server --port 8765` from a checkout) loads the most
accurate downloaded recognition model (`--engine best`), Kokoro and, if it is downloaded, Phonon, then serves on 127.0.0.1 (no
authentication; `--host 0.0.0.0` only on a trusted network). Nothing is downloaded.
Needs the `api` extra (`fastapi`, `uvicorn`, `websockets`).

- `WS /v1/realtime/transcribe?language=en|zh|auto&silence_ms=350&model=ID` — on accept
  `{"type":"ready","model":ID,"sample_rate":16000}`. Send binary PCM16 LE mono 16 kHz frames of any
  length, or text `{"type":"commit"}` (close the open segment now) / `{"type":"reset"}` (drop it).
  Receive `{"type":"partial","text":…,"seg":n}` about every 0.4 s while speech goes on (only when the
  text changed) and `{"type":"final","text":…,"seg":n,"audio_ms":…,"decode_ms":…}` once Silero VAD
  hears `silence_ms` of silence. Segments are numbered from 0; a segment with no words sends no final.
  `{"type":"error","message":…}` reports a bad message, an unknown model/language or a failed decode.
- `POST /v1/audio/speech` — OpenAI-style `{"input":…,"model":"kokoro","voice":"kokoro:0",
  "response_format":"pcm"|"wav","speed":1.0}`; chunked audio, headers `X-Sample-Rate`
  (24000) and `X-Voice`. Leave `model` and `voice` out (or send OpenAI's names) and English goes to Phonon
  when it is downloaded, everything else to Kokoro; `--tts kokoro` keeps every request on Kokoro. Phonon
  and LLaDA (`"model":"llada"`, or `serve --tts llada`) send audio while the sentence is still being made, the
  other engines sentence by sentence. Phonon and LLaDA given a language they do not speak answer 400.
- `GET /v1/audio/voices` — engines that are downloaded and their voices.

`tools/realtime_bench.py` replays WAV files through the WebSocket in real time and times speech.

`serve` 启动本地语音接口：流式识别（VAD 分段，逐句 partial/final）、OpenAI 兼容的流式朗读和声音列表；
不指定模型和声音时，英文用 Phonon（已下载的话），其余用 Kokoro；`--tts kokoro` 则全部用 Kokoro，`--tts llada` 则全部用 LLaDA（中英文）。
默认只监听本机，不下载任何模型。
