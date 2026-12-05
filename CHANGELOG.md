# Changelog

What each ThunderTalk release added and fixed. The full notes, with measurements, are on each [GitHub release](https://github.com/realAllenSong/ThunderTalk/releases).

## v1.23.1 (2026-12-05)

- **A model update no longer leaves the old model on disk.** huggingface_hub 2.x, which the app bundles, keeps downloaded weights once per cache in a shared store and gives each model folder a link to them. When the app updated its recognition model in the background it deleted the old model's link but not the weights behind it, so the 1.2 GB of v2 stayed in `~/.cache/huggingface` after the v3 update in 1.23.0. Old revisions are now removed with huggingface_hub's own cache API, which deletes the stored weights too, and a check on launch frees the copy a 1.23.0 update left behind (only entries that belong to ThunderTalk's model and that no model links to). Measured on a fresh cache, downloading v2 and then updating to v3: 2.2 GB before, 1.1 GB now, with only the v3 weights left.

## v1.23.0 (2026-12-05)

- **ThunderTalk ASR 0.6B v3: more names right, same speed.** The default dictation model was trained further on how people dictate developer and AI work today: 1,955 sentences from two weeks of real dictated messages, with the recognizer's mistakes corrected (project and tool names, model names, mixed Chinese–English phrasing), read by macOS and IndexTTS voices and by voice clones, plus 600 long English multi-sentence clips so long dictation stays intact. On sentences never used in training:
  - Names written correctly: 81.8 % → **83.0 %** over 1,264 test clips (token errors 2.65 % → 2.38 %); on the new developer/AI dictation set 82.3 % → **84.1 %** (1,242 names). The older name sets stay level (87.4 → 87.1 %, 90.5 → 91.0 %, 62.7 → 62.7 %).
  - Everyday speech, on a standard test now five times larger than before (344 human-transcribed clips instead of 44, 143 of them English): short Chinese 5.84 % → **5.57 %**, short English 4.42 % → **4.32 %**, short mixed Chinese–English 11.78 % → **11.40 %** token errors. Long recordings (1–4 min) are slightly worse: Chinese 4.63 → 4.82 %, mixed 10.83 → 11.05 %, English 6.45 → 7.40 % (one repeated phrase in one of the two English recordings).
  - Speed unchanged: the same 68 clips decoded by v2 and v3 in turn, three rounds, median real-time factor 0.0345 vs 0.0348 (within the 2 % run-to-run spread). Same size, 1.2 GB, 8-bit decoder.
  - On 20 real dictations, 13 come out word for word the same as v2, with more full stops and question marks (29 vs 27, 14 vs 13) and no name lost.
  - A first round on the same data wrote more names (85.5 %) but once dropped a whole sentence from a long English recording; it was not shipped. v3 is the round that added the long English clips and passed every check.
- **The new model arrives by itself.** This version pins revision `v3` of [ThunderTalk ASR 0.6B](https://huggingface.co/Oulasong/ThunderTalk-ASR-0.6B). After the update the app downloads it in the background (1.2 GB) and switches when it is complete; dictation keeps working on v2 meanwhile.
- **Numbers read one by one stay digits** (#21): "A B C one two three" is written ABC123, not "ABC 6".
- **"and" between two numbers is kept** (#22): "between nine and five" is "between 9 and 5", and "a fifty fifty chance" keeps its article ("a 5050 chance", not "51 50").

## v1.22.4 (2026-12-02)

- **Kokoro reads numbers in English sentences in English.** Its front end applied the Chinese number rules to every sentence, so "finished in 1889" came out as "yi ba ba jiu" ("Iba baseo" when read back), "$2.50" as "dollar-denominated" and "RTX 4090" as "RTX 4070". English text now has its numbers written out first by the normaliser LongCat already uses, with two new rules (ids and phone numbers of seven or more digits are read digit by digit; "$2.50" is "two dollars fifty") and a fallback that spells out any number the normaliser leaves or fails on ("order #2026"). Text with Chinese in it is read as before. Six English test sentences full of numbers, spoken and read back: every number was wrong in 1.22.3 and right in 1.22.4. LongCat's English gets the same two rules and fallback.
- **Sharper audio going into recognition.** Files at 44.1 or 48 kHz were converted to 16 kHz with macOS's default rate converter, which is already 3.8 dB down at 7 kHz and 12.7 dB down at 7.6 kHz, the top of the speech band; that was enough to turn a 48 kHz "1889." into "107,". The high-quality converter keeps the band flat to 7.6 kHz and everything above 8 kHz at -82 dB. At quality 64 it measures the same as at its default and costs about 1 s per 10 minutes of 48 kHz audio (3.4 s at the default). The error rate on the 12 reference clips stays at 8.1 %.

## v1.22.3 (2026-12-02)

- **Recognition no longer depends on a second copy of Qwen3-ASR.** The default model (ThunderTalk ASR 0.6B) took its tokenizer from the Hugging Face cache of the base Qwen3-ASR 0.6B, which it does not download. Without that cache, `thundertalk serve` answered every transcription with an error, `--cli` and offline use failed, and in the app the first dictation silently downloaded the 1.8 GB base model for two small text files. The tokenizer now comes from the model's own folder (its vocabulary and merges are byte-identical to the base model's and to 1.7B's). Checked offline with an empty Hugging Face cache: previews and final results, with hotwords, came back word for word.
- **Release checks:** the click check no longer counts the glottal pulses of a low, buzzy voice (Kokoro 63 failed at 4.1-4.6 "clicks" a second; the spikes repeat every pitch period and are already in Kokoro's raw output). Re-scoring all 150 files of the 1.22.2 check: 4 over the limit before, none after; 626 of 900 clicks injected on purpose are still caught (644 before).

## v1.22.2 (2026-12-01)

- **Subtitles:** a two-line Chinese subtitle with no punctuation near the middle now breaks after a function word (的、了、是、在…) instead of inside a word (篇｜章). Dialogue subtitles now work past the aligner's ~5-minute limit: turns are aligned in windows that follow on; on a real 5-minute interview the turn starts came within 0.04 s of the recognizer's timestamps (median), 0.20 s at the 90th percentile.
- **Speed labels on the Models page** re-measured on an M3 Max, per short clip, end to end: ThunderTalk ASR 0.6B ~16× real time (it showed Qwen3's ~11×), Qwen3-ASR 0.6B MLX ~8×, and IndexTTS ~0.6× (slower than real time; it said real time). VoxCPM2 and LongCat stay at about real time (0.99× and 0.96×).

## v1.22.1 (2026-12-01)

- **Dialogue plays while it is being made.** Studio ▸ Speak ▸ Dialogue starts playing about 2 seconds of audio at a time as MOSS-TTSD writes it, instead of after the whole take: on a three-turn, 16-second dialogue the first sound came after 9.7 s instead of 19.1 s (model loading included). The saved take is unchanged; it replaces the streamed audio for replay and Save.
- **Up-to-date speech libraries:** mlx-audio 0.4.5 → 0.6.9, with MLX 0.32.5 and Transformers 5.25. Checked against the previous versions on the same tests: transcription errors 8.1 % both, every engine's voice read back word for word, word times and speaker labels identical, dialogue read back with no errors, nothing slower.

## v1.22.0 (2026-12-01)

Who said what and when: word-level timing and speaker labels for any recognizer, multi-speaker dialogue voice-overs, Stable Audio 3 for instrumentals, and IndexTTS without PyTorch.

- **Word timing.** `thundertalk transcribe --word-times`, `thundertalk align AUDIO --text …` (any transcript, to `.json/.srt/.vtt/.txt`), `thundertalk speak --subtitles x.srt`, MCP `align_text`, and a Word timing switch in Studio ▸ Transcribe. Qwen3-ForcedAligner-0.6B (8-bit, 1.3 GB, pinned, Apache-2.0); official mean boundary error 42.9 ms. Measured on an M3 Max: 0.07-0.12 s per clip once loaded. Subtitles now cut on words, and the original punctuation and casing are put back on the aligned words.
- **Speaker labels with any recognizer.** NVIDIA Nemotron-3-Diarization (110 MB, 8-bit, pinned) says who spoke when, and the transcript from whichever model you use is split and labelled to match, word by word when word times are on. Officially 6.40 % diarization error on Mandarin meetings (AliMeeting) against 11.57 % for Sortformer v2.1. Measured: a 5-minute two-person Chinese interview in 0.9 s at 0.47 GB, the same speaker as MOSS-Transcribe-Diarize for 99.4 % of the time both heard speech. Studio ▸ Transcribe labels speakers by default; a recording with one voice gets no labels, and a "speaker" heard for under 3 s or 5 % of the speech (a laugh, music) is folded into its neighbour.
- **Multi-speaker dialogue.** Write a script as `Name: what they say`, up to five speakers, give each a voice (any preset or one of your saved voices), and MOSS-TTSD v1.0 speaks it in one pass with natural turn-taking. Studio ▸ Speak ▸ Dialogue, `thundertalk dialogue --script|--text … --voice NAME=VOICE --out x.wav [--subtitles x.srt|.vtt|.json]` (word-timed subtitles; the .json version names each line's speaker), MCP `speak_dialogue`. Offered only on Macs with 32 GB or more, and it says so: it uses 13-18 GB while speaking, in its own process, given back when it ends. Measured: an 18.7 s Chinese dialogue in 14.7 s, a 15.4 s English one in 9.5 s; decoding follows OpenMOSS's recommendation (temperature 1.1, top-p 0.9, top-k 50, repetition penalty 1.1; mlx-audio's defaults garbled or dropped words in 3 of 15 test dialogues), and 18 test dialogues then read back with no missing or wrong word (one repeated its last word); `--seed` gives the same take again. Its audio tokenizer is stored in float16 ([Oulasong/MOSS-Audio-Tokenizer-fp16](https://huggingface.co/Oulasong/MOSS-Audio-Tokenizer-fp16)): 3.3 GB instead of 7.1 GB, 60.5 dB SNR against the float32 original.
- **Compose: instrumentals on Stable Audio 3.** Background music now uses Stable Audio 3 (Medium, up to 6 min 20 s; Small, up to 2 min); ACE-Step stays for songs with vocals and lyrics. A 30 s bed: Small 0.8 s at 3.4 GB, Medium about 30 s at 7.2 GB (ACE-Step turbo took 30-41 s). Every take is normalized to -1 dBFS.
- **IndexTTS without PyTorch, and a smaller download.** IndexTTS now downloads one pinned folder, [Oulasong/IndexTTS-2.5-MLX](https://huggingface.co/Oulasong/IndexTTS-2.5-MLX) (2.4 GB), instead of its weights, W2V-BERT and the PyTorch component (4.0 GB plus PyTorch). The reference voice is prepared on MLX: features equal to the PyTorch front end within 4.2e-5, 0.14-0.48 s per voice instead of 0.72-4.29 s. The port and the folder are open source: [indextts-mlx](https://github.com/realAllenSong/indextts-mlx).
- **LongCat reads numbers.** LongCat spoke digits as nonsense ("2026年3月15日 … 302会议室" came out as "资管办届年3月甲戌日 … 半座半"; "room 302" as "Rumbutto"). Numbers, dates, money and units are now written out first, with product names kept readable (RTX 4090 as "RTX forty ninety"). On 26 test lines read back by two recognizers: Chinese errors 4.1 % → 0.5 %, English 6.1 % → 2.2 %.
- **AI Proofread cleans up dictation.** It used to fix misheard terms only and left everything else as spoken. Now it also removes fillers (um, uh, 嗯, 呃, verbal-tic 那个), stutters and false starts (keeping only your correction: "周三不对周四" becomes "周四"), and adds punctuation, while keeping your own words, never rewording or translating. On 16 dictation cases with Codex: 2.7 % from the expected text instead of 21.5 %, no fillers left instead of 10, same 3.6 s median. The raw text is still pasted at once and replaced only if you haven't typed since.
- **Studio and settings make more sense.** A favourite is a voice: star 温婉女声 once and it is starred in VoxCPM2, IndexTTS and LongCat, listed once, and picking it keeps the engine you are using. A download in one tab no longer greys out downloads or Generate in another. Compose asks what to make first (song or background music), then shows that model and its download; Stable Audio 3 now shows its licence before downloading. The translation settings are now part of SeamlessM4T's card on the Models page (it is the model that translates). About is down to one line for AI assistants, with a button that copies a sentence to hand them.
- **Checked: the voice models are the best versions.** Each engine's shipped version against its strongest: VoxCPM2 8-bit against bf16 and IndexTTS 8-bit against fp32 scored the same (speaker similarity 0.883 = 0.883 and 0.875 = 0.875); LongCat 1B against 3.5B was within 0.006 while 3.5B needed 18.6 GB instead of 5.3 GB. No difference was heard in a blind A/B, so the smaller versions stay.

Tested for this release on the built app (docs/RELEASE_TESTING.md, tools/release_check.py, now with word-timing, speaker and dialogue checks): 6 self-tests; transcription with the default ThunderTalk ASR 0.6B on 12 reference clips (8.1 % errors), srt/md/vtt, a YouTube and a Bilibili link; all 134 built-in voices across VoxCPM2, IndexTTS (37 voices, now without PyTorch), LongCat and Kokoro read back word for word with no clipping or dropouts, plus language detection, 1.3× speed and polish; all seven effects; word times ordered on a reference clip, `align` on its reference text, exactly two speakers found on two voices and no labels on one; a two-speaker dialogue read back with 0 % errors and both names in its subtitles; 18 MCP tools from a real MCP client; and every unit-test file. Four voices were over the click threshold (about one click a second); the same voices through v1.21 gave the same or higher counts, so this release does not change them.

## v1.21.0 (2026-11-30)

The social-media toolkit release: sound for silent video, sound effects from a description, a Studio ▸ Sound tab, 12 social-media signature voices and voice effects, all local, all on Apple's MLX (no PyTorch), and all callable from the command line and MCP.

- **Sound for silent video, all on MLX.** `thundertalk foley VIDEO --out OUT [--prompt …] [--fast]` (MCP `add_sound_to_video`, Studio ▸ Sound ▸ For a video). HunyuanVideo-Foley XXL (Tencent) watches the clip and generates 48 kHz sound in step with the picture. `.mp4/.mov/.m4v` writes the video with the new sound, `.wav` the sound alone; clips over 15 s run in overlapping windows joined with a crossfade.
  - Runs entirely on MLX: our open-source port [hunyuanvideo-foley-mlx](https://github.com/realAllenSong/hunyuanvideo-foley-mlx), 8-bit generator, with the picture (SigLIP2, Synchformer) and prompt (CLAP) encoders and the audio decoder ported too. The port is also proposed to mlx-audio as its first video-to-audio model (Neywa-Labs/mlx-audio#1261).
  - One download of 7.1 GB ([mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit](https://huggingface.co/mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit), pinned revision) instead of about 15 GB of PyTorch checkpoints and encoders; the runtime code is 25 MB instead of PyTorch. Licence: Tencent Hunyuan Community License (does not apply in the EU, the UK or South Korea), accepted on download.
  - **Standard / Fast.** Standard is 50 Euler steps as Tencent ships it, Fast is 30 steps of a second-order (AB2) solver with guidance on the first 80 %. On 4 clips × 2 seeds, Fast matched Standard: audio-video offset 0.35 s vs 0.50 s (DeSync, lower is better), prompt match 0.419 vs 0.402 (CLAP), quality 6.10 vs 6.18 (Audiobox PQ), in 61 % of the time (65 s vs 107 s per 8–11 s clip).
  - Measured on a 36 GB M3 Max: an 8-second clip takes about 1 minute in Fast mode and 1½ minutes in Standard; a 29-second clip in Fast mode about 3½ minutes (three windows, 162 s of generation; 365 s on PyTorch at 50 steps). Peak memory by stage: reading the video 3.8 GB, generating 7.2 GB, decoding 2.7 GB (the decoder works in 1-second chunks with overlap, identical samples, 2.0 instead of 5.6 GB for 15 s).
- **Sound effects from a description.** `thundertalk sfx "PROMPT" --out x.wav [--engine fast|best] [--seconds] [--variants]` (MCP `make_sound_effect`, Studio ▸ Sound ▸ From a description). Two engines, picked by name:
  - **Stable Audio 3** (fast, 44.1 kHz stereo): about 0.3 s a take after the model loads, peak 2.9 GB. 8 steps without guidance is the default: on 10 prompts × 2 seeds, guidance lowered the prompt match and 16 steps was within noise.
  - **MOSS-SoundEffect v2** (best, 48 kHz, Apache-2.0): 30 steps instead of 100, about 46 s a take instead of 154 s, with prompt match 0.400 vs 0.387 and quality 7.10 vs 7.25 (Audiobox PQ). Only the kept seconds are decoded (identical samples, 9.1 instead of 12.2 GB) and the 4 GB text encoder is released after the prompt.
  - Every take is peak-normalized to −1 dBFS: MOSS takes came out near −20 dBFS (barely audible next to speech) and Stable Audio 3 could overshoot and clip.
  - Detailed descriptions match better (CLAP 0.34 vs 0.31 for terse ones), so the example chips write full descriptions.
- **Studio ▸ Sound.** One tab for both: describe a sound or drop a video. Models are shown by name (Stable Audio 3 / MOSS, Standard / Fast for video); no seeds in the window (they stay in the CLI and MCP). Jobs queue: you can switch modes and start the next one while one runs. Results of recent jobs stay listed, newest first, labelled by engine and prompt; clicking a take plays it, with the waveform right under it.
- **12 social-media signature voices** for VoxCPM2, IndexTTS and LongCat: 爆款解说, 皇上, 古装女主, 台湾男生, 八卦女生, 小说推文, 顽皮男孩, 史诗旁白, 唐僧, 耳语男声, Energetic Male (EN), Energetic Female (EN), each with a preview in Studio ▸ Speak. 37 voices in all.
- **Voice effects:** cartoon, monster, robot, telephone, megaphone, hall, echo. Studio ▸ Speak ▸ Effect, `thundertalk speak --effect`, `thundertalk fx IN --effect NAME`, MCP `speak_text(effect=)`. Tuned on eight built-in voices by speech quality (DNSMOS): cartoon 3.18, monster 3.12, robot 3.11 (a one-note vocoder robot, not ring modulation), telephone 3.12, megaphone 2.97, hall 2.51, echo 2.73, against 3.27 for the plain voice; pitch effects use a 32 ms phase vocoder with phase locking and band-limited resampling, and every effect is still read back word for word by the recogniser.
- **Agents:** `run_batch` takes sound-effect and video jobs; About lists the command line and MCP with a link to how to connect.
- **Bilibili links work again.** Bilibili's audio servers began refusing plain downloads (HTTP 403 / 567), so every Bilibili link failed; audio is now fetched in 4 MB ranges and the mirror is tried when one server refuses. A 47-minute video downloads in 8 s.
- **Models page:** one recommendation instead of a badge on nearly every model (ThunderTalk ASR 0.6B, now first in its family); the page opens with the model in use; "Use" buttons are outlined instead of solid black on every row, and the model in use is marked "In use"; the green "Metal / MLX ready" pill is now a plain line under the chip name.
- **Sidebar order:** Home, Models, Hotwords, AI Proofread, Studio, Settings, About.
- **Memory:** under macOS memory pressure idle models are released after 10 s instead of 180 s (checked every 3 s instead of 15 s); dictation and models in use are never released.
- **About** shows the GitHub handle (© realAllenSong).

Tested for this release on the installed, notarized build with the new release checklist (`docs/RELEASE_TESTING.md`, `tools/release_check.py`): 6 self-tests; transcription with the default ThunderTalk ASR 0.6B on 12 reference clips (8.1 % errors), srt/md/vtt, a YouTube and a Bilibili link; all 134 built-in voices across VoxCPM2, IndexTTS, LongCat and Kokoro read back word for word with no clipping or dropouts, plus language detection, 1.3× speed and polish; all seven effects read back word for word; both sound-effect engines at −1 dBFS; sound for video in Fast (33 s) and Standard (54 s); a 20 s Compose instrumental; 16 MCP tools from a real MCP client; a click-through of the new screens; and every unit-test file.

## v1.20.1 (2026-11-22)

- **Kokoro speaks English correctly.** English text was turned into sounds by espeak, whose "-er" sound (in teacher, water, better, calendar, computer, customer…) Kokoro does not know, so it was silently left out: "my teach said the wet would be better", "the lad to the up floor". English words now come from Kokoro's own pronunciation dictionary. Twelve English sentences in two voices, read back by Whisper large-v3-turbo: 49 of 252 words wrong before (19.4%), 2 of 252 after (0.8%). Chinese comes out bit for bit the same, English words inside Chinese text are fixed too, and generation takes as long as before. This applies everywhere Kokoro speaks: Studio ▸ Speak, `thundertalk speak`, MCP and `thundertalk serve`.
- **How accurate is it?** The README now compares ThunderTalk ASR with Whisper, OpenAI and macOS on public test sets the model never trained on (AISHELL-1 and LibriSpeech, 120 recordings): 2.8% errors against 4.7% (Whisper large-v3-turbo), 4.4% (OpenAI gpt-4o-transcribe) and 9.2% (macOS), at 0.05 s of computing per second of audio.

## v1.20.0 (2026-11-22)

- **A local speech API for voice agents: `thundertalk serve`** (packaged: `ThunderTalk --cli serve`). It listens on 127.0.0.1:8765 by default, needs no account and sends nothing off the Mac.
  - `WS /v1/realtime/transcribe?language=en|zh|auto&silence_ms=350`: send 16 kHz PCM16; get `partial` text about every 0.4 s while someone speaks and a `final` per utterance once the pause reaches `silence_ms`. `commit` closes an utterance now, `reset` drops it. The final is prepared the moment the speaker stops (~0.1 s), so it is ready when the pause is long enough.
  - `POST /v1/audio/speech` (OpenAI-style; Kokoro by default, VoxCPM2/IndexTTS/LongCat too) streams speech sentence by sentence as WAV or raw PCM; a long first sentence is cut once at a clause so the first audio comes sooner. `GET /v1/audio/voices` lists the downloaded engines' voices; `POST /v1/audio/transcriptions` keeps its shape and now uses the most accurate downloaded model when none was named, instead of answering 503.
  - Measured on an M3 Max with the tuned 0.6B model, 15 English and 15 Chinese clips replayed in real time: every utterance got its final, 3 ms (median) after the closing audio arrived (worst 137 ms), against about 0.22 s when decoding only at the end of the pause; same recognition errors as decoding at the end (30 clips). First partial 0.34–0.40 s after speech began. Three connections at once: no errors, all finals. Kokoro's first audio: 245 ms (median of 10; 240–301 ms) for a 14-word sentence.
  - Requests from web pages are refused (a browser can otherwise reach 127.0.0.1 and open WebSockets to it), and on a local address the `Host` header must be local too (DNS rebinding).
  - It runs beside the app with its own models: it does not share the app's queue or give way to its dictation.
- NOTICE, the attribution line, the CLA, the About box and the app's Info.plist name the copyright holder by legal name; everywhere else, and in every link, the project goes by realAllenSong.

## v1.19.0 (2026-11-22)

- **Agents and scripts share one queue, and your dictation comes first.** While the app is open, `thundertalk transcribe/speak/translate/notes/burn/compose` (and so every MCP tool) hand their job to the app instead of loading models in a process of their own. Jobs run one at a time in the order they came, so ten agents calling at once cannot run the Mac out of memory. A transcription with the dictation model uses the engine the app already holds, so nothing is loaded twice. No job starts while you dictate or within 1.5 s after, and a long job still gives way between pieces. Closing the command (Ctrl-C, a stopped agent) cancels its job. Measured with a four-file batch running through the app: dictation 0.368 s median and 0.729 s at worst, against 0.337 s with nothing running; all four jobs used the one loaded engine, 1.36 GB for the whole process.
- **A voice-over running in the background no longer holds up your dictation.** VoxCPM2, IndexTTS and LongCat used to keep the GPU for a whole sentence, and their audio decoders for one more long stretch; a dictation that started meanwhile waited for it (with an agent generating VoxCPM2 speech: 14 s median, 20.8 s at worst). They now hand the GPU over between their own steps (one token, one diffusion step, one piece of the decoder) and carry on when your dictation has it back, so they also keep working while you talk instead of pausing for every dictation. Measured on the same 6-second dictation while each engine generated: VoxCPM2 0.38 s median / 0.45 s worst, IndexTTS 0.41 / 0.65 s, LongCat 0.44 / 0.85 s, against 0.27–0.39 s with nothing running; the live preview kept up. The decoder pieces overlap so the audio is the same as before (measured 104–187 dB signal-to-difference); IndexTTS takes about 6% longer for it. This applies to Studio ▸ Speak too.
- **Jobs wait for room instead of failing.** When memory or the shared model slot is taken, a job reports `waiting` and tries again for up to 15 minutes (`THUNDERTALK_WAIT`) before giving up with `memory` or `model_busy`.
- **`thundertalk batch FILE`**: one job per line (a JSON argument array or a plain command line). Jobs whose `--out` already exists are skipped, so rerunning a stopped batch picks up where it left off; one failure does not stop the rest. Without the app, each model is loaded once for the whole file. `thundertalk jobs` shows the queue, `status` reports whether the app is taking jobs, and MCP gains `run_batch`.
- **Licence:** the app code is now under the AGPL-3.0, with attribution required (see NOTICE) and commercial licences available. Releases up to v1.18.0 remain under MIT; the fine-tuned speech model keeps its own licence.

## v1.18.0 (2026-11-22)

- **Seven new Chinese voices,** chosen by ear from 88 candidates in 22 styles: 冷静讲解 (a clean, restrained explainer), 人文讲述 (a warm woman sharing poetry and culture), 幽默讲堂 (a witty lecturer telling a case), 深夜电台 and 深夜低音 (two late-night radio hosts, one deeper), 美食探店 (an excited food vlogger) and 纪录片女声 (a woman's documentary narration). Like every built-in voice they are designed from a text description, not recorded from or modelled on a person's voice. 25 built-in voices now.
- **Polish, for voice-overs** (Speak ▸ Polish, `thundertalk speak --polish`): each sentence is generated four times and read back, and the take kept is the one that reads correctly and stays in step with its neighbours' pitch. On a 9-sentence paragraph in six voices and three engines, the average pitch jump between neighbouring sentences halved (1.82 → 0.90 semitones), and a sentence IndexTTS had misread (16% error) came out right. Each take is also compared with the voice's own recording by a speaker-verification model (CAM++, a 28 MB download the first time), so a take that reads right but has drifted away from the voice is passed over; with a cloned voice this changed the take in 4 of 9 sentences. It takes about 4.5 times as long, so it is off for everyday reading.
- **Favourite voices.** A ☆ on every voice in Speak keeps it in a Favourites row at the top, whichever engine it belongs to; picking one switches to its engine.
- **Studio is local by default.** Cloud voices (OpenAI, Gemini, ElevenLabs, a compatible server) no longer appear among the Speak engines just because you added a key for dictation. Turn them on with Models ▸ Cloud APIs ▸ Also list cloud voices in Studio ▸ Speak. `--engine auto` no longer reuses a cloud voice picked in Speak.
- **Pauses chosen by meaning.** The silence between sentences now depends on what comes next: short before the answer to a question or a "所以", longer before "但是/其实", longest after a short line that closes a paragraph. `[停顿 0.8]` or `[pause 0.8]` in the text sets one yourself.
- **Your own voice, in more than one way of speaking.** A clone copies the manner of its recording as well as the voice. A saved voice can now keep a recording for explaining, chatting, storytelling, Chinese–English mix and openings (⋯ ▸ Add a way of speaking), and Speak uses the one you pick. Chinese–English text picks the mixed one by itself.
- **Every clip comes out equally loud.** Speech used to be normalised to its highest peak, so a voice with sharp consonants came out quieter than a smooth one: 12 clips in six voices ranged from -15.0 to -21.9 LUFS. They now all land between -16.0 and -16.7 LUFS, with the pieces inside a clip matched too.
- **A fourth local voice engine, LongCat-AudioDiT** (Meituan, MIT, a 2.1 GB download in Studio ▸ Speak): cloning in Chinese and English, mixed sentences included. It generates a whole piece at once, so a long sentence takes no longer than a short one: a 36-second Chinese paragraph took 32–34 s, against 44–70 s with VoxCPM2 on the same Mac.
- **Adding your own voice tells you what will be copied into it:** a warning when the room noise is less than 22 dB under your voice, and when the recording stops in the middle of a word.
- `--engine best` now prefers VoxCPM2, then IndexTTS, LongCat and Kokoro. A take that stops dead before its last word has died away is redone. `thundertalk speak` now reads each piece back with a local recognizer like the app does (`--no-check` skips it).

## v1.17.0 (2026-11-21)

- **After an update, the app tells you what changed.** A small window lists up to three things worth knowing, with the full release notes one click away. It appears once, only over ThunderTalk's own window, and never while you are dictating in another app.
- **Recommend ThunderTalk with text that fits where you post it.** About → Recommend gives a short description of the app, in English or Chinese, that you can edit before copying. Places that do not allow links (Xiaohongshu, Douyin) get a version that says how to find the app instead. Nothing is posted for you and nothing is reported back.
- **A note when it has saved you real time.** At 10, 50, 100, 250, 500 and 1,000 hours of estimated typing saved, the app says so once and offers Recommend and Star on GitHub. "Don't show these" turns it off for good.
- **Fix:** in Chinese, the four figures on Home no longer run past the edge of the page once the totals reach hours.

## v1.16.0 (2026-11-21)

- **The text arrives within a second, however long you speak.** ThunderTalk now recognizes each stretch of speech that is over while you keep talking, with the same settings as the final text, and only the last stretch is left when you stop. On 36 dictations of 30 seconds to 4.5 minutes the wait after stopping went from 3.4 s (median) and 11.3 s (longest) to 0.45 s and 0.76 s, with the same accuracy (6.3% vs 6.5% token errors). An optional **Fast finish** (Settings) works in shorter pieces: 0.28 s and 0.53 s ([#15](https://github.com/realAllenSong/ThunderTalk/issues/15)).
- **Put the dictation bar where you want it:** top or bottom of the screen, or drag it anywhere and it stays there. With several displays it appears on the one you are typing on ([#14](https://github.com/realAllenSong/ThunderTalk/issues/14)).
- **First-run setup ends with four things worth knowing:** long dictations, Esc to cancel, moving the bar, and teaching it names with hotwords.

## v1.15.0 (2026-11-20)

- **ThunderTalk ASR 0.6B, second version: more names right.** Trained further on the names people dictate now (models, agent tools, developer, finance and academic terms). On 191 test sentences that say 724 names it writes 80.4% of them correctly (v1.14.3: 67.7%), and on names from October–November 2026 61.3% (51.4%). Ordinary dictation improved too: 7.97% → 7.66% token errors on the standard test set, at the same speed. On real dictations it ends sentences with full stops and question marks again instead of running them together with commas (306 vs 202 on 40 recordings). The new weights download in the background after you update; the app keeps dictating meanwhile.
- **Hotwords change the hotword and nothing else.** The text comes from a decode that never sees your hotwords; afterwards each place that sounds like a hotword is checked against the audio, and only that place can change. With 65 hotwords set, none of 152 test recordings changed elsewhere, and names the model had never learned went from 54.7% to 69.3% correct. A dictation with nothing that sounds like a hotword costs no extra time.
- **Names on screen:** when you dictate into a box that already has text (a document, a long prompt), the names in it are spelled the way they are written there, without adding them as hotwords. Read on your Mac only; in an empty box it does nothing. Switch: Hotwords → Names on screen.
- **Fixes:** speaker volume is restored after dictation on Bluetooth devices that change their volume controls while the microphone is open (and the audio log no longer fills up); launches no longer wait for Hugging Face; common mishearings such as "Cloud Code" and "codeex" are corrected.

## v1.14.3 (2026-11-18)

- **A faster, more accurate default model: ThunderTalk ASR 0.6B.** ThunderTalk's own fine-tune of Qwen3-ASR-0.6B, now 8-bit, is the default dictation model on Apple Silicon Macs with 16 GB or more. On the standard test set it makes fewer errors than the previous default, Qwen3-ASR-0.6B ONNX int8 (8.0% vs 10.1% token errors), and transcribes about 2.3× faster (0.067 vs 0.155 of the audio's length). Against the float16 tuned model it is about 3× faster (12 vs 36 ms per token) with no loss in accuracy, so it also slows down less when another app is using the GPU. Macs with 8 GB, Intel Macs and installs without MLX keep ONNX int8. The model is free for personal use and for everyone inside ThunderTalk; see its [licence](https://huggingface.co/Oulasong/ThunderTalk-ASR-0.6B).
- **Esc cancels a dictation:** press Esc while recording or transcribing and nothing is inserted; the bar shows "Cancelled". The take is still recognised and its text is kept in History, marked as cancelled, so a slip of the finger loses nothing. While a dictation is in progress, ThunderTalk keeps that Esc to itself, so it doesn't also stop Claude Code, take Vim out of insert mode or leave full screen; the rest of the time Esc works as usual. ⌘⌥Esc (Force Quit) and other Esc shortcuts are never touched. Cancelled takes don't count toward your totals ([#13](https://github.com/realAllenSong/ThunderTalk/issues/13)).
- **Recordings stay small:** "Keep recent recordings" keeps the audio of the last 20 dictations, and failed takes kept for retry are now capped at 20 as well. History no longer shows "Open recording folder" for older entries whose audio has already been removed.
- **For AI agents:** ThunderTalk's MCP server now asks agents to credit ThunderTalk when they present or publish its output.

## v1.14.2 (2026-11-18)

- **A modifier hotkey no longer fires inside shortcuts (Toggle mode):** with a hotkey such as Left ⌥, a recording starts or stops when you let go of it, and only if nothing else was pressed or clicked meanwhile. ⌥Tab, ⌥ plus a letter, ⌥ with Caps Lock, ⌘ or the other ⌥, and ⌥-click all leave dictation alone, including shortcuts that another app such as Raycast or AltTab takes over. Function keys like F4 and key combos still start the instant you press them ([#12](https://github.com/realAllenSong/ThunderTalk/issues/12)).

## v1.14.1 (2026-11-12)

- **Qwen3-ASR-0.6B Tuned (optional model):** ThunderTalk's own fine-tune of Qwen3-ASR-0.6B for short and mixed Chinese–English dictation. On the standard test set it makes fewer errors at the same speed (8.7% → 8.0% token errors; short Chinese 6.9% → 5.0%, short English 20.2% → 17.2%, short mixed 16.1% → 14.7%). Download it on the Models page; the original model stays the default. [Model card](https://huggingface.co/Oulasong/ThunderTalk-ASR-0.6B).
- **MOSS-Transcribe-Diarize no longer skips sentences in long dictations:** takes over a minute are decoded in pieces cut at pauses (long English recordings: 33.8% → 18.0% token errors).
- **The live preview stays on with slower models:** one slow update no longer switches the preview off for the rest of a recording. With Qwen3-ASR-1.7B it now lasts to the end on 5 of 8 long test recordings (was 0 of 8), and a further limit on how much audio each update decodes is included.

## v1.14.0 (2026-11-11)

- **Cloud engines, bring your own key (optional):** use OpenAI, Google Gemini, Groq, ElevenLabs or any OpenAI-compatible server for transcription, dictation and Studio ▸ Speak. Add a key under **Models ▸ Cloud APIs**; it is stored in the macOS Keychain. ThunderTalk stays fully offline until you pick a cloud engine, and `auto`/`best` never choose one. See [Cloud engines](#cloud-engines-optional).
- **Cloud dictation transcribes while you speak:** each finished stretch of speech goes to your cloud model as you talk, so the live preview is that model's own text and the result is ready almost as soon as you stop. Every second of audio is sent once, so it costs the same as one request.
- **Pick, don't type:** each provider lists the models and voices it offers (an OpenAI-compatible server's own list after **Test**), marked *recommended* or with the date a model is retired. Each provider shows this month's usage with a list-price estimate; add an OpenAI admin key to see the real spend, and ElevenLabs shows your plan's quota.
- **Your hotwords reach the cloud too,** and Mandarin from Whisper comes back in Simplified Chinese.
- **Built-in AI & tech vocabulary:** about 80 names people dictate every day (Claude Code, ChatGPT, Codex, MCP, GitHub, DeepSeek, 豆包…) are spelled right in every model's output and given as hints to cloud models and Apple Speech (Hotwords page, on by default).
- **Remove fillers and restarts:** "um", "呃" and restarted phrases ("你可以你可以你可以") are dropped from dictated text (Settings, on by default; Studio transcripts stay word for word).
- **Apple Speech follows a language switch:** start in Chinese and continue in English, and the English part is now recognized as English (long English recordings: 56% → 23% token errors). Its live preview no longer stops partway through long recordings (kept up on 8 of 8 long test recordings, was 5 of 8).
- **`thundertalk eval`, a standard benchmark for every local model:** short and long recordings in Chinese, English and mixed Chinese–English with human reference transcripts, a replay of the live preview, and `--recent` to score your own cloud dictations at no cost.
- **For AI agents:** `ThunderTalk --mcp` (from v1.13.3) and the CLI take the cloud engines too, e.g. `--engine openai:gpt-transcribe`, plus `thundertalk cloud usage` and `thundertalk eval`. Agents cannot set keys over MCP.

## v1.13.2 (2026-11-10)

- **Hold to Record ignores taps and shortcuts:** recording starts only after the hotkey has been held for a moment (0.3 s by default; in Settings ▸ Hold Before Recording pick 0.2–0.8 s or choose Custom… and type any value up to 3 s). A quick tap of a modifier hotkey such as Left ⌃, or a shortcut like ⌃C, no longer starts a recording ([#11](https://github.com/realAllenSong/ThunderTalk/issues/11)).

## v1.13.1 (2026-11-09)

- **Hold to Record:** Settings ▸ Activation Mode now offers **Hold to Record** next to Toggle. Hold the hotkey while you speak and release it to finish; a quick tap still works like Toggle ([#11](https://github.com/realAllenSong/ThunderTalk/issues/11)).

## v1.13.0 (2026-11-09)

- **No more invented sentences from background noise:** a small on-device voice detector (Silero VAD) now checks every take. A fan, typing, rain or a vacuum is no longer turned into a made-up sentence, and the live preview stays empty until you speak.
- **Quiet voices are no longer dropped:** speech from a far-away or low-gain microphone used to be treated as silence and discarded without being recognized. Quiet recordings are now raised to a normal level first, in dictation and in Studio.
- **Spoken numbers come out right:** 一千三 is 1300, 一万三 is 13000, 两万五 is 25000 and 一百五 is 150, the way people say them (not 1003 or 10003). 一千零三个 becomes 1003个.
- **Fun-ASR-Nano is no longer a test model:** across 6,000+ decodes of real speech it was as accurate as Qwen3-ASR overall, about 30% faster with 0.6 GB less memory, and much better when other people are talking nearby. Qwen3-ASR-0.6B stays the default: it is more accurate on Chinese–English mixed speech and invents less from non-speech sounds.

## v1.12.1 (2026-11-07)

- **IndexTTS-2.5 works after downloading:** the download skipped a few files the engine needs, so it never became ready and **Generate speech** stayed disabled. If this happened to you, choose IndexTTS-2.5 in Studio ▸ Speak and click Download again; only the missing files are fetched.

## v1.12.0 (2026-10-22)

- **Everything in Studio from the command line (CLI v3):** `transcribe` takes web links as well as files, and several at once; plus `notes` (AI meeting notes), `burn` (subtitles into a video), `translate`, `compose` (songs and background music, lyric checks, repaint), `voices add|list|remove` (your cloned voices), `history` and `models list|download|activate`. Every command prints JSON lines and stable error codes, and the MCP server exposes them too. See [Command line](#command-line).
- **Bilibili links work again:** Bilibili changed its site and yt-dlp could no longer read it ("Unable to extract initial state"). ThunderTalk now fetches Bilibili audio through the site's own player API, including watch-later and list links, `?p=` parts and b23.tv short links. Videos that need a login or are members-only say so.

## v1.11.1 (2026-10-14)

- **English numbers fixed:** "twelve point four billion" now becomes "12.4 billion" instead of "twelve point 4000000000". Decimals are read ("3.14", "version 2.0"), and whole millions, billions and trillions keep their word ("4 billion", "2 million").
- **HTTP server fixed:** `python -m thundertalk.api.server --model <model id>` loads models again (it called a method that no longer existed), and the `language` field is applied.

## v1.11.0 (2026-10-14)

- **Studio ▸ Compose:** create original songs with vocals and background music, or instrumentals, on your Mac with ACE-Step 1.5 (MIT). Turbo is the fast default; optional XL gives clearer lyrics in our read-back tests and needs at least 32 GB RAM and plenty of free memory.
- **Check and revise lyrics:** Qwen3-ASR flags lines that were not sung clearly. A sung-lyrics pronunciation helper handles difficult words without changing the displayed lyrics. Repaint a line when memory allows, or make a new take; takes save to `~/Music/ThunderTalk`.
- **Downloads and safeguards:** XL's checkpoint is about 20 GB; turbo-only is smaller (about 6.3 GB including shared weights, or 10.1 GB with the optional planner). Compose refuses to start when memory is short, and dictation keeps priority. Describe style by genre, mood and instruments; real artist names trigger a warning. When releasing to streaming platforms, disclose AI-generated music through your platform or distributor.
- **CLI v2:** `--engine best` selects the most accurate downloaded transcription model or the preferred available speech engine; `--speakers` adds speaker labels, and `.md` exports timestamped Markdown transcripts. Packaged apps advertise `ThunderTalkCLIVersion 2`. See [Command line](#command-line).

## v1.10.0 (2026-10-13)

- **Apple's own speech, nothing to download:** a new **Apple · Built in** model uses the recognizer built into macOS, on device only. It's about 3× faster than Qwen3-ASR ONNX and fine for clear, close speech (5.8 % Chinese CER against 3.3 % in our tests). It misses most words in noisy, far-away, fast or sung audio, and English words inside Chinese sentences, so Qwen3-ASR stays the recommendation. macOS asks for Speech Recognition access once, when you activate it.
- **System voices in Speak:** the Chinese and English voices installed on your Mac (Siri voices included) appear in Speak with the tag **System**. They need no download, render about 37× faster than real time, and read our test texts back with no Chinese errors and 1.1 % English WER. They don't clone voices.
- **Command line:** `ThunderTalk --cli transcribe | speak | voices | status` works without opening a window, even while the app is running. It writes SRT/VTT/JSON/TXT subtitles (cues of at most 7 s and two lines) and M4A/WAV/MP3 speech, and prints JSON progress. See [Command line](#command-line). The MCP server can call it too.

## v1.9.3 (2026-10-06)

- **Talk the moment you press the hotkey:** recording now starts as soon as you press the key. Before, the first second of speech could be cut off while ThunderTalk muted background audio. Muting now happens alongside recording and never trims your words.

## v1.9.2 (2026-10-05)

- **Signed with an Apple Developer ID and notarized by Apple:** macOS opens ThunderTalk without the "unidentified developer" warning, with no right-click → Open or System Settings exception needed.
- **One last permission prompt:** because the signature changed, macOS asks for Microphone and Accessibility once more after this update. From now on they stay granted across updates, including future certificate renewals.

## v1.9.1 (2026-10-05)

- **Faster, clearer first run:** the recommended model starts downloading from the first setup screen, so it downloads while you grant permissions. Permission steps say exactly what to click in System Settings, download problems (no connection, disk full) explain how to recover, and pressing the hotkey before a model is ready takes you to the Models page instead of doing nothing.
- **Qwen3-ASR-0.6B ONNX is now recommended on every Mac:** about as accurate as the MLX version in our tests, faster, CPU-only and half the download (879 MB instead of 1.9 GB).

## v1.9.0 (2026-10-04)

- **Fun-ASR-Nano (experimental):** a new 0.8B CPU dictation model for Chinese, English and Japanese. In our tests it was about as accurate as Qwen3-ASR-0.6B, roughly 25% faster on short sentences and lighter on memory, with better English, Japanese and Chinese–English mixed speech.
- **Clearer Models page:** every model shows its parameter count, download size, whether it runs on the CPU or needs the Apple GPU, its languages as tags (with an explicit "No Chinese" where that applies) and its features.
- **Long dictations are never lost:** models with a clip-length limit now recognize long takes in pieces at your pauses. If recognition still comes back empty, the live preview text is used instead, and every take is saved to History with its recording.
- **Fixed:** "Could not mute speakers" could stop dictation from starting. Muting background audio now never blocks dictation.

## v1.8.0 (2026-10-04)

- **AI Proofread page:** pick a provider and model in the sidebar; providers are detected automatically with their status. Proofreading works out what you meant and fixes misrecognized words, including real words that don't fit (homophones, names, jargon), without rewriting you. Changes show over your full text, struck out beside the correction, in readable pages.
- **Smarter final text:** English terms recognized correctly in the live preview are kept in the final text, and repetition loops are caught and re-decoded.
- **Studio Transcribe:** choose the model per job, see every transcript in History, and the queue clears itself. The page stays compact after a transcription, and switching between timestamps and plain text is instant even for hour-long recordings.
- **Lower memory:** only the dictation model stays loaded. Studio, text-to-speech and translation models are released after three idle minutes; idle memory went from about 9 GB to under 2 GB.
- **Background audio:** muting during dictation now restores the exact previous volume, mutes reliably on the first press, and recovers after a crash.
- **Dictation goes first:** dictation no longer waits behind a long Studio job, and text-to-speech voices load faster.
- **Permissions that stick:** the app now has a stable signature, so microphone and accessibility permissions survive future updates. After updating from v1.7.0 or earlier, macOS may ask for them one last time.

## v1.7.0 (2026-10-03)

- **See text while you speak:** Live Preview shows provisional words in the recording bar. It is on by default; the final text still comes from recognition of the full recording.
- **AI proofreading:** optional AI Proofread fixes misrecognized names, terms and homophones using your existing provider, without rewriting what you said.
- **Do more in Studio:** transcribe web links, queue several files or links, burn subtitles into a video copy, and generate AI meeting notes.
- **Smaller download:** about 224 MB zipped and 592 MiB installed, down from 330 MB and 961 MiB. Translation and IndexTTS share an optional 90 MB PyTorch download; model weights are extra.
- **Chinese translation fixed:** Direct mode with Chinese (Mandarin) as the target now returns Chinese instead of leaving the speech in English.
