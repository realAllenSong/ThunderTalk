# Release testing

Every release is tested on the **installed, notarized build** in `/Applications`, the way people and agents
use it. What gets tested follows what the release touched; anything not touched is not retested.

## 1. Build and install

1. `NOTARIZE=1 .venv/bin/python build_macos.py` (through the memory queue, below).
2. Move the old app to the Trash and copy `dist/ThunderTalk.app` to `/Applications`; `spctl -a -vv` must say
   *Notarized Developer ID*. Restart anything that runs the app in the background (`--cli serve`).

## 2. Automatic checks

```
elbowroom run --need 2G --limit 16G --class agent --name release-check --wait 7200 --timeout 10800 -- \
  .venv/bin/python tools/release_check.py --since v<LAST RELEASE>
```

`--since` picks the areas from `git diff` (core always runs); `--all` runs everything, `--areas a,b` chosen
ones, `--quick` one voice per engine. Heavy work always goes through the shared memory queue, never directly.

| area | runs when these change | what it checks (installed app) | pass when |
|---|---|---|---|
| core | always | `--selftest` audio, runtime, apple, vad, burn, translate; `status` | all exit 0 |
| transcribe | `core/asr*`, `transcribe*`, `models*`, `media*`, `cli.py`, Studio ▸ Transcribe | default model is ThunderTalk ASR 0.6B; 10 reference clips (FLEURS, ASCEND); srt/md/vtt; a YouTube and a Bilibili link | error rate ≤ 12 %; link transcript has its known words |
| speak | `core/tts*`, `core/voice*`, `assets/voices`, Studio ▸ Speak | every built-in voice of VoxCPM2, IndexTTS, LongCat and Kokoro says one line; read back by ASR; clicks, dropouts, clipping, level; language auto-detect; speed 1.3×; polish | error ≤ 15 %, < 1 click/s (median of three takes when the first is over; a spike that repeats every pitch period is the voice, not a click), no dropout, no clipping, −32…−8 dB |
| fx | `core/voice_fx*` | each effect on a Kokoro line, read back | readable (≤ 25 %, robot/monster ≤ 50 %), no clipping |
| sfx | `core/sfx*`, `moss_sfx`, `stable_audio*` | both engines | peak −1 dBFS, no clipping |
| foley | `core/foley*` | an 8 s clip, Fast and Standard | video + audio streams written |
| compose | `core/music*`, Studio ▸ Compose | a 20 s instrumental | written, not clipped |
| timing | `core/align*`, `cli_align`, `core/speakers*`, `nemotron_diarization`, `core/transcribe*` | `transcribe --word-times` on a reference clip; `align` with its reference text; `--speakers` on two Kokoro voices joined, and on one voice | words ordered; ≥ 2 cues; exactly 2 speakers, and none for one voice |
| dialogue | `core/dialogue*`, `cli_dialogue`, Studio ▸ Speak ▸ Dialogue | a two-speaker Chinese script with subtitles (skipped as "unsupported" below 32 GB) | written, not clipped, both names in the subtitles, read back ≤ 15 % |
| mcp | `thundertalk/mcp` | a real MCP client: tool list, status, speak, transcribe, sound effect, batch | no error |
| memory | `core/priority*`, `memory*`, `idle*` | pulls in transcribe, speak, compose | as above |
| ui | `thundertalk/ui` | click-through (real Qt events), stylesheet, Sound and Studio tests | pass |
| unit | always | every `tests/test_*.py`, one file per process | pass |

It writes `report.md` (every check with its numbers), `results.jsonl` and `listen.html`.

**A failure is investigated, not re-run until green.** If it is the environment (another job holding the
model slot, the machine short of memory), say so with the evidence and re-run that area alone when it is free.

## 3. By ear and by hand

Numbers catch breakage, not taste. Before handing the build over:

- **Listen** to `listen.html`, worst first: at least the first ten, plus every voice and effect that is new or
  changed in this release. Crackle, hiss, cut-off endings, wrong gender or accent are failures even when the
  numbers pass.
- **Dictation** in two real apps (Notes and a browser text field): short Chinese, short English, mixed, one long
  (≥ 30 s) dictation.
- **Every screen the release changed**, clicked through in the app: the happy path, a cancel, and one error
  (no model, no network, a bad file).
- **Studio**: paste a YouTube or Bilibili link, transcribe; Speak with a new voice and an effect; play a result.

## 4. Hand-over

Write the release notes (what was built, fixed and measured, with numbers) in English and Chinese, put them
and the listening samples in a review folder, and hand the installed build to the owner. Push, tag, GitHub
release and Homebrew only after the owner says it is good.
