"""Multi-speaker dialogue (core/dialogue.py): scripts, voices, memory gate, subtitles, CLI."""
import numpy as np
import pytest

from thundertalk.core import dialogue
from thundertalk.core.dialogue import DialogueError


def test_scripts_in_every_form_become_tagged_turns():
    assert dialogue.parse_script("[S1] 你好。[S2] 你好啊。[S1] 开始吧。") == \
        ("[S1] 你好。 [S2] 你好啊。 [S1] 开始吧。", ["S1", "S2"])
    tagged, names = dialogue.parse_script("主持人：欢迎收听。\n嘉宾：谢谢邀请，\n很高兴来。\n主持人: 我们开始。")
    assert names == ["主持人", "嘉宾"]
    assert tagged == "[S1] 欢迎收听。 [S2] 谢谢邀请， 很高兴来。 [S1] 我们开始。"
    assert dialogue.parse_script("A: hi\nB: hey")[1] == ["A", "B"]


def test_bad_scripts_are_explained():
    with pytest.raises(DialogueError, match="empty"):
        dialogue.parse_script("  ")
    with pytest.raises(DialogueError, match="one turn per line"):
        dialogue.parse_script("just a paragraph with no speakers")
    six = "\n".join(f"P{i}: line" for i in range(6))
    with pytest.raises(DialogueError, match="Up to 5"):
        dialogue.parse_script(six)


def test_voices_by_name_tag_or_position_and_a_missing_one(monkeypatch):
    monkeypatch.setattr(dialogue, "reference_for", lambda vid: (f"/v/{vid}.wav", f"text of {vid}"))
    refs = dialogue.assign_voices(["主持人", "嘉宾", "观众"],
                                  {"主持人": "voxcpm2:warm-female-zh", "S2": "calm-male-zh", "3": "my:abc"})
    assert [r[0] for r in refs] == ["/v/voxcpm2:warm-female-zh.wav", "/v/calm-male-zh.wav", "/v/my:abc.wav"]
    with pytest.raises(DialogueError, match="Pick a voice for 嘉宾"):
        dialogue.assign_voices(["主持人", "嘉宾"], {"主持人": "x"})


def test_preset_references_resolve():
    wav, text = dialogue.reference_for("voxcpm2:warm-female-zh")
    assert wav.endswith("warm-female-zh.wav") and text
    with pytest.raises(DialogueError, match="Unknown voice"):
        dialogue.reference_for("nope:nothing")


def test_only_offered_on_32_gb_macs(monkeypatch):
    from thundertalk.core import music_process
    monkeypatch.setattr(music_process, "total_memory_mb", lambda: 24 * 1024)
    assert not dialogue.supported()
    with pytest.raises(DialogueError) as e:
        dialogue.generate("A: hi\nB: hey", "/tmp/x.wav", {"A": "x", "B": "y"})
    assert e.value.code == "unsupported"
    monkeypatch.setattr(music_process, "total_memory_mb", lambda: 36 * 1024)
    assert dialogue.supported()


def test_subtitles_label_each_turn_with_its_speaker(monkeypatch):
    from thundertalk.core import align
    words = [(0.0, 0.3, "你"), (0.3, 0.6, "好。"), (1.0, 1.2, "hi"), (1.2, 1.5, "there.")]
    monkeypatch.setattr(align, "align", lambda x, text, lang="auto": words)
    tagged, names = dialogue.parse_script("主持人：你好。\n嘉宾：hi there.")
    tr = dialogue.subtitles(tagged, names, np.zeros(16000 * 2, np.float32), 16000)
    assert [(s.speaker, s.text) for s in tr.segments] == [("主持人", "你好。"), ("嘉宾", "hi there.")]
    assert tr.has_speakers and tr.segments[1].start == 1.0


def test_cli_and_mcp_surfaces():
    import inspect

    from thundertalk import cli, service
    from thundertalk.cli_library import catalog
    from thundertalk.mcp import server
    a = cli._parser().parse_args(["dialogue", "--text", "A: hi\nB: hey", "--voice", "A=x", "--voice", "B=y",
                                  "--out", "d.wav", "--subtitles", "d.srt"])
    assert a.command == "dialogue" and a.voice == ["A=x", "B=y"] and a.subtitles == "d.srt"
    assert "dialogue" in service.SERVICE_COMMANDS
    assert any(m["id"] == dialogue.ID and m["kind"] == "dialogue" for m in catalog())
    assert {"script", "voices", "output_path"} <= set(inspect.signature(server.speak_dialogue).parameters)


# ── Studio ▸ Speak ▸ Dialogue ────────────────────────────────────────────

class _Prefs(dict):
    def get(self, k, d=None):
        return dict.get(self, k, d)

    def set(self, k, v):
        self[k] = v


def _speak_tab(monkeypatch, gb: int, prefs=None):
    from thundertalk.core import music_process
    from thundertalk.ui.studio import speak_tab
    monkeypatch.setattr(music_process, "total_memory_mb", lambda: gb * 1024)
    monkeypatch.setattr(speak_tab, "AUTO_PRELOAD", False)
    return speak_tab.SpeakTab(prefs if prefs is not None else _Prefs())


def test_speak_offers_dialogue_only_on_32_gb_macs(qapp, monkeypatch):
    small = _speak_tab(monkeypatch, 24)
    assert small._mode is None and small._dialogue is None and small.mode() == "single"
    prefs = _Prefs()
    big = _speak_tab(monkeypatch, 36, prefs)
    assert big._mode is not None and big.mode() == "single"
    big._mode.set_current("dialogue")
    big._on_mode("dialogue")
    assert prefs["speak_mode"] == "dialogue"
    assert big._single.isHidden() and not big._dialogue.isHidden()
    again = _speak_tab(monkeypatch, 36, prefs)                   # the choice is remembered
    assert again.mode() == "dialogue"


def test_dialogue_panel_finds_speakers_and_gives_each_a_voice(qapp, monkeypatch):
    from thundertalk.ui.studio.dialogue_panel import DialoguePanel
    monkeypatch.setattr(dialogue, "ready", lambda: True)
    p = DialoguePanel(_Prefs())
    assert not p._go.isEnabled() and not p._no_speakers.isHidden()
    p._script.setPlainText("主持人：欢迎。\n嘉宾：谢谢。\n主持人：开始。")
    p._on_script()
    assert p._names == ["主持人", "嘉宾"]
    assert p._picks == {"主持人": "warm-female-zh", "嘉宾": "calm-male-zh"}
    assert p._go.isEnabled()
    p._combos["嘉宾"].setCurrentIndex(p._combos["嘉宾"].findData("ceo-zh"))
    p._script.setPlainText("主持人：欢迎。\n嘉宾：谢谢。\n观众：我也来。")
    p._on_script()                                               # a new speaker keeps the earlier picks
    assert p._picks["嘉宾"] == "ceo-zh" and p._picks["观众"] == "knowledge-zh"
    p.set_blocked(True)
    assert not p._go.isEnabled()
    p.set_blocked(False)
    p._script.setPlainText("Host: hi\nGuest: hey")
    p._on_script()
    assert [p._picks[n] for n in p._names] == ["energetic-female-en", "male-en"]


def test_dialogue_panel_asks_for_the_model_first(qapp, monkeypatch):
    from thundertalk.ui.studio.dialogue_panel import DialoguePanel
    monkeypatch.setattr(dialogue, "ready", lambda: False)
    p = DialoguePanel(_Prefs())
    p._script.setPlainText("A: hi\nB: hey")
    p._on_script()
    assert not p._dl_row.isHidden() and not p._go.isEnabled()
    assert "GB" in p._dl_btn.text()


def test_dialogue_errors_read_as_sentences():
    from thundertalk.core import i18n
    from thundertalk.ui.studio.workers import error_code, friendly_error
    old = i18n.LANG
    i18n.LANG = "zh"
    try:
        assert error_code(DialogueError("bad_args", "Up to 5 speakers")) == "dialogue:bad_args:Up to 5 speakers"
        assert friendly_error("dialogue:bad_args:Up to 5 speakers") == "最多五个角色。"
        assert "32 GB" in friendly_error(error_code(DialogueError("unsupported", "x")))
        assert "12%" in friendly_error("dialogue:memory:12")
        assert "boom" in friendly_error("dialogue:failed:RuntimeError: boom\ntrace")
    finally:
        i18n.LANG = old


def test_official_decoding_and_seed_reach_the_worker(monkeypatch):
    """OpenMOSS's recommended decoding for MOSS-TTSD (mlx-audio's MOSS-TTS defaults garbled turn starts),
    and a fixed seed when asked for."""
    from thundertalk.core import dialogue_worker
    assert dialogue_worker.SAMPLING == {"audio_temperature": 1.1, "audio_top_p": 0.9, "audio_top_k": 50,
                                        "audio_repetition_penalty": 1.1}
    from thundertalk.core import music_process
    monkeypatch.setattr(music_process, "total_memory_mb", lambda: 36 * 1024)
    monkeypatch.setattr(dialogue, "ready", lambda: True)
    monkeypatch.setattr(dialogue, "reference_for", lambda vid: ("/v.wav", "t"))
    seen = {}

    class P:
        def run(self, job, relay, cancel, ram_need_mb):
            seen.update(job)
            return "done"
    monkeypatch.setattr(dialogue, "DialogueProcess", lambda: P())
    dialogue.generate("A: hi\nB: hey", "/tmp/x.wav", {"A": "x", "B": "y"}, seed=7)
    assert seen["seed"] == 7 and seen["sampling"] == {}


def test_player_plays_live_audio_and_waits_for_more(monkeypatch):
    from thundertalk.core.playback import Player
    p = Player()
    monkeypatch.setattr(p, "_ensure_stream", lambda: p._prepare(16000))
    assert p.start_live(np.ones(160, np.float32), 16000) and p.live
    out = np.zeros((320, 1), np.float32)
    p._callback(out, 320, None, None)                      # caught up: silence, still playing
    assert p.is_playing and not p._ended and out[160:].sum() == 0
    p.append(np.full(160, 0.5, np.float32))
    assert p.duration == 320 / 16000
    out = np.zeros((160, 1), np.float32)
    p._callback(out, 160, None, None)
    assert abs(out.mean() - 0.5) < 1e-6
    p.end_live()
    p._callback(np.zeros((160, 1), np.float32), 160, None, None)
    assert not p.is_playing and p._ended                    # nothing more coming: playback ends


def test_stream_tap_rebuilds_delayed_frames_like_the_model(monkeypatch):
    """Rows arrive in MOSS-TTSD's delay pattern; the tap rebuilds frames exactly as mlx-audio's
    apply_de_delay_pattern does, skips pad frames, and sends decoded chunks."""
    import mlx.core as mx
    from mlx_audio.tts.models.moss_tts.processor import apply_de_delay_pattern

    from thundertalk.core.dialogue_worker import _StreamTap
    n_vq, pad = 4, 1024
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 1000, size=(30, n_vq)).astype(np.int32)
    delayed = np.full((30 + n_vq - 1, n_vq), pad, np.int32)       # delay pattern: codebook k shifted by k
    for k in range(n_vq):
        delayed[k:k + 30, k] = frames[:, k]
    decoded = []

    class Dec:
        def decode_frames(self, f):
            decoded.append(np.asarray(f))
            return mx.zeros((len(f) * 10,))

        def reset(self):
            pass
    model = type("M", (), {})()
    model.config = type("C", (), {"n_vq": n_vq, "audio_pad_code": pad})()
    model.sample_rate = 24000
    model._make_audio_tokenizer_streaming_decoder = lambda: Dec()
    sent = []
    tap = _StreamTap(model, sent.append, first_frames=5, chunk_frames=10)
    tap.on_input(mx.zeros((1, 7, n_vq + 1), dtype=mx.int32))     # the prompt
    for row in delayed:
        tap.on_input(mx.array(np.concatenate([[0], row])[None, None, :].astype(np.int32)))
    tap.finish()
    got = np.concatenate(decoded)
    want = np.array(apply_de_delay_pattern(mx.array(delayed)))
    assert np.array_equal(got, want) and np.array_equal(got, frames)
    assert sent and all(e[0] == "chunk" and e[2] == 24000 for e in sent)


def test_dialogue_panel_plays_chunks_then_keeps_the_final_take(qapp, monkeypatch):
    from thundertalk.ui.studio.dialogue_panel import DialoguePanel
    monkeypatch.setattr(dialogue, "ready", lambda: True)
    p = DialoguePanel(_Prefs())
    calls = []
    monkeypatch.setattr(p._player, "start_live", lambda x, sr: calls.append(("start", len(x), sr)))
    monkeypatch.setattr(p._player, "append_live", lambda x: calls.append(("append", len(x))))
    monkeypatch.setattr(p._player, "end_live", lambda x, sr: calls.append(("end", len(x), sr)))
    p._streaming = False
    p._on_event(("chunk", np.zeros(100, np.float32), 24000))
    p._on_event(("chunk", np.zeros(50, np.float32), 24000))
    assert calls == [("start", 100, 24000), ("append", 50)] and not p._result_card.isHidden()
    p._on_done((np.zeros(150, np.float32), 24000, {"speakers": ["A", "B"]}))
    assert calls[-1] == ("end", 150, 24000) and p._result[0].shape == (150,)


def test_long_dialogue_subtitles_align_in_windows(monkeypatch):
    """Over the aligner's ~290 s limit: turns are aligned in groups inside windows that follow on, so
    every word is timed, times only move forward and no pass exceeds the limit."""
    from thundertalk.core import align
    calls = []

    def fake_align(x, text, lang="auto"):
        seconds = len(x) / align.SR
        calls.append(seconds)
        chars = [c for c in text if c.isalnum()]
        step = seconds / max(1, len(chars))
        return [(k * step, (k + 1) * step, c) for k, c in enumerate(chars)]
    monkeypatch.setattr(align, "align", fake_align)
    lines = [f"{'主持人' if k % 2 == 0 else '嘉宾'}：" + "我们今天聊聊本地语音模型" * 8 for k in range(12)]
    tagged, names = dialogue.parse_script("\n".join(lines))
    sr = 16000
    tr = dialogue.subtitles(tagged, names, np.zeros(sr * 600, np.float32), sr)
    assert len(calls) > 1 and max(calls) <= align.MAX_SECONDS + 1e-6
    words = [w for seg in tr.segments for w in seg.words]
    assert len(words) == 12 * 8 * 12                                   # every character timed
    starts = [w[0] for w in words]
    assert all(b >= a - 1.0 for a, b in zip(starts, starts[1:]))       # windows overlap by at most 1 s
    assert [s.speaker for s in tr.segments] == ["主持人", "嘉宾"] * 6 and tr.segments[-1].end <= 600
