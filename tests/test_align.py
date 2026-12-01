"""Word timing (core/align.py): repairs, punctuation, transcripts, CLI and MCP surfaces.
The model itself is replaced by a fake; one real end-to-end run is in docs/RELEASE_TESTING.md."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from thundertalk.core import align


def test_tidy_orders_clamps_and_gives_every_word_a_length():
    raw = [(0.0, 0.08, "The"), (1.84, 1.84, "a"), (1.84, 2.24, "walk"), (2.24, 2.24, "in"),
           (2.20, 2.32, "the"), (2.32, 9.0, "park"), (0.5, 0.6, " ")]
    out = align.tidy(raw, 3.0)
    assert [w for _, _, w in out] == ["The", "a", "walk", "in", "the", "park"]
    assert all(e - s >= align.MIN_WORD_S - 1e-9 for s, e, _ in out)
    assert all(out[i][1] <= out[i + 1][0] + 1e-9 for i in range(len(out) - 1))
    assert out[-1][1] <= 3.0


def test_restore_text_puts_back_spelling_and_punctuation():
    zh = [(0, .1, "今"), (.1, .2, "天"), (.2, .3, "不"), (.3, .4, "错"), (1.6, 1.7, "我"), (1.7, 1.8, "们")]
    assert [w for *_, w in align.restore_text(zh, "“今天不错，”我们")] == ["“今", "天", "不", "错，”", "我", "们"]
    en = [(0, .1, "the"), (.1, .4, "weather"), (.5, .9, "TODAY"), (1.0, 1.2, "lets")]
    assert [w for *_, w in align.restore_text(en, "The weather, today; let's")] == ["The", "weather,", "today;", "let's"]
    assert [w for *_, w in align.restore_text([(0, .5, "2024"), (.5, .6, "年")], "2024年。")] == ["2024", "年。"]
    # a word the text does not contain keeps the aligner's spelling and does not shift the others
    odd = align.restore_text([(0, .1, "hello"), (.1, .2, "zzz"), (.2, .3, "world")], "hello world!")
    assert [w for *_, w in odd] == ["hello", "zzz", "world!"]


def test_language_for():
    assert align.language_for("今天天气不错") == "Chinese"
    assert align.language_for("The weather is lovely") == "English"
    assert align.language_for("今日はいい天気です") == "Japanese"
    assert align.language_for("anything", "yue") == "Cantonese"


def test_add_word_times_fills_segments_in_file_time(monkeypatch):
    from thundertalk.core.transcribe import Segment, Transcript
    seen = []

    def fake(audio, text, language="auto"):
        seen.append((len(audio) / align.SR, text))
        return [(0.2, 0.5, text.split()[0]), (0.5, 0.9, text.split()[-1])]
    monkeypatch.setattr(align, "align", fake)
    tr = Transcript([Segment(10.0, 12.0, "hello world"), Segment(12.0, 13.0, "kept", words=[(12.0, 13.0, "kept")]),
                     Segment(20.0, 400.0, "far too long")], 400.0, "ASR")
    n = align.add_word_times(tr, np.zeros(int(400 * align.SR), np.float32))
    assert n == 1 and len(seen) == 1
    s = tr.segments[0]
    assert s.words[0] == (round(10.0 - 0.15 + 0.2, 3), round(10.0 - 0.15 + 0.5, 3), "hello")
    assert tr.segments[1].words == [(12.0, 13.0, "kept")] and tr.segments[2].words == []


def test_transcribe_file_adds_word_times_only_when_asked(monkeypatch):
    from thundertalk.core import audio_io
    from thundertalk.core import transcribe as T
    calls = []
    monkeypatch.setattr(T, "_transcribe_selected",
                        lambda *a: T.Transcript([T.Segment(0, 1, "hi")], 1.0, "ASR"))
    monkeypatch.setattr(audio_io, "decode_audio", lambda path, sr: np.zeros(sr, np.float32))
    monkeypatch.setattr(T, "add_word_times", lambda tr, path, progress, cancel, audio=None: calls.append(path))
    T.transcribe_file("x.wav", object())
    assert calls == []
    T.transcribe_file("x.wav", object(), word_times=True)
    assert calls == ["x.wav"]


class Out:
    def __init__(self):
        self.events = []

    def stage(self, *a):
        pass

    def progress(self, *a):
        pass

    def emit(self, **e):
        self.events.append(e)


def test_cli_align_writes_words_and_subtitles(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from thundertalk import cli, cli_align
    from thundertalk.core import audio_io
    monkeypatch.setattr(align, "ready", lambda: True)
    monkeypatch.setattr(audio_io, "decode_audio", lambda path, sr: np.zeros(3 * sr, np.float32))
    monkeypatch.setattr(cli, "model_slot", lambda out, **k: nullcontext())
    monkeypatch.setattr(align.ALIGNER, "align",
                        lambda x, text, lang="auto": align.restore_text(
                            [(0.1, 0.4, "今"), (0.4, 0.7, "天"), (0.7, 1.0, "好"), (1.5, 1.8, "冷")], text))
    src = tmp_path / "a.wav"
    src.write_bytes(b"x")
    a = SimpleNamespace(input=str(src), text="今天好，冷。", text_file=None, out=str(tmp_path / "a.json"), language="auto")
    res = cli_align.cmd_align(a, Out())
    data = json.loads((tmp_path / "a.json").read_text("utf-8"))
    assert res["words"] == 4 and res["language"] == "Chinese"
    assert [w["text"] for w in data["words"]] == ["今", "天", "好，", "冷。"]
    a.out = str(tmp_path / "a.srt")
    cli_align.cmd_align(a, Out())
    assert "00:00:00,100 -->" in (tmp_path / "a.srt").read_text("utf-8")


def test_cli_align_explains_the_missing_model(tmp_path, monkeypatch):
    from thundertalk import cli_align
    from thundertalk.cli import CliError
    monkeypatch.setattr(align, "ready", lambda: False)
    src = tmp_path / "a.wav"
    src.write_bytes(b"x")
    a = SimpleNamespace(input=str(src), text="hi there", text_file=None, out=str(tmp_path / "a.json"), language="auto")
    with pytest.raises(CliError) as e:
        cli_align.cmd_align(a, Out())
    assert e.value.code == "no_model" and align.ID in str(e.value)


def test_surfaces_know_word_timing():
    from thundertalk import cli, service
    from thundertalk.cli_library import catalog
    assert "align" in service.SERVICE_COMMANDS
    p = cli._parser()
    assert p.parse_args(["align", "a.wav", "--text", "hi", "--out", "a.json"]).command == "align"
    assert p.parse_args(["transcribe", "a.wav", "--word-times"]).word_times is True
    assert p.parse_args(["speak", "--text", "hi", "--out", "a.wav", "--subtitles", "a.srt"]).subtitles == "a.srt"
    assert any(m["id"] == align.ID and m["kind"] == "align" for m in catalog())


def test_mcp_tools_expose_word_timing():
    import inspect

    from thundertalk.mcp import server
    assert "word_times" in inspect.signature(server.transcribe_file).parameters
    assert "subtitles_path" in inspect.signature(server.speak_text).parameters
    names = {t.name for t in server.mcp._tool_manager.list_tools()}
    assert "align_text" in names


def test_studio_word_timing_toggle(qtbot, monkeypatch):
    from thundertalk.ui.studio import transcribe_tab as tt
    made = []

    class FakeWorker:
        def __init__(self, path, engine, speakers, url="", model_id="", word_times=False, speaker_turns=False):
            made.append(word_times)
            from types import SimpleNamespace as NS
            sig = lambda: NS(connect=lambda f: None)       # noqa: E731
            self.progress = self.titled = self.done = self.error = self.cancelled = self.finished = sig()

        def start(self):
            pass

        def isRunning(self):
            return True
    monkeypatch.setattr(tt, "TranscribeWorker", FakeWorker)
    monkeypatch.setattr(align, "ready", lambda: False)
    tab = tt.TranscribeTab()
    qtbot.addWidget(tab)
    monkeypatch.setattr(tab, "_engine_ready", lambda: True)
    tab._path = "/tmp/a.wav"
    tab._label_speakers.setChecked(False)
    tab._word_times.setChecked(True)
    tab._refresh()
    assert "1.3 GB" in tab._notice_text.text() and not tab._go.isEnabled()      # asks for the aligner first
    monkeypatch.setattr(align, "ready", lambda: True)
    tab._refresh()
    assert tab._go.isEnabled()
    tab._start()
    assert made == [True]
    assert tt.phase_text("words:2:5").endswith("2/5") and tt.phase_text("words")


def test_speaker_turns_split_a_segment_at_the_right_word():
    from thundertalk.core import speakers
    from thundertalk.core.transcribe import Segment, Transcript
    words = [(0.0, 0.3, "你"), (0.3, 0.6, "好，"), (1.0, 1.3, "我"), (1.3, 1.6, "很"), (1.6, 1.9, "好。")]
    tr = Transcript([Segment(0.0, 1.9, "你好，我很好。", words=list(words)), Segment(3.0, 4.0, "没有词时间")], 4.0, "ASR")
    speakers.label(tr, [(0.0, 0.7, "S01"), (0.9, 2.0, "S02"), (2.9, 4.1, "S01")])
    assert [(s.speaker, s.text) for s in tr.segments] == [("S01", "你好，"), ("S02", "我很好。"), ("S01", "没有词时间")]
    assert tr.has_speakers and tr.segments[1].start == 1.0


def test_transcribe_file_labels_speakers_for_any_model(monkeypatch):
    from thundertalk.core import speakers
    from thundertalk.core import transcribe as T
    from thundertalk.core import audio_io
    monkeypatch.setattr(T, "_transcribe_selected",
                        lambda *a: T.Transcript([T.Segment(0, 1, "hi there")], 1.0, "ASR"))
    monkeypatch.setattr(audio_io, "decode_audio", lambda path, sr: np.zeros(sr, np.float32))
    monkeypatch.setattr(align, "ready", lambda: False)
    monkeypatch.setattr(T, "_transcribe_selected",
                        lambda *a: T.Transcript([T.Segment(0, 10, "hi there"), T.Segment(10, 20, "hello")], 20.0, "ASR"))
    monkeypatch.setattr(speakers, "turns", lambda x: [(0.0, 10.0, "S01"), (10.0, 20.0, "S02")])
    tr = T.transcribe_file("x.wav", object(), speaker_turns=True)
    assert [s.speaker for s in tr.segments] == ["S01", "S02"] and tr.has_speakers


def test_cli_speakers_prefers_any_model_plus_diarizer():
    from thundertalk.cli_library import catalog
    from thundertalk.core import speakers
    assert any(m["id"] == speakers.ID and m["kind"] == "speakers" for m in catalog())


def test_one_voice_gets_no_labels_and_stray_speakers_fold_in():
    from thundertalk.core import speakers
    from thundertalk.core.transcribe import Segment, Transcript
    mono = Transcript([Segment(0, 30, "一个人讲了半分钟")], 30.0, "ASR")
    speakers.label(mono, [(0.0, 30.0, "S01")])
    assert not mono.has_speakers and mono.segments[0].speaker == ""
    # a 1 s "second speaker" in a 60 s monologue is folded back: no labels
    talk = Transcript([Segment(0, 30, "前半段"), Segment(30, 31, "嗯"), Segment(31, 60, "后半段")], 60.0, "ASR")
    speakers.label(talk, [(0, 30, "S01"), (30, 31, "S02"), (31, 60, "S01")])
    assert not talk.has_speakers
    # a real conversation keeps both
    two = Transcript([Segment(0, 20, "问"), Segment(20, 50, "答")], 50.0, "ASR")
    speakers.label(two, [(0, 20, "S01"), (20, 50, "S02")])
    assert two.has_speakers and [s.speaker for s in two.segments] == ["S01", "S02"]


def test_studio_runs_without_labels_until_the_speaker_model_is_there(qtbot, monkeypatch):
    from thundertalk.core import speakers
    from thundertalk.ui.studio import transcribe_tab as tt
    monkeypatch.setattr(speakers, "ready", lambda: False)
    fetched = []
    tab = tt.TranscribeTab()
    qtbot.addWidget(tab)
    monkeypatch.setattr(tab, "_engine_ready", lambda: True)
    monkeypatch.setattr(tab, "_fetch_speaker_model", lambda: fetched.append(1))
    tab._path = "/tmp/a.wav"
    tab._refresh()
    assert tab._label_speakers.isChecked() and tab._go.isEnabled() and not tab._notice.isVisible()
    assert not tab._turns() and fetched == [1]          # this run without labels, model fetched for the next
