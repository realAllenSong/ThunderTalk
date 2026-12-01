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
