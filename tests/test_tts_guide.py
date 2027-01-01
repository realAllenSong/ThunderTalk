"""What each engine is for: one text for Studio, the command line and the MCP server, true to what the engine can do."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from thundertalk import cli_library
from thundertalk.core import speech, tts_guide


@pytest.mark.parametrize("bid", speech.BACKEND_ORDER)
def test_every_local_engine_says_what_it_can_and_cannot_do(bid):
    b = speech.backend(bid)
    en, zh = tts_guide.guide(bid), tts_guide.guide(bid, "zh")
    assert tuple(en) == tuple(zh) == tts_guide.PARTS and all(en.values()) and all(zh.values())
    assert ("no cloning" in en["weak"]) == ("不能克隆" in zh["weak"]) == (not b.info.supports_clone)
    assert ("no tones" in en["weak"]) == ("没有语气" in zh["weak"]) == (not b.tones)


def test_a_cloud_engine_has_no_guide():
    assert tts_guide.guide("gemini") == {}


def test_the_voices_command_lists_the_guide(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    row = cli_library.cmd_voices(SimpleNamespace(action="list", engine="llada"), None)["engines"][0]
    assert row["engine"] == "llada" and not row["clone"] and "cantonese" in row["tones"]
    assert row["weak"] == tts_guide.guide("llada")["weak"]
