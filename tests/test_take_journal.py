"""A dictation survives the app going away mid-take (quit, update, crash, kill)."""
import json
import os
import signal
import subprocess
import sys
import textwrap
import time

import numpy as np

from thundertalk.core.take_journal import (
    TakeJournal, interrupted_takes, journal_dir, recover_text,
)

SR = 16000


class FakeRecorder:
    def __init__(self):
        self.gen, self.list = 1, []

    def chunks(self):
        return self.gen, list(self.list)

    def add(self, seconds, value=0.1):
        self.list.append(np.full(int(seconds * SR), value, np.float32))


def dead(_pid):
    return False


def test_audio_and_text_reach_disk_while_recording(tmp_path):
    rec = FakeRecorder()
    j = TakeJournal(rec.chunks, base=tmp_path)
    j.begin("take1", model="m", language="zh")
    rec.add(1.0)
    j.flush()
    rec.add(0.5)
    j.flush()
    j.note_text("已经识别好的前半段。", SR)
    j.note_preview("预览")
    takes = interrupted_takes(tmp_path, alive=dead)
    assert len(takes) == 1
    tk = takes[0]
    assert len(tk.samples) == int(1.5 * SR)
    assert tk.text == "已经识别好的前半段。" and tk.upto == SR and tk.preview == "预览"
    assert oct(os.stat(journal_dir(tmp_path) / "take1.pcm").st_mode & 0o777) == "0o600"


def test_a_running_apps_take_is_left_alone(tmp_path):
    rec = FakeRecorder()
    j = TakeJournal(rec.chunks, base=tmp_path)
    j.begin("mine", model="m", language="zh")
    assert interrupted_takes(tmp_path) == []          # this process is alive


def test_dropped_startup_samples_restart_the_file(tmp_path):
    rec = FakeRecorder()
    j = TakeJournal(rec.chunks, base=tmp_path)
    j.begin("t", model="m", language="zh")
    rec.add(0.3)
    j.flush()
    rec.gen, rec.list = 2, []                          # recorder.discard_pending()
    rec.add(1.0, 0.2)
    j.flush()
    tk = interrupted_takes(tmp_path, alive=dead)[0]
    assert len(tk.samples) == SR and abs(tk.samples[0] - 0.2) < 1e-3


def test_finished_take_leaves_nothing(tmp_path):
    rec = FakeRecorder()
    j = TakeJournal(rec.chunks, base=tmp_path)
    j.begin("t", model="m", language="zh")
    rec.add(1.0)
    j.stop_writing()
    j.replace_audio(np.full(int(1.25 * SR), 0.1, np.float32))   # final samples, tail included
    assert len(interrupted_takes(tmp_path, alive=dead)[0].samples) == int(1.25 * SR)
    j.finish()
    assert list(journal_dir(tmp_path).iterdir()) == []


def test_finishing_an_earlier_take_spares_the_current_one(tmp_path):
    rec = FakeRecorder()
    j = TakeJournal(rec.chunks, base=tmp_path)
    j.begin("a", model="m", language="zh")
    rec.add(1.0)
    j.stop_writing()
    j.begin("b", model="m", language="zh")             # next take starts while "a" is recognised
    j.finish("a")
    assert [t.take_id for t in interrupted_takes(tmp_path, alive=dead)] == ["b"]
    assert j.active and j.take_id == "b"


def test_recover_decodes_only_what_was_not_recognised():
    from thundertalk.core.take_journal import Interrupted
    x = np.zeros(SR * 10, np.float32)
    tk = Interrupted("t", x, "前半段。", SR * 6, "", "m", "zh", 0.0, ())
    seen = []
    text, how = recover_text(tk, lambda s: seen.append(len(s)) or "后半段。")
    assert (text, how) == ("前半段。后半段。", "decoded") and seen == [SR * 4]
    assert recover_text(tk, None) == ("前半段。", "partial")
    en = Interrupted("t", x, "First half.", SR * 6, "", "m", "en", 0.0, ())
    assert recover_text(en, lambda s: "second half.")[0] == "First half. second half."
    nothing = Interrupted("t", x, "", 0, "预览文字", "m", "zh", 0.0, ())
    assert recover_text(nothing, None) == ("预览文字", "preview")
    assert recover_text(nothing, lambda s: "全部。") == ("全部。", "decoded")


def test_survives_a_hard_kill(tmp_path):
    """SIGKILL mid-take: nothing gets to clean up, the journal still holds it."""
    script = textwrap.dedent(f"""
        import sys, time, numpy as np
        sys.path.insert(0, {os.getcwd()!r})
        from pathlib import Path
        from thundertalk.core.take_journal import TakeJournal
        chunks = []
        j = TakeJournal(lambda: (1, list(chunks)), base=Path({str(tmp_path)!r}))
        j.begin("killed", model="m", language="zh")
        for i in range(30):
            chunks.append(np.full(1600, 0.1, np.float32))
            if i == 12:
                j.note_text("说到一半", 16000)
            time.sleep(0.1)
        print("ready", flush=True)
        time.sleep(60)
    """)
    p = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "ready"
    time.sleep(1.2)                                    # one more flush tick
    os.kill(p.pid, signal.SIGKILL)
    p.wait(10)
    tk = interrupted_takes(tmp_path)[0]
    assert tk.text == "说到一半" and len(tk.samples) >= int(2.0 * SR)
    meta = json.loads((journal_dir(tmp_path) / "killed.json").read_text())
    assert meta["pid"] == p.pid
