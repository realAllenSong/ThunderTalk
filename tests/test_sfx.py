"""Sound effects (Stable Audio 3): arguments, outputs, licence gate, CLI/MCP wiring, worker."""
import pytest

from thundertalk.core import sfx


def test_one_take_keeps_the_name_and_several_are_numbered(tmp_path):
    assert sfx.output_paths(str(tmp_path / "boom.wav"), 1) == [str(tmp_path / "boom.wav")]
    assert sfx.output_paths(str(tmp_path / "boom.wav"), 3) == [str(tmp_path / f"boom-{i}.wav") for i in (1, 2, 3)]


@pytest.mark.parametrize("kw, code", [
    (dict(prompt=" "), "bad_args"),
    (dict(seconds=0), "bad_args"),
    (dict(seconds=31), "bad_args"),
    (dict(variants=9), "bad_args"),
    (dict(steps=0), "bad_args"),
])
def test_bad_arguments_are_refused_before_any_process_starts(monkeypatch, tmp_path, kw, code):
    monkeypatch.setattr(sfx, "ready", lambda *a: True)
    monkeypatch.setattr(sfx, "SfxProcess", lambda: pytest.fail("no process for bad arguments"))
    args = dict(prompt="a door slams", seconds=2.0, variants=1, steps=8) | kw
    with pytest.raises(sfx.SfxError) as e:
        sfx.generate(args.pop("prompt"), str(tmp_path / "x.wav"), **args)
    assert e.value.code == code


def test_without_the_model_it_says_what_to_download(monkeypatch, tmp_path):
    monkeypatch.setattr(sfx, "ready", lambda *a: False)
    with pytest.raises(sfx.SfxError) as e:
        sfx.generate("a door slams", str(tmp_path / "x.wav"))
    assert e.value.code == "no_model"


def test_the_job_carries_every_output_and_memory_errors_are_renamed(monkeypatch, tmp_path):
    from thundertalk.core import music_process
    monkeypatch.setattr(sfx, "ready", lambda *a: True)
    seen = {}

    class Fake:
        def run(self, job, relay, cancel, ram_need_mb):
            seen.update(job=job, ram=ram_need_mb)
            relay(("result", {"outputs": job["outputs"]}))
            return "done"
    monkeypatch.setattr(sfx, "SfxProcess", Fake)
    out = sfx.generate("rain on a tin roof", str(tmp_path / "rain.wav"), seconds=5, variants=2, seed=3)
    assert out["outputs"] == [str(tmp_path / "rain-1.wav"), str(tmp_path / "rain-2.wav")]
    assert seen["job"]["seed"] == 3 and seen["ram"] == sfx.RAM_NEED_MB

    class Low:
        def run(self, *a, **k):
            raise music_process.MusicError("music:memory:12", "only 12% free")
    monkeypatch.setattr(sfx, "SfxProcess", Low)
    with pytest.raises(sfx.SfxError) as e:
        sfx.generate("rain", str(tmp_path / "r.wav"))
    assert e.value.code == "sfx:memory:12"


def _run(argv):
    from types import SimpleNamespace
    from thundertalk import cli
    events = []
    out = SimpleNamespace(emit=lambda **e: events.append(e), stage=lambda label: events.append({"label": label}),
                          progress=lambda v: events.append({"progress": v}))
    return cli.execute(cli._parser().parse_args(argv), out), events


def test_download_needs_the_licence_accepted(monkeypatch):
    from thundertalk import cli_library
    monkeypatch.setattr(cli_library, "catalog", lambda: [dict(id=sfx.ID, name="x", kind="sfx", ready=False,
                                                                compatible=True, size_mb=1)])
    called = []
    monkeypatch.setattr(sfx, "download", lambda *a, **kw: called.append(a))
    rc, events = _run(["models", "download", sfx.ID])
    assert rc == 1 and events[-1]["code"] == "license_required" and "Stability AI" in events[-1]["error"]
    rc, events = _run(["models", "download", sfx.ID, "--accept-license"])
    assert rc == 0 and called == [(sfx.ID,)]


def test_cli_refuses_a_non_wav_output_and_a_missing_model(monkeypatch, tmp_path):
    rc, events = _run(["sfx", "a door slams", "--out", str(tmp_path / "x.mp3")])
    assert rc == 1 and events[-1]["code"] == "bad_args"
    monkeypatch.setattr(sfx, "ready", lambda *a: False)
    rc, events = _run(["sfx", "a door slams", "--out", str(tmp_path / "x.wav")])
    assert rc == 1 and events[-1]["code"] == "no_model" and "stable-audio-3-sfx" in events[-1]["error"]


def test_sfx_goes_through_the_app_queue_and_mcp():
    from thundertalk import service
    from thundertalk.mcp import server
    assert "sfx" in service.SERVICE_COMMANDS
    calls = []
    orig = server._cli
    server._cli = lambda *a, **kw: calls.append(a) or {"ok": True}
    try:
        server.make_sound_effect("a door slams", "/tmp/door.wav", seconds=2, variants=3)
    finally:
        server._cli = orig
    a = calls[0]
    assert a[:2] == ("sfx", "a door slams") and a[a.index("--out") + 1] == "/tmp/door.wav"
    assert a[a.index("--variants") + 1] == "3"


def test_worker_writes_one_file_per_take_with_consecutive_seeds(monkeypatch, tmp_path):
    import sys
    import threading
    import types

    import numpy as np
    from thundertalk.core import sfx_worker

    class Model:
        sample_rate = 44100

        def generate(self, text, duration, steps, seed):
            return np.zeros((int(duration * 44100), 2), np.float32) + seed / 1000
    fake = types.ModuleType("thundertalk.core.stable_audio_3")
    fake.load = lambda folder: Model()
    monkeypatch.setitem(sys.modules, "thundertalk.core.stable_audio_3", fake)
    go, cancel = threading.Event(), threading.Event()
    go.set()
    events = []
    outs = [str(tmp_path / f"t-{i}.wav") for i in (1, 2)]
    r = sfx_worker.run({"folder": "x", "prompt": "p", "seconds": 0.5, "steps": 8, "seed": 5, "outputs": outs},
                       events.append, go, cancel)
    assert r["seeds"] == [5, 6] and all((tmp_path / f"t-{i}.wav").exists() for i in (1, 2))
    assert ("progress", 1.0) in events
    cancel.set()
    go.clear()
    with pytest.raises(sfx_worker._Cancelled):
        sfx_worker.run({"folder": "x", "prompt": "p", "seconds": 0.5, "steps": 8, "seed": 5, "outputs": outs},
                       events.append, go, cancel)


def test_auto_prefers_the_fast_engine_and_aliases_resolve(monkeypatch):
    have = set()
    monkeypatch.setattr(sfx, "ready", lambda e=sfx.ID: e in have)
    assert sfx.resolve("auto") == sfx.ID                     # nothing downloaded: name the fast one
    have.add(sfx.MOSS_ID)
    assert sfx.resolve("auto") == sfx.MOSS_ID
    have.add(sfx.ID)
    assert sfx.resolve("auto") == sfx.ID
    assert sfx.resolve("best") == sfx.MOSS_ID and sfx.resolve("fast") == sfx.ID
    with pytest.raises(sfx.SfxError):
        sfx.resolve("loud")


def test_moss_needs_no_licence_and_gets_its_own_defaults(monkeypatch, tmp_path):
    from thundertalk import cli_library
    monkeypatch.setattr(cli_library, "catalog", lambda: [dict(id=sfx.MOSS_ID, name="x", kind="sfx", ready=False,
                                                                compatible=True, size_mb=1)])
    called = []
    monkeypatch.setattr(sfx, "download", lambda *a, **kw: called.append(a))
    rc, _ = _run(["models", "download", sfx.MOSS_ID])
    assert rc == 0 and called == [(sfx.MOSS_ID,)]
    monkeypatch.setattr(sfx, "ready", lambda *a: True)
    seen = {}

    class Fake:
        def run(self, job, relay, cancel, ram_need_mb):
            seen.update(job=job, ram=ram_need_mb)
            return "done"
    monkeypatch.setattr(sfx, "SfxProcess", Fake)
    sfx.generate("a door slams", str(tmp_path / "d.wav"), engine="best")
    assert seen["job"]["steps"] == sfx.MOSS_STEPS and seen["ram"] == sfx.MOSS_RAM_NEED_MB
    assert seen["job"]["folder"].endswith(sfx.MOSS_DIR)


def test_worker_runs_moss_and_drops_the_text_encoder_after_the_first_encoding(monkeypatch, tmp_path):
    import sys
    import threading
    import types

    import numpy as np
    from thundertalk.core import sfx_worker
    released = []

    class Engine:
        release_text_encoder = False

    class Pipe:
        sample_rate = 48000
        engine = Engine()

        def __call__(self, prompt, seconds, num_inference_steps, cfg_scale, seed, progress_bar_cmd, on_step):
            released.append(self.engine.release_text_encoder)
            for i in range(num_inference_steps):
                on_step(i)
            return np.zeros((1, 1, int(seconds * 48000)), np.float32)

        @classmethod
        def from_pretrained(cls, folder):
            return cls()
    fake = types.ModuleType("thundertalk.core.moss_sfx.pipeline_mlx")
    fake.MossSoundEffectPipeline = Pipe
    monkeypatch.setitem(sys.modules, "thundertalk.core.moss_sfx.pipeline_mlx", fake)
    go, cancel = threading.Event(), threading.Event()
    go.set()
    events = []
    outs = [str(tmp_path / f"m-{i}.wav") for i in (1, 2, 3)]
    r = sfx_worker.run({"engine": "moss-sfx", "folder": "x", "prompt": "p", "seconds": 0.5, "steps": 4, "seed": 1,
                        "outputs": outs}, events.append, go, cancel)
    assert released == [True, True, True] and r["sample_rate"] == 48000 and r["channels"] == 1
    assert [e for e in events if e[0] == "progress"][-1] == ("progress", 1.0)


def test_takes_are_peak_normalized_to_minus_one_dbfs():
    import numpy as np
    from thundertalk.core.sfx_worker import PEAK, normalize
    assert abs(np.abs(normalize(np.array([0.1, -0.05], np.float32))).max() - PEAK) < 1e-6   # quiet MOSS take
    assert abs(np.abs(normalize(np.array([[1.3, 0.2]], np.float32))).max() - PEAK) < 1e-6   # overshooting SA3
    assert not normalize(np.zeros(8, np.float32)).any()
