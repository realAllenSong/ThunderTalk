"""Sound for video (HunyuanVideo-Foley): download plumbing, windows, worker hooks, CLI/MCP.
No model is loaded here; the end-to-end run is measured separately."""
from __future__ import annotations

import threading
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from thundertalk.core import foley, foley_worker, runtime


# ── pinned source archives in the runtime installer ──
def _archive(tmp_path, files: dict[str, bytes], prefix="Up-abc123/"):
    path = tmp_path / "src.zip"
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(prefix + name, data)
    return path


def test_a_source_archive_unpacks_only_what_is_included_and_hashes_the_tree(tmp_path):
    files = {"pkg/__init__.py": b"", "pkg/m.py": b"x = 1\n", "LICENSE": b"L", "README.md": b"no", "pkg2/a.py": b""}
    archive = _archive(tmp_path, files)
    src = {"strip": "Up-abc123/", "include": ["pkg/", "LICENSE"]}
    out = tmp_path / "out"
    digest = runtime._unpack_source(archive, src, out, None)
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == \
        ["LICENSE", "pkg/__init__.py", "pkg/m.py"]
    assert digest == runtime.tree_sha256({k: v for k, v in files.items() if k.startswith("pkg/") or k == "LICENSE"})
    # The same files packed differently (other compression, order) give the same hash.
    other = tmp_path / "other.zip"
    with zipfile.ZipFile(other, "w", zipfile.ZIP_DEFLATED) as z:
        for name in reversed(list(files)):
            z.writestr("Up-abc123/" + name, files[name])
    assert runtime._unpack_source(other, src, tmp_path / "out2", None) == digest


def test_a_source_archive_with_an_unsafe_path_is_refused(tmp_path):
    archive = _archive(tmp_path, {"pkg/../../evil.py": b"x"})
    with pytest.raises(ValueError):
        runtime._unpack_source(archive, {"strip": "Up-abc123/", "include": ["pkg/"]}, tmp_path / "o", None)


def test_the_foley_component_requires_torch_and_counts_its_source():
    assert runtime.closure("foley") == ("torch", "foley")
    m = runtime._manifest("foley")
    assert m["sources"][0]["package"] == "hunyuanvideo_foley" and len(m["sources"][0]["tree_sha256"]) == 64
    assert {w["name"] for w in m["wheels"]} == {"diffusers", "timm", "loguru", "av", "torchvision"}
    assert all(len(w["sha256"]) == 64 and w["url"].startswith("https://files.pythonhosted.org/")
               for w in m["wheels"])


def test_downloading_foley_installs_the_foley_component(monkeypatch):
    from thundertalk.core import runtime as rt
    from thundertalk.core import speech
    calls = []
    monkeypatch.setattr(rt, "needed", lambda component="torch": True)
    monkeypatch.setattr(rt, "size_mb", lambda component="torch": 1)
    monkeypatch.setattr(rt, "install", lambda progress=None, cancel=None, component="torch": calls.append(component))
    monkeypatch.setattr(speech, "download_ready", lambda d: True)
    monkeypatch.setattr(speech.shutil if hasattr(speech, "shutil") else __import__("shutil"), "disk_usage",
                        lambda p: SimpleNamespace(free=10**15), raising=False)
    speech.download_backend(foley.INFO)
    assert calls == ["foley"]


def test_every_foley_download_is_pinned_and_code_free():
    for d in foley.INFO.downloads:
        assert d.kind == "hf-dir" and len(d.revision) == 40
        assert not any(g.endswith(".py") or g in ("*", "**") for g in d.allow)


# ── windows ──
@pytest.mark.parametrize("seconds", [1.0, 8.0, 15.0, 15.5, 29.4, 45.0, 120.0])
def test_windows_cover_the_clip_within_the_model_limit(seconds):
    spans = foley_worker.windows(seconds)
    assert spans[0][0] == 0.0
    assert all(length <= foley_worker.WINDOW_S + 1e-6 for _, length in spans)
    assert abs(spans[-1][0] + spans[-1][1] - seconds) < 0.01
    for (a, la), (b, _) in zip(spans, spans[1:]):
        assert abs((a + la) - b - foley_worker.OVERLAP_S) < 0.01       # each overlap is OVERLAP_S
    assert min(length for _, length in spans) > foley_worker.WINDOW_S / 2 or len(spans) == 1


def test_join_fills_the_clip_and_keeps_each_window_away_from_the_seams():
    sr = 1000
    spans = foley_worker.windows(29.4)
    pieces = [np.full((2, int(round(length * sr))), k + 1.0, dtype=np.float32) for k, (_, length) in enumerate(spans)]
    out = foley_worker.join(pieces, [s for s, _ in spans], 29.4, sr)
    assert out.shape == (2, int(round(29.4 * sr)))
    assert np.allclose(out[:, :int(5 * sr)], 1.0)                      # first window alone
    assert np.allclose(out[:, -int(2 * sr):], 3.0)                     # last window alone
    assert np.all(out > 0)                                             # no gap at the seams


# ── worker hooks ──
def test_the_stepper_waits_for_dictation_and_stops_on_cancel():
    go, cancel, steps = threading.Event(), threading.Event(), []
    s = foley_worker._Stepper(lambda x: x * 2, go, cancel, lambda: steps.append(1))
    result = {}
    t = threading.Thread(target=lambda: result.setdefault("v", s(3)))
    t.start()
    t.join(0.3)
    assert t.is_alive() and not steps                                  # held while dictation has the GPU
    go.set()
    t.join(2)
    assert result["v"] == 6 and steps == [1]
    cancel.set()
    with pytest.raises(foley_worker._Cancelled):
        s(1)


def test_the_import_stand_ins_cover_what_the_upstream_vae_touches(monkeypatch):
    import sys
    monkeypatch.syspath_prepend(str(foley_worker.shims_dir()))
    for name in [m for m in list(sys.modules) if m == "audiotools" or m.startswith("audiotools.") or m == "argbind"]:
        monkeypatch.delitem(sys.modules, name)
    import argbind
    import audiotools
    from audiotools.ml import BaseModel
    assert argbind.bind(group="x", positional=True)(len) is len and argbind.bind(len) is len
    audiotools.ml.BaseModel.INTERN += ["dac.**"]
    assert issubclass(BaseModel, __import__("torch").nn.Module) and hasattr(audiotools.ml, "Accelerator")
    assert audiotools.STFTParams(window_length=1) is not None and hasattr(audiotools.core, "util")
    with pytest.raises(RuntimeError):
        audiotools.AudioSignal("x.wav")
    assert not hasattr(BaseModel, "load")                               # loading is ours, weights only


def test_the_result_pipe_hands_the_result_over_before_done():
    class Conn:
        def __init__(self):
            self.events = [("stage", "generate"), ("done", {"output": "/o.mp4"})]

        def poll(self, timeout=0.0):
            return bool(self.events)

        def recv(self):
            return self.events.pop(0)

        def close(self):
            pass
    p = foley._ResultPipe(Conn())
    got = []
    while p.poll():
        got.append(p.recv())
    assert got == [("stage", "generate"), ("result", {"output": "/o.mp4"}), ("done",)]


# ── CLI and MCP ──
def _run(argv):
    from thundertalk import cli
    events = []
    out = SimpleNamespace(emit=lambda **e: events.append(e), stage=lambda label: events.append({"label": label}),
                          progress=lambda v: events.append({"progress": v}))
    rc = cli.execute(cli._parser().parse_args(argv), out)
    return rc, events


def test_foley_without_the_download_says_how_to_get_it(monkeypatch, tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    monkeypatch.setattr(foley, "ready", lambda: False)
    rc, events = _run(["foley", str(video), "--out", str(tmp_path / "o.mp4")])
    assert rc == 1 and events[-1]["code"] == "no_model" and "--accept-license" in events[-1]["error"]


def test_foley_checks_its_output_and_steps(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    assert _run(["foley", str(video), "--out", str(tmp_path / "o.mp3")])[1][-1]["code"] == "bad_args"
    assert _run(["foley", str(video), "--out", str(tmp_path / "o.mp4"), "--steps", "500"])[1][-1]["code"] == "bad_args"
    assert _run(["foley", str(tmp_path / "missing.mp4"), "--out", str(tmp_path / "o.mp4")])[1][-1]["code"] == "not_found"


def test_foley_passes_the_job_and_relays_progress(monkeypatch, tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    seen = {}

    def fake_generate(path, **kw):
        seen.update(kw, video=path)
        kw["on_event"](("stage", "generate"))
        kw["on_event"](("progress", 0.5))
        return {"output": kw["video_out"], "duration": 8.0, "windows": 1}
    monkeypatch.setattr(foley, "ready", lambda: True)
    monkeypatch.setattr(foley, "generate", fake_generate)
    rc, events = _run(["foley", str(video), "--out", str(tmp_path / "o.mp4"), "--audio-out", str(tmp_path / "o.wav"),
                       "--prompt", "rain", "--seed", "3"])
    assert rc == 0 and events[-1]["ok"] and events[-1]["engine"] == foley.ID
    assert seen["video_out"].endswith("o.mp4") and seen["audio_out"].endswith("o.wav") and seen["prompt"] == "rain"
    assert {"label": "generate"} in events and {"progress": 0.5} in events


def test_the_licence_must_be_accepted_before_the_download(monkeypatch):
    from thundertalk import cli_library
    monkeypatch.setattr(cli_library, "catalog", lambda: [dict(id=foley.ID, name="x", kind="foley", ready=False,
                                                                compatible=True, size_mb=1)])
    called = []
    monkeypatch.setattr(foley, "download", lambda **kw: called.append(1))
    rc, events = _run(["models", "download", foley.ID])
    assert rc == 1 and events[-1]["code"] == "license_required" and "European Union" in events[-1]["error"]
    rc, events = _run(["models", "download", foley.ID, "--accept-license"])
    assert rc == 0 and called == [1]


def test_foley_jobs_go_through_the_app_queue_and_mcp():
    from thundertalk import service
    from thundertalk.mcp import server
    assert "foley" in service.SERVICE_COMMANDS
    calls = []
    orig = server._cli
    server._cli = lambda *a, **kw: calls.append(a) or {"ok": True}
    try:
        server.add_sound_to_video("/v.mp4", "/o.mp4", prompt="waves")
    finally:
        server._cli = orig
    assert calls[0][:2] == ("foley", "/v.mp4") and "--prompt" in calls[0] and "--out" in calls[0]


def test_foley_starts_only_when_the_generator_fits_and_then_tolerates_pressure(monkeypatch):
    """GPU memory cannot be swapped, so the largest stage (~6.7 GB, the MLX 8-bit
    generator) must fit before it starts; once running, a slower Mac is accepted,
    a frozen one never."""
    from thundertalk.core import memory_policy, music_process
    monkeypatch.setattr(music_process, "_release_gpu", lambda: True)
    P = foley._process_class()
    rules = dict(free_percent=P.admit_free_percent, left_fraction=P.admit_left_fraction)
    monkeypatch.setattr(memory_policy, "free_percent", lambda: 18)           # 6.6 GB free on 36 GB
    with pytest.raises(music_process.MusicError):
        music_process.admit(foley.RAM_NEED_MB, 36864, **rules)
    monkeypatch.setattr(memory_policy, "free_percent", lambda: 25)           # 9.2 GB free
    music_process.admit(foley.RAM_NEED_MB, 36864, **rules)
    assert P.admit_wait_s >= 600                                             # waits rather than failing
    assert P.abort_free_percent < music_process.ABORT_FREE_PERCENT


def test_the_cli_reports_waiting_for_memory(monkeypatch, tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")

    def fake_generate(path, **kw):
        kw["on_event"](("waiting_memory", 21))
        return {"output": kw["video_out"]}
    monkeypatch.setattr(foley, "ready", lambda: True)
    monkeypatch.setattr(foley, "generate", fake_generate)
    rc, events = _run(["foley", str(video), "--out", str(tmp_path / "o.mp4")])
    assert rc == 0 and {"type": "stage", "label": "waiting_for_memory", "free_percent": 21} in events


def test_the_meter_keeps_a_peak_per_stage(monkeypatch, capsys):
    readings = iter([1.0, 3.0, 2.0, 5.0, 4.0, 4.0, 4.0])
    monkeypatch.setattr(foley_worker, "footprint_gb", lambda: next(readings, 4.0))
    m = foley_worker._Meter(every=3600)                    # sampled only at stage changes here
    m.enter("read_video")
    m._sample()
    m.enter("load_model")
    m._sample()
    peaks = m.close()
    assert peaks == {"read_video": 3.0, "load_model": 5.0}
    assert "[foley] load_model: peak 5.0 GB" in capsys.readouterr().err


def test_the_footprint_reads_this_process():
    import platform
    gb = foley_worker.footprint_gb()
    assert (gb > 0.01) if platform.system() == "Darwin" else gb == 0.0


def _tiny_video(path, frames=30, fps=10, size=(48, 32)):
    import av
    import numpy as np
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=fps)
        s.width, s.height, s.pix_fmt = size[0], size[1], "yuv420p"
        for i in range(frames):
            img = np.full((size[1], size[0], 3), (i * 8) % 255, dtype=np.uint8)
            for p in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def test_frames_transformed_while_decoding_equal_transforming_afterwards(tmp_path):
    """Streaming the preprocessing (to stop holding raw 1080p frames) must not change a value."""
    from thundertalk.core import runtime
    try:
        runtime.activate("foley")
    except Exception:                                       # noqa: BLE001 - component not installed here
        pass
    pytest.importorskip("av")
    torch = pytest.importorskip("torch")
    from thundertalk.core import foley_worker as fw
    v = tmp_path / "v.mp4"
    _tiny_video(v)
    fn = lambda f: torch.from_numpy(f).permute(2, 0, 1).float().mean(0, keepdim=True) / 255   # noqa: E731
    for fps, start, length in ((25, 0.0, 3.0), (8, 0.0, 3.0), (25, 1.0, 1.5)):
        raw = fw.frames(str(v), fps, start, length)
        streamed = fw.frames(str(v), fps, start, length, fn)
        assert streamed.shape[0] == raw.shape[0]
        assert torch.equal(streamed, torch.stack([fn(f) for f in raw]))


def test_mlx_weights_are_converted_once(tmp_path, monkeypatch):
    from thundertalk.core import foley_worker as fw
    paths = {"weights": str(tmp_path / "hunyuanvideo-foley")}
    out = fw.mlx_dir(paths)
    out.mkdir()
    (out / "foley_mlx.json").write_text("{}")
    (out / "dac_decoder.safetensors").write_bytes(b"x")
    assert fw.ensure_mlx_weights(paths) == (out, False)       # already there: no conversion, no import


def test_encoder_child_errors_reach_the_job(tmp_path):
    """The MLX engine reads the picture in its own process; its failure must surface, not hang."""
    import threading
    from thundertalk.core import foley_worker as fw
    meter = fw._Meter()
    with pytest.raises(RuntimeError):
        fw.encode_in_child(str(tmp_path / "missing.mp4"), [(0.0, 2.0)], "", {"weights": str(tmp_path),
                           "siglip2": str(tmp_path), "clap": str(tmp_path)}, threading.Event(), meter)
    meter.close()
    assert meter.child is None


def test_torch_generator_is_dropped_only_after_mlx_works(tmp_path):
    from thundertalk.core import foley_worker as fw
    w = tmp_path / "hunyuanvideo-foley"
    w.mkdir()
    for name in (*fw.TORCH_ONLY_FILES, "synchformer_state_dict.pth"):
        (w / name).write_bytes(b"x" * 1000)
    paths = {"weights": str(w)}
    assert fw.drop_torch_weights(paths) >= 0
    assert not any((w / n).exists() for n in fw.TORCH_ONLY_FILES)
    assert (w / "synchformer_state_dict.pth").exists()          # the encoders still need it
    with pytest.raises(RuntimeError):                            # no MLX copy and nothing to convert from
        fw.ensure_mlx_weights(paths)


def test_mlx_encoders_are_used_only_when_all_their_files_are_there(tmp_path):
    from thundertalk.core import foley_worker as fw
    assert not fw.mlx_encoders_present(tmp_path)
    for name in fw.MLX_ENCODER_FILES:
        (tmp_path / name).write_bytes(b"x")
    assert not fw.mlx_encoders_present(tmp_path)            # tokenizer still missing
    (tmp_path / "clap_tokenizer").mkdir()
    assert fw.mlx_encoders_present(tmp_path)
