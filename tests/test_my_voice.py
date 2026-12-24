"""Only my voice: other people's stretches are silenced, the user's never."""
import os
import threading
import time

import numpy as np
import pytest

from thundertalk.core import my_voice as mv

SR = 16000
rng = np.random.default_rng(0)


def _unit(v):
    return v / np.linalg.norm(v)


ME, YOU, HUM = (_unit(rng.standard_normal(192)) for _ in range(3))


def _near(v, spread=0.35):
    return _unit(v + spread * _unit(rng.standard_normal(192)))


def _take(parts):
    """parts: [(speaker vector or None for silence, seconds)] -> (audio, embed fn)
    Audio is a tone whose frequency names the speaker, so the fake embedder can
    tell who speaks in a window (by majority)."""
    freq = {id(ME): 220.0, id(YOU): 330.0, id(HUM): 50.0}
    x, owner = [], []
    for v, s in parts:
        n = int(s * SR)
        t = np.arange(n) / SR
        x.append(np.zeros(n, np.float32) if v is None else (0.3 * np.sin(2 * np.pi * freq[id(v)] * t)).astype(np.float32))
        owner.extend([v] * n)
    x = np.concatenate(x)

    def embed(w):
        f = np.abs(np.fft.rfft(w))
        hz = np.argmax(f) * SR / len(w)
        v = min((ME, YOU, HUM), key=lambda u: abs(freq[id(u)] - hz))
        return _near(v)
    return x, embed


def _profile():
    return mv.Profile([_near(ME, 0.2).tolist(), _near(ME, 0.2).tolist()], 60.0, 0.0, "test")


def test_one_voice_is_never_touched():
    x, emb = _take([(ME, 12.0)])
    d = mv.keep_my_voice(x, _profile(), embed=emb)
    assert d.found_me and d.silenced_s == 0.0 and np.array_equal(d.samples, x)


def test_someone_else_is_silenced_and_the_user_kept():
    x, emb = _take([(ME, 5.0), (None, 0.5), (YOU, 5.0), (None, 0.5), (ME, 5.0)])
    d = mv.keep_my_voice(x, _profile(), embed=emb)
    assert d.silenced_s >= 3.0
    me1, you, me2 = x[: 5 * SR], d.samples[int(6.5 * SR): int(9.5 * SR)], d.samples[int(11 * SR):]
    assert np.array_equal(d.samples[: int(4.5 * SR)], me1[: int(4.5 * SR)])     # the user's words untouched
    assert np.allclose(you, 0.0)                                                 # the other voice gone
    assert np.array_equal(me2, x[int(11 * SR):])


def test_user_not_found_means_nothing_is_silenced():
    x, emb = _take([(YOU, 6.0), (None, 0.5), (HUM, 6.0)])
    d = mv.keep_my_voice(x, _profile(), embed=emb)
    assert not d.found_me and d.silenced_s == 0.0


def test_a_short_interjection_is_kept():
    x, emb = _take([(ME, 6.0), (YOU, 0.8), (ME, 6.0)])
    d = mv.keep_my_voice(x, _profile(), embed=emb)
    assert d.silenced_s == 0.0


def test_stray_windows_are_peeled_before_splitting():
    E = np.stack([_near(ME) for _ in range(14)] + [_near(HUM)] + [_near(YOU) for _ in range(8)])
    P = _profile().matrix
    me, other = mv.label_windows(E, P)
    assert other[-8:].all() and not other[:14].any()


def test_profile_file_is_private_and_round_trips(tmp_path):
    p = tmp_path / "voiceprint" / "profile.json"
    prof = mv.learn(None, (ME, 12.0), path=p)
    assert not mv.ready(prof)                                  # 12 s is not enough yet
    prof = mv.learn(prof, (_near(ME, 0.1), 12.0), path=p)
    assert mv.ready(prof) and oct(os.stat(p).st_mode & 0o777) == "0o600"
    back = mv.load_profile(p)
    assert back.seconds == pytest.approx(24.0) and len(back.prints) == 2


def test_learning_drops_a_print_that_disagrees(tmp_path):
    p = tmp_path / "profile.json"
    prof = None
    for _ in range(4):
        prof = mv.learn(prof, (_near(ME, 0.1), 10.0), path=p)
    prof = mv.learn(prof, (YOU, 10.0), path=p)
    M = prof.matrix
    assert (M @ YOU).max() < 0.5                               # the stranger's print is not kept


def test_tracker_embeds_each_window_once_and_never_fails_a_take():
    x, emb = _take([(ME, 6.0), (None, 0.5), (YOU, 5.0)])
    calls = []
    tr = mv.VoiceTracker(_profile())
    mv_default = mv._default_embed
    mv._default_embed = lambda w: (calls.append(1), emb(w))[1]
    try:
        tr.filter(x[: 4 * SR])
        n1 = len(calls)
        tr.filter(x)
        n2 = len(calls)
        tr.filter(x)
        assert len(calls) == n2 and n2 > n1                    # a growing take only embeds what is new
    finally:
        mv._default_embed = mv_default
    broken = mv.VoiceTracker(_profile())
    broken.embed = lambda w: (_ for _ in ()).throw(RuntimeError("onnx"))
    assert np.array_equal(broken.filter(x), x)                 # a failure keeps the take as it was
    assert mv.VoiceTracker(None).filter(x) is x


def test_before_a_profile_only_the_main_voice_is_learned():
    E = np.stack([_near(ME) for _ in range(14)] + [_near(YOU) for _ in range(4)])
    main = mv._main_voice(E)
    assert main[:14].all() and not main[14:].any()


def test_a_take_with_no_clear_main_voice_teaches_nothing():
    E = np.stack([_near(ME) for _ in range(8)] + [_near(YOU) for _ in range(8)])
    assert not mv._main_voice(E).any()


def test_one_voice_take_is_learned_whole():
    E = np.stack([_near(ME) for _ in range(10)])
    assert mv._main_voice(E).all()


# ── two people at once: the extracted voice ──────────────────────────────

def _profile_of(*vs):
    return mv.Profile([v.tolist() for v in vs], 60.0, 0.0, "test")


def _own(scores_in, scores_out):
    """own_voice on a take whose window k matches the profile by scores_in[k], its extraction by scores_out[k]."""
    x = (0.1 * np.sin(np.arange(int((mv.WIN_S + mv.HOP_S * (len(scores_in) - 1)) * SR)) * 0.1)).astype(np.float32)
    z = 0.5 * x
    assert len(mv._voiced_windows(x)) == len(scores_in)
    side = _unit(YOU - (YOU @ ME) * ME)
    vec = lambda s: (s * ME + np.sqrt(1 - s * s) * side).astype(np.float32)

    def by_place(audio, scores):
        base = audio.__array_interface__["data"][0]
        return lambda w: vec(scores[(w.__array_interface__["data"][0] - base) // 4 // int(mv.HOP_S * SR)])
    return x, z, mv.own_voice(x, _profile_of(ME), lambda _x: z, embed=by_place(x, scores_in), embed_out=by_place(z, scores_out))


def test_one_voice_is_not_replaced_by_the_extraction():
    x, _z, d = _own([0.7] * 12, [0.72] * 12)
    assert d.extracted_s == 0 and np.array_equal(d.samples, x)


def test_overlap_uses_the_extraction_and_only_where_it_helps():
    x, z, d = _own([0.7] * 8 + [0.45] * 6 + [0.7] * 8, [0.6] * 8 + [0.75] * 6 + [0.6] * 8)
    assert d.extracted_s > 2
    mid = slice(int(5.0 * SR), int(6.0 * SR))
    assert np.allclose(d.samples[mid], z[mid], atol=1e-6)
    assert np.array_equal(d.samples[: 2 * SR], x[: 2 * SR]) and np.array_equal(d.samples[-2 * SR:], x[-2 * SR:])


def test_the_extractor_vetoes_silencing_unless_the_voices_are_plainly_two(monkeypatch):
    x, emb = _take([(ME, 5.0), (None, 0.5), (YOU, 5.0), (None, 0.5), (ME, 5.0)])
    gone = x.copy()
    gone[int(5.5 * SR): int(10.5 * SR)] *= 0.02
    silenced = lambda z: mv.keep_my_voice(x, _profile(), embed=emb, extracted=z).silenced_s
    assert silenced(x * 0.9) >= 3                             # unrelated voices: no second opinion needed
    monkeypatch.setattr(mv, "PLAIN_GAP", 2.0)                 # closer voices: the extractor decides
    assert silenced(x * 0.9) == 0                             # it still hears the user there
    assert silenced(gone) >= 3


def test_a_failing_extractor_leaves_silencing_working(monkeypatch):
    x, emb = _take([(ME, 5.0), (None, 0.5), (YOU, 5.0), (None, 0.5), (ME, 5.0)])

    def broken(_x):
        raise RuntimeError("no model")
    monkeypatch.setattr(mv, "_default_embed", emb)
    tr = mv.VoiceTracker(_profile(), extract=broken)
    assert np.allclose(tr.filter(x)[int(6.5 * SR): int(9.5 * SR)], 0) and tr._extract is None


def test_audio_sig_sees_silencing_but_not_level_or_fade():
    x = rng.standard_normal(SR * 3).astype(np.float32)
    louder, faded, cut = x * 3, x.copy(), x.copy()
    faded[:480] *= np.linspace(0, 1, 480)
    cut[SR: 2 * SR] = 0
    n = 2 * SR + 100
    assert mv.audio_sig(x, n) == mv.audio_sig(louder, n) == mv.audio_sig(faded, n) != mv.audio_sig(cut, n)
    assert mv.audio_sig(x, SR // 2) == mv.audio_sig(cut, SR // 2)


def test_follow_ends_with_the_take(monkeypatch):
    import time
    monkeypatch.setattr(mv, "TICK_S", 0.01)
    tr = mv.VoiceTracker(None)
    calls, box = [], {"x": np.zeros(2 * SR, np.float32)}
    tr.filter = lambda x: calls.append(len(x))
    tr.follow(lambda: box["x"])
    time.sleep(0.1)
    box["x"] = None                    # cancelled
    time.sleep(0.05)
    n = len(calls)
    box["x"] = np.zeros(3 * SR, np.float32)
    time.sleep(0.1)
    assert n > 0 and len(calls) == n


def test_streamed_extraction_equals_one_pass():
    from thundertalk.core import voice_extract as V
    if not V.available():
        pytest.skip("extractor weights not here")
    t = np.arange(SR * 6) / SR
    x = (0.1 * np.sin(2 * np.pi * 180 * t) * (1 + np.sin(2 * np.pi * 3 * t)) + 0.01 * rng.standard_normal(len(t))).astype(np.float32)
    one = V.ExtractStream(ME)(x)
    live = V.ExtractStream(ME)
    live._begin(V.LEVEL / float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))))      # the level one pass uses
    for n in range(SR, len(x), 5000):
        assert len(live(x[:n])) == n
    assert np.allclose(live(x), one, atol=1e-4)
    assert not np.allclose(live(x[::-1].copy()), one, atol=1e-2)      # other audio: started over, not continued


# ── fetching the separation model ──
def _fetcher(monkeypatch, tmp_path, good_from=None, data=b"weights"):
    import hashlib
    from thundertalk.core import models, voice_extract as ve
    monkeypatch.setattr(ve, "model_path", lambda: tmp_path / "speaker" / ve.FILE)
    monkeypatch.setattr(ve, "SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(ve, "urls", lambda: ["https://a/x", "https://b/x", "https://c/x"])
    asked = []

    def curl(url, dest, *a, **k):
        asked.append(url)
        if url == "https://a/x":
            raise RuntimeError("offline")
        dest.write_bytes(data if url == good_from else b"something else")
    monkeypatch.setattr(models, "_curl_download", curl)
    return ve, asked


def test_model_comes_from_the_first_source_with_the_right_file(monkeypatch, tmp_path):
    ve, asked = _fetcher(monkeypatch, tmp_path, good_from="https://c/x")
    assert ve.missing() and ve.ensure() and not ve.missing()
    assert asked == ["https://a/x", "https://b/x", "https://c/x"]
    assert ve.ensure() and len(asked) == 3                      # not fetched twice


def test_a_wrong_or_unreachable_model_is_never_installed(monkeypatch, tmp_path):
    ve, _ = _fetcher(monkeypatch, tmp_path)
    assert not ve.ensure() and ve.missing()
    assert not list((tmp_path / "speaker").iterdir())           # nothing left behind


def test_model_sources_follow_the_region(monkeypatch):
    from thundertalk.core import netsource as ns, voice_extract as ve
    monkeypatch.setattr(ns, "hf_endpoints", lambda: [ns.HF_OFFICIAL, ns.HF_MIRROR])
    monkeypatch.setenv("THUNDERTALK_REGION", "cn")
    assert [u.split("/")[2] for u in ve.urls()] == [
        "www.modelscope.cn", "dl.entropinia.com", "huggingface.co", "hf-mirror.com"]
    monkeypatch.setenv("THUNDERTALK_REGION", "global")
    assert [u.split("/")[2] for u in ve.urls()] == [
        "huggingface.co", "dl.entropinia.com", "www.modelscope.cn", "hf-mirror.com"]


# ── the voice step and recognition run at the same time ──
def test_extraction_never_moves_recognition_off_the_gpu():
    """MLX's default device is one per process: switching it in the voice step sent
    a recognition running in another thread to the CPU, 0.2 s became seconds (1.29–1.30)."""
    import ast
    from pathlib import Path
    import thundertalk
    from thundertalk.core import voice_extract as V
    tree = ast.parse(Path(V.__file__).read_text("utf-8"))
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [n for n in names if n.split(".")[0] == "mlx"]
    # nowhere else in the app either
    for f in Path(thundertalk.__file__).parent.rglob("*.py"):
        for n in ast.walk(ast.parse(f.read_text("utf-8"))):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                assert not (n.func.attr == "set_default_device"
                            or n.func.attr == "stream" and getattr(n.func.value, "id", "") == "mx"), f"{f.name}:{n.lineno}"


def test_the_default_device_stays_put_while_extraction_runs():
    mx = pytest.importorskip("mlx.core")
    from thundertalk.core import voice_extract as V
    if not V.available():
        pytest.skip("extractor weights not here")
    seen, stop, before = set(), threading.Event(), str(mx.default_device())

    def watch():
        while not stop.is_set():
            seen.add(str(mx.default_device()))
            time.sleep(0.001)
    th = threading.Thread(target=watch)
    th.start()
    V.ExtractStream(ME)(0.05 * rng.standard_normal(SR * 6).astype(np.float32))
    stop.set()
    th.join()
    assert seen == {before}
