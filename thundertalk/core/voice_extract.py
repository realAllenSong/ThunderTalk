"""The user's voice out of a mixture: a small network told whose voice to keep.

``my_voice`` can silence a stretch where only someone else talks; when two
people talk at once the user's words lie under the other voice, and this model
(tt-pse, ours, 2.5 M weights, conditioned on the CAM++ voiceprint) lifts them out.

It is causal, so it runs along while the user speaks: ``ExtractStream`` is
handed the recording so far, computes only what is new and gives the same
result as one pass over the whole take. It runs on the CPU (0.04 s per second
of audio on an M3 Max) and never takes the GPU from recognition. All MLX work
happens on one thread: compiled MLX graphs belong to the thread that made them.
"""

from __future__ import annotations

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import numpy as np

SR = 16000
N_FFT, HOP = 512, 256
LEVEL = 0.05               # loudness (RMS) the network was trained at
REGAIN_DB = 3.0            # start over when the level so far is this far from the one in use …
REGAIN_UNTIL_S = 15.0      # … but only early in a take, while starting over is cheap
START_S = 1.0              # audio needed before the level means anything
CHUNK = 64                 # frames per evaluation (about 1 s)
EDGE = 1024                # the recorder fades a finished take in and out; ignored when comparing
FILE = "tt-pse-v2.npz"
SHA256 = "807621eeb3db657fc57149d5013df2efdcec56fa4d9fa1238db6b5158117deec"
SIZE_MB = 5
REPO = "ThunderTalk-Own-Voice"      # Hugging Face Oulasong/…, ModelScope oulasong/…; R2 keeps a copy

BANDS = [4] * 8 + [8] * 8 + [16] * 6
BANDS += [(257 - sum(BANDS)) // 2, 257 - sum(BANDS) - (257 - sum(BANDS)) // 2]
WIN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)   # periodic Hann

try:
    import mlx.core as mx
except Exception:           # noqa: BLE001 — no MLX: the caller goes on without extraction
    mx = None


def _compiled(fn):
    return mx.compile(fn) if mx is not None else fn


# ── the weights file ─────────────────────────────────────────────────────

def model_path() -> Path:
    from thundertalk.core.models import get_models_dir
    return get_models_dir() / "speaker" / FILE


def available() -> bool:
    return mx is not None and model_path().is_file()


def missing() -> bool:
    """This Mac can run the model but does not have it yet."""
    return mx is not None and not model_path().is_file()


def urls() -> list[str]:
    """Every place that serves the weights, the one this network suits first."""
    from thundertalk.core import netsource as ns
    hf = [f"{h}/Oulasong/{REPO}/resolve/main/{FILE}" for h in ns.hf_endpoints()]
    ms = f"{ns.MODELSCOPE}/models/oulasong/{REPO}/resolve/master/{FILE}"
    r2 = f"{ns.R2}/models/{FILE}"
    return [ms, r2, *hf] if ns.in_mainland_china() else [hf[0], r2, ms, *hf[1:]]


_fetching = threading.Lock()


def ensure(cancel: Optional[threading.Event] = None) -> bool:
    """Fetch the weights if they are not here yet; False when they could not be
    had (offline, a bad download): only-my-voice then works without extraction.
    A second caller waits for the download that is already running."""
    with _fetching:
        return _fetch(cancel)


def _fetch(cancel: Optional[threading.Event]) -> bool:
    if mx is None:
        return False
    if available():
        return True
    from thundertalk.core import models
    dest = model_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    for url in urls():
        try:
            models._curl_download(url, tmp, lambda *_: None, cancel, 0, 99, mirrors=False)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() == SHA256:
                tmp.replace(dest)
                return True
        except models.DownloadCancelled:
            return False
        except Exception:   # noqa: BLE001 — try the next source
            pass
        finally:
            tmp.unlink(missing_ok=True)
    return False


# ── the network (same as training, checked against it) ───────────────────
def layer_norm(x, w, b, eps=1e-5):
    return mx.fast.layer_norm(x, w, b, eps)


def linear(x, p):
    return x @ p["w"].T + p["b"]


def gru(x, p, h=None):
    """x (N, L, in) -> all hidden (N, L, H), last hidden. PyTorch GRU equations, gates r, z, n."""
    H = p["whh"].shape[1]
    xi = x @ p["wih"].T + p["bih"]
    bhr, bhn = p["bhh"][:2 * H], p["bhh"][2 * H:]
    whh_t = p["whh"].T
    if h is None: h = mx.zeros((x.shape[0], H), dtype=x.dtype)
    outs = []
    for t in range(x.shape[1]):
        h = _gru_step(xi[:, t], h, whh_t, bhr, bhn)
        outs.append(h)
    return mx.stack(outs, axis=1), h


@_compiled
def _gru_step(xt, h, whh_t, bhr, bhn):
    H = h.shape[-1]
    hh = h @ whh_t
    rz = mx.sigmoid(xt[:, :2 * H] + hh[:, :2 * H] + bhr)
    r, z = rz[:, :H], rz[:, H:]
    n = mx.tanh(xt[:, 2 * H:] + r * (hh[:, 2 * H:] + bhn))
    return (1 - z) * n + z * h


class PSE:
    def __init__(self, weights):
        """weights: dict name -> np.ndarray, as written by export_npz() (torch state_dict names)."""
        W = {k: mx.array(np.asarray(v, np.float32)) for k, v in weights.items()}
        self.n_blocks = 1 + max(int(k.split(".")[1]) for k in W if k.startswith("blocks."))
        lin = lambda pre: {"w": W[pre + ".weight"], "b": W[pre + ".bias"]}
        g = lambda pre, sfx="": {"wih": W[f"{pre}.weight_ih_l0{sfx}"], "whh": W[f"{pre}.weight_hh_l0{sfx}"],
                                 "bih": W[f"{pre}.bias_ih_l0{sfx}"], "bhh": W[f"{pre}.bias_hh_l0{sfx}"]}
        self.inp = [(lin(f"inp.{k}.0"), W[f"inp.{k}.1.weight"], W[f"inp.{k}.1.bias"]) for k in range(len(BANDS))]
        self.spk = (lin("spk_in.0"), W["spk_in.1.weight"], lin("spk_in.2"))
        self.blocks = []
        for j in range(self.n_blocks):
            p = f"blocks.{j}"
            self.blocks.append(dict(n1=(W[p + ".n1.weight"], W[p + ".n1.bias"]), time=g(p + ".time"),
                                    tp=lin(p + ".tp"), n2=(W[p + ".n2.weight"], W[p + ".n2.bias"]),
                                    bf=g(p + ".band"), bb=g(p + ".band", "_reverse"),
                                    bp=lin(p + ".bp"), film=lin(p + ".film")))
        self.out = [(W[f"out.{k}.0.weight"], W[f"out.{k}.0.bias"], lin(f"out.{k}.1"), lin(f"out.{k}.3"))
                    for k in range(len(BANDS))]

    def speaker(self, spk):
        l0, a, l2 = self.spk
        y = linear(mx.array(np.asarray(spk, np.float32))[None], l0)
        y = mx.maximum(y, 0) + a * mx.minimum(y, 0)                 # PReLU (one slope)
        return linear(y, l2)                                         # (1, 192)

    def spec(self, Xr, Xi, s, states=None):
        """Xr, Xi: (257, T) mx arrays; s: speaker() output. -> mask (Mr, Mi), new states."""
        mag = mx.log1p(mx.sqrt(Xr * Xr + Xi * Xi))
        feats, i = [], 0
        for (l, nw, nb), w in zip(self.inp, BANDS):
            f = mx.concatenate([Xr[i:i + w], Xi[i:i + w], mag[i:i + w]], axis=0).T       # (T, 3w)
            feats.append(layer_norm(linear(f, l), nw, nb)); i += w
        x = mx.stack(feats, axis=0)                                  # (K, T, D)
        K, T, D = x.shape
        new = []
        for j, b in enumerate(self.blocks):
            y, h = gru(layer_norm(x, *b["n1"]), b["time"], None if states is None else states[j])
            new.append(h)
            x = x + linear(y, b["tp"])
            y = layer_norm(x, *b["n2"]).transpose(1, 0, 2)           # (T, K, D)
            yf, _ = gru(y, b["bf"])
            yb, _ = gru(y[:, ::-1], b["bb"])
            y = mx.concatenate([yf, yb[:, ::-1]], axis=-1)
            x = x + linear(y, b["bp"]).transpose(1, 0, 2)
            gb = linear(s, b["film"])[0]
            x = x * (1 + gb[:D]) + gb[D:]
        Mr, Mi = [], []
        for k, ((nw, nb, l1, l3), w) in enumerate(zip(self.out, BANDS)):
            m = linear(mx.tanh(linear(layer_norm(x[k], nw, nb), l1)), l3).T             # (4w, T)
            m = m[:2 * w] * mx.sigmoid(m[2 * w:])
            Mr.append(m[:w]); Mi.append(m[w:])
        return mx.concatenate(Mr, 0), mx.concatenate(Mi, 0), new


# ── running along with a recording ───────────────────────────────────────

_worker = ThreadPoolExecutor(1, thread_name_prefix="voice-extract")
_net: Optional[PSE] = None


def _load() -> "PSE":
    global _net
    if _net is None:
        with np.load(model_path()) as z:
            _net = PSE({k: z[k] for k in z.files})
    return _net


class ExtractStream:
    """One take, one voice. ``__call__(x)`` takes the whole recording so far and
    returns the user's voice in it, same length. The array returned is reused by
    the next call; copy it to keep it."""

    def __init__(self, spk: np.ndarray, net: Optional["PSE"] = None) -> None:
        self._spk_vec = np.asarray(spk, np.float32)
        self._net = net
        self.restarts = -1
        self.settled = False      # set when the take ends: starting over then would be waited for
        self._seen = np.zeros(0, np.float32)           # the recording as last seen
        self._sum = np.zeros(0, np.float32)            # overlap-add of the finished frames
        self._z = np.zeros(0, np.float32)              # the user's voice
        self._begin(0.0)

    def _begin(self, gain: float) -> None:
        self._gain = gain
        self._states = None
        self._frames = 0                               # frames folded into _sum for good
        self._n = 0                                    # samples they came from
        self._sum[:] = 0
        self.restarts += 1

    def _room(self, n: int) -> None:
        """Buffers that grow by doubling. Arrays a little longer on every call would
        never be reused by the allocator: 2 GB after five minutes."""
        if len(self._seen) >= n:
            return
        size = max(n, 2 * len(self._seen), 60 * SR)
        for name in ("_seen", "_sum", "_z"):
            new = np.zeros(size + 2 * N_FFT, np.float32)
            old = getattr(self, name)
            new[: len(old)] = old
            setattr(self, name, new)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32).reshape(-1)
        return _worker.submit(self._run, x).result()

    # ── worker thread ──
    def _run(self, x: np.ndarray) -> np.ndarray:
        with mx.stream(mx.cpu):
            if self._net is None:
                self._net = _load()
            if len(x) < N_FFT:
                return x.copy()
            n = self._n
            same = n <= len(x) and (n <= 2 * EDGE or np.array_equal(self._seen[EDGE:n - EDGE:7], x[EDGE:n - EDGE:7]))
            level = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-9
            want = LEVEL / level
            off = abs(20 * np.log10(want / self._gain)) if self._gain > 0 else 1e9
            if not same or self._gain <= 0 or (not self.settled and off > REGAIN_DB and len(x) <= REGAIN_UNTIL_S * SR):
                self._begin(want)
            return self._advance(x)

    def _advance(self, x: np.ndarray) -> np.ndarray:
        # Frame t is centred on sample t*HOP; it is final once it does not reach past the end.
        final = max(self._frames, (len(x) - HOP) // HOP + 1)
        total = 1 + len(x) // HOP
        first = self._frames
        self._room(len(x))
        spk = self._net.speaker(self._spk_vec)
        if final > first:
            y, self._states = self._frames_out(x, first, final, spk, self._states)
            self._add(self._sum, y, first)
            self._frames = final
            self._seen[self._n: len(x)] = x[self._n:]
            self._n = len(x)
        lo = first * HOP                                 # everything before is as it was
        tail = self._sum[lo: total * HOP + HOP].copy()
        if total > final:                               # the last frame or two, redone when more audio comes
            y, _ = self._frames_out(x, final, total, spk, self._states)
            self._add(tail, y, final - first)
        # The buffers are in centre-padded time: sample i sits at i + HOP.
        w2 = WIN ** 2
        norm = np.tile(w2[:HOP] + w2[HOP:], total - first + 1)
        norm[(total - first) * HOP:] = w2[HOP:]
        if first == 0:
            norm[:HOP] = w2[:HOP]
        tail = tail / np.where(norm > 1e-11, norm, 1.0) / self._gain
        at = lo - HOP
        skip = max(0, -at)
        end = min(len(x), at + len(tail))
        self._z[at + skip: end] = tail[skip: end - at]
        return self._z[: len(x)]

    def _audio(self, x: np.ndarray, a: int, b: int) -> np.ndarray:
        """Centre-padded samples a..b (mirrored at both ends, like torch.stft)."""
        i = np.arange(a, b) - HOP
        i = np.abs(i)
        over = i >= len(x)
        i[over] = 2 * (len(x) - 1) - i[over]
        return x[i] * self._gain

    def _frames_out(self, x, a, b, spk, states):
        """Frames a..b, a couple of seconds at a time: MLX builds the graph of everything
        asked for before it runs, which for a long stretch would take gigabytes."""
        parts = []
        for i in range(a, b, CHUNK):
            j = min(b, i + CHUNK)
            idx = np.arange(N_FFT)[None, :] + HOP * np.arange(j - i)[:, None]
            X = np.fft.rfft(self._audio(x, i * HOP, (j - 1) * HOP + N_FFT)[idx] * WIN, axis=1).T.astype(np.complex64)
            Xr, Xi = mx.array(X.real), mx.array(X.imag)
            Mr, Mi, states = self._net.spec(Xr, Xi, spk, states)
            Yr, Yi = Xr * Mr - Xi * Mi, Xr * Mi + Xi * Mr
            mx.eval(Yr, Yi, states)
            Y = np.array(Yr) + 1j * np.array(Yi)
            parts.append(np.fft.irfft(Y.T, n=N_FFT, axis=1).astype(np.float32) * WIN)
        return np.concatenate(parts), states

    @staticmethod
    def _add(buf: np.ndarray, frames: np.ndarray, first: int) -> None:
        T, at = len(frames), first * HOP
        buf[at: at + T * HOP] += frames[:, :HOP].reshape(-1)
        buf[at + HOP: at + HOP + T * HOP] += frames[:, HOP:].reshape(-1)
