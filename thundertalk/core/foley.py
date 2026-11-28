"""Sound for silent video: HunyuanVideo-Foley (Tencent) watches a clip and
generates the matching sound — footsteps when a foot lands, a splash when
someone hits the water — as 48 kHz mono (a stereo track in the video),
optionally steered by a prompt.

Opt-in Studio/CLI feature. Nothing is downloaded until the user asks: the
``foley`` runtime component (upstream code at a pinned commit plus a few
wheels) and ~15 GB of weights (the XXL model, its audio VAE, Synchformer,
SigLIP2 for vision and CLAP for the prompt), all at pinned revisions. The
weights are under the Tencent Hunyuan Community License, which does not apply
in the European Union, the United Kingdom or South Korea; ``LICENSE_NOTE`` is
shown before the download.

Jobs run in a spawned process (``core/foley_worker.py``) managed like
Compose's: memory admission, dictation first, cancel, and the process exit
frees the GPU heap. The generator and audio VAE run on MLX in 8 bits (converted
once from the downloaded checkpoint; the PyTorch copies are then deleted, 11.8
GB); the encoders run on PyTorch in a short-lived child process. Measured on an
M3 Max (36 GB): a 29.3 s clip in 232 s (generation 193 s, 3 windows), peaks
6.4 GB reading the picture and 7.2 GB generating.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Optional

from thundertalk.core.tts_backends.base import BackendInfo, Download

ID = "hunyuanvideo-foley"
REPO = "tencent/HunyuanVideo-Foley"
SIGLIP2_REPO = "google/siglip2-base-patch16-512"
CLAP_REPO = "laion/larger_clap_general"
REVISIONS = {
    REPO: "3abd4e833b95b8db0fc9c687afc52483a48e9a97",
    SIGLIP2_REPO: "a89f5c5093f902bf39d3cd4d81d2c09867f0724b",
    CLAP_REPO: "ada0c23a36c4e8582805bb38fec3905903f18b41",
}
WEIGHTS_DIR, SIGLIP2_DIR, CLAP_DIR = "hunyuanvideo-foley", "siglip2-base-patch16-512", "larger-clap-general"
LICENSE_URL = "https://huggingface.co/tencent/HunyuanVideo-Foley/blob/main/LICENSE"
LICENSE_NOTE = {
    "en": ("HunyuanVideo-Foley is made by Tencent and licensed under the Tencent Hunyuan Community License "
           "(" + LICENSE_URL + "). That licence does not apply in the European Union, the United Kingdom or "
           "South Korea, and it has an acceptable-use policy. By downloading you accept it."),
    "zh": ("HunyuanVideo-Foley 由腾讯开发，使用《腾讯混元社区许可协议》（" + LICENSE_URL + "）。该协议不适用于欧盟、"
           "英国和韩国，并附有使用限制。下载即表示你接受该协议。"),
}
MAX_STEPS, DEFAULT_STEPS, DEFAULT_GUIDANCE = 100, 50, 4.5
# The largest stage keeps ~6.7 GB on the GPU (MLX 8-bit generator; the encoders,
# reading frames one at a time, peak ~6 GB; measured), and GPU memory cannot be
# swapped out, so a job starts only when that much is free (reclaimable pages
# count) and otherwise waits; once running, other apps may be compressed and
# swapped (a slower Mac for a few minutes is accepted).
RAM_NEED_MB = 7500
ADMIT_FREE_PERCENT = 10
ADMIT_LEFT_FRACTION = 0.01         # ~0.4 GB spare on a 36 GB Mac beyond RAM_NEED_MB
ADMIT_WAIT_S = 1800.0              # wait up to 30 min for memory, then fail with foley:memory:<pct>
ABORT_FREE_PERCENT = 5             # stop below 5 % free (twice), or at critical pressure ...
CRITICAL_READINGS = 3              # ... held for 3 s: loading the generator can touch it for a moment

INFO = BackendInfo(
    id=ID, name="HunyuanVideo-Foley XXL",
    blurb_en="Sound effects for silent video, in sync with what happens on screen (Tencent).",
    blurb_zh="根据画面给无声视频配上同步的音效（腾讯）。",
    languages=(), supports_presets=False, supports_clone=False, needs_gpu=True,
    downloads=(
        Download("hf-dir", REPO, dest=WEIGHTS_DIR, size_mb=12740, revision=REVISIONS[REPO],
                 allow=("config.yaml", "hunyuanvideo_foley.pth", "vae_128d_48k.pth",
                        "synchformer_state_dict.pth", "LICENSE", "NOTICE")),
        Download("hf-dir", SIGLIP2_REPO, dest=SIGLIP2_DIR, size_mb=1504, revision=REVISIONS[SIGLIP2_REPO],
                 allow=("config.json", "model.safetensors", "preprocessor_config.json")),
        Download("hf-dir", CLAP_REPO, dest=CLAP_DIR, size_mb=780, revision=REVISIONS[CLAP_REPO],
                 allow=("config.json", "pytorch_model.bin", "tokenizer.json", "tokenizer_config.json",
                        "vocab.json", "merges.txt", "special_tokens_map.json")),
    ),
    components=("torch", "foley"),
)


class FoleyError(RuntimeError):
    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code if not detail else f"{code}: {detail}")
        self.code, self.detail = code, detail


def paths() -> dict:
    from thundertalk.core import models
    root = models.get_models_dir()
    return {"weights": str(root / WEIGHTS_DIR), "siglip2": str(root / SIGLIP2_DIR), "clap": str(root / CLAP_DIR)}


def missing() -> list[Download]:
    from thundertalk.core import speech
    return [d for d in INFO.downloads if not speech.download_ready(d)]


def ready() -> bool:
    from thundertalk.core import runtime
    return not missing() and not runtime.needed("foley")


def download(progress: Optional[Callable[[int, str], None]] = None,
             cancel: Optional[threading.Event] = None) -> None:
    from thundertalk.core import speech
    speech.download_backend(INFO, progress=progress, cancel=cancel)


def generate(video: str, *, prompt: str = "", video_out: str = "", audio_out: str = "",
             steps: int = DEFAULT_STEPS, guidance: float = DEFAULT_GUIDANCE, seed: Optional[int] = None,
             on_event: Callable[[tuple], None] = lambda e: None,
             cancel: Optional[threading.Event] = None) -> dict:
    """Run one job in the worker process; returns the worker's result dict.
    Raises ``FoleyError`` (``no_model``, ``model_busy``, ``foley:memory:<pct>``,
    ``foley:memory_low:<pct>``, ``foley:stalled``, ``foley:failed``,
    ``too_short``, ``cancelled``, ``worker_stopped``)."""
    from thundertalk.core import music_process
    if not ready():
        raise FoleyError("no_model", "Download HunyuanVideo-Foley first")
    if not video_out and not audio_out:
        raise FoleyError("bad_args", "Nothing to write")
    job = {"video": str(Path(video).expanduser().resolve()), "prompt": prompt, "steps": int(steps),
           "guidance": float(guidance), "seed": seed, "paths": paths(),
           "video_out": video_out, "audio_out": audio_out}
    result: dict = {}

    def relay(event):
        if event[0] == "result":
            result.update(event[1])
        else:
            on_event(event)
    try:
        status = FoleyProcess().run(job, relay, cancel or threading.Event(), ram_need_mb=RAM_NEED_MB)
    except music_process.MusicError as exc:
        code = exc.code.replace("music:", "foley:", 1)
        raise FoleyError(code, exc.detail) from None
    if status == "cancelled":
        raise FoleyError("cancelled", "Cancelled")
    return result


def _process_class():
    from thundertalk.core.music_process import MusicProcess

    class _FoleyProcess(MusicProcess):
        """Compose's process manager (admission, dictation first, cancel, kill)
        with the foley worker as the child. The worker's ``done`` event carries
        the result, which the manager would otherwise swallow.

        Memory rules: it waits (up to ``ADMIT_WAIT_S``) until the generator
        fits in free memory, then may run while the Mac compresses and swaps
        other apps (slower for a few minutes is accepted); it stops only when
        free memory nearly runs out or macOS reports critical pressure, so the
        Mac never freezes."""
        admit_free_percent = ADMIT_FREE_PERCENT
        admit_left_fraction = ADMIT_LEFT_FRACTION
        admit_wait_s = ADMIT_WAIT_S
        critical_readings = CRITICAL_READINGS
        warn_free_percent = 10
        abort_free_percent = ABORT_FREE_PERCENT

        def _spawn(self, request):
            import multiprocessing
            from thundertalk.core.foley_worker import _serve
            ctx = multiprocessing.get_context("spawn")
            parent, child = ctx.Pipe(duplex=False)
            self._go, self._cancel = ctx.Event(), ctx.Event()
            self._process = ctx.Process(target=_serve, args=(child, request, self._go, self._cancel),
                                        name="foley", daemon=True)
            try:
                self._process.start()
            except Exception:
                parent.close()
                child.close()
                self._process = None
                raise
            child.close()
            return _ResultPipe(parent)
    return _FoleyProcess


class _ResultPipe:
    """Turns the worker's ``("done", result)`` into a ``("result", …)`` event
    followed by the bare ``("done",)`` the manager expects."""

    def __init__(self, conn) -> None:
        self._conn, self._queued = conn, []

    def poll(self, timeout=0.0):
        return bool(self._queued) or self._conn.poll(timeout)

    def recv(self):
        if self._queued:
            return self._queued.pop(0)
        event = self._conn.recv()
        if event and event[0] == "done" and len(event) > 1:
            self._queued.append(("done",))
            return ("result", event[1])
        return event

    def close(self):
        self._conn.close()


def FoleyProcess():                                         # noqa: N802 - reads like a class at call sites
    return _process_class()()
