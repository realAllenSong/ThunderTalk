"""Sound effects from a text prompt: Stable Audio 3 small-sfx (Stability AI) on MLX.

"a glass shatters on a tile floor" → a few seconds of 44.1 kHz stereo sound.
Opt-in Studio/CLI feature: nothing is downloaded until the user asks (~3.4 GB,
pinned revision of the MLX conversion). The weights are under the Stability AI
Community License (free below US$1M annual revenue; commercial use must be
registered with Stability AI; products using it show "Powered by Stability
AI") and the text encoder under the Gemma Terms of Use; ``LICENSE_NOTE`` is
shown before the download.

Measured on an M3 Max: 0.24–0.47 s per clip (8 steps), peak 3 GB, model load
0.5 s. Jobs run in a spawned process (``core/sfx_worker.py``) under the same
manager as Compose and Foley: memory admission, dictation first, cancel, and
the process exit returns the memory.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Optional

from thundertalk.core.tts_backends.base import BackendInfo, Download

ID = "stable-audio-3-sfx"
REPO = "mlx-community/stable-audio-3-small-sfx"
REVISION = "ca6c38718d27cd2b446a4661c8851f1f3d0a3870"
DIR = "stable-audio-3-small-sfx"
LICENSE_URL = "https://stability.ai/community-license-agreement"
LICENSE_NOTE = {
    "en": ("Stable Audio 3 is made by Stability AI under the Stability AI Community License (" + LICENSE_URL + "): "
           "free for individuals and organisations with under US$1M annual revenue (commercial use must be "
           "registered with Stability AI; larger organisations need a licence from them), and its output may not "
           "be used to train other generative models. Its text encoder is under the Gemma Terms of Use. "
           "By downloading you accept both."),
    "zh": ("Stable Audio 3 由 Stability AI 开发，使用《Stability AI 社区许可协议》（" + LICENSE_URL + "）："
           "年收入低于 100 万美元的个人和组织可免费使用（商用需在 Stability AI 登记，规模更大的组织需向其取得授权），"
           "生成的内容不得用于训练其他生成模型。其文本编码器适用 Gemma 使用条款。下载即表示你接受以上条款。"),
}
MAX_SECONDS, DEFAULT_SECONDS = 30.0, 3.0
MAX_VARIANTS, DEFAULT_STEPS, MAX_STEPS = 8, 8, 50
RAM_NEED_MB = 3500                 # peak 3.0 GB measured, plus room for a long clip's decode

INFO = BackendInfo(
    id=ID, name="Stable Audio 3 (sound effects)",
    blurb_en="Sound effects from a short description: whooshes, dings, crowds, rain (Stability AI).",
    blurb_zh="根据一句描述生成音效：转场、提示音、人群、雨声（Stability AI）。",
    languages=(), supports_presets=False, supports_clone=False, needs_gpu=True,
    downloads=(
        Download("hf-dir", REPO, dest=DIR, size_mb=3370, revision=REVISION,
                 allow=("config.json", "model.safetensors", "model.safetensors.index.json",
                        "t5gemma-b-b-ul2/config.json", "t5gemma-b-b-ul2/model.safetensors",
                        "t5gemma-b-b-ul2/tokenizer.model")),
    ),
)


class SfxError(RuntimeError):
    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code if not detail else f"{code}: {detail}")
        self.code, self.detail = code, detail


def folder() -> Path:
    from thundertalk.core import models
    return models.get_models_dir() / DIR


def missing() -> list[Download]:
    from thundertalk.core import speech
    return [d for d in INFO.downloads if not speech.download_ready(d)]


def ready() -> bool:
    return not missing()


def download(progress: Optional[Callable[[int, str], None]] = None,
             cancel: Optional[threading.Event] = None) -> None:
    from thundertalk.core import speech
    speech.download_backend(INFO, progress=progress, cancel=cancel)


def output_paths(out: str, variants: int) -> list[str]:
    """``x.wav`` for one take; ``x-1.wav … x-N.wav`` for several."""
    p = Path(out)
    if variants == 1:
        return [str(p)]
    return [str(p.with_name(f"{p.stem}-{i}{p.suffix}")) for i in range(1, variants + 1)]


def generate(prompt: str, out: str, *, seconds: float = DEFAULT_SECONDS, variants: int = 1,
             steps: int = DEFAULT_STEPS, seed: Optional[int] = None,
             on_event: Callable[[tuple], None] = lambda e: None,
             cancel: Optional[threading.Event] = None) -> dict:
    """Run one job in the worker process; returns its result dict.
    Raises ``SfxError`` (``no_model``, ``bad_args``, ``sfx:memory:<pct>``, ``sfx:memory_low:<pct>``,
    ``sfx:stalled``, ``sfx:failed``, ``cancelled``, ``worker_stopped``)."""
    from thundertalk.core import music_process
    if not ready():
        raise SfxError("no_model", "Download Stable Audio 3 first")
    if not prompt.strip():
        raise SfxError("bad_args", "Describe the sound")
    if not 0 < seconds <= MAX_SECONDS:
        raise SfxError("bad_args", f"seconds must be between 0 and {MAX_SECONDS:g}")
    if not 1 <= variants <= MAX_VARIANTS:
        raise SfxError("bad_args", f"variants must be 1–{MAX_VARIANTS}")
    if not 1 <= steps <= MAX_STEPS:
        raise SfxError("bad_args", f"steps must be 1–{MAX_STEPS}")
    job = {"prompt": prompt.strip(), "seconds": float(seconds), "steps": int(steps), "seed": seed,
           "folder": str(folder()), "outputs": output_paths(str(Path(out).expanduser().resolve()), variants)}
    result: dict = {}

    def relay(event):
        if event[0] == "result":
            result.update(event[1])
        else:
            on_event(event)
    try:
        status = SfxProcess().run(job, relay, cancel or threading.Event(), ram_need_mb=RAM_NEED_MB)
    except music_process.MusicError as exc:
        raise SfxError(exc.code.replace("music:", "sfx:", 1), exc.detail) from None
    if status == "cancelled":
        raise SfxError("cancelled", "Cancelled")
    return result


def _process_class():
    from thundertalk.core.foley import _ResultPipe
    from thundertalk.core.music_process import MusicProcess

    class _SfxProcess(MusicProcess):
        """The Compose/Foley process manager with the sound-effect worker as the child."""
        admit_wait_s = 600.0
        critical_readings = 3

        def _spawn(self, request):
            import multiprocessing
            from thundertalk.core.sfx_worker import _serve
            ctx = multiprocessing.get_context("spawn")
            parent, child = ctx.Pipe(duplex=False)
            self._go, self._cancel = ctx.Event(), ctx.Event()
            self._process = ctx.Process(target=_serve, args=(child, request, self._go, self._cancel),
                                        name="sfx", daemon=True)
            try:
                self._process.start()
            except Exception:
                parent.close()
                child.close()
                self._process = None
                raise
            child.close()
            return _ResultPipe(parent)
    return _SfxProcess


def SfxProcess():                                           # noqa: N802 - reads like a class at call sites
    return _process_class()()
