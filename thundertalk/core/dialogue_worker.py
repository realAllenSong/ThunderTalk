"""Dialogue worker process (spawned by ``core/dialogue.py``): loads MOSS-TTSD on MLX, speaks the
script with one reference voice per speaker, writes the WAV at -16 LUFS, exits so the ~18 GB go back
to macOS."""
from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

LOCAL_FIELDS = ("local_ffn_hidden_size", "local_hidden_size", "local_num_layers")
# OpenMOSS's recommended decoding for MOSS-TTSD v1.0 (model card). mlx-audio otherwise uses the MOSS-TTS
# defaults (audio temperature 1.7, top-p 0.8, top-k 25, no repetition penalty), which garbled words at
# the start of a speaker's turn.
SAMPLING = {"audio_temperature": 1.1, "audio_top_p": 0.9, "audio_top_k": 50, "audio_repetition_penalty": 1.1}


class _Cancelled(Exception):
    pass


class _StreamTap:
    """Plays the dialogue while it is being made. MOSS-TTSD writes its audio codes in a delay pattern
    (codebook k of frame f arrives k steps late); this taps each generated row on its way back into the
    model, rebuilds the frames that are complete, decodes them with the audio tokenizer's causal
    streaming decoder and sends the audio up as ``("chunk", samples, rate)``. The saved file still comes
    from the model's own full decode, so it is identical to a run without the tap."""

    def __init__(self, model, send, first_frames: int = 12, chunk_frames: int = 25) -> None:
        import numpy as np
        self._np = np
        self.model, self.send = model, send
        self.n_vq = int(model.config.n_vq)
        self.pad = int(model.config.audio_pad_code)
        self.first, self.chunk = first_frames, chunk_frames          # 12.5 frames a second
        self.rows: list = []
        self.done = 0
        self.sent = 0
        self.prompt_seen = False
        self.decoded_any = False
        self.after_gap = False
        self.decoder = model._make_audio_tokenizer_streaming_decoder()
        self.rate = int(model.sample_rate)

    def on_input(self, ids) -> None:
        if ids.ndim != 3 or ids.shape[0] != 1:
            return
        if not self.prompt_seen:                 # the first call carries the whole prompt
            self.prompt_seen = True
            return
        if ids.shape[1] != 1:                    # not a single generated row: not generation
            return
        self.rows.append(self._np.array(ids[0, -1, 1:], dtype=self._np.int32))
        self._emit(final=False)

    def finish(self) -> None:
        self._emit(final=True)

    def _emit(self, final: bool) -> None:
        if self.decoder is None:
            return
        np = self._np
        complete = len(self.rows) - self.n_vq + 1          # frames with every codebook in
        need = self.first if self.sent == 0 else self.chunk
        if complete - self.done < (1 if final else need):
            return
        frames = np.stack([[self.rows[f + k][k] for k in range(self.n_vq)]
                           for f in range(self.done, complete)])
        self.done = complete
        # The model's own decode splits the codes at pad frames and decodes each run afresh; do the same
        # (a fresh decoder state after every gap), so the stream matches the saved file.
        pad = np.all(frames == self.pad, axis=1)
        pieces, run = [], []
        for frame, is_pad in zip(frames, pad):
            if is_pad:
                if run:
                    pieces.append(np.stack(run))
                    run = []
                self.after_gap = self.decoded_any
                continue
            if self.after_gap and not run:
                pieces.append(None)                           # marker: reset before the next run
                self.after_gap = False
            run.append(frame)
        if run:
            pieces.append(np.stack(run))
        out = []
        for piece in pieces:
            if piece is None:
                self.decoder.reset()
                continue
            audio = np.asarray(self.decoder.decode_frames(piece), dtype=np.float32)
            out.append(audio.reshape(-1) if audio.ndim == 1 or audio.shape[-1] != 1 else audio[:, 0])
            self.decoded_any = True
        audio = np.concatenate(out) if out else np.zeros(0, np.float32)
        if len(audio):
            self.sent += 1
            self.send(("chunk", audio, self.rate))


def _gate(go, cancel) -> None:
    """Dictation first: wait while ``go`` is cleared, stop when cancelled."""
    while not go.wait(0.1):
        if cancel.is_set():
            raise _Cancelled()
    if cancel.is_set():
        raise _Cancelled()


def model_dir(folder: Path) -> Path:
    """The 8-bit weights with MOSS-TTSD's own config shape: mlx-community's conversion added
    local-transformer fields that make mlx-audio build a different architecture. The weights are
    linked, not copied."""
    src = folder / "mlx-int8" if (folder / "mlx-int8" / "config.json").is_file() else folder
    dst = folder / "thundertalk"
    dst.mkdir(exist_ok=True)
    for f in src.iterdir():
        link = dst / f.name
        if f.name != "config.json" and not link.exists():
            link.symlink_to(f.resolve())
    cfg = json.loads((src / "config.json").read_text("utf-8"))
    for k in LOCAL_FIELDS:
        cfg.pop(k, None)
    (dst / "config.json").write_text(json.dumps(cfg, indent=1), "utf-8")
    return dst


def run(job: dict, send, go, cancel) -> dict:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import mlx.core as mx
    import numpy as np
    import soundfile as sf
    from safetensors import safe_open
    mx.set_cache_limit(2 << 30)                  # freed buffers go back instead of piling up past the limit
    send(("stage", "load"))
    path = model_dir(Path(job["model"]))
    with safe_open(str(path / "model.safetensors"), "np") as fh:
        scaled = {k[: -len(".scales")] for k in fh.keys() if k.endswith(".scales")}
    from mlx_audio.tts.models.moss_tts import Model
    Model.model_quant_predicate = lambda self, p, m: p in scaled     # the conversion quantized embeddings too
    from mlx_audio.tts.utils import load_model
    t0 = time.monotonic()
    model = load_model(str(path))
    model.config.audio_tokenizer_pretrained_name_or_path = job["tokenizer"]
    load_s = time.monotonic() - t0
    _gate(go, cancel)
    send(("stage", "generate"))
    if job.get("seed") is not None:
        mx.random.seed(int(job["seed"]))
    sampling = {**SAMPLING, **(job.get("sampling") or {})}
    tap = _StreamTap(model, send) if job.get("stream") else None
    cls = type(model)
    plain_call = cls.__call__
    if tap is not None:
        def tapped(self, input_ids, *a, **k):
            tap.on_input(input_ids)
            _gate(go, cancel)
            return plain_call(self, input_ids, *a, **k)
        cls.__call__ = tapped
    t0 = time.monotonic()
    chunks = []
    try:
        for r in model.generate(text=job["text"], ref_audio=job["refs"], ref_text=job["ref_texts"], **sampling):
            chunks.append(np.array(r.audio, dtype=np.float32).reshape(-1))
            send(("progress", -1))
            _gate(go, cancel)
    finally:
        cls.__call__ = plain_call
    if tap is not None:
        tap.finish()
    gen_s = time.monotonic() - t0
    audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    if not len(audio):
        raise RuntimeError("no audio")
    from thundertalk.core import loudness
    sr = int(model.sample_rate)
    audio, _ = loudness.normalize(audio, sr)
    Path(job["output"]).parent.mkdir(parents=True, exist_ok=True)
    sf.write(job["output"], audio, sr)
    peak = round(mx.get_peak_memory() / 1e9, 2)
    mx.clear_cache()
    return {"output": job["output"], "duration": round(len(audio) / sr, 2), "sample_rate": sr,
            "load_seconds": round(load_s, 2), "generate_seconds": round(gen_s, 2), "peak_memory_gb": peak}


def _serve(conn, job, go, cancel) -> None:
    def send(event):
        try:
            conn.send(event)
        except (BrokenPipeError, OSError):
            raise _Cancelled()
    try:
        send(("done", run(job, send, go, cancel)))
    except _Cancelled:
        try:
            send(("cancelled",))
        except _Cancelled:
            pass
    except Exception as exc:                                # noqa: BLE001 - reported to the parent
        try:
            send(("error", "dialogue:failed", f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}"[-1500:]))
        except _Cancelled:
            pass
    finally:
        conn.close()
