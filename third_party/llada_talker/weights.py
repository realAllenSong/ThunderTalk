"""The published 8-bit weights and the layers that read them."""
import json

import mlx.core as mx
import mlx.nn as nn

QUANT = dict(bits=8, group_size=64, mode="affine")


class Weights:
    def __init__(self, directory):
        self.cfg = json.loads((directory / "config.json").read_text())
        self.w = mx.load(str(directory / "model.safetensors"))

    def linear(self, p, x, indices=None):
        w = self.w[p + ".weight"]
        if p + ".scales" in self.w:
            args = (x, w, self.w[p + ".scales"], self.w[p + ".biases"])
            if indices is not None:
                return mx.gather_qmm(*args, rhs_indices=indices, transpose=True, **QUANT)
            y = mx.quantized_matmul(*args, transpose=True, **QUANT)
        elif indices is not None:
            return mx.gather_mm(x, w.swapaxes(-1, -2), rhs_indices=indices)
        else:
            y = x @ w.T
        bias = self.w.get(p + ".bias")
        return y if bias is None else y + bias

    def embed(self, p, ids):
        if isinstance(ids, list):
            ids = mx.array(ids)
        w = self.w[p + ".weight"][ids]
        if p + ".scales" in self.w:
            w = mx.dequantize(w, self.w[p + ".scales"][ids], self.w[p + ".biases"][ids], **QUANT)
        return w

    def rms(self, p, x, eps=1e-6):
        return mx.fast.rms_norm(x, self.w[p + ".weight"], eps)

    def norm(self, p, x, eps=1e-5):
        return mx.fast.layer_norm(x, self.w[p + ".weight"], self.w[p + ".bias"], eps)

    def mlp(self, p, x, indices=None):
        g = self.linear(p + ".gate_proj", x, indices)
        u = self.linear(p + ".up_proj", x, indices)
        return self.linear(p + ".down_proj", nn.silu(g) * u, indices)
