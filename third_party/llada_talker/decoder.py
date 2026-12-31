"""Streaming RVQ and 24 kHz waveform decoder. All decoder operations are FP32."""
import mlx.core as mx
import mlx.nn as nn


class Decoder:
    def __init__(self, model):
        self.model = model
        self.w = model.w
        self.state = {}
        self.frame = 0
        self.cfg = model.cfg["decoder_config"]
        self.tables = []
        for i in range(16):
            branch = "rest" if i else "first"
            p = f"speech_decoder.quantizer.rvq_{branch}.vq.layers.{max(i-1, 0)}._codebook."
            self.tables.append(self.w[p + "embedding_sum"] /
                               mx.maximum(self.w[p + "cluster_usage"][:, None], 1e-5))

    def conv(self, name, x, dilation=1):
        p = "speech_decoder." + name + ".conv"
        weight = self.w[p + ".weight"].swapaxes(1, 2)
        width = dilation * (weight.shape[1] - 1)
        if width:
            previous = self.state.get(p)
            if previous is None:
                previous = mx.zeros((width, x.shape[-1]))
            x = mx.concatenate([previous, x])
            self.state[p] = mx.contiguous(x[-width:])
        y = mx.conv1d(x[None], weight, dilation=dilation, groups=x.shape[-1] // weight.shape[-1])
        return y[0] + self.w[p + ".bias"]

    def up(self, name, x, stride):
        # Each input vector contributes one or two stride-wide blocks.
        p = "speech_decoder." + name + ".conv"
        w = self.w[p + ".weight"]
        channels, kernel = w.shape[1:]
        a = (x @ w.reshape(x.shape[-1], -1)).reshape(len(x), channels, kernel)
        y = a[:, :, :stride].transpose(0, 2, 1)
        if kernel == 2 * stride:
            tail = a[:, :, stride:].transpose(0, 2, 1)
            prev = self.state.get(p, mx.zeros_like(tail[:1]))
            y = y + mx.concatenate([prev, tail[:-1]])
            self.state[p] = tail[-1:]
        return y.reshape(-1, channels) + self.w[p + ".bias"]

    def snake(self, name, x):
        p = "speech_decoder." + name
        return x + mx.square(mx.sin(x * mx.exp(self.w[p + ".alpha"]))) / (mx.exp(self.w[p + ".beta"]) + 1e-9)

    def transformer(self, x):
        m = self.model
        root = "speech_decoder.pre_transformer."
        x = m.linear(root + "input_proj", x)
        window = self.cfg["sliding_window"]
        for i in range(self.cfg["num_hidden_layers"]):
            p = root + f"layers.{i}."
            a = p + "self_attn."
            h = m.rms(p + "input_layernorm", x, 1e-5)
            q, k, v = [m.linear(a + t + "_proj", h).reshape(-1, 16, 64).transpose(1, 0, 2)[None]
                       for t in "qkv"]
            q, k = [mx.fast.rope(t, 64, traditional=False, base=10000., scale=1., offset=self.frame)
                    for t in (q, k)]
            if p in self.state:
                k, v = [mx.concatenate([old, cur], axis=2)
                        for old, cur in zip(self.state[p], (k, v))]
            self.state[p] = k[:, :, -window:], v[:, :, -window:]
            delta = mx.arange(k.shape[2] - len(x), k.shape[2])[:, None] - mx.arange(k.shape[2])
            mask = (delta >= 0) & (delta < window)
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask)
            y = m.linear(a + "o_proj", y[0].transpose(1, 0, 2).reshape(len(x), -1))
            x = x + y * self.w[p + "self_attn_layer_scale.scale"]
            h = m.mlp(p + "mlp", m.rms(p + "post_attention_layernorm", x, 1e-5))
            x = x + h * self.w[p + "mlp_layer_scale.scale"]
        self.frame += len(x)
        return m.linear(root + "output_proj", m.rms(root + "norm", x, 1e-5))

    def __call__(self, codes):
        vectors = [table[codes[:, i]] for i, table in enumerate(self.tables)]
        def project(name, x):
            return x @ self.w[f"speech_decoder.quantizer.rvq_{name}.output_proj.weight"][:, :, 0].T

        x = project("first", vectors[0]) + project("rest", sum(vectors[1:]))
        x = self.transformer(self.conv("pre_conv", x))
        for i in range(2):
            x = self.up(f"upsample.{i}.0", x, 2)
            p = f"speech_decoder.upsample.{i}.1."
            h = self.conv(f"upsample.{i}.1.dwconv", x)
            h = self.model.norm(p + "norm", h, 1e-6)
            h = nn.gelu(self.model.linear(p + "pwconv1", h))
            x = x + self.w[p + "gamma"] * self.model.linear(p + "pwconv2", h)
        x = self.conv("decoder.0", x)
        for i, stride in enumerate(self.cfg["upsample_rates"], 1):
            p = f"decoder.{i}.block."
            x = self.up(p + "1", self.snake(p + "0", x), stride)
            for j, dilation in enumerate((1, 3, 9), 2):
                r = p + str(j) + "."
                h = self.conv(r + "conv1", self.snake(r + "act1", x), dilation)
                x = x + self.conv(r + "conv2", self.snake(r + "act2", h))
        return mx.clip(self.conv("decoder.6", self.snake("decoder.5", x))[:, 0], -1, 1)
