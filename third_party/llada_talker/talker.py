"""Single-utterance Talker with temporal MTP and streaming audio."""
from collections import deque
from dataclasses import dataclass, field
import re

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

from .decoder import Decoder
from .weights import Weights


def sample(logits, temperature, k, top_p=1.):
    x = logits.reshape(-1).astype(mx.float32)
    if temperature == 0:
        return mx.argmax(x).reshape(1)
    ids = mx.argpartition(-x, k - 1)[:k]
    scores = x[ids] / temperature
    if top_p < 1:
        order = mx.argsort(-scores)
        ids, scores = ids[order], scores[order]
        prob = mx.softmax(scores)
        scores = mx.where(mx.cumsum(prob) - prob > top_p, -mx.inf, scores)
    return ids[mx.random.categorical(scores)].reshape(1)


@dataclass
class Speech:
    ids: list[int] = field(default_factory=list)
    done: bool = False
    instruct: str = ""

    def append(self, ids):
        for token in ids:
            self.ids.append(token)
            if len(self.ids) == 4:
                self.ids.append(151671)


class Talker(Weights):
    def __init__(self, root):
        super().__init__(root / "talker")
        self.tokenizer = Tokenizer.from_file(str(root / "talker/tokenizer.json"))

    def text(self, ids):
        x = self.embed("talker.model.text_embedding", ids)
        x = nn.silu(self.linear("talker.text_projection.linear_fc1", x))
        return self.linear("talker.text_projection.linear_fc2", x)

    def codec(self, ids):
        return self.embed("talker.model.codec_embedding", ids)

    def attention(self, p, x, cache, mtp=False):
        if mtp:
            q, k, v, gate = mx.split(self.linear(p + "qkvg", x), [2048, 3072, 4096], axis=-1)
        else:
            q, k, v = [self.linear(p + t + "_proj", x) for t in "qkv"]
        offset = cache[p][0].shape[2] if p in cache else 0
        q, k, v = [a.reshape(len(x), -1, 128).transpose(1, 0, 2)[None] for a in (q, k, v)]
        q, k = [mx.fast.rope(self.rms(p + name, a), 128, traditional=mtp, base=1e6,
                             scale=1., offset=offset) for name, a in (("q_norm", q), ("k_norm", k))]
        if offset:
            k, v = [mx.concatenate([old, cur], 2) for old, cur in zip(cache[p], (k, v))]
        cache[p] = k, v
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5,
                                                mask="causal" if len(x) > 1 else None)
        y = y[0].transpose(1, 0, 2).reshape(len(x), -1)
        if mtp:
            return self.linear(p + "out", y * mx.sigmoid(gate))
        return self.linear(p + "o_proj", y)

    def backbone(self, x, cache):
        for i in range(self.cfg["talker_config"]["num_hidden_layers"]):
            p = f"talker.model.layers.{i}."
            x = x + self.attention(p + "self_attn.", self.rms(p + "input_layernorm", x), cache)
            x = x + self.mlp(p + "mlp", self.rms(p + "post_attention_layernorm", x))
        return self.rms("talker.model.norm", x)

    def mtp(self, hidden, cache, code=None, temperature=0.7):
        x = self.linear("mtp.hidden_projection", hidden)
        codes = [code]
        # All 15 residual embeddings feed the backbone in this checkpoint.
        # The detail input of the first shared layer is consequently zero.
        for kind, count in (("shared", 4), ("residual", 15)):
            for i in range(count):
                p = f"mtp.{kind}.{i}."
                e = mx.zeros_like(x) if code is None else self.embed(p + "embedding", codes[-1])
                h = mx.concatenate([self.rms(p + "e_norm", e), self.rms(p + "h_norm", x)], -1)
                x = x + self.linear(p + "merge", h)
                x = x + self.attention(p + "attn.", self.rms(p + "attn_norm", x), cache, mtp=True)
                h = self.rms(p + "ffn_norm", x)
                x = x + self.linear(p + "down", nn.silu(self.linear(p + "gate", h)) * self.linear(p + "up", h))
                if code is not None and kind == "residual":
                    logits = self.linear(f"mtp.heads.{i}", self.rms(p + "final_norm", x))
                    codes.append(sample(logits, temperature, 50))
        return codes

    def stream(self, text, language="auto", instruct="", seed=43, temperature=0.7, max_frames=600, quiet=38):
        text = text.strip().replace("#3", "，").replace("#4", "。")
        if not text or temperature < 0 or not 1 <= max_frames <= 8000:
            raise ValueError("Check input text, temperature and frame limit")
        if language == "auto":
            language = "zh" if re.search("[一-鿿]", text) else "en"
        role = "<|im_start|>assistant\n"
        raw = role + text + "<|im_end|>\n" + role
        speech = Speech()
        speech.append(self.tokenizer.encode(raw, add_special_tokens=False).ids[3:-5])
        speech.done = True
        yield from self.frames(speech, language, instruct, seed, temperature, max_frames, quiet)

    def frames(self, speech, language, instruct="", seed=43, temperature=0.7, max_frames=600, quiet=38):
        lang = {"zh": 2055, "en": 2050}[language]
        mx.random.seed(seed)
        cache = {}
        decoder = Decoder(self)
        bos, eos, pad = mx.split(self.text([151672, 151673, 151671]), 3)
        role = "<|im_start|>assistant\n"
        def encode(s):
            return self.tokenizer.encode(s, add_special_tokens=False).ids
        prefix = f"<|im_start|>user\n{instruct}<|im_end|>\n" if instruct else ""
        header = mx.concatenate([self.text(encode(prefix + role)),
                                 self.codec([2154, 2156, lang, 2157, 3011]) + pad,
                                 self.codec([2148]) + bos])
        self.mtp(self.backbone(header, cache), cache)
        consumed = 0
        sent_eos = False
        feedback = self.codec([2149])
        seen = deque(maxlen=128)
        silence = 0
        for i in range(max_frames):
            if consumed < len(speech.ids):
                t = self.text([speech.ids[consumed]])
                consumed += 1
            elif speech.done and not sent_eos:
                sent_eos = True
                t = eos
            else:
                t = pad
            h = self.backbone(feedback + t, cache)
            logits = self.linear("talker.codec_head", h)[0].astype(mx.float32)
            if seen:
                idx = mx.array(list(seen))
                vals = logits[idx]
                logits[idx] = mx.where(vals < 0, vals * 1.05, vals / 1.05)
            allowed = logits[:2048]
            if sent_eos and i >= 2:
                allowed = mx.concatenate([allowed, logits[2150:2151]])
            first = sample(allowed, temperature, 30, 0.9)
            value = first.item()
            if value == 2048:
                return
            seen.append(value)
            codes = self.mtp(h, cache, first, temperature)
            residual = sum(self.embed(f"feedback.embeddings.{j}", c) for j, c in enumerate(codes[1:]))
            feedback = self.codec(first) + residual
            wav = decoder(mx.stack(codes, axis=1))
            mx.eval(wav, feedback, cache, decoder.state)
            frame = np.array(wav)
            if not np.isfinite(frame).all():
                raise ArithmeticError("Nonfinite audio")
            yield frame
            silence = silence + 1 if sent_eos and np.mean(frame ** 2) < 9e-6 else 0
            if silence >= quiet:
                return
        raise RuntimeError("Speech frame limit reached. Shorten the text or increase max_frames.")
