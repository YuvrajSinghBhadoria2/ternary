#!/usr/bin/env python3
"""Independent NumPy reference for BitNet b1.58 2B I2_S.

Decodes the packed I2_S weights with a separate vectorized NumPy path (not the
AVX2 C kernel) and runs the same forward math, so greedy token IDs can be
compared against the C+AVX2 engine as a cross-implementation parity check.
"""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from gguf import GGUF, F32, F16, I2_S

class RefLinear:
    __slots__ = ("u8", "rows", "cols", "scale")
    def __init__(self, raw: bytes, shape):
        self.cols, self.rows = int(shape[0]), int(shape[1])
        n = self.rows * self.cols
        self.u8 = np.frombuffer(raw[:n//4], dtype=np.uint8)
        self.scale = float(np.frombuffer(raw[n//4:], dtype=np.float32, count=1)[0])

    def matvec(self, x_f32):
        amax = float(np.max(np.abs(x_f32)))
        if amax < 1e-6:
            return np.zeros(self.rows, dtype=np.float32)
        inv = 127.0 / amax
        xq = np.trunc(x_f32 * inv + np.where(x_f32 >= 0, 0.5, -0.5))
        xi = np.clip(xq, -127, 127).astype(np.int16)
        nb = self.cols // 128
        b = self.u8.reshape(self.rows, nb, 32)
        xr = xi.reshape(nb, 128).astype(np.float32)
        out = np.zeros(self.rows, dtype=np.float32)
        for p, shift in enumerate((6, 4, 2, 0)):
            signed = ((b >> shift) & 3).astype(np.float32) - 1.0  # (rows, nb, 32)
            xs = xr[:, p*32:(p+1)*32]                            # (nb, 32)
            out += signed.reshape(self.rows, nb*32) @ xs.reshape(nb*32)
        return out * self.scale * (amax / 127.0)

def rms(x, w, eps):
    return (w * (x / np.sqrt(np.mean(x*x) + eps))).astype(np.float32)

def rope(x, cos, sin, pos, n_heads, hd):
    c, s = cos[pos], sin[pos]
    x = x.reshape(n_heads, hd)
    h = hd // 2
    o = np.empty_like(x)
    o[:, :h] = x[:, :h]*c - x[:, h:]*s
    o[:, h:] = x[:, h:]*c + x[:, :h]*s
    return o.reshape(-1)

class RefModel:
    def __init__(self, path):
        self.g = GGUF(path)
        kv = self.g.kv
        self.dim = int(kv["bitnet-b1.58.embedding_length"])
        self.n_layers = int(kv["bitnet-b1.58.block_count"])
        self.n_heads = int(kv["bitnet-b1.58.attention.head_count"])
        self.n_kv = int(kv["bitnet-b1.58.attention.head_count_kv"])
        self.ffn = int(kv["bitnet-b1.58.feed_forward_length"])
        self.hd = int(kv["bitnet-b1.58.rope.dimension_count"])
        self.base = float(kv["bitnet-b1.58.rope.freq_base"])
        self.eps = float(kv["bitnet-b1.58.attention.layer_norm_rms_epsilon"])
        self.vocab = int(kv["bitnet-b1.58.vocab_size"])
        self.eos = int(kv.get("tokenizer.ggml.eos_token_id", 128001))
        self._load()

    def _f32(self, name):
        t = self.g.tensors[name]; raw = bytes(self.g.tensor_bytes(name))
        return np.frombuffer(raw, dtype=np.float32).copy()

    def _lin(self, name):
        t = self.g.tensors[name]; raw = bytes(self.g.tensor_bytes(name))
        return RefLinear(raw, t.shape)

    def _load(self):
        raw = bytes(self.g.tensor_bytes("token_embd.weight"))
        self.emb = np.frombuffer(raw, dtype=np.float16).reshape(self.vocab, self.dim).copy()
        self.onorm = self._f32("output_norm.weight")
        self.L = []
        for i in range(self.n_layers):
            p = f"blk.{i}."
            self.L.append({
                "an": self._f32(p+"attn_norm.weight"),
                "asn": self._f32(p+"attn_sub_norm.weight"),
                "fn": self._f32(p+"ffn_norm.weight"),
                "fsn": self._f32(p+"ffn_sub_norm.weight"),
                "wq": self._lin(p+"attn_q.weight"),
                "wk": self._lin(p+"attn_k.weight"),
                "wv": self._lin(p+"attn_v.weight"),
                "wo": self._lin(p+"attn_output.weight"),
                "wg": self._lin(p+"ffn_gate.weight"),
                "wu": self._lin(p+"ffn_up.weight"),
                "wd": self._lin(p+"ffn_down.weight"),
            })
        inv = 1.0 / (self.base ** (np.arange(0, self.hd, 2, dtype=np.float32) / self.hd))
        pos = np.arange(4096, dtype=np.float32)
        f = np.outer(pos, inv)
        self.cos = np.cos(f).astype(np.float32)
        self.sin = np.sin(f).astype(np.float32)
        kv_dim = self.n_kv * self.hd
        self.ck = [np.zeros((4096, kv_dim), np.float32) for _ in range(self.n_layers)]
        self.cv = [np.zeros((4096, kv_dim), np.float32) for _ in range(self.n_layers)]

    def forward(self, tok, pos):
        x = self.emb[tok].astype(np.float32)
        hd, nh, nkv = self.hd, self.n_heads, self.n_kv
        group = nh // nkv
        scale = 1.0 / math.sqrt(hd)
        for i, L in enumerate(self.L):
            xn = rms(x, L["an"], self.eps)
            q = rope(L["wq"].matvec(xn), self.cos, self.sin, pos, nh, hd)
            k = rope(L["wk"].matvec(xn), self.cos, self.sin, pos, nkv, hd)
            v = L["wv"].matvec(xn)
            self.ck[i][pos] = k
            self.cv[i][pos] = v
            kh = self.ck[i][:pos+1].reshape(pos+1, nkv, hd)
            vh = self.cv[i][:pos+1].reshape(pos+1, nkv, hd)
            kh = np.repeat(kh, group, axis=1)
            vh = np.repeat(vh, group, axis=1)
            qh = q.reshape(nh, hd)
            sc = np.einsum("phd,hd->ph", kh, qh) * scale
            sc = sc - sc.max(axis=0, keepdims=True)
            w = np.exp(sc); w /= w.sum(axis=0, keepdims=True)
            a = np.einsum("ph,phd->hd", w, vh).reshape(-1)
            a = rms(a, L["asn"], self.eps)
            x = x + L["wo"].matvec(a)
            xn = rms(x, L["fn"], self.eps)
            h = L["wg"].matvec(xn)
            u = L["wu"].matvec(xn)
            h = np.square(np.maximum(h, 0)) * u
            h = rms(h, L["fsn"], self.eps)
            x = x + L["wd"].matvec(h)
        x = rms(x, self.onorm, self.eps)
        logits = np.empty(self.vocab, np.float32)
        step = 8192
        for s in range(0, self.vocab, step):
            logits[s:s+step] = self.emb[s:s+step].astype(np.float32) @ x
        return logits

    def greedy(self, ids, n):
        logits = None
        for p, t in enumerate(ids):
            logits = self.forward(int(t), p)
        out = []
        pos = len(ids)
        for _ in range(n):
            t = int(np.argmax(logits))
            if t == self.eos: break
            out.append(t)
            logits = self.forward(t, pos); pos += 1
        return out

if __name__ == "__main__":
    m = RefModel(sys.argv[1] if len(sys.argv) > 1 else "ternary/models/bitnet-b1.58-2B-4T-i2_s.gguf")
    ids = [128000, 791, 6864, 315, 9822, 374]  # "The capital of France is" via Llama-3 tok
    print("ref tokens:", m.greedy(ids, 8), flush=True)
