"""BitNet b1.58 2B forward pass - from scratch, I2_S ternary weights."""
from __future__ import annotations
import ctypes, math, os, struct
import numpy as np
from gguf import GGUF, F32, F16, I2_S

ROOT = os.path.dirname(__file__)
LIB = os.path.join(ROOT, "kernels", "libi2s.so")


class I2SLinear:
    __slots__ = ("raw", "rows", "cols", "scale", "w_scale")
    def __init__(self, raw: bytes, shape: tuple[int, ...]):
        # GGUF shape [ne0=cols, ne1=rows]
        self.cols, self.rows = shape[0], shape[1]
        self.raw = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
        self.w_scale = struct.unpack_from("<f", raw, self.rows * self.cols // 4)[0]

    def matvec(self, lib, x_f32: np.ndarray, out: np.ndarray):
        # absmax int8 quantization of activations
        amax = float(np.max(np.abs(x_f32)))
        if amax < 1e-6:
            out.fill(0); return
        scale = 127.0 / amax
        x_i8 = np.clip(np.rint(x_f32 * scale), -127, 127).astype(np.int8)
        sum_x = int(x_i8.astype(np.int32).sum())
        lib.i2s_gemv_avx2(out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                          self.raw,
                          x_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                          self.rows, self.cols, sum_x)
        # out currently = dot(code-1, x_i8) * w_scale  (from kernel)
        # true = dot((code-1)*w_scale, x_f32_q * act_scale) = out_raw * w_scale * act_scale
        # kernel already multiplied by w_scale; we need to divide by act quant scale
        out *= (amax / 127.0)


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    x32 = x.astype(np.float32)
    var = np.mean(x32 * x32)
    return (w * (x32 * np.reciprocal(np.sqrt(var + eps)))).astype(np.float32)


def relu2(x: np.ndarray) -> np.ndarray:
    return np.square(np.maximum(x, 0)).astype(np.float32)


def build_rope(dim: int, max_seq: int, base: float):
    inv = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    t = np.arange(max_seq, dtype=np.float32)
    freqs = np.outer(t, inv)  # [seq, dim/2]
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, pos: int, n_heads: int, head_dim: int):
    # x: [n_heads, head_dim]
    c = cos[pos][:head_dim//2]
    s = sin[pos][:head_dim//2]
    x = x.reshape(n_heads, head_dim)
    x1 = x[..., :head_dim//2]
    x2 = x[..., head_dim//2:]
    out = np.empty_like(x)
    out[..., :head_dim//2] = x1 * c - x2 * s
    out[..., head_dim//2:] = x2 * c + x1 * s
    return out.reshape(-1)


class BitNetModel:
    def __init__(self, gguf_path: str):
        self.g = GGUF(gguf_path)
        kv = self.g.kv
        self.dim = int(kv['bitnet-b1.58.embedding_length'])
        self.n_layers = int(kv['bitnet-b1.58.block_count'])
        self.n_heads = int(kv['bitnet-b1.58.attention.head_count'])
        self.n_kv_heads = int(kv['bitnet-b1.58.attention.head_count_kv'])
        self.ffn_dim = int(kv['bitnet-b1.58.feed_forward_length'])
        self.head_dim = int(kv['bitnet-b1.58.rope.dimension_count'])
        self.rope_base = float(kv['bitnet-b1.58.rope.freq_base'])
        self.eps = float(kv['bitnet-b1.58.attention.layer_norm_rms_epsilon'])
        self.vocab = int(kv['bitnet-b1.58.vocab_size'])
        self.bos = int(kv.get('tokenizer.ggml.bos_token_id', 128000))
        self.eos = int(kv.get('tokenizer.ggml.eos_token_id', 128001))
        self.lib = ctypes.CDLL(LIB)
        self.lib.i2s_gemv_avx2.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int]
        self.lib.i2s_gemv_avx2.restype = None
        self._load()

    def _get_f32(self, name):
        t = self.g.tensors[name]
        raw = bytes(self.g.tensor_bytes(name))
        if t.dtype == F32:
            return np.frombuffer(raw, dtype=np.float32).copy()
        if t.dtype == F16:
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        raise ValueError(t.dtype)

    def _get_linear(self, name):
        t = self.g.tensors[name]
        raw = bytes(self.g.tensor_bytes(name))
        return I2SLinear(raw, t.shape)

    def _load(self):
        g = self.g
        self.tok_embd = self._get_f32('token_embd.weight').reshape(self.vocab, self.dim)
        self.output_norm = self._get_f32('output_norm.weight')
        self.layers = []
        for i in range(self.n_layers):
            p = f'blk.{i}.'
            L = {
                'attn_norm': self._get_f32(p+'attn_norm.weight'),
                'attn_sub_norm': self._get_f32(p+'attn_sub_norm.weight'),
                'ffn_norm': self._get_f32(p+'ffn_norm.weight'),
                'ffn_sub_norm': self._get_f32(p+'ffn_sub_norm.weight'),
                'wq': self._get_linear(p+'attn_q.weight'),
                'wk': self._get_linear(p+'attn_k.weight'),
                'wv': self._get_linear(p+'attn_v.weight'),
                'wo': self._get_linear(p+'attn_output.weight'),
                'ffn_gate': self._get_linear(p+'ffn_gate.weight'),
                'ffn_up': self._get_linear(p+'ffn_up.weight'),
                'ffn_down': self._get_linear(p+'ffn_down.weight'),
            }
            self.layers.append(L)
        self.cos, self.sin = build_rope(self.head_dim, 4096, self.rope_base)
        self.cache_k = [np.zeros((4096, self.n_kv_heads * self.head_dim), dtype=np.float32) for _ in range(self.n_layers)]
        self.cache_v = [np.zeros((4096, self.n_kv_heads * self.head_dim), dtype=np.float32) for _ in range(self.n_layers)]
        # reusable buffers
        self._q = np.zeros(self.n_heads*self.head_dim, dtype=np.float32)
        self._k = np.zeros(self.n_kv_heads*self.head_dim, dtype=np.float32)
        self._v = np.zeros(self.n_kv_heads*self.head_dim, dtype=np.float32)
        self._attn_out = np.zeros(self.dim, dtype=np.float32)
        self._ffn_gate = np.zeros(self.ffn_dim, dtype=np.float32)
        self._ffn_up = np.zeros(self.ffn_dim, dtype=np.float32)
        self._ffn_down = np.zeros(self.dim, dtype=np.float32)

    def forward(self, tok: int, pos: int) -> np.ndarray:
        x = self.tok_embd[tok].astype(np.float32).copy()
        hd = self.head_dim
        q, k, v = self._q, self._k, self._v
        attn_out, ffn_gate, ffn_up, ffn_down = self._attn_out, self._ffn_gate, self._ffn_up, self._ffn_down
        group = self.n_heads // self.n_kv_heads
        scale = 1.0 / math.sqrt(hd)
        for i, L in enumerate(self.layers):
            xn = rms_norm(x, L['attn_norm'], self.eps)
            L['wq'].matvec(self.lib, xn, q)
            L['wk'].matvec(self.lib, xn, k)
            L['wv'].matvec(self.lib, xn, v)
            qr = apply_rope(q, self.cos, self.sin, pos, self.n_heads, hd).reshape(self.n_heads, hd)
            kr = apply_rope(k, self.cos, self.sin, pos, self.n_kv_heads, hd)
            self.cache_k[i][pos] = kr
            self.cache_v[i][pos] = v
            kh = self.cache_k[i][:pos+1].reshape(pos+1, self.n_kv_heads, hd)
            vh = self.cache_v[i][:pos+1].reshape(pos+1, self.n_kv_heads, hd)
            # GQA: expand kv heads to q heads via repeat
            kh_e = np.repeat(kh, group, axis=1)  # [pos+1, n_heads, hd]
            vh_e = np.repeat(vh, group, axis=1)
            scores = np.einsum('phd,hd->ph', kh_e, qr) * scale  # [pos+1, n_heads]
            scores = scores - scores.max(axis=0, keepdims=True)
            wts = np.exp(scores); wts /= wts.sum(axis=0, keepdims=True)
            attn = np.einsum('ph,phd->hd', wts, vh_e).reshape(-1)
            attn = rms_norm(attn, L['attn_sub_norm'], self.eps)
            L['wo'].matvec(self.lib, attn, attn_out)
            x = x + attn_out
            xn = rms_norm(x, L['ffn_norm'], self.eps)
            L['ffn_gate'].matvec(self.lib, xn, ffn_gate)
            L['ffn_up'].matvec(self.lib, xn, ffn_up)
            h = relu2(ffn_gate) * ffn_up
            h = rms_norm(h, L['ffn_sub_norm'], self.eps)
            L['ffn_down'].matvec(self.lib, h, ffn_down)
            x = x + ffn_down
        x = rms_norm(x, self.output_norm, self.eps)
        return (self.tok_embd.astype(np.float32) @ x)
