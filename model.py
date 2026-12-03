"""BitNet b1.58 2B forward pass - from scratch, I2_S ternary weights."""
from __future__ import annotations
import ctypes, math, os, struct
import numpy as np
from gguf import GGUF, F32, F16, I2_S

ROOT = os.path.dirname(__file__)
LIB = os.path.join(ROOT, "kernels", "libi2s.so")

class CLayer(ctypes.Structure):
    _fields_=[('wq',ctypes.c_void_p),('wk',ctypes.c_void_p),('wv',ctypes.c_void_p),('wo',ctypes.c_void_p),
              ('ffn_gate',ctypes.c_void_p),('ffn_up',ctypes.c_void_p),('ffn_down',ctypes.c_void_p),
              ('attn_norm',ctypes.c_void_p),('attn_sub_norm',ctypes.c_void_p),
              ('ffn_norm',ctypes.c_void_p),('ffn_sub_norm',ctypes.c_void_p)]
class CBitNet(ctypes.Structure):
    _fields_=[('dim',ctypes.c_int),('n_layers',ctypes.c_int),('n_heads',ctypes.c_int),('n_kv_heads',ctypes.c_int),
              ('ffn_dim',ctypes.c_int),('head_dim',ctypes.c_int),('vocab',ctypes.c_int),
              ('eps',ctypes.c_float),
              ('tok_embd_f16',ctypes.c_void_p),('output_norm',ctypes.c_void_p),
              ('layers',ctypes.POINTER(CLayer)),
              ('cache_k',ctypes.c_void_p),('cache_v',ctypes.c_void_p),
              ('cos',ctypes.c_void_p),('sin',ctypes.c_void_p),
              ('max_seq',ctypes.c_int)]


class I2SLinear:
    __slots__ = ("raw", "rows", "cols", "scale", "w_scale")
    def __init__(self, raw: bytes, shape: tuple[int, ...]):
        # GGUF shape [ne0=cols, ne1=rows]
        self.cols, self.rows = shape[0], shape[1]
        self.raw = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
        self.w_scale = struct.unpack_from("<f", raw, self.rows * self.cols // 4)[0]

    def matvec(self, lib, x_f32: np.ndarray, out: np.ndarray, scratch: np.ndarray):
        lib.i2s_gemv_f32_avx2(out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                              self.raw,
                              x_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                              self.rows, self.cols,
                              scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)))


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
        os.environ.setdefault('OMP_NUM_THREADS', str(os.cpu_count() and min(6, os.cpu_count()) or 6))
        self.lib = ctypes.CDLL(LIB)
        self.lib.i2s_gemv_avx2.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int]
        self.lib.i2s_gemv_avx2.restype = None
        self.lib.i2s_gemv_f32_avx2.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
        self.lib.i2s_gemv_f32_avx2.restype = None
        self.lib.f16_gemv_f32_avx2.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int]
        self.lib.f16_gemv_f32_avx2.restype = None
        self.lib.bitnet_forward.argtypes = [ctypes.POINTER(CBitNet),ctypes.c_int,ctypes.c_int,
            ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,
            ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
        self.lib.bitnet_forward.restype = None
        self.lib.bitnet_generate_greedy.argtypes = [ctypes.POINTER(CBitNet),ctypes.POINTER(ctypes.c_int),ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),ctypes.c_int,ctypes.c_int,
            ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,
            ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
        self.lib.bitnet_generate_greedy.restype = ctypes.c_int
        self._load()
        self._setup_c()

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
        t = self.g.tensors['token_embd.weight']
        raw = bytes(self.g.tensor_bytes('token_embd.weight'))
        self.tok_embd_f16 = np.frombuffer(raw, dtype=np.float16).reshape(self.vocab, self.dim).copy()
        self._logits = np.zeros(self.vocab, dtype=np.float32)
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
        self._scratch = np.zeros(max(self.dim, self.ffn_dim), dtype=np.int8)

    def _setup_c(self):
        self._c_layers = (CLayer*self.n_layers)()
        self._keep = []  # prevent GC
        for i,L in enumerate(self.layers):
            cl=self._c_layers[i]
            for wn in ['wq','wk','wv','wo','ffn_gate','ffn_up','ffn_down']:
                setattr(cl,wn,ctypes.cast(L[wn].raw, ctypes.c_void_p))
            for name,attr in [('attn_norm','attn_norm'),('attn_sub_norm','attn_sub_norm'),('ffn_norm','ffn_norm'),('ffn_sub_norm','ffn_sub_norm')]:
                a = np.ascontiguousarray(L[name],dtype=np.float32)
                L['_c_'+name]=a
                setattr(cl,name,a.ctypes.data_as(ctypes.c_void_p))
        max_seq=4096
        kv_dim=self.n_kv_heads*self.head_dim
        self._ck = np.zeros((self.n_layers,max_seq,kv_dim),dtype=np.float32)
        self._cv = np.zeros((self.n_layers,max_seq,kv_dim),dtype=np.float32)
        self._cos_c = np.ascontiguousarray(self.cos,dtype=np.float32)
        self._sin_c = np.ascontiguousarray(self.sin,dtype=np.float32)
        self._out_norm_c = np.ascontiguousarray(self.output_norm,dtype=np.float32)
        self._c = CBitNet()
        self._c.dim=self.dim; self._c.n_layers=self.n_layers; self._c.n_heads=self.n_heads
        self._c.n_kv_heads=self.n_kv_heads; self._c.ffn_dim=self.ffn_dim; self._c.head_dim=self.head_dim
        self._c.vocab=self.vocab; self._c.eps=float(self.eps)
        self._c.tok_embd_f16=self.tok_embd_f16.ctypes.data_as(ctypes.c_void_p)
        self._c.output_norm=self._out_norm_c.ctypes.data_as(ctypes.c_void_p)
        self._c.layers=ctypes.cast(self._c_layers, ctypes.POINTER(CLayer))
        self._c.cache_k=self._ck.ctypes.data_as(ctypes.c_void_p)
        self._c.cache_v=self._cv.ctypes.data_as(ctypes.c_void_p)
        self._c.cos=self._cos_c.ctypes.data_as(ctypes.c_void_p)
        self._c.sin=self._sin_c.ctypes.data_as(ctypes.c_void_p)
        self._c.max_seq=max_seq
        # work buffers
        self._xn=np.zeros(self.dim,dtype=np.float32)
        self._tmp_attn=np.zeros(self.n_heads*self.head_dim,dtype=np.float32)

    def forward(self, tok: int, pos: int) -> np.ndarray:
        self.lib.bitnet_forward(ctypes.byref(self._c), tok, pos,
            self._attn_out.ctypes.data_as(ctypes.c_void_p),  # x / residual
            self._xn.ctypes.data_as(ctypes.c_void_p),
            self._q.ctypes.data_as(ctypes.c_void_p),
            self._k.ctypes.data_as(ctypes.c_void_p),
            self._v.ctypes.data_as(ctypes.c_void_p),
            self._tmp_attn.ctypes.data_as(ctypes.c_void_p),
            self._ffn_gate.ctypes.data_as(ctypes.c_void_p),
            self._ffn_up.ctypes.data_as(ctypes.c_void_p),
            self._ffn_down.ctypes.data_as(ctypes.c_void_p),
            self._logits.ctypes.data_as(ctypes.c_void_p),
            self._scratch.ctypes.data_as(ctypes.c_void_p))
        return self._logits

    def generate_greedy(self, prompt_ids, max_new, eos_id=None):
        if eos_id is None: eos_id = self.eos
        prompt = np.ascontiguousarray(prompt_ids, dtype=np.int32)
        out = np.zeros(max_new, dtype=np.int32)
        n = self.lib.bitnet_generate_greedy(ctypes.byref(self._c),
            prompt.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(prompt),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), max_new, int(eos_id),
            self._attn_out.ctypes.data_as(ctypes.c_void_p),
            self._xn.ctypes.data_as(ctypes.c_void_p),
            self._q.ctypes.data_as(ctypes.c_void_p),
            self._k.ctypes.data_as(ctypes.c_void_p),
            self._v.ctypes.data_as(ctypes.c_void_p),
            self._tmp_attn.ctypes.data_as(ctypes.c_void_p),
            self._ffn_gate.ctypes.data_as(ctypes.c_void_p),
            self._ffn_up.ctypes.data_as(ctypes.c_void_p),
            self._ffn_down.ctypes.data_as(ctypes.c_void_p),
            self._logits.ctypes.data_as(ctypes.c_void_p),
            self._scratch.ctypes.data_as(ctypes.c_void_p))
        return out[:n].tolist()
