"""Minimal GGUF reader for BitNet I2_S models (ternary.c)."""
from __future__ import annotations
import struct, mmap, os
from dataclasses import dataclass
import numpy as np

GGUF_MAGIC = b"GGUF"
# ggml type ids (bitnet fork)
F32, F16, I2_S = 0, 1, 36
TYPE_NAMES = {F32: "F32", F16: "F16", I2_S: "I2_S"}

SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
FMT = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}


def _read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def _skip_val(f, t):
    if t == 8:
        n = struct.unpack("<Q", f.read(8))[0]; f.seek(n, 1)
    elif t == 9:
        at = struct.unpack("<I", f.read(4))[0]; n = struct.unpack("<Q", f.read(8))[0]
        if at == 8:
            for _ in range(n):
                ln = struct.unpack("<Q", f.read(8))[0]; f.seek(ln, 1)
        else:
            f.seek(SZ[at] * n, 1)
    else:
        f.seek(SZ[t], 1)


def _read_val(f, t):
    if t == 8: return _read_str(f)
    if t == 9:
        at = struct.unpack("<I", f.read(4))[0]; n = struct.unpack("<Q", f.read(8))[0]
        if at == 8:
            return [(_read_str(f)) for _ in range(n)]
        return [_read_val(f, at) for _ in range(n)]
    return struct.unpack("<" + FMT[t], f.read(SZ[t]))[0]


@dataclass
class TensorInfo:
    name: str
    shape: tuple[int, ...]  # ne0, ne1, ...
    dtype: int
    offset: int  # relative to data section


class GGUF:
    def __init__(self, path: str):
        self.path = path
        self.f = open(path, "rb")
        magic = self.f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"not GGUF: {magic!r}")
        self.version = struct.unpack("<I", self.f.read(4))[0]
        self.n_tensors = struct.unpack("<Q", self.f.read(8))[0]
        self.n_kv = struct.unpack("<Q", self.f.read(8))[0]
        self.kv: dict[str, object] = {}
        self.tensors: dict[str, TensorInfo] = {}
        self._read_kv()
        self._read_tensors()
        align = int(self.kv.get("general.alignment", 32))
        pos = self.f.tell()
        self.data_start = (pos + align - 1) // align * align
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def _read_kv(self):
        skip_big = {"tokenizer.ggml.tokens", "tokenizer.ggml.merges",
                    "tokenizer.ggml.token_type", "tokenizer.ggml.scores"}
        for _ in range(self.n_kv):
            k = _read_str(self.f)
            t = struct.unpack("<I", self.f.read(4))[0]
            if k in skip_big:
                _skip_val(self.f, t)
            else:
                self.kv[k] = _read_val(self.f, t)

    def _read_tensors(self):
        for _ in range(self.n_tensors):
            name = _read_str(self.f)
            nd = struct.unpack("<I", self.f.read(4))[0]
            dims = tuple(struct.unpack("<Q", self.f.read(8))[0] for _ in range(nd))
            dtype = struct.unpack("<I", self.f.read(4))[0]
            off = struct.unpack("<Q", self.f.read(8))[0]
            self.tensors[name] = TensorInfo(name, dims, dtype, off)

    def tensor_bytes(self, name: str) -> memoryview:
        t = self.tensors[name]
        nbytes = tensor_nbytes(t)
        start = self.data_start + t.offset
        return memoryview(self.mm)[start:start + nbytes]

    def close(self):
        self.mm.close(); self.f.close()


def tensor_nbytes(t: TensorInfo) -> int:
    n = 1
    for d in t.shape: n *= d
    if t.dtype == F32: return n * 4
    if t.dtype == F16: return n * 2
    if t.dtype == I2_S: return n // 4 + 32
    raise ValueError(f"unsupported dtype {t.dtype} for {t.name}")


def dequant_i2_s(raw: bytes | memoryview, shape: tuple[int, ...]) -> tuple[np.ndarray, float]:
    """Dequant I2_S GGUF tensor to float32.

    Layout (GGUF, 128-weight / 32-byte blocks):
      - for each block of 128 values, 32 bytes
      - byte gp (0..31) holds weights at gp+0, gp+32, gp+64, gp+96
        in bits [7:6],[5:4],[3:2],[1:0]
      - code 0,1,2 -> -1,0,+1; actual = (code-1) * scale
      - scale is f32 at offset n/4
    """
    n = 1
    for d in shape: n *= d
    assert n % 128 == 0
    b = np.frombuffer(raw, dtype=np.uint8, count=n // 4).reshape(-1, 32)
    scale = np.frombuffer(raw, dtype=np.float32, count=1, offset=n // 4)[0]
    # extract 4 bit planes -> (nblocks, 4, 32)
    codes = np.stack([(b >> 6) & 3, (b >> 4) & 3, (b >> 2) & 3, b & 3], axis=1).astype(np.int8)
    # layout: byte gp -> [gp+0, gp+32, gp+64, gp+96] in bits [7:6,5:4,3:2,1:0]
    # linear order within 128-block: plane-major, then gp
    vals = (codes - 1).reshape(-1, 4, 32).reshape(-1).astype(np.float32)
    return vals[:n] * float(scale), float(scale)
