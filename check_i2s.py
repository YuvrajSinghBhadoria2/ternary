#!/usr/bin/env python3
"""Correctness check for I2_S GEMV: Python ref vs C AVX2 kernel vs GGUF tensor."""
from __future__ import annotations
import ctypes, os, struct, subprocess, sys, tempfile
import numpy as np

ROOT = os.path.dirname(__file__)
LIB = os.path.join(ROOT, "kernels", "libi2s.so")


def build():
    src = os.path.join(ROOT, "kernels", "i2s_gemv.c")
    cmd = ["clang", "-O3", "-mavx2", "-mfma", "-fPIC", "-shared",
           "-fopenmp=libomp", "-I/usr/local/include", "-L/usr/local/lib",
           "-o", LIB, src]
    # try without openmp if it fails
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        cmd = ["clang", "-O3", "-mavx2", "-mfma", "-fPIC", "-shared", "-o", LIB, src]
        r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr); sys.exit(1)
    print("built", LIB)


def load_lib():
    lib = ctypes.CDLL(LIB)
    lib.i2s_dot_ref.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.i2s_dot_ref.restype = ctypes.c_float
    lib.i2s_dot_avx2.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.i2s_dot_avx2.restype = ctypes.c_float
    lib.i2s_gemv_avx2.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.i2s_gemv_avx2.restype = None
    return lib


def pack_i2s(weights: np.ndarray) -> bytes:
    """Pack int8 {-1,0,1} weights [rows,cols] into GGUF I2_S 128/32 layout."""
    rows, cols = weights.shape
    assert cols % 128 == 0
    n = rows * cols
    out = bytearray(n // 4 + 32)
    # per row, per 128-block, per gp byte
    for r in range(rows):
        row = weights[r]
        row_off = r * (cols // 4)
        for b in range(cols // 128):
            base = b * 128
            for gp in range(32):
                c0 = int(row[base + gp + 0]) + 1
                c1 = int(row[base + gp + 32]) + 1
                c2 = int(row[base + gp + 64]) + 1
                c3 = int(row[base + gp + 96]) + 1
                out[row_off + b * 32 + gp] = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3
    # scale = 1.0 for test
    struct.pack_into("<f", out, n // 4, 1.0)
    return bytes(out)


def ref_dot(w_row: np.ndarray, x: np.ndarray) -> float:
    return float(np.dot(w_row.astype(np.int32), x.astype(np.int32)))


def test_random(lib):
    rng = np.random.default_rng(0)
    for rows, cols in [(4, 128), (8, 256), (32, 2560)]:
        w = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(rows, cols))
        x = rng.integers(-127, 127, size=cols, dtype=np.int8)
        raw = pack_i2s(w)
        sum_x = int(x.astype(np.int32).sum())
        # dot ref vs avx2
        for r in range(rows):
            rowp = raw[r * (cols // 4):(r + 1) * (cols // 4)]
            got = lib.i2s_dot_avx2((ctypes.c_ubyte * len(rowp)).from_buffer_copy(rowp),
                                   x.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                                   cols, sum_x)
            want = ref_dot(w[r], x)
            if abs(got - want) > 1e-3:
                print(f"FAIL dot rows={rows} cols={cols} r={r} got={got} want={want}")
                return False
        # gemv
        out = np.zeros(rows, dtype=np.float32)
        lib.i2s_gemv_avx2(out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                          (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw),
                          x.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                          rows, cols, sum_x)
        want = (w.astype(np.int32) @ x.astype(np.int32)).astype(np.float32)
        if not np.allclose(out, want, atol=1e-3):
            print(f"FAIL gemv rows={rows} cols={cols}\n got={out[:8]}\n want={want[:8]}")
            return False
        print(f"ok random rows={rows} cols={cols}")
    return True


def test_real_tensor_slice(lib):
    # Use the bytes we fetched earlier from BitNet GGUF
    head = open("/tmp/i2s_head.bin", "rb").read()
    tail = open("/tmp/i2s_tail.bin", "rb").read()
    scale = struct.unpack_from("<f", tail, 0)[0]
    # Build a synthetic 1-row x 128-col tensor from first 32 bytes
    raw = head[:32] + struct.pack("<f", scale) + b"\x00" * 28
    # dequant with our Python reference logic
    b = np.frombuffer(raw, dtype=np.uint8, count=32).reshape(1, 32)
    codes = np.stack([(b >> 6) & 3, (b >> 4) & 3, (b >> 2) & 3, b & 3], axis=1).astype(np.int8)
    w = (codes - 1).reshape(1, 4, 32).reshape(1, 128).astype(np.int8)
    rng = np.random.default_rng(1)
    x = rng.integers(-127, 127, size=128, dtype=np.int8)
    sum_x = int(x.astype(np.int32).sum())
    got = lib.i2s_dot_avx2((ctypes.c_ubyte * 32).from_buffer_copy(raw[:32]),
                           x.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), 128, sum_x)
    want = float((w[0].astype(np.int32) * x.astype(np.int32)).sum())
    if abs(got - want) > 1e-3:
        print(f"FAIL real-slice got={got} want={want}")
        return False
    # also test with scale through gemv
    out = np.zeros(1, dtype=np.float32)
    lib.i2s_gemv_avx2(out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                      (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw),
                      x.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                      1, 128, sum_x)
    want_s = want * scale
    if abs(out[0] - want_s) > 1e-2:
        print(f"FAIL real-slice scaled got={out[0]} want={want_s}")
        return False
    print(f"ok real-slice scale={scale:.6f}")
    return True


if __name__ == "__main__":
    build()
    lib = load_lib()
    ok = test_random(lib) and test_real_tensor_slice(lib)
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)
