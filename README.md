# ternary — from-scratch 1.58-bit LLM inference in C + AVX2

No PyTorch. No ggml. No BLAS. No GPU. A small, auditable BitNet b1.58
inference engine for I2_S GGUF weights: ternary `{-1, 0, +1}` weights packed
as 2 bits, AVX2 decode.

## What works

- GGUF v3 parser for BitNet I2_S (`type 36`), F16, F32.
- I2_S layout (confirmed on real model bytes): 128 weights / 32-byte block;
  byte `gp` holds `[gp, gp+32, gp+64, gp+96]` in bits `[7:6,5:4,3:2,1:0]`;
  code `0,1,2 -> -1,0,+1`; `f32` scale at `n/4`; 32B tail.
- AVX2 ternary GEMV (`maddubs` bit-planes, `sum(code*x)-sum(x)` correction).
- F16 LM head GEMV (F16C).
- BitNet b1.58 2B forward: RMSNorm, RoPE (θ=500k), GQA 20/5, ReLU² FFN
  (`relu2(gate)*up`, `ffn_sub_norm`, `down`), attn/ffn sub-norms, tied
  embeddings.
- Greedy decode produces coherent output.

## Model

`microsoft/bitnet-b1.58-2B-4T-gguf` (`ggml-model-i2_s.gguf`, 1,187,801,280 B).
Not included; download separately into `ternary/models/`.

## Quick check

```bash
clang -O3 -mavx2 -mfma -mf16c -fPIC -shared -Xpreprocessor -fopenmp -lomp -o kernels/libi2s.so kernels/i2s_gemv.c kernels/forward.c
/usr/local/bin/python3 check_i2s.py
/usr/local/bin/python3 generate.py --model models/bitnet-b1.58-2B-4T-i2_s.gguf --prompt "The capital of France is" --n 16
/usr/local/bin/python3 bench.py --model models/bitnet-b1.58-2B-4T-i2_s.gguf --n 32
```

## Measured (i7-9750H, 6C, macOS, AVX2+F16C)

| metric | value |
|---|---:|
| model | BitNet b1.58 2B I2_S |
| I2_S weight bytes | 0.521 GB |
| decode | 13.6 tok/s (32 tok, greedy, OMP=6) |
| effective I2S BW | ~7.1 GB/s |
| kernel check | corr 1.000000 on real tensors |

Honest note: LM head is F16 128256×2560 (~0.66 GB read/token). Total read/token
is well above I2S-only; effective total BW is higher than the I2S-only figure.
Total read/token incl. F16 LM head is ~1.18 GB; ~16.0 GB/s total effective (near 18-21 GB/s DRAM ceiling). No bitnet.cpp 32/32 parity run yet in this environment (disk constrained).

## Files

- `gguf.py` — GGUF parser + I2_S dequant
- `kernels/i2s_gemv.c` — AVX2 ternary GEMV, F16 LM head GEMV
- `kernels/forward.c` — C decode forward
- `model.py` — model loader + C forward binding
- `check_i2s.py` — correctness checks
- `generate.py` — greedy generation
- `bench.py` — decode benchmark
