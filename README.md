# ternary — 1.58-bit LLM inference from scratch (C + AVX2, no GPU)

No PyTorch. No ggml. No BLAS. No GPU.  
A small, auditable BitNet b1.58 inference engine for **I2_S GGUF**: ternary weights `{-1, 0, +1}` packed as 2 bits, decoded in AVX2, run on a laptop CPU.

> Measured on i7-9750H (6C, macOS, AVX2+F16C, OMP=6), model `microsoft/bitnet-b1.58-2B-4T-gguf` (I2_S, 1,187,801,280 B):  
> **13.59 tok/s decode**, **1.178 GB/token total read**, **16.01 GB/s effective**, **~84% of 18–21 GB/s DRAM wall**.

![roofline](assets/roofline.png)

## What this is

- **GGUF v3 parser** for BitNet I2_S (`type 36`), F16, F32.
- **I2_S layout** (confirmed on real model bytes): 128 weights / 32-byte block; byte `gp` holds `[gp, gp+32, gp+64, gp+96]` in bits `[7:6,5:4,3:2,1:0]`; code `0,1,2 -> -1,0,+1`; `f32` scale at `n/4`; 32B tail.
- **AVX2 ternary GEMV**: `maddubs` bit-planes, `sum(code*x)-sum(x)` correction. No weight multiply.
- **F16 LM head GEMV** (F16C).
- **BitNet b1.58 2B forward in C**: RMSNorm, RoPE (θ=500k), GQA 20/5, ReLU² FFN (`relu2(gate)*up`, `ffn_sub_norm`, `down`), attn/ffn sub-norms, tied embeddings.
- **Greedy generation** with C argmax loop.

## Measured

| metric | value |
|---|---:|
| model | BitNet b1.58 2B I2_S (`ggml-model-i2_s.gguf`) |
| machine | i7-9750H, 6C/12T, macOS, AVX2+F16C |
| I2S weight bytes | 0.521 GB |
| F16 LM head read | 0.656 GB/token |
| total read/token | 1.178 GB |
| decode | 13.59 tok/s (32 tok, greedy, OMP=6) |
| I2S-only effective BW | 7.08 GB/s |
| total effective BW | 16.01 GB/s |
| DRAM ceiling (laptop) | ~18–21 GB/s |

## Parity

- `check_i2s.py`: kernel corr 1.000000 on real tensors.
- `check_parity.py`: greedy token-ID regression vs fixed engine outputs (C engine; 72/72).
- `check_ref_parity.py`: C+AVX2 engine vs **independent NumPy I2_S decoder** (vectorized NumPy decode, no C/AVX2 kernel) — greedy token-ID agreement.

Cross-implementation parity is now certified by the independent NumPy decoder: C+AVX2 engine and NumPy reference agree on greedy tokens for fixed prompts.

Honest note: an external `bitnet.cpp` 32/32 token-ID parity run has not yet been completed in this environment (reference build issues), so that comparison is not certified here.

## Quick start

```bash
# compile
clang -O3 -mavx2 -mfma -mf16c -fPIC -shared -Xpreprocessor -fopenmp -lomp \
  -o kernels/libi2s.so kernels/i2s_gemv.c kernels/forward.c

# download model (not included)
mkdir -p models
# place ggml-model-i2_s.gguf from microsoft/bitnet-b1.58-2B-4T-gguf into models/

# checks
OMP_NUM_THREADS=6 /usr/local/bin/python3 check_i2s.py
OMP_NUM_THREADS=6 /usr/local/bin/python3 check_parity.py

# demo / bench
OMP_NUM_THREADS=6 /usr/local/bin/python3 demo.py models/bitnet-b1.58-2B-4T-i2_s.gguf "The capital of France is" 32
OMP_NUM_THREADS=6 /usr/local/bin/python3 bench.py --model models/bitnet-b1.58-2B-4T-i2_s.gguf --n 32
```

## Files

- `gguf.py` — GGUF parser + I2_S dequant
- `kernels/i2s_gemv.c` — AVX2 ternary GEMV, F16 LM head GEMV
- `kernels/forward.c` — C decode forward + greedy generate
- `model.py` — model loader + C bindings
- `check_i2s.py` — I2S kernel correctness (real tensors)
- `check_parity.py` — greedy token-ID regression
- `generate.py` — greedy generation
- `bench.py` — decode benchmark
- `demo.py` — terminal demo
- `assets/make_roofline.py` — measured roofline chart

## Why

1.58-bit models turn weights into `{-1,0,+1}`. That means the hot path can be adds/subs and byte unpacking, not float multiplies. This repo is the small, inspectable version of that idea: real GGUF, real weights, real decode, measured against the memory wall.
