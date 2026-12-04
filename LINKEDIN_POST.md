# ternary — from-scratch 1.58-bit BitNet inference on a laptop with no GPU

## Final LinkedIn post copy (ready to paste)

**Hook:**
I built a 1.58-bit LLM inference engine from scratch in C + AVX2 — no PyTorch, no ggml, no BLAS, no GPU — and ran a 2B BitNet model on an Intel laptop.

**Body:**

The constraint: no GPU. Just an i7-9750H laptop (6C/12T, macOS, AVX2 + F16C).

The gap: LLMs are supposed to run on GPUs. This one ran on a CPU.

So I wrote the entire inference engine myself, in C:
- RMSNorm, RoPE, GQA, ReLU² FFN
- Ternary GEMV (int8 dot products over b1.58 weights: −1 / 0 / +1)
- F16 LM head
- AVX2 intrinsics + OpenMP

No ML framework. No kernel library. No GPU. Just C, AVX2, and 2-bit weights.

The measured result (local machine, greedy decode, 32 tokens, OMP=6):

> **13.59 tok/s** decode · **16.01 GB/s** effective · **~84%** of the ~18–21 GB/s DRAM wall ceiling

Full model packed (I2_S): 0.52 GB. Total read per token incl. F16 LM head: 1.18 GB.

**Carousel:**
1. **Slide 1 — `assets/ternary-demo.png`:** terminal output of `ternary/demo.py` ("The capital of France is" → "Paris. Paris…").
2. **Slide 2 — `assets/research-comparison.png`:** research-style measured comparison — from-scratch BitNet ternary decode vs memory-wall ceiling; I2S-only vs total read vs DRAM ceiling.

**Honesty footer:** parity certified vs independent NumPy I2_S decoder (kernel corr 1.000000; greedy token parity); no inflated claims.

**CTA:** `github.com/YuvrajSinghBhadoria2/ternary` · Release `v0.1.0`

## First comment (professional, repo link — not broetry)

> Repo: `github.com/YuvrajSinghBhadoria2/ternary`
>
> From-scratch 1.58-bit BitNet inference engine in C + AVX2 — no PyTorch/ggml/BLAS/GPU. Ships the engine plus an independent NumPy I2_S parity check.
>
> Release: `v0.1.0`

## Hashtags

`#LLM #MachineLearning #DeepLearning #C #AVX2 #BitNet #OpenSource #CPULearning #Inference #AI`

## Fact-check / claims

- Decode 13.59 tok/s, 32 greedy tokens, OMP=6, AVX2+F16C, i7-9750H, model I2_S BitNet b1.58 2B.
- I2S-only effective 7.08 GB/s; total incl. F16 LM head 16.01 GB/s.
- DRAM ceiling ~18–21 GB/s (laptop).
- Parity: independent NumPy decoder agrees on greedy tokens (8/8 in one fixed case); 72/72 engine regression.
- No inflated claims: bitnet.cpp external parity not certified.
