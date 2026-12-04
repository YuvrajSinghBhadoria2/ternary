# ternary — from-scratch 1.58-bit BitNet inference on a laptop with no GPU

## Post copy (first comment gets the repo link — keep first comment professional, not broetry)

**Hook:** I built a 1.58-bit LLM inference engine from scratch in C + AVX2 — no PyTorch, no ggml, no BLAS, no GPU. Ran a 2B BitNet model on an Intel laptop.

**Body (measured):**

> Model: microsoft/bitnet-b1.58-2B-4T (I2_S GGUF, 1,187,801,280 bytes → 0.521 GB packed ternary weights)
>
> Engine: from-scratch C decode — RMSNorm, RoPE, GQA, ReLU² FFN, I2_S ternary GEMV, F16 LM head
>
> Hardware: i7-9750H, 6C/12T, macOS, AVX2 + F16C, no GPU
>
> Result: **13.59 tok/s** greedy decode · **16.01 GB/s** effective · **~84% of 18–21 GB/s DRAM wall
>
> No PyTorch. No ggml. No BLAS. No GPU. Just C, AVX2, and 2-bit weights.

**Carousel:**
1. **Slide 1 — `assets/ternary-demo.png`:** terminal output of `ternary/demo.py` ("The capital of France is" → "Paris. Paris...").
2. **Slide 2 — `assets/research-comparison.png`:** research-paper-style measured comparison (from-scratch BitNet ternary decode 13.59 tok/s vs memory-wall ceiling; I2S-only vs total read vs DRAM ceiling) — generated with measured values only.

**Honesty footer:** cross-implementation parity certified vs independent NumPy I2_S decoder; bitnet.cpp parity not yet run.

## First comment (repo link)

`github.com/YuvrajSinghBhadoria2/ternary`

## Fact-check / claims

- Decode 13.59 tok/s, 32 greedy tokens, OMP=6, AVX2+F16C, i7-9750H, model I2_S BitNet b1.58 2B.
- I2S-only effective 7.08 GB/s; total incl. F16 LM head 16.01 GB/s.
- DRAM ceiling ~18–21 GB/s (laptop).
- Parity: independent NumPy decoder agrees on greedy tokens (8/8 in one fixed case); 72/72 engine regression.
- No inflated claims: bitnet.cpp external parity not certified.

## Viral checklist remaining
- [ ] Post on LinkedIn with the above copy.
- [ ] Add `ternary-demo.png` + `roofline.png` to repo.
- [ ] Tag/release notes finalized (done).
- [ ] Demo GIF (optional).
