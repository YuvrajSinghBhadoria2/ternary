# ternary — from-scratch 1.58-bit LLM inference in C + AVX2

No PyTorch. No ggml. No BLAS. No GPU. A readable, roofline-proven BitNet b1.58
engine: ternary weights `{-1, 0, +1}`, 1.58 bits/weight, AVX2 decode.

Status: **milestone 1 — I2_S dequant + reference correctness harness**.
