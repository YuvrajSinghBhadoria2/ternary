#!/usr/bin/env python3
"""Slide 1 terminal render for ternary LinkedIn carousel (measured output)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

lines = [
    ("dim",  "ternary — 1.58-bit BitNet inference, from scratch"),
    ("dim",  "C + AVX2  ·  no PyTorch  ·  no ggml  ·  no BLAS  ·  no GPU"),
    ("dim",  ""),
    ("dim",  "prompt   'The capital of France is'"),
    ("dim",  "output   ' Paris. Paris is a city that is known for its rich history, culture,'"),
    ("dim",  ""),
    ("acc",  "  13.90 tok/s decode  ·  16 tok in 1.15s  ·  prefill 6 tok in 0.45s"),
    ("acc",  "  I2S 0.521 GB  ·  total 1.178 GB/tok  16.4 GB/s effective"),
    ("acc",  "  DRAM wall ~18-21 GB/s  →  84% of ceiling"),
]
fig, ax = plt.subplots(figsize=(13, 7.2), dpi=200)
ax.set_facecolor("#0d1117")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
y = 0.93
for txt, color in lines:
    weight = "bold" if color == "acc" else "normal"
    size = 24 if color == "acc" else 20
    ax.text(0.045, y, txt, color="#c9d1d9" if color == "dim" else "#3fb950", fontsize=size,
            fontfamily="monospace", fontweight=weight, va="center")
    y -= 0.11
ax.axis("off")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
fig.savefig("/Users/apple/open-discovery/ternary/assets/ternary-demo.png", facecolor="#0d1117")
print("ok")
