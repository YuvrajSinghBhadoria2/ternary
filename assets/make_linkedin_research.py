#!/usr/bin/env python3
"""Research-paper-style comparison figure for ternary (measured values only)."""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.0,
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
})

BLACK = "#222222"
GRAY = "#666666"
LIGHT = "#D0D0D0"
ACCENT = "#1f4e79"
ACCENT2 = "#7a7a7a"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=300)
fig.subplots_adjust(left=0.08, right=0.98, bottom=0.30, top=0.88, wspace=0.42)

MEASURED_TPS = 13.59          # from-scratch BitNet ternary, i7-9750H, OMP=6
TOTAL_GBPS = 16.01             # measured effective BW incl. F16 LM head
I2S_GBPS = 7.08                # I2S weights only, measured
CEIL_GBPS = 19.5               # measured DRAM ceiling midpoint (18-21 GB/s)
CEIL_TPS = CEIL_GBPS / 1.178  # memory-wall ceiling in tok/s (16.6)

# (a) Decode throughput: from-scratch ternary vs memory-wall ceiling
ax1.bar([0], [MEASURED_TPS], width=0.40, color=ACCENT, edgecolor=BLACK, linewidth=0.4, zorder=3)
ax1.axvline(CEIL_TPS, color=GRAY, linestyle="--", linewidth=0.6, zorder=1)
ax1.set_xticks([0])
ax1.set_xticklabels(["from-scratch\nBitNet ternary"])
ax1.set_xlim(0, 20)
ax1.set_ylabel("Decode throughput (tok/s)")
ax1.set_ylim(0, 20)
ax1.set_yticks([0, 5, 10, 15, 20])
ax1.grid(axis="y", color=LIGHT, linewidth=0.4, zorder=0)
ax1.set_axisbelow(True)
ax1.text(0, MEASURED_TPS + 0.3, f"{MEASURED_TPS:.2f}", ha="center", va="bottom", fontsize=8)
ax1.text(CEIL_TPS, CEIL_TPS + 0.3, f"~{CEIL_TPS:.2f}", ha="center", va="bottom", fontsize=8, color=GRAY)
ax1.set_title("(a) Decode throughput vs memory wall", loc="left", pad=4)

# (b) Effective bandwidth: I2S-only vs total vs ceiling
y = np.arange(3)
bw = [I2S_GBPS, TOTAL_GBPS, CEIL_GBPS]
names = ["I2S weights only", "Total read (incl. F16 LM)", "DRAM ceiling"]
colors = [ACCENT2, ACCENT, "#bbbbbb"]
ax2.barh(y, bw, height=0.55, color=colors, edgecolor=BLACK, linewidth=0.4, zorder=3)
ax2.set_yticks(y)
ax2.set_yticklabels(names)
ax2.set_xlabel("Effective bandwidth (GB/s)")
ax2.set_xlim(0, 24)
ax2.set_xticks([0, 5, 10, 15, 20])
ax2.grid(axis="x", color=LIGHT, linewidth=0.4, zorder=0)
ax2.set_axisbelow(True)
ax2.text(16.31 + 0.3, 1, f"{TOTAL_GBPS:.2f}", va="center", fontsize=8)
ax2.text(7.38 + 0.3, 0, f"{I2S_GBPS:.2f}", va="center", fontsize=8)
ax2.text(19.5 + 0.3, 2, "18-21", va="center", fontsize=8)
ax2.axvline(19.5, color=GRAY, linestyle="--", linewidth=0.6, zorder=1)
ax2.set_title("(b) Memory bandwidth utilization", loc="left", pad=4)

out = "/Users/apple/open-discovery/ternary/assets/research-comparison.png"
fig.savefig(out, dpi=300, facecolor="white")
fig.savefig(out.replace(".png", ".pdf"), facecolor="white")
print(out)
