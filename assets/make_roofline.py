import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Measured on i7-9750H (6C), macOS, AVX2+F16C+OpenMP OMP=6
# Model: microsoft/bitnet-b1.58-2B-4T-gguf I2_S, 1,187,801,280 B
# bench.py --n 32
labels = ['I2S weights\nonly', 'Total read\n(I2S+F16 LM head)']
gb_per_tok = [0.521, 1.178]
bw = [7.08, 16.01]  # GB/s effective
ceiling_lo, ceiling_hi = 18.0, 21.0

fig, ax = plt.subplots(figsize=(8,4.8), dpi=180)
x = np.arange(len(labels))
bars = ax.bar(x, bw, width=0.45, color=['#4C78A8','#59A14F'], edgecolor='#222', linewidth=0.6, zorder=3)
ax.axhspan(ceiling_lo, ceiling_hi, color='#999999', alpha=0.18, zorder=1, label='Measured DRAM ceiling ~18–21 GB/s')
ax.axhline(19.5, color='#666666', ls='--', lw=1, zorder=2)
for i,(b,v,g) in enumerate(zip(bars,bw,gb_per_tok)):
    ax.text(b.get_x()+b.get_width()/2, v+0.25, f'{v:.2f} GB/s\n{g:.3f} GB/tok', ha='center', va='bottom', fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel('Effective bandwidth (GB/s)', fontsize=10)
ax.set_title('ternary: BitNet b1.58 2B decode on i7-9750H (no GPU, no ggml)', fontsize=11, weight='bold')
ax.set_ylim(0, 24)
ax.grid(axis='y', alpha=0.25, zorder=0)
ax.legend(frameon=False, fontsize=9, loc='upper left')
ax.text(0.99, 0.02, 'Measured: 13.59 tok/s decode, 32 greedy tokens, OMP=6. No PyTorch/BLAS/GPU.', 
        transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5, color='#444')
fig.tight_layout()
fig.savefig('ternary/assets/roofline.png', bbox_inches='tight')
fig.savefig('ternary/assets/roofline.pdf', bbox_inches='tight')
print('ok')
