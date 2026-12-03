#!/usr/bin/env python3
import os, sys, time
os.environ.setdefault('OMP_NUM_THREADS','6')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from model import BitNetModel
from transformers import AutoTokenizer

MODEL = sys.argv[1] if len(sys.argv) > 1 else 'ternary/models/bitnet-b1.58-2B-4T-i2_s.gguf'
PROMPT = sys.argv[2] if len(sys.argv) > 2 else "The capital of France is"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 32

print("\n  \033[1mternary\033[0m — 1.58-bit BitNet inference, from scratch")
print("  C + AVX2 · no PyTorch · no ggml · no BLAS · no GPU\n")
tok = AutoTokenizer.from_pretrained('microsoft/BitNet-b1.58-2B-4T')
m = BitNetModel(MODEL)
ids = tok.encode(PROMPT, add_special_tokens=True)
# prefill
t0=time.time()
for pos,tid in enumerate(ids): m.forward(tid,pos)
prefill=time.time()-t0
# decode via C greedy (prompt already in cache? no - generate_greedy redoes prefill; use forward loop for decode)
logits=m._logits; pos=len(ids)
t1=time.time(); gen=[]
for _ in range(N):
    nxt=int(np.argmax(logits))
    if nxt==m.eos: break
    gen.append(nxt)
    logits=m.forward(nxt,pos); pos+=1
dec=time.time()-t1
text = tok.decode(gen)
print(f"  \033[36mprompt\033[0m  {PROMPT!r}")
print(f"  \033[36moutput\033[0m  {text!r}\n")
i2s=sum(t.shape[0]*t.shape[1]//4+32 for t in m.g.tensors.values() if t.dtype==36)
total=i2s + m.vocab*m.dim*2
tps=len(gen)/dec if dec>0 else 0
print(f"  \033[32m{tps:.2f} tok/s\033[0m decode  ·  {len(gen)} tok in {dec:.2f}s  ·  prefill {len(ids)} tok in {prefill:.2f}s")
print(f"  I2S {i2s/1e9:.3f} GB  total {total/1e9:.3f} GB/tok  {total/1e9*tps:.1f} GB/s effective")
print(f"  DRAM wall ~18-21 GB/s  →  \033[1m{total/1e9*tps/19.5*100:.0f}% of ceiling\033[0m\n")
