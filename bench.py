#!/usr/bin/env python3
import argparse, sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import BitNetModel
from transformers import AutoTokenizer

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model', default='ternary/models/bitnet-b1.58-2B-4T-i2_s.gguf')
    ap.add_argument('--n', type=int, default=32)
    args=ap.parse_args()
    tok=AutoTokenizer.from_pretrained('microsoft/BitNet-b1.58-2B-4T')
    m=BitNetModel(args.model)
    ids=tok.encode("The capital of France is", add_special_tokens=True)
    logits=None
    for pos,tid in enumerate(ids): logits=m.forward(tid,pos)
    pos=len(ids)
    # warmup
    for _ in range(4):
        nxt=int(np.argmax(logits)); logits=m.forward(nxt,pos); pos+=1
    # measure
    t0=time.time(); N=args.n
    for _ in range(N):
        nxt=int(np.argmax(logits)); logits=m.forward(nxt,pos); pos+=1
    dt=time.time()-t0
    print(f'{N} tokens in {dt:.3f}s = {N/dt:.2f} tok/s')
    i2s_bytes=sum(t.shape[0]*t.shape[1]//4+32 for t in m.g.tensors.values() if t.dtype==36)
    f16_lm = m.vocab*m.dim*2
    total = i2s_bytes + f16_lm
    print(f'I2S {i2s_bytes/1e9:.3f} GB  I2S-only {i2s_bytes/1e9*N/dt:.2f} GB/s')
    print(f'total read/token ~{total/1e9:.3f} GB  total {total/1e9*N/dt:.2f} GB/s effective')

if __name__=='__main__': main()
