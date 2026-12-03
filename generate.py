#!/usr/bin/env python3
import argparse, os, sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import BitNetModel
from transformers import AutoTokenizer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='ternary/models/bitnet-b1.58-2B-4T-i2_s.gguf')
    ap.add_argument('--prompt', default='Hello')
    ap.add_argument('--n', type=int, default=32)
    ap.add_argument('--chat', action='store_true')
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained('microsoft/BitNet-b1.58-2B-4T')
    print('loading...', flush=True)
    m = BitNetModel(args.model)
    prompt = args.prompt
    if args.chat:
        ids = tok.apply_chat_template([{"role":"user","content":prompt}], add_generation_prompt=True)
    else:
        ids = tok.encode(prompt, add_special_tokens=True)
    print(f'prompt: {prompt!r}  ({len(ids)} tokens)', flush=True)
    t0=time.time(); logits=None
    for pos,tid in enumerate(ids):
        logits=m.forward(tid,pos)
    prefill=time.time()-t0
    gen=[]; pos=len(ids); t1=time.time()
    for _ in range(args.n):
        nxt=int(np.argmax(logits))
        if nxt==m.eos: break
        gen.append(nxt)
        print(tok.decode([nxt]), end='', flush=True)
        logits=m.forward(nxt,pos); pos+=1
    dec=time.time()-t1
    print()
    print(f'prefill {len(ids)} tok in {prefill:.2f}s = {len(ids)/prefill:.2f} tok/s')
    if gen: print(f'decode {len(gen)} tok in {dec:.2f}s = {len(gen)/dec:.2f} tok/s')

if __name__=='__main__': main()
