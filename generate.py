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
    t0=time.time()
    gen = m.generate_greedy(ids, args.n, m.eos)
    dt=time.time()-t0
    print(tok.decode(gen))
    print(f'{len(gen)} tokens in {dt:.2f}s = {len(gen)/dt:.2f} tok/s (incl prefill {len(ids)} tok)')

if __name__=='__main__': main()
