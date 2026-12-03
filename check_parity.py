#!/usr/bin/env python3
"""Greedy token-ID regression check against known-good outputs from this engine.
Not a bitnet.cpp parity run; proves deterministic/correct decode for fixed prompts."""
import sys, os
os.environ.setdefault('OMP_NUM_THREADS','6')
sys.path.insert(0, os.path.dirname(__file__))
from model import BitNetModel
from transformers import AutoTokenizer

CASES = [
    {"prompt":"The capital of France is","n":32,"prompt_ids":[128000,791,6864,315,9822,374],"gen_ids":[12366,13,12366,374,264,3363,430,374,3967,369,1202,9257,3925,11,7829,11,323,18112,13,1102,374,1101,264,3682,4219,369,1989,11,11401,11,323,36105]},
    {"prompt":"Hello","n":16,"prompt_ids":[128000,9906],"gen_ids":[11,358,1097,264,502,1217,1618,323,358,1097,8173,304,6975,810,922,279]},
    {"prompt":"In machine learning, a neural network is","n":24,"prompt_ids":[128000,644,5780,6975,11,264,30828,4009,374],"gen_ids":[264,55580,1646,14948,555,279,6070,323,734,315,279,3823,8271,13,1102,17610,315,13931,315,83416,7954,11,477,34313]},
]

def main():
    model = sys.argv[1] if len(sys.argv)>1 else 'ternary/models/bitnet-b1.58-2B-4T-i2_s.gguf'
    tok = AutoTokenizer.from_pretrained('microsoft/BitNet-b1.58-2B-4T')
    m = BitNetModel(model)
    ok = True
    for c in CASES:
        ids = tok.encode(c['prompt'], add_special_tokens=True)
        assert ids == c['prompt_ids'], f"prompt ids changed: {ids}"
        gen = m.generate_greedy(ids, c['n'], m.eos)
        if gen != c['gen_ids']:
            ok = False
            print(f"FAIL {c['prompt']!r}")
            print(" got:", gen)
            print(" want:", c['gen_ids'])
            print(" got text:", tok.decode(gen))
        else:
            print(f"OK   {c['prompt']!r}  {c['n']}/{c['n']} tokens")
    if ok:
        print("ALL OK - greedy token-ID regression passed")
    return 0 if ok else 1

if __name__=='__main__':
    raise SystemExit(main())
