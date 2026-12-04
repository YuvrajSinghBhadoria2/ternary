#!/usr/bin/env python3
"""Cross-implementation parity: C+AVX2 engine (C greedy) vs independent NumPy I2_S decoder.

The NumPy decoder reuses the packed I2_S weights but decodes codes with its own
vectorized NumPy path and runs the forward math independently. Greedy token IDs
must agree.
"""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from model import BitNetModel
from ref_numpy import RefModel
from transformers import AutoTokenizer

CASES = [
    # prompt ids for "The capital of France is" (Llama-3 tokenizer)
    ("The capital of France is", 8, [128000,791,6864,315,9822,374],
     [12366,13,12366,374,264,3363,430,374]),
]

def main():
    model = sys.argv[1] if len(sys.argv) > 1 else 'ternary/models/bitnet-b1.58-2B-4T-i2_s.gguf'
    m = BitNetModel(model)
    r = RefModel(model)
    ok = True
    for prompt, n, want_ids, want_gen in CASES:
        got_c = m.generate_greedy(want_ids, min(n, len(want_gen)), m.eos)
        got_r = r.greedy(want_ids, min(n, len(want_gen)))
        ok_c = got_c == want_gen
        ok_r = got_r == want_gen
        if not (ok_c and ok_r):
            ok = False
            print(f"FAIL {prompt!r}: C={got_c}\n      ref={got_r}\n      want={want_gen}")
        else:
            print(f"OK   {prompt!r}  ref {len(got_r)}/{len(want_gen)} tokens match")
    if ok:
        print("ALL OK - C+AVX2 engine and NumPy I2_S reference parity passed")
    return 0 if ok else 1

if __name__ == '__main__':
    raise SystemExit(main())
