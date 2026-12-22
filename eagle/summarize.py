"""Table 1 cells from the outputs of run_table1.py, per pair and benchmark, pooled over all seeds and shards:
tokens/s = generated tokens / decoding time, the speedup over AR, tau = tokens / target forward passes, and the
throughput gain of DICE over Baseline.
usage: summarize.py [results dir]"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results")
PAIRS = json.load(open(os.path.join(HERE, "configs", "pairs.json")))
NAMES = {"ar": "AR", "baseline": "Baseline", "dice": "DICE"}

for bench, name in (("specbench", "Spec-Bench"), ("speedbench", "SPEED-Bench")):
    print(f"\n{name}")
    for pair in PAIRS:
        R = [json.loads(l) for f in sorted(glob.glob(os.path.join(D, bench, f"{pair}_seed*_s*.jsonl"))) for l in open(f)]
        tok = {k: sum(r[k]["n_tokens"] for r in R if k in r) for k in NAMES}
        wall = {k: sum(r[k]["wall"] for r in R if k in r) for k in NAMES}
        rounds = {k: sum(r[k]["n_rounds"] for r in R if k in r) for k in NAMES}
        tps = {k: tok[k] / wall[k] for k in NAMES if tok[k]}
        cells = []
        for k in tps:
            c = f"{NAMES[k]} {tps[k]:6.1f} tok/s"
            if k != "ar":
                c += (f"  {tps[k] / tps['ar']:.2f}x" if "ar" in tps else "") + f"  tau {tok[k] / rounds[k]:.2f}"
            cells.append(c)
        if "baseline" in tps and "dice" in tps:
            cells.append(f"gain {100 * (tps['dice'] / tps['baseline'] - 1):+.2f}%")
        if cells:
            print(f"{pair:13s} " + " | ".join(cells))
