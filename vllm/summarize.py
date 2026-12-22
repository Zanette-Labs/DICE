#!/usr/bin/env python3
"""Table 1 numbers from the run files: tokens/s, speedup over AR and tau, pooled over the runs of each cell.

tokens/s = output tokens / wall-clock seconds and tau = output tokens / verification rounds, each summed over the runs.
Usage: python summarize.py [results directory]
"""

import collections
import glob
import json
import os
import re
import sys

results = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ROWS = {"qwen3.8-27b": "Qwen3.8-27B / EAGLE-4", "nemotron-3.5-120b": "Nemotron-3.5-120B-A12B / EAGLE-4"}
BENCHES = {"specbench": "Spec-Bench", "speedbench": "SPEED-Bench"}
ARMS = {"ar": "AR", "baseline": "Baseline", "dice": "DICE"}

cells = collections.defaultdict(list)
for path in sorted(glob.glob(os.path.join(results, "*.json"))):
    m = re.fullmatch(r"(.+)_(specbench|speedbench)_(ar|baseline|dice)_r(\d+)\.json", os.path.basename(path))
    if m:
        cells[m.group(1), m.group(2), m.group(3)].append(json.load(open(path)))


def pooled(runs):
    tokens = sum(r["output_tokens"] for r in runs)
    rounds = sum(r["verify_rounds"] for r in runs)
    return tokens / sum(r["wall_s"] for r in runs), (tokens / rounds if rounds else None)


for row, row_name in ROWS.items():
    for bench, bench_name in BENCHES.items():
        got = {arm: pooled(cells[row, bench, arm]) + (len(cells[row, bench, arm]),) for arm in ARMS if cells[row, bench, arm]}
        if not got:
            continue
        print(f"{row_name}, {bench_name}")
        for arm, arm_name in ARMS.items():
            if arm not in got:
                continue
            tps, tau, runs = got[arm]
            line = f"  {arm_name:9s} {tps:7.1f} tokens/s"
            if arm != "ar":
                line += f"  {tps / got['ar'][0]:.2f}x AR" if "ar" in got else ""
                line += f"  tau {tau:.2f}" if tau else ""
            print(f"{line}  ({runs} run{'s' if runs > 1 else ''})")
        if "baseline" in got and "dice" in got:
            print(f"  DICE over Baseline: {100 * (got['dice'][0] / got['baseline'][0] - 1):+.2f}%")
