#!/usr/bin/env python3
"""Table 1 from the outputs of run.sh: tokens/s, speedup over AR and tokens per round (tau) of every row and benchmark.
Runs of a cell are pooled (total tokens / total time, total tokens / total rounds).
Usage: summarize.py [results directory]"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

ROWS = ["qwen3.8-mtp", "qwen3.6-mtp", "mimo-mtp", "qwen3.8-eagle4", "nemotron-eagle4"]
BENCHES = ["specbench", "speedbench"]
TAG = re.compile(r"^(?P<row>.+)_(?P<bench>specbench|speedbench)_(?P<arm>ar|baseline|dice)_r(?P<run>\d+)$")

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
cells = defaultdict(list)
for path in sorted(glob.glob(os.path.join(out, "*.json"))):
    m = TAG.match(os.path.basename(path)[:-5])
    if m:
        cells[(m["row"], m["bench"], m["arm"])].append(json.load(open(path)))


def pooled(runs):
    tokens = sum(d["output_tokens"] for d in runs)
    rounds = sum(d.get("spec_verify_ct") or 0 for d in runs)
    return tokens / sum(d["wall_s"] for d in runs), tokens / rounds if rounds else None


print("| row | benchmark | AR tok/s | Baseline tok/s | xAR | tau | DICE tok/s | xAR | tau | gain % | runs |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
for row in ROWS:
    for bench in BENCHES:
        arms = {arm: cells.get((row, bench, arm)) for arm in ("ar", "baseline", "dice")}
        if not any(arms.values()):
            continue
        ar = pooled(arms["ar"])[0] if arms["ar"] else None
        line = [row, bench, f"{ar:.1f}" if ar else "-"]
        tps = {}
        for arm in ("baseline", "dice"):
            if arms[arm]:
                tps[arm], tau = pooled(arms[arm])
                line += [f"{tps[arm]:.1f}", f"{tps[arm] / ar:.2f}" if ar else "-", f"{tau:.2f}" if tau else "-"]
            else:
                line += ["-", "-", "-"]
        line.append(f"{100 * (tps['dice'] / tps['baseline'] - 1):+.2f}" if len(tps) == 2 else "-")
        line.append("/".join(str(len(arms[arm] or [])) for arm in ("ar", "baseline", "dice")))
        print("| " + " | ".join(line) + " |")
