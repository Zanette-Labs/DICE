#!/usr/bin/env python3
"""Write the prompts of both benchmarks.

spec_bench.jsonl   Spec-Bench, 480 questions (hemingkx/Spec-Bench, data/spec_bench/question.jsonl).
speed_bench.jsonl  SPEED-Bench, every tenth conversation of the qualitative split in dataset order (88 conversations,
                   117 turns); their ids are listed in speed_bench_subset.txt.

Input: the qualitative split of SPEED-Bench as written by the official tool,
    git clone https://github.com/NVIDIA/Model-Optimizer && cd Model-Optimizer/examples/specdec_bench
    python prepare_data.py --dataset speed --config qualitative

Usage: python prep_data.py <qualitative parquet> [--out data]
"""

import argparse
import hashlib
import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC_BENCH_URL = ("https://raw.githubusercontent.com/hemingkx/Spec-Bench/fd2c1cd7d2201ef71db4c5f4e455008f017967bf/"
                  "data/spec_bench/question.jsonl")
SPEC_BENCH_SHA256 = "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04"

p = argparse.ArgumentParser()
p.add_argument("speed_bench", help="parquet (or jsonl) of the qualitative split: question_id, category, turns")
p.add_argument("--out", default=os.path.join(HERE, "data"))
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

raw = urllib.request.urlopen(SPEC_BENCH_URL, timeout=120).read()
assert hashlib.sha256(raw).hexdigest() == SPEC_BENCH_SHA256, "Spec-Bench: unexpected question.jsonl"
with open(os.path.join(args.out, "spec_bench.jsonl"), "wb") as f:
    f.write(raw)
print("spec_bench.jsonl:", len(raw.splitlines()), "questions")

if args.speed_bench.endswith(".parquet"):
    import pyarrow.parquet as pq

    rows = pq.read_table(args.speed_bench).to_pylist()
else:
    rows = [json.loads(line) for line in open(args.speed_bench, encoding="utf-8")]
assert len(rows) == 880, f"SPEED-Bench: expected the 880 conversations of the qualitative split, got {len(rows)}"
subset = [line.strip() for line in open(os.path.join(HERE, "speed_bench_subset.txt")) if line.strip()]
picked = rows[::10]
ids = [str(r.get("speed_id") or r["question_id"]) for r in picked]
assert ids == subset, "SPEED-Bench: the conversations differ from speed_bench_subset.txt"
with open(os.path.join(args.out, "speed_bench.jsonl"), "w", encoding="utf-8") as f:
    for speed_id, r in zip(ids, picked):
        turns = [str(t) for t in r["turns"]]
        assert not any("FULL BENCHMARK DATA SHOULD BE FETCHED" in t for t in turns), \
            f"SPEED-Bench: conversation {speed_id} has no prompt text, prepare the split with the official tool"
        f.write(json.dumps({"speed_id": speed_id, "category": r["category"], "turns": turns}) + "\n")
print("speed_bench.jsonl:", len(picked), "conversations,", sum(len(r["turns"]) for r in picked), "turns")
