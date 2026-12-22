#!/usr/bin/env python3
"""Write the two benchmark files of the SGLang rows.

spec_bench.jsonl   Spec-Bench, 480 questions (hemingkx/Spec-Bench).
speed_bench.jsonl  SPEED-Bench, every tenth conversation of the qualitative split, 88 conversations, from the file
                   written by the official preparation (NVIDIA/Model-Optimizer, examples/specdec_bench/prepare_data.py).
                   Their ids are listed in speed_bench_subset.txt.
Usage: prepare_data.py <output directory> <prepared SPEED-Bench qualitative parquet>"""
import hashlib
import json
import os
import sys
import urllib.request

import pyarrow.parquet as pq

SPEC_BENCH_URL = ("https://raw.githubusercontent.com/hemingkx/Spec-Bench/"
                  "fd2c1cd7d2201ef71db4c5f4e455008f017967bf/data/spec_bench/question.jsonl")
SPEC_BENCH_SHA256 = "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04"
SPEED_BENCH_SHA256 = "5da7ab0d31497f38d36925ee463851193df0d715686db1b6af844eab434016cf"

here = os.path.dirname(os.path.abspath(__file__))
out, speed_parquet = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

data = urllib.request.urlopen(SPEC_BENCH_URL).read()
assert hashlib.sha256(data).hexdigest() == SPEC_BENCH_SHA256, "Spec-Bench: sha256 mismatch"
with open(os.path.join(out, "spec_bench.jsonl"), "wb") as f:
    f.write(data)
print("spec_bench.jsonl:", data.count(b"\n"), "questions")

rows = pq.read_table(speed_parquet).to_pylist()
subset = [line.strip() for line in open(os.path.join(here, "speed_bench_subset.txt")) if line.strip()]
picked = [{"question_id": 100001 + i, "speed_id": r["question_id"], "category": r["category"], "turns": list(r["turns"])}
          for i, r in enumerate(rows) if i % 10 == 0]
assert [r["speed_id"] for r in picked] == subset, "SPEED-Bench: the subset differs from speed_bench_subset.txt"
digest = hashlib.sha256(json.dumps([[r["category"], r["turns"]] for r in picked]).encode()).hexdigest()
assert digest == SPEED_BENCH_SHA256, "SPEED-Bench: the conversations differ from the evaluated ones"
with open(os.path.join(out, "speed_bench.jsonl"), "w", encoding="utf-8") as f:
    for r in picked:
        f.write(json.dumps(r) + "\n")
print("speed_bench.jsonl:", len(picked), "conversations,", sum(len(r["turns"]) for r in picked), "turns")
