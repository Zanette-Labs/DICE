"""Build data/speed_bench_subset.jsonl: the SPEED-Bench qualitative split, every 10th conversation (88 conversations,
117 turns, 8 per category).

Input: the qualitative split of SPEED-Bench (880 conversations, dataset order) as a parquet or jsonl file with the
fields question_id, category and turns, prepared with the official tool:
    git clone https://github.com/NVIDIA/Model-Optimizer && cd Model-Optimizer/examples/specdec_bench
    python prepare_data.py --dataset speed --config qualitative      # writes data/speed/qualitative/test.parquet
Conversation k (0-based, dataset order) gets the integer id 100001 + k, which enters the request seed; the subset is
k = 0, 10, 20, ... and is checked against the ids in speed_bench_subset.json.

Usage: python prepare_speedbench.py <qualitative parquet or jsonl> [--out speed_bench_subset.jsonl]
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("src")
p.add_argument("--out", default=os.path.join(HERE, "speed_bench_subset.jsonl"))
a = p.parse_args()

if a.src.endswith(".parquet"):
    import pyarrow.parquet as pq
    rows = pq.read_table(a.src).to_pylist()
else:
    rows = [json.loads(line) for line in open(a.src)]
assert len(rows) == 880, f"expected the 880 conversations of the qualitative split, got {len(rows)}"

subset = json.load(open(os.path.join(HERE, "speed_bench_subset.json")))
out = []
for ref, k in zip(subset, range(0, len(rows), 10)):
    r = rows[k]
    turns = [str(t) for t in r["turns"]]
    assert str(r["question_id"]) == ref["speed_bench_id"] and ref["question_id"] == 100001 + k, \
        f"conversation {k}: id {r['question_id']} does not match speed_bench_subset.json"
    assert not any("FULL BENCHMARK DATA SHOULD BE FETCHED" in t for t in turns), \
        f"conversation {k}: prompt text missing, prepare the data with the official tool"
    out.append(dict(question_id=100001 + k, speed_id=ref["speed_bench_id"], category=r["category"], turns=turns))
assert len(out) == len(subset) == 88
with open(a.out, "w") as f:
    for x in out:
        f.write(json.dumps(x) + "\n")
print(f"wrote {len(out)} conversations / {sum(len(x['turns']) for x in out)} turns to {a.out}")
