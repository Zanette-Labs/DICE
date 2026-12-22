"""Benchmark files of the EAGLE-2 / EAGLE-3 rows of Table 1, written to data/.

  spec_bench_{4,8}s<j>.jsonl              Spec-Bench, the 480 questions in 4 shards (one-GPU pairs) or 8 (two-GPU pairs)
  speed_bench_subset_4s<j>.jsonl SPEED-Bench, every tenth conversation of the qualitative split, in 4 shards

usage: prep_data.py --spec-bench <Spec-Bench question.jsonl> --speed-bench <SPEED-Bench qualitative test.parquet>
"""
import argparse
import json
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def write(name, rows):
    with open(os.path.join(OUT, name), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{name}: {len(rows)} questions, {sum(len(r['turns']) for r in rows)} turns")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-bench", default=None, help="question.jsonl of Spec-Bench")
    ap.add_argument("--speed-bench", default=None, help="qualitative/test.parquet written by SPEED-Bench's prepare_data.py")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.spec_bench:
        Q = [json.loads(l) for l in open(args.spec_bench)]
        four = [Q[j::4] for j in range(4)]
        for j in range(4):
            write(f"spec_bench_4s{j}.jsonl", four[j])
            h = len(four[j]) // 2
            write(f"spec_bench_8s{2 * j}.jsonl", four[j][:h])
            write(f"spec_bench_8s{2 * j + 1}.jsonl", four[j][h:])
    if args.speed_bench:
        import pandas as pd
        df = pd.read_parquet(args.speed_bench)
        Q = [{"question_id": 100001 + i, "speed_id": r.question_id, "category": r.category, "turns": [str(t) for t in r.turns]}
             for i, r in enumerate(df.itertuples())]
        sub = Q[::10]
        for j in range(4):
            write(f"speed_bench_subset_4s{j}.jsonl", sub[j::4])


if __name__ == "__main__":
    main()
