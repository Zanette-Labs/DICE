"""Table 1 numbers of the standalone-drafter (OPT-Tree) rows from the outputs of run_opttree.py.

Per pair and benchmark:
  tok/s     generated tokens / wall-clock seconds, pooled over the questions (sum of tokens / sum of seconds; the
            wall clock of a turn covers prefill, drafting and verification).
  x AR      tok/s of the arm / tok/s of AR.
  tau       tokens generated per target forward pass = sum of the tokens emitted per round / number of rounds.
  gain      DICE tok/s / Baseline tok/s - 1, from unrounded values.
AR is pooled over every (question, seed) it ran with the same target; Baseline and DICE are pooled over the
(question, seed) units that both finished.

Usage: python summarize.py [--out_dir outputs] [--pair <key> ...]
"""
import argparse
import collections
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--out_dir", default=os.path.join(HERE, "outputs"))
p.add_argument("--pair", nargs="*", default=None, help="keys of configs/pairs.json (default: every pair with outputs)")
p.add_argument("--config", default=os.path.join(HERE, "configs", "pairs.json"))
a = p.parse_args()
PAIRS = json.load(open(a.config))


def load(pair, bench):
    """arm -> (question index, seed) -> (tokens, seconds, tokens emitted in rounds, rounds)"""
    U = collections.defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(a.out_dir, pair, f"{bench}_*.jsonl"))):
        for line in open(f):
            try:
                r = json.loads(line)
            except Exception:
                continue
            ts = [t for t in r["turns"] if not t.get("skipped")]
            U[r["arm"]][(r["qi"], r["seed"])] = (sum(t["n"] for t in ts), sum(t["wall"] for t in ts),
                                                sum(sum(t.get("acc", [])) for t in ts),
                                                sum(len(t.get("acc", [])) for t in ts))
    return U


def pooled(units):
    n = sum(u[0] for u in units)
    w = sum(u[1] for u in units)
    acc = sum(u[2] for u in units)
    rounds = sum(u[3] for u in units)
    return n / w, (acc / rounds if rounds else None)


for pair in (a.pair or [k for k in PAIRS if os.path.isdir(os.path.join(a.out_dir, k))]):
    print(f"== {PAIRS[pair]['row']} ({pair})")
    for bench, name in (("specbench", "Spec-Bench"), ("speedbench", "SPEED-Bench")):
        U = load(pair, bench)
        both = sorted(set(U["baseline"]) & set(U["dice"]))
        if not both:
            print(f"  {name}: no (question, seed) unit finished by both Baseline and DICE")
            continue
        base, dice = pooled([U["baseline"][u] for u in both]), pooled([U["dice"][u] for u in both])
        ar_units = [u for k in PAIRS if PAIRS[k]["target"] == PAIRS[pair]["target"] for u in load(k, bench)["ar"].values()]
        ar = pooled(ar_units)[0] if ar_units else None
        x = (lambda v: f"{v / ar:.2f}") if ar else (lambda v: "n/a")
        print(f"  {name}: {len(both)} (question, seed) units, AR on {len(ar_units)}")
        print(f"    AR        tok/s " + (f"{ar:6.1f}" if ar else "   n/a"))
        print(f"    Baseline  tok/s {base[0]:6.1f}   x AR {x(base[0])}   tau {base[1]:.2f}")
        print(f"    DICE      tok/s {dice[0]:6.1f}   x AR {x(dice[0])}   tau {dice[1]:.2f}")
        print(f"    Gain      {100 * (dice[0] / base[0] - 1):+.2f} % tok/s   {100 * (dice[1] / base[1] - 1):+.2f} % tau")
