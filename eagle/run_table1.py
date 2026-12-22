"""Table 1, EAGLE-2 / EAGLE-3 rows (Hugging Face Transformers): AR, Baseline (the released EAGLE dynamic tree), DICE.

For every question the arms run back to back in the same process, in an order rotated per question.  All arms use
the same pre-drawn Gumbel draws of the question: AR is Gumbel-max sampling, and Baseline and DICE verify their
trees with the Gumbel-max rule on these draws.  DICE uses the same tree procedure and parameters as Baseline and
replaces only the draft scores, with the two fixed scales of the pair (configs/pairs.json).

  python run_table1.py --pair llama31-8b --bench specbench  --seed 1234            # every shard, one after another
  python run_table1.py --pair llama31-8b --bench speedbench --seed 1234 --shard 0  # one shard
"""
import argparse
import json
import os
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "EAGLE"))
from eagle.model.dice import DiceScale, GumbelDraws  # noqa: E402
from eagle.model.ea_model import EaModel  # noqa: E402

PAIRS = json.load(open(os.path.join(HERE, "configs", "pairs.json")))
ARMS = ("ar", "baseline", "dice")
# the system prompt of EAGLE's evaluation scripts
SYS = ("You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  "
       "Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. "
       "Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make "
       "any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't "
       "know the answer to a question, please don't share false information.")
# per benchmark: multi-turn, max length, rows of pre-drawn Gumbel draws (> max new tokens + tree depth)
BENCH = {"specbench": dict(multiturn=False, max_length=3072, draw_rows=2048),
         "speedbench": dict(multiturn=True, max_length=16384, draw_rows=1280)}


def now():
    torch.cuda.current_stream().synchronize()
    return time.perf_counter()


def n_shards(pair, bench):
    return 8 if bench == "specbench" and PAIRS[pair]["gpus"] == 2 else 4


def question_file(pair, bench, shard):
    name = "spec_bench" if bench == "specbench" else "speed_bench_subset"
    return os.path.join(HERE, "data", f"{name}_{n_shards(pair, bench)}s{shard}.jsonl")


def placement(target_gpus, base_path):
    """GPU layout: the target over GPUs 0..G-1, split by layers; this process works on the last of them, which holds
    the last layers, the LM head and the draft head.  -> (device, device_map)."""
    G = target_gpus
    if G == 1:
        return torch.device("cuda", 0), {"": 0}
    from accelerate import infer_auto_device_map, init_empty_weights
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(base_path)
    if cfg.architectures[0] == "Qwen2ForCausalLM":       # the target's own KV class (EaModel's choice)
        from eagle.model.modeling_qwen2_kv import Qwen2ForCausalLM as KVForCausalLM
        layer = "Qwen2DecoderLayer"
    else:
        from eagle.model.modeling_llama_kv import LlamaForCausalLM as KVForCausalLM
        layer = "LlamaDecoderLayer"
    with init_empty_weights():
        empty = KVForCausalLM(cfg)
    gib = 2 * sum(p.numel() for p in empty.parameters()) / 2 ** 30
    mem = {g: (int(gib / G) + 4) * 2 ** 30 if g < G else 0 for g in range(torch.cuda.device_count())}
    dmap = infer_auto_device_map(empty, max_memory=mem, no_split_module_classes=[layer], dtype=torch.float16)
    last = f"model.layers.{cfg.num_hidden_layers - 1}"
    assert dmap.get(last) == dmap.get("lm_head") == G - 1, dmap
    return torch.device("cuda", G - 1), dmap


def chat_ids(tok, msgs, system, dev):
    """Token ids of a conversation [(role, text), ...] ending with a user turn (the model's chat template)."""
    m = ([{"role": "system", "content": SYS}] if system else []) + [{"role": r, "content": t} for r, t in msgs]
    text = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    return torch.tensor([tok([text], add_special_tokens=False).input_ids[0]], device=dev)


def generate(model, arm, x, draws, args, scale):
    kw = dict(temperature=args.temperature, top_p=args.top_p, top_k=0, max_new_tokens=args.max_new_tokens,
              max_length=args.max_length, log=True, is_llama3=args.llama3)
    if arm == "ar":                         # Gumbel-max autoregressive sampling
        out, _, idx = model.naivegenerate_gumbel(x, draws, **kw)
    elif arm == "baseline":                 # the released EAGLE tree
        out, _, idx = model.eagenerate_gumbel(x, draws, **kw)
    else:                                   # the same tree procedure with the DICE score
        out, _, idx = model.eagenerate_gumbel(x, draws, dice=scale, **kw)
    return out, idx


@torch.inference_mode()
def run_question(model, arm, q, V, dev, args, scale):
    """One arm on one question -> (token ids, target forward passes, wall time, tokens per turn).  Single-turn: the
    first turn of q.  Multi-turn: turn t is generated on the conversation so far, with this arm's own earlier
    answers.  The timed part is the generation of every turn."""
    tok, msgs, ids_all, turn_lens, rounds, wall = model.tokenizer, [], [], [], 0, 0.0
    turns = q["turns"] if args.multiturn else q["turns"][:1]
    for t, text in enumerate(turns):
        msgs.append(("user", text))
        x = chat_ids(tok, msgs, args.system, dev)
        key = q["question_id"] * 8 + t if args.multiturn else q["question_id"] * 4
        t0 = now()
        draws = GumbelDraws(args.seed, key, V, rows=args.draw_rows)
        out, idx = generate(model, arm, x, draws, args, scale)
        wall += now() - t0
        ids = out[0, x.shape[1]:].tolist()
        rounds += int(idx) + 1
        ids_all += ids
        turn_lens.append(len(ids))
        msgs.append(("assistant", tok.decode(ids, skip_special_tokens=True).strip()))
    return ids_all, rounds, wall, turn_lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True, choices=list(PAIRS))
    ap.add_argument("--bench", required=True, choices=list(BENCH))
    ap.add_argument("--shard", type=int, default=None, help="one shard of the benchmark (default: every shard in turn)")
    ap.add_argument("--arms", default="ar,baseline,dice")
    ap.add_argument("--seed", type=int, default=1234, help="seed of the Gumbel draws (Table 1: 1234, 1235, 1236)")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--resume", action="store_true", help="keep the questions already in the output and skip them")
    ap.add_argument("--nq", type=int, default=None, help="only the first NQ questions of the shard")
    ap.add_argument("--warmup", type=int, default=1, help="untimed questions before the first one")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=None, help="nucleus sampling of every arm (default: the pair's value)")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--target", default=None, help="target model path (default: the pair's Hugging Face id)")
    ap.add_argument("--head", default=None, help="EAGLE head path (default: the pair's Hugging Face id)")
    ap.add_argument("--total-token", type=int, default=60, help="EAGLE tree: verified tokens (root included)")
    ap.add_argument("--tree-top-k", type=int, default=10, help="EAGLE tree: children per expanded node")
    ap.add_argument("--dice-scales", default=None, help="DICE: alpha/sigma,1/sigma (default: the pair's values)")
    args = ap.parse_args()
    pair, bench = PAIRS[args.pair], BENCH[args.bench]
    if args.shard is None:                                              # one process per shard
        for j in range(n_shards(args.pair, args.bench)):
            subprocess.run([sys.executable, os.path.abspath(__file__), *sys.argv[1:], "--shard", str(j)], check=True)
        return
    names = args.arms.split(",")
    assert all(n in ARMS for n in names), names
    args.multiturn, args.max_length, args.draw_rows = bench["multiturn"], bench["max_length"], bench["draw_rows"]
    args.system = pair["system_prompt"] and not args.multiturn
    if args.top_p is None:
        args.top_p = pair["top_p"][args.bench]
    a, b = map(float, args.dice_scales.split(",")) if args.dice_scales else pair["dice_scales"]
    scale = DiceScale(a, b, args.temperature)
    target, head = args.target or pair["target"], args.head or pair["head"]

    dev, dmap = placement(pair["gpus"], target)
    torch.cuda.set_device(dev)
    model = EaModel.from_pretrained(base_model_path=target, ea_model_path=head, total_token=args.total_token,
                                    depth=pair["depth"], top_k=args.tree_top_k, torch_dtype=getattr(torch, args.dtype),
                                    low_cpu_mem_usage=True, device_map=dmap, use_eagle3=pair["eagle"] == 3)
    model.eval()
    V = model.base_model.lm_head.weight.shape[0]
    args.llama3 = "<|eot_id|>" in model.tokenizer.get_vocab()      # else the stop token is eos
    Q = [json.loads(l) for l in open(question_file(args.pair, args.bench, args.shard))][:args.nq]
    Q = Q[:args.warmup] + Q

    os.makedirs(os.path.join(args.out_dir, args.bench), exist_ok=True)
    tag = "" if names == list(ARMS) else "_" + "-".join(names)
    out = os.path.join(args.out_dir, args.bench, f"{args.pair}_seed{args.seed}_s{args.shard}{tag}.jsonl")
    done = set()
    if args.resume and os.path.exists(out):                 # keep the complete lines of an interrupted run
        keep = []
        for l in open(out):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            if all(nm in r for nm in names):
                keep.append(l if l.endswith("\n") else l + "\n")
                done.add(r["question_id"])
        with open(out, "w") as f:
            f.writelines(keep)
        print(f"resume: {len(done)} questions kept in {out}", flush=True)
    else:
        open(out, "w").close()
    for qi, q in enumerate(Q):
        if qi >= args.warmup and q["question_id"] in done:
            continue
        order = names[qi % len(names):] + names[:qi % len(names)]
        rec = {"question_id": q["question_id"], "order": order}
        for nm in order:
            ids, rounds, wall, turn_lens = run_question(model, nm, q, V, dev, args, scale)
            rec[nm] = {"n_tokens": len(ids), "n_rounds": rounds, "wall": wall, "ids": ids}
            if args.multiturn:
                rec[nm]["turn_lens"] = turn_lens
        if qi < args.warmup:
            continue
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{qi - args.warmup}] q{q['question_id']} " + " ".join(
            f"{nm}={rec[nm]['n_tokens'] / rec[nm]['wall']:.1f}" for nm in names), flush=True)


if __name__ == "__main__":
    main()
