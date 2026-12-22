"""Table 1, standalone drafters (OPT-Tree, Hugging Face Transformers): AR, Baseline and DICE at temperature 1.

Arms
  ar        target-only autoregressive decoding with the same model code and KV cache as the other arms.
            Token at position p: argmax(logits / T + g(seed, p)) (Gumbel-max sampling).
  baseline  OPT-Tree as released: SPModel.forward / draft and utils.verify (one torch.multinomial target sample per
            tree row).
  dice      OPT-Tree's tree search fed with the DICE child scores (opt_classic/opt_dice.py), verified with the
            Gumbel-max rule on the draws the scores were computed from.

The generation loop is OPT-Tree's evaluation loop (evaluation/eval_opt_classic.py: same model calls, same verify) with
per-round bookkeeping.  Every arm generates at most MAX_NEW_TOKENS tokens per turn and stops at the first EOS.  In
multi-turn conversations (SPEED-Bench) each arm continues from its own earlier answers.

Request seed of question id i, turn t, run seed s: 1_000_003 * s + 10 * i + t (seed of the draws for ar and dice,
torch.manual_seed for the baseline).

Output: <out_dir>/<pair>/<bench>_<arm>_s<seed>[_q<start>-<end>].jsonl, one JSON line per question.  Finished questions
are skipped when a run is restarted.

Usage: python run_opttree.py --pair llama-3.1-70b_llama-3.2-1b --arm dice --bench specbench --seed 0
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPERATURE = 1.0
MAX_NEW_TOKENS = 1024

p = argparse.ArgumentParser()
p.add_argument("--pair", required=True, help="a key of configs/pairs.json")
p.add_argument("--arm", required=True, help="ar, baseline or dice; a comma list (e.g. ar,baseline,dice) runs the arms "
                                            "back to back for every question in one process")
p.add_argument("--bench", required=True, choices=["specbench", "speedbench"])
p.add_argument("--seed", type=int, default=0)
p.add_argument("--q", default=None, help="question index range start:end (default: all questions), to split a run")
p.add_argument("--out_dir", default=os.path.join(HERE, "outputs"))
p.add_argument("--opttree_dir", default=os.path.join(HERE, "OPT-Tree"), help="patched OPT-Tree checkout (setup.sh)")
p.add_argument("--data_dir", default=os.path.join(HERE, "data"))
p.add_argument("--config", default=os.path.join(HERE, "configs", "pairs.json"))
a = p.parse_args()

P = json.load(open(a.config))[a.pair]
ARMS = a.arm.split(",")
assert all(x in ("ar", "baseline", "dice") for x in ARMS), ARMS
OUT = os.path.join(os.path.abspath(a.out_dir), a.pair)
os.makedirs(OUT, exist_ok=True)

sys.path.insert(0, os.path.abspath(a.opttree_dir))
from fastchat.model import get_conversation_template  # noqa: E402
from opt_classic import utils as ot_utils  # noqa: E402  (OPT-Tree's verify / tree_decoding / prepare_logits_processor)
from opt_classic.kv_cache import initialize_past_key_values  # noqa: E402
from opt_classic.opt_dice import DiceSPModel, DrawTable, verify_gumbel  # noqa: E402

log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)  # noqa: E731


# ---------------------------------------------------------------- benchmarks
def load_bench(name):
    if name == "specbench":  # Spec-Bench: 480 questions, first turn only
        f = os.path.join(a.data_dir, "spec_bench.jsonl")
        return [dict(id=q["question_id"], turns=q["turns"][:1]) for q in map(json.loads, open(f))]
    # SPEED-Bench qualitative, every 10th conversation (88 conversations / 117 turns), all turns
    f = os.path.join(a.data_dir, "speed_bench_subset.jsonl")
    return [dict(id=q["question_id"], turns=q["turns"]) for q in map(json.loads, open(f))]


class HFConv:
    """fastchat-like conversation rendered with the tokenizer's own chat template (Llama-3, DeepSeek-R1-Distill and
    Qwen2 targets).  The template emits BOS itself."""
    roles = ("user", "assistant")
    stop_token_ids = None
    stop_str = None
    hf = True

    def __init__(self):
        self.messages = []

    def append_message(self, role, msg):
        self.messages.append([role, msg])

    def get_prompt(self):
        msgs = [{"role": r, "content": m} for r, m in self.messages if m is not None]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def new_conv():
    if P["chat_template"] == "tokenizer":
        return HFConv()
    assert P["chat_template"] == "fastchat-vicuna", P["chat_template"]
    return get_conversation_template("vicuna")


# ---------------------------------------------------------------- model (as evaluation/eval_opt_classic.py)
log(f"loading target {P['target']} drafter {P['drafter']}")
t0 = time.time()
DTYPE = {"float16": torch.float16, "bfloat16": torch.bfloat16}[P["dtype"]]
model = DiceSPModel.from_pretrained(base_model_path=P["target"], draft_model_path=P["drafter"], torch_dtype=DTYPE,
                                    low_cpu_mem_usage=True, device_map="auto",
                                    max_position_embeddings=P["max_positions"])
model.eval()
tok = model.get_tokenizer()
EOS = tok.eos_token_id
V = model.base_model.lm_head.weight.shape[0]
assert model.draft_model.lm_head.weight.shape[0] == V, "target and drafter must share the vocabulary"
log(f"loaded in {time.time() - t0:.0f}s; V={V} EOS={EOS} mem/GPU(GiB)="
    + ",".join(f"{torch.cuda.memory_allocated(i) / 2**30:.1f}" for i in range(torch.cuda.device_count())))


def postprocess(conv, output_ids):
    """Output handling of eval_opt_classic.py (stop ids, stop_str, special tokens, strip)."""
    if conv.stop_token_ids:
        idx = [i for i, t in enumerate(output_ids) if t in conv.stop_token_ids]
        if idx:
            output_ids = output_ids[: idx[0]]
    output = tok.decode(output_ids, spaces_between_special_tokens=False)
    if conv.stop_str and output.find(conv.stop_str) > 0:
        output = output[: output.find(conv.stop_str)]
    for special_token in tok.special_tokens_map.values():
        if isinstance(special_token, list):
            for s in special_token:
                output = output.replace(s, "")
        else:
            output = output.replace(special_token, "")
    return output.strip()


def kv_reset():
    if hasattr(model, "past_key_values"):
        model.current_length_data.zero_()
    else:
        model.past_key_values, model.past_key_values_data, model.current_length_data = initialize_past_key_values(model.base_model)
    return model.past_key_values, model.past_key_values_data, model.current_length_data


def cut(tokens, n_max):
    tokens = tokens[:n_max]
    if EOS in tokens:
        tokens = tokens[: tokens.index(EOS) + 1]
    return tokens


@torch.inference_mode()
def sd_turn(arm, ids, req_seed, T, cfg, n_max):
    """The generation loop of eval_opt_classic.py with bookkeeping.  Returns the emitted tokens and per-round stats."""
    nodes, thr, depth = cfg["nodes"], cfg["threshold"], cfg["max_depth"]
    L = len(ids)
    if arm == "dice":
        model.set_request(req_seed, T, L, n_max + depth + 8, V)
    torch.manual_seed(req_seed)  # baseline: torch RNG of the multinomial verify; no effect on dice
    lp = ot_utils.prepare_logits_processor(temperature=T) if T > 1e-5 else None
    verify_fn = ot_utils.verify if arm == "baseline" else verify_gumbel
    input_ids = torch.as_tensor([ids]).cuda()
    torch.cuda.synchronize()
    t_start = time.perf_counter()
    model.draft_stable_kv = None
    past_key_values, past_key_values_data, current_length_data = kv_reset()
    draft_input_ids, draft_position_ids, tree_attention_mask, last_token, parent = model(
        input_ids, past_key_values=past_key_values, output_orig=True, nodes=nodes, threshold=thr, max_depth=depth,
        logits_processor=lp)
    draft_input_ids = torch.cat([last_token.to(draft_input_ids.device), draft_input_ids], dim=-1)
    draft_position_ids = torch.cat([torch.tensor([draft_position_ids[0] - 1], device=draft_position_ids.device), draft_position_ids], dim=-1)
    tree_attention_mask = torch.cat([torch.zeros(1, tree_attention_mask.size(1), dtype=tree_attention_mask.dtype, device=tree_attention_mask.device), tree_attention_mask], dim=0)
    tree_attention_mask = torch.cat([torch.ones(tree_attention_mask.size(0), 1, dtype=tree_attention_mask.dtype, device=tree_attention_mask.device), tree_attention_mask], dim=1)
    new_token = 0
    acc, depths = [], []
    t_tgt = t_ver = 0.0
    err = None
    eos_t = torch.tensor([[EOS]], device=input_ids.device)
    done = int(last_token.view(-1)[0]) == EOS  # the first token is EOS
    if done:
        input_ids = torch.cat([input_ids, eos_t], dim=1)
    while not done:
        depths.append(draft_position_ids[-1] - draft_position_ids[0])  # tensor (tree depth); converted after the loop
        ta = time.perf_counter()
        logits, hidden_state_new, outputs = ot_utils.tree_decoding(model, draft_input_ids, past_key_values, draft_position_ids, tree_attention_mask)
        tb = time.perf_counter()
        if not bool(torch.isfinite(logits).all()):
            err = "nonfinite target logits"
            break
        input_ids, best_candidate, accept_length, draft_input_ids, draft_position_ids, tree_attention_mask, parent = verify_fn(
            input_ids, logits, draft_input_ids, draft_position_ids, tree_attention_mask, past_key_values_data,
            current_length_data, parent, model, nodes, thr, depth, lp)
        tc = time.perf_counter()
        t_tgt += tb - ta  # target forward
        t_ver += tc - tb  # verify, KV compaction and the next draft tree
        new_token += accept_length + 1
        acc.append(accept_length + 1)
        if EOS in best_candidate or new_token >= n_max:
            break
        if int(draft_input_ids[0, 0]) == EOS:  # bonus token is EOS: emit it, stop
            input_ids = torch.cat([input_ids, eos_t], dim=1)
            acc[-1] += 1
            break
    torch.cuda.synchronize()
    wall = time.perf_counter() - t_start
    tokens = cut(input_ids[0, L:].tolist(), n_max)
    r = dict(L=L, n=len(tokens), tokens=tokens, acc=acc, depth=[int(d) for d in depths], wall=round(wall, 4),
             t_tgt=round(t_tgt, 3), t_ver=round(t_ver, 3))
    if err:
        r["error"] = err
        log(f"  {arm}: {err} after {len(acc)} rounds, {len(tokens)} tokens (req_seed {req_seed})")
    return r


@torch.inference_mode()
def ar_turn(ids, req_seed, T, n_max):
    """Target-only AR with the same model code and KV cache: y_p = argmax(logits / T + g(req_seed, p)) (argmax at T=0).
    margins: gap between the two largest perturbed logits at every step."""
    L = len(ids)
    draws = DrawTable(req_seed, V, model.base_model.lm_head.weight.device, start=L, n=n_max + 8) if T > 0 else None
    torch.cuda.synchronize()
    t = time.perf_counter()
    pkv, _, _ = kv_reset()
    o = model.base_model.model(input_ids=torch.as_tensor([ids]).cuda(), past_key_values=pkv)
    logits = model.base_model.lm_head(o[0][:, -1])
    out, margins = [], []
    for k in range(n_max):
        sc = logits[0].float()
        if T > 0:
            sc = sc / T + draws.row(L + k)[0].to(sc.device)
        top2 = sc.topk(2)
        y = int(top2.indices[0])
        out.append(y)
        margins.append(round(float(top2.values[0] - top2.values[1]), 4))
        if y == EOS or k == n_max - 1:
            break
        o = model.base_model.model(input_ids=torch.tensor([[y]], device="cuda"), past_key_values=pkv)
        logits = model.base_model.lm_head(o[0][:, -1])
    torch.cuda.synchronize()
    return dict(L=L, n=len(out), tokens=out, margins=margins, wall=round(time.perf_counter() - t, 4))


def setup_arm(arm):
    if arm == "baseline":
        model.set_mode("baseline")
    elif arm == "dice":
        model.set_mode("dice", alpha=P["dice"]["alpha"], sigma=P["dice"]["sigma"])


def tree_cfg(arm):
    return None if arm == "ar" else {k: P[arm][k] for k in ("nodes", "threshold", "max_depth")}


def run_question(arm, q, s, T, cfg, max_total):
    """All turns of one question (each arm continues from its own earlier answers)."""
    conv = new_conv()
    turns = []
    for t, qs in enumerate(q["turns"]):
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        if getattr(conv, "hf", False):
            ids = tok([conv.get_prompt()], add_special_tokens=False).input_ids[0]
        else:
            prompt = conv.get_prompt() + " "
            ids = tok([prompt]).input_ids[0]
        n_max = min(MAX_NEW_TOKENS, max_total - len(ids))
        req_seed = 1_000_003 * s + 10 * q["id"] + t
        if n_max <= 0:
            r = dict(L=len(ids), n=0, tokens=[], skipped="prompt too long")
        elif arm == "ar":
            r = ar_turn(ids, req_seed, T, n_max)
        else:
            r = sd_turn(arm, ids, req_seed, T, cfg, n_max)
        r["req_seed"] = req_seed
        turns.append(r)
        conv.messages[-1][-1] = postprocess(conv, r["tokens"])
    return turns


def warmup(arm, T, cfg):
    """One short generation per arm before the timed questions."""
    q = json.loads(open(os.path.join(a.opttree_dir, "data", "mt_bench", "question.jsonl")).readline())
    conv = new_conv()
    conv.append_message(conv.roles[0], q["turns"][0])
    conv.append_message(conv.roles[1], None)
    ids = tok([conv.get_prompt() + " "]).input_ids[0]
    if arm == "ar":
        ar_turn(ids, 12345, T, 64)
    else:
        sd_turn(arm, ids, 12345, T, cfg, 64)


def done_set(path):
    s = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                s.add(json.loads(line)["qi"])
            except Exception:
                pass
    return s


# ---------------------------------------------------------------- run
T, s = TEMPERATURE, a.seed
Q = load_bench(a.bench)
qlist = list(range(*[int(x) for x in a.q.split(":")])) if a.q else list(range(len(Q)))
qtag = f"_q{a.q.replace(':', '-')}" if a.q else ""
paths = {arm: os.path.join(OUT, f"{a.bench}_{arm}_s{s}{qtag}.jsonl") for arm in ARMS}
ctx = int(model.base_model.config.max_position_embeddings)
max_nodes = max(P["baseline"]["nodes"], P["dice"]["nodes"])
max_total = min(P["max_total_tokens"], ctx - max_nodes - 8)
log(f"pair {a.pair} bench {a.bench} arms {ARMS} seed {s} questions {len(qlist)} max_total {max_total}")
for arm in ARMS:
    setup_arm(arm)
    warmup(arm, T, tree_cfg(arm))
have = {arm: done_set(paths[arm]) for arm in ARMS}
for i in qlist:
    for arm in ARMS:
        if i in have[arm]:
            continue
        cfg = tree_cfg(arm)
        setup_arm(arm)
        turns = run_question(arm, Q[i], s, T, cfg, max_total)
        rec = dict(qi=i, qid=Q[i]["id"], pair=a.pair, bench=a.bench, arm=arm, T=T, seed=s, cfg=cfg, max_total=max_total,
                   alpha=P["dice"]["alpha"] if arm == "dice" else None,
                   sigma=P["dice"]["sigma"] if arm == "dice" else None, turns=turns)
        with open(paths[arm], "a") as f:
            f.write(json.dumps(rec) + "\n")
        have[arm].add(i)
        n = sum(t["n"] for t in turns)
        w = sum(t.get("wall", 0) for t in turns)
        r = sum(len(t.get("acc", [])) for t in turns)
        tau = sum(sum(t.get("acc", [])) for t in turns) / max(r, 1)
        log(f"{arm} s={s} q={i} n={n} tok/s={n / max(w, 1e-9):.2f}" + (f" tau={tau:.2f}" if r else ""))
log("done")
