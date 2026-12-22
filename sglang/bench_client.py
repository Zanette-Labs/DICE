#!/usr/bin/env python3
"""Benchmark client for a running `sglang serve`: conversations from a JSONL file over /generate, one request at a time.

The chat template is applied client side with its defaults, every conversation runs its turns in order with the
previous answers in the history, and the throughput is total output tokens / wall-clock time over the timed pass.
A warm pass of first turns comes first and is not counted. Every request carries a seed set by the run, the
conversation and the turn.
"""

import argparse
import asyncio
import collections
import json
import os
import time

import aiohttp
from transformers import AutoTokenizer


def load_conversations(path, limit):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    if limit:
        rows = rows[:limit]
    return rows


def stratified_first_turns(rows, n):
    """n conversations spread over the categories (round robin, file order)."""
    by_cat = collections.defaultdict(list)
    for row in rows:
        by_cat[row.get("category", "all")].append(row)
    picked = []
    for i in range(max(len(v) for v in by_cat.values())):
        for cat in sorted(by_cat):
            if i < len(by_cat[cat]) and len(picked) < n:
                picked.append(by_cat[cat][i])
    return picked


class Client:
    def __init__(self, args, tokenizer):
        self.args = args
        self.tok = tokenizer
        self.url = f"http://127.0.0.1:{args.port}/generate"

    def sampling(self, max_new_tokens, seed=None):
        params = {"temperature": self.args.temperature, "max_new_tokens": max_new_tokens}
        if seed is not None:
            params["sampling_seed"] = seed
        return params

    async def one_turn(self, session, input_ids, max_new_tokens, seed=None):
        payload = {"input_ids": input_ids, "sampling_params": self.sampling(max_new_tokens, seed), "stream": True}
        t0 = time.perf_counter()
        t_first = t_last = None
        final = None
        ids = []
        async with session.post(self.url, json=payload) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:500]}")
            # the last chunk's meta_info holds the counters; the ids come from it when present
            async for raw in resp.content:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_last = now
                final = chunk
                new = chunk.get("output_ids")
                if new is not None:
                    ids = new
        meta = final["meta_info"]
        return {
            "t0": t0,
            "t_end": t_last,
            "ttft": None if t_first is None else t_first - t0,
            "decode_s": None if t_first is None else t_last - t_first,
            "prompt_tokens": meta.get("prompt_tokens"),
            "completion_tokens": meta.get("completion_tokens"),
            "spec_verify_ct": meta.get("spec_verify_ct"),
            "finish": (meta.get("finish_reason") or {}).get("type"),
            "text": final.get("text"),
            "output_ids": ids,
        }

    def encode(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok.encode(text, add_special_tokens=False)

    async def conversation(self, session, idx, row, max_new_tokens, first_turn_only, results, on_done):
        messages = []
        turns = row["turns"][:1] if first_turn_only else row["turns"]
        for turn_id, question in enumerate(turns):
            messages.append({"role": "user", "content": question})
            input_ids = self.encode(messages)
            seed = (self.args.seed_base * 1_000_003 + idx * 1_009 + turn_id) % (1 << 62)
            out = await self.one_turn(session, input_ids, max_new_tokens, seed)
            out.update(conv=idx, turn=turn_id, category=row.get("category"))
            results.append(out)
            messages.append({"role": "assistant", "content": out["text"] or ""})
            on_done(out)

    async def run_pass(self, rows, max_new_tokens, first_turn_only, label):
        results = []
        start = time.perf_counter()
        done = [0, 0, start]

        def on_done(out):
            done[0] += 1
            done[1] += out["completion_tokens"] or 0
            now = time.perf_counter()
            if now - done[2] > self.args.log_every:
                done[2] = now
                print(f"[{label}] turns={done[0]} tokens={done[1]} tok/s={done[1] / (now - start):.1f}", flush=True)

        timeout = aiohttp.ClientTimeout(total=None, sock_read=None)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for i, row in enumerate(rows):
                await self.conversation(session, i, row, max_new_tokens, first_turn_only, results, on_done)
        return results, time.perf_counter() - start


def summarize(results, wall):
    n = sum(r["completion_tokens"] or 0 for r in results)
    verify = sum(r["spec_verify_ct"] or 0 for r in results)
    out = {
        "turns": len(results),
        "output_tokens": n,
        "wall_s": wall,
        "output_tps": n / wall,
        "mean_output_tokens": n / max(len(results), 1),
        "hit_length_cap": sum(r["finish"] == "length" for r in results),
        "spec_verify_ct": verify,
        "tokens_per_round": n / verify if verify else None,
    }
    streamed = [r for r in results if r["decode_s"] and r["completion_tokens"] > 1]
    if streamed:
        out["decode_tps"] = sum(r["completion_tokens"] - 1 for r in streamed) / sum(r["decode_s"] for r in streamed)
        out["mean_ttft_s"] = sum(r["ttft"] for r in streamed) / len(streamed)
    return out


async def amain(args):
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    rows = load_conversations(args.data, args.limit)
    client = Client(args, tok)
    print(f"{len(rows)} conversations, {sum(len(r['turns']) for r in rows)} turns, "
          f"sampling={client.sampling(args.max_new_tokens)}", flush=True)
    if args.warm:
        warm_rows = stratified_first_turns(rows, min(args.warm, len(rows)))
        warm_rows = (warm_rows * (args.warm // len(warm_rows) + 1))[:args.warm]
        warm, warm_wall = await client.run_pass(warm_rows, args.warm_max_new_tokens, True, "warm")
        print("warm", json.dumps(summarize(warm, warm_wall)), flush=True)
    results, wall = await client.run_pass(rows, args.max_new_tokens, args.first_turn_only, "timed")
    summary = summarize(results, wall)
    summary.update(
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        data=os.path.basename(args.data),
        limit=args.limit,
        first_turn_only=args.first_turn_only,
        seed_base=args.seed_base,
    )
    print("timed", json.dumps(summary), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(summary, open(args.out, "w"), indent=1)
    if args.save_turns:
        os.makedirs(os.path.dirname(args.save_turns) or ".", exist_ok=True)
        with open(args.save_turns, "w") as f:
            for r in sorted(results, key=lambda r: (r["conv"], r["turn"])):
                f.write(json.dumps(r) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--warm", type=int, default=22, help="warm-pass first turns")
    p.add_argument("--warm-max-new-tokens", type=int, default=512)
    p.add_argument("--limit", type=int, default=0, help="keep the first n conversations")
    p.add_argument("--first-turn-only", action="store_true", help="timed pass on first turns")
    p.add_argument("--seed-base", type=int, default=1, help="base of the per-request sampling_seed")
    p.add_argument("--log-every", type=float, default=60.0)
    p.add_argument("--out", required=True)
    p.add_argument("--save-turns", default=None, help="JSONL with one row per turn, outputs included")
    asyncio.run(amain(p.parse_args()))


if __name__ == "__main__":
    main()
