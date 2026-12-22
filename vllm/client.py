#!/usr/bin/env python3
"""Benchmark client for a running `vllm serve` (OpenAI /v1/completions on token ids, streamed), one request at a time.

Each conversation is sent turn by turn with the model's chat template, later turns continuing from the model's own
answers. A warm-up pass of first turns precedes the timed pass and is not counted. Every sampling field is sent
explicitly (temperature 1, no top-k / top-p / min-p cut, no penalties), and each request carries a seed determined by the
run, the conversation and the turn.

Reported: tokens/s = output tokens / wall-clock time of the timed pass; tau = output tokens / verification rounds, the
rounds read from the server's Prometheus counter vllm:spec_decode_num_drafts before and after the timed pass.
"""

import argparse
import asyncio
import collections
import json
import os
import re
import time
import urllib.request

import aiohttp
from transformers import AutoTokenizer

TEMPERATURE = 1.0


def verify_rounds(port):
    """The server's count of verification rounds so far (None without speculation)."""
    text = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30).read().decode()
    total, seen = 0.0, False
    for line in text.splitlines():
        m = re.match(r"^vllm:spec_decode_num_drafts_total(\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if m:
            total += float(m.group(2))
            seen = True
    return total if seen else None


def warm_rows(rows, n):
    """n conversations spread over the categories (round robin, file order)."""
    by_cat = collections.defaultdict(list)
    for row in rows:
        by_cat[row.get("category", "all")].append(row)
    picked = []
    for i in range(max(len(v) for v in by_cat.values())):
        for cat in sorted(by_cat):
            if i < len(by_cat[cat]) and len(picked) < n:
                picked.append(by_cat[cat][i])
    return (picked * (n // len(picked) + 1))[:n]


class Client:
    def __init__(self, args, tokenizer, model_name):
        self.args = args
        self.tok = tokenizer
        self.model = model_name
        self.url = f"http://127.0.0.1:{args.port}/v1/completions"

    async def one_turn(self, session, input_ids, max_new_tokens, seed):
        payload = {"model": self.model, "prompt": input_ids, "stream": True,
                   "stream_options": {"include_usage": True, "continuous_usage_stats": False},
                   "temperature": TEMPERATURE, "max_tokens": max_new_tokens, "top_k": -1, "top_p": 1.0, "min_p": 0.0,
                   "repetition_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0,
                   "skip_special_tokens": True, "ignore_eos": False, "seed": seed}
        text, usage = [], None
        async with session.post(self.url, json=payload) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:500]}")
            async for raw in resp.content:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    if choice.get("text"):
                        text.append(choice["text"])
        return {"completion_tokens": (usage or {}).get("completion_tokens") or 0, "text": "".join(text)}

    def encode(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok.encode(text, add_special_tokens=False)

    async def run_pass(self, rows, max_new_tokens, first_turn_only, label):
        """The conversations one after another; returns (turns, wall-clock seconds)."""
        results = []
        start = last_log = time.perf_counter()
        timeout = aiohttp.ClientTimeout(total=None, sock_read=None)
        async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
            for idx, row in enumerate(rows):
                messages = []
                turns = row["turns"][:1] if first_turn_only else row["turns"]
                for turn_id, question in enumerate(turns):
                    messages.append({"role": "user", "content": question})
                    seed = (self.args.seed * 1_000_003 + idx * 1_009 + turn_id) % (1 << 62)
                    out = await self.one_turn(session, self.encode(messages), max_new_tokens, seed)
                    results.append(out)
                    messages.append({"role": "assistant", "content": out["text"]})
                    now = time.perf_counter()
                    if now - last_log > 60:
                        last_log = now
                        tokens = sum(r["completion_tokens"] for r in results)
                        print(f"[{label}] turns={len(results)} tokens={tokens} tok/s={tokens / (now - start):.1f}", flush=True)
        return results, time.perf_counter() - start


def summarize(results, wall, before, after):
    tokens = sum(r["completion_tokens"] for r in results)
    rounds = int(after - before) if before is not None and after is not None else 0
    return {"turns": len(results), "output_tokens": tokens, "wall_s": wall, "output_tps": tokens / wall,
            "verify_rounds": rounds, "tokens_per_round": tokens / rounds if rounds else None}


async def amain(args):
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    model_name = json.load(urllib.request.urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=30))["data"][0]["id"]
    rows = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    client = Client(args, tok, model_name)
    print(f"{len(rows)} conversations, {sum(len(r['turns']) for r in rows)} turns, seed {args.seed}", flush=True)
    before = verify_rounds(args.port)
    warm, warm_wall = await client.run_pass(warm_rows(rows, min(args.warm, len(rows))), args.warm_max_new_tokens, True, "warm")
    print("warm", json.dumps(summarize(warm, warm_wall, before, verify_rounds(args.port))), flush=True)
    before = verify_rounds(args.port)
    results, wall = await client.run_pass(rows, args.max_new_tokens, args.first_turn_only, "timed")
    summary = summarize(results, wall, before, verify_rounds(args.port))
    summary.update(temperature=TEMPERATURE, max_new_tokens=args.max_new_tokens, first_turn_only=args.first_turn_only,
                   data=os.path.basename(args.data), seed=args.seed)
    print("timed", json.dumps(summary), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--data", required=True, help="jsonl of conversations: {category, turns}")
    p.add_argument("--tokenizer", required=True, help="the served model's directory")
    p.add_argument("--seed", type=int, required=True, help="the run's seed")
    p.add_argument("--max-new-tokens", type=int, required=True)
    p.add_argument("--first-turn-only", action="store_true")
    p.add_argument("--warm", type=int, default=22, help="first turns of the warm-up pass")
    p.add_argument("--warm-max-new-tokens", type=int, default=512)
    p.add_argument("--out", required=True)
    asyncio.run(amain(p.parse_args()))


if __name__ == "__main__":
    main()
