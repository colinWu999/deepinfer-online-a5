"""Check that a genuine fresh-to-cached transition preserves greedy output."""

import argparse
import hashlib
import json
import os
import secrets
import time

import httpx
from tokenizers import Tokenizer

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--url", default="http://127.0.0.1:18088")
p.add_argument("--checkpoint", type=int, default=97280)
p.add_argument("--max-tokens", type=int, default=16)
p.add_argument("--tokenizer", default="/models/tokenizer.json")
args = p.parse_args()
tokenizer = Tokenizer.from_file(args.tokenizer)


def ids(text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False).ids


prefix = ids("Audit table " + secrets.token_hex(10) + "\n")
padding = ids("A row of reference notes. 123 456 789.\n")
tail = ids("\nThe next sentence is a simple calculation. Two plus three equals")
n = 100352 - len(prefix) - len(tail)
prompt = prefix + (padding * (n // len(padding) + 1))[:n] + tail
assert len(prompt) == 100352
headers = {}
if key := os.environ.get("DEEPINFER_API_KEY"):
    headers["Authorization"] = "Bearer " + key
with httpx.Client(timeout=900, base_url=args.url, headers=headers, trust_env=False) as client:
    name = client.get("/v1/models").raise_for_status().json()["data"][0]["id"]
    req = dict(model=name, prompt=prompt, max_tokens=args.max_tokens, temperature=0, seed=42)
    cold = None
    for i in range(17):
        start = time.perf_counter()
        data = client.post("/v1/completions", json=req).raise_for_status().json()
        text = data["choices"][0]["text"]
        usage = data["usage"]
        cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        assert usage["prompt_tokens"] == len(prompt) and usage["completion_tokens"] > 0 and text
        result = (text, usage["completion_tokens"], data["choices"][0]["finish_reason"])
        print(
            json.dumps(
                dict(step=i, seconds=time.perf_counter() - start, usage=usage, text=text, digest=hashlib.sha256(text.encode()).hexdigest()),
                ensure_ascii=False,
            ),
            flush=True,
        )
        if cold is None:
            assert cached == 0
            cold = result
        if cached:
            assert cached == args.checkpoint and result == cold, "cold/hot output mismatch"
            print("PASS cold/hot output parity", flush=True)
            break
    else:
        raise RuntimeError("No cache hit")
