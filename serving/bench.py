# SPDX-License-Identifier: Apache-2.0
"""Measure online SSE latency and throughput, with cached input kept separate from output."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from tokenizers import Tokenizer


@dataclass
class Sample:
    duration_s: float
    ttft_s: float
    prompt: int
    cached: int
    output: int
    finish: str


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    k = (len(xs) - 1) * q
    lo = int(k)
    return round(xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (k - lo), 5)


def summary(samples: list[Sample], seconds: float) -> dict:
    if not seconds > 0:
        raise ValueError("Expected positive elapsed time")
    tokens = sum(x.prompt for x in samples)
    hits = sum(x.cached for x in samples)
    emitted = sum(x.output for x in samples)
    result = {
        "succeeded": len(samples),
        "elapsed_s": round(seconds, 4),
        "requests_per_s": len(samples) / seconds,
        "input_tokens": tokens,
        "cached_tokens": hits,
        "output_tokens": emitted,
        "input_including_cache_per_s": tokens / seconds,
        "input_uncached_per_s": (tokens - hits) / seconds,
        "output_per_s": emitted / seconds,
        "cache_fraction": hits / tokens if tokens else None,
    }
    for name, values in (
        ("ttft_ms", [x.ttft_s * 1000 for x in samples]),
        ("e2e_ms", [x.duration_s * 1000 for x in samples]),
        ("tpot_ms", [(x.duration_s - x.ttft_s) * 1000 / (x.output - 1) for x in samples if x.output > 1]),
    ):
        result[name] = {f"p{q}": quantile(values, q / 100) for q in (50, 95, 99)}
    return result


def prompts(args: argparse.Namespace) -> Callable[[int], list[int]]:
    tokenizer = Tokenizer.from_file(str(Path(__file__).parent / "vendor" / "v41-tokenizer" / "tokenizer.json"))
    phrase = tokenizer.encode("Research note. An experiment should report the data source, sample size, and measurement uncertainty.\n").ids

    def repeat(n: int, offset: int = 0) -> list[int]:
        return (phrase * ((n + offset) // len(phrase) + 1))[offset : offset + n]

    prefix = repeat(args.shared_tokens)

    def make(i: int) -> list[int]:
        n = args.prompt_tokens - args.shared_tokens
        # A unique initial token in the suffix makes the intended shared boundary explicit.
        tail = [5000 + i % 20000] if n else []
        return prefix + tail + repeat(n - len(tail), i % len(phrase))

    return make


async def benchmark(args: argparse.Namespace) -> int:
    new_prompt = prompts(args)
    key = os.getenv("DEEPINFER_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with httpx.AsyncClient(
        base_url=args.url.rstrip("/"),
        headers=headers,
        timeout=args.timeout,
        trust_env=False,
        limits=httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency),
    ) as client:
        model = (await client.get("/v1/models")).raise_for_status().json()["data"][0]["id"]
        if model.endswith("-fixture") and not args.allow_fixture:
            raise ValueError("Refusing to report test fixture results. Pass --allow-fixture only for transport testing.")

        async def run(i: int) -> Sample:
            body = {
                "model": model,
                "prompt": new_prompt(i),
                "max_tokens": args.max_tokens,
                "temperature": 0,
                "seed": 42,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            first = finish = usage = None
            start = time.perf_counter()
            done = False
            async with client.stream("POST", "/v1/completions", json=body) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    item = json.loads(data)
                    if item.get("error"):
                        raise ValueError(item["error"]["code"])
                    if item.get("usage"):
                        usage = item["usage"]
                    for choice in item.get("choices", []):
                        if choice.get("text") and first is None:
                            first = time.perf_counter()
                        finish = choice.get("finish_reason") or finish
            end = time.perf_counter()
            if not done or not usage or finish not in ("stop", "length") or usage["prompt_tokens"] != args.prompt_tokens:
                raise ValueError("Invalid final SSE, finish or usage")
            if first is None:
                raise ValueError("No visible output")
            return Sample(
                end - start,
                first - start,
                usage["prompt_tokens"],
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                usage["completion_tokens"],
                finish,
            )

        for i in range(args.warmup):
            await run(10000 + i)
        todo = iter(range(args.requests))
        failures = []
        samples = []

        async def consume() -> None:
            for i in todo:
                try:
                    samples.append(await run(i))
                except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
                    failures.append(
                        {"index": i, "reason": type(exc).__name__, "status": getattr(getattr(exc, "response", None), "status_code", None)}
                    )

        start = time.perf_counter()
        await asyncio.gather(*(consume() for _ in range(min(args.requests, args.concurrency))))
        elapsed = time.perf_counter() - start
        result = {
            "model": model,
            "fixture": model.endswith("-fixture"),
            "concurrency": args.concurrency,
            "requests": args.requests,
            "warmup": args.warmup,
            "input_per_request": args.prompt_tokens,
            "requested_shared_tokens": args.shared_tokens,
            "output_limit": args.max_tokens,
            "failed": len(failures),
            "stats": summary(samples, elapsed),
        }
        print(json.dumps(result, indent=2, ensure_ascii=False))
        if args.output:
            with Path(args.output).open("x", encoding="utf8") as f:
                json.dump({**result, "failures": failures, "samples": [asdict(s) for s in samples]}, f, indent=2)
        return 1 if failures else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--requests", type=int, default=12)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--prompt-tokens", type=int, default=1024)
    p.add_argument("--shared-tokens", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--allow-fixture", action="store_true")
    p.add_argument("--output", help="Write a new JSON file. Existing files are never overwritten.")
    args = p.parse_args()
    if (
        min(args.requests, args.max_tokens, args.concurrency, args.timeout, args.prompt_tokens) <= 0
        or args.warmup < 0
        or not 0 <= args.shared_tokens <= args.prompt_tokens
    ):
        p.error("Invalid count or prefix length")
    if args.output and Path(args.output).exists():
        p.error("Output file already exists")
    return asyncio.run(benchmark(args))


if __name__ == "__main__":
    raise SystemExit(main())
