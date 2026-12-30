# SPDX-License-Identifier: Apache-2.0
"""Measure short and long synthetic chat tasks separately on a single NORMAL server.

python -m serving.bench_mixed950 --profile both --output normal.json

Set DEEPINFER_API_KEY if required. The only client dependency is httpx.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx


class Invalid(Exception):
    """A safe diagnostic. Never include request headers or raw remote errors."""


def options(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--profile", choices=("short", "long", "both"), default="both")
    p.add_argument("--short-rows", type=int, default=6, help="Table rows for short prompts (default 6)")
    p.add_argument("--long-rows", type=int, default=256, help="Table rows for long prompts (default 256)")
    p.add_argument("--cards", type=int, default=8, help="Expected NORMAL ranks, one card each (default 8)")
    p.add_argument("--concurrency", type=int, default=8, help="Closed-loop client limit (default 8)")
    p.add_argument("--requests", type=int, default=32, help="Measured requests per round per profile (default 32)")
    p.add_argument("--warmup", type=int, default=8, help="Untimed requests before each profile (default 8)")
    p.add_argument("--repeat", "--repeats", type=int, default=3, help="Identical measured rounds per profile (default 3)")
    p.add_argument("--seed", type=int, default=42, help="Task generator and model seed (default 42)")
    p.add_argument("--max-tokens", type=int, default=256, help="Output cap, natural EOS allowed (default 256)")
    p.add_argument("--timeout", type=float, default=300, help="End-to-end deadline per request in seconds")
    p.add_argument("--allow-fixture", action="store_true", help="Local protocol checks only")
    p.add_argument("--output", type=Path, help="New JSON file including per-request samples")
    args = p.parse_args(argv)
    url = urlsplit(args.url)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None or url.query or url.fragment:
        p.error("Expected an HTTP(S) URL without credentials, query or fragment")
    if min(args.repeat, args.cards, args.short_rows, args.long_rows, args.concurrency) < 1 or args.concurrency > args.requests:
        p.error("Require positive counts and requests >= concurrency")
    if args.warmup < 0 or args.max_tokens < 2 or not 0 <= args.seed < 2**64 or not 0 < args.timeout < math.inf:
        p.error("Require warmup >= 0, max-tokens >= 2, unsigned 64-bit seed and finite positive timeout")
    if args.output and (args.output.exists() or not args.output.parent.is_dir()):
        p.error("Choose a new report file in an existing directory")
    return args


def payload(args: argparse.Namespace, model: str, profile: str, index: int, warmup: bool) -> bytes:
    """Keep the assignment and sampling fixed across repeats, vary each table."""
    rows = args.short_rows if profile == "short" else args.long_rows
    key = f"{args.seed}/{profile}/{'warm' if warmup else 'measure'}/{index}"
    rng = random.Random(key)
    lines = [
        f"请为运营会议撰写一份配送日报。案例编号 {rng.randrange(100000000, 999999999)}，以下均为模拟数据。",
        "各列依次是站点、订单总数、其中延迟的订单数、平均配送时长（分钟）。",
        "站点,订单,延迟,分钟",
    ]
    for i in range(rows):
        orders = rng.randint(150, 950)
        lines.append(f"S{i + 1:04d},{orders},{rng.randint(0, orders // 4)},{rng.randint(15, 84)}")
    lines.append(
        f"请选出延迟订单最多的{min(rows, 3)}个站点，列出编号和数字，分析可能的原因并给出两条明天可执行的建议。用中文分段作答，约180字。"
    )
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "\n".join(lines)}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "thinking": {"type": "disabled"},
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "temperature": 0,
    }
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()


async def server(client: httpx.AsyncClient, args: argparse.Namespace) -> dict:
    """NORMAL has no P/D deployment header. Check role, startup stamp and capacities."""
    if (await client.get("/ready")).raise_for_status().json().get("status") != "ready":
        raise Invalid("Server is not ready")
    item = (await client.get("/v1/models")).raise_for_status().json()["data"][0]
    model = item["id"]
    fixture = model.endswith("-fixture")
    if fixture and not args.allow_fixture:
        raise Invalid("Fixture detected. Use --allow-fixture only to test the client")
    # Per-rank counters are reported asynchronously, roughly once per second.
    for _ in range(12):
        metrics = (await client.get("/metrics")).raise_for_status().text
        ranks, blocks = set(), {}
        for line in metrics.splitlines():
            if not line.startswith("deepinfer_rank{"):
                continue
            labels, value = line.split("}", 1)
            keys = dict(re.findall(r'(\w+)="([^"]*)"', labels))
            if keys["role"] in {"prefill", "decode"}:
                raise Invalid("Expected a NORMAL endpoint, found a split deployment")
            if keys["role"] == "normal":
                rank = int(keys["rank"])
                ranks.add(rank)
                if keys["field"] == "block_capacity":
                    capacity = float(value.split()[0])
                    if not capacity.is_integer() or capacity <= 0:
                        raise Invalid("Missing usable KV capacity")
                    blocks[rank] = int(capacity)
        if ranks != set(range(args.cards)):
            raise Invalid("NORMAL rank count differs from --cards")
        if fixture or set(blocks) == ranks:
            return {"model": model, "created": item["created"], "fixture": fixture, "ranks": sorted(ranks), "block_capacity": blocks}
        await asyncio.sleep(0.25)
    raise Invalid("Native block_capacity did not appear on all NORMAL ranks")


def validate_usage(usage: Any, limit: int) -> None:
    if not isinstance(usage, dict):
        raise Invalid("missing_usage")
    prompt, output, total = (usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
    if any(type(x) is not int for x in (prompt, output, total)) or prompt < 1 or not 1 <= output <= limit or total != prompt + output:
        raise Invalid("invalid_usage")
    details = usage.get("prompt_tokens_details", {})
    hit = details.get("cached_tokens", 0) if isinstance(details, dict) else None
    if type(hit) is not int or not 0 <= hit <= prompt:
        raise Invalid("invalid_cache_count")


async def request(client: httpx.AsyncClient, args: argparse.Namespace, body: bytes, index: int, epoch: float) -> dict:
    rec: dict[str, Any] = {"index": index, "ok": False, "input_sha256": hashlib.sha256(body).hexdigest()}
    first = done = finish = usage = None
    parts = []
    start = time.perf_counter()
    rec["start_s"] = start - epoch
    try:
        async with (
            asyncio.timeout(args.timeout),
            client.stream("POST", "/v1/chat/completions", content=body, headers={"Content-Type": "application/json"}) as resp,
        ):
            rec["status"] = resp.status_code
            if resp.status_code != 200:
                raise Invalid(f"http_{resp.status_code}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                if done is not None:
                    raise Invalid("data_after_done")
                data = line[5:].strip()
                if data == "[DONE]":
                    done = time.perf_counter()
                    continue  # Drain the HTTP body so the connection can be reused.
                event = json.loads(data)
                if not isinstance(event, dict) or event.get("error"):
                    raise Invalid("sse_error")
                choices = event.get("choices")
                if not isinstance(choices, list) or len(choices) > 1 or usage is not None:
                    raise Invalid("invalid_frame")
                if choices:
                    choice = choices[0]
                    if finish is not None or choice["index"] != 0:
                        raise Invalid("unexpected_choice")
                    piece = choice["delta"].get("content", "")
                    if not isinstance(piece, str):
                        raise Invalid("invalid_content")
                    if piece:
                        if first is None:
                            first = time.perf_counter()
                        parts.append(piece)
                    finish = choice.get("finish_reason")
                if event.get("usage") is not None:
                    usage = event["usage"]
                    validate_usage(usage, args.max_tokens)
                    rec["usage"] = usage
        if done is None or finish not in ("length", "stop") or usage is None:
            raise Invalid("incomplete_stream")
        if first is None:
            raise Invalid("no_visible_text")
        text = "".join(parts)
        output = usage["completion_tokens"]
        rec.update(
            ok=True,
            finish=finish,
            text_preview=text[:160],
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            e2e_ms=(done - start) * 1000,
            ttft_ms=(first - start) * 1000,
            tpot_ms=(done - first) * 1000 / (output - 1) if output > 1 else None,
        )
    except (Invalid, TimeoutError, httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as exc:
        rec.update(failure=str(exc) if isinstance(exc, Invalid) else type(exc).__name__, e2e_ms=(time.perf_counter() - start) * 1000)
    return rec


def distribution(values: list[float]) -> dict | None:
    if not values:
        return None
    xs = sorted(values)
    result = {"count": len(xs), "mean": statistics.fmean(xs), "min": xs[0], "max": xs[-1]}
    for q in (50, 95, 99):
        x = (len(xs) - 1) * q / 100
        a, b = xs[int(x)], xs[math.ceil(x)]
        result[f"p{q}"] = a + (b - a) * (x - int(x))
    return result


def summary(records: list[dict], seconds: float, cards: int) -> dict:
    ok = [r for r in records if r["ok"]]
    prompts = [r["usage"]["prompt_tokens"] for r in ok]
    outputs = [r["usage"]["completion_tokens"] for r in ok]
    hits = [r["usage"].get("prompt_tokens_details", {}).get("cached_tokens") for r in ok]
    cached = sum(hits) if hits and None not in hits else None
    return {
        "elapsed_s": seconds,
        "succeeded": len(ok),
        "failed": len(records) - len(ok),
        "failures": dict(Counter(r["failure"] for r in records if not r["ok"])),
        "finish_reasons": dict(Counter(r["finish"] for r in ok)),
        "requests_per_s": len(ok) / seconds,
        "input_tokens": sum(prompts),
        "cached_tokens": cached,
        "cache_fraction": cached / sum(prompts) if cached is not None else None,
        "output_tokens": sum(outputs),
        "output_per_s": sum(outputs) / seconds,
        "output_per_s_per_card": sum(outputs) / seconds / cards,
        "prompt_lengths": distribution(prompts),
        "output_lengths": distribution(outputs),
        **{key: distribution([r[key] for r in ok if r[key] is not None]) for key in ("ttft_ms", "tpot_ms", "e2e_ms")},
    }


async def run_batch(client: httpx.AsyncClient, args: argparse.Namespace, bodies: list[bytes]) -> dict:
    tasks = iter(enumerate(bodies))
    samples = []

    async def consume() -> None:
        for index, body in tasks:
            samples.append(await request(client, args, body, index, start))

    start = time.perf_counter()
    await asyncio.gather(*(consume() for _ in range(min(args.concurrency, len(bodies)))))
    seconds = time.perf_counter() - start
    return {"stats": summary(samples, seconds, args.cards), "samples": sorted(samples, key=lambda s: s["index"])}


async def profile(client: httpx.AsyncClient, args: argparse.Namespace, report: dict, name: str) -> None:
    group: dict[str, Any] = {"rounds": []}
    report["profiles"][name] = group
    model = report["server"]["model"]
    bodies = [payload(args, model, name, i, False) for i in range(args.requests)]
    group["prompt_example"] = json.loads(bodies[0])["messages"][0]["content"]
    if args.warmup:
        warm = [payload(args, model, name, i, True) for i in range(args.warmup)]
        group["warmup"] = await run_batch(client, args, warm)
        if group["warmup"]["stats"]["failed"]:
            raise Invalid(f"{name} warmup failed")
    for i in range(args.repeat):
        result = await run_batch(client, args, bodies)
        group["rounds"].append(result)
        stats = result["stats"]
        detail = "fixture protocol check" if report["server"]["fixture"] else f"{stats['output_per_s']:.2f} output tokens/s"
        print(
            f"{name} {i + 1}/{args.repeat} | {stats['succeeded']}/{args.requests} succeeded | {detail}",
            file=sys.stderr,
            flush=True,
        )
    elapsed = sum(r["stats"]["elapsed_s"] for r in group["rounds"])
    group["aggregate"] = summary([s for r in group["rounds"] for s in r["samples"]], elapsed, args.cards)
    group["median_round_output_per_s"] = statistics.median(r["stats"]["output_per_s"] for r in group["rounds"])


async def benchmark(args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None = None) -> int:
    key = os.getenv("DEEPINFER_API_KEY")
    report: dict[str, Any] = {
        "passed": False,
        "settings": {k: v for k, v in vars(args).items() if k not in {"url", "output"}},
        "profiles": {},
        "timing": "TTFT to first nonempty content. TPOT from first content to DONE divided by actual output tokens minus one. "
        "Throughput uses successful usage over measured wall time including failed requests. Warmup is separate.",
    }
    try:
        async with httpx.AsyncClient(
            base_url=args.url.rstrip("/"),
            trust_env=False,
            timeout=args.timeout,
            headers={"Authorization": f"Bearer {key}"} if key else {},
            limits=httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency),
            transport=transport,
        ) as client:
            report["server"] = await server(client, args)
            for name in ("short", "long") if args.profile == "both" else (args.profile,):
                await profile(client, args, report, name)
                if await server(client, args) != report["server"]:
                    raise Invalid("Model, startup stamp or rank capacities changed during the benchmark")
            report["passed"] = all(not group["aggregate"]["failed"] for group in report["profiles"].values())
    except (Invalid, TimeoutError, httpx.HTTPError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        report["error"] = str(exc) if isinstance(exc, Invalid) else type(exc).__name__
    if args.output:
        with args.output.open("x", encoding="utf8") as file:
            json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
    brief = {
        name: {k: v for k, v in group.items() if k in {"aggregate", "median_round_output_per_s"}}
        for name, group in report["profiles"].items()
    }
    for name, group in report["profiles"].items():
        if "warmup" in group:
            brief[name]["warmup_stats"] = group["warmup"]["stats"]
    print(json.dumps({**report, "profiles": brief}, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(benchmark(options())))
