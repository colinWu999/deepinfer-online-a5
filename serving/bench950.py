# SPDX-License-Identifier: Apache-2.0
"""Synthetic one-token HTTP benchmark with rank and cache verification.

The default target is a dedicated DeepInfer prefill-only proxy. Use --normal
for a NORMAL server with DEEPINFER_NORMAL_PREFIX_CACHE=1. Its one-token
input throughput is reported separately from the dedicated prefill result.
The default request count is inferred from historical rounded rates. The
default client needs only httpx. The separate --suffix-mode records test
uses tokenizers with the bundled V4.1 vocabulary. Set DEEPINFER_API_KEY if required.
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
import secrets
import sys
import time
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

# DeepSeek V4.1 tokenizer IDs for the same English phrase as serving.bench.
PHRASE = (24265, 7155, 16, 1417, 6331, 1531, 2446, 270, 1499, 4688, 14, 6810, 3701, 14, 305, 11226, 18867, 603)
BLOCK = 128
REFERENCE = 941_842
VOCAB = Path(__file__).resolve().parent / "vendor" / "v41-tokenizer" / "tokenizer.json"
VOCAB_SHA256 = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
RECORD_PROMPT = "\n综合以上记录，判断服务状态。A 代表正常，B 代表降级，C 代表中断。仅回复一个字母："


def options(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--normal", action="store_true", help="Measure a NORMAL engine with prefix caching instead of a dedicated P")
    parser.add_argument("--cards", type=int, default=8, help="Expected number of engine ranks, one accelerator per rank")
    parser.add_argument("--prompt-tokens", type=int, default=100352)
    parser.add_argument("--shared-tokens", type=int, default=97280, help="Shared prefix aligned to 128-token blocks")
    parser.add_argument("--suffix-mode", choices=("phrase", "records"), default="phrase", help="Synthetic suffix after the shared prefix")
    parser.add_argument("--nonce", help="Replay the suffixes in a previous report using its 32 hex digits")
    parser.add_argument("--requests", type=int, default=1280, help="Closed-loop measured requests, excluding all warmup")
    parser.add_argument("--concurrency", type=int, default=256)
    parser.add_argument(
        "--client-pools",
        type=int,
        default=1,
        help="Partition the same HTTP connection budget across independent pools to reduce client-side scanning at high concurrency",
    )
    parser.add_argument("--warmup-batch", type=int, help="Concurrent requests per warmup round, defaults to 2 per card")
    parser.add_argument("--warmup-rounds", type=int, default=3, help="Minimum rounds before testing all-rank hot readiness")
    parser.add_argument("--max-warmup-rounds", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=600, help="Per-request deadline in seconds")
    parser.add_argument("--metrics-timeout", type=float, default=15, help="Seconds to wait for asynchronous per-rank reports")
    parser.add_argument("--stream", action="store_true", help="Measure first visible SSE text and complete response latency")
    parser.add_argument("--allow-fixture", action="store_true", help="Transport tests only, never eligible for performance comparison")
    parser.add_argument("--output", type=Path, help="New JSON report including per-request samples")
    args = parser.parse_args(argv)
    address = urlsplit(args.url)
    if address.scheme not in {"http", "https"} or not address.hostname or address.username is not None or address.query or address.fragment:
        parser.error("Expected an HTTP(S) endpoint without credentials or query string")
    if args.warmup_batch is None:
        args.warmup_batch = 2 * args.cards
    if not 1 <= args.cards <= args.warmup_batch or not 1 <= args.warmup_rounds <= args.max_warmup_rounds:
        parser.error("Expected a positive rank count, at least one warmup request per rank and ordered round bounds")
    if not 1 <= args.concurrency <= args.requests or not 0 <= args.shared_tokens < args.prompt_tokens <= 1_048_576:
        parser.error("Expected requests >= concurrency > 0 and 0 <= shared < prompt <= 1048576")
    if not 1 <= args.client_pools <= args.concurrency:
        parser.error("Expected 1 <= client pools <= concurrency")
    if args.shared_tokens % BLOCK:
        parser.error("Shared length must be a multiple of 128")
    if args.suffix_mode == "records" and args.prompt_tokens - args.shared_tokens < BLOCK:
        parser.error("Records need a suffix of at least 128 tokens for a complete entry and the final instruction")
    if args.nonce is not None and not re.fullmatch(r"[0-9a-fA-F]{32}", args.nonce):
        parser.error("Expected --nonce to contain exactly 32 hex digits")
    if not all(math.isfinite(v) and v > 0 for v in (args.timeout, args.metrics_timeout)):
        parser.error("Timeouts must be positive and finite")
    if args.output and (args.output.exists() or not args.output.parent.is_dir()):
        parser.error("Choose a new file in an existing output directory")
    return args


def _tokens(n: int, shift: int = 0) -> bytes:
    if not n:
        return b""
    rotated = PHRASE[shift:] + PHRASE[:shift]
    whole, extra = divmod(n, len(PHRASE))
    unit = b"".join(str(t).encode() + b"," for t in rotated)
    return unit * whole + b"".join(str(t).encode() + b"," for t in rotated[:extra])


@lru_cache(maxsize=1)
def _tokenizer(path: Path) -> Any:
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ValueError("Records require tokenizers from serving/requirements.txt") from exc
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != VOCAB_SHA256:
        raise ValueError("Missing or changed bundled V4.1 tokenizer.json")
    return Tokenizer.from_file(str(path))


class Records:
    """Generate complete, independently seeded records. Keep only serialized ID tails."""

    _services = ("billing", "search", "auth", "catalog", "router", "media", "indexer", "orders", "session", "reports")
    _regions = ("asia-east", "us-west", "eu-north", "asia-south", "us-east", "eu-west")
    _causes = (
        ("连接池耗尽", "增加连接上限", "connection pool exhausted", "raise pool limit"),
        ("索引构建滞后", "检查分片积压", "index build stalled", "inspect shard backlog"),
        ("跨区请求超时", "切换就近路由", "cross-region timeout", "prefer local routes"),
        ("消息重放过多", "检查消费位点", "message replay spike", "verify consumer offsets"),
        ("副本数不足", "扩容只读副本", "replica shortage", "add read replicas"),
        ("缓存命中率下降", "预热热点数据", "cache hit ratio dropped", "warm popular keys"),
        ("发布后错误增加", "回滚灰度版本", "errors after deployment", "roll back canary"),
        ("磁盘写入延迟", "迁移归档文件", "slow disk writes", "migrate archive files"),
    )

    def __init__(self, length: int, instruction: str = RECORD_PROMPT) -> None:
        self.tokenizer = _tokenizer(VOCAB)
        self.length = length
        self.prompt = self._ids(instruction)
        self.label = "\nLatency samples (ms):"
        self.reserve = len(self._ids(self.label)) + len(self.prompt)

    def _ids(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def _line(self, rng: random.Random) -> str:
        choose, rand = rng.choice, rng.randint
        svc, region = choose(self._services), choose(self._regions)
        clock = f"{rand(0, 23):02}:{rand(0, 59):02}:{rand(0, 59):02}"
        number = rand(100000, 999999)
        kind = rng.randrange(4)
        if kind == 0:
            cause, action, _, _ = choose(self._causes)
            status = choose(("等待复核", "正在排查", "已恢复", "持续观察", "转交运维"))
            return f"\n工单 {number} | {region}/{svc} | {cause}，建议{action}。{status}，最后更新 {clock}"
        if kind == 1:
            _, _, issue, fix = choose(self._causes)
            owner = choose(("SRE", "storage", "platform", "on-call", "network", "backend"))
            return f"\nINC-{number} {region}/{svc}: {issue}. Action: {fix}. Assigned to {owner} at {clock}"
        if kind == 2:
            verb = choose(("list", "delete", "fetch", "publish", "scan", "validate", "submit"))
            code = choose((200, 201, 204, 304, 404, 429, 500, 502, 503))
            return f"\n{clock}Z {region} trace={number:x} service={svc} op={verb} status={code} bytes={rand(0, 99999)} ms={rand(1, 999)}"
        p50 = rand(3, 92)
        return f"\nregion,service,requests,errors,p50_ms,p99_ms\n{region},{svc},{number},{rand(0, 499)},{p50},{rand(p50, 999)}"

    def tail(self, digest: bytes) -> bytes:
        rng = random.Random(int.from_bytes(digest, "big"))
        ids = []
        while True:
            line = self._ids(self._line(rng))
            if len(ids) + len(line) + self.reserve >= self.length:
                break
            ids.extend(line)
        # The bundled tokenizer gives each 1–3 digit integer, comma and
        # optional leading space one token. No truncation inside UTF-8 text.
        room = self.length - len(ids) - self.reserve
        sep = " " if room % 2 == 0 else ""
        samples = ",".join(str(rng.randint(1, 999)) for _ in range((room + 1) // 2))
        ids.extend(self._ids(self.label + sep + samples))
        ids.extend(self.prompt)
        if len(ids) != self.length:
            raise ValueError("Record suffix failed the exact V4.1 token count check")
        return b"," + json.dumps(ids, separators=(",", ":")).encode()[1:] + b"}"


@dataclass(frozen=True, slots=True)
class Payload:
    head: bytes
    marker: bytes
    tail: bytes

    def __len__(self) -> int:
        return len(self.head) + len(self.marker) + len(self.tail)

    async def chunks(self) -> AsyncIterator[bytes]:
        # HTTPX can reuse the large immutable prefix across every request.
        yield self.head
        yield self.marker
        yield self.tail


class Prompts:
    """Encode JSON once. Each measured and warmup request uses a distinct suffix."""

    def __init__(self, args: argparse.Namespace, model: str, nonce: bytes, *, limit: int = 1, instruction: str = RECORD_PROMPT) -> None:
        settings = {"model": model, "max_tokens": limit, "temperature": 0, "seed": 42, "stream": args.stream}
        if args.stream:
            settings["stream_options"] = {"include_usage": True}
        self.head = json.dumps(settings, separators=(",", ":")).encode()[:-1] + b',"prompt":[' + _tokens(args.shared_tokens)
        length = args.prompt_tokens - args.shared_tokens
        self.markers = min(6, length)
        self.nonce = nonce
        self.offset = int.from_bytes(nonce, "big") % 20000
        if args.requests + args.warmup_batch * args.max_warmup_rounds > 20000 and length < 3:
            raise ValueError("Use a longer suffix for this many requests")
        self.ends = []
        self.records = Records(length - self.markers, instruction) if args.suffix_mode == "records" else None
        if self.records is None:
            for i in range(len(PHRASE)):
                tail = _tokens(length - self.markers, i)
                self.ends.append((b"," + tail[:-1] if tail else b"") + b"]}")

    def make(self, index: int) -> Payload:
        # First token disambiguates each adjacent suffix. Independent nonces
        # avoid stale matches when repeating sweeps on the same running P.
        digest = hashlib.blake2s(index.to_bytes(8, "big"), key=self.nonce).digest()
        markers = [(index + self.offset) % 20000]
        markers.extend(int.from_bytes(digest[i : i + 4], "little") % 20000 for i in range(0, 4 * (self.markers - 1), 4))
        marker = b",".join(str(5000 + t).encode() for t in markers)
        tail = self.records.tail(digest) if self.records else self.ends[index % len(PHRASE)]
        return Payload(self.head, marker, tail)


@dataclass(slots=True)
class Sample:
    index: int
    start_s: float
    duration_s: float
    ttft_s: float | None = None
    cached: int | None = None
    finish: str | None = None
    failure: str | None = None


class InvalidReply(ValueError):
    pass


def _check_usage(args: argparse.Namespace, usage: Any) -> int:
    if not isinstance(usage, dict):
        raise InvalidReply("missing_usage")
    for field, expected in (("prompt_tokens", args.prompt_tokens), ("completion_tokens", 1), ("total_tokens", args.prompt_tokens + 1)):
        if type(usage.get(field)) is not int or usage[field] != expected:
            raise InvalidReply("invalid_" + field)
    details = usage.get("prompt_tokens_details")
    hit = details.get("cached_tokens") if isinstance(details, dict) else None
    if type(hit) is not int or hit < 0 or hit > args.prompt_tokens or hit % BLOCK:
        raise InvalidReply("invalid_cached_tokens")
    return hit


async def _read(args: argparse.Namespace, resp: httpx.Response, started: float) -> tuple[float, float | None, int, str]:
    if resp.status_code != 200:
        raise InvalidReply(f"http_{resp.status_code}")
    visible = False
    first = usage = finish = None

    def frame(item: Any) -> None:
        nonlocal visible, first, finish, usage
        if not isinstance(item, dict) or item.get("error"):
            raise InvalidReply("api_error")
        choices = item.get("choices")
        if not isinstance(choices, list) or len(choices) > 1 or usage is not None:
            raise InvalidReply("invalid_frame")
        for choice in choices:
            if not isinstance(choice, dict) or choice.get("index") != 0 or finish is not None:
                raise InvalidReply("invalid_choice")
            text = choice.get("text")
            if not isinstance(text, str):
                raise InvalidReply("invalid_text")
            if text and not visible:
                visible = True
                if args.stream:
                    first = time.perf_counter() - started
            finish = choice.get("finish_reason")
        usage = item.get("usage")

    if args.stream:
        done = None
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            if done is not None:
                raise InvalidReply("data_after_done")
            data = line[5:].strip()
            if data == "[DONE]":
                # Drain the final HTTP chunk before releasing the request.
                # Breaking here can force HTTPX to close a reusable socket.
                done = time.perf_counter()
                continue
            frame(json.loads(data))
        if done is None:
            raise InvalidReply("missing_done")
        end = done
    else:
        data = await resp.aread()
        end = time.perf_counter()
        frame(json.loads(data))
    if finish not in ("stop", "length"):
        raise InvalidReply("missing_finish")
    if not visible:
        raise InvalidReply("no_visible_text")
    return end - started, first, _check_usage(args, usage), finish


Senders = httpx.AsyncClient | tuple[httpx.AsyncClient, ...]


async def batch(client: Senders, args: argparse.Namespace, bodies: list[Payload], concurrency: int) -> tuple[list[Sample], float, int]:
    pools = client if isinstance(client, tuple) else (client,)
    todo = iter(enumerate(bodies))
    samples = []
    active = peak = 0

    async def consume(slot: int) -> None:
        nonlocal active, peak
        # Pin the worker, not the request. The next free worker always gets
        # the next payload, exactly as with one shared HTTP connection pool.
        sender = pools[slot % len(pools)]
        for index, body in todo:
            active += 1
            peak = max(peak, active)
            start = time.perf_counter()
            try:
                headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
                async with (
                    asyncio.timeout(args.timeout),
                    sender.stream("POST", "/v1/completions", headers=headers, content=body.chunks()) as resp,
                ):
                    duration, ttft, cached, finish = await _read(args, resp, start)
                samples.append(Sample(index, start - epoch, duration, ttft, cached, finish))
            except (TimeoutError, httpx.HTTPError, ValueError) as exc:
                reason = str(exc) if isinstance(exc, InvalidReply) else type(exc).__name__
                samples.append(Sample(index, start - epoch, time.perf_counter() - start, failure=reason))
            finally:
                active -= 1

    epoch = time.perf_counter()
    await asyncio.gather(*(consume(i) for i in range(min(concurrency, len(bodies)))))
    return samples, time.perf_counter() - epoch, peak


def latency(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    values = sorted(x * 1000 for x in values)
    result = {"mean": sum(values) / len(values)}
    for q in (50, 95, 99):
        pos = (len(values) - 1) * q / 100
        i = int(pos)
        result[f"p{q}"] = values[i] + (values[math.ceil(pos)] - values[i]) * (pos - i)
    return result


def summary(samples: list[Sample], elapsed: float, args: argparse.Namespace) -> dict:
    ok = [x for x in samples if not x.failure]
    n = len(ok)
    tokens = n * args.prompt_tokens
    cached = sum(x.cached for x in ok)
    return {
        "succeeded": n,
        "failed": len(samples) - n,
        "failure_reasons": dict(Counter(x.failure for x in samples if x.failure)),
        "finish_reasons": dict(Counter(x.finish for x in ok)),
        "elapsed_s": elapsed,
        "requests_per_s": n / elapsed,
        "input_tokens": tokens,
        "cached_tokens": cached,
        "input_uncached_tokens": tokens - cached,
        "output_tokens": n,
        "cache_fraction": cached / tokens if n else None,
        "cached_tokens_histogram": dict(Counter(str(x.cached) for x in ok)),
        "input_including_cache_per_s": tokens / elapsed,
        "input_including_cache_per_s_per_card": tokens / elapsed / args.cards,
        "input_uncached_per_s": (tokens - cached) / elapsed,
        "input_uncached_per_s_per_card": (tokens - cached) / elapsed / args.cards,
        "output_per_s": n / elapsed,
        "ttft_ms": latency([x.ttft_s for x in ok if x.ttft_s is not None]),
        "e2e_ms": latency([x.duration_s for x in ok]),
    }


def ranks(metrics: str, cards: int, normal: bool = False, counter: str = "kv_requests", *, require_all: bool = False) -> list[int]:
    rows: dict[int, dict[str, int]] = {}
    target = "normal" if normal else "prefill"
    for line in metrics.splitlines():
        if not line.startswith("deepinfer_rank{"):
            continue
        label, value = line.split("}", 1)
        keys = dict(re.findall(r'(\w+)="([^"]*)"', label))
        if keys["role"] in {"normal", "prefill", "decode"} and keys["role"] != target:
            expected = "a NORMAL server" if normal else "a dedicated prefill-only proxy"
            raise ValueError(f"Expected {expected}, found another engine role")
        if keys["role"] == target:
            row = rows.setdefault(int(keys["rank"]), {})
            if keys["field"] == counter:
                count = float(value.split()[0])
                if not count.is_integer() or count < 0 or counter in row:
                    raise ValueError("Invalid rank counter")
                row[keys["field"]] = int(count)
    if set(rows) != set(range(cards)):
        raise ValueError(f"Expected one {target} rank per configured card in /metrics")
    # KV counters may appear lazily upon the first lookup/restore. Optional
    # timing metrics need an explicit reading on every rank, including zeros.
    if require_all and any(counter not in row for row in rows.values()):
        raise ValueError("Missing rank counter")
    return [rows[i].get(counter, 0) for i in range(cards)]


def _eplb_counters(metrics: str, args: argparse.Namespace) -> dict[str, list[int]] | None:
    """Older services and workers with timing disabled do not publish these counters."""
    if 'field="eplb_rearrangements"' not in metrics:
        return None
    try:
        return {
            name: ranks(metrics, args.cards, args.normal, f"eplb_{name}", require_all=True) for name in ("rearrangements", "rearrange_us")
        }
    except (ValueError, IndexError):
        return None


@dataclass(slots=True)
class RankSnapshot:
    requests: list[int]
    restored: list[int]
    eplb: dict[str, list[int]] | None = None

    def change(self, baseline: RankSnapshot) -> RankSnapshot:
        def difference(after: list[int], before: list[int]) -> list[int]:
            return [b - a for a, b in zip(before, after, strict=True)]

        eplb = None
        if self.eplb is not None and baseline.eplb is not None:
            eplb = {key: difference(values, baseline.eplb[key]) for key, values in self.eplb.items()}
            if any(value < 0 for values in eplb.values() for value in values):
                eplb = None
        return RankSnapshot(difference(self.requests, baseline.requests), difference(self.restored, baseline.restored), eplb)


async def snapshot(
    client: httpx.AsyncClient, args: argparse.Namespace, baseline: RankSnapshot | None = None, count: int = 0, hits: int = 0
) -> RankSnapshot:
    try:
        async with asyncio.timeout(args.metrics_timeout):
            while True:
                response = (await client.get("/metrics")).raise_for_status()
                now = RankSnapshot(
                    ranks(response.text, args.cards, args.normal),
                    ranks(response.text, args.cards, True, "kv_hit_tokens") if args.normal else [],
                    _eplb_counters(response.text, args),
                )
                if baseline is None:
                    return now
                # NORMAL records lookup and post-schedule restoration at different times.
                delta = now.change(baseline)
                if sum(delta.requests) >= count and (not args.normal or sum(delta.restored) >= hits):
                    return now
                await asyncio.sleep(0.25)
    except TimeoutError as exc:
        hint = " Check kv_hit_tokens and DEEPINFER_NORMAL_PREFIX_CACHE=1 on the server." if args.normal else ""
        raise ValueError("Timed out verifying per-rank kv_requests in /metrics." + hint) from exc


async def deployment(client: httpx.AsyncClient, normal: bool) -> tuple[str, str]:
    ready = (await client.get("/ready")).raise_for_status()
    uid = ready.headers.get("X-DeepInfer-Deployment")
    if ready.json().get("status") != "ready":
        raise ValueError("No ready DeepInfer deployment")
    if not normal and not uid:
        raise ValueError("Expected a dedicated prefill-only proxy. Use --normal for a NORMAL server")
    item = (await client.get("/v1/models")).raise_for_status().json()["data"][0]
    if normal:
        # NORMAL has no P/D deployment header. Check its startup stamp and
        # model identity alongside the exact role and rank counter deltas.
        created = item.get("created")
        if type(created) is not int or created <= 0:
            raise ValueError("Missing NORMAL server startup timestamp")
        uid = f"normal:{created}"
    if not isinstance(item["id"], str) or not item["id"]:
        raise ValueError("Expected a model name")
    return uid, item["id"]


async def evaluate(client: Senders, args: argparse.Namespace, report: dict) -> None:
    senders = client
    if isinstance(client, tuple):
        client = client[0]
    uid, model = await deployment(client, args.normal)
    fixture = model.endswith("-fixture")
    if fixture and not args.allow_fixture:
        raise ValueError("Refusing fixture performance results. Use --allow-fixture for transport tests only")
    nonce = bytes.fromhex(args.nonce) if args.nonce else secrets.token_bytes(16)
    prepared = time.perf_counter()
    prompts = Prompts(args, model, nonce)
    # Build the measured suffixes before warming connections or reading
    # counters. Only a single copy of the 97K-token prefix is kept.
    bodies = [prompts.make(i) for i in range(args.requests)]
    digest = hashlib.sha256()
    for body in bodies:
        digest.update(body.marker)
        digest.update(body.tail)
    report.update(
        mode="normal" if args.normal else "prefill",
        dedicated_prefill=not args.normal,
        model=model,
        fixture=fixture,
        deployment=uid,
        nonce=nonce.hex(),
        suffix_mode=args.suffix_mode,
        suffix_tokens=args.prompt_tokens - args.shared_tokens,
        marker_tokens=prompts.markers,
        measured_suffix_sha256=digest.hexdigest(),
        preparation_s=time.perf_counter() - prepared,
        workload="Synthetic V4.1 token IDs with randomized suffixes, closed-loop concurrency",
        throughput_window="All measured HTTP calls including failures and drain, excluding preparation, warmup and metrics",
        cards=args.cards,
        requests=args.requests,
        concurrency=args.concurrency,
        client_pools=len(senders) if isinstance(senders, tuple) else 1,
        input_per_request=args.prompt_tokens,
        requested_shared_tokens=args.shared_tokens,
        target_cache_fraction=args.shared_tokens / args.prompt_tokens,
        output_limit=1,
        temperature=0,
        seed=42,
        timeout_s=args.timeout,
        warmup_batch=args.warmup_batch,
        minimum_warmup_rounds=args.warmup_rounds,
        maximum_warmup_rounds=args.max_warmup_rounds,
        stream=args.stream,
        timing="HTTP start to first nonempty SSE text and DONE" if args.stream else "HTTP start to complete JSON body. TTFT unavailable",
        warmup=[],
    )
    if prompts.records:
        report.update(
            workload="Independent synthetic suffix sensitivity test with bilingual tickets, logs and CSV metrics. No article dataset.",
            records_tokenizer_sha256=VOCAB_SHA256,
            records_instruction=RECORD_PROMPT.strip(),
            records_version=1,
        )
    before = await snapshot(client, args)
    for round_id in range(args.max_warmup_rounds):
        offset = args.requests + round_id * args.warmup_batch
        warm = [prompts.make(offset + i) for i in range(args.warmup_batch)]
        samples, seconds, peak = await batch(senders, args, warm, len(warm))
        stats = summary(samples, seconds, args)
        entry = {"round": round_id + 1, "peak_inflight": peak, "stats": stats}
        report["warmup"].append(entry)
        if stats["failed"]:
            raise ValueError("Warmup failed, inspect warmup failure_reasons")
        after = await snapshot(client, args, before, len(warm), stats["cached_tokens"])
        delta = after.change(before)
        entry["requests_by_rank"] = delta.requests
        if args.normal:
            entry["restored_tokens_by_rank"] = delta.restored
        print(
            f"Warmup {round_id + 1}: {delta.requests} requests by rank, {stats['cache_fraction']:.3%} cached",
            file=sys.stderr,
            flush=True,
        )
        if min(delta.requests) < 0 or sum(delta.requests) != len(warm):
            raise ValueError("Warmup rank counters changed unexpectedly. Drain unrelated traffic and retry")
        before = after
        hot = all(x.cached == args.shared_tokens for x in samples)
        if args.normal:
            if min(delta.restored) < 0 or sum(delta.restored) != stats["cached_tokens"]:
                raise ValueError("Warmup kv_hit_tokens differs from reported usage")
            if hot and delta.restored != [n * args.shared_tokens for n in delta.requests]:
                raise ValueError("Warmup kv_hit_tokens differs from requested shared prefix per rank")
        if round_id + 1 >= args.warmup_rounds and min(delta.requests) > 0 and hot:
            break
    else:
        raise ValueError("Could not verify full requested cache hits on every rank in the same warmup round")
    if await deployment(client, args.normal) != (uid, model):
        raise ValueError("Deployment changed during warmup")
    # Exclude model lookup, encoding, warmup, metric polling and writing JSON.
    print(f"Measuring {args.requests} requests with {args.concurrency} HTTP clients", file=sys.stderr, flush=True)
    samples, seconds, peak = await batch(senders, args, bodies, args.concurrency)
    stats = summary(samples, seconds, args)
    report.update(stats=stats, peak_inflight=peak, samples=[asdict(s) for s in samples])
    after = await snapshot(client, args, before, stats["succeeded"], stats["cached_tokens"])
    delta = after.change(before)
    report["requests_by_rank"] = delta.requests
    checks = {
        "same_deployment": await deployment(client, args.normal) == (uid, model),
        "zero_failures": stats["succeeded"] == args.requests and not stats["failed"],
        "observed_concurrency": peak == args.concurrency,
        "all_cards_measured": min(delta.requests) > 0 and sum(delta.requests) == args.requests,
        "actual_cache_hits": all(s.cached == args.shared_tokens for s in samples),
    }
    if args.normal:
        report["restored_tokens_by_rank"] = delta.restored
        checks["restored_hit_tokens"] = sum(delta.restored) == stats["cached_tokens"] and delta.restored == [
            n * args.shared_tokens for n in delta.requests
        ]
    report["checks"] = checks
    if checks["same_deployment"] and delta.eplb is not None:
        # Only the final warmup and measured snapshots bound this interval.
        # Each EP group records on its leader, so sum across ranks once.
        report["eplb"] = {
            **{key: sum(values) for key, values in delta.eplb.items()},
            **{f"{key}_by_rank": values for key, values in delta.eplb.items()},
        }
    report["passed"] = all(checks.values())
    shape = (args.cards, args.prompt_tokens, args.shared_tokens, args.requests, args.concurrency)
    if args.normal:
        report["normal_scope"] = "NORMAL engine, max_tokens=1. This run does not isolate a dedicated prefill service."
        if report["passed"] and not fixture:
            report["normal_input_including_cache_per_s_per_card"] = stats["input_including_cache_per_s_per_card"]
            report["normal_input_uncached_per_s_per_card"] = stats["input_uncached_per_s_per_card"]
    elif report["passed"] and not fixture and args.suffix_mode == "phrase" and shape == (8, 100352, 97280, 1280, 256):
        per_card = stats["input_including_cache_per_s_per_card"]
        report["synthetic_comparison"] = {
            "article_per_card": REFERENCE,
            "ratio": per_card / REFERENCE,
            "at_least_reference": per_card >= REFERENCE,
        }


async def benchmark(args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None = None) -> int:
    key = os.getenv("DEEPINFER_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    limit = max(args.concurrency, args.warmup_batch)
    report: dict[str, Any] = {"passed": False}
    try:
        async with AsyncExitStack() as stack:
            clients = []
            for i in range(args.client_pools):
                # Exactly the number of workers assigned to this pool in
                # the larger phase, including an uneven final group.
                slots = (limit + args.client_pools - 1 - i) // args.client_pools
                client = httpx.AsyncClient(
                    base_url=args.url.rstrip("/"),
                    timeout=args.timeout,
                    headers=headers,
                    limits=httpx.Limits(max_connections=slots, max_keepalive_connections=slots),
                    transport=transport,
                    trust_env=False,
                )
                clients.append(await stack.enter_async_context(client))
            # Workers publish rank counters once per second, and the P proxy
            # samples those counters asynchronously. A smoke request just
            # before the benchmark can still be outside the initial snapshot.
            # Wait outside the timed window, retaining all strict delta checks.
            if transport is None:
                await asyncio.sleep(2.25)
            await evaluate(clients[0] if len(clients) == 1 else tuple(clients), args, report)
    except (ValueError, KeyError, IndexError, TypeError, TimeoutError, httpx.HTTPError) as exc:
        # Never echo remote response bodies or authentication headers.
        report["error"] = str(exc) if type(exc) is ValueError else type(exc).__name__
    if args.output:
        with args.output.open("x", encoding="utf8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(benchmark(options())))
