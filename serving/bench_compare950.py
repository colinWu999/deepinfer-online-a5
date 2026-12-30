# SPDX-License-Identifier: Apache-2.0
"""Run once per server, on the same host at different times, using the same served model name.

python -m serving.bench_compare950 --engine deepinfer --output deepinfer.json
python -m serving.bench_compare950 --engine vllm --output vllm.json --reference deepinfer.json

The default chat bodies are byte-identical to bench_mixed950. Try --thinking-style
effort on BOTH sides if needed. A vLLM-only template override changes the wire hash.
For prefill98 use the same --nonce and --suffix-mode on both servers. Authentication
comes from DEEPINFER_API_KEY or VLLM_API_KEY according to --engine.

For high concurrency, pass e.g. --client-processes 8 --concurrency 512 on
both runs. Requests, concurrency and warmup remain totals across processes.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import statistics
import sys
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from . import bench950 as single
from . import bench_mixed950 as mixed
from .bench_mixed950 import Invalid

PROMPT, SHARED = 100352, 97280
DECODE_TASK = "\n请依据上面的工单、指标和日志，写一份约 300 字的中文交班报告，列出三项需要优先处理的问题和相应依据、建议。\n交班报告\n一、"


def options(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", choices=("deepinfer", "vllm"), required=True)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", help="Served model ID, automatic if /v1/models advertises one model")
    p.add_argument("--profile", choices=("short", "long", "both", "prefill98", "decode98"), default="both")
    p.add_argument(
        "--thinking-style",
        choices=("thinking", "effort", "template", "template-thinking", "server"),
        default="thinking",
        help="Send thinking.type=disabled, reasoning_effort=none, template enable_thinking=false, template thinking=false or no override",
    )
    p.add_argument("--short-rows", type=int, default=6)
    p.add_argument("--long-rows", type=int, default=256)
    p.add_argument("--cards", type=int, default=8, help="Declared accelerator count, not verified by OpenAI APIs")
    p.add_argument("--requests", type=int, default=32, help="Measured requests per profile per round")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--client-processes", type=int, default=1, help="Independent HTTP event loops sharing total concurrency evenly")
    p.add_argument("--warmup", type=int, default=8, help="Excluded requests per profile before the first round")
    p.add_argument("--repeat", "--repeats", type=int, default=3)
    p.add_argument("--max-tokens", type=int, help="Chat cap defaults to 256. prefill98 requires 1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--nonce", help="98K profiles only, 32 hexadecimal digits. Defaults to a deterministic value")
    p.add_argument("--suffix-mode", choices=("phrase", "records"))
    p.add_argument("--stream", action="store_true", help="Stream prefill98 completions. Chat always streams")
    p.add_argument("--fresh-connections", action="store_true", help="Start each HTTP request on a new connection on both engines")
    p.add_argument("--reference", type=Path, help="Audit input hashes and token counts against a previous full JSON report")
    p.add_argument("--allow-fixture", action="store_true", help="Local protocol checks only")
    p.add_argument("--output", type=Path, help="New JSON report including per-request samples. Otherwise print the full report")
    args = p.parse_args(argv)
    url = urlsplit(args.url)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None or url.fragment or url.query:
        p.error("Expected an HTTP(S) endpoint without credentials, query or fragment")
    if min(args.concurrency, args.cards, args.short_rows, args.long_rows, args.repeat) < 1 or args.concurrency > args.requests:
        p.error("Require positive counts and requests >= concurrency")
    if args.warmup < 0 or not 0 < args.timeout < math.inf or not 0 <= args.seed < 2**64:
        p.error("Require warmup >= 0, positive timeout and unsigned 64-bit seed")
    if args.client_processes < 1 or args.concurrency % args.client_processes:
        p.error("Require positive --client-processes evenly dividing --concurrency")
    if 0 < args.warmup < args.client_processes:
        p.error("Use --warmup 0 or at least one warmup request per client process")
    if args.output and (args.output.exists() or not args.output.parent.is_dir()):
        p.error("Choose a new report file in an existing directory")
    if args.reference and not args.reference.is_file():
        p.error("Reference report does not exist")
    decode = args.profile == "decode98"
    args.suffix_mode = args.suffix_mode or ("records" if decode else "phrase")
    if args.profile in ("prefill98", "decode98"):
        if args.seed != 42 or args.thinking_style != "thinking":
            p.error("98K profiles use seed=42 without chat settings")
        if not decode and args.max_tokens not in (1, None):
            p.error("prefill98 uses bench950 max_tokens=1 and seed=42 without chat settings")
        if args.nonce is None:
            args.nonce = hashlib.sha256(f"bench_compare950/{args.profile}/v1".encode()).hexdigest()[:32]
        if not re.fullmatch("[0-9a-fA-F]{32}", args.nonce):
            p.error("Expected --nonce to contain exactly 32 hex digits")
        args.nonce = args.nonce.lower()
        if decode:
            args.stream = True
            if args.max_tokens is None:
                args.max_tokens = 96
            if args.suffix_mode != "records" or args.max_tokens < 2:
                p.error("decode98 requires records and max_tokens >= 2")
        else:
            args.max_tokens = 1
    else:
        if args.nonce is not None or args.suffix_mode != "phrase":
            p.error("Nonce and suffix controls apply only to prefill98")
        if args.thinking_style.startswith("template") and args.engine != "vllm":
            p.error("DeepInfer does not accept chat_template_kwargs")
        args.stream = True
        if args.max_tokens is None:
            args.max_tokens = 256
        if args.max_tokens < 2:
            p.error("Chat requires max_tokens >= 2")
    return args


@dataclass(frozen=True, slots=True)
class Input:
    body: bytes | single.Payload
    input_sha256: str
    base_input_sha256: str


def chat_input(args: argparse.Namespace, model: str, profile: str, i: int, warm: bool) -> Input:
    original = mixed.payload(args, model, profile, i, warm)
    digest = hashlib.sha256(original).hexdigest()
    if args.thinking_style == "thinking":
        return Input(original, digest, digest)
    data = json.loads(original)
    del data["thinking"]
    if args.thinking_style == "effort":
        data["reasoning_effort"] = "none"
    elif args.thinking_style.startswith("template"):
        key = "enable_thinking" if args.thinking_style == "template" else "thinking"
        data["chat_template_kwargs"] = {key: False}
    body = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode()
    return Input(body, hashlib.sha256(body).hexdigest(), digest)


def prepare(args: argparse.Namespace, model: str, name: str) -> tuple[list[Input], list[list[Input]]]:
    if name not in ("prefill98", "decode98"):
        warm = [chat_input(args, model, name, i, True) for i in range(args.warmup)]
        batch = [chat_input(args, model, name, i, False) for i in range(args.requests)]
        return warm, [batch] * args.repeat
    settings = argparse.Namespace(
        prompt_tokens=PROMPT,
        shared_tokens=SHARED,
        stream=args.stream,
        suffix_mode=args.suffix_mode,
        requests=args.requests * args.repeat,
        warmup_batch=args.warmup,
        max_warmup_rounds=1,
    )
    prompts = single.Prompts(
        settings,
        model,
        bytes.fromhex(args.nonce),
        limit=args.max_tokens,
        instruction=DECODE_TASK if name == "decode98" else single.RECORD_PROMPT,
    )
    prefix = hashlib.sha256(prompts.head)

    def generate(index: int) -> Input:
        payload = prompts.make(index)
        h = prefix.copy()
        h.update(payload.marker)
        h.update(payload.tail)
        return Input(payload, h.hexdigest(), h.hexdigest())

    # The shared prompt stays immutable and every suffix is distinct across rounds.
    warm = [generate(settings.requests + i) for i in range(args.warmup)]
    return warm, [[generate(r * args.requests + i) for i in range(args.requests)] for r in range(args.repeat)]


async def server(client: httpx.AsyncClient, args: argparse.Namespace) -> dict:
    items = (await client.get("/v1/models")).raise_for_status().json()["data"]
    found = [item for item in items if args.model is None or item["id"] == args.model]
    if len(found) != 1 or not isinstance(found[0]["id"], str) or not found[0]["id"]:
        raise Invalid("Choose a single advertised model with --model")
    model = found[0]["id"]
    fixture = model.endswith("-fixture")
    if fixture and not args.allow_fixture:
        raise Invalid("Fixture detected. Use --allow-fixture for protocol tests only")
    # /v1/models is common to both APIs. A dynamic model-card creation time
    # is not a stable deployment ID across arbitrary OpenAI servers.
    return {"model": model, "fixture": fixture}


def read_usage(rec: dict, usage: dict, args: argparse.Namespace) -> None:
    if not isinstance(usage, dict):
        raise Invalid("invalid_usage")
    details = usage.get("prompt_tokens_details")
    output = usage.get("completion_tokens_details")
    if (details is not None and not isinstance(details, dict)) or (output is not None and not isinstance(output, dict)):
        raise Invalid("invalid_usage_details")
    hit = (details or {}).get("cached_tokens")
    # A missing cache field has no numerical meaning. Validate the actual
    # token totals with the same function as bench_mixed950.
    mixed.validate_usage({**usage, "prompt_tokens_details": {} if hit is None else {"cached_tokens": hit}}, args.max_tokens)
    if args.profile in ("prefill98", "decode98") and usage["prompt_tokens"] != PROMPT:
        raise Invalid("invalid_prompt_tokens")
    reasoning = (output or {}).get("reasoning_tokens")
    if reasoning is not None and (type(reasoning) is not int or not 0 <= reasoning <= usage["completion_tokens"]):
        raise Invalid("invalid_reasoning_tokens")
    rec.update(usage=usage, cached_tokens=hit, reasoning_tokens=reasoning)
    if reasoning:
        rec["unexpected_reasoning"] = True


async def request(client: httpx.AsyncClient, args: argparse.Namespace, item: Input, index: int, epoch: float) -> dict:
    prefill = args.profile in ("prefill98", "decode98")
    path = "/v1/completions" if prefill else "/v1/chat/completions"
    rec: dict[str, Any] = {
        "index": index,
        "ok": False,
        "input_sha256": item.input_sha256,
        "base_input_sha256": item.base_input_sha256,
        "usage": None,
        "cached_tokens": None,
        "unexpected_reasoning": False,
        "reasoning_chars": 0,
        "finish": None,
    }
    content = item.body if isinstance(item.body, bytes) else item.body.chunks()
    headers = {"Content-Type": "application/json", "Content-Length": str(len(item.body))}
    first = done = None
    parts = []

    def frame(event: Any) -> None:
        nonlocal first
        if not isinstance(event, dict) or event.get("error"):
            raise Invalid("api_error")
        choices = event.get("choices")
        if not isinstance(choices, list) or len(choices) > 1 or rec["usage"] is not None:
            raise Invalid("invalid_frame")
        if choices:
            choice = choices[0]
            if rec["finish"] is not None or choice["index"] != 0:
                raise Invalid("unexpected_choice")
            delta = choice if prefill else choice["delta"]
            for key in ("reasoning_content", "reasoning"):
                if delta.get(key):
                    rec["unexpected_reasoning"] = True
                    rec["reasoning_chars"] += len(delta[key])
            piece = delta.get("text" if prefill else "content")
            if piece is not None and not isinstance(piece, str):
                raise Invalid("invalid_content")
            if piece:
                if first is None and args.stream:
                    first = time.perf_counter()
                parts.append(piece)
            rec["finish"] = choice.get("finish_reason")
            if choice.get("stop_reason") is not None:
                rec["stop_reason"] = choice["stop_reason"]
        if event.get("usage") is not None:
            read_usage(rec, event["usage"], args)

    start = time.perf_counter()
    rec["start_s"] = start - epoch
    try:
        async with asyncio.timeout(args.timeout), client.stream("POST", path, content=content, headers=headers) as resp:
            rec["status"] = resp.status_code
            if resp.status_code != 200:
                raise Invalid(f"http_{resp.status_code}")
            if args.stream:
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    if done is not None:
                        raise Invalid("data_after_done")
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = time.perf_counter()
                    else:
                        frame(json.loads(data))
            else:
                body = await resp.aread()
                done = time.perf_counter()
                frame(json.loads(body))
        if done is None or rec["finish"] not in ("stop", "length"):
            raise Invalid("incomplete_response")
        text = "".join(parts)
        if not prefill and re.search(r"</?think(?:ing)?>", text, re.IGNORECASE):
            rec["unexpected_reasoning"] = True
        if rec["unexpected_reasoning"]:
            raise Invalid("unexpected_reasoning")
        if not text:
            raise Invalid("no_visible_text")
        usage = rec["usage"]
        if usage is None and not (args.profile == "prefill98" and args.engine == "vllm"):
            raise Invalid("missing_usage")
        output = usage["completion_tokens"] if usage else None
        rec.update(
            ok=True,
            text_preview=text[:160],
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            e2e_ms=(done - start) * 1000,
            ttft_ms=(first - start) * 1000 if first is not None else None,
            tpot_ms=(done - first) * 1000 / (output - 1) if first is not None and output and output > 1 else None,
        )
    except (Invalid, TimeoutError, httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as exc:
        rec.update(failure=str(exc) if isinstance(exc, Invalid) else type(exc).__name__, e2e_ms=(time.perf_counter() - start) * 1000)
    return rec


def summary(samples: list[dict], seconds: float, args: argparse.Namespace) -> dict:
    ok = [r for r in samples if r["ok"]]
    hits = [r["cached_tokens"] for r in ok if r["cached_tokens"] is not None]
    reported = [r for r in ok if r["usage"] is not None]
    normalized = []
    for r in samples:
        if not r["ok"]:
            normalized.append(r)
        elif r["usage"] is not None:
            # Preserve raw usage in samples, including vLLM's nullable details.
            details = {"cached_tokens": r["cached_tokens"]}
            normalized.append({**r, "usage": {**r["usage"], "prompt_tokens_details": details}})
    stats = mixed.summary(normalized, seconds, args.cards)
    if len(reported) != len(ok):
        # prefill98 can prove a visible successful reply even with no usage.
        # Keep wall time and latency, but never invent token counts or rates.
        for k in (
            "input_tokens",
            "output_tokens",
            "output_per_s",
            "output_per_s_per_card",
            "prompt_lengths",
            "output_lengths",
            "cached_tokens",
            "cache_fraction",
        ):
            stats[k] = None
        stats.update(succeeded=len(ok), requests_per_s=len(ok) / seconds, finish_reasons=dict(Counter(r["finish"] for r in ok)))
        for key in ("e2e_ms", "ttft_ms", "tpot_ms"):
            stats[key] = mixed.distribution([r[key] for r in ok if r[key] is not None])
    stats.update(
        unexpected_reasoning=sum(r["unexpected_reasoning"] for r in samples),
        usage_reported=len(reported),
        usage_status="unknown" if not reported else "reported" if len(reported) == len(ok) else "partial",
        cache_status="unknown" if not hits else "reported" if len(hits) == len(ok) else "partial",
        cached_tokens_histogram=dict(Counter(str(h) for h in hits)),
        cache_unknown_requests=len(ok) - len(hits),
    )
    if args.profile == "prefill98":
        total, cached = stats["input_tokens"], stats["cached_tokens"]
        stats.update(
            requested_input_per_s_per_card=len(ok) * PROMPT / seconds / args.cards,
            input_including_cache_per_s_per_card=total / seconds / args.cards if total is not None else None,
            input_uncached_per_s_per_card=(total - cached) / seconds / args.cards if cached is not None else None,
            all_hits_verified=bool(ok) and len(hits) == len(samples) and all(h == SHARED for h in hits),
        )
    return stats


def http_client(args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    key = os.getenv("VLLM_API_KEY" if args.engine == "vllm" else "DEEPINFER_API_KEY")
    limit = args.concurrency // args.client_processes
    return httpx.AsyncClient(
        base_url=args.url.rstrip("/"),
        trust_env=False,
        timeout=args.timeout,
        headers={"Authorization": f"Bearer {key}"} if key else {},
        limits=httpx.Limits(max_connections=limit, max_keepalive_connections=0 if args.fresh_connections else limit),
        transport=transport,
    )


async def collect(
    client: httpx.AsyncClient, args: argparse.Namespace, bodies: list[Input], rank: int = 0, epoch: float | None = None
) -> tuple[list[dict], int, float]:
    tasks = iter(enumerate(bodies))
    samples = []
    active = peak = 0
    count = args.client_processes

    async def consume() -> None:
        nonlocal active, peak
        for index, body in tasks:
            active += 1
            peak = max(peak, active)
            sample = await request(client, args, body, rank + index * count, epoch)
            if count > 1:
                # Include full stream drain, release and validation, even for a failed request.
                sample.update(client_done_s=time.perf_counter() - epoch, client_process=rank)
            samples.append(sample)
            active -= 1

    if epoch is None:
        epoch = time.perf_counter()
    await asyncio.gather(*(consume() for _ in range(min(args.concurrency // count, len(bodies)))))
    elapsed = time.perf_counter() - epoch
    return samples, peak, elapsed


def _worker(conn: Connection, args: argparse.Namespace, rank: int) -> None:
    async def serve() -> None:
        async with http_client(args) as client:
            while True:
                bodies = conn.recv()
                conn.send("ready")
                epoch = conn.recv()
                # perf_counter is shared across processes on supported Python 3.12 hosts.
                while (remaining := epoch - time.perf_counter()) > 0:
                    time.sleep(remaining)
                samples, _, _ = await collect(client, args, bodies, rank, epoch)
                conn.send("done")
                conn.recv()  # Do not pickle samples while another worker is still issuing requests.
                conn.send(samples)

    with conn:
        try:
            asyncio.run(serve())
        except (EOFError, BrokenPipeError):
            pass  # Parent closed the control pipe.
        except Exception:
            # Parent detects EOF. Never forward headers, payloads or raw server errors.
            raise SystemExit(1) from None


@contextmanager
def _workers(args: argparse.Namespace) -> Iterator[list[Connection]]:
    pipes: list[Connection] = []
    processes = []
    ctx = mp.get_context("spawn")
    try:
        if args.client_processes > 1:
            for rank in range(args.client_processes):
                parent, child = ctx.Pipe()
                pipes.append(parent)
                with child:
                    proc = ctx.Process(target=_worker, args=(child, args, rank))
                    proc.start()
                    processes.append(proc)
        yield pipes
    finally:
        for conn in pipes:
            conn.close()
        for proc in processes:
            proc.join(2)
            if proc.is_alive():
                proc.kill()
                proc.join()
            proc.close()


def _barrier(pipes: list[Connection], stage: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    pending = set(pipes)
    while pending:
        ready = wait(pending, timeout=max(0.0, deadline - time.monotonic()))
        if not ready:
            raise Invalid(f"Client process timed out waiting for {stage}")
        for conn in ready:
            if conn.recv() != stage:
                raise Invalid(f"Client process did not signal {stage}")
            pending.remove(conn)


def merge(args: argparse.Namespace, bodies: list[Input], shards: list[list[dict]]) -> dict:
    samples = []
    for rank, shard in enumerate(shards):
        if any(s["client_process"] != rank or s["index"] % args.client_processes != rank for s in shard):
            raise Invalid("Incorrect client process assignment")
        samples.extend(shard)
    samples.sort(key=lambda s: s["index"])
    if len(samples) != len(bodies) or any(s["index"] != i or s["input_sha256"] != bodies[i].input_sha256 for i, s in enumerate(samples)):
        raise Invalid("Missing, duplicate or mismatched client samples")

    # Count overlapping requests on the shared timeline. Local peaks need not coincide.
    events = [(s["start_s"], 1) for s in samples] + [(s["client_done_s"], -1) for s in samples]
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(peak, active)
    elapsed = max(s["client_done_s"] for s in samples)
    return {"stats": summary(samples, elapsed, args), "peak_inflight": peak, "samples": samples}


def _dispatch(pipes: list[Connection], args: argparse.Namespace, bodies: list[Input]) -> dict:
    try:
        for rank, conn in enumerate(pipes):
            conn.send(bodies[rank :: len(pipes)])
        _barrier(pipes, "ready", 60)
        epoch = time.perf_counter() + 0.05
        for conn in pipes:
            conn.send(epoch)
        _barrier(pipes, "done", 60 + math.ceil(len(bodies) / args.concurrency) * args.timeout)
        for conn in pipes:
            conn.send("collect")
        return merge(args, bodies, [conn.recv() for conn in pipes])
    except (EOFError, OSError) as exc:
        raise Invalid("HTTP client process exited before returning a complete batch") from exc


async def run_batch(
    client: httpx.AsyncClient, args: argparse.Namespace, bodies: list[Input], pipes: list[Connection] | None = None
) -> dict:
    if pipes:
        return await asyncio.to_thread(_dispatch, pipes, args, bodies)
    samples, peak, elapsed = await collect(client, args, bodies)
    return {"stats": summary(samples, elapsed, args), "peak_inflight": peak, "samples": sorted(samples, key=lambda s: s["index"])}


async def profile(client: httpx.AsyncClient, args: argparse.Namespace, report: dict, name: str, pipes: list[Connection]) -> None:
    group: dict[str, Any] = {"rounds": []}
    report["profiles"][name] = group
    warm, rounds = prepare(args, report["server"]["model"], name)
    if name in ("prefill98", "decode98"):
        group.update(prompt_tokens=PROMPT, shared_tokens=SHARED, suffix_schedule="Distinct across rounds and warmup")
        if name == "decode98":
            group.update(temperature=0, endpoint="/v1/completions", instruction=DECODE_TASK)
    else:
        group["request_example"] = json.loads(rounds[0][0].body)
    if warm:
        group["warmup"] = await run_batch(client, args, warm, pipes)
        if group["warmup"]["stats"]["failed"]:
            raise Invalid(f"{name} warmup failed. Check failure reasons and thinking settings")
    for i, batch in enumerate(rounds):
        result = await run_batch(client, args, batch, pipes)
        group["rounds"].append(result)
        print(f"{name} {i + 1}/{len(rounds)} | {result['stats']['succeeded']}/{len(batch)} succeeded", file=sys.stderr, flush=True)
    elapsed = sum(r["stats"]["elapsed_s"] for r in group["rounds"])
    group["aggregate"] = summary([s for r in group["rounds"] for s in r["samples"]], elapsed, args)
    rates = [r["stats"]["output_per_s"] for r in group["rounds"]]
    group["median_round_output_per_s"] = statistics.median(rates) if None not in rates else None


def _check_processes(settings: dict, previous: dict) -> int:
    # Reports written before --client-processes always ran one event loop.
    count = previous.get("client_processes", 1)
    if type(count) is not int or count < 1 or settings.get("client_processes", 1) != count:
        raise Invalid("Reference client_processes differs or is invalid. Use identical --client-processes on both engines")
    return count


def audit(report: dict, reference: dict) -> dict:
    """Compare two independently collected reports. Do not compute a speedup from unverified runs."""
    keys = ("cards", "concurrency", "requests", "warmup", "repeat", "max_tokens", "stream")
    # Earlier bench_mixed950 runs always streamed and stored the cache count
    # only inside usage. Their input hash covers the unmodified request.
    previous = {"stream": True, **reference["settings"]}
    count = _check_processes(report["settings"], previous)
    matching = all(report["settings"][k] == previous[k] for k in keys)
    matching = matching and report["settings"].get("fresh_connections", False) == previous.get("fresh_connections", False)
    if set(report["profiles"]) != set(reference["profiles"]):
        raise Invalid("Reference profiles differ")
    profiles = {}

    def rows(group: dict) -> list[dict]:
        return [s for r in group["rounds"] for s in r["samples"]]

    def cached(sample: dict) -> int | None:
        details = (sample.get("usage") or {}).get("prompt_tokens_details") or {}
        return details.get("cached_tokens")

    for name, group in report["profiles"].items():
        other = reference["profiles"][name]
        current, prior = rows(group), rows(other)
        if len(current) != len(prior):
            raise Invalid("Reference sample count differs")
        pairs = list(zip(current, prior, strict=True))
        warm = [s["input_sha256"] for s in group.get("warmup", {}).get("samples", [])]
        warm_prior = [s["input_sha256"] for s in other.get("warmup", {}).get("samples", [])]
        same_bytes = all(r["input_sha256"] == p["input_sha256"] for r, p in pairs)
        tokens = all(r.get("usage") and p.get("usage") for r, p in pairs)
        counts = all(cached(r) is not None and cached(p) is not None for r, p in pairs)
        same_prompt = all(r["usage"]["prompt_tokens"] == p["usage"]["prompt_tokens"] for r, p in pairs) if tokens else None
        same_output = all(r["usage"]["completion_tokens"] == p["usage"]["completion_tokens"] for r, p in pairs) if tokens else None
        same_hits = all(cached(r) == cached(p) for r, p in pairs) if counts else None
        profiles[name] = {
            "requests": len(pairs),
            "same_warmup_bytes": warm == warm_prior,
            "same_request_bytes": same_bytes,
            "same_base_inputs": all(r["base_input_sha256"] == p.get("base_input_sha256", p["input_sha256"]) for r, p in pairs),
            "same_prompt_lengths": same_prompt,
            "same_output_lengths": same_output,
            "same_reported_cache_hits": same_hits,
            "same_text_count": sum(bool(r["ok"] and p["ok"] and r["text_sha256"] == p["text_sha256"]) for r, p in pairs),
            "same_finish_count": sum(bool(r["ok"] and p["ok"] and r["finish"] == p["finish"]) for r, p in pairs),
        }
    return {
        "reference_engine": previous.get("engine", "bench_mixed950"),
        "reference_client_processes": count,
        "both_passed": report["passed"] and reference["passed"],
        "fixture_present": report["server"]["fixture"] or reference["server"]["fixture"],
        "same_load_settings": matching,
        "profiles": profiles,
    }


async def benchmark(args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None = None) -> int:
    report: dict[str, Any] = {
        "settings": {k: v for k, v in vars(args).items() if k not in {"url", "reference", "output"}},
        "passed": False,
        "profiles": {},
        "scope": "Single-server HTTP. Card count is declared. Passing verifies responses, not physical ranks, cache equality or speedup.",
        "timing": "TTFT to first nonempty content. TPOT from first content to DONE divided by actual output tokens minus one. "
        "Nonstreaming has no TTFT. Throughput includes failed request time and excludes preparation and warmup.",
        "termination": "Natural EOS allowed. finish=stop alone does not identify the precise stop token. stop_reason retained when sent.",
    }
    if args.client_processes > 1:
        report["timing"] += (
            " Each process uses an independent HTTP pool with equal concurrency. All start_s and client_done_s use the same "
            "monotonic round epoch. Elapsed includes every request through the last client completion, before result transfer."
        )
    try:
        if args.reference:
            reference = args.reference.read_bytes()
            previous = json.loads(reference)
            _check_processes(report["settings"], previous["settings"])
        if args.client_processes > 1 and transport is not None:
            raise Invalid("Multiple client processes require a real HTTP endpoint")
        async with http_client(args, transport) as client:
            report["server"] = await server(client, args)
            with _workers(args) as pipes:
                for name in ("short", "long") if args.profile == "both" else (args.profile,):
                    await profile(client, args, report, name, pipes)
                    if await server(client, args) != report["server"]:
                        raise Invalid("Advertised model changed")
        report["passed"] = all(not g["aggregate"]["failed"] for g in report["profiles"].values())
        if args.reference:
            report["audit"] = audit(report, previous)
            report["audit"]["reference_sha256"] = hashlib.sha256(reference).hexdigest()
    except (Invalid, TimeoutError, OSError, httpx.HTTPError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        report["passed"] = False
        report["error"] = str(exc) if isinstance(exc, Invalid) else type(exc).__name__
    if args.output:
        with args.output.open("x", encoding="utf8") as file:
            json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
        for group in report["profiles"].values():
            group.pop("rounds")
            group.pop("request_example", None)
            if "warmup" in group:
                group["warmup_stats"] = group.pop("warmup")["stats"]
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(benchmark(options())))
