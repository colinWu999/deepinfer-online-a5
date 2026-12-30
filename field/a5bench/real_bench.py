#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Local OpenAI chat/SSE benchmark. Python >=3.9, standard library only."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import math
import os
import re
import sys
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

REV = "3101c7d5072418e28b9008a6636bde82a006892c"
GSM_URL = f"https://raw.githubusercontent.com/openai/grade-school-math/{REV}/grade_school_math/data/test.jsonl"
GSM_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
MODEL = "DeepSeek-V4.1-Flash-1017"
ENDPOINT = "/v1/chat/completions"
TEMPLATES = {
    "gsm8k": "Solve the following problem. End your response with a separate line containing #### followed by only the numeric answer.\n\n",
    "gpqa": "Choose the single best answer. End your response with a separate line containing #### followed by only A, B, C, or D.\n\n",
}
NUMBER = re.compile(r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?")
CAP = 16 << 20


class Failure(Exception):
    """Safe category only. Never use model output, payloads or paths as exception text."""


@dataclass(frozen=True)
class Sample:
    line: int
    prompt: str
    gold: object


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(path: Path) -> None:
    with urllib.request.urlopen(GSM_URL, timeout=60) as resp:
        data = resp.read(2 << 20)
    if sha(data) != GSM_SHA256:
        raise Failure("gsm8k_sha256_mismatch")
    with path.open("xb") as f:
        f.write(data)
    print(json.dumps({"rows": 1319, "sha256": GSM_SHA256}))


def numeric(s: str) -> Decimal | None:
    return Decimal(s.replace(",", "")) if NUMBER.fullmatch(s) else None


def final_answer(kind: str, text: str) -> object:
    # Strict final-line scoring avoids counting intermediate numbers in a truncated reply.
    last = text.strip().splitlines()[-1] if text.strip() else ""
    if not last.strip().startswith("####"):
        return None
    tail = last.strip()[4:].strip()
    if kind == "gsm8k":
        return numeric(tail)
    return tail.upper() if re.fullmatch(r"[A-Da-d]", tail) else None


def gpqa(row: dict, line: int, seed: int) -> Sample:
    q = row.get("Question", row.get("question"))
    if "Correct Answer" in row:
        labels = [row["Correct Answer"]] + [
            row[f"Incorrect Answer {i}"] for i in range(1, 4)
        ]
        # Stable across Python versions. Shuffle only from the native schema, never twice.
        order = sorted(
            range(4), key=lambda i: sha(f"choices:{seed}:{line}:{i}".encode())
        )
        choices, gold = [labels[i] for i in order], "ABCD"[order.index(0)]
    else:
        choices = row["choices"]
        gold = row["answer"]
        if type(gold) is int and 0 <= gold < 4:
            gold = "ABCD"[gold]
    if (
        not isinstance(q, str)
        or not q.strip()
        or not isinstance(choices, list)
        or len(choices) != 4
    ):
        raise Failure("gpqa_question_or_choices")
    if (
        not all(isinstance(s, str) and s.strip() for s in choices)
        or len({s.strip() for s in choices}) != 4
    ):
        raise Failure("gpqa_invalid_choices")
    if gold not in ("A", "B", "C", "D"):
        raise Failure("gpqa_answer_label")
    question = (
        q.strip()
        + "\n"
        + "\n".join(
            f"{label}. {choice.strip()}" for label, choice in zip("ABCD", choices)
        )
    )
    return Sample(line, TEMPLATES["gpqa"] + question, gold)


def load_samples(a: argparse.Namespace) -> tuple[list[Sample], str, int]:
    if a.file.stat().st_size > 64 << 20:
        raise Failure("dataset_too_large")
    data = a.file.read_bytes()
    digest = sha(data)
    if a.dataset == "gsm8k" and digest != GSM_SHA256:
        raise Failure("gsm8k_sha256_mismatch")
    rows = []
    for line, raw in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
            if a.dataset == "gpqa":
                rows.append(gpqa(obj, line, a.seed))
            else:
                gold = final_answer("gsm8k", obj["answer"])
                if gold is None:
                    raise Failure("unrecognized_gsm8k_gold")
                rows.append(
                    Sample(line, TEMPLATES["gsm8k"] + obj["question"].strip(), gold)
                )
        except (TypeError, KeyError, ValueError, AttributeError, Failure):
            raise Failure(f"invalid_dataset_line_{line}") from None
    if not rows or (a.dataset == "gsm8k" and len(rows) != 1319):
        raise Failure("unexpected_dataset_size")
    if a.limit > len(rows):
        raise Failure("limit_exceeds_dataset_size")
    if a.shuffle:
        rows.sort(key=lambda s: sha(f"order:{a.seed}:{s.line}".encode()))
    return rows[: a.limit or None], digest, len(rows)


def payload(a: argparse.Namespace, sample: Sample) -> bytes:
    return json.dumps(
        {
            "model": a.model,
            "messages": [{"role": "user", "content": sample.prompt}],
            "thinking": {"type": "disabled"},
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": a.max_tokens,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()


def sse(stream, deadline: float):
    pieces = []
    remaining = CAP
    while True:
        if time.perf_counter() > deadline:
            raise Failure("deadline")
        raw = stream.readline(1 << 20)
        if not raw:
            if pieces:
                raise Failure("broken_sse_frame")
            return
        remaining -= len(raw)
        if remaining < 0 or not raw.endswith(b"\n"):
            raise Failure("sse_size_or_truncation")
        line = raw.rstrip(b"\r\n")
        if not line:
            if pieces:
                yield b"\n".join(pieces)
                pieces = []
        elif line.startswith(b"data:"):
            pieces.append(line[5:].lstrip())
        elif not line.startswith((b":", b"id:", b"event:", b"retry:")):
            raise Failure("bad_sse_line")


def parse(stream, a: argparse.Namespace, start: float) -> tuple[dict, str]:
    finish = usage = ttft = None
    texts = []
    for data in sse(stream, start + a.timeout):
        if data == b"[DONE]":
            break
        obj = json.loads(data.decode("utf8"))
        if not isinstance(obj, dict) or "error" in obj:
            raise Failure("stream_error")
        if obj.get("model", a.model) != a.model:
            raise Failure("model_mismatch")
        choices = obj.get("choices")
        if obj.get("usage") is not None:
            if usage is not None:
                raise Failure("duplicate_usage")
            usage = obj["usage"]
        if choices == [] and obj.get("usage") is not None:
            continue
        if finish or not isinstance(choices, list) or len(choices) != 1:
            raise Failure("bad_choices")
        choice = choices[0]
        delta = choice["delta"]
        if (
            choice.get("index") != 0
            or delta.get("tool_calls")
            or delta.get("reasoning_content")
        ):
            raise Failure("unexpected_delta")
        piece = delta.get("content")
        if piece is not None and not isinstance(piece, str):
            raise Failure("bad_content")
        if piece:
            if ttft is None:
                ttft = (time.perf_counter() - start) * 1000
            texts.append(piece)
        finish = choice.get("finish_reason")
        if finish not in (None, "stop", "length"):
            raise Failure("unexpected_finish_reason")
    else:
        raise Failure("missing_done")
    if not finish or not isinstance(usage, dict):
        raise Failure("missing_finish_or_usage")
    inp, out = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if (
        type(inp) is not int
        or type(out) is not int
        or inp < 1
        or not 1 <= out <= a.max_tokens
        or usage.get("total_tokens") != inp + out
    ):
        raise Failure("invalid_usage")
    details = usage.get("prompt_tokens_details")
    if details is not None and not isinstance(details, dict):
        raise Failure("invalid_cache_details")
    cached = (details or {}).get("cached_tokens")
    if cached is not None and (type(cached) is not int or not 0 <= cached <= inp):
        raise Failure("invalid_cache_tokens")
    return {
        "prompt_tokens": inp,
        "completion_tokens": out,
        "cached_tokens": cached,
        "ttft_ms": ttft,
        "finish_reason": finish,
    }, "".join(texts)


def one(a: argparse.Namespace, sample: Sample, index: int) -> dict:
    body = payload(a, sample)
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    secret = os.environ.get("DEEPINFER_API_KEY")
    if secret:
        headers["Authorization"] = "Bearer " + secret
    row = {"index": index, "source_line": sample.line, "ok": False}
    # Fixed loopback only, no proxy, no redirect, no forwarded credentials.
    conn = http.client.HTTPConnection("127.0.0.1", a.port, timeout=a.timeout)
    start = time.perf_counter()
    try:
        conn.request("POST", ENDPOINT, body=body, headers=headers)
        with conn.getresponse() as r:
            if r.status != 200:
                raise Failure("http_" + str(r.status))
            if r.headers.get_content_type() != "text/event-stream":
                raise Failure("wrong_content_type")
            metrics, text = parse(r, a, start)
        row.update(ok=True, **metrics)
        if a.mode == "accuracy" and sample.line:
            parsed = (
                final_answer(a.dataset, text)
                if row["finish_reason"] == "stop"
                else None
            )
            row.update(
                extracted=parsed is not None,
                correct=parsed is not None and parsed == sample.gold,
            )
    except Failure as err:
        row["error"] = str(err)
    except TimeoutError:
        row["error"] = "timeout"
    except (OSError, http.client.HTTPException):
        row["error"] = "connection_or_protocol"
    except (TypeError, AttributeError, KeyError, ValueError, RecursionError):
        row["error"] = "malformed_stream"
    finally:
        conn.close()
        row["duration_ms"] = (time.perf_counter() - start) * 1000
    return row


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    vals = sorted(values)
    pos = (len(vals) - 1) * q
    left = math.floor(pos)
    return vals[left] + (pos - left) * (vals[math.ceil(pos)] - vals[left])


def summarize(rows: list[dict], wall: float, a: argparse.Namespace) -> dict:
    ok = [r for r in rows if r["ok"]]
    first = [r["ttft_ms"] for r in ok if r["ttft_ms"] is not None]
    cached = [r["cached_tokens"] for r in ok if r["cached_tokens"] is not None]
    n_in = sum(r["prompt_tokens"] for r in ok)
    n_out = sum(r["completion_tokens"] for r in ok)
    n_hit = sum(cached) if ok and len(cached) == len(ok) else None
    stats = {
        "requests": len(rows),
        "succeeded": len(ok),
        "failed": len(rows) - len(ok),
        "seconds": wall,
        "errors": dict(Counter(r["error"] for r in rows if not r["ok"])),
        "truncated": sum(r["finish_reason"] == "length" for r in ok),
        "empty_outputs": len(ok) - len(first),
        "prompt_tokens": n_in,
        "completion_tokens": n_out,
        "cached_tokens": n_hit,
        "cache_samples": len(cached),
        "cache_hit_fraction": n_hit / n_in if n_hit is not None else None,
        "ttft_samples": len(first),
        "ttft_p50_ms": quantile(first, 0.5),
        "ttft_p90_ms": quantile(first, 0.9),
        "requests_per_s": len(ok) / wall,
    }
    for key, num in (
        ("input", n_in),
        ("output", n_out),
        ("total", n_in + n_out),
        ("uncached_input", n_in - n_hit if n_hit is not None else None),
    ):
        stats[key + "_tps"] = num / wall if num is not None else None
        stats[key + "_tps_per_device"] = (
            num / wall / a.devices if num is not None else None
        )
    for key in ["duration_ms", "prompt_tokens", "completion_tokens"]:
        vals = [r[key] for r in ok]
        stats[key + "_p50"] = quantile(vals, 0.5)
        stats[key + "_p90"] = quantile(vals, 0.9)
    if a.token_based:
        applicable = [
            r for r in ok if r["ttft_ms"] is not None and r["completion_tokens"] > 1
        ]
        count = sum(r["completion_tokens"] - 1 for r in applicable)
        stats["estimated_token_weighted_tpot_ms"] = (
            sum(r["duration_ms"] - r["ttft_ms"] for r in applicable) / count
            if count
            else None
        )
        stats["estimated_tpot_samples"] = len(applicable)
    if a.mode == "accuracy":
        found = sum(r["extracted"] for r in ok)
        correct = sum(r["correct"] for r in ok)
        stats.update(
            extracted=found,
            correct=correct,
            accuracy=correct / len(rows),
            extraction_rate=found / len(rows),
            accuracy_given_extracted=correct / found if found else None,
        )
    return stats


def run(a: argparse.Namespace) -> dict:
    samples, digest, count = load_samples(a)
    key = os.environ.get("DEEPINFER_API_KEY", "")
    if any(not 33 <= ord(c) <= 126 for c in key):
        raise Failure("bad_api_key")
    setup = {k: v for k, v in vars(a).items() if k not in ("file", "output", "command")}
    setup.update(
        dataset_sha256=digest,
        available_rows=count,
        measured_rows=len(samples),
        temperature=0,
        thinking="disabled",
        endpoint="http://127.0.0.1:" + str(a.port) + ENDPOINT,
        template_sha256=sha(TEMPLATES[a.dataset].encode()),
        dataset_revision=REV if a.dataset == "gsm8k" else None,
    )
    result = {
        "format": "di-real-sse-v1",
        "ok": False,
        "settings": setup,
        "warmup": [],
        "requests": [],
        "summary": {},
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as pool:

        def submit(items):
            return list(
                pool.map(lambda pair: one(a, pair[1], pair[0]), enumerate(items))
            )

        warm = [
            Sample(0, f"Warm-up request {i}. Write a short greeting.", None)
            for i in range(a.warmup)
        ]
        result["warmup"] = submit(warm)
        if not all(r["ok"] for r in result["warmup"]):
            result["warmup_failed"] = True
            return result
        start = time.perf_counter()
        result["requests"] = submit(samples)
        wall = time.perf_counter() - start
    result["summary"] = summarize(result["requests"], wall, a)
    result["ok"] = all(r["ok"] for r in result["requests"])
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = p.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser(
        "fetch", help="Download pinned official GSM8K main test JSONL only"
    )
    fetch.add_argument("--output", type=Path, required=True)
    bench = sub.add_parser("run", help="Send local chat requests to a loopback service")
    bench.add_argument("--dataset", choices=("gsm8k", "gpqa"), required=True)
    bench.add_argument("--file", type=Path, required=True)
    bench.add_argument("--mode", choices=("speed", "accuracy"), required=True)
    bench.add_argument("--limit", type=int, default=0, help="0 uses all rows")
    bench.add_argument("--concurrency", type=int, default=8)
    bench.add_argument("--max-tokens", type=int)
    bench.add_argument("--warmup", type=int, default=4)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--shuffle", action="store_true")
    bench.add_argument(
        "--token-based",
        action="store_true",
        help="Also estimate token-weighted TPOT from usage",
    )
    bench.add_argument("--devices", type=int, default=8)
    bench.add_argument("--timeout", type=float, default=600)
    bench.add_argument("--port", type=int, default=18088)
    bench.add_argument("--model", default=MODEL)
    bench.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        if a.output.exists():
            raise Failure("output_exists_choose_new_path")
        if a.command == "fetch":
            download(a.output)
            return 0
        if a.max_tokens is None:
            a.max_tokens = 32 if a.mode == "speed" else 1024
        if not (
            1 <= a.concurrency <= 512
            and 1 <= a.max_tokens <= 1048576
            and 0 <= a.warmup <= 512
            and 1 <= a.port <= 65535
            and a.limit >= 0
            and a.devices >= 1
            and 0 < a.timeout < math.inf
            and a.model.strip()
        ):
            raise Failure("invalid_arguments")
        result = run(a)
        with a.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        print(
            json.dumps(
                {k: v for k, v in result.items() if k != "requests"},
                indent=2,
                allow_nan=False,
            )
        )
        return 0 if result["ok"] else 1
    except Failure as err:
        print(str(err), file=sys.stderr)
    except (OSError, UnicodeError, ValueError):
        print("I/O, download or encoding error", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
