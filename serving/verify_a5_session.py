# SPDX-License-Identifier: Apache-2.0
"""Recompute the fixed 98K pure-P and two-seed C512 checks from raw files.
Usage: python -m serving.verify_a5_session --help
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from itertools import accumulate
from pathlib import Path

from .a5_short_facts import evaluate
from .bench950 import REFERENCE, Prompts, options
from .bench_compare950 import chat_input
from .compare_results950 import close, compare, number

MODEL = "DeepSeek-V4.1-Flash-1017"
TOTAL, CACHED, COUNT = 100352, 97280, 1280


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def fixed(report: dict, fields: dict) -> None:
    for k, expected in fields.items():
        require(type(report.get(k)) is type(expected) and report[k] == expected, f"Unexpected {k}, expected {expected}")


def prefill(report: dict) -> float:
    fixed(
        report,
        dict(
            passed=True,
            fixture=False,
            model=MODEL,
            mode="prefill",
            dedicated_prefill=True,
            cards=8,
            requests=COUNT,
            concurrency=256,
            peak_inflight=256,
            client_pools=32,
            warmup_batch=32,
            minimum_warmup_rounds=3,
            maximum_warmup_rounds=8,
            input_per_request=TOTAL,
            requested_shared_tokens=CACHED,
            suffix_mode="phrase",
            suffix_tokens=TOTAL - CACHED,
            output_limit=1,
            seed=42,
            stream=False,
        ),
    )
    require(number(report["temperature"]) and report["temperature"] == 0, "Unexpected temperature")
    for name in ("same_deployment", "zero_failures", "observed_concurrency", "all_cards_measured", "actual_cache_hits"):
        require(report["checks"][name] is True, f"Failed {name}")
    ranks = report["requests_by_rank"]
    require(len(ranks) == 8 and all(type(x) is int and x > 0 for x in ranks) and sum(ranks) == COUNT, "Bad rank counts")
    stats = report["stats"]
    fixed(
        stats,
        dict(
            succeeded=COUNT,
            failed=0,
            input_tokens=TOTAL * COUNT,
            cached_tokens=CACHED * COUNT,
            input_uncached_tokens=(TOTAL - CACHED) * COUNT,
            output_tokens=COUNT,
        ),
    )
    elapsed = stats["elapsed_s"]
    require(number(elapsed) and elapsed > 0, "Missing elapsed time")
    rows = report["samples"]
    require(len(rows) == COUNT and {r["index"] for r in rows} == set(range(COUNT)), "Missing or duplicate samples")
    events = []
    for row in rows:
        start, duration = row["start_s"], row["duration_s"]
        require(
            type(row["index"]) is int
            and row["failure"] is None
            and row["cached"] == CACHED
            and row["finish"] == "length"
            and type(row["cached"]) is int,
            "Bad response or cache count",
        )
        require(number(start) and number(duration) and duration > 0 and start + duration <= elapsed + 1e-6, "Invalid request timing")
        events.extend(((start, 1), (start + duration, -1)))
    require(max(accumulate(v for _, v in sorted(events))) == 256, "Measured peak is not 256")
    fixed(stats, dict(finish_reasons={"length": COUNT}, failure_reasons={}, cached_tokens_histogram={str(CACHED): COUNT}))
    require(3 <= len(report["warmup"]) <= 8, "Wrong warmup count")
    for i, batch in enumerate(report["warmup"], 1):
        fixed(batch, dict(round=i, peak_inflight=32))
        fixed(batch["stats"], dict(succeeded=32, failed=0))
    hot = report["warmup"][-1]
    fixed(hot["stats"], dict(succeeded=32, failed=0, cached_tokens_histogram={str(CACHED): 32}))
    require(
        len(hot["requests_by_rank"]) == 8 and min(hot["requests_by_rank"]) > 0 and sum(hot["requests_by_rank"]) == 32,
        "Incomplete hot warmup",
    )
    for field, tokens in (("input_including_cache_per_s_per_card", TOTAL), ("input_uncached_per_s_per_card", TOTAL - CACHED)):
        require(close(stats[field], COUNT * tokens / 8 / elapsed), f"Bad rate {field}")
    nonce = report["nonce"]
    require(bool(re.fullmatch("[0-9a-f]{32}", nonce)), "Invalid nonce")
    prompts = Prompts(options(["--warmup-batch", "32"]), MODEL, bytes.fromhex(nonce))
    suffix = hashlib.sha256()
    for i in range(COUNT):
        p = prompts.make(i)
        suffix.update(p.marker)
        suffix.update(p.tail)
    require(report["measured_suffix_sha256"] == suffix.hexdigest(), "Mismatch in generated suffix set")
    return elapsed


def parity(reference: dict, measured: dict) -> None:
    for report in (reference, measured):
        fixed(report, dict(model=MODEL, nonempty=64))
        rows = report["samples"]
        require(len(rows) == 64 and len({r["sha256"] for r in rows}) == 64, "Invalid parity batch")
        require(
            all(isinstance(r["text"], str) and r["text"] and re.fullmatch("[0-9a-f]{64}", r["sha256"]) for r in rows),
            "Invalid parity sample",
        )
    require(reference["samples"] == measured["samples"] and measured.get("different") == [], "Different input or first-token text")

    nonce = bytes.fromhex("f34f7fb4c001aa6211a482ce5ffb0084")
    for offset, mode in ((0, "records"), (32, "phrase")):
        prompts = Prompts(options(["--suffix-mode", mode]), MODEL, nonce)
        prefix = hashlib.sha256(prompts.head)
        for i in range(32):
            body = prompts.make(i)
            digest = prefix.copy()
            digest.update(body.marker)
            digest.update(body.tail)
            require(reference["samples"][offset + i]["sha256"] == digest.hexdigest(), "Unexpected parity input")


def mixed(left: dict, right: dict, seed: int) -> dict:
    for raw, engine in ((left, "deepinfer"), (right, "vllm")):
        fixed(raw["server"], dict(model=MODEL, fixture=False))
        require(set(raw["profiles"]) == {"short"}, "Expected short only")
        fixed(
            raw["settings"],
            dict(
                engine=engine,
                profile="short",
                cards=8,
                requests=2048,
                repeat=1,
                client_processes=8,
                warmup=512,
                concurrency=512,
                max_tokens=96,
                seed=seed,
                stream=True,
                fresh_connections=True,
                thinking_style="effort",
                short_rows=6,
            ),
        )
    result = compare(left, right, (128, 128))["profiles"]["short"]
    require(result["equal_length_ratio"] is not None, "Pair failed: " + ", ".join(result["issues"]))
    require(result["cache"]["status"] == "equal", "Missing or unequal cache hits")
    cfg = argparse.Namespace(**left["settings"])
    group = left["profiles"]["short"]
    for warm, batch in ((True, group["warmup"]), (False, group["rounds"][0])):
        other = right["profiles"]["short"]
        peer = other["warmup"] if warm else other["rounds"][0]
        for i, (row, opposite) in enumerate(zip(batch["samples"], peer["samples"], strict=True)):
            expected = chat_input(cfg, MODEL, "short", i, warm).input_sha256
            for sample in (row, opposite):
                require(sample["input_sha256"] == expected, "Prompt hash differs from seed")
                fixed(sample["usage"], dict(prompt_tokens=148, completion_tokens=96))
                fixed(sample, dict(cached_tokens=0, finish="length"))
    return dict(
        seed=seed,
        pairs=result["pairs"],
        differences=result["different_pairs"],
        cache=result["cache"]["status"],
        throughput_x=result["equal_length_ratio"]["throughput_x"],
        deepinfer=result["deepinfer"]["recomputed"],
        vllm=result["vllm"]["recomputed"],
    )


def verify(p_runs: list[dict], checks: list[dict], pairs: list[tuple[dict, dict]]) -> dict:
    require(len(p_runs) == len(checks) == len(pairs) == 2, "Exactly two runs per group are required")
    elapsed = sum(prefill(run) for run in p_runs)
    require(p_runs[0]["nonce"] != p_runs[1]["nonce"], "Duplicate pure-P suffix set")
    require(p_runs[0]["deployment"] and p_runs[0]["deployment"] == p_runs[1]["deployment"], "Pure-P deployment changed")
    parity(*checks)
    full = 2 * COUNT * TOTAL / elapsed / 8
    results = [mixed(*pair, seed) for pair, seed in zip(pairs, (81512, 82512), strict=True)]
    for series, (deepinfer, vllm) in zip(results, pairs, strict=True):
        series["preview_facts"] = {"deepinfer": evaluate(deepinfer), "vllm": evaluate(vllm)}

    def pooled(engine: str) -> float:
        return sum(pair[engine]["output_tokens"] for pair in results) / sum(pair[engine]["elapsed_s"] for pair in results)

    d, v = pooled("deepinfer"), pooled("vllm")
    diffs = sum(pair["differences"]["text_sha256"] for pair in results)
    return dict(
        model=MODEL,
        pure_p=dict(
            requests=COUNT * 2,
            parity_samples=64,
            elapsed_s=elapsed,
            input_including_cache_per_s_per_card=full,
            input_uncached_per_s_per_card=2 * COUNT * (TOTAL - CACHED) / elapsed / 8,
            cache_fraction=CACHED / TOTAL,
            article_per_card=REFERENCE,
            ratio=full / REFERENCE,
            exceeds_reference=full > REFERENCE,
        ),
        short=dict(
            pairs=4096,
            reported_hits=0,
            output_per_s_deepinfer=d,
            output_per_s_vllm=v,
            equal_length_ratio=d / v,
            at_least_2x_each_seed=all(p["throughput_x"] >= 2 for p in results),
            text_mismatches=diffs,
            strict_ratio=None if diffs else d / v,
            by_seed=results,
        ),
        limitations=[
            "Synthetic shared prefix. Includes hits unless labelled uncached.",
            "Sources may come from different dates. Check provenance and NPU release separately.",
            "Equal lengths and finish reasons do not establish output quality.",
        ],
    )


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prefill", nargs=2, required=True, type=Path, metavar=("FIRST", "SECOND"))
    cli.add_argument("--parity", nargs=2, required=True, type=Path, metavar=("REFERENCE", "MEASURED"))
    cli.add_argument(
        "--mixed",
        nargs=2,
        action="append",
        required=True,
        type=Path,
        metavar=("DEEPINFER", "VLLM"),
        help="Specify twice, first seed 81512 then 82512",
    )
    cli.add_argument("--output", type=Path, help="Create a new JSON file without overwriting a previous result")
    args = cli.parse_args(argv)
    if len(args.mixed) != 2:
        cli.error("Expected exactly two --mixed pairs")
    sources = {}

    def read(file: Path) -> dict:
        b = file.read_bytes()
        require(file.name not in sources, "Each file must have a unique basename")
        sources[file.name] = hashlib.sha256(b).hexdigest()
        return json.loads(b)

    try:
        result = verify([read(f) for f in args.prefill], [read(f) for f in args.parity], [(read(a), read(b)) for a, b in args.mixed])
        result["source_sha256"] = sources
        out = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as f:
                f.write(out + "\n")
        print(out)
        return 0
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError, OSError, ZeroDivisionError) as exc:
        print("Session audit failed:", exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
