# SPDX-License-Identifier: Apache-2.0
"""Offline audit of two full bench_compare950 reports. Python standard library only.

python -m serving.compare_results950 deepinfer.json vllm.json --output audit.json

Supply the actual prefix-cache block sizes in tokens if known. The comparison
uses the original sample order within each measured round. No sample filtering,
pairing by output length or implicit cache-hit values are allowed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROMPT, SHARED = 100352, 97280
PREFIX_PROFILES = ("prefill98", "decode98")
DIGEST = re.compile("[0-9a-f]{64}")


def number(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def close(a: Any, b: Any) -> bool:
    if b is None:
        return a is None
    return number(a) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-8)


def latency(rows: list[dict], key: str) -> dict | None:
    values = sorted(row[key] for row in rows if row.get(key) is not None)
    if not values:
        return None
    result = {"count": len(values)}
    for q in (50, 95):
        x = (len(values) - 1) * q / 100
        lo, hi = values[int(x)], values[math.ceil(x)]
        result[f"p{q}"] = lo + (hi - lo) * (x - int(x))
    return result


def cache(row: dict) -> int | None:
    return (row["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")


def validate_row(row: dict, index: int, cfg: dict, duration: float, profile: str) -> None:
    if row["index"] != index or row["ok"] is not True or row.get("failure") or row["status"] != 200:
        raise ValueError("failed, missing or reordered sample")
    if not all(DIGEST.fullmatch(row[k]) for k in ("input_sha256", "text_sha256")) or row["finish"] not in ("length", "stop"):
        raise ValueError("invalid request hash, output hash or finish reason")
    preview = row["text_preview"]
    if not preview or (len(preview) < 160 and hashlib.sha256(preview.encode()).hexdigest() != row["text_sha256"]):
        raise ValueError("missing or inconsistent output evidence")
    u = row.get("usage")
    if not u:
        raise ValueError("unknown usage")
    n, m = u["prompt_tokens"], u["completion_tokens"]
    if (
        any(type(x) is not int for x in (n, m, u["total_tokens"]))
        or n <= 0
        or not 1 <= m <= cfg["max_tokens"]
        or n + m != u["total_tokens"]
    ):
        raise ValueError("invalid usage totals")
    if profile == "prefill98" and (n, m) != (PROMPT, 1):
        raise ValueError("prefill98 requires 100352 input tokens and one completion token")
    if profile == "decode98" and n != PROMPT:
        raise ValueError("decode98 requires 100352 input tokens on every request")
    h = cache(row)
    if h != row["cached_tokens"] or (h is not None and (type(h) is not int or not 0 <= h <= n)):
        raise ValueError("inconsistent cache evidence")
    reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if (
        row["unexpected_reasoning"] is not False
        or row["reasoning_chars"] != 0
        or row.get("reasoning_tokens") not in (None, 0)
        or reasoning not in (None, 0)
        or re.search(r"</?think(?:ing)?>", preview, re.IGNORECASE)
    ):
        raise ValueError("unexpected reasoning")
    start, e2e, first, tpot = row["start_s"], row["e2e_ms"], row["ttft_ms"], row["tpot_ms"]
    if not number(start) or not number(e2e) or start + e2e / 1000 > duration + 1e-6:
        raise ValueError("sample outside measured time window")
    if cfg["stream"]:
        if not number(first) or first > e2e or not close(tpot, (e2e - first) / (m - 1) if m > 1 else None):
            raise ValueError("inconsistent streaming latency")
    elif first is not None or tpot is not None:
        raise ValueError("nonstreaming samples cannot measure TTFT or TPOT")


def validate_clients(batch: dict, processes: int, concurrency: int) -> None:
    rows = batch["samples"]
    if processes == 1:
        if any("client_process" in row or "client_done_s" in row for row in rows):
            raise ValueError("multiprocess samples labelled as single-process")
        return
    events = []
    for i, row in enumerate(rows):
        rank, done, start = row["client_process"], row["client_done_s"], row["start_s"]
        if type(rank) is not int or rank != i % processes:
            raise ValueError("incorrect client process assignment")
        if not number(done) or done <= start or done + 1e-6 < start + row["e2e_ms"] / 1000:
            raise ValueError("invalid client completion time")
        events.extend(((start, 1, rank), (done, -1, rank)))
    if not close(max(s["client_done_s"] for s in rows), batch["stats"]["elapsed_s"]):
        raise ValueError("elapsed time differs from last client completion")
    per_rank = Counter()
    active = peak = 0
    for _, change, rank in sorted(events):
        active += change
        peak = max(peak, active)
        per_rank[rank] += change
        if per_rank[rank] > concurrency // processes:
            raise ValueError("client process exceeded its concurrency")
    if peak != batch["peak_inflight"]:
        raise ValueError("actual overlapping requests differ from reported concurrency")


def metrics(rows: list[dict], seconds: float, cards: int, reported: dict) -> dict:
    n = len(rows)
    inputs = sum(s["usage"]["prompt_tokens"] for s in rows)
    outputs = sum(s["usage"]["completion_tokens"] for s in rows)
    hits = [cache(s) for s in rows]
    unknown = hits.count(None)
    cached = None if unknown else sum(hits)
    data = {
        "succeeded": n,
        "failed": 0,
        "unexpected_reasoning": 0,
        "elapsed_s": seconds,
        "input_tokens": inputs,
        "output_tokens": outputs,
        "cached_tokens": cached,
        "requests_per_s": n / seconds,
        "output_per_s": outputs / seconds,
        "output_per_s_per_card": outputs / seconds / cards,
    }
    if any(k not in reported or not close(reported[k], v) for k, v in data.items()):
        raise ValueError("reported counts or rates disagree with samples")
    reasons = dict(Counter(r["finish"] for r in rows))
    if reported["finish_reasons"] != reasons or reported["failures"]:
        raise ValueError("reported finish reasons or failures disagree with samples")
    data.update(
        finish_reasons=reasons,
        cache_unknown_requests=unknown,
        cache_status="unknown" if unknown == n else "partial" if unknown else "reported",
        cache_fraction=cached / inputs if cached is not None else None,
        input_including_cache_per_s_per_card=inputs / seconds / cards,
        input_uncached_per_s_per_card=(inputs - cached) / seconds / cards if cached is not None else None,
    )
    for key in ("ttft_ms", "tpot_ms", "e2e_ms"):
        value = data[key] = latency(rows, key)
        claimed = reported[key]
        if (value is None) != (claimed is None) or (value and any(not close(claimed[k], v) for k, v in value.items())):
            raise ValueError("reported latency disagrees with samples")
    return data


class Side:
    """Recompute a single profile using all successful timed samples and full round walls."""

    def __init__(self, report: dict, engine: str, name: str) -> None:
        self.engine, self.name = engine, name
        self.config = report.get("settings", {})
        self.group = report.get("profiles", {}).get(name, {})
        self.raw = self.group.get("aggregate")
        self.rows: list[dict] = []
        self.warm: list[dict] = []
        self.rounds: list[dict] = []
        self.issues: list[str] = []
        self.values = None
        self.client_processes = None
        try:
            self.check(report)
        except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError, ZeroDivisionError) as exc:
            self.issues.append(str(exc) if isinstance(exc, ValueError) else f"missing or invalid report field ({type(exc).__name__})")

    def check(self, report: dict) -> None:
        cfg = self.config
        if report.get("passed") is not True or report.get("error"):
            self.issues.append("benchmark did not pass")
        if cfg["engine"] != self.engine:
            self.issues.append("unexpected engine")
        model = report["server"]["model"]
        if not isinstance(model, str) or not model or model.endswith("-fixture") or report["server"]["fixture"] is not False:
            self.issues.append("missing native model or fixture")
        if any(type(cfg[k]) is not int or cfg[k] <= 0 for k in ("concurrency", "requests", "repeat", "cards", "max_tokens")):
            raise ValueError("invalid load configuration")
        if type(cfg["warmup"]) is not int or cfg["warmup"] < 0 or cfg["concurrency"] > cfg["requests"]:
            raise ValueError("invalid warmup or concurrency")
        n = self.client_processes = cfg.get("client_processes", 1)
        if type(n) is not int or n < 1 or cfg["concurrency"] % n or 0 < cfg["warmup"] < n:
            raise ValueError("invalid client_processes for concurrency or warmup")
        if type(cfg["stream"]) is not bool or (self.name != "prefill98" and (not cfg["stream"] or cfg["max_tokens"] < 2)):
            raise ValueError("chat and decode98 must stream with a multi-token limit")
        if self.name in PREFIX_PROFILES and (self.group["prompt_tokens"], self.group["shared_tokens"]) != (PROMPT, SHARED):
            raise ValueError(f"unexpected {self.name} prompt or shared prefix shape")
        if self.name == "prefill98" and cfg["max_tokens"] != 1:
            raise ValueError("unexpected prefill98 completion limit")
        if self.name == "decode98":
            if (
                cfg["profile"] != self.name
                or type(cfg["seed"]) is not int
                or cfg["seed"] != 42
                or self.group["endpoint"] != "/v1/completions"
                or not number(self.group["temperature"])
                or self.group["temperature"] != 0
            ):
                raise ValueError("decode98 requires /v1/completions, seed 42 and temperature 0")
            if cfg["suffix_mode"] != "records" or not re.fullmatch("[0-9a-fA-F]{32}", cfg["nonce"]):
                raise ValueError("invalid decode98 suffix mode or nonce")
        if len(self.group["rounds"]) != cfg["repeat"] or bool(cfg["warmup"]) != ("warmup" in self.group):
            raise ValueError("round or warmup coverage differs from settings")
        batches = ([self.group["warmup"]] if cfg["warmup"] else []) + self.group["rounds"]
        for batch in batches:
            warm = batch is self.group.get("warmup")
            expected = cfg["warmup"] if warm else cfg["requests"]
            rows, stats = batch["samples"], batch["stats"]
            if len(rows) != expected or batch["peak_inflight"] != min(expected, cfg["concurrency"]):
                raise ValueError("request count or actual concurrency differs from settings")
            if not number(stats["elapsed_s"]) or stats["elapsed_s"] <= 0:
                raise ValueError("invalid round duration")
            for i, row in enumerate(rows):
                validate_row(row, i, cfg, stats["elapsed_s"], self.name)
            validate_clients(batch, n, cfg["concurrency"])
            recalculated = metrics(rows, stats["elapsed_s"], cfg["cards"], stats)
            if warm:
                self.warm = rows
            else:
                self.rows.extend(rows)
                self.rounds.append(recalculated)
        seconds = sum(r["elapsed_s"] for r in self.rounds)
        self.values = metrics(self.rows, seconds, cfg["cards"], self.raw)

    def export(self) -> dict:
        return {"client_processes": self.client_processes, "reported": self.raw, "recomputed": self.values, "issues": self.issues}


def assess_cache(pairs: list[tuple[dict, dict]], blocks: tuple[int | None, int | None], fixed_prefix: bool) -> dict:
    different = unknown = below = wrong_target = 0
    for pair in pairs:
        hits = [cache(row) for row in pair]
        if None in hits:
            if all(
                h == 0 or (h is None and limit and row["usage"]["prompt_tokens"] < limit)
                for h, limit, row in zip(hits, blocks, pair, strict=True)
            ):
                below += 1
            else:
                unknown += 1
        elif hits[0] != hits[1]:
            different += 1
        if fixed_prefix and any(h is not None and h != SHARED for h in hits):
            wrong_target += 1
    status = (
        "different"
        if different
        else "off_target"
        if wrong_target
        else "unknown"
        if unknown
        else "unknown_below_block"
        if below
        else "equal"
    )
    return {
        "status": status,
        "different_pairs": different,
        "unknown_pairs": unknown,
        "unknown_below_block_pairs": below,
        "off_target_pairs": wrong_target,
        "deepinfer_block_tokens": blocks[0],
        "vllm_block_tokens": blocks[1],
    }


def ratios(left: Side, right: Side, prefill: bool) -> dict:
    key = "input_including_cache_per_s_per_card" if prefill else "output_per_s"
    a, b = left.values, right.values
    by_round = [d[key] / v[key] for d, v in zip(left.rounds, right.rounds, strict=True)]
    relative = {
        "metric": key,
        "throughput_x": a[key] / b[key],
        "requests_per_s_x": a["requests_per_s"] / b["requests_per_s"],
        "round_throughput_x": by_round,
    }
    for timing in ("ttft_ms", "tpot_ms", "e2e_ms"):
        d, v = a[timing], b[timing]
        relative[timing + "_speedup"] = {q: v[q] / d[q] if d and v and d[q] else None for q in ("p50", "p95")}
    return relative


def profile(left: dict, right: dict, name: str, blocks: tuple[int | None, int | None]) -> dict:
    fixed_prefix = name in PREFIX_PROFILES
    d, v = Side(left, "deepinfer", name), Side(right, "vllm", name)
    issues = [f"{s.engine} {issue}" for s in (d, v) for issue in s.issues]
    result = {
        "deepinfer": d.export(),
        "vllm": v.export(),
        "issues": issues,
        "observed_ratio": None,
        "equal_length_ratio": None,
        "strict_ratio": None,
        "two_x": None,
    }
    if issues:
        return result
    if left["server"]["model"] != right["server"]["model"]:
        issues.append("different advertised models")
    keys = ["cards", "concurrency", "requests", "repeat", "warmup", "stream", "max_tokens", "seed", "timeout"]
    if d.config.get("fresh_connections", False) != v.config.get("fresh_connections", False):
        issues.append("different HTTP keepalive configurations")
    if d.client_processes != v.client_processes:
        issues.append("different HTTP client_processes")
    if name == "decode98" and d.group.get("instruction") != v.group.get("instruction"):
        issues.append("different decode98 instructions")
    keys.extend(["nonce", "suffix_mode"] if fixed_prefix else ["thinking_style", name + "_rows"])
    for key in keys:
        if key not in d.config or key not in v.config or d.config[key] != v.config[key]:
            issues.append(f"missing or different setting {key}")
    if issues:
        return result
    if any(
        a["input_sha256"] != b["input_sha256"] or a["usage"]["prompt_tokens"] != b["usage"]["prompt_tokens"]
        for a, b in zip(d.warm, v.warm, strict=True)
    ):
        issues.append("warmup requests or prompt lengths differ")
    pairs = list(zip(d.rows, v.rows, strict=True))
    diff = Counter()
    for a, b in pairs:
        for key in ("input_sha256", "text_sha256", "finish"):
            diff[key] += int(a[key] != b[key])
        for key in ("prompt_tokens", "completion_tokens"):
            diff[key] += int(a["usage"][key] != b["usage"][key])
    result.update(pairs=len(pairs), different_pairs=dict(diff))
    state = result["cache"] = assess_cache(pairs, blocks, fixed_prefix)
    if diff["input_sha256"] or diff["prompt_tokens"]:
        issues.append("request hashes or per-request prompt lengths differ")
    if fixed_prefix and state["status"] != "equal":
        issues.append(f"{name} needs exactly 97280 reported cached tokens on every measured request on both servers")
    if issues:
        return result
    measured = result["observed_ratio"] = ratios(d, v, name == "prefill98")
    if diff["completion_tokens"] or diff["finish"]:
        issues.append("different per-request output lengths or finish reasons. Observed rates only")
        return result
    result["equal_length_ratio"] = measured
    strict = state["status"] == "equal" and not diff["text_sha256"]
    if strict:
        result["strict_ratio"] = measured
    if diff["text_sha256"]:
        issues.append("equal token lengths but different output text")
    if state["status"] != "equal":
        issues.append("cache equality unverified. This is an end-to-end observation under the reported server configurations")
    twice = measured["throughput_x"] >= 2.0
    every = all(x >= 2.0 for x in measured["round_throughput_x"])
    result["two_x"] = {
        "equal_length_aggregate": twice,
        "equal_length_every_round": every,
        "strict_aggregate": twice if strict else None,
        "strict_every_round": every if strict else None,
    }
    return result


def compare(deepinfer: dict, vllm: dict, blocks: tuple[int | None, int | None] = (128, None)) -> dict:
    groups = set(deepinfer["profiles"]) | set(vllm["profiles"])
    supported = ("short", "long", *PREFIX_PROFILES)
    if not groups or not groups.issubset(supported):
        raise ValueError("Expected short, long, prefill98 or decode98 profile data")
    details = {k: profile(deepinfer, vllm, k, blocks) for k in supported if k in groups}
    return {
        "all_equal_length": all(v["equal_length_ratio"] is not None for v in details.values()),
        "all_strict": all(v["strict_ratio"] is not None for v in details.values()),
        "profiles": details,
        "settings": {"deepinfer": deepinfer.get("settings"), "vllm": vllm.get("settings")},
        "servers": {"deepinfer": deepinfer.get("server"), "vllm": vllm.get("server")},
        "method": [
            "Throughput is DeepInfer divided by vLLM. Latency speedups are vLLM divided by DeepInfer. Higher favors DeepInfer.",
            "The primary equal_length_ratio requires identical request bytes, prompt and completion token counts and finish reasons per pair.",
            "Chat uses generated tokens per second. Its equal-length rates describe the tested cache configurations, with cache evidence separate.",
            "prefill98 uses input tokens per second per declared card including hits. Every request must report exactly 97280 cached tokens.",
            "decode98 uses total generated tokens per second, including prefill time. Each timed request needs 100352 input and 97280 hits.",
            "observed_ratio may include different amounts of generated text. strict_ratio also requires matching output hashes and known equal hits.",
            "Unknown cache counts stay unknown even when a prompt is shorter than the stated block size.",
            "All timed rounds are pooled using their measured durations. Warmup is excluded. Quantiles interpolate sorted samples.",
            "The 2x flags use unrounded throughput. They describe these observations only. Every round can mean one round.",
            "Server labels and device counts come from the reports. This audit cannot prove physical hardware, weights or tokenizer identity.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("deepinfer", type=Path)
    parser.add_argument("vllm", type=Path)
    parser.add_argument("--deepinfer-block-size", type=int, default=128, help="DeepInfer prefix-cache block size in tokens (default 128)")
    parser.add_argument("--vllm-block-size", type=int, help="Declared vLLM prefix-cache block size in tokens")
    parser.add_argument("--output", type=Path, help="New audit JSON file. Defaults to stdout")
    args = parser.parse_args(argv)
    blocks = (args.deepinfer_block_size, args.vllm_block_size)
    if any(b is not None and b <= 0 for b in blocks):
        parser.error("Block sizes must be positive")
    try:
        a, b = args.deepinfer.read_bytes(), args.vllm.read_bytes()
        result = compare(json.loads(a), json.loads(b), blocks)
        result["source_sha256"] = {"deepinfer": hashlib.sha256(a).hexdigest(), "vllm": hashlib.sha256(b).hexdigest()}
        encoded = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf8") as stream:
                stream.write(encoded + "\n")
    except (OSError, TypeError, ValueError, KeyError, AttributeError, OverflowError) as exc:
        parser.error(f"Could not audit report files ({type(exc).__name__})")
    print(encoded)
    return 0 if result["all_equal_length"] else 1


if __name__ == "__main__":
    sys.exit(main())
