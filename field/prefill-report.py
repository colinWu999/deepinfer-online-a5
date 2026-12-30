#!/usr/bin/env python3
"""Check original bench950 results and report request TTFT percentiles."""
import argparse
import json
import math
from pathlib import Path
from statistics import quantiles

def summarize(path):
    result = json.loads(path.read_bytes())
    if (result.get("passed") is not True or result.get("fixture") is not False
            or not result.get("dedicated_prefill") or result["cards"] != 8):
        raise ValueError(f"{path}: require successful native 8-card pure P report")
    samples = result["samples"]
    stats = result["stats"]
    n = result["requests"]
    if (len(samples) != n or n < 2 or stats["failed"] or stats["succeeded"] != n
            or result["output_limit"] != 1 or stats["output_tokens"] != n
            or sorted(r["index"] for r in samples) != list(range(n))
            or any(r["failure"] is not None for r in samples)):
        raise ValueError(f"{path}: incomplete samples or more than one output token")
    hits = sum(r["cached"] for r in samples)
    total = result["input_per_request"] * n
    if hits != stats["cached_tokens"] or total != stats["input_tokens"] or hits > total:
        raise ValueError(f"{path}: inconsistent cache totals")
    seconds = stats["elapsed_s"]
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{path}: invalid elapsed time")
    latency = "— | —"
    if result["stream"]:
        ttft = [r["ttft_s"] for r in samples]
        if not all(isinstance(v, (float, int)) and 0 < v <= r["duration_s"]
                   for v, r in zip(ttft, samples)):
            raise ValueError(f"{path}: missing TTFT measurement")
        q = quantiles(ttft, n=10, method="inclusive")
        latency = f"{1000*q[4]:.1f} | {1000*q[8]:.1f}"
    return (f"| {path.name} | {result['input_per_request']:,} | 1 | {n} | {result['concurrency']} | "
            f"{hits/total:.3%} | {latency} | {total/seconds:,.1f} | {total/seconds/8:,.1f} | "
            f"{(total-hits)/seconds/8:,.1f} |")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path, nargs="+")
    args=p.parse_args()
    try:
        rows=[summarize(f) for f in args.reports]
    except (OSError, KeyError, TypeError, ValueError) as e:
        p.error(str(e))
    print("| 文件 | 输入 | 输出 | 请求数 | 并发 | 实际命中率 | TTFT P50 ms | TTFT P90 ms | 整机输入 tok/s | 单卡输入 tok/s | 单卡未命中输入 tok/s |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    print(*rows,sep="\n")

if __name__ == "__main__":
    main()
