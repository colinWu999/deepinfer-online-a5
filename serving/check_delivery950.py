# SPDX-License-Identifier: Apache-2.0
"""Check one visible fact in the short synthetic delivery previews from bench_compare950.

python -m serving.check_delivery950 v3u16.json n4u16.json --output delivery.json

Only the first three distinct station IDs explicitly listed for the largest
numbers of delayed orders are tested, regardless of order. The stored preview
is limited to 160 characters. Missing or ambiguous evidence is unknown.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .bench_compare950 import chat_input

STATION = re.compile(r"(?<![A-Za-z0-9])S[0-9]{4}(?![A-Za-z0-9])")
HEADER = re.compile(
    r"延迟(?:订单|单)?(?:数|量)?(?:最多的?[三3]个?站点?|(?:最多的?|排名)?前[三3](?:名|个?站点?)?)"
    r"(?:分别)?(?:为|是|包括)?[：:]?"
)
# Recognize only a contiguous list. Do not borrow an ID from later analysis.
SEPARATOR = re.compile(
    r"(?:[（(，,：:]?(?:延迟)?[0-9]+单?(?:，订单[0-9]+单?，平均[0-9]+分钟)?[）)]?)?"
    r"(?:、|，|,|；|;|和|与|及)"
)


def visible_stations(preview: str) -> list[str]:
    text = re.sub(r"[\s*]", "", preview[:160])
    heading = HEADER.search(text)
    if not heading or STATION.search(text[: heading.start()]):
        return []
    selected = []
    start = heading.end()
    for item in STATION.finditer(text, start):
        gap = text[start : item.start()]
        if (not selected and gap) or (selected and not SEPARATOR.fullmatch(gap)):
            break
        if item[0] not in selected:
            selected.append(item[0])
        if len(selected) == 3:
            break
        start = item.end()
    return selected


def evaluate(delay: dict[str, int], preview: str) -> dict:
    if len(delay) < 3:
        raise ValueError("Expected at least three stations")
    cutoff = sorted(delay.values(), reverse=True)[2]
    required = sorted(k for k, n in delay.items() if n > cutoff)
    eligible = sorted(k for k, n in delay.items() if n == cutoff)
    selected = visible_stations(preview)
    if len(selected) != 3:
        verdict = "unknown"
    elif set(required) <= set(selected) <= set(required + eligible):
        verdict = "correct"
    else:
        verdict = "incorrect"
    return {
        "verdict": verdict,
        "visible_ids": selected,
        "cutoff": cutoff,
        "required": required,
        "eligible_at_cutoff": eligible,
        "multiple_valid_sets": len(required) + len(eligible) > 3,
    }


def verify(report: dict) -> list[dict]:
    cfg = argparse.Namespace(**report["settings"])
    server = report["server"]
    if report.get("passed") is not True or server["fixture"] is not False or cfg.engine not in ("vllm", "deepinfer"):
        raise ValueError("Use successful non-fixture reports")
    rounds = report["profiles"]["short"]["rounds"]
    if len(rounds) != cfg.repeat or cfg.repeat < 1 or cfg.requests < 1 or not 3 <= cfg.short_rows <= 9999:
        raise ValueError("Unexpected report shape")
    checked = []
    for r, batch in enumerate(rounds, 1):
        if len(batch["samples"]) != cfg.requests:
            raise ValueError("Incomplete short profile")
        for i, sample in enumerate(batch["samples"]):
            if sample["index"] != i or sample["ok"] is not True:
                raise ValueError("Missing or failed short request")
            request = chat_input(cfg, server["model"], "short", i, False)
            if request.input_sha256 != sample["input_sha256"] or request.base_input_sha256 != sample["base_input_sha256"]:
                raise ValueError(f"Reconstructed request hash mismatch at round {r}, sample {i}")
            prompt = json.loads(request.body)["messages"][0]["content"]
            delay = {}
            for line in prompt.splitlines():
                fields = line.split(",")
                if len(fields) == 4 and STATION.fullmatch(fields[0]):
                    delay[fields[0]] = int(fields[2])
            if len(delay) != cfg.short_rows:
                raise ValueError("Unrecognized station table")
            preview = sample.get("text_preview") or ""
            checked.append(
                {
                    "round": r,
                    "index": i,
                    "input_sha256": request.input_sha256,
                    "preview": preview[:160],
                    "delayed_orders": delay,
                    **evaluate(delay, preview),
                }
            )
    return checked


def pct(n: int, d: int) -> float | None:
    return round(100 * n / d, 4) if d else None


def summarize(rows: list[dict]) -> dict:
    counts = Counter(row["verdict"] for row in rows)
    n = len(rows)
    decided = n - counts["unknown"]
    return {
        "total": n,
        "correct": counts["correct"],
        "incorrect": counts["incorrect"],
        "unknown": counts["unknown"],
        "decidable": decided,
        "coverage_pct": pct(decided, n),
        "correct_pct_of_decidable": pct(counts["correct"], decided),
        "multiple_valid_sets": sum(row["multiple_valid_sets"] for row in rows),
    }


def paired(groups: dict) -> dict:
    both = []
    for key, engines in groups.items():
        if len(engines) < 2:
            continue
        first, second = engines["deepinfer"], engines["vllm"]
        if len(first) != len(second) or any(a["input_sha256"] != b["input_sha256"] for a, b in zip(first, second, strict=True)):
            raise ValueError(f"Reports for concurrency {key[1]} do not contain byte-identical requests")
        both.extend(zip(first, second, strict=True))
    counts = Counter()
    for a, b in both:
        if "unknown" in (a["verdict"], b["verdict"]):
            counts["unknown"] += 1
        elif a["verdict"] == b["verdict"]:
            counts["both_" + a["verdict"]] += 1
        else:
            counts["only_deepinfer_correct" if a["verdict"] == "correct" else "only_vllm_correct"] += 1
    decided = len(both) - counts["unknown"]
    return {
        "total": len(both),
        "decidable": decided,
        "unknown": counts["unknown"],
        "both_correct": counts["both_correct"],
        "both_incorrect": counts["both_incorrect"],
        "only_deepinfer_correct": counts["only_deepinfer_correct"],
        "only_vllm_correct": counts["only_vllm_correct"],
        **{
            engine + "_correct_pct_of_decidable": pct(counts["both_correct"] + counts["only_" + engine + "_correct"], decided)
            for engine in ("deepinfer", "vllm")
        },
    }


def audit(paths: list[Path], examples: int = 2) -> dict:
    output = {
        "scope": "仅核验短问答预览中明确列出的前三个不同站点编号，按延迟订单数选取，不要求顺序，第三名并列可任选。"
        "仅看前160个字符，缺失或含糊记为未知。不能据此判断全文、标注单数、延迟率、原因或建议是否正确。",
        "method": "排除预热。重新生成每条请求并核验 SHA-256，再从输入表中提取延迟订单数。按正式请求数汇总，未知不进正确率分母。"
        "配对统计仅纳入相同模型、并发、种子、请求数和轮次且逐条输入哈希相同的双端报告。",
        "reports": [],
    }
    groups = defaultdict(dict)
    engines = defaultdict(list)
    for path in paths:
        raw = path.read_bytes()
        report = json.loads(raw)
        cfg = report["settings"]
        engine = cfg["engine"]
        key = (report["server"]["model"], cfg["concurrency"], cfg["seed"], cfg["requests"], cfg["repeat"])
        if engine in groups[key]:
            raise ValueError("Duplicate run for one engine and workload")
        rows = verify(report)
        groups[key][engine] = rows
        engines[engine].extend(rows)
        output["reports"].append(
            {
                "file": path.name,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "engine": engine,
                "concurrency": cfg["concurrency"],
                "seed": cfg["seed"],
                "summary": summarize(rows),
                "examples": {
                    status: [row for row in rows if row["verdict"] == status][:examples] for status in ("incorrect", "unknown", "correct")
                },
            }
        )
    output["all_runs"] = {engine: summarize(rows) for engine, rows in engines.items()}
    output["paired"] = paired(groups)
    output["paired_by_concurrency"] = {
        str(c): paired({k: v for k, v in groups.items() if k[1] == c})
        for c in sorted({key[1] for key, values in groups.items() if len(values) == 2})
    }
    return output


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reports", nargs="+", type=Path)
    p.add_argument("--examples", type=int, default=2, help="Examples per report and verdict")
    p.add_argument("--output", type=Path, help="New JSON file")
    args = p.parse_args(argv)
    if args.examples < 0:
        p.error("Expected a nonnegative example count")
    try:
        result = audit(args.reports, args.examples)
        if args.output:
            with args.output.open("x", encoding="utf8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
    except (OSError, KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        p.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
