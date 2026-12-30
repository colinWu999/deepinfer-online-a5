# SPDX-License-Identifier: Apache-2.0
"""Inspect the top three delayed-order stations in measured short chat previews.

Run from the source root with python -m serving.a5_short_facts REPORT.json.
This is a narrow extraction check. Use compare_results950 separately for timing,
token counts, comparison eligibility and cache auditing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from .bench_compare950 import chat_input

_STATION = re.compile(r"(?<![A-Za-z0-9_])S[0-9]{4}(?![A-Za-z0-9_])")
_HEADING = re.compile(r"延迟(?:订单)?(?:数)?(?:最多|前[三3])")
_SINGLE = re.compile(r"(?:[（(，,]\s*(?:延迟(?:订单)?)?|延迟(?:订单)?)\s*([0-9]+)\s*单")
_SHARED = re.compile(r"(?:并列(?:第[一二三123])?)?[（(]各(?:延迟)?([0-9]+)单")
_LIMITS = [
    "仅核对正式轮次预览中延迟订单榜单首三个不同站点的顺序和对应延迟单数。并列允许任意顺序和同分替代。",
    "只识别部分中文表述。缺少完整榜单或明确数字时相应项目不计入可判定分母。预览满 160 字时无法核实全文哈希。",
    "不评价其余站点、总数、原因、建议、后续正文和生成质量，也不能证明两端输出等价。",
]


def _scores(preview: str, delays: dict[str, int]) -> tuple[bool | None, bool | None]:
    """Compare the first three distinct station IDs and unambiguous counts."""
    heading = _HEADING.search(preview)
    if not heading or _STATION.search(preview, 0, heading.start()):
        return None, None
    # Never fill a missing third station using the following analysis.
    sentence = re.split("[。！？!?]", preview[heading.end() :], maxsplit=1)[0]
    mentions = list(_STATION.finditer(sentence))
    answer: dict[str, int | None] = {}
    for i, mention in enumerate(mentions):
        station = mention.group()
        if station in answer:
            continue
        rest = sentence[mention.end() :]
        count = _SINGLE.match(rest)
        if i + 1 < len(mentions):
            # The two IDs share one explicit value, e.g. S0003与S0004并列（各55单）.
            other = mentions[i + 1]
            if station != other.group() and sentence[mention.end() : other.start()] in ("与", "和", "、"):
                shared = _SHARED.match(sentence[other.end() :])
                if shared:
                    answer[station] = int(shared[1])
                    if len(answer) < 3:
                        answer.setdefault(other.group(), int(shared[1]))
                    if len(answer) == 3:
                        break
                    continue
        answer[station] = int(count[1]) if count else None
        if len(answer) == 3:
            break
    if len(answer) < 3:
        return None, None
    # Comparing by true delay totals permits any tied station at the cutoff.
    ranking = [delays.get(s) for s in answer] == sorted(delays.values(), reverse=True)[:3]
    counts = None if None in answer.values() else all(delays.get(s) == n for s, n in answer.items())
    return ranking, counts


def _table(body: bytes) -> dict[str, int]:
    prompt = json.loads(body)["messages"][0]["content"]
    return {s: int(n) for s, n in re.findall(r"^(S[0-9]{4}),[0-9]+,([0-9]+),[0-9]+$", prompt, re.MULTILINE)}


def _summary(values: list[bool | None]) -> dict:
    unknown = values.count(None)
    return dict(assessed=len(values) - unknown, matched=values.count(True), mismatched=values.count(False), unassessed=unknown)


def evaluate(report: dict) -> dict:
    """Rebuild measured inputs and report independent and joint evidence counts."""
    cfg = report["settings"]
    args = argparse.Namespace(**cfg)
    model = report["server"]["model"]
    rounds = report["profiles"]["short"]["rounds"]
    if report.get("passed") is not True or args.profile not in ("short", "both") or args.short_rows != 6:
        raise ValueError("Expected a successful six-station short chat benchmark")
    if len(rounds) != args.repeat or not rounds or args.requests < 1:
        raise ValueError("Invalid round count or request count")
    ranks, numbers, combined = [], [], []
    at_limit = 0
    for batch in rounds:
        if len(batch["samples"]) != args.requests:
            raise ValueError("Missing requests")
        for i, row in enumerate(batch["samples"]):
            item = chat_input(args, model, "short", i, False)
            if row["index"] != i or row["ok"] is not True or row["input_sha256"] != item.input_sha256:
                raise ValueError(f"Unexpected sample or input digest at index {i}")
            preview = row["text_preview"]
            if not isinstance(preview, str) or not 0 < len(preview) <= 160 or not re.fullmatch("[a-f0-9]{64}", row["text_sha256"]):
                raise ValueError("Invalid preview or output digest")
            if len(preview) == 160:
                at_limit += 1
            elif hashlib.sha256(preview.encode()).hexdigest() != row["text_sha256"]:
                raise ValueError("Inconsistent output digest")
            truth = _table(item.body)
            if len(truth) != args.short_rows:
                raise ValueError("Input table schema changed")
            rank, counts = _scores(preview, truth)
            ranks.append(rank)
            numbers.append(counts)
            combined.append(None if rank is None or counts is None else rank and counts)
    return {
        "requests": len(ranks),
        "preview_at_limit": at_limit,
        "ranking": _summary(ranks),
        "counts": _summary(numbers),
        "combined": _summary(combined),
        "limits": list(_LIMITS),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    print(json.dumps(evaluate(json.loads(parser.parse_args().report.read_bytes())), ensure_ascii=False, indent=2))
