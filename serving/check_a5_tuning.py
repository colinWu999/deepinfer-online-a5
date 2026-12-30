# SPDX-License-Identifier: Apache-2.0
"""Audit complete A5 pure-prefill tuning runs, including replay inputs and EPLB counters.

python -m serving.check_a5_tuning /path/to/results t25s60 t25a8 t25n0
Each tag requires pwarm, pfull, prep, precords and peq JSON reports. Only
pfull and prep contribute to the article comparison. No server is contacted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

from .bench950 import RECORD_PROMPT, REFERENCE, VOCAB_SHA256, Prompts, Sample, options, summary
from .compare_results950 import close, number
from .verify_a5_session import CACHED, COUNT, MODEL, TOTAL, fixed, parity, prefill, require

REFERENCE_FILES = {"warm": "am1225pwarm", "full": "am1225pfull", "rep": "am1225prep", "records": "p15crecords"}
COUNTERS = ("rearrangements", "rearrange_us")


def _eplb(report: dict) -> dict:
    counters = report.get("eplb")
    require(isinstance(counters, dict), "Missing EPLB measurements")
    for field in COUNTERS:
        values = counters[field + "_by_rank"]
        require(isinstance(values, list) and len(values) == 8, f"Expected eight ranks for {field}")
        require(all(type(x) is int and x >= 0 for x in values), f"Invalid {field} counter")
        fixed(counters, {field: sum(values)})
        # A single EP8 group reports on group rank 0 only.
        require(not any(values[1:]), f"Unexpected nonleader {field} counter")
    require(bool(counters["rearrangements"]) == bool(counters["rearrange_us"]), "Contradictory EPLB counters")
    return counters


@lru_cache(maxsize=16)
def _suffix(nonce: str, mode: str, count: int) -> str:
    """Rebuild a records digest only once for identical replays across independent deployments."""
    require(bool(re.fullmatch("[0-9a-f]{32}", nonce)), "Invalid nonce")
    args = options(["--warmup-batch", "32", "--requests", str(count), "--suffix-mode", mode])
    prompts = Prompts(args, MODEL, bytes.fromhex(nonce))
    digest = hashlib.sha256()
    for i in range(count):
        request = prompts.make(i)
        digest.update(request.marker)
        digest.update(request.tail)
    return digest.hexdigest()


def _auxiliary(report: dict, records: bool) -> float:
    """Warmup and records have a different count or suffix type from the article-shaped trial."""
    n, concurrency, mode = (COUNT, 256, "records") if records else (256, 128, "phrase")
    fixed(
        report,
        dict(
            model=MODEL,
            passed=True,
            fixture=False,
            cards=8,
            mode="prefill",
            dedicated_prefill=True,
            requests=n,
            input_per_request=TOTAL,
            requested_shared_tokens=CACHED,
            suffix_tokens=TOTAL - CACHED,
            suffix_mode=mode,
            client_pools=32,
            peak_inflight=concurrency,
            concurrency=concurrency,
            output_limit=1,
            stream=False,
            seed=42,
            warmup_batch=32,
            minimum_warmup_rounds=3,
            maximum_warmup_rounds=8,
        ),
    )
    if records:
        fixed(report, dict(records_version=1, records_instruction=RECORD_PROMPT.strip(), records_tokenizer_sha256=VOCAB_SHA256))
    require(number(report["temperature"]) and report["temperature"] == 0, "Unexpected temperature")
    fixed(
        report["checks"],
        dict(same_deployment=True, zero_failures=True, observed_concurrency=True, all_cards_measured=True, actual_cache_hits=True),
    )
    require(3 <= len(report["warmup"]) <= 8, "Unexpected warmup round count")
    for index, entry in enumerate(report["warmup"], 1):
        fixed(entry, dict(round=index, peak_inflight=32))
        fixed(entry["stats"], dict(succeeded=32, failed=0))
    last = report["warmup"][-1]
    fixed(last["stats"], dict(cached_tokens_histogram={str(CACHED): 32}))
    for run, expected in ((last, 32), (report, n)):
        ranks = run["requests_by_rank"]
        require(len(ranks) == 8 and all(type(x) is int and x > 0 for x in ranks) and sum(ranks) == expected, "Invalid rank counts")
    elapsed = report["stats"]["elapsed_s"]
    require(number(elapsed) and elapsed > 0, "Invalid elapsed time")
    rows = [Sample(**row) for row in report["samples"]]
    require(len(rows) == n and {r.index for r in rows} == set(range(n)), "Missing or duplicate samples")
    events = []
    for row in rows:
        require(
            type(row.index) is int
            and row.failure is None
            and row.finish == "length"
            and type(row.cached) is int
            and row.cached == CACHED
            and row.ttft_s is None,
            "Bad response or cache count",
        )
        require(
            number(row.start_s) and number(row.duration_s) and row.duration_s > 0 and row.start_s + row.duration_s <= elapsed + 1e-6,
            "Bad timing",
        )
        events.extend(((row.start_s, 1), (row.start_s + row.duration_s, -1)))
    require(max(accumulate(v for _, v in sorted(events))) == concurrency, "Unexpected measured concurrency")
    for key, value in summary(rows, elapsed, options([])).items():
        if isinstance(value, float):
            require(close(report["stats"][key], value), f"Inconsistent {key}")
        else:
            fixed(report["stats"], {key: value})
    require(report["measured_suffix_sha256"] == _suffix(report["nonce"], mode, n), "Generated suffix digest differs")
    return elapsed


def _pool(rounds: list[dict], baseline: dict | None = None) -> dict:
    n = sum(r["requests"] for r in rounds)
    elapsed = sum(r["elapsed_s"] for r in rounds)
    rate = n * TOTAL / elapsed / 8
    result = dict(
        requests=n,
        elapsed_s=elapsed,
        input_including_cache_per_s_per_card=rate,
        input_uncached_per_s_per_card=n * (TOTAL - CACHED) / elapsed / 8,
    )
    if baseline is not None:
        same = all(r["same_input"] for r in rounds)
        counters = {}
        for k in COUNTERS:
            field = k + "_by_rank"
            counters[field] = [sum(row["eplb"][field][rank] for row in rounds) for rank in range(8)]
            counters[k] = sum(counters[field])
        result.update(
            eplb=counters, same_input=same, baseline_ratio=rate / baseline["input_including_cache_per_s_per_card"] if same else None
        )
    return result


def _group(data: dict[str, dict], baseline: dict | None = None) -> dict:
    rounds = {}
    for name in REFERENCE_FILES:
        raw = data[name]
        require(not raw.get("error") and all(value is True for value in raw["checks"].values()), f"Failed {name} benchmark")
        seconds = prefill(raw) if name in ("full", "rep") else _auxiliary(raw, name == "records")
        row = dict(requests=raw["requests"], elapsed_s=seconds, nonce=raw["nonce"], measured_suffix_sha256=raw["measured_suffix_sha256"])
        if baseline is not None:
            ref = baseline["rounds"][name]
            same = (row["nonce"], row["measured_suffix_sha256"]) == (ref["nonce"], ref["measured_suffix_sha256"])
            require(same or name == "records", f"Input replay mismatch for {name}")
            row.update(same_input=same, eplb=_eplb(raw))
        rounds[name] = row
    deployment = data["full"]["deployment"]
    require(
        isinstance(deployment, str) and bool(deployment) and all(data[k]["deployment"] == deployment for k in ("warm", "rep")),
        "Deployment changed between warmup and measurement",
    )
    require(len({rounds[k]["nonce"] for k in ("warm", "full", "rep")}) == 3, "Repeated phrase input within deployment")
    phrase = _pool([rounds["full"], rounds["rep"]], baseline["phrase"] if baseline else None)
    phrase["article_ratio"] = phrase["input_including_cache_per_s_per_card"] / REFERENCE
    records = _pool([rounds["records"]], baseline["records"] if baseline else None)
    if baseline is not None:
        require(data["records"]["deployment"] == deployment, "Deployment changed before records")
    return dict(deployment=deployment, records_deployment=data["records"]["deployment"], rounds=rounds, phrase=phrase, records=records)


def audit(root: Path, tags: list[str]) -> dict:
    require(bool(tags) and len(tags) == len(set(tags)), "Expected distinct tuning tags")
    require(all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", tag) for tag in tags), "Invalid tuning tag")
    labels = [*REFERENCE_FILES.values(), "p6eq", *(tag + "p" + name for tag in tags for name in (*REFERENCE_FILES, "eq"))]
    files = {label: root / (label + ".json") for label in labels}
    missing = [path.name for path in files.values() if not path.is_file()]
    require(not missing, "Incomplete tuning data: " + ", ".join(missing))
    digests = {}

    def load(name: str) -> dict:
        path = files[name]
        b = path.read_bytes()
        digests[path.name] = hashlib.sha256(b).hexdigest()
        data = json.loads(b)
        require(isinstance(data, dict) and data.get("passed", True) is True and not data.get("error"), f"Failed report {path.name}")
        return data

    baseline = _group({k: load(v) for k, v in REFERENCE_FILES.items()})
    seen = {baseline["deployment"], baseline["records_deployment"]}
    reference = load("p6eq")
    trials = {}
    for tag in tags:
        try:
            parity(reference, load(tag + "peq"))
            trial = _group({k: load(tag + "p" + k) for k in REFERENCE_FILES}, baseline)
            require(trial["deployment"] not in seen, "Reused deployment")
            seen.add(trial["deployment"])
            trials[tag] = dict(trial, parity_samples=64)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
            raise ValueError(f"{tag}: {exc}") from exc
    return dict(model=MODEL, article_per_card=REFERENCE, baseline=baseline, trials=trials, source_sha256=digests)


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("tags", nargs="+")
    cli.add_argument("--output", type=Path, help="Create a new JSON file outside the source tree. Default: stdout")
    args = cli.parse_args(argv)
    try:
        if args.output:
            require(not args.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]), "Output must be outside the source tree")
        result = audit(args.root, args.tags)
        encoded = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as f:
                f.write(encoded + "\n")
        print(encoded)
        return 0
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError, ZeroDivisionError) as exc:
        print("Tuning audit failed:", exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
