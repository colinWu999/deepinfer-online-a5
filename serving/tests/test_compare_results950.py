# SPDX-License-Identifier: Apache-2.0
"""Synthetic reports for the offline audit. No hardware throughput is measured here."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from serving import bench_compare950 as bench
from serving import compare_results950 as audit


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def report(
    engine: str,
    *,
    name: str = "short",
    durations: tuple[float, ...] | None = None,
    prompt: int = 80,
    hits: int | None = 0,
    counts: tuple[int, int] = (4, 4),
    text: str = "answer",
    finish: str = "stop",
) -> dict:
    durations = durations or ((1.0, 2.0) if engine == "deepinfer" else (3.0, 3.0))
    args = bench.options(
        ["--engine", engine, "--profile", name, "--requests", "2", "--concurrency", "2", "--warmup", "1", "--repeat", str(len(durations))]
    )
    settings = {k: v for k, v in vars(args).items() if k not in {"url", "reference", "output"}}
    fixed_prefix = name in ("prefill98", "decode98")
    if name == "prefill98":
        prompt, counts = 100352, (1, 1)
    elif name == "decode98":
        prompt = 100352

    def batch(duration: float, r: int) -> dict:
        rows = []
        for i, output in enumerate(counts[:1] if r < 0 else counts):
            key = f"{name}/{r if fixed_prefix or r < 0 else 0}/{i}"
            usage = {
                "prompt_tokens": prompt,
                "completion_tokens": output,
                "total_tokens": prompt + output,
                "prompt_tokens_details": {"cached_tokens": hits} if hits is not None else None,
            }
            first = (10 + 20 * i) * (2 if engine == "vllm" else 1)
            step = 5 * (2 if engine == "vllm" else 1)
            rows.append(
                {
                    "index": i,
                    "ok": True,
                    "status": 200,
                    "input_sha256": sha(key),
                    "base_input_sha256": sha(key),
                    "finish": finish,
                    "usage": usage,
                    "cached_tokens": hits,
                    "unexpected_reasoning": False,
                    "reasoning_chars": 0,
                    "text_preview": text,
                    "text_sha256": sha(text),
                    "start_s": 0,
                    "e2e_ms": first + step * (output - 1),
                    "ttft_ms": first if args.stream else None,
                    "tpot_ms": step if args.stream and output > 1 else None,
                }
            )
        return {"samples": rows, "peak_inflight": len(rows), "stats": bench.summary(rows, duration, args)}

    rounds = [batch(d, r) for r, d in enumerate(durations)]
    samples = [s for b in rounds for s in b["samples"]]
    profile = {"warmup": batch(90.0, -1), "rounds": rounds, "aggregate": bench.summary(samples, sum(durations), args)}
    if fixed_prefix:
        profile.update(prompt_tokens=100352, shared_tokens=97280)
    if name == "decode98":
        profile.update(endpoint="/v1/completions", temperature=0, instruction="test")
    return {"passed": True, "settings": settings, "server": {"model": "model", "fixture": False}, "profiles": {name: profile}}


def test_refuse_different_connection_reuse_policies() -> None:
    left, right = report("deepinfer"), report("vllm")
    right["settings"]["fresh_connections"] = True
    out = audit.compare(left, right)
    assert not out["all_equal_length"]
    assert out["profiles"]["short"]["observed_ratio"] is None
    left["settings"]["fresh_connections"] = True
    assert audit.compare(left, right)["all_strict"]


def test_client_process_counts_and_legacy_reports() -> None:
    left, right = report("deepinfer"), report("vllm")
    for side in (left, right):
        side["settings"]["warmup"] = 0
        del side["profiles"]["short"]["warmup"]
    del left["settings"]["client_processes"]
    assert audit.compare(left, right)["all_strict"]
    for side in (right, left):
        side["settings"]["client_processes"] = 2
        for batch in side["profiles"]["short"]["rounds"]:
            for i, sample in enumerate(batch["samples"]):
                sample.update(client_process=i, client_done_s=batch["stats"]["elapsed_s"])
        if side is right:
            row = audit.compare(left, right)["profiles"]["short"]
            assert row["observed_ratio"] is None and "different HTTP client_processes" in row["issues"]
    assert audit.compare(left, right)["all_strict"]
    assert audit.compare(left, right)["profiles"]["short"]["deepinfer"]["client_processes"] == 2
    batch = right["profiles"]["short"]["rounds"][0]
    for changes in ({"client_process": 1}, {"client_done_s": 0.001}, {"client_done_s": 100}, {"client_done_s": 0.2}):
        original = batch["samples"][0]
        batch["samples"][0] = {**original, **changes}
        if changes == {"client_done_s": 0.2}:
            batch["samples"][1]["start_s"] = 0.5  # Disjoint samples despite reported peak of two.
        assert audit.compare(left, right)["profiles"]["short"]["observed_ratio"] is None
        batch["samples"][0] = original


def test_pooled_wall_time_percentiles_and_direction() -> None:
    out = audit.compare(report("deepinfer"), report("vllm"))
    assert out["all_strict"] and out["all_equal_length"]
    row = out["profiles"]["short"]
    assert row["strict_ratio"]["throughput_x"] == 2
    assert row["strict_ratio"]["round_throughput_x"] == [3, 1.5]
    assert row["two_x"]["equal_length_aggregate"] and not row["two_x"]["strict_every_round"]
    assert row["deepinfer"]["recomputed"]["elapsed_s"] == 3
    assert row["deepinfer"]["recomputed"]["ttft_ms"] == {"p50": 20, "p95": 30, "count": 4}
    assert row["vllm"]["recomputed"]["ttft_ms"] == {"p50": 40, "p95": 60, "count": 4}
    assert row["equal_length_ratio"]["ttft_ms_speedup"] == {"p50": 2, "p95": 2}
    assert row["equal_length_ratio"]["tpot_ms_speedup"] == {"p50": 2, "p95": 2}


def test_floating_point_display_does_not_decide_two_x() -> None:
    out = audit.compare(report("deepinfer"), report("vllm", durations=(3, 2.999999)))
    row = out["profiles"]["short"]
    assert round(row["equal_length_ratio"]["throughput_x"], 3) == 2
    assert not row["two_x"]["equal_length_aggregate"]


def test_same_length_different_text_has_separate_audit() -> None:
    out = audit.compare(report("deepinfer"), report("vllm", text="other"))
    row = out["profiles"]["short"]
    assert out["all_equal_length"] and not out["all_strict"]
    assert row["different_pairs"]["text_sha256"] == 4 and row["different_pairs"]["completion_tokens"] == 0
    assert row["equal_length_ratio"]["throughput_x"] == 2 and row["strict_ratio"] is None
    assert row["two_x"]["strict_aggregate"] is None


@pytest.mark.parametrize("change", ["length", "finish"])
def test_same_total_does_not_imply_pairwise_equal_work(change: str) -> None:
    other = report("vllm", counts=(3, 5)) if change == "length" else report("vllm", finish="length")
    row = audit.compare(report("deepinfer"), other)["profiles"]["short"]
    assert row["observed_ratio"]["throughput_x"] == 2
    assert row["strict_ratio"] is row["equal_length_ratio"] is row["two_x"] is None


@pytest.mark.parametrize(
    "change",
    [
        "hash",
        "warmup_hash",
        "status",
        "reasoning",
        "top_level",
        "fixture",
        "model",
        "setting",
        "prompt",
        "summary",
        "latency",
        "concurrency",
        "missing",
        "engine",
        "reasoning_usage",
    ],
)
def test_invalid_or_incomparable_run_retains_raw_data(change: str) -> None:
    other = report("vllm", prompt=81 if change == "prompt" else 80)
    group = other["profiles"]["short"]
    sample = group["rounds"][0]["samples"][0]
    if change == "hash":
        sample["input_sha256"] = sha("wrong")
    elif change == "warmup_hash":
        group["warmup"]["samples"][0]["input_sha256"] = sha("warm")
    elif change == "status":
        sample["status"] = 429
    elif change == "reasoning":
        sample["unexpected_reasoning"] = True
    elif change == "reasoning_usage":
        sample["usage"]["completion_tokens_details"] = {"reasoning_tokens": 1}
    elif change == "top_level":
        other["passed"] = False
    elif change == "fixture":
        other["server"]["fixture"] = True
    elif change == "model":
        other["server"]["model"] = "another"
    elif change == "setting":
        other["settings"]["cards"] = 4
    elif change == "summary":
        group["aggregate"]["output_per_s"] *= 100
    elif change == "latency":
        sample["tpot_ms"] += 2
    elif change == "concurrency":
        group["rounds"][1]["peak_inflight"] = 1
    elif change == "missing":
        del group["rounds"][1]
    elif change == "engine":
        other["settings"]["engine"] = "deepinfer"
    row = audit.compare(report("deepinfer"), other)["profiles"]["short"]
    assert row["observed_ratio"] is row["equal_length_ratio"] is row["strict_ratio"] is row["two_x"] is None
    assert row["issues"] and row["vllm"]["reported"] == group["aggregate"]


@pytest.mark.parametrize(
    "prompt,block,status", [(80, None, "unknown"), (80, 128, "unknown_below_block"), (128, 128, "unknown"), (400, 128, "unknown")]
)
def test_missing_cache_does_not_mean_zero(prompt: int, block: int | None, status: str) -> None:
    original, other = report("deepinfer", prompt=prompt), report("vllm", prompt=prompt, hits=None)
    row = audit.compare(original, other, (128, block))["profiles"]["short"]
    assert row["cache"]["status"] == status
    assert row["equal_length_ratio"] and not row["strict_ratio"]
    assert row["vllm"]["recomputed"]["cached_tokens"] is None


def test_chat_known_different_cache_separate_from_length() -> None:
    row = audit.compare(report("deepinfer", prompt=500), report("vllm", prompt=500, hits=128))["profiles"]["short"]
    assert row["cache"]["status"] == "different" and row["cache"]["different_pairs"] == 4
    assert row["equal_length_ratio"] and row["strict_ratio"] is None


@pytest.mark.parametrize("hits", [None, 0, 97279, 97280])
def test_prefill_needs_known_target_hits(hits: int | None) -> None:
    original = report("deepinfer", name="prefill98", hits=97280)
    other = report("vllm", name="prefill98", hits=hits)
    row = audit.compare(original, other)["profiles"]["prefill98"]
    assert row["deepinfer"]["recomputed"]["ttft_ms"] is row["vllm"]["recomputed"]["tpot_ms"] is None
    if hits == 97280:
        assert row["strict_ratio"]["metric"] == "input_including_cache_per_s_per_card"
        assert row["strict_ratio"]["throughput_x"] == 2
        assert row["deepinfer"]["recomputed"]["input_uncached_per_s_per_card"] == pytest.approx(3072 * 4 / 3 / 8)
    else:
        assert row["observed_ratio"] is row["equal_length_ratio"] is row["strict_ratio"] is row["two_x"] is None


def decode(engine: str, **overrides: object) -> dict:
    return report(engine, **{"name": "decode98", "hits": 97280, "counts": (96, 96), "finish": "length", **overrides})


def test_decode98_output_per_second_with_cold_warmup_and_different_text() -> None:
    left, right = decode("deepinfer"), decode("vllm", text="different")
    left["profiles"]["decode98"]["warmup"] = decode("deepinfer", hits=0)["profiles"]["decode98"]["warmup"]
    result = audit.compare(left, right)
    assert result["all_equal_length"] and not result["all_strict"]
    row = result["profiles"]["decode98"]
    assert row["different_pairs"]["text_sha256"] == 4 and row["strict_ratio"] is None
    assert row["cache"]["status"] == "equal" and row["equal_length_ratio"]["metric"] == "output_per_s"
    assert row["deepinfer"]["recomputed"]["output_per_s"] == 4 * 96 / 3
    assert row["equal_length_ratio"]["throughput_x"] == 2
    assert row["equal_length_ratio"]["tpot_ms_speedup"]["p50"] == 2
    assert row["two_x"]["equal_length_aggregate"] and row["two_x"]["strict_aggregate"] is None


def test_decode98_cap_is_configurable_and_does_not_force_generation() -> None:
    sides = [decode(engine, counts=(1, 2), finish="stop") for engine in ("deepinfer", "vllm")]
    for side in sides:
        side["settings"]["max_tokens"] = 2
    result = audit.compare(*sides)
    assert result["all_strict"] and result["profiles"]["decode98"]["strict_ratio"]["throughput_x"] == 2
    assert result["profiles"]["decode98"]["deepinfer"]["recomputed"]["tpot_ms"]["count"] == 2


@pytest.mark.parametrize("left,right", [(None, None), (97280, None), (97280, 0), (97279, 97279), (97281, 97281)])
def test_decode98_requires_target_hits_on_both_sides(left: int | None, right: int | None) -> None:
    row = audit.compare(decode("deepinfer", hits=left), decode("vllm", hits=right))["profiles"]["decode98"]
    assert row["cache"]["status"] != "equal" and row["issues"]
    assert row["observed_ratio"] is row["equal_length_ratio"] is row["strict_ratio"] is row["two_x"] is None


@pytest.mark.parametrize("field", ["cached_tokens", "prompt_tokens"])
def test_decode98_rejects_individual_wrong_counts_even_if_aggregate_matches(field: str) -> None:
    sides = [decode("deepinfer"), decode("vllm")]
    for side in sides:
        rows = side["profiles"]["decode98"]["rounds"][1]["samples"]
        for sample, change in zip(rows, (-1, 1), strict=True):
            if field == "cached_tokens":
                sample["usage"]["prompt_tokens_details"][field] += change
                sample[field] += change
            else:
                sample["usage"][field] += change
                sample["usage"]["total_tokens"] += change
    row = audit.compare(*sides)["profiles"]["decode98"]
    assert row["issues"] and row["observed_ratio"] is row["equal_length_ratio"] is row["strict_ratio"] is None


@pytest.mark.parametrize("changed", [{"counts": (3, 5)}, {"finish": "length"}])
def test_decode98_different_generation_only_supports_observation(changed: dict) -> None:
    left = decode("deepinfer", counts=(4, 4), finish="stop")
    right = decode("vllm", **{"counts": (4, 4), "finish": "stop", **changed})
    row = audit.compare(left, right)["profiles"]["decode98"]
    assert row["observed_ratio"]["metric"] == "output_per_s" and row["observed_ratio"]["throughput_x"] == 2
    assert row["equal_length_ratio"] is row["strict_ratio"] is row["two_x"] is None


@pytest.mark.parametrize(
    "key,value",
    [
        ("stream", False),
        ("max_tokens", 1),
        ("seed", 43),
        ("suffix_mode", "phrase"),
        ("profile", "short"),
        ("endpoint", "/v1/chat/completions"),
        ("temperature", 0.1),
        ("prompt_tokens", 100351),
        ("shared_tokens", 97279),
    ],
)
def test_decode98_invalid_configuration_cannot_pass_even_if_identical(key: str, value: object) -> None:
    sides = [decode(engine, counts=(1, 1), finish="stop") for engine in ("deepinfer", "vllm")]
    for side in sides:
        target = side["settings"] if key in side["settings"] else side["profiles"]["decode98"]
        target[key] = value
    row = audit.compare(*sides)["profiles"]["decode98"]
    assert row["issues"] and row["observed_ratio"] is row["equal_length_ratio"] is None


@pytest.mark.parametrize("change", ["nonce", "instruction", "hash", "warmup"])
def test_decode98_requires_identical_workload(change: str) -> None:
    left, right = decode("deepinfer"), decode("vllm")
    profile = right["profiles"]["decode98"]
    if change == "nonce":
        right["settings"]["nonce"] = "01" * 16
    elif change == "instruction":
        profile["instruction"] = "different"
    else:
        batch = profile["warmup"] if change == "warmup" else profile["rounds"][0]
        batch["samples"][0]["input_sha256"] = sha("different")
    row = audit.compare(left, right)["profiles"]["decode98"]
    assert row["issues"] and row["observed_ratio"] is row["equal_length_ratio"] is None


def test_cli_fingerprints_and_preserves_sources(tmp_path: Path) -> None:
    paths = [tmp_path / "d.json", tmp_path / "v.json"]
    sources = [json.dumps(report(engine)) for engine in ("deepinfer", "vllm")]
    for path, text in zip(paths, sources, strict=True):
        path.write_text(text, encoding="utf8")
    audit_path = tmp_path / "audit.json"
    argv = [str(p) for p in paths] + ["--output", str(audit_path)]
    assert audit.main(argv) == 0
    assert json.loads(audit_path.read_text(encoding="utf8"))["source_sha256"]["deepinfer"] == sha(sources[0])
    with pytest.raises(SystemExit):
        audit.main(argv)
    assert [p.read_text(encoding="utf8") for p in paths] == sources
