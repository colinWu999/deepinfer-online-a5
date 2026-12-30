# SPDX-License-Identifier: Apache-2.0
"""Reject invalid session data even when a benchmark self-reports success."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pytest

from serving import verify_a5_session as audit
from serving.bench950 import Prompts, options


def prefill_report() -> dict:
    n, total, hit = audit.COUNT, audit.TOTAL, audit.CACHED
    prompts = Prompts(options([]), audit.MODEL, bytes(16))
    digest = hashlib.sha256()
    for i in range(n):
        item = prompts.make(i)
        digest.update(item.marker)
        digest.update(item.tail)
    stats = dict(
        succeeded=n,
        failed=0,
        input_tokens=n * total,
        cached_tokens=n * hit,
        input_uncached_tokens=n * (total - hit),
        output_tokens=n,
        elapsed_s=5,
        finish_reasons={"length": n},
        failure_reasons={},
        cached_tokens_histogram={str(hit): n},
        input_including_cache_per_s_per_card=n * total / 40,
        input_uncached_per_s_per_card=n * (total - hit) / 40,
    )
    samples = [dict(index=i, start_s=i // 256, duration_s=0.99, failure=None, cached=hit, finish="length") for i in reversed(range(n))]
    return dict(
        passed=True,
        fixture=False,
        model=audit.MODEL,
        mode="prefill",
        dedicated_prefill=True,
        cards=8,
        requests=n,
        concurrency=256,
        peak_inflight=256,
        client_pools=32,
        input_per_request=total,
        requested_shared_tokens=hit,
        suffix_mode="phrase",
        suffix_tokens=total - hit,
        output_limit=1,
        seed=42,
        stream=False,
        temperature=0,
        checks=dict(same_deployment=True, zero_failures=True, observed_concurrency=True, all_cards_measured=True, actual_cache_hits=True),
        requests_by_rank=[n // 8] * 8,
        stats=stats,
        samples=samples,
        nonce="00" * 16,
        measured_suffix_sha256=digest.hexdigest(),
        warmup_batch=32,
        minimum_warmup_rounds=3,
        maximum_warmup_rounds=8,
        warmup=[
            dict(
                round=i,
                peak_inflight=32,
                stats=dict(succeeded=32, failed=0, cached_tokens_histogram={str(hit): 32}),
                requests_by_rank=[4] * 8,
            )
            for i in range(1, 4)
        ],
    )


def test_prefill_out_of_order_and_duplicate_nonce() -> None:
    data = prefill_report()
    assert audit.prefill(data) == 5
    with pytest.raises(ValueError, match="Duplicate"):
        audit.verify([data, data], [{}, {}], [({}, {}), ({}, {})])


@pytest.mark.parametrize("mutation", ["index", "clock", "peak", "fixture", "warmup", "hit", "failure", "rank", "digest", "rate"])
def test_prefill_reject(mutation: str) -> None:
    data = prefill_report()
    row = data["samples"][0]
    if mutation == "index":
        row["index"] = 0
    elif mutation == "clock":
        row["duration_s"] = 1.2
    elif mutation == "peak":
        row["start_s"] = 0
    elif mutation == "fixture":
        data["fixture"] = True
    elif mutation == "warmup":
        data["warmup"][0]["stats"]["failed"] = 1
    elif mutation == "hit":
        row["cached"] = None
    elif mutation == "failure":
        row["failure"] = "timeout"
    elif mutation == "rank":
        data["requests_by_rank"][-1] -= 1
    elif mutation == "digest":
        data["nonce"] = "11" * 16
    elif mutation == "rate":
        data["stats"]["input_including_cache_per_s_per_card"] *= 2
    with pytest.raises(ValueError):
        audit.prefill(data)


def test_refuse_unrelated_parity_inputs() -> None:
    samples = [dict(sha256=f"{i:064x}", text="A") for i in range(64)]
    base = dict(model=audit.MODEL, nonempty=64, samples=samples)
    with pytest.raises(ValueError, match="Different input"):
        audit.parity(base, dict(base, different=[1]))
    with pytest.raises(ValueError, match="Unexpected parity input"):
        audit.parity(base, dict(base, different=[]))


def test_rebuild_chat_prompts(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = dict(
        profile="short",
        cards=8,
        requests=2048,
        repeat=1,
        client_processes=8,
        warmup=512,
        concurrency=512,
        max_tokens=96,
        seed=81512,
        stream=True,
        fresh_connections=True,
        thinking_style="effort",
        short_rows=6,
    )

    def batch(warm: bool) -> dict:
        expected = audit.chat_input(argparse.Namespace(**cfg), audit.MODEL, "short", 0, warm)
        return dict(
            samples=[
                dict(
                    usage=dict(prompt_tokens=148, completion_tokens=96),
                    input_sha256=expected.input_sha256,
                    cached_tokens=0,
                    finish="length",
                )
            ]
        )

    group = dict(warmup=batch(True), rounds=[batch(False)])
    common = dict(profiles={"short": group}, server=dict(model=audit.MODEL, fixture=False))
    left, right = (dict(common, settings=dict(cfg, engine=engine)) for engine in ("deepinfer", "vllm"))
    mock = dict(
        equal_length_ratio={"throughput_x": 1.5},
        issues=[],
        cache=dict(status="equal"),
        pairs=1,
        different_pairs={},
        deepinfer={"recomputed": {}},
        vllm={"recomputed": {}},
    )
    monkeypatch.setattr(audit, "compare", lambda *_: {"profiles": {"short": mock}})
    assert audit.mixed(left, right, 81512)["throughput_x"] == 1.5
    with pytest.raises(ValueError, match="seed"):
        audit.mixed(left, right, 82512)
    row = group["rounds"][0]["samples"][0]
    for k, bad in (("input_sha256", "0" * 64), ("cached_tokens", 128), ("finish", "stop")):
        original = row[k]
        row[k] = bad
        with pytest.raises(ValueError):
            audit.mixed(left, right, 81512)
        row[k] = original


def test_cli_invalid_file_no_output(tmp_path: Path) -> None:
    source = tmp_path / "bad.json"
    source.write_text("null", encoding="utf8")
    out = tmp_path / "out.json"
    assert (
        audit.main(
            ["--prefill", str(source), str(source), "--parity", "a", "b", "--mixed", "c", "d", "--mixed", "e", "f", "--output", str(out)]
        )
        == 1
    )
    assert not out.exists()
