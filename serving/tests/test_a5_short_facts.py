# SPDX-License-Identifier: Apache-2.0
"""Small synthetic inputs for the short chat extraction check."""

from __future__ import annotations

import hashlib

import pytest

from serving.a5_short_facts import _scores, evaluate
from serving.bench_compare950 import chat_input, options

DELAYS = dict(S0001=87, S0002=76, S0003=65, S0004=65, S0005=44, S0006=0)
HEADING = "延迟订单最多的3个站点为："


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("S0001（87单）、S0002（76单）、S0003（65单）。", (True, True)),
        ("S0001（87单）、S0002延迟76单、S0004与S0003并列第三（各65单）。", (True, True)),
        ("S0001，延迟87单；S0002（延迟76单）；S0004（65单）。", (True, True)),
        ("S0001（87单）、S0001（87单）、S0002（76单）、S0003（65单）。", (True, True)),
        ("S0001（87单）、S0002（76单）、S0005（44单）。", (False, True)),
        ("S0002（76单）、S0001（87单）、S0003（65单）。", (False, True)),
        ("S0001（87单）、S0002（76单）、S0003（66单）。", (True, False)),
        ("S0001（87单）、S0002（76单）、S0007（65单）。", (False, False)),
        ("S0001（87单）、S0002（76单）、S0003（6", (True, None)),
        ("S0001（87单）、S0002（76单）、S0003订单量65单。", (True, None)),
        ("S0001（87单）、S0002（76单）、S0003（65分钟）。", (True, None)),
        ("S0001（87单）、S0002（76单）、S0002（76单）。另有S0003（65单）。", (None, None)),
        ("S0001（87单）、S0002（76单）、S00030（65单）。", (None, None)),
        ("S0001（87单）、S0002（76单）、XS0003（65单）。", (None, None)),
    ],
)
def test_station_scores(answer: str, expected: tuple) -> None:
    assert _scores(HEADING + answer, DELAYS) == expected


def test_tied_leaders_and_unrelated_lists() -> None:
    text = "S0002和S0001并列（各87单）、S0004（65单）。"
    assert _scores(HEADING + text, {**DELAYS, "S0002": 87}) == (True, True)
    assert _scores("总订单数最多的站点为" + text, DELAYS) == (None, None)
    assert _scores("S0006待复核。" + HEADING + text, DELAYS) == (None, None)


def _report() -> dict:
    model = "synthetic"
    args = options(["--engine", "deepinfer", "--profile", "short", "--requests", "3", "--concurrency", "1", "--repeat", "1"])
    samples = []
    for i, text in enumerate([HEADING + "S0009（1单）、S0008（2单）、S0007（3单）", "数据不足", "计" * 160]):
        samples.append(
            {
                "index": i,
                "ok": True,
                "input_sha256": chat_input(args, model, "short", i, False).input_sha256,
                "text_preview": text,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
        )
    return {
        "settings": vars(args),
        "server": {"model": model},
        "profiles": {"short": {"rounds": [{"samples": samples}], "warmup": {"samples": []}}},
        "passed": True,
    }


def test_measured_denominators() -> None:
    r = evaluate(_report())
    assert r["requests"] == 3 and r["preview_at_limit"] == 1
    assert r["combined"] == r["ranking"] == r["counts"] == dict(assessed=1, matched=0, mismatched=1, unassessed=2)


@pytest.mark.parametrize("field", ["input_sha256", "text_sha256", "index", "ok", "text_preview"])
def test_invalid_evidence(field: str) -> None:
    r = _report()
    r["profiles"]["short"]["rounds"][0]["samples"][0][field] = "0" * 64
    with pytest.raises(ValueError):
        evaluate(r)


def test_rebuild_inputs_and_check_completeness() -> None:
    r = _report()
    r["settings"]["seed"] += 1
    with pytest.raises(ValueError, match="input digest"):
        evaluate(r)
    r["profiles"]["short"]["rounds"][0]["samples"].pop()
    with pytest.raises(ValueError, match="Missing requests"):
        evaluate(r)
