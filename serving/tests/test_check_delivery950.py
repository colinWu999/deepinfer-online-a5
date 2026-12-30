# SPDX-License-Identifier: Apache-2.0
"""Checks for visible rankings only. Synthetic previews, no remote requests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from serving import bench_compare950 as bench
from serving import check_delivery950 as check

DATA = {"S0001": 20, "S0002": 124, "S0003": 170, "S0004": 23, "S0005": 26, "S0006": 25}
INTRO = "配送日报：延迟订单最多的3个站点为："


def test_visible_site_ids_ignore_order_and_other_claims() -> None:
    good = INTRO + "S0005（26单）、S0002（124单）、S0003（170单）。其中S0006时长很高。"
    assert check.evaluate(DATA, good)["verdict"] == "correct"
    assert check.evaluate(DATA, good.replace("26单", "999单"))["verdict"] == "correct"
    result = check.evaluate(DATA, good.replace("S0005", "S0006"))
    assert result["verdict"] == "incorrect" and result["cutoff"] == 26
    assert result["required"] == ["S0002", "S0003"] and result["eligible_at_cutoff"] == ["S0005"]


def test_ties_at_cutoff_never_displace_leaders() -> None:
    ties = {**DATA, "S0001": 26, "S0006": 26}
    for station in ("S0001", "S0005", "S0006"):
        result = check.evaluate(ties, INTRO + "S0002、S0003、" + station)
        assert result["multiple_valid_sets"] and result["verdict"] == "correct"
    assert check.evaluate(ties, INTRO + "S0001、S0005、S0006")["verdict"] == "incorrect"
    assert check.evaluate(dict.fromkeys(DATA, 0), INTRO + "S0001、S0004、S0005")["verdict"] == "correct"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "S0003、S0002、S0005",
        "延迟率前三名：S0003、S0002、S0005",
        INTRO + "S0003、S0002、S00",
        INTRO + "S0003、S0003、S0002。可能因S0005",
        INTRO + "S0003、S0002、S00050",
        INTRO + "S0003（170单）、S0002。建议向S0005调度",
        "X" * 155 + INTRO + "S0003、S0002、S0005",
    ],
)
def test_truncated_or_ambiguous_is_unknown(text: str) -> None:
    assert check.evaluate(DATA, text)["verdict"] == "unknown"


@pytest.mark.parametrize(
    "text",
    [
        "延迟最多的3站为：S0003、S0002、S0005",
        "延迟订单最多的前三为：S0002延迟124单，S0003延迟170单，S0005延迟26单",
        "延迟订单最多的三个站点为：S0003（延迟170单，订单806，平均73分钟）、S0002（延迟124单，订单886，平均38分钟）、S0005",
        "**延迟订单最多的3个站点**： S0003，延迟170单；S0002，延迟124单；S0005",
        INTRO + "S0003、S0003、S0002及S0005。后续提及S0004",
    ],
)
def test_list_variants(text: str) -> None:
    assert check.evaluate(DATA, text)["verdict"] == "correct"


def fixture(path: Path, engine: str, style: str = "effort") -> dict:
    args = bench.options(
        ["--engine", engine, "--profile", "short", "--requests", "2", "--repeat", "1", "--concurrency", "2", "--thinking-style", style]
    )
    samples = []
    for i in range(2):
        inp = bench.chat_input(args, "model", "short", i, False)
        lines = json.loads(inp.body)["messages"][0]["content"].splitlines()[3:-1]
        leaders = sorted((s.split(",") for s in lines), key=lambda f: -int(f[2]))[:3]
        text = INTRO + "、".join(f[0] for f in leaders)
        if i == 1 and engine == "vllm":
            text = INTRO + "S0001"
        samples.append(
            {"index": i, "ok": True, "text_preview": text, "input_sha256": inp.input_sha256, "base_input_sha256": inp.base_input_sha256}
        )
    data = {
        "passed": True,
        "settings": vars(args),
        "server": {"model": "model", "fixture": False},
        "profiles": {"short": {"warmup": {"samples": [{}]}, "rounds": [{"samples": samples}]}},
    }
    path.write_text(json.dumps(data), encoding="utf8")
    return data


def test_rebuild_verify_and_pair_with_unknown(tmp_path: Path) -> None:
    left, right = tmp_path / "left.json", tmp_path / "right.json"
    fixture(left, "deepinfer")
    fixture(right, "vllm")
    result = check.audit([left, right])
    assert result["all_runs"]["deepinfer"]["correct"] == 2
    assert result["all_runs"]["vllm"]["coverage_pct"] == 50
    assert result["paired"]["both_correct"] == result["paired"]["unknown"] == 1
    assert result["paired_by_concurrency"]["2"]["decidable"] == 1
    assert result["reports"][1]["examples"]["unknown"][0]["index"] == 1
    assert check.audit([left])["paired"]["vllm_correct_pct_of_decidable"] is None
    with pytest.raises(ValueError, match="Duplicate"):
        check.audit([right, right])


def test_hashes_gate_reconstructed_and_paired_data(tmp_path: Path) -> None:
    left, right = tmp_path / "left.json", tmp_path / "right.json"
    source = fixture(left, "deepinfer")
    fixture(right, "vllm", "thinking")
    with pytest.raises(ValueError, match="byte-identical"):
        check.audit([left, right])
    source["profiles"]["short"]["rounds"][0]["samples"][1]["input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="hash mismatch"):
        check.verify(source)
