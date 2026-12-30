# SPDX-License-Identifier: Apache-2.0
"""Verify optional EPLB deltas using the benchmark's existing mock HTTP service."""

from __future__ import annotations

import httpx
import pytest

from serving.tests.test_bench950 import Gateway, measure


def run(monkeypatch: pytest.MonkeyPatch, scenario: str, *, normal: bool = False) -> tuple[int, dict]:
    snapshots = []
    original = Gateway.reply

    async def reply(self: Gateway, req: httpx.Request) -> httpx.Response:
        response = await original(self, req)
        if req.url.path != "/metrics":
            return response
        snapshots.append(self.requests)
        if scenario == "legacy" or self.requests < 8:
            return response
        role = "normal" if self.normal else "prefill"
        final = self.requests == 16
        counts = [5, 2] if final and scenario != "idle" else [3, 1]
        elapsed = [350000, 37000] if final and scenario != "idle" else [120000, 20000]
        if final and scenario == "count_reset":
            counts[1] = 0  # Aggregate still increases.
        if final and scenario == "time_reset":
            elapsed[1] = 1000
        lines = [response.text]
        for rank in (1, 0):
            if not (scenario == "missing_before" and rank == 1 and not final):
                lines.append(f'deepinfer_rank{{rank="{rank}",field="eplb_rearrangements",role="{role}"}} {counts[rank]}.0')
            if scenario == "missing_after" and rank == 0 and final:
                continue
            value = f"{elapsed[rank]:e}"
            if final and rank == 1 and scenario in ("NaN", "0.25", "-1", "invalid"):
                value = scenario
            lines.append(f'deepinfer_rank{{role="{role}",field="eplb_rearrange_us",rank="{rank}"}} {value}')
            if final and rank == 1 and scenario == "duplicate":
                lines.append(lines[-1])
        return httpx.Response(200, text="\n".join(lines))

    monkeypatch.setattr(Gateway, "reply", reply)
    result = measure(monkeypatch, "restart" if scenario == "restart" else "", *(["--normal"] if normal else []))
    # Initial sample, two warmup rounds, and one measured sample. No extra GETs.
    assert snapshots == [0, 4, 8, 16]
    return result


@pytest.mark.parametrize("normal", [False, True])
def test_only_measured_eplb_deltas(monkeypatch: pytest.MonkeyPatch, normal: bool) -> None:
    code, report = run(monkeypatch, "active", normal=normal)
    assert code == 0 and report["passed"]
    assert all("eplb" not in entry for entry in report["warmup"])
    assert report["eplb"] == {
        "rearrangements_by_rank": [2, 1],
        "rearrange_us_by_rank": [230000, 17000],
        "rearrangements": 3,
        "rearrange_us": 247000,
    }


def test_complete_idle_snapshot_reports_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    code, report = run(monkeypatch, "idle")
    assert code == 0 and report["eplb"]["rearrangements"] == report["eplb"]["rearrange_us"] == 0
    assert report["eplb"]["rearrangements_by_rank"] == report["eplb"]["rearrange_us_by_rank"] == [0, 0]


@pytest.mark.parametrize(
    "scenario",
    ["legacy", "missing_before", "missing_after", "count_reset", "time_reset", "NaN", "0.25", "-1", "invalid", "duplicate", "restart"],
)
def test_omit_unverifiable_eplb(monkeypatch: pytest.MonkeyPatch, scenario: str) -> None:
    code, report = run(monkeypatch, scenario)
    assert "eplb" not in report
    assert code == int(scenario == "restart")
    assert report["passed"] == (scenario != "restart")
