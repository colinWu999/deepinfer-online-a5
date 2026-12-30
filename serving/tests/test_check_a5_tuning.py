# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for complete, matched pure-P replays."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from serving import check_a5_tuning as audit
from serving.bench950 import Sample, options, summary
from serving.tests.test_verify_a5_session import prefill_report


def counters(n: int) -> dict:
    return dict(
        rearrangements=n, rearrange_us=n * 234000, rearrangements_by_rank=[n] + [0] * 7, rearrange_us_by_rank=[n * 234000] + [0] * 7
    )


def test_counters_distinguish_unreported_from_zero() -> None:
    data = counters(0)
    assert audit._eplb({"eplb": data}) == data
    with pytest.raises(ValueError, match="Missing"):
        audit._eplb({})


@pytest.mark.parametrize("mutation", ["sum", "ranks", "bool", "negative", "leader", "time"])
def test_reject_invalid_measurements(mutation: str) -> None:
    data = counters(1)
    if mutation == "sum":
        data["rearrange_us"] += 1
    elif mutation == "ranks":
        data["rearrange_us_by_rank"].pop()
    elif mutation == "bool":
        data["rearrangements_by_rank"][0] = True
    elif mutation == "negative":
        data["rearrangements_by_rank"][0] = data["rearrangements"] = -1
    elif mutation == "leader":
        data["rearrangements_by_rank"].reverse()
    elif mutation == "time":
        data.update(rearrange_us=0, rearrange_us_by_rank=[0] * 8)
    with pytest.raises(ValueError):
        audit._eplb({"eplb": data})


def test_ticket_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    data = prefill_report()
    data.update(
        suffix_mode="records",
        records_version=1,
        records_instruction=audit.RECORD_PROMPT.strip(),
        records_tokenizer_sha256=audit.VOCAB_SHA256,
        measured_suffix_sha256="b" * 64,
    )
    data["stats"] = summary([Sample(**row) for row in data["samples"]], 5.0, options([]))
    monkeypatch.setattr(audit, "_suffix", lambda *_: "b" * 64)
    assert audit._auxiliary(data, True) == 5.0
    data["measured_suffix_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="digest"):
        audit._auxiliary(data, True)
    data["samples"][4]["cached"] = None
    with pytest.raises(ValueError, match="cache"):
        audit._auxiliary(data, True)


@pytest.fixture()
def results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Isolate session bookkeeping from the expensive records generator.
    monkeypatch.setattr(audit, "prefill", lambda r: r["seconds"])
    monkeypatch.setattr(audit, "_auxiliary", lambda r, _: r["seconds"])
    monkeypatch.setattr(audit, "parity", lambda a, b: audit.require(a == b, "parity failure"))
    for i, (name, reference) in enumerate(audit.REFERENCE_FILES.items()):
        raw = dict(
            checks={"zero_failures": True},
            requests=1280 if name != "warm" else 256,
            seconds=(50, 20, 30, 21)[i],
            nonce=f"{i:032x}",
            measured_suffix_sha256=f"{i:064x}",
            deployment="old" if name == "records" else "base",
        )
        (tmp_path / (reference + ".json")).write_text(json.dumps(raw), encoding="utf-8")
        raw.update(eplb=counters(i), deployment="new")
        (tmp_path / ("trialp" + name + ".json")).write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "p6eq.json").write_text("{}", encoding="utf-8")
    (tmp_path / "trialpeq.json").write_text("{}", encoding="utf-8")
    return tmp_path


def test_wall_time_and_combined_metrics(results: Path) -> None:
    out = audit.audit(results, ["trial"])
    assert len(out["source_sha256"]) == 10
    trial = out["trials"]["trial"]
    assert trial["phrase"]["elapsed_s"] == 50
    assert trial["phrase"]["input_including_cache_per_s_per_card"] == 2560 * 100352 / 8 / 50
    assert trial["phrase"]["eplb"] == counters(3)
    assert trial["phrase"]["baseline_ratio"] == 1
    assert trial["records"]["elapsed_s"] == 21
    assert trial["records"]["baseline_ratio"] == 1
    assert "article_ratio" not in trial["records"]


def test_separate_different_tickets(results: Path) -> None:
    file = results / "trialprecords.json"
    data = json.loads(file.read_bytes())
    data.update(nonce="1" * 32, measured_suffix_sha256="a" * 64)
    file.write_text(json.dumps(data), encoding="utf-8")
    trial = audit.audit(results, ["trial"])["trials"]["trial"]
    assert trial["records"]["same_input"] is False and trial["records"]["baseline_ratio"] is None
    assert trial["phrase"]["baseline_ratio"] == 1


@pytest.mark.parametrize("reason", ["missing", "parity", "different_nonce", "duplicate", "failed", "deployment", "no_counter"])
def test_never_publish_partial_data(results: Path, reason: str) -> None:
    file = results / "trialpfull.json"
    data = json.loads(file.read_bytes())
    tags = ["trial"]
    if reason == "missing":
        tags.append("incomplete")
    elif reason == "parity":
        (results / "trialpeq.json").write_text('{"changed":true}', encoding="utf-8")
    elif reason == "different_nonce":
        data["nonce"] = "1" * 32
    elif reason == "duplicate":
        tags.append("trial")
    elif reason == "failed":
        data["checks"]["zero_failures"] = False
    elif reason == "deployment":
        data["deployment"] = "changed"
    elif reason == "no_counter":
        del data["eplb"]
    file.write_text(json.dumps(data), encoding="utf-8")
    output = results / "audit.json"
    assert audit.main([str(results), *tags, "--output", str(output)]) == 1
    assert not output.exists()


def test_cli_preserves_previous_output(results: Path) -> None:
    output = results / "audit.json"
    cmd = [str(results), "trial", "--output", str(output)]
    assert audit.main(cmd) == 0
    assert "trial" in json.loads(output.read_bytes())["trials"]
    saved = output.read_bytes()
    assert audit.main(cmd) == 1
    assert output.read_bytes() == saved
