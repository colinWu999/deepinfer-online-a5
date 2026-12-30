# SPDX-License-Identifier: Apache-2.0
"""Exercise the side-by-side client on in-process OpenAI responses, without hardware."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
from types import SimpleNamespace

import httpx
import pytest

from serving import bench950 as single
from serving import bench_compare950 as bench
from serving import bench_mixed950 as mixed


def settings(engine: str, *flags: str) -> argparse.Namespace:
    return bench.options(["--engine", engine, "--requests", "2", "--concurrency", "2", "--warmup", "1", "--repeat", "2", *flags])


@pytest.mark.parametrize("engine", ["vllm", "deepinfer"])
def test_decode98_distinct_streamed_completions(engine: str) -> None:
    args = settings(engine, "--profile", "decode98")
    warm, batches = bench.prepare(args, "model", "decode98")
    bodies = [item.body for item in warm + sum(batches, [])]
    assert args.suffix_mode == "records" and args.stream
    assert len({body.marker for body in bodies}) == 5
    for body in bodies:
        data = json.loads(body.head + body.marker + body.tail)
        assert len(data["prompt"]) == 100352 and data["stream"] and data["stream_options"]["include_usage"]
        assert data["max_tokens"] == 96 and data["temperature"] == 0 and data["seed"] == 42
        assert not {"ignore_eos", "min_tokens", "stop"} & data.keys()
        assert single._tokenizer(single.VOCAB).decode(data["prompt"][-128:]).endswith(bench.DECODE_TASK)
    assert len({body.head for body in bodies}) == 1


@pytest.mark.parametrize("invalid", [("--suffix-mode", "phrase"), ("--seed", "3"), ("--max-tokens", "1")])
def test_decode98_invalid_flags(invalid: tuple[str, str]) -> None:
    with pytest.raises(SystemExit):
        settings("deepinfer", "--profile", "decode98", *invalid)


class Gateway:
    def __init__(self, engine: str, fault: str) -> None:
        self.engine, self.fault = engine, fault
        self.bodies: list[bytes] = []

    async def reply(self, req: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)
        assert req.headers["Authorization"] == "Bearer secret-" + self.engine
        if req.url.path == "/v1/models":
            model = "model-fixture" if self.fault == "fixture" else "model"
            return httpx.Response(200, json={"data": [{"id": model}]})
        body = await req.aread()
        assert len(body) == int(req.headers["content-length"])
        self.bodies.append(body)
        data = json.loads(body)
        assert not {"ignore_eos", "min_tokens", "stop"} & data.keys()
        chat = req.url.path == "/v1/chat/completions"
        assert chat or req.url.path == "/v1/completions"
        if self.fault == "warmup" or (self.fault == "http" and len(self.bodies) == 2):
            return httpx.Response(429, json={"error": {"message": "private error detail"}})
        fault = self.fault if self.fault.startswith("all_") or len(self.bodies) == 2 else ""
        n_in, n_out, hits = (170, 4, 0) if chat else (100352, 1, 97280)
        usage = {
            "prompt_tokens": n_in,
            "completion_tokens": n_out,
            "total_tokens": n_in + n_out,
            "prompt_tokens_details": {"cached_tokens": hits},
            "completion_tokens_details": {"reasoning_tokens": 0},
        }
        if fault == "invalid_total":
            usage["total_tokens"] = n_out
        if fault == "bad_prompt":
            usage["prompt_tokens"] = n_in + 1
            usage["total_tokens"] += 1
        if fault == "bad_hits":
            usage["prompt_tokens_details"]["cached_tokens"] = n_in + 1
        if fault == "usage_reasoning":
            usage["completion_tokens_details"]["reasoning_tokens"] = 1
        if fault == "all_unknown":
            usage["prompt_tokens_details"] = None
        if fault == "all_cold":
            usage["prompt_tokens_details"]["cached_tokens"] = 0
        if fault in {"missing", "all_missing"}:
            usage = None
        text = "" if fault == "empty" else "数据正常" if chat else "A"
        if fault == "tag":
            text = "<think>hidden</think>normal"
        reason = "stop" if chat else "length"
        if not data.get("stream"):
            return httpx.Response(200, json={"choices": [{"index": 0, "text": text, "finish_reason": reason}], "usage": usage})
        assert data["stream_options"]["include_usage"]
        frames = []
        if chat:
            first = {"role": "assistant", "content": None}
            if fault in ("reasoning_content", "reasoning"):
                first[fault] = "unexpected"
            frames.append({"choices": [{"index": 0, "delta": first, "finish_reason": None}], "usage": None})
        field = {"delta": {"content": text}} if chat else {"text": text}
        frames.append({"choices": [{"index": 0, **field, "finish_reason": reason, "stop_reason": 10000}]})
        if usage is not None:
            frames.append({"choices": [], "usage": usage})
        if fault == "error":
            frames.append({"error": {"message": "private error detail"}})
        sse = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
        if fault != "truncated":
            sse += "data: [DONE]\n\n"
        return httpx.Response(200, text=sse)


def measure(
    monkeypatch: pytest.MonkeyPatch,
    engine: str = "vllm",
    fault: str = "",
    *flags: str,
    reference: dict | None = None,
) -> tuple[int, Gateway, dict]:
    for name in ("vllm", "deepinfer"):
        monkeypatch.setenv(f"{name.upper()}_API_KEY", "secret-" + name)
    args = settings(engine, *flags)
    buffer = io.StringIO()
    monkeypatch.setattr(buffer, "close", lambda: None)
    args.output = SimpleNamespace(open=lambda *a, **kw: buffer)
    if reference:
        args.reference = SimpleNamespace(read_bytes=lambda: json.dumps(reference).encode())
    gateway = Gateway(engine, fault)
    rc = asyncio.run(bench.benchmark(args, httpx.MockTransport(gateway.reply)))
    assert "private error detail" not in buffer.getvalue() and "secret-" not in buffer.getvalue()
    return rc, gateway, json.loads(buffer.getvalue())


def test_native_and_vllm_reuse_identical_mixed_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    code, native, ref = measure(monkeypatch, "deepinfer")
    assert code == 0 and ref["passed"]
    code, remote, report = measure(monkeypatch, reference=ref)
    assert code == 0 and report["audit"]["same_load_settings"] and report["audit"]["both_passed"]
    assert native.bodies == remote.bodies and len(remote.bodies) == 10
    for i, name in enumerate(("short", "long")):
        offset = 5 * i
        batch = remote.bodies[offset : offset + 5]
        assert batch[0] == mixed.payload(settings("deepinfer"), "model", name, 0, True)
        assert batch[1] == mixed.payload(settings("deepinfer"), "model", name, 0, False)
        assert batch[1:3] == batch[3:]
        check = report["audit"]["profiles"][name]
        assert check["same_request_bytes"] and check["same_warmup_bytes"] and check["same_prompt_lengths"]
        assert check["same_text_count"] == check["same_finish_count"] == 4
        group = report["profiles"][name]
        rec = group["rounds"][0]["samples"][0]
        assert rec["input_sha256"] == rec["base_input_sha256"] == hashlib.sha256(batch[1]).hexdigest()
        assert rec["stop_reason"] == 10000 and rec["text_preview"] == "数据正常" and rec["usage"]["completion_tokens"] == 4
        agg = group["aggregate"]
        assert agg["finish_reasons"] == {"stop": 4} and agg["output_tokens"] == 16
        assert agg["output_per_s"] == pytest.approx(16 / sum(r["stats"]["elapsed_s"] for r in group["rounds"]))
        assert agg["ttft_ms"]["count"] == agg["tpot_ms"]["count"] == 4


def test_tpot_uses_actual_output_count_and_first_visible_text(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> dict:
        args = settings("vllm")
        headers = {"Authorization": "Bearer secret-vllm"}
        transport = httpx.MockTransport(Gateway("vllm", "").reply)
        async with httpx.AsyncClient(base_url=args.url, headers=headers, transport=transport) as client:
            clock = iter([1.0, 1.2, 1.5])
            monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
            return await bench.request(client, args, bench.chat_input(args, "model", "short", 0, False), 0, 0.0)

    rec = asyncio.run(run())
    assert rec["ttft_ms"] == pytest.approx(200) and rec["tpot_ms"] == pytest.approx(100)


@pytest.mark.parametrize("style", ["effort", "template", "template-thinking", "server"])
def test_explicit_thinking_overrides_change_actual_hash(monkeypatch: pytest.MonkeyPatch, style: str) -> None:
    rc, _, ref = measure(monkeypatch, "deepinfer", "", "--profile", "short")
    assert rc == 0
    rc, remote, report = measure(monkeypatch, "vllm", "", "--profile", "short", "--thinking-style", style, reference=ref)
    assert rc == 0
    check = report["audit"]["profiles"]["short"]
    assert check["same_base_inputs"] and not check["same_request_bytes"]
    actual = json.loads(remote.bodies[1])
    assert "thinking" not in actual
    if style == "template":
        assert actual["chat_template_kwargs"] == {"enable_thinking": False}
    if style == "template-thinking":
        assert actual["chat_template_kwargs"] == {"thinking": False}
    if style == "effort":
        assert actual["reasoning_effort"] == "none"


def test_previous_mixed_report_retains_actual_hashes(monkeypatch: pytest.MonkeyPatch) -> None:
    code, _, old = measure(monkeypatch, "deepinfer")
    assert code == 0
    del old["settings"]["engine"], old["settings"]["stream"]
    for profile in old["profiles"].values():
        for batch in [profile["warmup"], *profile["rounds"]]:
            for record in batch["samples"]:
                del record["base_input_sha256"], record["cached_tokens"]
    code, _, current = measure(monkeypatch, reference=old)
    assert code == 0 and current["audit"]["reference_engine"] == "bench_mixed950"
    for item in current["audit"]["profiles"].values():
        assert item["same_request_bytes"] and item["same_reported_cache_hits"] and item["same_output_lengths"]


@pytest.mark.parametrize(
    "fault",
    [
        "reasoning_content",
        "reasoning",
        "tag",
        "usage_reasoning",
        "http",
        "truncated",
        "invalid_total",
        "bad_hits",
        "missing",
        "error",
        "empty",
    ],
)
def test_bad_chat_responses_are_excluded(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    rc, _, report = measure(monkeypatch, "vllm", fault, "--profile", "short")
    assert rc and not report["passed"]
    agg = report["profiles"]["short"]["aggregate"]
    assert agg["succeeded"] == 3 and agg["failed"] == 1 and agg["output_tokens"] == 12
    if fault in {"reasoning_content", "reasoning", "tag", "usage_reasoning"}:
        assert agg["unexpected_reasoning"] == 1 and agg["failures"] == {"unexpected_reasoning": 1}


@pytest.mark.parametrize("stream", [True, False])
def test_prefill_replays_bench950_bytes_disjoint_across_rounds(monkeypatch: pytest.MonkeyPatch, stream: bool) -> None:
    flags = ["--profile", "prefill98", "--nonce", "a7" * 16, *(["--stream"] if stream else [])]
    rc, native, ref = measure(monkeypatch, "deepinfer", "", *flags)
    assert not rc
    rc, remote, report = measure(monkeypatch, "vllm", "", *flags, reference=ref)
    assert not rc and native.bodies == remote.bodies and len(set(remote.bodies)) == 5
    prompts = single.Prompts(single.options(["--stream"] if stream else []), "model", bytes.fromhex("a7" * 16))
    p = prompts.make(0)
    assert remote.bodies[1] == p.head + p.marker + p.tail
    group = report["profiles"]["prefill98"]
    assert group["rounds"][0]["samples"][0]["input_sha256"] == hashlib.sha256(remote.bodies[1]).hexdigest()
    stats = group["aggregate"]
    assert stats["all_hits_verified"] and stats["input_tokens"] == 4 * 100352
    assert stats["cached_tokens_histogram"] == {"97280": 4}
    assert stats["input_uncached_per_s_per_card"] == pytest.approx(4 * 3072 / stats["elapsed_s"] / 8)
    assert (stats["ttft_ms"] is not None) is stream and stats["tpot_ms"] is None


@pytest.mark.parametrize("fault", ["all_missing", "all_unknown", "missing", "all_cold"])
def test_prefill_unknown_cache_never_substitutes_target(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    code, _, report = measure(monkeypatch, "vllm", fault, "--profile", "prefill98")
    stats = report["profiles"]["prefill98"]["aggregate"]
    assert not code and stats["succeeded"] == 4 and not stats["all_hits_verified"]
    assert stats["requested_input_per_s_per_card"] > 0
    if fault == "all_cold":
        assert stats["cached_tokens"] == 0 and stats["cache_status"] == "reported"
    else:
        assert stats["cached_tokens"] is None and stats["input_uncached_per_s_per_card"] is None
        assert stats["cache_status"] == ("partial" if fault == "missing" else "unknown")
    if fault in ("all_missing", "missing"):
        assert stats["output_per_s"] is stats["input_including_cache_per_s_per_card"] is None
        assert stats["usage_status"] == ("partial" if fault == "missing" else "unknown")


def test_invalid_prefill_lengths_and_missing_native_usage_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    for engine, fault in (("vllm", "bad_prompt"), ("deepinfer", "missing")):
        rc, _, result = measure(monkeypatch, engine, fault, "--profile", "prefill98")
        assert rc and not result["passed"]


@pytest.mark.parametrize("fault", ["fixture", "warmup"])
def test_refuse_measurement_after_invalid_preflight(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    rc, gateway, result = measure(monkeypatch, "vllm", fault)
    assert rc and not result["passed"] and result["error"] and len(gateway.bodies) <= 1
