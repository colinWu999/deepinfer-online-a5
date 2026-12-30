# SPDX-License-Identifier: Apache-2.0
"""Local validation of the NORMAL chat benchmark. No model or network required."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
from types import SimpleNamespace

import httpx
import pytest

from serving import bench_mixed950 as bench


def options(*extra: str) -> argparse.Namespace:
    return bench.options(["--cards", "2", "--requests", "4", "--concurrency", "2", "--warmup", "2", "--repeat", "2", *extra])


def test_stable_tasks_without_eos_override() -> None:
    args = options()
    body = bench.payload(args, "model", "long", 0, False)
    assert body == bench.payload(args, "model", "long", 0, False)
    assert body != bench.payload(args, "model", "long", 1, False)
    assert body != bench.payload(args, "model", "long", 0, True)
    assert body != bench.payload(options("--seed", "1"), "model", "long", 0, False)
    assert len(body) > len(bench.payload(args, "model", "short", 0, False))
    data = json.loads(body)
    assert data["stream"] and data["stream_options"]["include_usage"]
    assert data["thinking"]["type"] == "disabled" and data["temperature"] == 0
    assert data["seed"] == args.seed and not {"ignore_eos", "min_tokens", "stop"} & set(data)


def sse(n: int, fault: str = "") -> str:
    def chunk(delta: dict, reason: str | None = None) -> dict:
        return {"choices": [{"index": 0, "delta": delta, "finish_reason": reason}], "usage": None}

    usage = {"prompt_tokens": 102, "completion_tokens": n, "total_tokens": 102 + n, "prompt_tokens_details": {"cached_tokens": 51}}
    frames = [chunk({"role": "assistant"}), chunk({"content": "第一项"}), chunk({}, "stop")]
    if fault == "empty":
        del frames[1]
    if fault == "missing_finish":
        frames.pop()
    if fault == "error":
        frames.append({"error": {"message": "private error detail"}})
    if fault == "invalid":
        usage["total_tokens"] = 0
    if fault == "invalid_hits":
        usage["prompt_tokens_details"] = {"cached_tokens": 103}
    if fault != "missing_usage":
        frames.append({"choices": [], "usage": usage})
    text = "".join("data: " + json.dumps(frame, ensure_ascii=False) + "\n\n" for frame in frames)
    if fault != "truncated":
        text += "data: [DONE]\n\n"
    if fault == "late":
        text += "data: [DONE]\n\n"
    return text


class Server:
    def __init__(self, fault: str) -> None:
        self.fault = fault
        self.bodies: list[bytes] = []
        self.start = 20

    async def dispatch(self, request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer api-client-secret"
        path = request.url.path
        if path == "/ready":
            return httpx.Response(200, json={"status": "not_ready" if self.fault == "unready" else "ready"})
        if path == "/v1/models":
            if self.fault == "restart":
                self.start += 1
            model = "model-fixture" if self.fault == "fixture" else "model"
            return httpx.Response(200, json={"data": [{"id": model, "created": self.start}]})
        if path == "/metrics":
            role = "prefill" if self.fault == "split" else "normal"
            field = "inflight" if self.fault == "fixture" else "block_capacity"
            lines = [f'deepinfer_rank{{field="{field}",rank="{i}",role="{role}"}} 2.5e4' for i in range(2)]
            return httpx.Response(200, text="\n".join(lines))
        assert path == "/v1/chat/completions"
        self.bodies.append(request.content)
        step = len(self.bodies)
        await asyncio.sleep(0)
        if step == 3 and self.fault == "http":
            return httpx.Response(429)
        if step == 1 and self.fault == "warmup":
            return httpx.Response(503)
        n = 4 if step % 2 == 0 else 1
        return httpx.Response(200, text=sse(n, self.fault if step == 3 else ""))


def measure(monkeypatch: pytest.MonkeyPatch, fault: str, *flags: str) -> tuple[int, Server, dict]:
    monkeypatch.setenv("DEEPINFER_API_KEY", "api-client-secret")
    args = options(*flags)
    stream = io.StringIO()
    monkeypatch.setattr(stream, "close", lambda: None)
    args.output = SimpleNamespace(open=lambda *a, **kw: stream)
    server = Server(fault)
    code = asyncio.run(bench.benchmark(args, httpx.MockTransport(server.dispatch)))
    assert "api-client-secret" not in stream.getvalue() and "private error detail" not in stream.getvalue()
    return code, server, json.loads(stream.getvalue())


def test_two_profiles_replay_and_exact_accounting(monkeypatch: pytest.MonkeyPatch) -> None:
    rc, server, report = measure(monkeypatch, "")
    assert rc == 0 and report["passed"] and not report["server"]["fixture"]
    assert report["server"]["block_capacity"] == {"0": 25000, "1": 25000}
    assert len(server.bodies) == 20
    assert server.bodies[2:6] == server.bodies[6:10] and server.bodies[2] != server.bodies[12]
    for profile in ("short", "long"):
        group = report["profiles"][profile]
        assert group["warmup"]["stats"]["succeeded"] == 2
        stats = group["aggregate"]
        assert stats["succeeded"] == 8 and stats["failed"] == 0
        assert stats["output_tokens"] == 20 and stats["input_tokens"] == 816
        assert stats["cached_tokens"] == 408 and stats["cache_fraction"] == 0.5
        assert stats["finish_reasons"] == {"stop": 8}
        assert stats["ttft_ms"]["count"] == 8 and stats["tpot_ms"]["count"] == 4
        duration = sum(r["stats"]["elapsed_s"] for r in group["rounds"])
        assert stats["output_per_s"] == pytest.approx(20 / duration)
        assert stats["output_per_s_per_card"] == pytest.approx(10 / duration)
        record = group["rounds"][0]["samples"][0]
        assert record["usage"]["completion_tokens"] == 1 and record["tpot_ms"] is None
        assert record["text_preview"] == "第一项" and len(record["text_sha256"]) == 64


def test_first_content_and_tpot_ignore_sse_chunk_count(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> dict:
        async def direct(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=sse(4))

        async with httpx.AsyncClient(base_url="http://localhost", transport=httpx.MockTransport(direct)) as client:
            times = iter((8.0, 8.1, 8.4))
            monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: next(times)))
            return await bench.request(client, options(), b"{}", 0, 7)

    record = asyncio.run(run())
    assert record["start_s"] == 1 and record["e2e_ms"] == pytest.approx(400)
    assert record["ttft_ms"] == pytest.approx(100)
    assert record["tpot_ms"] == pytest.approx(100)


@pytest.mark.parametrize(
    "fault", ["missing_usage", "missing_finish", "truncated", "late", "error", "empty", "http", "invalid", "invalid_hits"]
)
def test_partial_replies_are_not_counted(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    rc, _, report = measure(monkeypatch, fault, "--profile", "short")
    assert rc and not report["passed"]
    stats = report["profiles"]["short"]["aggregate"]
    assert stats["failed"] == 1 and stats["succeeded"] == 7
    assert stats["output_tokens"] == 19 and stats["output_per_s"] == pytest.approx(19 / stats["elapsed_s"])


@pytest.mark.parametrize("fault", ["warmup", "unready", "split", "restart", "fixture"])
def test_readiness_and_warmup_gates(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    rc, server, report = measure(monkeypatch, fault)
    assert rc and not report["passed"] and report["error"]
    if fault == "warmup":
        assert len(server.bodies) == 2 and not report["profiles"]["short"]["rounds"]
    elif fault != "restart":
        assert not server.bodies


def test_fixture_explicit_and_no_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    rc, server, report = measure(monkeypatch, "fixture", "--allow-fixture", "--warmup", "0", "--profile", "long")
    assert not rc and report["server"]["fixture"] and len(server.bodies) == 8
    assert "warmup" not in report["profiles"]["long"]
