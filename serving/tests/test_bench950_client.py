# SPDX-License-Identifier: Apache-2.0
"""Client-side concurrency and workload invariants for bench950."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack

import httpx
import pytest

from serving import bench950 as bench
from serving.tests.test_bench950 import measure


@pytest.mark.parametrize("pools", [0, -1, 257])
def test_client_pools_bounds(pools: int) -> None:
    with pytest.raises(SystemExit):
        bench.options(["--client-pools", str(pools)])


@pytest.mark.parametrize("stream", [False, True])
def test_equal_workload_and_strict_results(monkeypatch: pytest.MonkeyPatch, stream: bool) -> None:
    args = ["--nonce", "23" * 16]
    if stream:
        args.append("--stream")
    baseline, single = measure(monkeypatch, "", *args)
    rc, many = measure(monkeypatch, "", *args, "--client-pools", "3")
    assert baseline == rc == 0
    assert single["client_pools"] == 1 and many["client_pools"] == 3
    for key in ("checks", "nonce", "measured_suffix_sha256", "requests_by_rank", "peak_inflight", "throughput_window", "timing"):
        assert many[key] == single[key]
    for key in ("succeeded", "failed", "input_tokens", "cached_tokens", "output_tokens", "cached_tokens_histogram"):
        assert many["stats"][key] == single["stats"][key]
    failed, bad = measure(monkeypatch, "cache", *args, "--client-pools", "3")
    assert failed and not bad["checks"]["actual_cache_hits"]
    failed, bad = measure(monkeypatch, "truncated" if stream else "count", *args, "--client-pools", "3")
    assert failed and bad["stats"]["failed"] == 1 and len(bad["samples"]) == 8


def test_uneven_worker_assignment_and_complete_payloads() -> None:
    asyncio.run(_check_batch())


async def _check_batch() -> None:
    args = bench.options(["--requests", "14", "--concurrency", "7", "--client-pools", "3"])
    prompts = bench.Prompts(args, "test-fixture", bytes(16))
    bodies = [prompts.make(i) for i in range(args.requests)]
    expected = [b.head + b.marker + b.tail for b in bodies]
    received = []
    first_wave = [0] * args.client_pools
    arrived = asyncio.Event()

    async def receive(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST" and request.url.path == "/v1/completions"
        assert request.headers["Content-Type"] == "application/json"
        assert "transfer-encoding" not in request.headers
        body = await request.aread()
        assert len(body) == int(request.headers["Content-Length"])
        received.append(body)
        if len(received) <= args.concurrency:
            first_wave[int(request.headers["X-Pool"])] += 1
            if len(received) == args.concurrency:
                arrived.set()
            # No response until the full first wave has reached the receiver.
            await asyncio.wait_for(arrived.wait(), 2)
        usage = {"prompt_tokens": 100352, "completion_tokens": 1, "total_tokens": 100353, "prompt_tokens_details": {"cached_tokens": 97280}}
        choice = {"index": 0, "finish_reason": "length", "text": "x"}
        return httpx.Response(200, json={"choices": [choice], "usage": usage})

    async with AsyncExitStack() as stack:
        clients = []
        for pool in range(args.client_pools):
            client = httpx.AsyncClient(base_url=args.url, headers={"X-Pool": str(pool)}, transport=httpx.MockTransport(receive))
            clients.append(await stack.enter_async_context(client))
        samples, elapsed, peak = await bench.batch(tuple(clients), args, bodies, args.concurrency)
    assert peak == 7 and first_wave == [3, 2, 2]
    assert received == expected
    assert sorted(s.index for s in samples) == list(range(14))
    assert all(s.failure is None and s.cached == 97280 and 0 < s.start_s + s.duration_s <= elapsed for s in samples)
