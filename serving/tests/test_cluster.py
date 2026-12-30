# SPDX-License-Identifier: Apache-2.0
"""Loopback services and real spawned workers, no accelerator or internet needed."""

import asyncio
import contextlib
import json
import socket
from collections.abc import AsyncIterator
from dataclasses import replace

import httpx
import pytest
import uvicorn
from fastapi import FastAPI

from serving.config import Config
from serving.service import build_app


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.asynccontextmanager
async def live(cfg: Config) -> AsyncIterator[tuple[httpx.AsyncClient, FastAPI]]:
    app = build_app(cfg)
    srv = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=cfg.port, log_level="warning", access_log=False, timeout_graceful_shutdown=3)
    )
    srv.capture_signals = contextlib.nullcontext
    task = asyncio.create_task(srv.serve())
    try:
        async with asyncio.timeout(45):
            while not srv.started:
                if task.done():
                    await task
                    pytest.fail("Service startup failed")
                await asyncio.sleep(0.025)
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{cfg.port}", trust_env=False, timeout=12) as client:
            yield client, app
    finally:
        srv.should_exit = True
        await asyncio.wait_for(task, 15)


def test_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPINFER_PD_SECRET", "fixture-only-secret-000")
    monkeypatch.delenv("DEEPINFER_API_KEY", raising=False)
    asyncio.run(cluster())


async def cluster() -> None:
    cfg = Config(
        port=free_port(),
        dp=1,
        ep=1,
        backend="fixture",
        fixture_delay=0.001,
        kv_port=free_port(),
        checkpoint_tokens=128,
        max_num_seqs=4,
        timeout=15,
        drain_timeout=3,
    )
    p = replace(cfg, role="prefill", port=free_port())
    d = replace(cfg, role="decode", port=free_port())
    proxy = replace(cfg, role="proxy", prefill_url=f"http://127.0.0.1:{p.port}", decode_url=f"http://127.0.0.1:{d.port}")
    async with live(p) as (pc, _), live(d) as (dc, _), live(proxy) as (client, app):
        assert (await pc.get("/internal/status")).status_code == 401
        assert (await dc.get("/internal/status")).status_code == 401
        assert (await client.get("/ready")).status_code == 200
        model = (await client.get("/v1/models")).json()["data"][0]["id"]
        assert model.endswith("-fixture")

        async def generate(limit: int) -> dict:
            result = await client.post(
                "/v1/chat/completions",
                json={"model": model, "max_tokens": limit, "messages": [{"role": "user", "content": "shared-prefix-" * 52 + str(limit)}]},
            )
            assert result.status_code == 200, result.text
            body = result.json()
            assert body["choices"][0]["message"]["content"] == "[fixture] DeepInfer transport OK."[:limit]
            return body["usage"]

        await generate(15)
        usage = await generate(21)
        assert usage["prompt_tokens_details"]["cached_tokens"] >= 512
        await asyncio.gather(*(generate(i) for i in range(1, 22)))
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json={"model": model, "messages": [{"role": "user", "content": "test"}], "max_tokens": 32, "stream": True, "stop": ["sport"]},
        ) as resp:
            lines = [s async for s in resp.aiter_lines() if s.startswith("data: ")]
            assert lines[-1] == "data: [DONE]", lines
            items = [json.loads(s[6:])["choices"][0] for s in lines[:-1]]
            assert "".join(it["delta"].get("content") or "" for it in items) == "[fixture] DeepInfer tran"
            assert items[-1]["finish_reason"] == "stop"
        async with client.stream("POST", "/v1/completions", json={"model": model, "prompt": "bye", "stream": True}) as response:
            async for line in response.aiter_lines():
                if line:
                    break
        await asyncio.sleep(0.4)
        service = app.state.service
        assert not service.active and not any(service.router.d + service.router.p)
        headers = {"Authorization": "Bearer " + cfg.secret}
        for peer in [pc, dc]:
            assert (await peer.get("/internal/status", headers=headers)).json()["loads"] == [0]
        assert "deepinfer_requests_total" in (await client.get("/metrics")).text


def test_normal_ranks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPINFER_API_KEY", raising=False)
    asyncio.run(normal())


async def normal() -> None:
    cfg = Config(backend="fixture", dp=2, ep=2, port=free_port(), max_num_seqs=1, max_pending=1, fixture_delay=0.01, drain_timeout=3)
    async with live(cfg) as (client, app):
        g = app.state.service
        streams = [g.generate(f"demo{i}", {"prompt": "hello", "max_tokens": 32}) for i in range(4)]
        await asyncio.gather(*(anext(stream) for stream in streams))
        assert g.router.d == [2, 2]
        r = await client.post("/v1/completions", json={"model": g.model, "prompt": "full"})
        assert r.status_code == 429
        await asyncio.gather(*(s.aclose() for s in streams))
        assert g.backend.loads == [0, 0]
        r = await client.post("/v1/completions", json={"model": g.model, "prompt": ["one", "two"], "max_tokens": 3})
        assert [x["text"] for x in r.json()["choices"]] == ["[fi", "[fi"]
        g.backend.workers[1].terminate()
        async with asyncio.timeout(5):
            while g.ready():
                await asyncio.sleep(0.1)
        assert (await client.get("/ready")).status_code == 503
