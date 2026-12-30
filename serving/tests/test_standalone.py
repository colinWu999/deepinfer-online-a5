"""Standalone prefill owns the public listener and the local PROMPT ranks only."""

from __future__ import annotations

import asyncio
import socket
from contextlib import ExitStack
from dataclasses import replace

import pytest

from serving import bench950
from serving.cluster import Router
from serving.config import Config, arguments
from serving.tests.test_cluster import free_port, live
from serving.wire import Job
from serving.worker import links


def test_standalone_is_explicit_and_public(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("DEEPINFER_API_KEY", "DEEPINFER_PD_SECRET", "PD_HCCL_ZERO_BOUNCE"):
        monkeypatch.delenv(key, raising=False)
    cfg = arguments(["--backend", "fixture", "--role", "prefill", "--prefill-only"])
    assert cfg.standalone and cfg.split_engine and cfg.routed and not cfg.private
    with pytest.raises(ValueError, match="API_KEY"):
        replace(cfg, host="0.0.0.0").validate()
    for role in ("normal", "decode"):
        with pytest.raises(ValueError, match="prefill-only"):
            replace(cfg, role=role).validate()
    with pytest.raises(ValueError, match="no KV transport"):
        replace(cfg, kv_transport="gloo").validate()
    with pytest.raises(ValueError, match="PD_SECRET"):
        replace(cfg, prefill_only=False).validate()
    with pytest.raises(ValueError, match="PD_SECRET"):
        replace(cfg, role="proxy").validate()


def test_standalone_does_not_open_transfer_ports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPINFER_PD_SECRET", raising=False)
    with ExitStack() as stack:
        reserved = stack.enter_context(socket.socket())
        reserved.bind(("127.0.0.1", 0))
        reserved.listen(1)
        cfg = Config(backend="fixture", role="prefill", prefill_only=True, kv_port=reserved.getsockname()[1])
        server, client = links(cfg, 0, stack)
        assert server is not None and client is None and server._listener is None and server._thread is None
        with pytest.raises(RuntimeError, match="unavailable"):
            server.check_capacity(1)
        assert server.stats()["transfers"] == 0


def test_affinity_can_be_disabled_for_replicated_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Config(role="prefill", prefill_only=True, dp=4, ep=4)
    job = Job("test", [4] * 4096, {"max_tokens": 1})

    def ranks(router: Router) -> list[int]:
        choices = []
        for _ in range(8):
            lease = router.acquire(job)
            choices.append(lease.rank)
            lease.prefilled()
            lease.close()
        return choices

    monkeypatch.delenv("DEEPINFER_PREFILL_AFFINITY", raising=False)
    assert ranks(Router(cfg)) == [0] * 8
    monkeypatch.setenv("DEEPINFER_PREFILL_AFFINITY", "0")
    assert ranks(Router(cfg)) == [0, 1, 2, 3] * 2
    assert ranks(Router(replace(cfg, role="proxy"))) == [0] * 8


@pytest.mark.parametrize("inbox", ["0", "8"])
def test_live_public_prefill_and_strict_benchmark(monkeypatch: pytest.MonkeyPatch, inbox: str) -> None:
    monkeypatch.setenv("DEEPINFER_RANK_INBOX", inbox)
    monkeypatch.setenv("DEEPINFER_PREFILL_ACTIVE_LIMIT", "1")
    key = "public-local-fixture"
    secret = "fixture-internal-do-not-use"
    monkeypatch.setenv("DEEPINFER_API_KEY", key)
    monkeypatch.setenv("DEEPINFER_PD_SECRET", secret)
    monkeypatch.setenv("DEEPINFER_PREFILL_AFFINITY", "0")

    def no_wire(*args: object, **kwargs: object) -> None:
        raise AssertionError("A standalone request must not re-encode token IDs for an HTTP peer")

    monkeypatch.setattr(Job, "remote", no_wire)
    cfg = Config(
        backend="fixture",
        role="prefill",
        prefill_only=True,
        port=free_port(),
        dp=2,
        ep=2,
        checkpoint_tokens=4096,
        max_num_seqs=1,
        max_pending=8,
        timeout=15,
        drain_timeout=3,
    )

    async def run() -> None:
        async with live(cfg) as (client, app):
            assert (await client.get("/v1/models")).status_code == 401
            client.headers["Authorization"] = "Bearer " + secret
            assert (await client.get("/metrics")).status_code == 401
            client.headers["Authorization"] = "Bearer " + key
            for path in ("/internal/status", "/internal/generate", "/internal/release"):
                assert (await client.get(path)).status_code == 404
                assert (await client.post(path, json={})).status_code == 404
            uid, model = await bench950.deployment(client, False)
            assert uid and key not in uid and secret not in uid
            public = {"model": model, "prompt": [7, 8]}
            for limit in (2, 17):
                result = await client.post("/v1/completions", json={**public, "max_tokens": limit})
                assert result.status_code == 400 and "max_tokens=1" in result.text
            args = bench950.options(
                [
                    "--cards",
                    "2",
                    "--requests",
                    "8",
                    "--concurrency",
                    "6",
                    "--warmup-rounds",
                    "2",
                    "--shared-tokens",
                    "4096",
                    "--prompt-tokens",
                    "4352",
                    "--metrics-timeout",
                    "8",
                ]
            )
            with pytest.raises(ValueError, match="Refusing fixture"):
                await bench950.evaluate(client, args, {})
            args.allow_fixture = True
            report = {}
            await bench950.evaluate(client, args, report)
            assert report["passed"] and all(report["checks"].values())
            assert report["deployment"] == uid and "synthetic_comparison" not in report
            assert sum(report["requests_by_rank"]) == 8 and min(report["requests_by_rank"]) > 0
            metrics = (await client.get("/metrics")).text
            assert 'role="prefill"' in metrics and 'role="decode"' not in metrics and secret not in metrics
            assert sum(bench950.ranks(metrics, 2, counter="kv_hit_tokens")) >= 8 * 4096
            async with client.stream("POST", "/v1/completions", json={**public, "max_tokens": 1, "stream": True}) as response:
                assert response.status_code == 200
                assert b"data: [DONE]" in await response.aread()
            gateway = app.state.service
            assert not gateway.backend.slots and not gateway.active and not gateway.router.waiting_bytes
            assert not any(gateway.router.p + gateway.router.d + gateway.router.p_blocks + gateway.router.d_blocks)

    asyncio.run(run())
