# SPDX-License-Identifier: Apache-2.0
"""Deployment checks with synthetic shards and the real HTTP measurement path."""

from __future__ import annotations

import argparse
import asyncio
import json
import queue
import struct
from dataclasses import replace
from pathlib import Path

import pytest

from serving.bench import Sample, benchmark, summary
from serving.config import Config
from serving.doctor import checkpoint, inspect
from serving.errors import ServiceError
from serving.pool import RankPool
from serving.tests.test_cluster import free_port, live
from serving.verify import verify
from serving.wire import Job, Packet


def test_shard_validation(tmp_path: Path) -> None:
    index = tmp_path / "model.safetensors.index.json"
    shard = tmp_path / "rank0.safetensors"
    index.write_text(json.dumps({"weight_map": {"w": shard.name}}))
    meta = json.dumps({"w": {"data_offsets": [0, 4], "dtype": "F32", "shape": [1]}}).encode()
    shard.write_bytes(struct.pack("<Q", len(meta)) + meta + bytes(4))
    assert checkpoint(tmp_path) == (1, shard.stat().st_size)
    shard.write_bytes(shard.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Truncated"):
        checkpoint(tmp_path)
    index.write_text(json.dumps({"weight_map": {"w": "../rank0.safetensors"}}))
    with pytest.raises(ValueError, match="filename"):
        checkpoint(tmp_path)


def test_proxy_preflight_and_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPINFER_PD_SECRET", "test-secret-test-only")
    cfg = Config(role="proxy", model_dir=str(Path(__file__).resolve().parents[1] / "vendor/v41-tokenizer"))
    inspect(cfg.validate())
    assert cfg.fingerprint() != replace(cfg, revision="v2").fingerprint()
    with pytest.raises(ValueError, match="candidate blocks"):
        replace(cfg, max_model_len=8192).validate()
    with monkeypatch.context() as context:
        context.setenv("DEEPINFER_USE_NEXTN_DECODE", "6")
        with pytest.raises(ValueError, match="dspark_block_size"):
            cfg.validate()
    with pytest.raises(ValueError, match="CP=1"):
        replace(cfg, cp=2).validate()
    with pytest.raises(ValueError, match="weights missing"):
        replace(cfg, role="normal").validate()
    monkeypatch.setenv("DEEPINFER_API_KEY", cfg.secret)
    with pytest.raises(ValueError, match="different"):
        cfg.validate()
    monkeypatch.delenv("DEEPINFER_API_KEY")
    with pytest.raises(ValueError, match="API_KEY"):
        replace(cfg, host="0.0.0.0").validate()


def test_bench_metrics() -> None:
    result = summary([Sample(3, 1, 1000, 750, 5, "stop"), Sample(2, 2, 1000, 250, 1, "length")], 4)
    assert result["input_including_cache_per_s"] == 500
    assert result["input_uncached_per_s"] == 250
    assert result["cache_fraction"] == 0.5
    assert result["output_per_s"] == 1.5
    assert result["ttft_ms"]["p50"] == 1500 and result["tpot_ms"]["p99"] == 500


def test_slow_consumer_and_timeout_cleanup() -> None:
    async def run() -> None:
        pool = RankPool(Config(dp=1, ep=1, backend="fixture", stream_buffer=1, timeout=0.2))
        commands = queue.Queue()
        pool.inputs.append(commands)
        pool.online.add(0)
        job = Job("slow", [1], {"max_tokens": 5})
        gen = pool.stream(0, job)
        read = asyncio.create_task(anext(gen))
        await asyncio.sleep(0)
        assert commands.get_nowait() is job
        pool._dispatch(0, "tokens", [Packet("slow", [2]), Packet("slow", [3])])
        with pytest.raises(ServiceError) as err:
            await read
        assert err.value.code == "slow_consumer" and pool.dropped == 1
        assert commands.get_nowait() == "slow" and commands.empty()
        with pytest.raises(ServiceError) as err:
            await anext(pool.stream(0, Job("late", [1], {"max_tokens": 1})))
        assert err.value.status_code == 504
        assert commands.get_nowait().id == commands.get_nowait() == "late"
        assert not pool.sizes and not pool.slots and not pool.loads[0]
        # An output returned after cancellation cannot revive a closed stream.
        pool._dispatch(0, "tokens", [Packet("late", [3], "length")])
        assert not pool.slots and commands.empty()

    asyncio.run(run())


def test_split_benchmark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPINFER_PD_SECRET", "loopback-test-private-key")
    monkeypatch.setenv("DEEPINFER_API_KEY", "loopback-test-user-key")
    asyncio.run(split_benchmark(tmp_path))


async def split_benchmark(tmp_path: Path) -> None:
    cfg = Config(dp=1, ep=1, backend="fixture", timeout=15, kv_port=free_port(), port=free_port(), checkpoint_tokens=32768, drain_timeout=3)
    p = replace(cfg, role="prefill", port=free_port())
    d = replace(cfg, role="decode", port=free_port())
    proxy = replace(cfg, role="proxy", prefill_url=f"http://127.0.0.1:{p.port}", decode_url=f"http://127.0.0.1:{d.port}")
    async with live(p), live(d), live(proxy) as (client, _):
        async with live(replace(proxy, port=free_port(), revision="wrong-version")) as (other, _):
            assert (await other.get("/ready")).status_code == 503
        only = replace(proxy, port=free_port(), prefill_only=True, decode_url=f"http://127.0.0.1:{free_port()}")
        async with live(only) as (single, _):
            assert (await single.get("/ready")).status_code == 200
            headers = {"Authorization": "Bearer loopback-test-user-key"}
            model = (await single.get("/v1/models", headers=headers)).json()["data"][0]["id"]
            for limit in (1, 2):
                body = {"prompt": "hello", "max_tokens": limit, "model": model}
                result = await single.post("/v1/completions", headers=headers, json=body)
                assert result.status_code == (200 if limit == 1 else 400)
        assert (await client.get("/v1/models")).status_code == 401
        await verify(f"http://127.0.0.1:{cfg.port}", timeout=10, allow_fixture=True, vision=True)
        args = argparse.Namespace(
            url=f"http://127.0.0.1:{cfg.port}",
            allow_fixture=False,
            prompt_tokens=1024,
            shared_tokens=768,
            warmup=2,
            max_tokens=1,
            concurrency=3,
            requests=5,
            timeout=10,
            output=tmp_path / "run.json",
        )
        with pytest.raises(ValueError, match="Refusing"):
            await benchmark(args)
        args.allow_fixture = True
        assert await benchmark(args) == 0
        result = json.loads(args.output.read_bytes())
        assert result["fixture"] and result["stats"]["succeeded"] == 5
        assert result["stats"]["cache_fraction"] == 0.75
        assert result["stats"]["output_tokens"] == 5
        assert not result["stats"]["tpot_ms"]["p99"]
        args.max_tokens = 7
        args.output = tmp_path / "run2.json"
        assert await benchmark(args) == 0
        assert json.loads(args.output.read_bytes())["stats"]["output_tokens"] == 35
