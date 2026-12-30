# SPDX-License-Identifier: Apache-2.0
"""Deployment, routing, capacity and cancellation tests independent of accelerator hardware."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from serving.cluster import Remote, Router
from serving.config import Config, arguments, select_devices, visible_devices
from serving.doctor import checkpoint
from serving.errors import ServiceError
from serving.pair import Pair, preflight, supervise
from serving.pair_check import check, verify_plan
from serving.placement import Capacity, capacities, checkpoint_stamp, contract
from serving.tests.test_cluster import free_port, live
from serving.wire import Job, Packet

LOCAL = "127.0.0.1"
SAMPLE = Path(__file__).resolve().parents[1] / "vendor/v41-tokenizer"


def fixture(**kwargs: object) -> Pair:
    return Pair(LOCAL, LOCAL, str(SAMPLE), str(SAMPLE), fixture=True, dp=1, **kwargs)


def test_native_cli_init_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    import sys

    from serving.pair import main

    config = tmp_path / "pd950.json"
    monkeypatch.setattr(sys, "argv", ["pair", "init", "-c", str(config), "--p-ip", "10.0.0.11", "--d-ip", "10.0.0.12", "--hash-weights"])
    assert main() == 0
    plan = Pair.load(config)
    assert plan.hash_weights and plan.dp == 8 and plan.profile == "safe" and not plan.fixture
    monkeypatch.setattr(sys, "argv", ["pair", "plan", "-c", str(config)])
    assert main() == 0
    out = capsys.readouterr().out
    assert out.count("--hash-weights") == 2 and plan.secret not in out


def test_config_roundtrip_denies_overwrite_and_plaintext_plan(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    cfg = fixture()
    cfg.save(path)
    assert Pair.load(path) == cfg
    assert cfg.secret not in repr(cfg)
    assert cfg.secret not in str(cfg.flags("proxy"))
    with pytest.raises(FileExistsError):
        cfg.save(path)
    if os.name == "posix":
        assert not path.stat().st_mode & 0o077
        path.chmod(0o640)
        with pytest.raises(ValueError, match="private"):
            Pair.load(path)


def test_plan_guards_and_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Pair("10.1.2.3", "10.1.2.4", "/p", "/d", profile="article", transport="hccl").validate()
    monkeypatch.delenv("DEEPINFER_ENGRAM_HOST_LOOKUP", raising=False)
    monkeypatch.setenv("DEEPINFER_API_KEY", "public-only-test")
    assert "DEEPINFER_API_KEY" not in cfg.env("prefill")
    assert "DEEPINFER_API_KEY" not in cfg.env("decode")
    assert cfg.env("proxy")["DEEPINFER_API_KEY"] == "public-only-test"
    assert cfg.env("decode")["DEEPINFER_ENABLE_MTP_VARLEN"] == "1"
    assert cfg.env("prefill")["DEEPINFER_ENFORCE_EAGER"] == "1"
    assert cfg.env("decode")["DEEPINFER_ENFORCE_EAGER"] == "0"
    assert cfg.env("prefill")["MASTER_PORT"] != cfg.env("decode")["MASTER_PORT"]
    assert "15360" in cfg.flags("prefill") and "18432" in cfg.flags("decode")
    monkeypatch.setenv("DEEPINFER_ENGRAM_HOST_LOOKUP", "1")
    assert cfg.env("decode")["DEEPINFER_ENGRAM_HOST_LOOKUP"] == "0"
    advanced = replace(cfg, host_engram=True, decode_zos=True, zero_bounce=True).validate()
    d = advanced.env("decode")
    assert d["DEEPINFER_ENFORCE_EAGER"] == "0" and d["DEEPINFER_ENABLE_MTP_VARLEN"] == "1"
    assert d["DEEPINFER_ENGRAM_HOST_LOOKUP"] == d["DEEPINFER_ZERO_OVERHEAD_SCHEDULING"] == d["PD_HCCL_ZERO_BOUNCE"] == "1"
    assert advanced.env("prefill")["DEEPINFER_ZERO_OVERHEAD_SCHEDULING"] == "0"
    assert "--kv-zero-bounce" in advanced.flags("decode")
    assert "--kv-zero-bounce" not in advanced.flags("normal")
    for invalid in (
        replace(cfg, dp=4),
        replace(cfg, d_ip=cfg.p_ip),
        replace(cfg, kv_port=65530),
        replace(cfg, p_port=cfg.kv_port + 4),
        replace(cfg, d_model="relative"),
        replace(cfg, fixture=True),
        replace(cfg, api_host="invalid"),
        replace(cfg, zero_bounce=True, device_mb=0),
        replace(cfg, zero_bounce=True, transport="tcp"),
        replace(cfg, engram_workers=0),
        replace(cfg, kv_shared_dir="relative"),
        replace(cfg, responses_url="HTTP://localhost"),
        replace(cfg, responses_url="http://localhost/?"),
        replace(cfg, responses_url="http://localhost\n"),
        replace(cfg, responses_url="https://user:key@host"),
        replace(cfg, responses_url="https://host", responses_db="/state/response.db"),
        replace(cfg, version=0),
    ):
        with pytest.raises(ValueError):
            invalid.validate()


def test_consistent_device_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Config(dp=2, ep=2)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "5, 2,7,1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    assert visible_devices(cfg) == ["5", "2"]
    assert select_devices(cfg, rank=1) == ["2"]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "2"
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "1,01")
    with pytest.raises(ValueError):
        visible_devices(cfg)


def test_check_rolls_back_port_reservations() -> None:
    import socket

    with socket.socket() as port:
        port.bind((LOCAL, 0))
        port.listen()
        cfg = fixture(kv_port=port.getsockname()[1], p_port=free_port())
        with pytest.raises(RuntimeError, match="Cannot bind"):
            preflight(cfg, "p")
        with socket.socket() as reopened:
            reopened.bind((LOCAL, cfg.p_port))


def test_stop_during_preflight_reaps_doctor_and_does_not_start_roles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    import sys

    from serving import pair

    stop = tmp_path / "stop"
    children = []
    real = subprocess.Popen

    def start(command: list[str], **kw: object):
        assert "serving.doctor" in command and not children
        child = real([sys.executable, "-c", "import time; time.sleep(20)"], **kw)
        children.append(child)
        stop.touch()
        return child

    monkeypatch.setattr(pair.subprocess, "Popen", start)
    supervise(fixture(d_port=free_port(), api_port=free_port()), "d", stop)
    assert len(children) == 1 and children[0].returncode is not None


def test_deployment_plan_requires_matching_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = fixture()
    monkeypatch.setenv("DEEPINFER_PD_SECRET", plan.secret)
    peers = {r: {"contract": contract(arguments(plan.flags(r)))} for r in ("prefill", "decode")}
    verify_plan(plan, peers)
    for replacement in (replace(plan, profile="long"), replace(plan, kv_port=20600), replace(plan, stage_mb=2026)):
        with pytest.raises(RuntimeError, match="differs from the deployment plan"):
            verify_plan(replacement, peers)
    with pytest.raises(RuntimeError, match="hash checkpoint"):
        verify_plan(replace(plan, fixture=False, hash_weights=True), peers)


def test_parity_commands_share_d_model_and_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from serving import pair

    plan = Pair("10.1.2.3", "10.1.2.4", "/p", "/d", profile="long", hash_weights=True)
    path = tmp_path / "sample.json"
    plan.save(path)
    commands = []
    monkeypatch.setattr(pair.subprocess, "run", lambda command, **kw: commands.append((command, kw)))
    for mode in ("record", "compare"):
        pair.run(SimpleNamespace(config=path, action=mode, baseline="normal.json"))
    for i, (command, kw) in enumerate(commands):
        assert "serving.tests.test_native_pd_parity" in command
        assert "/d" in command and "/p" not in command and "139264" in command
        assert ("--require-cache" in command) == bool(i)
        assert ("proxy" if i else "normal") == command[command.index("--role") + 1]
        assert kw["env"]["DEEPINFER_PD_SECRET"] == plan.secret and plan.secret not in command
        assert kw["env"]["DEEPINFER_ENFORCE_EAGER"] == "1"


def test_full_checkpoint_and_aliases(tmp_path: Path) -> None:
    import struct

    header = json.dumps({"layer": {"dtype": "U8", "data_offsets": [0, 1], "shape": [1]}}).encode()
    shard = tmp_path / "rank.safetensors"
    shard.write_bytes(struct.pack("<Q", len(header)) + header + b"\x01")
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"model.layer": shard.name}}))
    cheap = checkpoint_stamp(tmp_path)
    full = checkpoint_stamp(tmp_path, full=True)
    assert checkpoint(tmp_path) == (1, shard.stat().st_size)
    shard.write_bytes(shard.read_bytes()[:-1] + b"\x02")
    assert cheap == checkpoint_stamp(tmp_path)
    assert full != checkpoint_stamp(tmp_path, full=True)
    index.write_text(json.dumps({"weight_map": {"other": shard.name}}))
    assert cheap != checkpoint_stamp(tmp_path)
    with pytest.raises(ValueError, match="Missing tensor"):
        checkpoint(tmp_path)


@pytest.mark.parametrize("field", ["layout", "block_size", "nextn", "checkpoint", "transport", "kv_port", "fabric_port"])
def test_pair_rejects_incompatible_nodes(field: str) -> None:
    cfg = Config(role="prefill", dp=1, ep=1, backend="fixture")
    geometry = {"layout": "cached", "block_size": 128, "blocks": 9600, "nextn": 5, "block_bytes": 114048, "state_bytes": 9653952}
    peer = {"contract": contract(cfg), "geometry": [geometry], "ranks": [{}], "loads": [0]}
    d = {"contract": contract(replace(cfg, role="decode", max_num_seqs=128)), "geometry": [geometry.copy()], "ranks": [{}], "loads": [0]}
    peers = {"prefill": peer, "decode": d}
    assert capacities(peers, 1)[0].d_seqs == 128
    target = d["geometry"][0] if field in geometry else d["contract"]
    target[field] = "different"
    with pytest.raises(ValueError, match=field):
        capacities(peers, 1)


def test_admission_tracks_real_blocks_and_two_stage_release() -> None:
    cfg = Config(role="proxy", backend="fixture", dp=2, ep=2, max_model_len=139264)
    router = Router(cfg)
    limits = [
        Capacity(64, 128, 1500, 1000, 128, 114048, 9653952, 2048 << 20, 5),
        Capacity(64, 128, 1500, 1100, 128, 114048, 9653952, 2048 << 20, 5),
    ]
    job = Job("long", [7] * 131072, {"max_tokens": 1024})
    lease = router.acquire(job, limits)
    assert lease.rank == 1
    assert router.staged == [0, 1024 * 114048 + 9653952]
    assert router.d_blocks == [0, 1034] and router.p_blocks == [0, 1025]
    lease.prefilled()
    assert not any(router.p_blocks) and router.staged[1]
    lease.restored()
    assert not any(router.staged) and router.d_blocks[1]
    with pytest.raises(ServiceError) as err:
        router.acquire(job, limits)
    assert err.value.status_code == 429
    lease.close()
    lease.close()
    assert not any(router.d_blocks + router.p_blocks + router.decodes + router.d + router.p + router.staged)
    tiny = [replace(cap, stage_bytes=1) for cap in limits]
    with pytest.raises(ServiceError, match="transfer budget"):
        router.acquire(job, tiny)
    only = router.acquire(Job("p", job.ids, {"max_tokens": 1}), tiny)
    assert not any(router.d_blocks + router.staged)
    only.close()


def test_zos_extra_reservation_and_direct_args(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cap = Capacity(10, 20, 100, 100, 128, 114048, 9653952, 2048 << 20, 5)
    job = Job("border", [7] * 120, {"max_tokens": 3})
    assert cap.cost(job, 32768).d == 2 and replace(cap, decode_zos=True).cost(job, 32768).d == 3
    from serving import pair

    cfg = Pair(
        "10.1.2.3",
        "10.1.2.4",
        "/models/p",
        "/models/d",
        transport="hccl",
        device_mb=1024,
        zero_bounce=True,
        decode_zos=True,
        host_engram=True,
        kv_shared_dir="/dev/shm",
        responses_db="/state/db",
    ).validate()
    assert "--responses-db" in cfg.flags("proxy") and "--responses-db" not in cfg.flags("decode")
    assert "--kv-shared-dir" in cfg.flags("decode") and "--kv-shared-dir" not in cfg.flags("proxy")
    path = tmp_path / "p.json"
    cfg.save(path)
    commands = []
    monkeypatch.setattr(pair.subprocess, "run", lambda command, **kw: commands.append((command, kw["env"])))
    pair.run(SimpleNamespace(config=path, action="link", pairs=8, node="d"))
    pair.run(SimpleNamespace(config=path, action="compare", cancel_race=True, baseline="base.json"))
    assert "--zero-bounce" in commands[0][0]
    assert commands[0][1]["DEEPINFER_ZERO_OVERHEAD_SCHEDULING"] == "1"
    assert {"--require-zos", "--cancel-race", "--require-cache"} <= set(commands[1][0])


def test_proxy_waiter_cancel_and_recovery() -> None:
    async def run() -> None:
        cfg = Config(dp=1, ep=1, role="proxy", backend="fixture")
        router = Router(cfg)
        peer = SimpleNamespace(limits=[Capacity(8, 1, 1024, 1024, 128, 256, 32, 1 << 20, 5)], ready=lambda: True)
        job = Job("first", [1] * 257, {"max_tokens": 20})
        first = await router.reserve(job, peer)
        first.prefilled()
        first.restored()
        waiter = asyncio.create_task(router.reserve(job, peer))
        await asyncio.sleep(0)
        assert router.waiting_bytes and not waiter.done()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert not router.waiting_bytes and router.decodes == [1]
        waiter = asyncio.create_task(router.reserve(job, peer))
        await asyncio.sleep(0)
        first.close()
        next_lease = await asyncio.wait_for(waiter, 2)
        next_lease.close()
        assert not any(router.decodes + router.staged + router.d_blocks)

    asyncio.run(run())


def test_failure_before_restore_reclaims_source_ticket(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections.abc import AsyncIterator

    async def scenario() -> None:
        cfg = Config(dp=1, ep=1, role="proxy", backend="fixture")
        remote = Remote(cfg)
        key = "a" * 32
        seen = []

        async def control(req: httpx.Request) -> httpx.Response:
            assert req.url.path == "/internal/release"
            seen.append(json.loads(req.content))
            return httpx.Response(202)

        async def fail(role: str, rank: int, job: Job) -> AsyncIterator[Packet]:
            if role == "decode":
                raise ServiceError(503, "D unavailable")
            yield Packet(job.id, prompt_len=1, handoff=json.dumps([[1], "", {"id": key}]).encode())

        monkeypatch.setattr(remote, "_call", fail)
        async with httpx.AsyncClient(transport=httpx.MockTransport(control)) as client:
            remote.client = client
            job = Job("drop", [1], {"max_tokens": 2})
            lease = Router(cfg).acquire(job)
            with pytest.raises(ServiceError):
                await anext(remote.stream(lease, job))
            lease.close()
        assert seen == [{"rank": 0, "ticket_id": key}]

    asyncio.run(scenario())


def test_acceptance_real_loopback_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = fixture(p_port=free_port(), d_port=free_port(), api_port=free_port(), kv_port=free_port())
    monkeypatch.setenv("DEEPINFER_PD_SECRET", plan.secret)
    monkeypatch.setenv("DEEPINFER_API_KEY", "test-client-only")
    report = tmp_path / "report.json"

    async def run() -> None:
        p, d, proxy = (arguments(plan.flags(role)) for role in ("prefill", "decode", "proxy"))
        async with live(p), live(d), live(proxy):
            await check(plan, True, str(report), False)
            async with live(replace(proxy, role="normal", port=free_port())) as (other, _):
                with pytest.raises(RuntimeError, match="different P/D group"):
                    await check(replace(plan, api_port=other.base_url.port), False, None)

    asyncio.run(run())
    data = json.loads(report.read_bytes())
    assert data["passed"] and data["probes"][0]["extend"]["cached"] == 256
    assert plan.secret not in report.read_text()
