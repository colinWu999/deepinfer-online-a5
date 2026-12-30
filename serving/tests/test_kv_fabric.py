"""Transport negotiation, failure recovery, and two real isolated Gloo ranks."""

from __future__ import annotations

import asyncio
import os
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import pytest

from serving.kv import KVStore
from serving.kv_transfer import KVClient, KVServer


@contextmanager
def fabric_pair(timeout: float = 30, backend: str = "gloo") -> Iterator[tuple[KVServer, KVClient]]:
    key = os.urandom(32)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = KVServer(KVStore("lane", 4), ("127.0.0.1", 0), key, transport=backend, fabric_port=port, timeout=timeout).start()
    d = KVClient(KVStore("lane", 4), p.address, key, transport=backend, fabric_port=port, timeout=timeout)
    try:
        yield p, d
    finally:
        d.close()
        p.close()


@contextmanager
def local_engine_group(distributed: Any) -> Iterator[None]:
    """Never change a caller-owned process group."""
    if distributed.is_initialized():
        yield
        return
    import torch

    store = distributed.TCPStore("127.0.0.1", 0, 1, True, use_libuv=os.name != "nt")
    distributed.init_process_group("gloo", store=store, rank=0, world_size=1)
    before = distributed.group.WORLD
    try:
        yield
        assert distributed.group.WORLD is before
        probe = torch.tensor([19])
        distributed.all_reduce(probe)
        assert probe.item() == 19
    finally:
        distributed.destroy_process_group()


def test_gloo_two_processes_incremental_transfer_and_corruption(monkeypatch: pytest.MonkeyPatch) -> None:
    distributed = pytest.importorskip("torch.distributed")
    if not distributed.is_gloo_available():
        pytest.skip("Gloo unavailable in this torch build")
    with local_engine_group(distributed), fabric_pair() as (p, d):
        blocks = [os.urandom(114048) for _ in range(5)]
        state = os.urandom(8192)
        for count in [2, 5, 5]:
            ids = list(range(count * 4))
            ticket = p.stage(ids, blocks[:count], state)
            assert d.fetch_async(ticket, ids).result(timeout=35) == (blocks[:count], state)
        expected = len(blocks) * len(blocks[0]) + 2 * len(state)
        assert d.stats().get("fabric_bytes") == expected
        assert d.stats()["tcp_bytes"] == 0
        assert d.stats()["fabric_ready"] == p.stats()["fabric_ready"] == 1
        assert d._fabric._seq == p._fabric._seq == 2
        assert p._fabric._process.pid != d._fabric._process.pid != os.getpid()
        assert distributed.is_initialized()
        exchange = d._fabric.exchange

        def corrupt(*args: Any) -> bytearray:
            packet = exchange(*args)
            assert packet is not None
            packet[-1] ^= 1
            return packet

        monkeypatch.setattr(d._fabric, "exchange", corrupt)
        ids = list(range(19))
        ticket = p.stage(ids, blocks, state)
        assert d.fetch(ticket, ids) == (blocks, state)
        assert d.stats()["fabric_failures"] == 1
        assert d.stats()["tcp_bytes"] == len(blocks[-1]) + len(state)
        assert d._fabric._disabled and p._fabric._disabled
        assert d.stats()["fabric_disabled"] == p.stats()["fabric_disabled"] == 1
        assert distributed.is_initialized()


def test_offline_helper_retries_on_same_authenticated_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any) -> None:
        raise TimeoutError("simulated stalled private process group")

    with fabric_pair(timeout=3) as (p, d):
        for peer in [p, d]:
            monkeypatch.setattr(peer._fabric, "exchange", fail)
        for i in range(2):
            ids = [i] * 4
            ticket = p.stage(ids, [b"kv"], b"s")
            assert d.fetch(ticket, ids) == ([b"kv"], b"s")
        assert d.stats()["tcp_bytes"] == 6
        assert d.stats()["fabric_offline"] == 1
        assert d.stats()["fabric_failures"] == 1
        assert p.stats()["fabric_failures"] == 1


def test_busy_lane_uses_tcp_for_other_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    with fabric_pair(timeout=5) as (p, d):
        entered = threading.Event()
        release = threading.Event()

        def simulate(*args: Any) -> Any:
            entered.set()
            release.wait(3)
            return None if args[2] is not None else bytearray(b"one1")

        for peer in [p, d]:
            monkeypatch.setattr(peer._fabric, "exchange", simulate)
        first = d.fetch_async(p.stage([1], [b"one"], b"1"), [1])
        try:
            assert entered.wait(2)
            assert d.fetch(p.stage([2], [b"two"], b"2"), [2]) == ([b"two"], b"2")
            assert d.stats()["tcp_bytes"] == 4
            assert d.stats()["fabric_busy"] == 1
        finally:
            release.set()
        assert first.result(timeout=2) == ([b"one"], b"1")
        assert d.stats()["fabric_bytes"] == 4


def test_large_payload_limit_and_invalid_fabric_port() -> None:
    with pytest.raises(ValueError):
        KVClient(KVStore("x"), ("127.0.0.1", 7), os.urandom(32), transport="gloo")
    with fabric_pair() as (p, _):
        assert not p._fabric.claim(0)
        assert not p._fabric.claim((256 << 20) + 1)
        assert p.stats()["fabric_oversize"] == 1
        assert not p._fabric.claim(1, 2)
        assert p.stats()["fabric_mismatch"] == 1


def test_real_torch_tensor_copy_and_promotion_on_cpu() -> None:
    torch = pytest.importorskip("torch")
    store = KVStore("t", 4, device="cpu", device_bytes=8, host_bytes=64)
    blocks = torch.arange(12, dtype=torch.uint8).view(3, 4)
    state = torch.arange(3, dtype=torch.uint8)
    store.save([1] * 12, blocks, state)
    blocks.zero_()
    state.zero_()
    hit = store.match([1] * 13, as_tensors=True)
    assert hit.hit_tokens == 12
    assert hit.blocks.contiguous().view(-1).tolist() == list(range(12))
    assert hit.state.tolist() == list(range(3))
    hit.blocks.zero_()
    assert store.match([1] * 13).blocks[0] == bytes(range(4))


def test_private_lane_inside_real_rank_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise nested spawn exactly as the live worker does, without weights."""
    distributed = pytest.importorskip("torch.distributed")
    if not distributed.is_gloo_available():
        pytest.skip("Gloo unavailable in this torch build")
    from serving.config import Config
    from serving.pool import RankPool
    from serving.wire import Job

    monkeypatch.setenv("DEEPINFER_PD_SECRET", os.urandom(32).hex())
    with socket.socket() as wire, socket.socket() as rendezvous:
        wire.bind(("127.0.0.1", 0))
        rendezvous.bind(("127.0.0.1", 0))
        cfg = Config(
            dp=1,
            ep=1,
            backend="fixture",
            role="prefill",
            kv_transport="gloo",
            kv_port=wire.getsockname()[1],
            kv_fabric_port=rendezvous.getsockname()[1],
            kv_timeout=30,
            startup_timeout=30,
            timeout=40,
            drain_timeout=5,
        )

    async def round_trip() -> None:
        p, d = RankPool(cfg), RankPool(replace(cfg, role="decode"))
        try:
            await asyncio.gather(p.start(), d.start())
            prompt = Job("fixture-1", list(range(255)), {"max_tokens": 3})
            handoff = [item async for item in p.stream(0, prompt)]
            assert len(handoff) == 1 and handoff[0].handoff
            output = [item async for item in d.stream(0, replace(prompt, handoff=handoff[0].handoff))]
            assert output[-1].finish == "length"
            async with asyncio.timeout(5):
                while not d.status[0].get("transfer_received_bytes"):
                    await asyncio.sleep(0.05)
            assert d.status[0]["transfer_fabric_bytes"] == 2 * 32 + len(b"test-state")
            assert p.ready() and d.ready()
        finally:
            await asyncio.gather(p.close(), d.close())

    asyncio.run(round_trip())
