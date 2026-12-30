"""Direct tensor transport with a real, private Gloo pair and an existing world."""

from __future__ import annotations

import ctypes
import gc
import os
import socket
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from serving import kv_direct, kv_transfer
from serving.kv import KVStore
from serving.kv_direct import DeviceRows
from serving.kv_transfer import KVClient, KVServer
from serving.tests.test_kv_fabric import local_engine_group

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
pytestmark = pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo for CPU tensor transport")


@contextmanager
def pair(*, timeout: float = 10, cap: int = 4096, pool: int = 4096) -> Iterator[tuple[KVServer, KVClient]]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    opts = dict(transport="gloo", fabric_port=port, zero_bounce=True, timeout=timeout)
    secret = os.urandom(32)

    def store() -> KVStore:
        return KVStore("private", 4, device="cpu", device_bytes=pool, host_bytes=0)

    p = KVServer(store(), ("127.0.0.1", 0), secret, max_staged_bytes=cap, **opts).start()
    d = KVClient(store(), p.address, secret, max_receiving_bytes=cap, **opts)
    d.enable_device_hits()
    try:
        yield p, d
    finally:
        d.close()
        p.close()
        for peer in (p, d):
            assert not peer._direct._thread or not peer._direct._thread.is_alive()
            assert peer._direct.group is None


def test_direct_no_payload_bounce_and_reuse_with_engine_world(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args: Any) -> None:
        pytest.fail("Direct transfer tried to export host bytes")

    original = torch.Tensor.cpu

    def only_metadata(tensor: Any, *args: Any, **kw: Any) -> Any:
        if tensor.dtype == torch.uint8:
            assert tensor.numel() == kv_direct._HEADER.size
        else:
            assert tensor.dtype == torch.int32
        return original(tensor, *args, **kw)

    with local_engine_group(dist), pair(cap=1 << 20, pool=1 << 20) as (p, d):
        world = dist.group.WORLD
        monkeypatch.setattr(torch.Tensor, "cpu", only_metadata)
        monkeypatch.setattr(kv_direct, "_host", unexpected)
        monkeypatch.setattr(kv_transfer, "_host", unexpected)
        monkeypatch.setattr(p.store, "export_host", unexpected)
        monkeypatch.setattr(d.store, "commit_host", unexpected)
        matrix = torch.randint(256, (5, 114048), dtype=torch.uint8)
        state = torch.randint(256, (4096,), dtype=torch.uint8)
        transferred = 0
        for length, changed, want in [(8, False, 2 * 114048 + 4096), (19, True, 3 * 114048 + 4096), (19, False, 0)]:
            if changed:
                state[0] ^= 1
            ids = list(range(length))
            n = (length + 3) // 4
            ticket = p.stage(ids, matrix[:n], state)
            assert ticket["direct"]
            assert not p._staged[bytes.fromhex(ticket["id"])].payloads
            result = d.fetch_async(ticket, ids).result(timeout=5)
            if want:
                assert isinstance(result[0], DeviceRows)
                assert result[0].receipt.packet.numel() == want + kv_direct._HEADER.size
            received, tail = d.as_tensors(*result)
            assert torch.equal(received, matrix[:n]) and torch.equal(tail, state)
            received.zero_()
            tail.zero_()
            del result
            transferred += want
            assert d.stats()["direct_bytes"] == p.stats()["direct_bytes"] == transferred
            assert p.stats()["tcp_bytes"] == d.stats()["tcp_bytes"] == 0
            assert dist.group.WORLD is world and dist.get_world_size() == 1
        # A physical change in the same logical row invalidates only that row.
        matrix[2, 0] ^= 1
        result = d.fetch(p.stage(ids, matrix, state), ids)
        received, tail = d.as_tensors(*result)
        assert torch.equal(received, matrix) and torch.equal(tail, state)
        assert d.stats()["direct_bytes"] == transferred + 114048
        assert d.stats()["wire_device_hit_bytes"] == d.stats()["skipped_bytes"]
        assert p.store.stats()["host_bytes"] == d.store.stats()["host_bytes"] == 0
        del result
        gc.collect()
        assert d.stats()["receiving_bytes"] == d.store.stats()["device_pinned_bytes"] == 0


def test_direct_owns_snapshot_and_charges_pending_result() -> None:
    with pair(cap=16) as (p, d):
        rows = torch.arange(12, dtype=torch.uint8).view(3, 4)
        state = torch.arange(4, dtype=torch.uint8)
        ids = list(range(12))
        ticket = p.stage(ids, rows, state)
        with pytest.raises(BufferError):
            p.stage(ids, rows, state)
        rows.zero_()
        state.zero_()
        ready = d.fetch(ticket, ids)
        assert d.stats()["receiving_bytes"] == 16
        second = p.stage(ids, rows, state)
        with pytest.raises(BufferError):
            d.fetch(second, ids)
        assert p.discard(second)
        assert p.stats()["staged_bytes"] == 0
        active, tail = d.as_tensors(*ready)
        assert active.flatten().tolist() == list(range(12))
        assert tail.tolist() == list(range(4))
        del ready
        gc.collect()
        assert d.stats()["receiving_bytes"] == 0
        assert p.store.match(ids + [9]).hit_tokens == 12


def test_corrupt_receipt_retries_missing_rows_only(monkeypatch: pytest.MonkeyPatch) -> None:
    with pair() as (p, d):
        ids = list(range(8))
        blocks = torch.arange(8, dtype=torch.uint8).view(2, 4)
        state = torch.arange(17, dtype=torch.uint8)
        d.as_tensors(*d.fetch(p.stage(ids, blocks, state), ids))
        original = d._direct._transfer

        def corrupt(*args: Any) -> kv_direct.Receipt:
            receipt = original(*args)
            receipt.packet[-1] ^= 1
            receipt.checksum = kv_direct._checksum(receipt.packet)
            return receipt

        monkeypatch.setattr(d._direct, "_transfer", corrupt)
        state[4] = 77
        actual, tail = d.as_tensors(*d.fetch(p.stage(ids, blocks, state), ids))
        assert torch.equal(actual, blocks) and torch.equal(tail, state)
        for peer in (p, d):
            stats = peer.stats()
            assert stats["direct_bytes"] == 25 and stats["direct_fallback_bytes"] == 17
            assert stats["direct_failures"] == stats["direct_disabled"] == 1
        # A disabled pair must not initialize the helper backend on that port.
        ticket = p.stage(ids, blocks, state)
        assert "direct" not in ticket
        assert torch.equal(d.as_tensors(*d.fetch(ticket, ids))[1], state)
        assert d.stats()["tcp_bytes"] == 17 + 25
        assert d._fabric._process is None


def test_busy_direct_channel_falls_back_without_breaking_order(monkeypatch: pytest.MonkeyPatch) -> None:
    with pair() as (p, d):
        entered = threading.Event()
        proceed = threading.Event()
        original = d._direct.exchange

        def blocked(*args: Any) -> Any:
            entered.set()
            proceed.wait(3)
            return original(*args)

        monkeypatch.setattr(d._direct, "exchange", blocked)
        data = torch.tensor([[1, 2, 3]], dtype=torch.uint8)
        state = torch.tensor([4], dtype=torch.uint8)
        first = d.fetch_async(p.stage([1], data, state), [1])
        try:
            assert entered.wait(timeout=3)
            second = d.fetch(p.stage([2], data + 1, state), [2])
            assert torch.equal(d.as_tensors(*second)[0], data + 1)
            assert d.stats()["direct_busy"] == 1
        finally:
            proceed.set()
        assert torch.equal(d.as_tensors(*first.result(timeout=5))[0], data)
        assert d.stats()["direct_bytes"] == d.stats()["direct_fallback_bytes"] == 4
        assert not d.stats()["direct_disabled"]


def test_slow_native_driver_is_quarantined(monkeypatch: pytest.MonkeyPatch) -> None:
    with pair(timeout=1.5) as (p, d):
        release = threading.Event()

        def stalled(*args: Any) -> None:
            release.wait(timeout=4)
            raise TimeoutError("mock backend still owns its buffers")

        for peer in (p, d):
            monkeypatch.setattr(peer._direct, "_transfer", stalled)
        data = torch.tensor([[4, 5, 6]], dtype=torch.uint8)
        state = torch.tensor([63], dtype=torch.uint8)
        try:
            received = d.fetch(p.stage([1], data, state), [1])
            assert torch.equal(d.as_tensors(*received)[0], data)
            assert d.stats()["tcp_bytes"] == 4 and not d.stats()["direct_bytes"]
            assert p.stats()["direct_disabled"] and d.stats()["direct_disabled"]
        finally:
            release.set()


def test_direct_flag_is_authenticated_and_catalog_cannot_be_replayed() -> None:
    with pair() as (p, d):
        data = torch.tensor([[7, 5]], dtype=torch.uint8)
        state = torch.tensor([11], dtype=torch.uint8)
        ticket = p.stage([1], data, state)
        with pytest.raises(ValueError):
            d.fetch({**ticket, "direct": False}, [1])
        d.as_tensors(*d.fetch(ticket, [1]))
        with pytest.raises(OSError):
            d.fetch(ticket, [1])


def test_hccl_c_abi_contract_and_root_authentication(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check ctypes parameter positions. Hardware validation runs separately via kv_link."""
    calls = []
    root_value = os.urandom(4108)

    def root(out: Any) -> int:
        assert len(out) == 4108
        out.raw = root_value
        return 0

    def init(size: int, info: Any, rank: int, handle: Any) -> int:
        assert size == 2 and rank in {0, 1}
        assert info.raw == root_value
        ctypes.cast(handle, ctypes.POINTER(ctypes.c_void_p))[0] = 10 + rank
        return 0

    def send(address: int, count: int, dtype: int, peer: int, comm: Any, stream: int) -> int:
        calls.append(("send", address, count, dtype, peer, comm.value, stream))
        return 0

    def recv(address: int, count: int, dtype: int, peer: int, comm: Any, stream: int) -> int:
        calls.append(("recv", address, count, dtype, peer, comm.value, stream))
        return 0

    def destroy(comm: Any) -> int:
        calls.append(("destroy", comm.value))
        return 0

    lib = SimpleNamespace(HcclGetRootInfo=root, HcclCommInitRootInfo=init, HcclSend=send, HcclRecv=recv, HcclCommDestroy=destroy)
    abi = SimpleNamespace(check_hccl_abi=lambda: {"library": "/sdk/checked/libhccl.so"})
    monkeypatch.setitem(sys.modules, "serving.hccl_check", abi)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: {"/sdk/checked/libhccl.so": lib}[name])
    values = {}
    store = SimpleNamespace(set=values.__setitem__, get=values.__getitem__)
    session = os.urandom(32)
    p = kv_direct._HCCL(store, 0, session)
    with pytest.raises(ValueError, match="root"):
        kv_direct._HCCL(store, 1, os.urandom(32))
    d = kv_direct._HCCL(store, 1, session)
    packet = SimpleNamespace(
        dtype=torch.uint8, device=SimpleNamespace(type="npu"), is_contiguous=lambda: True, data_ptr=lambda: 1273, numel=lambda: 1024
    )
    p.transfer(packet, SimpleNamespace(npu_stream=25))
    d.transfer(packet, SimpleNamespace(npu_stream=26))
    p.close()
    p.close()
    d.close()
    assert calls == [
        ("send", 1273, 1024, 7, 1, 10, 25),
        ("recv", 1273, 1024, 7, 0, 11, 26),
        ("destroy", 10),
        ("destroy", 11),
    ]


def test_failed_hccl_sync_retains_packet_until_destroy() -> None:
    lane = kv_direct.DirectLane("hccl", 1, "127.0.0.1", 9999, 1)
    calls = []

    def sync() -> None:
        if calls:
            raise RuntimeError("post-launch failure")

    def transfer(packet: Any, stream: Any) -> None:
        assert lane._inflight is packet
        calls.append("sent")

    def close() -> None:
        assert lane._inflight.numel() == 10 + kv_direct._HEADER.size
        calls.append("destroy")

    lane.stream = SimpleNamespace(synchronize=sync)
    lane.group = SimpleNamespace(transfer=transfer, close=close)
    with pytest.raises(RuntimeError, match="post-launch failure"):
        lane._transfer(torch.device("cpu"), os.urandom(32), 10, None, b"", time.monotonic() + 1)
    lane._jobs.put(None)
    lane._worker()
    assert calls == ["sent", "destroy"] and lane._inflight is None


def test_stalled_device_copy_can_be_cancelled_during_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    with pair(timeout=30) as (p, d):
        began, release = threading.Event(), threading.Event()

        def stuck(*args: Any) -> bytes:
            began.set()
            release.wait(8)
            return b"abcd"

        monkeypatch.setattr(kv_direct.Snapshot, "fallback", stuck)
        monkeypatch.setattr(d._direct, "claim", lambda size: 0)
        data = torch.tensor([[4, 5, 6]], dtype=torch.uint8)
        future = d.fetch_async(p.stage([1], data, torch.tensor([63], dtype=torch.uint8)), [1])
        try:
            assert began.wait(3)
            start = time.monotonic()
            p.close()
            assert time.monotonic() - start < 3
            with pytest.raises(OSError):
                future.result(timeout=2)
            assert p.stats()["staged_count"] == d.stats()["receiving_bytes"] == 0
        finally:
            release.set()
        assert p._bounce.acquire(timeout=2)
        p._bounce.release()
