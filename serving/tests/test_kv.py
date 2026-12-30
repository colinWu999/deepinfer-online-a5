"""Exercise actual loopback TCP and cache logic on a CPU-only Python install."""

from __future__ import annotations

import concurrent.futures
import gc
import os
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pytest

from serving.kv import KVStore
from serving.kv_transfer import KVClient, KVServer

SECRET = b"deployment-test-secret"


@contextmanager
def pair(*, client_opts: dict | None = None, **server_opts: object) -> Iterator[tuple[KVServer, KVClient]]:
    p = KVServer(KVStore("test-r0", 4), ("127.0.0.1", 0), SECRET, **server_opts).start()
    d = KVClient(KVStore("test-r0", 4), p.address, SECRET, **(client_opts or {}))
    try:
        yield p, d
    finally:
        d.close()
        p.close()


def test_adaptive_snapshot_resumes_only_with_complete_state() -> None:
    # Same boundary arithmetic as a 98K input sharing 97,280 of 100,352 tokens.
    store = KVStore("test")
    ids = np.arange(100_352, dtype=np.int32)
    blocks = np.arange(784 * 32, dtype=np.uint8).reshape(784, 32)
    for pos in (32768, 65536, 98304, len(ids)):
        store.save(ids[:pos], blocks[: pos // 128], b"state!")
    ids[97_280] += 1
    hit = store.match(ids)
    assert hit.kv_matched_tokens == 97_280
    assert hit.hit_tokens == 65_536
    assert hit.checkpoints == [97_280, 98_304]
    assert hit.state == b"state!"
    assert len(hit.blocks) == 512
    store.save(ids[:97_280], blocks[:760], b"new!!!")
    hit = store.match(ids)
    assert hit.hit_tokens == 97_280
    assert hit.state == b"new!!!"
    assert hit.checkpoints == [98_304]
    assert hit.blocks[-1] == blocks[759].tobytes()


def test_match_requires_complete_blocks_and_leaves_sample_token() -> None:
    store = KVStore("rev", 4, checkpoint_tokens=8)
    ids = list(range(9))
    store.save(ids[:4], [b"aaaa"], b"4")
    store.save(ids[:8], [b"aaaa", b"bbbb"], b"8")
    store.save(ids, [b"aaaa", b"bbbb", b"cccc"], b"9")
    assert store.match(ids[:4]).hit_tokens == 0
    assert store.match(ids[:8]).hit_tokens == 4
    assert store.match(ids).hit_tokens == 8
    assert store.match(ids + [10]).hit_tokens == 8  # no partial block reuse on P
    assert store.match([100, *ids[1:]]).kv_matched_tokens == 0
    assert store.match([*ids[:4], 100, *ids[5:]]).hit_tokens == 4
    assert store.match(ids, "other-picture").hit_tokens == 0
    assert KVStore("rev2", 4).prefix(ids).keys[-1] != store.prefix(ids).keys[-1]


def test_immutable_storage_and_eviction() -> None:
    store = KVStore("t", 4, host_bytes=12, state_fraction=0.5, max_tails=1)
    rows = np.full((1, 4), 7, dtype=np.uint8)
    state = bytearray(b"1234")
    store.save([1] * 4, rows, state)
    rows[:] = 8
    state[:] = b"xxxx"
    hit = store.match([1] * 5)
    assert hit.blocks == [b"\x07" * 4]
    assert hit.state == b"1234"
    for token in range(1, 21):
        store.save([token] * 3, rows, state)
        stats = store.stats()
        assert stats["host_bytes"] <= 12
        assert stats["states"] <= 1
        assert stats["tails"] <= 1
    assert store.match([1] * 5).hit_tokens == 0
    assert store.stats()["evictions"] > 0


def test_missing_state_is_never_treated_as_a_hit() -> None:
    store = KVStore("t", 4, host_bytes=16, state_fraction=0.25)
    store.save([1] * 8, [b"x", b"y"], b"too big")
    hit = store.match([1] * 9)
    assert hit.hit_tokens == 0 and hit.blocks is None and hit.state is None
    assert hit.kv_matched_tokens == 8 and hit.checkpoints == []
    uncached = KVStore("zero", 4, host_bytes=0, checkpoint_tokens=4)
    assert not uncached.match([1] * 16).checkpoints


def test_reinserted_block_invalidates_dependent_state() -> None:
    store = KVStore("rev", 4)
    store.save([1] * 8, [b"aaaa", b"bbbb"], b"8")
    store.save([1] * 4, [b"xxxx"], b"4")
    hit = store.match([1] * 9)
    assert hit.hit_tokens == 4 and hit.kv_matched_tokens == 8
    assert hit.checkpoints == [8]
    assert hit.blocks == [b"xxxx"]


def test_reused_export_and_fallback_after_eviction() -> None:
    with pair() as (p, d):
        p.store.save([1] * 4, [b"abcd"], b"4")
        ticket = p.stage([1] * 8, [b"abcd", b"efgh"], b"8", reused_tokens=4)
        assert d.fetch(ticket, [1] * 8) == ([b"abcd", b"efgh"], b"8")
        assert p.store.stats()["reused_host_rows"] == 1
        ticket = p.stage([2] * 8, [b"ijkl", b"mnop"], b"8", reused_tokens=4)
        assert d.fetch(ticket, [2] * 8) == ([b"ijkl", b"mnop"], b"8")
        assert p.store.stats()["reused_host_rows"] == 1
        # A token count alone cannot authorize substituting stale physical data.
        ticket = p.stage([2] * 8, [b"new!", b"mnop"], b"9", reused_tokens=4)
        assert d.fetch(ticket, [2] * 8) == ([b"new!", b"mnop"], b"9")
        assert p.store.stats()["reused_host_rows"] == 1
        with pytest.raises(ValueError):
            p.stage([2] * 8, [b"ijkl", b"mnop"], b"8", reused_tokens=3)
        assert p.stats()["staged_count"] == 0


def test_done_releases_staging_before_client_can_reuse_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold the sender immediately after the final frame, even on a fast loopback."""
    from serving import kv_transfer

    original = kv_transfer._send
    paused = threading.Event()
    resume = threading.Event()

    def pause_after_done(sock: socket.socket, payload: bytes, deadline: float) -> None:
        original(sock, payload, deadline)
        if len(payload) == kv_transfer._MAC and not paused.is_set():
            paused.set()
            resume.wait(timeout=3)

    monkeypatch.setattr(kv_transfer, "_send", pause_after_done)
    with pair(max_staged=1, max_staged_bytes=4, workers=1) as (p, d):
        try:
            assert d.fetch(p.stage([1], [b"abc"], b"s"), [1]) == ([b"abc"], b"s")
            assert paused.wait(2)
            stats = p.stats()
            assert stats["staged_count"] == stats["staged_bytes"] == 0
            assert stats["transfers"] == 1 and stats["sent_bytes"] == 4
            second = p.stage([2], [b"def"], b"t")
        finally:
            resume.set()
        assert d.fetch(second, [2]) == ([b"def"], b"t")


class _Tensor:
    """Test the ownership and admission policy on CPU, independent of torch."""

    device = "test"
    dtype = "torch.uint8"

    def __init__(self, array: np.ndarray) -> None:
        self.array = array
        self.ndim = array.ndim

    def __len__(self) -> int:
        return len(self.array)

    def __getitem__(self, index: int | slice) -> _Tensor:
        return _Tensor(self.array[index])

    def detach(self) -> _Tensor:
        return self

    def clone(self) -> _Tensor:
        return _Tensor(self.array.copy())

    def numel(self) -> int:
        return self.array.size

    def numpy(self) -> np.ndarray:
        return self.array

    cpu = contiguous = detach


def test_device_pool_spill_and_decode_promotion(monkeypatch: pytest.MonkeyPatch) -> None:
    store = KVStore("test-r0", 4, device_bytes=8, host_bytes=64)
    blocks = _Tensor(np.arange(12, dtype=np.uint8).reshape(3, 4))
    state = _Tensor(np.array([12, 13], dtype=np.uint8))
    store.save([1] * 12, blocks, state)
    blocks.array[:] = 0
    state.array[:] = 0
    deferred = store.match([1] * 13, defer=True)
    assert deferred.hit_tokens == 12
    assert isinstance(deferred.state, _Tensor)
    hit = store.match([1] * 13)
    assert b"".join(hit.blocks) == bytes(range(12))
    assert hit.state == bytes([12, 13])
    assert 0 < store.stats()["device_bytes"] <= 8
    assert 0 < store.stats()["host_bytes"] <= 64
    with pair() as (p, d):
        d.store = KVStore("test-r0", 4, device_bytes=32, host_bytes=128)

        def materialize(rows: list, tail: bytes | _Tensor) -> tuple[list, _Tensor]:
            def convert(data: bytes | _Tensor) -> _Tensor:
                return data if isinstance(data, _Tensor) else _Tensor(np.frombuffer(data, np.uint8))

            return [convert(row) for row in rows], convert(tail)

        monkeypatch.setattr(d.store, "_materialize", materialize)
        for i in range(2):
            ticket = p.stage([1] * 12, hit.blocks, hit.state)
            rows, tail = d.store.as_tensors(*d.fetch(ticket, [1] * 12))
            assert b"".join(row.array.tobytes() for row in rows) == bytes(range(12))
            assert tail.array.tobytes() == bytes([12, 13])
            assert d.store.stats()["device_hit_bytes"] == i * 14


@pytest.mark.parametrize("device_budget", [6, 64])
def test_device_save_replaces_changed_physical_prefix_and_invalidates_old_state(device_budget: int) -> None:
    torch = pytest.importorskip("torch")
    # A six-byte pool forces the first row to spill before it is rewritten.
    store = KVStore("checkpoints", 4, device_bytes=device_budget, host_bytes=64, checkpoint_tokens=4, device="cpu")
    ids = list(range(9))
    blocks = torch.arange(8, dtype=torch.uint8).view(2, 4)
    state = torch.tensor([16, 17], dtype=torch.uint8)
    store.save(ids[:8], blocks, state)
    blocks[0, 0] = 23
    state[1] = 24
    store.save(ids[:8], blocks, state)
    hit = store.match(ids, as_tensors=True)
    assert hit.hit_tokens == 8 and torch.equal(hit.blocks, blocks) and torch.equal(hit.state, state)
    if device_budget == 64:
        # Re-observing identical bytes at a shorter checkpoint must preserve
        # the independent longer state even if the shorter state changes.
        store.save(ids[:4], blocks[:1], state + 1)
        assert store.match(ids).hit_tokens == 8
    blocks[0, 0] = 42
    state[1] = 43
    store.save(ids[:4], blocks[:1], state)
    hit = store.match(ids, as_tensors=True)
    assert hit.hit_tokens == 4 and hit.checkpoints == [8]
    assert torch.equal(hit.blocks, blocks[:1]) and torch.equal(hit.state, state)


@pytest.mark.parametrize("host_bytes", [0, 6])
def test_decode_device_only_dedup_and_deferred_eviction(host_bytes: int) -> None:
    pytest.importorskip("torch")
    with pair() as (p, d):
        d.store = KVStore("test-r0", 4, device_bytes=10, device="cpu", host_bytes=host_bytes)
        d.enable_device_hits()
        ids, data = [1] * 7, [b"abcd", b"efgh"]

        def fetch():
            return d.fetch_async(p.stage(ids, data, b"st"), ids).result(timeout=3)

        # Accumulate two full rows (including the masked tail) and one state.
        first, state = d.store.as_tensors(*fetch())
        assert first.numpy().tobytes() == b"abcdefgh" and state.numpy().tobytes() == b"st"
        first.zero_()
        state.zero_()
        pending = fetch()
        assert d.stats()["wire_host_hit_bytes"] == host_bytes
        assert d.stats()["wire_device_hit_bytes"] == 10 - host_bytes
        assert d.stats()["full_hits"] == 1
        assert d.stats()["received_bytes"] == 10
        assert d.store.stats()["device_pinned_bytes"] == 10 - host_bytes

        # Admission pressure from another sequence must not break the pending
        # restore. Unleased rows may be removed, leased ones must stay intact.
        other = [2] * 7
        d.store.as_tensors(*d.fetch(p.stage(other, [b"wxyz", b"1234"], b"xx"), other))
        assert d.store.stats()["device_bytes"] <= 10
        rows, state = d.store.as_tensors(*pending)
        assert rows.numpy().tobytes() == b"abcdefgh" and state.numpy().tobytes() == b"st"
        del pending
        gc.collect()
        assert d.store.stats()["device_pinned_bytes"] == 0


def test_failed_decode_unpins_before_future_traceback_is_released(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    with pair() as (p, d):
        d.store = KVStore("test-r0", 4, device_bytes=10, device="cpu", host_bytes=0)
        d.enable_device_hits()
        ids, data = [1] * 7, [b"abcd", b"efgh"]
        d.store.as_tensors(*d.fetch(p.stage(ids, data, b"st"), ids))
        with monkeypatch.context() as patch:

            def fail(*args: object) -> None:
                assert d.store.stats()["device_pinned_bytes"] == 8
                raise ConnectionAbortedError()

            patch.setattr(d, "_pull", fail)
            future = d.fetch_async(p.stage(ids, data, b"xx"), ids)
            with pytest.raises(ConnectionAbortedError):
                future.result(timeout=3)
            assert d.store.stats()["device_pinned_bytes"] == 0
        before = d.stats()["received_bytes"]
        rows, state = d.store.as_tensors(*d.fetch(p.stage(ids, data, b"xx"), ids))
        assert rows.numpy().tobytes() == b"abcdefgh" and state.numpy().tobytes() == b"xx"
        assert d.stats()["received_bytes"] == before + 2


def test_reject_bad_layout() -> None:
    store = KVStore("t", 4)
    for bad in ([], [-1], [1.0], [2**32], [[1]]):
        with pytest.raises(ValueError):
            store.prefix(bad)
    with pytest.raises(ValueError):
        store.save([1], [], b"s")
    with pytest.raises(ValueError):
        store.save([1] * 6, [b"1", b"12"], b"s")
    with pytest.raises(ValueError):
        store.save([1], np.zeros((1, 2), dtype=np.int32), b"s")
    store.save([1], [b"row"], b"s")
    with pytest.raises(ValueError):
        store.save([1], [b"other-width"], b"s")


def test_real_tcp_incremental_transfer_and_reuse() -> None:
    with pair() as (p, d):
        prefix = list(range(8))
        blocks = [os.urandom(64 * 1024) for _ in range(3)]
        state = os.urandom(128 * 1024)
        ticket = p.stage(prefix, blocks[:2], state, "img")
        assert d.fetch(ticket, prefix, "img") == (blocks[:2], state)
        full = prefix + [99, 100]
        state2 = os.urandom(len(state))
        ticket = p.stage(full, blocks, state2, "img")
        assert d.fetch_async(ticket, full, "img").result(timeout=3) == (blocks, state2)
        stats = d.stats()
        assert stats["skipped_bytes"] == 2 * len(blocks[0])
        assert stats["missing_blocks"] == 3 and stats["missing_states"] == 2
        ticket = p.stage(full, blocks, state2, "img")
        assert d.fetch(ticket, full, "img") == (blocks, state2)
        assert stats["received_bytes"] == d.stats()["received_bytes"]
        # A different physical payload for the same tokens must trigger
        # another transfer even if only padding or a single value changed.
        blocks[0] = os.urandom(len(blocks[0]))
        ticket = p.stage(full, blocks, state2, "img")
        assert d.fetch(ticket, full, "img") == (blocks, state2)
        assert d.stats()["received_bytes"] - stats["received_bytes"] == len(blocks[0])
        assert p.stats()["sent_bytes"] == d.stats()["received_bytes"]


def test_single_use_binding_and_cancellation() -> None:
    with pair() as (p, d):
        ids = [1, 2, 3, 4]
        ticket = p.stage(ids, [b"blob"], b"st", "A")
        for t, tokens, image in (
            (ticket, ids, "B"),
            (ticket, [0, 2, 3, 4], "A"),
            ({**ticket, "width": 19}, ids, "A"),
            ({**ticket, "mac": "ff"}, ids, "A"),
        ):
            with pytest.raises(ValueError):
                d.fetch(t, tokens, image)
        d.verify_header(b"body", p.sign_header(b"body"))
        with pytest.raises(ValueError):
            d.verify_header(b"other", p.sign_header(b"body"))
        assert d.fetch(ticket, ids, "A") == ([b"blob"], b"st")
        with pytest.raises(OSError):
            d.fetch(ticket, ids, "A")
        ticket = p.stage(ids, [b"blob"], b"st")
        assert p.discard(ticket)
        assert not p.discard(ticket)
        with pytest.raises(OSError):
            d.fetch(ticket, ids)
        assert p.stats()["staged_count"] == 0


def test_expiry_and_capacity() -> None:
    with pair(max_staged_bytes=8, ttl=0.02, client_opts={"max_transfer_bytes": 4}) as (p, d):
        p.check_capacity(8)
        ticket = p.stage([1], [b"block"], b"st")
        with pytest.raises(BufferError):
            p.check_capacity(2)
        with pytest.raises(ValueError):
            d.fetch(ticket, [1])
        with pytest.raises(BufferError):
            p.stage([2], [b"block"], b"st")
        time.sleep(0.04)
        p.stage([3], [b"block"], b"st")
        assert p.stats()["expired"] == 1
        assert p.stats()["staged_bytes"] == 7


def test_corrupt_payload_never_enters_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from serving import kv_transfer

    original = kv_transfer._send

    def corrupt(sock: socket.socket, payload: bytes, deadline: float) -> None:
        original(sock, b"bad!" if payload == b"good" else payload, deadline)

    monkeypatch.setattr(kv_transfer, "_send", corrupt)
    with pair() as (p, d):
        ticket = p.stage([1] * 8, [b"test", b"good"], b"state")
        with pytest.raises(ValueError, match="integrity"):
            d.fetch(ticket, [1] * 8)
        assert d.store.stats()["host_bytes"] == 0 and d.stats()["receiving_bytes"] == 0


def test_unknown_secret_and_namespace() -> None:
    with pair() as (p, _):
        ticket = p.stage([5], [b"k"], b"state")
        for ns, secret in (("other", SECRET), ("test-r0", b"x" * len(SECRET))):
            client = KVClient(KVStore(ns, 4), p.address, secret)
            try:
                with pytest.raises(ValueError):
                    client.fetch(ticket, [5])
                assert client.store.stats()["host_bytes"] == 0
            finally:
                client.close()
        assert p.discard(ticket)


def test_bounded_async_queue_and_shutdown() -> None:
    with pair(workers=8, client_opts={"workers": 4}) as (p, d):
        futures = []
        for i in range(16):
            data = i.to_bytes(4, "big")
            ticket = p.stage([i] * 8, [data] * 2, data)
            futures.append(d.fetch_async(ticket, [i] * 8))
        for i, f in enumerate(futures):
            data = i.to_bytes(4, "big")
            assert f.result(timeout=3) == ([data] * 2, data)
        stalled = socket.create_connection(p.address, timeout=3)
        try:
            assert stalled.recv(8) == b"DI-KV-01"
            with concurrent.futures.ThreadPoolExecutor() as pool:
                pool.submit(p.close).result(timeout=2)
        finally:
            stalled.close()


def test_client_queue_backpressure(monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()
    with pair(client_opts={"max_pending": 1}) as (p, d):
        ticket = p.stage([1], [b"aa"], b"bb")
        fetch = d.fetch

        def blocked(*args: object) -> tuple[list[bytes], bytes]:
            release.wait(timeout=2)
            return fetch(*args)

        monkeypatch.setattr(d, "fetch", blocked)
        f = d.fetch_async(ticket, [1])
        try:
            with pytest.raises(BufferError):
                d.fetch_async(ticket, [1])
        finally:
            release.set()
        assert f.result(timeout=3) == ([b"aa"], b"bb")


def test_client_shutdown_interrupts_receiving() -> None:
    with pair() as (p, d), socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(2)
        d.address = listener.getsockname()
        future = d.fetch_async(p.stage([1], [b"aa"], b"bb"), [1])
        conn, _ = listener.accept()
        with conn, concurrent.futures.ThreadPoolExecutor() as pool:
            conn.settimeout(2)
            conn.sendall(b"DI-KV-01" + os.urandom(32))
            assert conn.recv(1)
            pool.submit(d.close).result(timeout=2)
            assert future.done()
            with pytest.raises(OSError):
                future.result()
            assert d.stats()["receiving_bytes"] == 0
