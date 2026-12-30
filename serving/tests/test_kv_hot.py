# SPDX-License-Identifier: Apache-2.0
"""Independent ownership, exact-version reuse and memory limits for P restores."""

from __future__ import annotations

import gc
import weakref
from typing import Any

import pytest

from serving.kv import KVStore, VerifiedRows

torch = pytest.importorskip("torch")
FLAG = "DEEPINFER_KV_HOT_PREFIX_MB"


def store(monkeypatch: pytest.MonkeyPatch, device: int = 4 << 20, host: int = 0) -> KVStore:
    monkeypatch.setenv(FLAG, "1")
    return KVStore("hot", 4, device_bytes=device, host_bytes=host, device="cpu")


def test_packed_760_row_restore_and_public_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = store(monkeypatch)
    ids = list(range(760 * 4))
    blocks = torch.arange(760 * 17, dtype=torch.uint8).reshape(760, 17)
    state = torch.arange(9, dtype=torch.uint8)
    with torch.inference_mode():
        cache.save(ids, blocks, state)
    calls = []
    original = torch.stack

    def count(rows: list, *args: Any, **kwargs: Any) -> Any:
        calls.append(len(rows))
        return original(rows, *args, **kwargs)

    monkeypatch.setattr(torch, "stack", count)
    with torch.inference_mode():
        a, tail = cache.restore_prefix(cache.match(ids + [55], defer=True))
        assert a.is_contiguous() and torch.equal(a, blocks)
        assert torch.equal(tail, state)
        tail.zero_()
        for i in range(8):
            hit = cache.match(ids + [i], defer=True)
            borrowed, current = cache.restore_prefix(hit)
            assert borrowed is a and torch.equal(current, state)
    independent = cache.match(ids + [22], as_tensors=True)
    independent.blocks.zero_()
    independent.state.zero_()
    second, current = cache.as_tensors(hit.blocks, hit.state)
    assert torch.equal(second, blocks) and torch.equal(current, state)
    assert a.data_ptr() != second.data_ptr() and a.data_ptr() != independent.blocks.data_ptr()
    assert calls == [760]
    stats = cache.stats()
    assert stats["hot_prefix_bytes"] == 760 * 17
    assert stats["hot_prefix_hits"] == 10 and stats["hot_prefix_builds"] == 1
    assert stats["device_bytes"] == 760 * 17 + 9


def test_same_semantic_key_rewritten_or_older_hit_retained(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = store(monkeypatch)
    ids = list(range(12))
    blocks = torch.arange(12, dtype=torch.uint8).reshape(3, 4)
    state = torch.arange(4, dtype=torch.uint8)
    cache.save(ids, blocks, state)
    old = cache.match(ids + [71], defer=True)
    packed, _ = cache.restore_prefix(old)
    # Only the state changed. Rows can be borrowed but state is always fresh.
    cache.save(ids, blocks, state + 1)
    same, current = cache.restore_prefix(cache.match(ids + [72], defer=True))
    assert same is packed and torch.equal(current, state + 1)
    changed = blocks.clone()
    changed[1] += 17
    cache.save(ids, changed, state + 2)
    new, current = cache.restore_prefix(cache.match(ids + [73], defer=True))
    assert new is not packed and torch.equal(new, changed) and torch.equal(current, state + 2)
    # The old lookup owns its exact references even after replacement.
    previous, current = cache.restore_prefix(old)
    assert torch.equal(previous, blocks) and torch.equal(current, state)
    assert cache.stats()["hot_prefix_builds"] == 2 and cache.stats()["hot_prefix_bypasses"] == 1


def test_modified_borrowed_matrix_and_untrusted_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = store(monkeypatch)
    blocks = torch.arange(8, dtype=torch.uint8).reshape(2, 4)
    state = torch.arange(5, dtype=torch.uint8)
    cache.save([1] * 8, blocks, state)
    hit = cache.match([1] * 9, defer=True)
    with torch.inference_mode():
        packed, _ = cache.restore_prefix(hit)
        packed.fill_(42)  # Violates the read-only contract. Detect it anyway.
        fixed, _ = cache.restore_prefix(hit)
    assert torch.equal(fixed, blocks) and fixed is not packed
    hit.blocks[0] = hit.blocks[0] + 30
    changed, _ = cache.restore_prefix(hit)
    assert torch.equal(changed[0], blocks[0] + 30)
    alternate = store(monkeypatch)
    for delta in (1, 2):
        rows, _ = alternate.as_tensors([x + delta for x in blocks], state)
        assert torch.equal(rows, blocks + delta)
    assert alternate.stats()["hot_prefix_builds"] == 0
    assert torch.equal(alternate.restore_prefix(hit)[0], changed)
    assert alternate.stats()["hot_prefix_builds"] == 0


def test_eviction_does_not_pin_sources_or_allow_stale_hits(monkeypatch: pytest.MonkeyPatch) -> None:
    cache = store(monkeypatch, device=16)
    blocks = torch.arange(12, dtype=torch.uint8).reshape(3, 4)
    state = torch.arange(4, dtype=torch.uint8)
    cache.save([5] * 12, blocks, state)
    old = cache.match([5] * 13, defer=True)
    row_ref = weakref.ref(old.blocks[0])
    packed, _ = cache.restore_prefix(old)
    pack_ref = weakref.ref(packed)
    del old, packed
    cache.save([9] * 12, blocks + 5, state + 5)
    gc.collect()
    assert row_ref() is None
    assert cache.match([5] * 13).hit_tokens == 0
    rows, _ = cache.restore_prefix(cache.match([9] * 13, defer=True))
    assert torch.equal(rows, blocks + 5)
    gc.collect()
    assert pack_ref() is None
    assert cache.stats()["hot_prefix_bytes"] == 12


def test_device_limit_host_spill_and_decode_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    state = torch.arange(4, dtype=torch.uint8)
    blocks = torch.ones((3, 4), dtype=torch.uint8)
    mixed = store(monkeypatch, device=8, host=128)
    mixed.save([1] * 12, blocks, state)
    hit = mixed.match([1] * 13, defer=True)
    rows, tail = mixed.restore_prefix(hit)
    assert torch.equal(rows, blocks) and torch.equal(tail, state)
    assert mixed.stats()["hot_prefix_bypasses"] == 1 and mixed.stats()["hot_prefix_bytes"] == 0
    large = store(monkeypatch)
    above_limit = torch.zeros((2, (1 << 19) + 1), dtype=torch.uint8)
    large.save([1] * 8, above_limit, state)
    assert torch.equal(large.match([1] * 9, as_tensors=True).blocks, above_limit)
    assert large.stats()["hot_prefix_bypasses"] == 1 and not large.stats()["hot_prefix_bytes"]
    decode = store(monkeypatch)
    rows = VerifiedRows([b"1234", b"5678"], b"abcd", decode.prefix([0] * 8), [b"1", b"2", b"3"])
    for _ in range(2):
        matrix, tail = decode.as_tensors(rows, rows.sources[-1])
        assert matrix.numpy().tobytes() == b"12345678" and tail.numpy().tobytes() == b"abcd"
    assert decode.stats()["hot_prefix_bytes"] == 0 and decode.stats()["device_hit_bytes"] == 12


def test_disabled_by_default_and_limit_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(FLAG, raising=False)
    cache = KVStore("ordinary", 4, device="cpu", device_bytes=64)
    cache.save([1] * 8, torch.ones((2, 4), dtype=torch.uint8), torch.ones(4, dtype=torch.uint8))
    hit = cache.match([1] * 9, defer=True)
    a, _ = cache.restore_prefix(hit)
    b, _ = cache.restore_prefix(hit)
    assert a.data_ptr() != b.data_ptr()
    assert not cache._hot_limit and "hot_prefix_hits" not in cache.stats()
    for value in ("-1", "257", "bad"):
        monkeypatch.setenv(FLAG, value)
        with pytest.raises(ValueError):
            KVStore("ordinary")
