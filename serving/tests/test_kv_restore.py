# SPDX-License-Identifier: Apache-2.0
"""P checkpoint replay on contiguous and fragmented physical block tables."""

from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np
import pytest

from serving.kv import KVStore
from serving.native_pd import _DeviceCache

torch = pytest.importorskip("torch")
FLAG = "DEEPINFER_KV_HOT_PREFIX_MB"


def test_cached_chain_exact_bytes_and_image_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    ids = np.arange(100352, dtype=np.int32)
    monkeypatch.delenv(FLAG, raising=False)
    cold = KVStore("same", checkpoint_tokens=97280, device_bytes=1 << 20)
    monkeypatch.setenv(FLAG, "1")
    hot = KVStore("same", checkpoint_tokens=97280, device_bytes=1 << 20)
    assert hot.prefix(ids[:97280]) == cold.prefix(ids[:97280])
    for n in (97281, 100352, 100351):
        ids[-1] += 1
        assert hot.prefix(ids[:n]) == cold.prefix(ids[:n])
    assert hot.stats()["hot_key_rows"] == 3 * 760
    for index in (0, 97279, 12345):
        ids[index] += 1
        assert hot.prefix(ids) == cold.prefix(ids)
    assert hot.prefix(ids, "image") == cold.prefix(ids, "image")
    assert hot.prefix(ids, "different") == cold.prefix(ids, "different")
    assert hot.stats()["hot_key_rows"] == 3 * 760
    assert hot.prefix(ids.astype(">u8"), "different") == cold.prefix(ids, "different")
    assert hot.stats()["hot_key_rows"] == 4 * 760


def test_reused_keys_do_not_authorize_old_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FLAG, "1")
    store = KVStore("test", checkpoint_tokens=2048, device_bytes=4096, host_bytes=0, device="cpu")
    ids = np.arange(2051, dtype=np.int32)
    blocks = torch.zeros((16, 7), dtype=torch.uint8)
    state = torch.ones(23, dtype=torch.uint8)
    store.save(ids[:2048], blocks, state)
    hit = store.match(ids, defer=True)
    assert hit.hit_tokens == 2048 and store.stats()["hot_key_rows"] == 16
    packed, borrowed = store.restore_prefix(hit, borrow_state=True)
    _, owned = store.restore_prefix(hit)
    assert borrowed is hit.state and borrowed.data_ptr() != owned.data_ptr()
    owned.fill_(42)
    store.save(ids[:2048], blocks, state + 1)
    same, changed = store.restore_prefix(store.match(ids, defer=True), borrow_state=True)
    assert packed is same and torch.equal(changed, state + 1) and torch.equal(borrowed, state)
    store.save(ids[:1024], blocks[:8] + 1, state + 2)
    shorter = store.match(ids, defer=True)
    assert shorter.hit_tokens == 1024
    assert torch.equal(store.restore_prefix(shorter, borrow_state=True)[1], state + 2)


@pytest.mark.parametrize("mode", ["ascending", "descending", "swapped", "gaps"])
@pytest.mark.parametrize("count", [760, 784])
def test_restore_copy_and_tail_ownership(monkeypatch: pytest.MonkeyPatch, mode: str, count: int) -> None:
    table = list(range(3, 787))
    if mode == "descending":
        table.reverse()
    elif mode == "swapped":
        table[21], table[481] = table[481], table[21]
    elif mode == "gaps":
        table[7] = 1
        table[-3] = 2
    slot = NS(block_table=table, state_id=2)
    gpu = NS(gpu_blocks=torch.full((790, 17), 254, dtype=torch.uint8), gpu_states=torch.full((5, 9), 252, dtype=torch.uint8))
    cache = _DeviceCache(NS(driver_worker=NS(cache_engine=gpu), cache_config=NS(block_size=128)))
    blocks = torch.arange(count * 17, dtype=torch.uint8).reshape(count, 17)
    state = torch.arange(9, dtype=torch.uint8)
    calls = []
    original = cache._indices

    def indices(values: list[int]) -> object:
        calls.append(values)
        return original(values)

    monkeypatch.setattr(cache, "_indices", indices)
    assert cache.restore(slot, count * 128, blocks, state) is (mode == "ascending")
    assert calls == ([] if mode == "ascending" else [table])
    expected = torch.full_like(gpu.gpu_blocks, 254)
    expected[table[:count]] = blocks
    expected[table[count:]] = 0
    assert torch.equal(gpu.gpu_blocks, expected)
    assert torch.equal(gpu.gpu_states[2], state)
    assert torch.all(gpu.gpu_states[[0, 1, 3, 4]] == 252)
    gpu.gpu_states.zero_()
    gpu.gpu_blocks.zero_()
    assert torch.equal(state, torch.arange(9, dtype=torch.uint8))
    assert torch.equal(blocks, torch.arange(count * 17, dtype=torch.uint8).reshape(count, 17))
