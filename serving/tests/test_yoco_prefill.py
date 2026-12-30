"""Safety of rank-local compact YoCo replay. No real accelerator is needed."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import nullcontext
from types import SimpleNamespace as NS

import numpy as np
import pytest

from serving.errors import ServiceError
from serving.kv import KVStore
from serving.native_pd import NativePD, _layout
from serving.tests.test_native_pd import Matrix, as_tensors, finish
from serving.tests.test_native_pd import pair as pair

BOUNDARY = 98304


@pytest.fixture
def compact(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> Iterator[NativePD]:
    old, _ = pair
    old.close()
    engine = old.engine
    engine.yoco_prefill_truncation_mode = "compact"
    engine.yoco_truncate_len = 140
    engine.model_config.max_model_len = 110000
    engine.scheduler_config.max_num_batched_tokens = 32768
    engine.cache_config.block_size = 128
    engine.driver_worker.cache_engine.gpu_blocks = np.full((800, 7), 255, np.uint8).view(Matrix)

    def allocate(seq: NS) -> bool:
        seq.block_table = list(range((seq.get_prompt_len() + 127) // 128, 0, -1))
        seq.state_id = 1
        return True

    engine.scheduler.try_allocate_seq = allocate
    store = KVStore("isolated-compact", block_size=128, checkpoint_tokens=BOUNDARY)
    monkeypatch.setattr(store, "as_tensors", as_tensors)
    server = NS(store=store)
    monkeypatch.setitem(
        sys.modules, "deepinfer", NS(envs=NS(DEEPINFER_ZERO_OVERHEAD_SCHEDULING=False, DEEPINFER_PREFILL_STORE_EXTRA_STATE=False))
    )
    monkeypatch.setitem(sys.modules, "torch", NS(tensor=lambda ids, **kw: ids, inference_mode=nullcontext, uint8=np.uint8, int64=np.int64))
    monkeypatch.setenv("DEEPINFER_KV_PERIODIC_ONLY", "1")
    pe = NativePD(engine, server=server, model_id="test", prefill_only_yoco=True)
    try:
        yield pe
    finally:
        pe.close()


def test_compact_checkpoint_replays_whole_new_rectangle(compact: NativePD) -> None:
    pe = compact
    prefix = np.arange(BOUNDARY, dtype=np.int32) % 97
    params = {"max_tokens": 1}
    seq = pe.prefill("a", np.append(prefix, [41] * 2048), params)
    assert seq.chunk_checkpoints == [BOUNDARY]
    pe.engine.scheduler.try_allocate_seq(seq)
    seq.chunked_rest_len = 2048
    pe.post_schedule(NS(scheduled_seqs=[seq], ignored_seqs=[]))
    pe.cache.blocks[seq.block_table[:768]] = 23
    # Model a full producer/compressor state with an unwritten consumer ring.
    pe.cache.states[seq.state_id, :12] = 31
    seq.num_cached_tokens = BOUNDARY
    pe.send_processed_prompts()
    pe.abort("a")
    pe.cache.blocks[:] = 255
    pe.cache.states[:] = 255

    short = pe.prefill("short", np.append(prefix, [51] * 139), params)
    assert not short.num_cached_tokens and not short.block_table
    pe.abort("short")
    exact = pe.prefill("exact", np.append(prefix, [52] * 140), params)
    assert exact.cached_hit_tokens == exact.num_cached_tokens == BOUNDARY
    assert exact.get_prompt_len() - exact.cached_hit_tokens == 140
    assert (pe.cache.blocks[exact.block_table[:768]] == 23).all()
    assert not pe.cache.blocks[exact.block_table[768:]].any()
    assert (pe.cache.states[exact.state_id, :12] == 31).all() and not pe.cache.states[exact.state_id, 12:].any()
    finish(pe, terminal=True)
    assert pe.take("exact") is None
    prefix[-1] += 1
    changed = pe.prefill("changed", np.append(prefix, [52] * 140), params)
    assert not changed.num_cached_tokens
    assert pe.store.stats()["hit_tokens"] == BOUNDARY


def test_compact_is_one_token_only_and_never_scores_clipped_rows(compact: NativePD) -> None:
    for params in ({"max_tokens": 2}, {"max_tokens": 1, "prompt_logprobs": True}, NS(max_tokens=1, prompt_logprobs=True), {}):
        with pytest.raises(ServiceError, match="max_tokens=1") as exc:
            compact.prefill("bad", [1, 2], params)
        assert exc.value.status_code == 400
    assert not compact.engine.scheduler.waiting
    assert compact.layout != _layout(compact.engine, "test")
    compact.prefill("unexpected", [1, 2], {"max_tokens": 1})
    finish(compact, terminal=False)
    with pytest.raises(RuntimeError, match="cannot publish"):
        compact.take("unexpected")
    assert compact.engine.scheduler.freed == ["unexpected"]


def test_compact_cannot_be_silently_enabled_for_split(compact: NativePD) -> None:
    compact.close()
    with pytest.raises(ValueError, match="YoCo off"):
        NativePD(compact.engine, server=compact.server, model_id="test")
    compact.engine.yoco_truncate_len = 139
    with pytest.raises(ValueError, match="140 retained"):
        NativePD(compact.engine, server=compact.server, model_id="test", prefill_only_yoco=True)
    compact.engine.yoco_truncate_len = 140
    compact.engine.engine_type.name = "COMPLETION"
    with pytest.raises(ValueError, match="PROMPT"):
        NativePD(compact.engine, client=NS(), model_id="test", prefill_only_yoco=True)


def test_replay_limit_finds_earlier_state_and_caps_shared_lookup() -> None:
    store = KVStore("bounded", block_size=128, checkpoint_tokens=128)
    ids = np.arange(400, dtype=np.int32)
    store.save(ids[:128], [b"A"], b"1")
    store.save(ids[:256], [b"A", b"B"], b"2")
    assert store.match(ids[:395]).hit_tokens == 256
    assert store.match(ids[:395], replay_tokens=140).hit_tokens == 128
    assert store.match(ids[:396], replay_tokens=140).hit_tokens == 256
    assert store.match(ids[:140], replay_tokens=140).hit_tokens == 0
    assert store.match(ids[:1], replay_tokens=140).hit_tokens == 0
    with pytest.raises(ValueError):
        store.match(ids, replay_tokens=0)
    observed = []
    cold = KVStore("bounded", block_size=128)
    cold.shared = NS(restore=lambda keys, n, layout: observed.append(len(keys)), limit=1024)
    cold.match(ids[:395], replay_tokens=140)
    assert observed == [1]
