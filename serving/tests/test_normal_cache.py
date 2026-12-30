"""CPU tests of the real NORMAL prefix store, tensor indexing and callback order."""

from __future__ import annotations

import sys
from functools import partial
from types import SimpleNamespace as NS

import numpy as np
import pytest

from serving.config import Config
from serving.normal_cache import NormalCache
from serving.tests.test_native_pd import Scheduler, request
from serving.wire import Job
from serving.worker import Native

torch = pytest.importorskip("torch")


class Slots(Scheduler):
    free = 2047

    def get_num_free_gpu_blocks(self) -> int:
        return self.free

    def try_allocate_seq(self, seq: NS) -> bool:
        if self.capacity:
            seq.block_table = list(range((seq.get_prompt_len() + 127) // 128, 0, -1))
            seq.state_id = 2
        return self.capacity


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> NS:
    monkeypatch.setenv("DEEPINFER_KV_HOT_PREFIX_MB", "1")
    envs = NS(DEEPINFER_ZERO_OVERHEAD_SCHEDULING=False, DEEPINFER_PREFILL_STORE_EXTRA_STATE=False)
    monkeypatch.setitem(sys.modules, "deepinfer", NS(envs=envs))
    slots = NS(gpu_blocks=torch.full((2048, 5), 255, dtype=torch.uint8), gpu_states=torch.full((4, 17), 255, dtype=torch.uint8))
    return NS(
        engine_type=NS(name="NORMAL"),
        split_bridge=None,
        scheduler=Slots(),
        state_manager=NS(get_num_free_blocks=lambda: 4),
        parallel_config=NS(context_parallel_size=1),
        scheduler_config=NS(chunked_prefill=True),
        yoco_prefill_truncation_mode="off",
        cache_config=NS(block_size=128, num_gpu_blocks=2048, bytes_per_block=5, bytes_of_state_per_seqs=17, lookahead_tokens=1),
        driver_worker=NS(nextn=5, cache_engine=slots),
        add_request=partial(request, multi_modal_data=None),
        abort_request=lambda rid: None,
        _so_matcher_builder=None,
        finished_payload=[],
    )


def submit_step(cache: NormalCache, seq: NS, end: int, *, terminal: bool = False) -> None:
    sched = cache.engine.scheduler
    if seq in sched.waiting:
        sched.waiting.remove(seq)
    if not seq.block_table:
        assert sched.try_allocate_seq(seq)
    seq.chunked_rest_len = seq.get_prompt_len() - end
    cache.post_schedule(NS(prompt_run=True, scheduled_seqs=[seq]))
    if not seq.num_cached_tokens:
        assert not cache.cache.blocks[seq.block_table].any()
        assert not cache.cache.states[seq.state_id].any()
    for i, block in enumerate(seq.block_table[seq.num_cached_tokens // 128 : end // 128]):
        cache.cache.blocks[block].fill_(i % 239)
    cache.cache.states[seq.state_id].fill_(end // 128 % 239)
    seq.num_cached_tokens = end
    if not seq.chunked_rest_len:
        seq.ids.append(73)
        if terminal:
            seq.finished = True
            seq.status = "FINISHED_LENGTH_CAPPED"
    cache.after_step()


@pytest.mark.parametrize("device", [False, True])
def test_long_prefix_and_exact_state_across_slot_reuse(engine: NS, device: bool) -> None:
    step = 98304
    cfg = Config(backend="fixture", checkpoint_tokens=step, kv_device_mb=int(device), kv_host_mb=int(not device))
    cache = NormalCache(engine, cfg)
    ids = np.arange(step + 1, dtype=np.int32)
    cold = cache.add("cold", ids, {})
    assert cold.chunk_checkpoints == [step]
    submit_step(cache, cold, step)
    assert cache.stats()["snapshots"] == 1 and not cache._pending
    assert cache.cache.blocks[0].eq(255).all() and cache.cache.states[0].eq(255).all()
    # A later forward overwrites all active rows, including recurrent state.
    for i in range(2):
        cache.cache.blocks.fill_(99)
        cache.cache.states.fill_(99)
        ids[-1] += 1
        hot = cache.add(f"hot{i}", ids, {})
        assert hot.ids == ids.tolist() and hot.num_cached_tokens == hot.cached_hit_tokens == step
        assert cache.cache.blocks[hot.block_table[767]].eq(767 % 239).all()
        assert cache.cache.states[hot.state_id].eq(768 % 239).all()
        assert not cache.cache.blocks[hot.block_table[-1]].any()
        assert cache.stats()["hit_tokens"] == i * step
        submit_step(cache, hot, step + 1, terminal=True)
        cache.post_schedule(NS(prompt_run=False, scheduled_seqs=[hot]))
        cache.after_step()
    assert cache.stats()["hit_tokens"] == 2 * step and cache.stats()["restores"] == 2
    if device:
        assert cache.stats()["hot_prefix_hits"] == 1
    ids[step - 1] += 1
    assert not cache.add("changed", ids, {}).num_cached_tokens
    cache.close()
    assert not cache._pending and engine.split_bridge is None


def test_aligned_terminal_leaves_a_real_token_for_sampling(engine: NS) -> None:
    cache = NormalCache(engine, Config(backend="fixture", checkpoint_tokens=256))
    ids = np.arange(513, dtype=np.int32)
    first = cache.add("cold", ids[:-1], {})
    assert first.chunk_checkpoints == [256]
    submit_step(cache, first, 256)
    submit_step(cache, first, 512, terminal=True)
    assert cache.stats()["snapshots"] == 2 and cache.stats()["gather_saved_rows"] == 2
    assert cache.add("exact", ids[:-1], {}).num_cached_tokens == 256
    assert cache.add("extension", ids, {}).num_cached_tokens == 512
    assert not engine.scheduler.freed  # NORMAL releases on a later scheduler step.


@pytest.mark.parametrize("reason", ["older", "watermark", "slots"])
def test_admission_fallback_is_not_billed_as_hit(engine: NS, reason: str) -> None:
    cache = NormalCache(engine, Config(backend="fixture", checkpoint_tokens=256))
    ids = np.arange(257, dtype=np.int32)
    submit_step(cache, cache.add("cold", ids, {}), 256)
    if reason == "older":
        engine.scheduler.waiting.append(NS(state_id=-1, block_table=[]))
    elif reason == "slots":
        engine.scheduler.capacity = False
    else:
        engine.scheduler.free = 20
    seq = cache.add("second", ids, {})
    assert seq.num_cached_tokens == seq.cached_hit_tokens == 0 and not seq.block_table
    assert cache.stats()["candidate_tokens"] == 256 and not cache.stats()["hit_tokens"]


def test_restore_fails_before_enqueue_and_returns_slots(engine: NS, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = NormalCache(engine, Config(backend="fixture", checkpoint_tokens=256))
    ids = np.arange(257, dtype=np.int32)
    submit_step(cache, cache.add("cold", ids, {}), 256)
    monkeypatch.setattr(cache.store, "restore_prefix", lambda hit: (torch.empty(0), torch.empty(0)))
    with pytest.raises(ValueError, match="Unexpected imported"):
        cache.add("bad", ids, {})
    assert not engine.scheduler.waiting and engine.scheduler.freed == ["bad"]
    assert not cache.stats()["hit_tokens"]


def test_normal_worker_runs_cache_after_step_and_cancels(engine: NS) -> None:
    owner = Native.__new__(Native)
    owner.cfg = Config(backend="fixture", checkpoint_tokens=256)
    owner.engine = engine
    owner.server = owner.client = owner.pd = None
    owner.zos = owner.decode_zos = owner.inflight = False
    owner.capacity = 1000
    owner.normal_cache = cache = NormalCache(engine, owner.cfg)
    owner.seqs, owner.reserved, owner.receiving, owner.retiring = {}, {}, {}, {}
    owner.retry, owner.scored = set(), set()
    ids = list(range(257))
    assert owner.accept(Job("new", ids, {"max_tokens": 5}))
    seq = owner.seqs["new"]

    def step() -> np.ndarray:
        engine.scheduler.waiting.clear()
        engine.scheduler.try_allocate_seq(seq)
        seq.chunked_rest_len = 1
        engine.split_bridge.post_schedule(NS(prompt_run=True, scheduled_seqs=[seq]))
        seq.num_cached_tokens = 256
        return np.empty(0, dtype=np.uint64)

    engine.has_unfinished_requests, engine.step = lambda: True, step
    assert owner.tick(set()) == (True, [])
    assert cache.stats()["snapshots"] == 1
    engine.state_manager.get_num_free_blocks = lambda: 0
    assert not owner.accept(Job("retry", ids, {"max_tokens": 2}))
    assert cache.stats()["requests"] == 1
    assert "retry" not in owner.seqs and "retry" not in owner.reserved
    engine.state_manager.get_num_free_blocks = lambda: 3
    assert owner.accept(Job("retry", ids, {"max_tokens": 2}))
    assert owner.seqs["retry"].num_cached_tokens == 256
    owner.cancel("retry")
    assert "retry" not in cache._pending and not cache.stats()["hit_tokens"]
    assert owner.accept(Job("interrupted", list(range(256)), {"max_tokens": 1}))
    assert "interrupted" in cache._pending
    owner.cancel("interrupted")
    assert not cache._pending
    # Scoring and grammar requests stay on the ordinary engine path.
    engine.add_request = lambda **kw: NS()
    assert owner.accept(Job("scores", ids, {"max_tokens": 2, "prompt_logprobs": True}))
    assert owner.accept(Job("grammar", ids, {"max_tokens": 2, "so_args": {}}))
    assert cache.stats()["requests"] == 3


def test_reject_unsafe_configurations(engine: NS) -> None:
    cfg = Config(backend="fixture", checkpoint_tokens=256)
    engine.parallel_config.context_parallel_size = 2
    with pytest.raises(ValueError, match="CP=1"):
        NormalCache(engine, cfg)
    engine.parallel_config.context_parallel_size = 1
    sys.modules["deepinfer"].envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING = True
    with pytest.raises(ValueError, match="ZERO_OVERHEAD"):
        NormalCache(engine, cfg)
