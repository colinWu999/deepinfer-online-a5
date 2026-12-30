"""Exercise bridge ownership and actual loopback KV transfers without accelerator packages.

The tensor adapter models uint8 slot operations only. Actual C++ sequence transitions
are covered separately in test_native_pd_extension.py when the extension is built.
"""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import nullcontext
from types import SimpleNamespace as NS
from typing import Any

import numpy as np
import pytest

from serving.kv import KVStore
from serving.kv_transfer import KVClient, KVServer
from serving.native_pd import NativePD, _DeviceCache, _layout
from serving.wire import Job
from serving.worker import Native


class Matrix(np.ndarray):
    def is_contiguous(self) -> bool:
        return self.flags.c_contiguous

    @property
    def device(self) -> str:
        return "cpu"

    def index_fill_(self, axis: int, indices: list[int], value: int) -> None:
        assert axis == 0
        self[indices] = value

    def index_select(self, axis: int, indices: list[int]) -> Matrix:
        assert axis == 0
        return self[indices]

    def index_copy_(self, axis: int, indices: list[int], source: Matrix) -> None:
        assert axis == 0
        self[indices] = source

    def clone(self) -> Matrix:
        return self.copy()

    def zero_(self) -> None:
        self[:] = 0

    def copy_(self, source: Matrix) -> None:
        self[:] = source

    def to(self, device: str) -> Matrix:
        assert device == "cpu"
        return self


def as_tensors(blocks: list[bytes], state: bytes) -> tuple[Matrix, Matrix]:
    return np.stack([np.frombuffer(row, np.uint8) for row in blocks]).view(Matrix), np.frombuffer(state, np.uint8).view(Matrix)


class Scheduler:
    def __init__(self) -> None:
        self.waiting, self.running, self.freed = [], [], []
        self.capacity = True

    def try_allocate_seq(self, seq: NS) -> bool:
        n = (seq.get_prompt_len() + 3) // 4
        seq.block_table = [5, 3, 1, 2][:n]
        seq.state_id = 1
        return True

    def add_sequence(self, seq: NS) -> None:
        self.waiting.append(seq)

    def reserve_completion(self, seq: NS, first_token: int) -> bool:
        if not self.capacity:
            return False
        n = (seq.get_prompt_len() + 1 + 2 + 3) // 4
        seq.block_table = [2, 4, 6, 1][:n]
        seq.state_id = 2
        seq.num_cached_tokens = seq.get_prompt_len()
        seq.ids.append(first_token)
        seq.last_output_token = first_token
        return True

    def commit_completion(self, seq: NS) -> None:
        self.running.append(seq)

    def take_processed_prompts(self) -> list[NS]:
        result, self.running = self.running, []
        return result

    def free_seq(self, seq: NS) -> None:
        assert seq.block_table
        seq.state_id, seq.block_table = -1, []
        self.freed.append(seq.request_id)

    def reap_split_request(self, rid: str) -> None:
        for queue in (self.waiting, self.running):
            for seq in queue[:]:
                if seq.request_id == rid:
                    queue.remove(seq)
                    if seq.block_table:
                        self.free_seq(seq)


def request(user: str, rid: str, params: dict, ids: np.ndarray, *, multi_modal_data: dict | None, enqueue: bool) -> NS:
    assert not enqueue and ids.dtype == np.int32
    options = dict(
        temperature=1.0,
        top_k=-1,
        top_p=1.0,
        max_tokens=5,
        ignore_eos=False,
        first_n_token_no_eos=0,
        prompt_logprobs=False,
        top_logprobs=0,
        golden_token_ids=[],
        seq_seed=458,
        so_args=None,
    )
    options.update(params)
    tokens = ids.tolist()
    if multi_modal_data and "image_bytes" in multi_modal_data:
        multi_modal_data["segment_input"] = NS(meta={"image_spans": [(2, 3)]})
        tokens[2:3] = [102, 101, 101]
    n = len(tokens)
    seq = NS(
        request_id=rid,
        ids=tokens,
        data=NS(get_token_ids=lambda: tokens[:]),
        sampling_params=NS(**options),
        so_matcher=NS(is_aborted=lambda: False) if options["so_args"] else None,
        so_status=0,
        finished=False,
        get_prompt_len=lambda: n,
        get_len=lambda: len(tokens),
        num_cached_tokens=0,
        cached_hit_tokens=0,
        chunked_rest_len=0,
        block_table=[],
        state_id=-1,
    )
    seq.is_finished = lambda: seq.finished
    return seq


@pytest.fixture
def pair(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[NativePD, NativePD]]:
    (tmp_path / "config.json").write_bytes(b"{}")
    (tmp_path / "tokenizer.json").write_bytes(b"{}")

    def engine(role: str) -> NS:
        cache = NS(
            gpu_blocks=np.full((9, 7), 255, np.uint8).view(Matrix),
            gpu_states=np.full((4, 17), 255, np.uint8).view(Matrix),
            kvcache_layout=[(0, 0, 7)],
            gpu_cache=NS(cache_list=[]),
        )
        return NS(
            engine_type=NS(name=role),
            split_bridge=None,
            parallel_config=NS(context_parallel_size=1),
            scheduler_config=NS(chunked_prefill=True, max_num_batched_tokens=16),
            scheduler=Scheduler(),
            yoco_prefill_truncation_mode="off",
            eos_id=99,
            multi_modal_processor=NS(mm_config=NS(image_token_id=2), add=lambda *a, **k: None, abort=lambda *a: None),
            model_config=NS(
                model=tmp_path,
                tokenizer=tmp_path,
                load_format="auto",
                use_compressed_tokenizer=True,
                get_vocab_size=lambda: 100,
                max_model_len=32,
            ),
            cache_config=NS(block_size=4, bytes_per_block=7, bytes_of_state_per_seqs=17, lookahead_tokens=1),
            driver_worker=NS(nextn=2, cache_engine=cache),
            add_request=request,
            abort_request=lambda rid: None,
        )

    secret = b"bridge-unit-test-only"
    p = KVServer(KVStore("test", block_size=4, checkpoint_tokens=4), ("127.0.0.1", 0), secret).start()
    d = KVClient(KVStore("test", block_size=4, checkpoint_tokens=4), p.address, secret)
    monkeypatch.setattr(p.store, "as_tensors", as_tensors)
    monkeypatch.setattr(d.store, "as_tensors", as_tensors)
    try:
        with monkeypatch.context() as patch:
            envs = NS(DEEPINFER_ZERO_OVERHEAD_SCHEDULING=False, DEEPINFER_PREFILL_STORE_EXTRA_STATE=False)
            patch.setitem(sys.modules, "deepinfer", NS(envs=envs))
            patch.setitem(
                sys.modules, "torch", NS(tensor=lambda ids, **kw: ids, inference_mode=nullcontext, uint8=np.uint8, int64=np.int64)
            )
            pe = NativePD(engine("PROMPT"), server=p, model_id="test")
            ce = NativePD(engine("COMPLETION"), client=d, model_id="test")
        try:
            yield pe, ce
        finally:
            pe.close()
            ce.close()
    finally:
        d.close()
        p.close()


def finish(pe: NativePD, *, terminal: bool = False) -> None:
    scheduler = pe.engine.scheduler
    seq = scheduler.waiting.pop(0)
    if not seq.block_table:
        scheduler.try_allocate_seq(seq)
    seq.chunked_rest_len = 0
    pe.post_schedule(NS(scheduled_seqs=[seq], ignored_seqs=[]))
    # Simulate a completed forward before the post-process callback.
    table = seq.block_table
    pe.cache.blocks[table[0]] = np.arange(7)
    pe.cache.blocks[table[-1], :2] = [23, 34]
    pe.cache.states[seq.state_id] = np.arange(17)
    seq.last_output_token = 71
    seq.num_cached_tokens = seq.get_prompt_len()
    seq.ids.append(71)
    seq.so_status = 2 if seq.so_matcher else 0
    seq.finished = terminal
    seq.status = "FINISHED_LENGTH_CAPPED" if terminal else "RUNNING"
    scheduler.running.append(seq)
    pe.send_processed_prompts()


def test_loopback_rebases_noncontiguous_blocks_tail_and_grammar(pair: tuple) -> None:
    pe, ce = pair
    ids = list(range(7))
    params = {"so_args": {"schema_type": "regex", "schema": ".*"}, "seq_seed": 2**64 - 2}
    pe.prefill("a", ids, params)
    finish(pe)
    assert pe.engine.scheduler.freed == ["a"]
    # Immediately reuse all PE slots before the decoder begins to fetch.
    pe.cache.blocks[:] = 42
    pe.cache.states[:] = 42
    payload = pe.take("a")
    assert pe.take("a") is None
    assert ce.decode_budget("a", payload, 5) == 5
    with pytest.raises(ValueError):
        ce.decode_budget("a", payload, 1)
    future = ce.fetch_async("a", payload)
    rows = future.result(timeout=3)
    ce.engine.scheduler.capacity = False
    with pytest.raises(BufferError):
        ce.resume("a", payload, params, fetched=rows)
    ce.engine.scheduler.capacity = True
    seq = ce.resume("a", payload, params, fetched=rows)
    assert ce.client.stats()["transfers"] == 1
    assert seq.data.get_token_ids() == [*ids, 71]
    assert seq.so_status == 2 and seq.sampling_params.seq_seed == params["seq_seed"]
    np.testing.assert_array_equal(ce.cache.blocks[2], np.arange(7))
    np.testing.assert_array_equal(ce.cache.blocks[4], [23, 34, 0, 0, 0, 0, 0])
    assert not ce.cache.blocks[6].any() and (ce.cache.blocks[0] == 255).all()
    np.testing.assert_array_equal(ce.cache.states[2], np.arange(17))
    ce.abort("a")
    ce.abort("a")
    assert ce.engine.scheduler.freed == ["a"]


def test_chunk_checkpoint_works_after_cancellation(pair: tuple) -> None:
    pe, _ = pair
    ids = list(range(7))
    seq = pe.prefill("c", ids, {})
    assert seq.chunk_checkpoints == [4]
    pe.engine.scheduler.try_allocate_seq(seq)
    seq.chunked_rest_len = 3
    pe.post_schedule(NS(scheduled_seqs=[seq], ignored_seqs=[]))
    pe.cache.blocks[5] = 12
    pe.cache.states[1] = 22
    seq.num_cached_tokens = 4
    pe.send_processed_prompts()
    assert pe.take("c") is None
    pe.abort("c")
    pe.cache.blocks[:] = 255
    pe.cache.states[:] = 255
    other = pe.prefill("d", [*ids, 5], {})
    assert other.num_cached_tokens == other.cached_hit_tokens == 4
    assert (pe.cache.blocks[5] == 12).all() and (pe.cache.states[1] == 22).all()
    assert not pe.cache.blocks[3].any()
    finish(pe)
    pe.abort("d")
    assert pe.server.stats()["staged_count"] == 0
    assert pe.engine.scheduler.freed == ["c", "d"]


def test_image_expansion_and_no_checkpoint_inside_image(pair: tuple) -> None:
    pe, ce = pair
    seq = pe.prefill("i", list(range(6)), {}, {"image_bytes": [b"img"], "image_sizes": [(2, 2)]})
    assert seq.chunk_checkpoints == []
    finish(pe)
    restored = ce.resume("i", pe.take("i"), {})
    assert restored.data.get_token_ids() == [0, 1, 102, 101, 101, 3, 4, 5, 71]
    assert restored.multi_modal_data is None


def test_bad_image_inputs_never_reach_scheduler_or_cache(pair: tuple) -> None:
    pe, _ = pair
    with pytest.raises(ValueError, match="digest"):
        pe.prefill("no-image", [0, 1], {}, image_digest="orphan")
    with pytest.raises(ValueError, match="size"):
        pe.prefill("no-size", [0, 1, 2], {}, {"image_bytes": [b"img"]})
    with pytest.raises(ValueError, match="placeholder"):
        pe.prefill("extra", [0, 1, 2], {}, {"image_bytes": [b"1", b"2"], "image_sizes": [(2, 2), (3, 3)]})
    with pytest.raises(ValueError, match="placeholder"):
        pe.prefill("extra-placeholder", [0, 1, 2, 2], {}, {"image_bytes": [b"1"], "image_sizes": [(2, 2)]})
    assert not pe.engine.scheduler.waiting and not pe._pending


def test_authentication_and_sampling_identity(pair: tuple) -> None:
    pe, ce = pair
    pe.prefill("b", [1, 2, 3], {})
    finish(pe)
    payload = pe.take("b")
    with pytest.raises(ValueError):
        ce.fetch_async("b", payload[:-1] + b"!")
    with pytest.raises(ValueError, match="mismatch"):
        ce.fetch_async("another-request", payload)
    with pytest.raises(ValueError, match="Sampling"):
        ce.resume("b", payload, {"max_tokens": 4})
    assert not ce.engine.scheduler.running


def test_layout_ignores_pool_capacity_but_checks_ring_windows_and_offsets(pair: tuple) -> None:
    torch = pytest.importorskip("torch")
    pe, ce = pair

    def layout(bridge: NativePD, slots: int, ring: int, offset: int) -> str:
        # Real CacheEngine views start at a byte offset in a padded row. Pool
        # capacity can differ between PE and CE, e.g. for a larger decode batch.
        engine = bridge.engine
        cache = engine.driver_worker.cache_engine
        engine.model_config.max_num_seqs = slots
        engine.cache_config.bytes_per_block = engine.cache_config.bytes_of_state_per_seqs = 128
        cache.gpu_blocks = torch.zeros((slots * 3, 128), dtype=torch.uint8)
        cache.gpu_states = torch.zeros((slots + 2, 128), dtype=torch.uint8)[1:]
        cache.gpu_cache.cache_list = [
            NS(
                ica_cache=None,
                ca_cache=cache.gpu_blocks[:, :64].view(-1, 4, 1, 16),
                swa_cache=cache.gpu_states[:, :32].view(-1, 2, 1, 16),
                ica_state=None,
                ca_state=cache.gpu_states[:, offset : offset + ring * 16].view(torch.float32).view(-1, ring, 2, 2),
            )
        ]
        return _layout(engine, "test")

    expected = layout(pe, 8, 4, 32)
    assert expected == layout(ce, 64, 4, 32)
    assert expected != layout(ce, 64, 3, 32)
    assert expected != layout(ce, 64, 4, 64)


def test_periodic_only_preserves_boundary_without_tail_snapshot(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    pe, _ = pair
    pe.periodic_only = True
    first = [1, 2, 3, 4]
    pe.prefill("boundary", first, {"max_tokens": 1})
    finish(pe, terminal=True)
    assert not pe.take("boundary")
    seq = pe.prefill("tail", [*first, 7], {"max_tokens": 1})
    assert seq.cached_hit_tokens == len(first)
    monkeypatch.setattr(pe.cache, "snapshot", lambda *a: pytest.fail("Unique terminal tail was gathered"))
    finish(pe, terminal=True)
    assert not pe.take("tail") and pe.server.stats()["staged_count"] == 0
    assert pe.store.match([*first, 8]).hit_tokens == len(first)


def test_terminal_prompt_is_reusable_without_decode_or_ticket(pair: tuple) -> None:
    pe, _ = pair
    first = [1, 2, 3, 4]
    pe.prefill("a", first, {"max_tokens": 1})
    finish(pe, terminal=True)
    assert not pe.take("a") and pe.server.stats()["staged_count"] == 0
    for i in range(2):
        seq = pe.prefill(f"hit{i}", [*first, 7 + i], {"max_tokens": 1})
        assert seq.cached_hit_tokens == len(first)
    for i in range(2):
        pe.abort(f"hit{i}")
    pe.prefill("miss", [42, 9], {})
    assert pe.prefill("queued", [*first, 9], {}).cached_hit_tokens == 0


@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize("mutation", ["unchanged", "evicted", "rewritten", "during_gather"])
def test_host_prefix_only_skips_identical_restored_rows(
    pair: tuple, monkeypatch: pytest.MonkeyPatch, terminal: bool, mutation: str
) -> None:
    pe, ce = pair
    ids = list(range(12))
    head = [bytes(range(7)), b"1234567"]
    pe.store.save(ids[:8], head, b"s" * 17)
    seq = pe.prefill("hot", ids, {"max_tokens": 1 if terminal else 5})
    assert seq.cached_hit_tokens == 8

    def replace() -> None:
        pe.store.save(ids[:8], [b"changed", b"changed"], b"x" * 17)

    if mutation == "rewritten":
        replace()
    elif mutation == "evicted":
        # Force an actual LRU eviction while the restored device slots survive.
        monkeypatch.setattr(pe.store._host, "budget", 80)
        for i in range(40, 45):
            pe.store.save([i] * 4, [b"scratch"], b"z" * 17)
        assert pe.store.match(ids).hit_tokens == 0

    selected = []
    select = Matrix.index_select

    def gather(matrix: Matrix, axis: int, indices: list[int]) -> Matrix:
        selected.append(indices)
        if mutation == "during_gather":
            replace()  # The immutable sources have already been retained.
        return select(matrix, axis, indices)

    monkeypatch.setattr(Matrix, "index_select", gather)
    finish(pe, terminal=terminal)
    fallback = mutation in {"evicted", "rewritten"}
    assert selected == [[5, 3, 1] if fallback else [1]]
    assert pe.store.stats()["gather_saved_rows"] == (0 if fallback else 2)
    assert pe.store.stats()["gather_fallbacks"] == int(fallback)
    expected = [*head, bytes([23, 34]) + bytes(5)], bytes(range(17))
    if terminal:
        assert pe.take("hot") is None
        hit = pe.store.match([*ids, 11])
        assert hit.hit_tokens == 12 and (hit.blocks, hit.state) == expected
    else:
        # Consume the one-shot ticket after the active slots have been reused.
        pe.cache.blocks[:] = 255
        pe.cache.states[:] = 255
        assert ce.fetch_async("hot", pe.take("hot")).result(timeout=3) == expected


def test_cold_checkpoints_gather_only_new_physical_rows(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    pe, _ = pair
    ids = list(range(13))
    seq = pe.prefill("chunks", ids, {"max_tokens": 1})
    assert seq.chunk_checkpoints == [4, 8, 12]
    pe.engine.scheduler.try_allocate_seq(seq)
    selected = []
    select = Matrix.index_select

    def gather(matrix: Matrix, axis: int, indices: list[int]) -> Matrix:
        selected.append(indices)
        return select(matrix, axis, indices)

    monkeypatch.setattr(Matrix, "index_select", gather)
    for n, slot in ((4, 5), (8, 3), (12, 1)):
        seq.chunked_rest_len = len(ids) - n
        pe.post_schedule(NS(scheduled_seqs=[seq], ignored_seqs=[]))
        pe.cache.blocks[slot] = np.arange(7) if n == 4 else n
        pe.cache.states[1] = n
        seq.num_cached_tokens = n
        pe.send_processed_prompts()
    finish(pe, terminal=True)
    assert selected == [[5], [3], [1], [2]]
    assert pe.store.stats()["gathered_rows"] == 4
    assert pe.store.stats()["gather_saved_rows"] == 6
    hit = pe.store.match(ids)
    assert hit.hit_tokens == 12 and hit.state == bytes([12]) * 17
    assert hit.blocks == [bytes(range(7)), bytes([8]) * 7, bytes([12]) * 7]
    assert pe.server.stats()["staged_count"] == 0


def test_terminal_and_per_request_export_failure(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    pe, _ = pair
    pe.prefill("stop", [1, 2], {"max_tokens": 1})
    finish(pe, terminal=True)
    assert pe.take("stop") is None
    monkeypatch.setattr(pe.server, "_capacity", 1)
    monkeypatch.setattr(pe.cache, "snapshot", lambda *a: pytest.fail("Oversized export must not allocate a device snapshot"))
    pe.prefill("exception", [1, 2], {})
    finish(pe)
    with pytest.raises(BufferError):
        pe.take("exception")
    assert pe.engine.scheduler.freed == ["stop", "exception"]


def test_terminal_without_capacity_skips_device_snapshot(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    pe, _ = pair
    monkeypatch.setattr(pe.store._host, "state_budget", 0)
    monkeypatch.setattr(pe.cache, "snapshot", lambda *a: pytest.fail("No state capacity for this terminal snapshot"))
    pe.prefill("none", list(range(9)), {"max_tokens": 1})
    finish(pe, terminal=True)
    assert pe.take("none") is None
    assert pe.store.stats()["gathered_rows"] == 0


def test_long_host_hit_keeps_only_new_device_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    # Reproduce the actual 98 Ki-token block count with narrow rows in CI.
    gpu = NS(gpu_blocks=torch.randint(256, (785, 17), dtype=torch.uint8), gpu_states=torch.zeros((2, 9), dtype=torch.uint8))
    cache = _DeviceCache(NS(driver_worker=NS(cache_engine=gpu), cache_config=NS(block_size=128)))
    seq = NS(block_table=list(range(784, 0, -1)), state_id=1)
    store = KVStore("cpu", block_size=128, device="cpu")
    ids = np.arange(100352, dtype=np.int32)
    store.save(ids[:97280], *cache.snapshot(seq, 97280))
    hit = store.match(ids, defer=True)
    assert hit.hit_tokens == 97280
    cache.restore(seq, hit.hit_tokens, *store.as_tensors(hit.blocks, hit.state))
    gpu.gpu_blocks[seq.block_table[760:]] = 42
    gpu.gpu_states[1] = 11
    full, state = cache.snapshot(seq, len(ids))
    indices = cache._indices
    selected = []

    def capture(physical: list[int]):
        selected.extend(physical)
        return indices(physical)

    monkeypatch.setattr(cache, "_indices", capture)
    blocks, actual = cache.snapshot(seq, len(ids), store.gather_prefix(hit.host_rows, len(ids)))
    assert selected == seq.block_table[760:]
    assert b"".join(blocks) == full.numpy().tobytes()
    assert torch.equal(state, actual)
    assert store.stats()["gathered_rows"] == 24
    assert store.stats()["gather_saved_rows"] == 760


def test_import_failure_rolls_back_before_admission(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    pe, ce = pair
    pe.prefill("bad", [1, 2], {})
    finish(pe)
    monkeypatch.setattr(ce.store, "as_tensors", lambda blocks, state: as_tensors(blocks, state[:-1]))
    with pytest.raises(ValueError, match="full state size"):
        ce.resume("bad", pe.take("bad"), {})
    assert ce.engine.scheduler.freed == ["bad"]
    assert not ce.engine.scheduler.running


def test_cancelled_async_pull_cannot_be_admitted(pair: tuple) -> None:
    pe, ce = pair
    pe.prefill("gone", [1, 2, 3], {})
    finish(pe)
    payload = pe.take("gone")
    rows = ce.fetch_async("gone", payload).result(timeout=3)
    ce.abort("gone")
    with pytest.raises(ValueError, match="cancelled"):
        ce.resume("gone", payload, {}, fetched=rows)
    assert not ce.engine.scheduler.running


def test_running_pull_finishing_after_cancel_cannot_resume(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    pe, ce = pair
    pe.prefill("race", [1, 2, 3], {})
    finish(pe)
    payload = pe.take("race")
    # A running socket operation cannot be cancelled through Future.cancel().
    pull = Future()
    assert pull.set_running_or_notify_cancel()
    monkeypatch.setattr(ce.client, "fetch_async", lambda *args: pull)
    assert ce.fetch_async("race", payload) is pull
    ce.abort("race")
    assert not pull.cancelled()
    pull.set_result(([b"\x00" * 7], b"\x00" * 17))
    with pytest.raises(ValueError, match="cancelled"):
        ce.resume("race", payload, {}, fetched=pull.result())
    assert not ce._fetches and not ce._active and not ce.engine.scheduler.running


@pytest.mark.parametrize("scored", [False, True])
def test_worker_exposes_first_token_once_after_d_admission(pair: tuple, scored: bool) -> None:
    """Use the service's actual packet and rank adapters, without spawning any processes."""

    def rank(bridge: NativePD) -> Native:
        owner = Native.__new__(Native)
        owner.counters = Counter()
        owner.zos = owner.decode_zos = False
        owner.retiring = {}
        owner.pd, owner.engine = bridge, bridge.engine
        owner.client, owner.server = bridge.client, bridge.server
        owner.cfg = NS(max_model_len=32)
        owner.capacity = 8
        owner.seqs, owner.receiving, owner.reserved = {}, {}, {}
        owner.scored, owner.retry = set(), set()
        owner.engine._so_matcher_builder = None
        owner.engine.finished_payload = []
        owner.raw = NS(
            get_request_id=lambda event: "job",
            get_prompt_len=lambda event: 7,
            get_finished=lambda event: event[1],
            get_finish_reason=lambda event: "length",
            get_token_id=lambda event: event[0],
            get_draft_tok=lambda event: 0,
            get_accept_tok=lambda event: 0,
            get_token_logprobs=lambda event: -0.2,
            get_top_token_ids=lambda event: [],
            get_top_logprobs=lambda event: [],
            get_prompt_logprobs=lambda event: [-0.7] * 6,
        )
        return owner

    pe, ce = pair
    p, d = rank(pe), rank(ce)
    job = Job("job", list(range(7)), {"max_tokens": 3})
    if scored:
        pe.prefill("prime", list(range(4)), {"max_tokens": 1})
        finish(pe, terminal=True)
        job.params.update(logprobs=True, prompt_logprobs=True)
    assert p.accept(job)
    assert p.seqs["job"].cached_hit_tokens == 0
    finish(pe)
    [transfer] = p._outputs([(71, False)])
    assert not transfer.tokens and transfer.handoff
    assert transfer.scores == ([(-0.2, [], [])] if scored else [])
    assert transfer.prompt_scores == ([-0.7] * 6 if scored else [])
    assert not p.reserved
    job.handoff = transfer.handoff
    assert d.accept(job)
    d.receiving["job"][1].result(timeout=3)
    [first] = d._restore()
    assert first.tokens == [71] and not first.terminal
    assert not d.seqs["job"].sampling_params.prompt_logprobs
    assert not list(d._restore())
    [last] = d._outputs([(72, False), (73, True)])
    assert first.tokens + last.tokens == [71, 72, 73]
    assert len(last.scores) == (2 if scored else 0) and not last.prompt_scores
    assert last.finish == "length" and not d.reserved


def test_decode_zos_ceiling_and_close_order(pair: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    pe, ce = pair
    pe.prefill("overlap", [1, 2, 3, 4, 5, 6, 7], {"max_tokens": 3})
    finish(pe)
    handoff = pe.take("overlap")
    assert ce.decode_budget("overlap", handoff, 3) == 4
    ce.close()
    calls = []
    with monkeypatch.context() as patch:
        envs = NS(DEEPINFER_ZERO_OVERHEAD_SCHEDULING=True, DEEPINFER_PREFILL_STORE_EXTRA_STATE=False)
        patch.setitem(sys.modules, "deepinfer", NS(envs=envs))
        patch.setitem(sys.modules, "torch", pe.cache.torch)
        engine = ce.engine
        engine.flush_inflight_reqs = lambda: calls.append("flush")
        engine.deferred_release = NS(release=lambda: calls.append("release"))
        engine.abort_request = lambda rid: calls.append("abort " + rid)
        bridge = NativePD(engine, client=ce.client, model_id="test")
    assert bridge.layout == pe.layout and bridge.decode_zos
    # ceil((7 prompt + 3 output + 2 draft + 3 in flight) / 4) plus a spare.
    assert bridge.decode_budget("overlap", handoff, 3) == 5
    seq = bridge.resume("overlap", handoff, {"max_tokens": 3})
    assert seq.ids == [1, 2, 3, 4, 5, 6, 7, 71] and seq.num_cached_tokens == 7
    bridge.close()
    bridge.close()
    assert calls == ["flush", "release", "abort overlap"] and seq.state_id == -1


def test_torch_slot_round_trip_with_real_cache_and_transfer() -> None:
    """Exercise the actual tensor operations on CPU including inference-mode storage."""
    torch = pytest.importorskip("torch")
    with torch.inference_mode():
        gpu = NS(gpu_blocks=torch.full((8, 17), 255, dtype=torch.uint8), gpu_states=torch.full((3, 9), 255, dtype=torch.uint8))
    cache = _DeviceCache(NS(driver_worker=NS(cache_engine=gpu), cache_config=NS(block_size=4)))
    src = NS(block_table=[2, 6], state_id=1, get_prompt_len=lambda: 5)
    dst = NS(block_table=[5, 1, 7], state_id=2, get_prompt_len=lambda: 5)
    cache.clear(src)
    with torch.inference_mode():
        gpu.gpu_blocks[2] = 12
        gpu.gpu_blocks[6, 0] = 44
        gpu.gpu_states[1] = torch.arange(9)
    blocks, state = cache.snapshot(src, 5)
    cache.clear(src)
    secret = b"pd-slot-test-only"
    server = KVServer(KVStore("cpu", block_size=4, device="cpu"), ("127.0.0.1", 0), secret).start()
    client = KVClient(KVStore("cpu", block_size=4, device="cpu"), server.address, secret)
    try:
        ids = [1, 2, 3, 4, 5]
        ticket = server.stage(ids, blocks, state, reused_tokens=0)
        cache.restore(dst, 5, *client.store.as_tensors(*client.fetch(ticket, ids)))
        assert gpu.gpu_blocks[5].tolist() == [12] * 17
        assert gpu.gpu_blocks[1].tolist() == [44] + [0] * 16
        assert gpu.gpu_blocks[7].tolist() == [0] * 17
        assert gpu.gpu_states[2].tolist() == list(range(9))
        assert gpu.gpu_blocks[0].tolist() == [255] * 17
    finally:
        client.close()
        server.close()


def test_native_callbacks_use_direct_tensor_path_and_restore_checkpoint(pair: tuple) -> None:
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo unavailable")
    from serving.tests.test_kv_direct import pair as direct_pair

    pe, ce = pair
    with direct_pair() as (server, client):
        pe.server, pe.store = server, server.store
        ce.client, ce.store = client, client.store
        for bridge in (pe, ce):
            bridge.cache.torch = torch
            bridge.cache.blocks = torch.full((9, 7), 255, dtype=torch.uint8)
            bridge.cache.states = torch.full((4, 17), 255, dtype=torch.uint8)
        for length in (8, 9):
            rid = str(length)
            seq = pe.prefill(rid, list(range(length)), {})
            scheduler = pe.engine.scheduler
            assert scheduler.waiting.pop() is seq
            if length == 8:
                scheduler.try_allocate_seq(seq)
            else:
                assert seq.cached_hit_tokens == 8
                assert pe.cache.blocks[seq.block_table[0]].tolist() == [10] * 7
            pe.post_schedule(NS(scheduled_seqs=[seq], ignored_seqs=[]))
            for i, index in enumerate(seq.block_table):
                if i * 4 >= seq.cached_hit_tokens:
                    pe.cache.blocks[index] = 10 + i
            pe.cache.states[seq.state_id] = length
            seq.last_output_token = 11
            seq.num_cached_tokens = length
            seq.ids.append(11)
            scheduler.running.append(seq)
            pe.send_processed_prompts()
            pe.cache.blocks.zero_()
            pe.cache.states.zero_()
            handoff = pe.take(rid)
            resumed = ce.resume(rid, handoff, {})
            assert ce.cache.blocks[resumed.block_table[0]].tolist() == [10] * 7
            assert ce.cache.blocks[resumed.block_table[1]].tolist() == [11] * 7
            assert ce.cache.states[resumed.state_id].tolist() == [length] * 17
            if length == 9:
                assert ce.cache.blocks[resumed.block_table[2]].tolist() == [12] * 7
            ce.abort(rid)
        assert client.stats()["direct_bytes"] == server.stats()["direct_bytes"] == (2 * 7 + 17) + (7 + 17)
        assert client.stats()["wire_device_hit_bytes"] == 14
        assert not client.stats()["tcp_bytes"]


def test_decode_zos_reserves_extra_overlap_and_flushes_before_close(pair: tuple) -> None:
    pe, ce = pair
    pe.prefill("zos", list(range(7)), {})
    finish(pe)
    handoff = pe.take("zos")
    assert ce.decode_budget("zos", handoff, 5) == 5
    ce.decode_zos = True
    assert ce.decode_budget("zos", handoff, 5) == 6
    calls = []
    ce.engine.flush_inflight_reqs = lambda: calls.append("flush")
    ce.engine.deferred_release = NS(release=lambda: calls.append("release"))
    ce.close()
    ce.close()
    assert calls == ["flush", "release"]
