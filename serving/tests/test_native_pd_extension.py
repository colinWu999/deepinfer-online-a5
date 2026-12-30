"""Native scheduler tests requiring a rebuilt extension, no checkpoint or device forward."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
package = Path(__file__).resolve().parents[2] / "deepinfer"
if not any(package.glob("_so/*/_C*.so")) and not any(package.glob("_C*.so")):
    pytest.skip("Build DeepInfer in place to exercise the split scheduler", allow_module_level=True)

import torch.distributed as dist

from deepinfer._C.engine import (
    PD_SCHEDULER_ABI,
    BlockManager,
    RequestOutput,
    RequestOutputPool,
    Scheduler,
    Sequence,
    SequenceMetadataPool,
    build_request_outputs,
    process_MTPInfo,
)
from deepinfer.sampling_params import SamplingParams

assert PD_SCHEDULER_ABI == 3, "Rebuild the P/D scheduler from this checkout"


@pytest.fixture
def group(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    monkeypatch.setenv("DEEPINFER_USE_NEXTN_DECODE", "2")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        yield dist.distributed_c10d._get_default_group()
    finally:
        dist.destroy_process_group()


def scheduler(group: Any, role: int, n: int = 16) -> tuple[Scheduler, BlockManager]:
    cfg = SimpleNamespace(
        max_model_len=128,
        runtime_max_model_len=144,
        max_num_batched_tokens=16,
        max_num_seqs=2,
        stop_preempted_request=True,
        chunked_prefill=True,
        engine_type=role,
        prefill_attempt_interval=1,
        prefill_any_attempt_interval=1,
        mtp_dp_sync_algorithm="disable",
    )
    states = BlockManager(3)
    return Scheduler(16, BlockManager(n), states, 2, group, cfg, 0, 1, 1024, None, list(reversed(range(128))), 1, 128, False), states


def sequence(n: int) -> Sequence:
    params = SamplingParams(max_tokens=3, seq_seed=11)
    ids = np.arange(n, dtype=np.int32)
    return Sequence(1, ids, 127 - ids, None, 16, "x", "u", params, 0.0, [])


def finish(sched: Scheduler, out: Any, token: int) -> None:
    proposals = torch.empty((1, 0), dtype=torch.int32) if out.prompt_run else torch.tensor([[50, 51]], dtype=torch.int32)
    process_MTPInfo(out, True, proposals, None)
    accepted = torch.full((0 if out.prompt_run else 3,), -1, dtype=torch.int32)
    sched.process_outputs(out, accepted, torch.tensor([token], dtype=torch.int32), None)


@pytest.mark.parametrize("length", [1, 14, 16, 17, 32, 35])
def test_prefill_to_decode_across_boundaries(group: Any, length: int) -> None:
    pe, p_states = scheduler(group, 1)
    ce, d_states = scheduler(group, 2)
    pool = SequenceMetadataPool()
    src = sequence(length)
    pe.add_sequence(src)
    for pos in range(0, length, 16):
        metadata, out = pe.schedule(pool)
        assert out.prompt_run and len(metadata) == 1
        with pytest.raises(RuntimeError, match="Drain prompts"):
            pe.take_processed_prompts()
        finish(pe, out, 31)
        pool.release(metadata)
        ready = pe.take_processed_prompts()
        assert ready == ([src] if pos + 16 >= length else [])
    assert not pe.has_unfinished_seqs()
    assert src.num_cached_tokens == length and len(src.block_table) == (length + 15) // 16
    assert src.last_output_token == 31
    pe.free_seq(src)
    assert src.state_id == -1 and pe.get_num_free_gpu_blocks() == 15 and p_states.get_num_free_blocks() == 2

    dst = sequence(length)
    assert ce.reserve_completion(dst, 31)
    assert not ce.has_unfinished_seqs()
    assert len(dst.block_table) == (length + 3 + 15) // 16
    assert dst.get_len() == length + 1 and dst.get_prompt_len() == length
    assert dst.data.get_last_token_id() == 31 and dst.compressed_data.get_last_token_id() == 96
    ce.commit_completion(dst)
    with pytest.raises(RuntimeError, match="already committed"):
        ce.commit_completion(dst)
    for j, token in enumerate((32, 33)):
        metadata, out = ce.schedule(pool)
        assert not out.prompt_run
        assert metadata[0].seqlen_q == 3 and metadata[0].seqlen_k == length + 3 + j
        assert metadata[0].last_next_n_token == ([127, 127] if j == 0 else [50, 51])
        finish(ce, out, token)
        pool.release(metadata)
        assert dst.is_finished() == (j == 1)
    assert dst.data.get_token_ids()[length:] == [31, 32, 33]
    assert dst.num_cached_tokens == length + 2
    _, drained = ce.schedule(pool)
    assert drained.finished_seqs == [dst]
    ce.free_seq(dst)
    assert not ce.has_unfinished_seqs()
    assert ce.get_num_free_gpu_blocks() == 15 and d_states.get_num_free_blocks() == 2


def test_decode_stops_inside_accepted_mtp_drafts(group: Any) -> None:
    """One score and token must survive when two proposals pass but only one token fits."""
    ce, states = scheduler(group, 2)
    seq = sequence(15)
    assert ce.reserve_completion(seq, 31)
    ce.commit_completion(seq)
    pool, outputs = SequenceMetadataPool(), RequestOutputPool()
    metadata, out = ce.schedule(pool)
    finish(ce, out, 32)
    pool.release(metadata)
    metadata, out = ce.schedule(pool)
    assert metadata[0].last_next_n_token == [50, 51]
    accepted = torch.tensor([50, 51, -1], dtype=torch.int32)
    sampled = torch.tensor([60], dtype=torch.int32)
    process_MTPInfo(out, True, torch.tensor([[71, 72]], dtype=torch.int32), None)
    _, pushed = ce.process_outputs(out, accepted, sampled, None)
    assert pushed.tolist() == [1]
    raw = build_request_outputs(
        out,
        16,
        sampled,
        torch.tensor([-0.7]),
        None,
        None,
        None,
        accepted,
        torch.tensor([-0.2, -0.4, -0.8]),
        None,
        None,
        None,
        None,
        pushed,
        None,
        outputs,
        first_token_positions_=torch.tensor([0], dtype=torch.int32),
    )
    try:
        assert raw.size == 1
        assert RequestOutput.get_token_id(raw[0]) == 50
        assert RequestOutput.get_token_logprobs(raw[0]) == pytest.approx(-0.2)
        assert RequestOutput.get_finish_reason(raw[0]) == "length"
        assert RequestOutput.get_num_output_tokens(raw[0]) == 3
        assert seq.data.get_token_ids()[15:] == [31, 32, 50]
        assert seq.num_cached_tokens == 17
    finally:
        outputs.release(raw)
        pool.release(metadata)
    _, drained = ce.schedule(pool)
    assert drained.finished_seqs == [seq]
    ce.free_seq(seq)
    assert not ce.has_unfinished_seqs() and states.get_num_free_blocks() == 2


def test_cancel_all_split_queues_and_failed_reservation(group: Any) -> None:
    pe, p_states = scheduler(group, 1)
    ce, d_states = scheduler(group, 2)
    pool = SequenceMetadataPool()
    src = sequence(18)
    pe.add_sequence(src)
    metadata, out = pe.schedule(pool)
    finish(pe, out, 44)
    pool.release(metadata)
    assert not pe.take_processed_prompts()
    assert pe.abort_sequence(["x"]) == [src]
    pe.reap_split_request("x")
    assert not pe.waiting and p_states.get_num_free_blocks() == 2 and pe.get_num_free_gpu_blocks() == 15
    for admitted in (False, True):
        dst = sequence(14)
        assert ce.reserve_completion(dst, 31)
        ce.commit_completion(dst)
        if admitted:
            metadata, out = ce.schedule(pool)
            finish(ce, out, 32)
            pool.release(metadata)
        assert ce.abort_sequence(["x"]) == [dst]
        ce.reap_split_request("x")
        ce.reap_split_request("x")
        assert not ce.has_unfinished_seqs()
        assert ce.get_num_free_gpu_blocks() == 15 and d_states.get_num_free_blocks() == 2
    tiny, states = scheduler(group, 2, n=3)
    seq = sequence(16)
    assert not tiny.reserve_completion(seq, 31)
    assert not seq.block_table and seq.num_cached_tokens == 0 and seq.get_len() == 16
    assert states.get_num_free_blocks() == 2
    for token in (-1, 128, 2):
        with pytest.raises(RuntimeError):
            tiny.reserve_completion(seq, token)


@pytest.mark.parametrize("cancel", [False, True])
def test_decode_zos_overlapping_reservations_and_retirement(group: Any, cancel: bool) -> None:
    """Run the CE schedule N+1 → post N order, without a forward or device allocation."""
    ce, states = scheduler(group, 2)
    pool = SequenceMetadataPool()
    for _ in range(6):  # Reuse the same ID and all slots only after finalization.
        seq = sequence(13)
        assert ce.reserve_completion(seq, 31)
        ce.commit_completion(seq)
        m1, first = ce.schedule(pool)
        assert len(seq.block_table) == 1 and m1[0].seqlen_k == 16
        m2, second = ce.schedule(pool)
        assert len(seq.block_table) == 2 and m2[0].seqlen_k == 19
        finish(ce, first, 32)
        pool.release(m1)
        assert seq.num_cached_tokens == 14
        if cancel:
            assert ce.abort_sequence(["x"]) == [seq]
            tail, metadata = second, m2
        else:
            metadata, tail = ce.schedule(pool)
            assert metadata[0].seqlen_k == 20
            finish(ce, second, 33)
            pool.release(m2)
        assert seq.is_finished()
        ce.reap_split_request("x")
        assert ce.has_unfinished_seqs() and states.get_num_free_blocks() == 1
        _, drain = ce.schedule(pool)
        assert drain.finished_seqs == [seq] and not drain.scheduled_seqs
        # A speculative tail may still touch these rows before pre_sampler_sync.
        assert seq.state_id > 0 and len(seq.block_table) == 2
        finish(ce, tail, 99)
        pool.release(metadata)
        assert seq.data.get_token_ids()[13:] == ([31, 32] if cancel else [31, 32, 33])
        ce.free_seq(seq)
        assert not ce.has_unfinished_seqs() and states.get_num_free_blocks() == 2
        assert ce.get_num_free_gpu_blocks() == 15


@pytest.mark.parametrize("role,schedulable", [(0, True), (0, False), (1, True)])
def test_aborted_chunks_are_freed_in_either_scheduler_branch(group: Any, role: int, schedulable: bool) -> None:
    sched, states = scheduler(group, role)
    pool = SequenceMetadataPool()
    for _ in range(5):
        seq = sequence(20)
        sched.add_sequence(seq)
        metadata, out = sched.schedule(pool)
        assert out.prompt_run and len(seq.block_table) == 2
        finish(sched, out, 44)
        pool.release(metadata)
        assert seq.num_cached_tokens == 16
        seq.schedulable = schedulable
        assert sched.abort_sequence(["x"]) == [seq]
        _, ignored = sched.schedule(pool)
        assert ignored.prompt_run == schedulable
        assert ignored.ignored_seqs == [seq] and not ignored.finished_seqs
        assert not seq.block_table and seq.state_id == -1
        assert sched.get_num_free_gpu_blocks() == 15 and states.get_num_free_blocks() == 2
