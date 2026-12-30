# SPDX-License-Identifier: Apache-2.0
"""Check cumulative per-group EPLB timing without devices or a distributed runtime."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from serving.tests.test_prefill_warmup import load_eplb
from serving.worker import _native_times


@pytest.fixture
def eplb(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    pytest.importorskip("torch")
    envs = SimpleNamespace(
        DEEPINFER_REARRANGE_AFTER_PREFILL_IN_NORMAL_ENGINE=False,
        DEEPINFER_EPLB_NORMAL_INCLUDE_PREFILL=False,
        DEEPINFER_EXPERT_COUNT_WINDOW_SIZE=4,
        DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL=8,
        DEEPINFER_MOE_LB_STAT_INTERVAL=128,
    )
    timer = SimpleNamespace(times={})
    monkeypatch.setitem(sys.modules, "deepinfer", SimpleNamespace(envs=envs))
    monkeypatch.setitem(sys.modules, "deepinfer.timer", SimpleNamespace(cpu_timer=timer, cuda_timer=timer))
    monkeypatch.setitem(sys.modules, "deepinfer.utils", SimpleNamespace(allow_cuda_sync=lambda: lambda fn: fn))
    monkeypatch.setitem(sys.modules, "deepinfer.logger", Mock())
    monkeypatch.setitem(sys.modules, "deepinfer.model_executor.parallel_utils.parallel_state", Mock())
    module = load_eplb(monkeypatch)
    monkeypatch.setattr(module.torch.cuda, "synchronize", Mock())
    module.time = SimpleNamespace(perf_counter=Mock(side_effect=[2.0, 2.125, 4.0, 4.25]))
    return module


def make_group(eplb: ModuleType, rank: int) -> object:
    group = SimpleNamespace(rank=lambda: rank, size=lambda: 2)
    lb = eplb.ExpertLoadBalancer([[]], 1, 4, 4, group, 4, 0, is_normal_engine=False)
    lb._initialize_shuffle = Mock()
    lb._intranode_shuffle = False
    lb._aggregate_local_history = Mock()
    lb._log_rearrangement_metrics = Mock()
    eplb.schedule_experts_distributed.return_value = lb.physical_to_logical_map, lb.logical_to_physical_map, lb.logical_count
    return lb


@pytest.mark.parametrize("rank", [0, 1])
def test_rearrangement_clock_and_metrics(eplb: ModuleType, rank: int) -> None:
    lb = make_group(eplb, rank)
    manager = eplb.ExpertLoadBalancerManager([(lb, [0])], 1)
    assert _native_times()["eplb_rearrangements"] == 0
    for step in range(1, 11):
        manager.step(is_prompt=True)
        # The first update is at one quarter of the interval. Subsequent ones are 8 steps apart.
        events = int(step >= 2) + int(step >= 10)
        snapshot = _native_times(manager)
        assert snapshot["eplb_rearrangements"] == (events if rank == 0 else 0)
        assert snapshot["eplb_rearrange_us"] == ([0, 125000, 375000][events] if rank == 0 else 0)
        assert _native_times(manager) == snapshot
        assert lb._log_rearrangement_metrics.call_count == events
        assert eplb.torch.cuda.synchronize.call_count == (2 * events if rank == 0 else 0)


def test_sum_group_leaders_only(eplb: ModuleType) -> None:
    groups = [(make_group(eplb, rank), [index]) for index, rank in enumerate([0, 1, 0])]
    manager = eplb.ExpertLoadBalancerManager(groups, 3)
    manager.step(is_prompt=True)
    manager.step(is_prompt=True)
    assert manager.rearrangement_stats() == (2, 0.375)
    assert _native_times(manager)["eplb_rearrange_us"] == 375000
