"""Check NORMAL and PROMPT EPLB clocks with the upstream CPU reference for device updates."""

from __future__ import annotations

import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from serving.tests.test_prefill_warmup import WORKER, prompt_runner
from serving.tests.test_prefill_warmup import module as module

FLAG = "DEEPINFER_EPLB_NORMAL_INCLUDE_PREFILL"
AFTER = "DEEPINFER_REARRANGE_AFTER_PREFILL_IN_NORMAL_ENGINE"


def load_leaf(path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location("_eplb_test_leaf", WORKER.parent / path)
    assert spec and spec.loader
    leaf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(leaf)
    return leaf


@pytest.fixture
def runtime(module: ModuleType, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.delenv(AFTER, raising=False)
    with monkeypatch.context() as ctx:
        ctx.setitem(sys.modules, "deepinfer.model_executor.layers.tilelang_ops", Mock())
        kernels = load_leaf("model_executor/layers/tilelang_ops/update_eplb_step.py")
    module.eplb.update_eplb_step = kernels.update_eplb_step_ref
    envs = load_leaf("environ.py").envs
    envs.DEEPINFER_EXPERT_COUNT_WINDOW_SIZE = 3
    envs.DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL = 8
    envs.DEEPINFER_MOE_LB_STAT_INTERVAL = 128
    envs.DEEPINFER_MAX_TOP_LOGPROBS = 0
    module.envs = module.eplb.envs = envs
    return module


def manager(runtime: ModuleType, *, normal: bool, rank: int = 0, size: int = 2) -> object:
    group = SimpleNamespace(size=lambda: size, rank=lambda: rank)
    lb = runtime.eplb.ExpertLoadBalancer([[]], 1, 4, 4, group, 4, 0, is_normal_engine=normal)
    lb._rearrange_experts = Mock()
    return runtime.eplb.ExpertLoadBalancerManager([(lb, [0])], 1)


@pytest.mark.parametrize(
    ("normal", "flag", "after", "rearrangements"),
    [
        (True, None, False, [5]),  # legacy: decode only
        (True, "0", False, [5]),
        (True, "1", False, [2, 10]),
        (True, "true", False, [2, 10]),
        (True, None, True, [3, 5, 8, 11]),  # legacy: first decode after prefill
        (False, None, False, [2, 10]),  # PROMPT policy
        (False, "1", False, [2, 10]),
    ],
)
def test_step_clocks(
    runtime: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    normal: bool,
    flag: str | None,
    after: bool,
    rearrangements: list[int],
) -> None:
    if flag is not None:
        monkeypatch.setenv(FLAG, flag)
    if after:
        monkeypatch.setenv(AFTER, "1")
    # One rank has only placeholder inputs, but both must enter collectives together.
    for rank in range(2):
        current = manager(runtime, normal=normal, rank=rank)
        lb = current._load_balancers[0]
        window, updates, observed = [0, 0, 0], 0, []
        steps = [True, True, False, True, False, False, True, False, False, True, False]
        for i, prompt in enumerate(steps, 1):
            value = i if rank == 0 else 0
            current.layer(0).expert_count.fill_(value)
            if not prompt:
                # The final MoE executes this operation inside the decode graph.
                current.update_step(False)
            current.step(prompt)
            if lb._rearrange_experts.call_count > len(observed):
                observed.append(i)
            if not prompt or not normal or flag in ("1", "true") or after:
                window[updates % 3] = value
                updates += 1
            assert lb._expert_count_window[:, 0, 0].tolist() == window
            assert lb._expert_count_window_index.item() == updates % 3
            assert lb._load_balance_stat_index.item() == i
            assert current.steps_until_lb_stat_flush() == 128 - i
            assert lb._local_tokens_per_step[i - 1, 0].item() == 2 * value
            assert not lb.expert_count.any()
        assert observed == rearrangements


def test_conflicting_settings(runtime: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv(AFTER, "1")
    with pytest.raises(ValueError, match=f"{FLAG}.*{AFTER}"):
        manager(runtime, normal=True)


@pytest.mark.parametrize("size", [1, 2])
def test_inactive_rearrangement(runtime: ModuleType, monkeypatch: pytest.MonkeyPatch, size: int) -> None:
    monkeypatch.setenv(FLAG, "1")
    if size > 1:
        runtime.envs.DEEPINFER_EXPERT_COUNT_WINDOW_SIZE = 0
        runtime.envs.DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL = 0
    current = manager(runtime, normal=True, size=size)
    for _ in range(16):
        current.step(True)
    lb = current._load_balancers[0]
    lb._rearrange_experts.assert_not_called()
    assert lb._expert_count_window_index.item() == 0
    assert lb._load_balance_stat_index.item() == (0 if size == 1 else 16)


@pytest.mark.parametrize("fail", ["", "profile", "extra"])
def test_normal_profile_no_learning(runtime: ModuleType, monkeypatch: pytest.MonkeyPatch, fail: str) -> None:
    monkeypatch.setenv(FLAG, "1")
    runtime.envs.DEEPINFER_EXPERT_COUNT_WINDOW_SIZE = 1
    runtime.envs.DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL = 1
    runner = prompt_runner(runtime)
    runner.parallel_config.engine_type = runtime.EngineType.NORMAL
    torch = runtime.torch
    cache = SimpleNamespace(gpu_cache=object(), num_gpu_blocks=240, gpu_blocks=torch.ones(240, 1), gpu_states=torch.ones(11, 1))
    runtime.CacheEngine = Mock(return_value=cache)
    current = manager(runtime, normal=True)
    runtime.eplb.set_current(current)
    lb = current._load_balancers[0]
    current._pending_load_balance_ratios.append((torch.tensor(2), torch.tensor(5)))
    saved_window = lb._expert_count_window
    calls = []

    def profile(seqs: list[object], kv: object) -> None:
        assert not calls and kv is cache.gpu_cache
        calls.append(0)
        lb.expert_count.fill_(42)
        current.step(True)
        assert lb._expert_count_window[0, 0, 0].item() == 42
        assert current.take_moe_load_balance_ratio() is None
        if fail == "profile":
            raise RuntimeError("injected profile error")

    def forward(seqs: list[object], kv: object) -> None:
        assert kv is cache.gpu_cache
        calls.append(len(seqs))
        lb.expert_count.add_(7)
        if fail == "extra":
            raise RuntimeError("injected extra error")

    runner.execute_main_model = forward
    runner.execute_model_profile_run = profile
    if fail:
        with pytest.raises(RuntimeError, match=f"injected {fail} error"):
            runner.profile_run(object())
    else:
        runner.profile_run(object())
        assert calls == [0, *range(10, 0, -1)]
    assert not current._profiling
    assert current.take_moe_load_balance_ratio() == (2, 5)
    assert lb._expert_count_window is saved_window and not saved_window.any()
    assert not lb.expert_count.any() and not lb._local_tokens_per_step.any()
    assert lb._load_balance_stat_step == lb._load_balance_stat_index.item() == 0
    lb._rearrange_experts.assert_not_called()
    lb.expert_count.fill_(9)
    current.step(True)
    lb._rearrange_experts.assert_called_once_with()
    assert saved_window[0, 0, 0].item() == 9
