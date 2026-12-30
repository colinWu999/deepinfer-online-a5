"""Exercise prefill shape planning and ModelRunner's temporary-cache warmup on CPU."""

from __future__ import annotations

import gc
import importlib.util
import re
import sys
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

WORKER = Path(__file__).resolve().parents[2] / "deepinfer/worker"


def load_worker_leaf(name: str) -> ModuleType:
    alias = f"_prefill_test_{name}"
    spec = importlib.util.spec_from_file_location(alias, WORKER / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as ctx:
        ctx.setitem(sys.modules, alias, module)
        spec.loader.exec_module(module)
        return module


warmup = load_worker_leaf("prefill_warmup")


def plan(spec: str, *, max_blocks: int = 128) -> list[tuple[int, int]]:
    return warmup.prefill_warmup_plan(spec, max_length=4096, max_count=64, max_tokens=24576, block_size=128, max_blocks=max_blocks)


def test_fixed_length_prefill_sweep() -> None:
    assert not plan("")
    assert plan("148x1-64,148x7") == [(148, n) for n in range(64, 0, -1)]
    assert plan("100x2, 200x1,100x2-3") == [(100, 3), (200, 1), (100, 2)]
    with pytest.raises(ValueError, match="temporary KV"):
        plan("148x1-64", max_blocks=127)


@pytest.mark.parametrize("spec", [" ", "0x8", "148x0", "148x4-3", "-1x1", "148x64,", "148x65", "4097x1", "4096x7", "148x1-9999999999"])
def test_reject_invalid_shapes(spec: str) -> None:
    with pytest.raises(ValueError):
        plan(spec)


def load_eplb(ctx: pytest.MonkeyPatch) -> ModuleType:
    # Exercise actual preservation and restoration on CPU tensors.
    alias = "_prefill_test_eplb"
    spec = importlib.util.spec_from_file_location(alias, WORKER.parent / "model_executor/eplb/__init__.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    ctx.setitem(sys.modules, alias, module)
    ctx.setitem(sys.modules, "deepinfer.model_executor.layers.tilelang_ops.update_eplb_step", Mock())
    for name in ("policy", "shuffle", "shuffle_ops"):
        ctx.setitem(sys.modules, f"{alias}.{name}", Mock())
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    # Load the actual profile methods without importing the accelerator libraries.
    pytest.importorskip("torch")
    with monkeypatch.context() as ctx:
        text = (WORKER / "model_runner.py").read_text(encoding="utf-8")
        for name in set(re.findall(r"^from (deepinfer[.\w]*) import", text, re.MULTILINE)):
            ctx.setitem(sys.modules, name, Mock())
        ctx.setitem(sys.modules, "deepinfer.worker.prefill_warmup", warmup)
        sys.modules["deepinfer.model_executor"].eplb = load_eplb(ctx)
        leaf = load_worker_leaf("model_runner")
    monkeypatch.setattr(leaf.torch.cuda, "current_stream", Mock())
    leaf.SequenceMetadata = leaf.SamplingParams = SimpleNamespace
    leaf.SequenceData = lambda tokens: tokens
    leaf.get_num_state_slots = lambda n: n + 1
    leaf.CompressedTokenizer = SimpleNamespace(lookup_table=list(range(32)), encode=lambda ids: ids + 1)
    leaf.get_nextn_pad_token_ids = lambda vocab: [0] * 5
    leaf.envs = SimpleNamespace(
        DEEPINFER_PREFILL_WARMUP_SHAPES="148x1-4",
        DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K=4096,
        DEEPINFER_MAX_TOP_LOGPROBS=0,
        DEEPINFER_EPLB_NORMAL_INCLUDE_PREFILL=False,
    )
    return leaf


@pytest.mark.parametrize("mode", ["NORMAL", "COMPLETION", "PROMPT"])
def test_warmup_uses_profile_cache_only(module: ModuleType, mode: str) -> None:
    torch = module.torch
    runner = module.ModelRunner.__new__(module.ModelRunner)
    runner.model_config = SimpleNamespace(use_compressed_tokenizer=True, max_model_len=1024, runtime_max_model_len=1040)
    runner.parallel_config = SimpleNamespace(engine_type=getattr(module.EngineType, mode), context_parallel_size=1)
    runner.scheduler_config = SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=1024)
    runner.nextn, runner.vocab_size, runner.block_size = 5, 32, 128
    runner.model = SimpleNamespace(cfg=object(), simulated_moe_imbalance=lambda ratio: nullcontext())
    cache = SimpleNamespace(gpu_cache=object(), num_gpu_blocks=32, gpu_blocks=torch.ones(32, 2), gpu_states=torch.ones(5, 2))
    module.CacheEngine = Mock(return_value=cache)
    calls = []

    def execute(seqs: list[SimpleNamespace], kv: object) -> None:
        assert kv is cache.gpu_cache
        if not calls:
            assert len(seqs) == 4
            if mode == "COMPLETION":
                assert all(not s.is_prompt and s.seqlen_q == s.seqlen_k == 6 and len(s.seq_data) == 1 for s in seqs)
            else:
                assert sum(s.seqlen_q for s in seqs) == 1024
        else:
            assert [s.state_id for s in seqs] == list(range(len(seqs)))
            assert [s.mtp_info_write_slot for s in seqs] == list(range(1, len(seqs) + 1))
            for i, s in enumerate(seqs):
                assert s.block_table == [2 * i, 2 * i + 1]
                assert s.seqlen_q == s.seqlen_k == len(s.seq_data) == 148
                assert (s.compressed_seq_data == s.seq_data + 1).all()
            assert not torch.count_nonzero(cache.gpu_blocks[: 2 * len(seqs)])
            assert not torch.count_nonzero(cache.gpu_states[: len(seqs)])
        calls.append(len(seqs))
        cache.gpu_blocks.fill_(2)
        cache.gpu_states.fill_(2)

    def profile(seqs: list[SimpleNamespace], kv: object) -> None:
        assert mode == "NORMAL" or not calls
        execute(seqs, kv)

    runner.execute_model_profile_run = profile
    runner.execute_main_model = execute
    if mode == "COMPLETION":
        with pytest.raises(ValueError, match="NORMAL"):
            runner.profile_run(object())
        calls.clear()
        module.envs.DEEPINFER_PREFILL_WARMUP_SHAPES = ""
    runner.profile_run(object())
    assert calls == ([4] if mode == "COMPLETION" else [4, 4, 3, 2, 1])
    assert module.CacheEngine.call_args.kwargs["is_profiling"] is True
    assert torch.cuda.current_stream().synchronize.call_count == (4 if mode == "PROMPT" else 0)
    calls.clear()
    module.envs.DEEPINFER_PREFILL_WARMUP_SHAPES = ""
    runner.profile_run(object())
    assert calls == [4]


def prompt_runner(module: ModuleType) -> object:
    runner = module.ModelRunner.__new__(module.ModelRunner)
    runner.model_config = SimpleNamespace(use_compressed_tokenizer=True, max_model_len=100352, runtime_max_model_len=100352)
    runner.parallel_config = SimpleNamespace(engine_type=module.EngineType.PROMPT, context_parallel_size=1)
    runner.scheduler_config = SimpleNamespace(max_num_seqs=10, max_num_batched_tokens=30720)
    runner.nextn, runner.vocab_size, runner.block_size = 0, 32, 128
    runner.model = SimpleNamespace(cfg=object(), simulated_moe_imbalance=lambda ratio: nullcontext())
    module.envs.DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K = 30720
    module.envs.DEEPINFER_PREFILL_WARMUP_SHAPES = "3072x1-10"
    return runner


@pytest.mark.parametrize("fail", [False, True])
def test_prompt_warmup_isolated_from_eplb_and_live_cache(module: ModuleType, fail: bool) -> None:
    torch = module.torch
    runner = prompt_runner(module)
    tensors = [torch.tensor([i]) for i in range(5)]
    lb = SimpleNamespace(
        expert_count=tensors[0],
        _expert_count_window=tensors[1],
        _expert_count_window_index=tensors[2],
        _local_tokens_per_step=tensors[3],
        _load_balance_stat_index=tensors[4],
        _rearrangement_step=29,
        _load_balance_stat_step=17,
    )
    module.eplb.set_current(SimpleNamespace(_load_balancers=[lb]))
    references = []
    calls = []

    def allocate(*args: object, num_gpu_blocks: int, is_profiling: bool) -> SimpleNamespace:
        assert is_profiling and not references
        cache = SimpleNamespace(
            gpu_cache=torch.empty(1),
            num_gpu_blocks=num_gpu_blocks,
            gpu_blocks=torch.ones(num_gpu_blocks, 1),
            gpu_states=torch.ones(11, 1),
        )
        references.extend(weakref.ref(item) for item in vars(cache).values() if torch.is_tensor(item))
        return cache

    def profile(seqs: list[SimpleNamespace], kv: object) -> None:
        # The original simulated imbalance profile still runs exactly once.
        assert not calls and kv is references[0]()
        lb._rearrangement_step += 1
        lb._load_balance_stat_step += 1
        calls.append(0)

    def forward(seqs: list[SimpleNamespace], kv: object) -> object:
        assert kv is references[0]()
        assert all(s.seqlen_q == s.seqlen_k == 3072 for s in seqs)
        assert [block for s in seqs for block in s.block_table] == list(range(24 * len(seqs)))
        assert [s.state_id for s in seqs] == list(range(len(seqs)))
        assert not references[3:] or all(ref() is None for ref in references[3:])
        calls.append(len(seqs))
        for tensor in tensors:
            tensor.add_(10)
        if fail and len(seqs) == 8:
            raise RuntimeError("injected forward error")
        output = torch.empty(4)
        references.extend((weakref.ref(output), weakref.ref(seqs[0].seq_data)))
        return output

    module.CacheEngine = allocate
    runner.execute_model_profile_run = profile
    runner.execute_main_model = forward
    if fail:
        with pytest.raises(RuntimeError, match="injected forward error"):
            runner.profile_run(object())
    else:
        runner.profile_run(object())
    assert calls == ([0, 10, 9, 8] if fail else [0, *range(10, 0, -1)])
    assert torch.cuda.current_stream().synchronize.call_count == len(calls) - 1
    assert module.cuda_timer.flush_out.call_count == len(calls) - 1
    assert (lb._rearrangement_step, lb._load_balance_stat_step) == (30, 18)
    assert [tensor.item() for tensor in tensors] == list(range(5))
    gc.collect()
    assert all(ref() is None for ref in references)


@pytest.mark.parametrize("limit", ["cp", "tokens", "sum_k", "blocks", "slots", "length", "sequences"])
def test_prompt_rejects_entire_plan_before_any_extra_forward(module: ModuleType, limit: str) -> None:
    runner = prompt_runner(module)
    runner.parallel_config.context_parallel_size = 2 if limit == "cp" else 1
    runner.scheduler_config.max_num_batched_tokens -= int(limit == "tokens")
    runner.scheduler_config.max_num_seqs -= int(limit == "sequences")
    runner.model_config.max_model_len = 3071 if limit == "length" else 100352
    module.envs.DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K -= int(limit == "sum_k")
    module.envs.DEEPINFER_PREFILL_WARMUP_SHAPES = "128x2,3072x1-10"
    runner.execute_main_model = Mock()
    cache = SimpleNamespace(num_gpu_blocks=240 - int(limit == "blocks"), gpu_states=module.torch.ones(10 - int(limit == "slots"), 1))
    with pytest.raises(ValueError):
        runner._warmup_prefill_shapes(cache)
    runner.execute_main_model.assert_not_called()
