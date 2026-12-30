# SPDX-License-Identifier: Apache-2.0
"""Check NORMAL compact replay and real checkpoint callbacks without accelerator kernels."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest

from serving.codec import Codec
from serving.config import Config
from serving.errors import ServiceError
from serving.normal_cache import NormalCache, configure_normal_yoco
from serving.tests.test_normal_cache import engine as engine
from serving.tests.test_normal_cache import submit_step, torch
from serving.wire import Job
from serving.worker import Native

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "serving/vendor/v41-tokenizer"
STEP = 97280


@pytest.fixture
def model(engine: NS) -> Iterator[NS]:
    """Use the actual HF loader, model bounds and cached environment descriptors."""
    package = ModuleType("deepinfer")
    package.__path__ = [str(ROOT / "deepinfer")]
    with patch.dict(sys.modules), patch.dict(os.environ):
        for name in list(sys.modules):
            if name.startswith("deepinfer."):
                del sys.modules[name]
        sys.modules["deepinfer"] = package
        sys.modules["deepinfer.logger"] = NS(init_logger=logging.getLogger)
        from deepinfer.attrdict import AttrDict
        from deepinfer.environ import envs

        package.AttrDict, package.envs = AttrDict, envs
        from deepinfer.model_config_loader import load_model_config

        os.environ.update(
            DEEPINFER_NORMAL_YOCO="1",
            DEEPINFER_NORMAL_PREFIX_CACHE="1",
            DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off",
            DEEPINFER_YOCO_PREFILL_KEEP_TOKENS="0",
            DEEPINFER_ZERO_OVERHEAD_SCHEDULING="0",
            DEEPINFER_PREFILL_STORE_EXTRA_STATE="0",
            DEEPINFER_USE_NEXTN_DECODE="5",
            DEEPINFER_MAX_BACKTRACKING_TOKENS="1",
        )
        cfg = Config(backend="fixture", model_dir=str(MODEL), max_model_len=110000, checkpoint_tokens=STEP, kv_device_mb=2)
        gpt = load_model_config(cfg.model_dir).gpt
        assert gpt.n_prefill_layer == 20 and gpt.window_size[0] == 128
        assert gpt.dflash_cfg.dspark_target_layer_ids == [37, 38, 39]
        engine.driver_worker.cache_engine.cfg = gpt
        engine.driver_worker.model_runner = NS(window_size=128, swa_block_size=144)
        yield NS(envs=envs, cfg=cfg, engine=engine, gpt=gpt)


def compact(model: NS) -> NormalCache:
    configure_normal_yoco(model.cfg)
    model.engine.yoco_prefill_truncation_mode = model.envs.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE
    model.engine.yoco_truncate_len = model.envs.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS
    return NormalCache(model.engine, model.cfg, normal_yoco=True)


@pytest.mark.parametrize("nextn,rollback,keep", [(0, 1, 140), (1, 1, 144), (5, 1, 144), (5, 40, 168)])
def test_keep_uses_model_maximum_and_business_rollback(model: NS, nextn: int, rollback: int, keep: int) -> None:
    model.envs.DEEPINFER_USE_NEXTN_DECODE = nextn
    model.envs.DEEPINFER_MAX_BACKTRACKING_TOKENS = rollback
    model.engine.driver_worker.nextn = nextn
    model.engine.driver_worker.model_runner.swa_block_size = 128 + max(rollback, 16 if nextn else 1)
    # Prime the descriptors before configuration to catch missing rearm().
    assert model.envs.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE == "off"
    assert model.envs.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS == 0
    cache = compact(model)
    assert cache.replay_tokens == keep and cache.stats()["replay_tokens"] == keep
    assert f"/compact{keep}/nextn{nextn}/" in cache.store.namespace
    assert rollback == model.envs.DEEPINFER_MAX_BACKTRACKING_TOKENS
    assert model.envs.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE == "compact"


@pytest.mark.parametrize("suffix,expected", [(0, 0), (1, 0), (143, 0), (144, STEP), (145, STEP), (3072, STEP)])
def test_replay_old_consumer_and_dflash_rings(model: NS, suffix: int, expected: int) -> None:
    driver = model.engine.driver_worker
    # Producer, compact consumer and DFlash SWA parts of a single complete state.
    width = 144
    driver.cache_engine.gpu_states = torch.full((4, 3 * width), 255, dtype=torch.uint8)
    model.engine.cache_config.bytes_of_state_per_seqs = 3 * width
    cache = compact(model)
    ids = np.arange(STEP + 3072, dtype=np.int32)
    cold = cache.add("cold", ids, {"max_tokens": 1})
    assert cold.chunk_checkpoints == [STEP] and not cold.num_cached_tokens
    scheduler = model.engine.scheduler
    scheduler.waiting.remove(cold)
    assert scheduler.try_allocate_seq(cold)
    cold.chunked_rest_len = 3072
    cache.post_schedule(NS(prompt_run=True, scheduled_seqs=[cold]))
    assert not cache.cache.states[cold.state_id].any()
    cache.cache.blocks[cold.block_table[:760]] = 37
    cache.cache.states[cold.state_id, :width] = 9
    cache.cache.states[cold.state_id, width:] = 222  # Stale old consumer history must be invisible.
    cold.num_cached_tokens = STEP
    cache.after_step()
    assert cache.stats()["snapshots"] == 1
    cache.cache.states.fill_(255)
    cache.cache.blocks.fill_(255)
    test = ids[: STEP + suffix].copy()
    test[STEP:] += 7
    seq = cache.add("second", test, {"max_tokens": 16})
    assert seq.cached_hit_tokens == seq.num_cached_tokens == expected
    assert not cache.stats()["hit_tokens"]
    if not expected:
        assert not seq.block_table
        submit_step(cache, seq, STEP, terminal=not suffix)
        assert not cache.stats()["restores"]
        return
    assert cache.cache.blocks[seq.block_table[:760]].eq(37).all()
    assert not cache.cache.blocks[seq.block_table[760:]].any()
    state = cache.cache.states[seq.state_id].view(3, width)
    assert state[0].eq(9).all() and state[1:].eq(222).all()
    # Simulate several chunk boundaries and the native yoco_swa_visibility
    # lower bound. Consumer slots preceding the new rectangle cannot be read.
    rect = len(test) - cache.replay_tokens
    assert seq.num_cached_tokens <= rect
    for start in range(seq.num_cached_tokens, len(test), 31):
        for pos in range(max(start, rect), min(start + 31, len(test))):
            lo = max(pos - 128 + 1, rect)
            for previous in range(lo, min(start, pos)):
                assert state[1:, previous % width].eq(previous % 149).all()
            state[1:, pos % width] = pos % 149
    assert all(state[1:, pos % width].eq(pos % 149).all() for pos in range(rect, len(test)))
    submit_step(cache, seq, len(test))
    cache.post_schedule(NS(prompt_run=False, scheduled_seqs=[seq]))
    assert cache.stats()["hit_tokens"] == STEP and cache.stats()["restores"] == 1
    test[STEP - 1] += 1
    assert cache.add("different", test, {"max_tokens": 1}).cached_hit_tokens == 0


def test_off_still_accepts_single_token_replay_and_separate_namespace(model: NS) -> None:
    os.environ["DEEPINFER_NORMAL_YOCO"] = "0"
    cache = NormalCache(model.engine, model.cfg)
    assert cache.replay_tokens == 1
    ids = np.arange(STEP + 1, dtype=np.int32)
    submit_step(cache, cache.add("cold", ids[:-1], {}), STEP, terminal=True)
    assert cache.add("extension", ids, {}).cached_hit_tokens == STEP
    cache.close()
    os.environ["DEEPINFER_NORMAL_YOCO"] = "1"
    other = compact(model)
    assert other.store.namespace != cache.store.namespace and other.add("extension", ids, {}).cached_hit_tokens == 0


@pytest.mark.parametrize("problem", ["DFlash", "Engram", "SWA", "ZOS", "EXTRA_STATE", "width"])
def test_no_unsafe_replay(model: NS, problem: str) -> None:
    if problem == "DFlash":
        model.gpt.dflash_cfg.dspark_target_layer_ids[0] = 1
    elif problem == "Engram":
        model.gpt.engram.engram_layer_ids.append(22)
    elif problem == "SWA":
        model.engine.driver_worker.model_runner.swa_block_size = 143
    elif problem == "ZOS":
        model.envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING = True
    elif problem == "EXTRA_STATE":
        model.envs.DEEPINFER_PREFILL_STORE_EXTRA_STATE = True
    elif problem == "width":
        model.envs.DEEPINFER_USE_NEXTN_DECODE = 6
    with pytest.raises(ValueError, match=problem):
        compact(model)
    assert model.engine.split_bridge is None


def test_scored_echo_rejected_before_upstream_drops_it(model: NS) -> None:
    # Gateway and rank have separate environments. The gateway has not
    # imported the model and still sees the upstream mode as "off".
    codec = Codec(Config(model_dir=str(MODEL)))
    body = {"prompt": "input", "logprobs": True, "prompt_logprobs": True}
    with pytest.raises(ServiceError, match="NORMAL_YOCO") as exc:
        codec.prepare("score", body)
    assert exc.value.status_code == 400
    job, _ = codec.prepare("output", {**body, "prompt_logprobs": False})
    assert job.params["logprobs"]
    owner = Native.__new__(Native)
    owner.normal_cache = compact(model)
    for n in (2, STEP + 144):
        with pytest.raises(ServiceError, match="prompt_logprobs") as exc:
            owner.accept(Job("bad", [7] * n, {"max_tokens": 1, "prompt_logprobs": True}))
        assert exc.value.status_code == 400
    assert not model.engine.scheduler.waiting


def test_normal_yoco_opt_in_requires_prefix(model: NS) -> None:
    os.environ.pop("DEEPINFER_NORMAL_PREFIX_CACHE")
    with ExitStack() as stack, pytest.raises(ValueError, match="NORMAL_PREFIX_CACHE"):
        Native(model.cfg, 0, stack)
