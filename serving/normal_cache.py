# SPDX-License-Identifier: Apache-2.0
"""Rank-local, periodic text prompt snapshots for a synchronous NORMAL engine."""

from __future__ import annotations

import logging
import os
from collections import Counter
from time import perf_counter_ns
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .kv import KVStore
from .native_pd import _DeviceCache, _Prompt

if TYPE_CHECKING:
    from deepinfer import AttrDict
    from deepinfer._C.engine import SchedulerOutputs, Sequence
    from deepinfer.engine.llm_engine import LLMEngine

    from .config import Config

log = logging.getLogger(__name__)


def _yoco_bounds(gpt: AttrDict) -> tuple[int, int]:
    """Return the SWA window and minimum history for the active speculative mode."""
    from deepinfer import envs
    from deepinfer.environ import get_runtime_backtracking_tokens
    from deepinfer.model_config_loader import get_max_nextn

    window = gpt.window_size[0]
    boundary, layers = gpt.n_prefill_layer, gpt.num_hidden_layers
    if not 0 < boundary < layers or window <= 0 or envs.DEEPINFER_MAX_BACKTRACKING_TOKENS < 0:
        raise ValueError("NORMAL YoCo needs consumer layers, a positive SWA window and nonnegative rollback")
    if any(i >= boundary for i in (gpt.get("engram") or {}).get("engram_layer_ids", [])):
        raise ValueError("NORMAL YoCo requires Engram layers before the consumer boundary")
    width = get_max_nextn(gpt)
    if not 0 <= envs.DEEPINFER_USE_NEXTN_DECODE <= width:
        raise ValueError("NORMAL YoCo speculative width exceeds the model's DFlash block")
    if envs.DEEPINFER_USE_NEXTN_DECODE:
        targets = gpt.dflash_cfg.dspark_target_layer_ids
        if (
            not targets
            or any(not 0 <= layer < layers for layer in targets)
            or min(targets) < boundary <= max(targets)
            or gpt.dflash_cfg.sliding_window != window
        ):
            raise ValueError("NORMAL YoCo needs matching DFlash SWA and target layers on one side of the boundary")
    # Size from the checkpoint's maximum speculative width, not just the
    # requested number of drafts. Use the same rule as get_inference_swa_block_size.
    return window, window + get_runtime_backtracking_tokens(width)


def configure_normal_yoco(cfg: Config) -> None:
    """Before constructing the engine, bind compact replay to its HF model and rollback budget."""
    from deepinfer import envs
    from deepinfer.environ import rearm
    from deepinfer.model_config_loader import load_model_config

    if cfg.role != "normal" or cfg.cp != 1 or envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING or envs.DEEPINFER_PREFILL_STORE_EXTRA_STATE:
        raise ValueError("NORMAL YoCo requires CP=1, ZOS=0 and EXTRA_STATE=0")
    window, minimum = _yoco_bounds(load_model_config(cfg.model_dir).gpt)
    keep = max(140, minimum, envs.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS)
    if keep >= cfg.max_model_len:
        raise ValueError("NORMAL YoCo history must fit within the model context")
    os.environ["DEEPINFER_YOCO_PREFILL_KEEP_TOKENS"] = str(keep)
    os.environ["DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE"] = "compact"
    rearm("DEEPINFER_YOCO_PREFILL_KEEP_TOKENS")
    rearm("DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE")
    log.info("NORMAL YoCo compact active, replay=%d, window=%d, runtime rollback=%d", keep, window, minimum - window)


class NormalCache:
    """Capture only committed prefill boundaries. The scheduler always owns decode and release."""

    def __init__(self, engine: LLMEngine, cfg: Config, *, normal_yoco: bool = False) -> None:
        from deepinfer import envs

        if engine.engine_type.name != "NORMAL" or engine.split_bridge is not None or engine.parallel_config.context_parallel_size != 1:
            raise ValueError("NORMAL prefix caching needs an unbridged CP=1 NORMAL engine")
        if envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING or envs.DEEPINFER_PREFILL_STORE_EXTRA_STATE:
            raise ValueError(
                "NORMAL prefix caching requires DEEPINFER_ZERO_OVERHEAD_SCHEDULING=0 and DEEPINFER_PREFILL_STORE_EXTRA_STATE=0"
            )
        layout = engine.cache_config
        if layout.lookahead_tokens > 1 or not engine.scheduler_config.chunked_prefill:
            raise ValueError("NORMAL prefix caching requires chunked prefills and at most one lookahead token")
        self.replay_tokens = 1
        namespace = cfg.fingerprint() + "/normal/cp1"
        if normal_yoco:
            if engine.yoco_prefill_truncation_mode != "compact":
                raise ValueError("DEEPINFER_NORMAL_YOCO requires a compact NORMAL engine")
            driver = engine.driver_worker
            window, minimum = _yoco_bounds(driver.cache_engine.cfg)
            self.replay_tokens = engine.yoco_truncate_len
            if (
                driver.nextn != envs.DEEPINFER_USE_NEXTN_DECODE
                or driver.model_runner.window_size != window
                or driver.model_runner.swa_block_size < minimum
                or self.replay_tokens != envs.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS
                or self.replay_tokens < max(140, minimum)
            ):
                raise ValueError("Unsafe NORMAL YoCo replay, SWA ring or DFlash configuration")
            namespace += f"/compact{self.replay_tokens}/nextn{driver.nextn}/swa{driver.model_runner.swa_block_size}"
        elif engine.yoco_prefill_truncation_mode != "off":
            raise ValueError("NORMAL prefix caching requires YoCo off unless DEEPINFER_NORMAL_YOCO=1")
        if cfg.kv_device_mb and cfg.memory_fraction > 0.9:
            raise ValueError("Leave device headroom for the external KV pool")
        self.cache = _DeviceCache(engine)
        self.store = KVStore(
            namespace,
            block_size=layout.block_size,
            device_bytes=cfg.kv_device_mb << 20,
            host_bytes=cfg.kv_host_mb << 20,
            checkpoint_tokens=cfg.checkpoint_tokens,
            device=str(self.cache.blocks.device),
        )
        width, state = layout.bytes_per_block, layout.bytes_of_state_per_seqs
        if (self.cache.blocks.shape[1], self.cache.states.shape[1]) != (
            width,
            state,
        ) or self.cache.blocks.device != self.cache.states.device:
            raise ValueError("NORMAL KV or state layout disagrees with the engine")
        self.store.check_layout(width, state)
        step = self.store.checkpoint_tokens
        if (
            not step
            or not self.store.can_retain_state(state)
            or (cfg.kv_device_mb + cfg.kv_host_mb) << 20 < (step // layout.block_size) * width + state
        ):
            raise ValueError("A full NORMAL checkpoint with recurrent state must fit in the cache")
        self.engine = engine
        self._pending: dict[str, _Prompt] = {}
        self._scheduled: list[tuple[Sequence, int]] = []
        self._counts: Counter[str] = Counter(hit_tokens=0, restores=0, snapshots=0, snapshot_errors=0)
        # Only post_schedule is called on NORMAL. No PE transfer or manual freeing.
        engine.split_bridge = self

    def add(self, rid: str, ids: NDArray[np.int32], params: dict) -> Sequence:
        """Called on the engine thread before schedule, after the normal block admission check."""
        if rid in self._pending or params.get("prompt_logprobs") or params.get("so_args") is not None or params.get("golden_token_ids"):
            raise ValueError("Expected a fresh, unscored plain text prompt")
        seq = self.engine.add_request("online", rid, params, ids, enqueue=False)
        if seq is None or seq.is_finished() or seq.get_prompt_len() != len(ids):
            raise ValueError("Invalid NORMAL prompt tokens")
        start = perf_counter_ns()
        # A saved consumer SWA ring belongs to the old prompt's rectangle.
        # Recompute every row in the new rectangle, including the last token.
        # This also refreshes all DFlash targets in the consumer half.
        hit = self.store.match(ids, defer=True, replay_tokens=self.replay_tokens)
        match_us = (perf_counter_ns() - start) // 1000
        if hit.hit_tokens and hit.hit_tokens > len(ids) - self.replay_tokens:
            raise ValueError("NORMAL prefix would skip required sampling or YoCo history")
        scheduler = self.engine.scheduler
        allocated = False
        try:
            # A preallocated waiter must neither block an older cold waiter nor
            # push NORMAL over its 90% prefill watermark, including cancelled
            # requests whose slots will only be reclaimed at the next schedule.
            if hit.hit_tokens:
                grain = self.cache.grain
                used = self.engine.cache_config.num_gpu_blocks - scheduler.get_num_free_gpu_blocks()
                room = used + (len(ids) + grain - 1) // grain <= int(self.engine.cache_config.num_gpu_blocks * 0.85)
                # A V4.1 reservation includes a positive state slot. Reading
                # just its id avoids materializing long block tables in Python.
                if room and all(q.state_id > 0 for q in scheduler.waiting) and scheduler.try_allocate_seq(seq):
                    allocated = True
                    start = perf_counter_ns()
                    source = self.store.restore_prefix(hit, borrow_state=True) if self.replay_tokens > 1 else self.store.restore_prefix(hit)
                    contiguous = self.cache.restore(seq, hit.hit_tokens, *source)
                    self.store.record_restore(contiguous, match_us, (perf_counter_ns() - start) // 1000)
                    seq.num_cached_tokens = seq.cached_hit_tokens = hit.hit_tokens
            step = self.store.checkpoint_tokens
            # Retain only periodic boundaries, including an exactly aligned
            # final prompt. match() has already reserved the full replay window.
            points = range(seq.num_cached_tokens + step, len(ids) + 1, step)
            if points:
                seq.chunk_checkpoints = [n for n in points if n < len(ids)]
                self._pending[rid] = _Prompt(ids.copy(), "", set(points), hit.host_rows if allocated else ())
            scheduler.add_sequence(seq)
        except BaseException:
            self.forget(rid)
            if allocated:
                scheduler.free_seq(seq)
            raise
        return seq

    def post_schedule(self, outputs: SchedulerOutputs) -> None:
        if not outputs.prompt_run:
            return
        for seq in outputs.scheduled_seqs:
            if seq.num_cached_tokens and seq.num_cached_tokens == seq.cached_hit_tokens:
                self._counts.update(hit_tokens=seq.cached_hit_tokens, restores=1)
            prompt = self._pending.get(seq.request_id)
            if prompt is None:
                continue
            if not seq.num_cached_tokens:
                self.cache.clear(seq)
            n = len(prompt.ids) - seq.chunked_rest_len
            if n in prompt.checkpoints:
                self._scheduled.append((seq, n))

    def after_step(self) -> None:
        """ZOS=0 guarantees sample_end_evt and process_outputs have completed.

        Read before any next forward can mutate SWA or compressor state. In
        NORMAL even a terminal prompt keeps its slot until a subsequent step.
        """
        scheduled, self._scheduled = self._scheduled, []
        for seq, n in scheduled:
            prompt = self._pending.get(seq.request_id)
            if prompt is None:
                continue
            prompt.checkpoints.discard(n)
            if not prompt.checkpoints:
                self.forget(seq.request_id)
            if seq.num_cached_tokens != n or seq.get_len() != len(prompt.ids) + int(n == len(prompt.ids)):
                continue
            if seq.is_finished() and str(seq.status).split(".")[-1] not in {"FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED"}:
                continue
            try:
                retained = self.store.gather_prefix(prompt.host_rows, n)
                prompt.host_rows = self.store.save(prompt.ids[:n], *self.cache.snapshot(seq, n, retained), track_host=True) or ()
                self._counts.update(snapshots=1)
            except Exception:
                self._counts.update(snapshot_errors=1)
                log.exception("Could not retain optional NORMAL checkpoint at %d", n)

    def forget(self, rid: str) -> None:
        self._pending.pop(rid, None)

    def stats(self) -> dict[str, int]:
        # KVStore.match reports candidates. Only scheduled restores saved work.
        values = self.store.stats()
        values["replay_tokens"] = self.replay_tokens
        values["candidate_tokens"] = values.get("hit_tokens", 0)
        values.update(self._counts)
        return values

    def close(self) -> None:
        self.engine.split_bridge = None
        self._pending.clear()
        self._scheduled.clear()
