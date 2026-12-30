# SPDX-License-Identifier: Apache-2.0
"""One process per data-parallel rank. Only this process touches its LLMEngine."""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing as mp
import os
import queue
import secrets
import signal
import threading
import time
import traceback
from collections import Counter, OrderedDict
from collections.abc import Iterator
from contextlib import ExitStack
from multiprocessing.connection import Connection
from multiprocessing.queues import Queue
from pathlib import Path
from threading import Barrier
from typing import TYPE_CHECKING, Protocol

import numpy as np

from .config import Config, select_devices
from .errors import ServiceError
from .wire import Job, Packet, Release

if TYPE_CHECKING:
    from deepinfer.model_executor.eplb import ExpertLoadBalancerManager

    from .kv_transfer import KVClient, KVServer
    from .normal_cache import NormalCache


class Flag(Protocol):
    value: int


LOG = logging.getLogger(__name__)


def _native_times(manager: ExpertLoadBalancerManager | None = None) -> dict[str, int]:
    """Sample existing, already flushed engine timers in microseconds.

    Use deltas between snapshots to exclude startup. Per-layer timers are
    upstream estimates scaled by the number of similar layers. They overlap
    device_forward and must not be added to it. EPLB wall time overlaps
    sampling and is counted once per rearranged EP group, including setup.
    """
    from deepinfer.timer import cpu_timer, cuda_timer

    cpu = ("schedule", "prepare_input", "launch_forward", "launch_sample", "process_model_outputs")
    device = ("device_forward", "device_sample", "prefill_core_attn", "prefill_index_attn", "mlp")
    stats = {f"cpu_{k}_us": round(cpu_timer.times.get(k, 0) * 1e6) for k in cpu}
    stats.update({f"{k}_us": round(cuda_timer.times.get(k, 0) * 1e6) for k in device})
    stats["prefill_attn_estimate_us"] = round(sum(v for k, v in cuda_timer.times.items() if k.startswith("attn-layer-")) * 1e6)
    count, seconds = manager.rearrangement_stats() if manager is not None else (0, 0.0)
    stats.update(eplb_rearrangements=count, eplb_rearrange_us=round(seconds * 1e6))
    return stats


class _Inbox:
    """Drain large local pipe frames in order while the rank executes a step.

    A multiprocessing.Queue feeder may still be writing the next frame when a
    rank checks get_nowait. Only this thread reads the IPC channel. Delivery,
    cancellations and all accelerator operations stay on the rank thread.
    """

    def __init__(self, source: Queue, depth: int) -> None:
        if not 1 <= depth <= 64:
            raise ValueError("Invalid command buffer depth")
        self._source = source
        self._queue = queue.Queue(maxsize=depth)
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._read, name="rank-inbox", daemon=True)
        self._thread.start()

    def _read(self) -> None:
        while not self._closing.is_set():
            try:
                message = self._source.get(timeout=0.1)
            except queue.Empty:
                continue
            except Exception as exc:
                message = exc
            while not self._closing.is_set():
                try:
                    self._queue.put(message, timeout=0.1)
                    break
                except queue.Full:
                    continue
            if isinstance(message, Exception):
                return

    def get_nowait(self):
        message = self._queue.get_nowait()
        if isinstance(message, Exception):
            raise RuntimeError("Rank command reader failed") from message
        return message

    def close(self):
        self._closing.set()
        self._thread.join(timeout=1.0)


def links(cfg: Config, rank: int, stack: ExitStack, grain: int = 128) -> tuple[KVServer | None, KVClient | None]:
    if not cfg.split_engine:
        return None, None
    from .kv import KVStore
    from .kv_transfer import KVClient, KVServer

    store = KVStore(
        cfg.fingerprint() + "/cp1",
        block_size=grain,
        device_bytes=cfg.kv_device_mb << 20,
        host_bytes=cfg.kv_host_mb << 20,
        checkpoint_tokens=cfg.checkpoint_tokens,
    )
    if cfg.standalone:
        # Reuse the PROMPT bridge's cache owner without starting a listener
        # or fabric. An unstarted KVServer also rejects any attempt to stage.
        server = KVServer(store, ("127.0.0.1", 0), secrets.token_bytes(32))
        stack.callback(server.close)
        return server, None
    if cfg.role == "prefill":
        server = KVServer(
            store,
            (cfg.kv_bind, cfg.kv_port + rank),
            cfg.secret,
            timeout=cfg.kv_timeout,
            transport=cfg.kv_transport,
            zero_bounce=cfg.kv_zero_bounce,
            fabric_port=cfg.kv_fabric_port + rank,
            max_staged_bytes=cfg.kv_stage_mb << 20,
            ttl=max(60, 2 * cfg.kv_timeout),
        ).start()
        stack.callback(server.close)
        return server, None
    client = KVClient(
        store,
        (cfg.kv_host, cfg.kv_port + rank),
        cfg.secret,
        timeout=cfg.kv_timeout,
        transport=cfg.kv_transport,
        zero_bounce=cfg.kv_zero_bounce,
        fabric_port=cfg.kv_fabric_port + rank,
        max_pending=max(64, cfg.max_num_seqs),
        max_receiving_bytes=cfg.kv_stage_mb << 20,
        max_transfer_bytes=cfg.kv_stage_mb << 20,
    )
    stack.callback(client.close)
    return None, client


class Native:
    """Drive step() continuously, consuming pooled output pointers before the next step."""

    normal_cache: NormalCache | None = None

    def __init__(self, cfg: Config, rank: int, stack: ExitStack) -> None:
        # All environment settings must precede the first import of torch/deepinfer.
        os.environ["DEEPINFER_ACCELERATOR"] = cfg.accelerator
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "23533" if cfg.role == "decode" else "23333")
        os.environ.setdefault("DEEPINFER_USE_NEXTN_DECODE", "5")
        os.environ.setdefault("DEEPINFER_SAMPLER_FORCE_TOPK", "4096")
        os.environ.setdefault("DEEPINFER_EXPERT_COUNT_WINDOW_SIZE", "3")
        os.environ.setdefault("DEEPINFER_XGRAMMAR_CACHE_LIMIT_BYTES", str(256 << 20))
        os.environ.setdefault("DEEPINFER_BATCH_INVARIANT", "1")
        os.environ["DEEPINFER_PROFILE_HTTP_ENABLE"] = "0"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["HF_HUB_OFFLINE"] = "1"
        normal_prefix = cfg.role == "normal" and os.getenv("DEEPINFER_NORMAL_PREFIX_CACHE") == "1"
        normal_yoco = cfg.role == "normal" and os.getenv("DEEPINFER_NORMAL_YOCO") == "1"
        if normal_yoco and not normal_prefix:
            raise ValueError("DEEPINFER_NORMAL_YOCO requires DEEPINFER_NORMAL_PREFIX_CACHE=1")
        prefill_only_yoco = cfg.role == "prefill" and os.getenv("DEEPINFER_PREFILL_ONLY_YOCO") == "1"
        if cfg.split_engine:
            # PE exports the final prompt state synchronously. CE can overlap
            # step N+1 with N's sampler/post-processing using the upstream worker.
            if cfg.role == "decode":
                os.environ.setdefault("DEEPINFER_ZERO_OVERHEAD_SCHEDULING", "0")
            else:
                os.environ["DEEPINFER_ZERO_OVERHEAD_SCHEDULING"] = "0"
            os.environ["DEEPINFER_PREFILL_STORE_EXTRA_STATE"] = "0"
            os.environ["DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE"] = "compact" if prefill_only_yoco else "off"
            if prefill_only_yoco:
                os.environ["DEEPINFER_YOCO_PREFILL_KEEP_TOKENS"] = "140"
                os.environ.setdefault("DEEPINFER_MAX_BACKTRACKING_TOKENS", "1")
        else:
            os.environ.setdefault("DEEPINFER_ZERO_OVERHEAD_SCHEDULING", "0" if normal_prefix else "1")
            # Single-user traffic may reach just one rank. Avoid the offline
            # scheduler's long wait for every peer to have prefill work.
            os.environ.setdefault("DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL", "1")
        select_devices(cfg, rank)

        # Configure the allocator and load libtorch / torch_npu in upstream
        # order. PLATFORM must be initialized after the rank device mask.
        from deepinfer import PLATFORM, envs

        if normal_yoco:
            from .normal_cache import configure_normal_yoco

            configure_normal_yoco(cfg)

        from deepinfer._C import engine as native_api
        from deepinfer._C.engine import RequestOutput
        from deepinfer.engine.arg_utils import EngineArgs
        from deepinfer.engine.engine_type import EngineType
        from deepinfer.engine.llm_engine import LLMEngine

        if PLATFORM.is_npu != (cfg.accelerator == "ascend"):
            raise RuntimeError("Selected device does not match the initialized platform")
        if cfg.split_engine and getattr(native_api, "PD_SCHEDULER_ABI", None) != 3:
            raise RuntimeError("Stale P/D scheduler. Rebuild this release with deploy/online/build.sh")
        self.zos = bool(envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING)
        if normal_prefix and (cfg.cp != 1 or self.zos or envs.DEEPINFER_PREFILL_STORE_EXTRA_STATE):
            raise ValueError("DEEPINFER_NORMAL_PREFIX_CACHE requires CP=1, ZOS=0 and EXTRA_STATE=0")
        if normal_prefix and ("compact" if normal_yoco else "off") != envs.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE:
            raise ValueError("NORMAL prefix cache and YoCo settings disagree. Use DEEPINFER_NORMAL_YOCO=1 for compact prefill")
        self.decode_zos = self.zos and cfg.role == "decode"
        if self.decode_zos and 2 * cfg.max_num_seqs * (envs.DEEPINFER_USE_NEXTN_DECODE + 1) > 10000:
            raise ValueError("Two overlapping decode batches exceed the native RequestOutputPool capacity")
        self.cfg = cfg
        role = {"normal": EngineType.NORMAL, "prefill": EngineType.PROMPT, "decode": EngineType.COMPLETION}[cfg.role]
        self.engine = LLMEngine.from_engine_args(
            EngineArgs(
                model=cfg.model_dir,
                served_model_name=cfg.model,
                engine_type=role,
                trust_remote_code=True,
                data_parallel_size=cfg.dp,
                engine_rank=rank,
                context_parallel_size=cfg.cp,
                expert_parallel_size=cfg.ep,
                chunked_prefill=True,
                gpu_memory_utilization=cfg.memory_fraction,
                max_num_seqs=cfg.max_num_seqs,
                max_model_len=cfg.max_model_len,
                max_num_batched_tokens=cfg.batch_tokens,
                stop_preempted_request=True,
                disable_log_stats=True,
                lookahead_tokens=min(1, int(os.environ["DEEPINFER_USE_NEXTN_DECODE"])),
                offline_inference=False,
            )
        )
        stack.callback(self.engine.close)
        self.raw = RequestOutput
        self.server, self.client = links(cfg, rank, stack, self.engine.cache_config.block_size)
        self.pd = None
        if cfg.split_engine:
            from .native_pd import NativePD

            self.pd = NativePD(
                self.engine, server=self.server, client=self.client, model_id=cfg.fingerprint(), prefill_only_yoco=prefill_only_yoco
            )
            stack.callback(self.pd.close)
        elif normal_prefix:
            from .normal_cache import NormalCache

            self.normal_cache = NormalCache(self.engine, cfg, normal_yoco=normal_yoco)
            stack.callback(self.normal_cache.close)
        self.seqs = {}
        self.receiving = {}
        self.inflight = False
        self.reserved = {}
        self.retiring = {}
        self.retry = set()
        self.scored = set()
        self.capacity = int(self.engine.cache_config.num_gpu_blocks * 0.85)
        self.counters: Counter[str] = Counter()
        if self.capacity <= 1:
            raise RuntimeError("No safe KV capacity after model load and warm-up")

    def geometry(self) -> dict:
        cache = self.engine.cache_config
        return {
            "blocks": self.capacity,
            "block_size": cache.block_size,
            "block_bytes": cache.bytes_per_block,
            "state_bytes": cache.bytes_of_state_per_seqs,
            "layout": self.pd.layout if self.pd else "",
            "yoco_keep_tokens": self.engine.yoco_truncate_len,
            "nextn": self.engine.driver_worker.nextn,
            "zos": self.zos,
        }

    def _budget(self, job: Job) -> int:
        n = len(job.ids)
        if job.images:
            processor = self.engine.multi_modal_processor
            if processor is None:
                raise ValueError("Model does not accept images")
            mm = {"image_bytes": job.images, "image_sizes": job.sizes}
            n = len(processor.overwrite_prompt(np.asarray(job.ids, dtype=np.int32), mm))
            align = self.cfg.cp * 2 if self.cfg.cp > 1 else 1
            available = self.cfg.batch_tokens // align * align
            if any(length > available for _, length in mm["segment_input"].meta["image_spans"]):
                raise ServiceError(400, "Image is larger than one aligned prefill batch", "image_too_large")
        if n + job.params["max_tokens"] > self.cfg.max_model_len:
            raise ServiceError(400, "Expanded image and text context exceeds model limit", "context_length_exceeded")
        grain = self.engine.cache_config.block_size
        # PROMPT never decodes. Reserving the entire generation on P needlessly
        # rejected long-output requests which only consume those blocks on D.
        extra = 0 if self.server else job.params["max_tokens"] + self.engine.driver_worker.nextn
        return (n + extra + grain - 1) // grain + 1

    def accept(self, job: Job) -> bool:
        if self.normal_cache is not None and self.normal_cache.replay_tokens > 1 and job.params.get("prompt_logprobs"):
            # This check must also cover short requests that bypass the cache.
            # Upstream would silently remove prompt scoring in compact mode.
            raise ServiceError(400, "DEEPINFER_NORMAL_YOCO does not support prompt_logprobs")
        if self.client:
            # A terminal packet can precede the last speculative write by one
            # step. Count those state slots until the scheduler actually frees them.
            if self.decode_zos and (len(self.reserved) >= self.cfg.max_num_seqs or job.id in self.retiring):
                return False
            blocks = self.pd.decode_budget(job.id, job.handoff, job.params["max_tokens"])
            if blocks > self.capacity:
                raise BufferError("Sequence exceeds the safe decode KV budget")
            if sum(self.reserved.values()) + blocks > self.capacity:
                return False
            self.receiving[job.id] = (job, self.pd.fetch_async(job.id, job.handoff))
            self.reserved[job.id] = blocks
            return True
        blocks = self._budget(job)
        if blocks > self.capacity:
            raise BufferError("Sequence exceeds the safe KV budget")
        if sum(self.reserved.values()) + blocks > self.capacity:
            return False
        mm = {"image_bytes": job.images, "image_sizes": job.sizes} if job.images else None
        tokens = np.asarray(job.ids, dtype=np.int32)
        if self.server:
            seq = self.pd.prefill(job.id, tokens, job.params, multi_modal_data=mm, image_digest=job.image_digest)
        elif (
            self.normal_cache is not None
            and mm is None
            and len(tokens) >= self.cfg.checkpoint_tokens
            and not job.params.get("prompt_logprobs")
            and job.params.get("so_args") is None
            and not job.params.get("golden_token_ids")
        ):
            # Finished NORMAL sequences may still own state until the next
            # scheduler turn. Defer admission without charging a second match
            # or recomputing a hot prompt when every slot is temporarily busy.
            if self.engine.state_manager is not None and not self.engine.state_manager.get_num_free_blocks():
                return False
            seq = self.normal_cache.add(job.id, tokens, job.params)
        else:
            seq = self.engine.add_request(
                user_id="online", request_id=job.id, sampling_params=job.params, prompt_token_ids=tokens, multi_modal_data=mm
            )
        if seq is None:
            raise ValueError("Invalid request tokens")
        self.reserved[job.id] = blocks
        self.seqs[job.id] = seq
        if job.params.get("logprobs"):
            self.scored.add(job.id)
        return True

    def _restore(self) -> Iterator[Packet]:
        for rid, (job, future) in list(self.receiving.items()):
            if not future.done():
                continue
            del self.receiving[rid]
            try:
                rows = future.result()
                start = time.perf_counter_ns()
                seq = self.pd.resume(rid, job.handoff, job.params, fetched=rows)
                self.counters.update(restores=1, restore_submit_us=(time.perf_counter_ns() - start) // 1000)
                self.seqs[rid] = seq
                if job.params.get("logprobs"):
                    self.scored.add(rid)
                self.retry.discard(rid)
                yield Packet(rid, [int(seq.last_output_token)], prompt_len=seq.get_prompt_len(), cached=seq.cached_hit_tokens)
            except Exception as exc:
                if isinstance(exc, BufferError) and rid not in self.retry and self.engine.get_num_unfinished_requests():
                    self.retry.add(rid)
                    self.receiving[rid] = (job, future)
                    continue
                self.retry.discard(rid)
                self.reserved.pop(rid, None)
                self.pd.abort(rid)
                LOG.warning("KV restore failed for %s: %s", rid, type(exc).__name__)
                yield failed(rid, exc, restore=True)

    def _retire(self, rid: str) -> None:
        if self.normal_cache is not None:
            self.normal_cache.forget(rid)
        seq = self.seqs.pop(rid)
        self.scored.discard(rid)
        if self.decode_zos and seq.state_id != -1:
            self.retiring[rid] = seq
        else:
            self.reserved.pop(rid, None)

    def _outputs(self, raw: np.ndarray) -> list[Packet]:
        batch = {}
        for ptr in raw:
            # These fields are copied into Python while their pool is still valid.
            rid = self.raw.get_request_id(ptr)
            if rid not in self.seqs:
                continue
            seq = self.seqs[rid]
            event = batch.setdefault(rid, Packet(rid, prompt_len=self.raw.get_prompt_len(ptr), cached=int(seq.cached_hit_tokens)))
            if self.raw.get_finished(ptr):
                reason = self.raw.get_finish_reason(ptr)
                if reason not in ("stop", "length"):
                    status = {
                        "prompt_length_exceeded": 400,
                        "insufficient_system_resource": 503,
                        "ve_error": 400,
                        "xgrammar runtime errors or timeout": 422,
                        "abort": 499,
                    }.get(reason, 502)
                    event.error = (status, "Generation failed: " + reason, "engine_error")
                else:
                    event.finish = reason
            event.tokens.append(self.raw.get_token_id(ptr))
            if self.client:
                # Upstream reports draft+1 and accepted+1 on the last emitted
                # token of the step, zeros on the other tokens in that packet.
                draft = self.raw.get_draft_tok(ptr)
                if draft:
                    self.counters.update(decode_rows=1, draft_tokens=draft - 1, accepted_tokens=max(0, self.raw.get_accept_tok(ptr) - 1))
            if rid in self.scored:
                event.scores.append((self.raw.get_token_logprobs(ptr), self.raw.get_top_token_ids(ptr), self.raw.get_top_logprobs(ptr)))
                if seq.sampling_params.prompt_logprobs and not self.client:
                    event.prompt_scores = self.raw.get_prompt_logprobs(ptr) or event.prompt_scores
            if self.server and not event.terminal:
                try:
                    event.handoff = self.pd.take(rid)
                    if not event.handoff:
                        raise RuntimeError("Missing prefill state")
                    event.tokens.clear()  # D publishes token 1 after successful restore.
                except Exception as exc:
                    batch[rid] = event = failed(rid, exc, restore=True)
            if event.terminal:
                if event.error and self.pd:
                    self.pd.abort(rid)
                self._retire(rid)
        self.engine.finished_payload.clear()
        return list(batch.values())

    def cancel(self, rid: str) -> None:
        if self.normal_cache is not None:
            self.normal_cache.forget(rid)
        if rid in self.retiring:
            return  # Already terminal. Its last write still belongs to the scheduler.
        self.reserved.pop(rid, None)
        self.retry.discard(rid)
        self.scored.discard(rid)
        if rid in self.receiving:
            _, future = self.receiving.pop(rid)
            future.cancel()
        if self.seqs.pop(rid, None) is not None:
            self.reserved.pop(rid, None)
            builder = self.engine._so_matcher_builder
            if builder is not None:
                builder.cancel(rid)
        if self.pd:
            self.pd.abort(rid)
        else:
            self.engine.abort_request(rid)

    def _flush(self) -> list[Packet]:
        # Flush is rank-local and performs no DP voting. Materialize *all*
        # neighbours' outputs before the next step or any pool release.
        raw = self.engine.flush_inflight_reqs()
        self.inflight = False
        packets = self._outputs(raw)
        if self.decode_zos:
            # An idle or cancelled rank may have no next pre_sampler_sync.
            self.engine.deferred_release.release()
            self.counters.update(zos_flushes=1)
        return packets

    def tick(self, cancels: set[str]) -> tuple[bool, list[Packet]]:
        packets = []
        if self.inflight and not cancels.isdisjoint(self.seqs):
            # abort_request would otherwise drain the entire local in-flight batch,
            # silently losing tokens belonging to other clients.
            packets.extend(packet for packet in self._flush() if packet.id not in cancels)
            if self.decode_zos:
                self.counters.update(zos_cancel_flushes=1, zos_preserved_packets=len(packets))
        for rid in cancels:
            self.cancel(rid)
        if self.receiving:
            packets.extend(self._restore())
        busy = self.engine.has_unfinished_requests()  # collective: idle ranks MUST participate
        if busy:
            previous = self.engine.driver_worker.prev_step_state if self.decode_zos else None
            overlapping = previous is not None and not previous.is_placeholder
            del previous  # Never retain borrowed sequence metadata across step().
            raw = self.engine.step()
            if self.normal_cache is not None:
                self.normal_cache.after_step()
            packets.extend(self._outputs(raw))
            self.inflight = self.zos
            if self.decode_zos:
                pending = self.engine.driver_worker.prev_step_state
                if pending is None:
                    raise RuntimeError("Decode ZOS lost the submitted worker step")
                if not pending.is_placeholder:
                    self.counters.update(zos_steps=1, zos_overlap_steps=int(overlapping))
        elif self.inflight:
            packets.extend(self._flush())
        for rid, seq in list(self.seqs.items()):
            if seq.is_finished() and str(seq.status).split(".")[-1] in {
                "FINISHED_ABORTED",
                "FINISHED_VE_FAILED",
                "FINISHED_SO_FAILED",
                "FINISHED_PREEMPTED",
                "FINISHED_IGNORED",
            }:
                packets.append(
                    Packet(
                        rid,
                        error=(
                            503 if "PREEMPTED" in str(seq.status) else 422,
                            "Engine rejected sequence: " + str(seq.status),
                            "engine_error",
                        ),
                    )
                )
                if self.pd:
                    self.pd.abort(rid)
                self._retire(rid)
        if self.retiring:
            for rid, seq in list(self.retiring.items()):
                if seq.state_id == -1:
                    del self.retiring[rid]
                    self.reserved.pop(rid, None)
            if not busy and self.retiring:
                raise RuntimeError("Decode scheduler became idle with unreleased state slots")
        return busy, packets


def failed(rid: str, exc: Exception, restore: bool = False) -> Packet:
    if isinstance(exc, ServiceError):
        error = (exc.status_code, exc.message, exc.code)
    elif isinstance(exc, BufferError):
        error = (503, "Insufficient KV capacity", "overloaded")
    elif restore:
        error = (502, "Prefill/decode state exchange failed", "kv_error")
    elif isinstance(exc, (ValueError, TypeError, KeyError)):
        error = (400, "Invalid engine input", "invalid_request_error")
    else:
        error = (500, "Engine request failed", "engine_error")
    return Packet(rid, error=error)


class Fixture:
    """Deterministic transport fixture. No model inference; real KV socket and queues."""

    def __init__(self, cfg: Config, rank: int, stack: ExitStack) -> None:
        self.cfg = cfg
        self.server, self.client = links(cfg, rank, stack)
        self.seqs = {}
        self.receiving = {}

    def accept(self, job: Job) -> bool:
        self.seqs[job.id] = (job, 0)
        return True

    def geometry(self) -> dict:
        return {"blocks": 1 << 30, "block_size": 128, "block_bytes": 32, "state_bytes": 10, "layout": "fixture", "nextn": 0}

    def tick(self, cancels: set[str]) -> tuple[bool, list[Packet]]:
        for rid in cancels:
            self.seqs.pop(rid, None)
        packets = []
        if self.seqs:
            time.sleep(self.cfg.fixture_delay)
        for rid, (job, pos) in list(self.seqs.items()):
            try:
                p = self._step(job, pos)
            except Exception as exc:
                p = failed(rid, exc, True)
            if p.terminal:
                self.seqs.pop(rid)
            else:
                self.seqs[rid] = (job, pos + 1)
            packets.append(p)
        return bool(self.seqs), packets

    def _step(self, job: Job, pos: int) -> Packet:
        answer = "[fixture] DeepInfer transport OK."
        if self.server:
            ids = job.ids
            store = self.server.store
            match = store.match(ids, job.image_digest)
            prefix = store.prefix(ids, job.image_digest)
            rows = [hashlib.sha256(k).digest() for k in prefix.keys]
            for n in match.checkpoints:
                store.save(ids[:n], rows[: n // 128], b"test-state", job.image_digest)
            if job.params["max_tokens"] == 1:
                store.save(ids, rows, b"test-state", job.image_digest)
                return Packet(job.id, [ord(answer[0])], "length", len(ids), match.hit_tokens)
            ticket = self.server.stage(ids, rows, b"test-state", job.image_digest)
            return Packet(
                job.id, prompt_len=len(ids), cached=match.hit_tokens, handoff=json.dumps([ids, job.image_digest, ticket]).encode()
            )
        if self.client and not pos:
            ids, digest, ticket = json.loads(job.handoff)
            rows, state = self.client.fetch(ticket, ids, digest)
            if state != b"test-state" or rows != [hashlib.sha256(k).digest() for k in self.client.store.prefix(ids, digest).keys]:
                raise ValueError("Fixture KV verification failed")
            job.ids = ids
        finish = "length" if pos + 1 >= job.params["max_tokens"] else "stop" if pos + 1 == len(answer) else ""
        return Packet(job.id, [ord(answer[pos])], finish, len(job.ids))


def _watch_gateway() -> None:
    """A hard gateway crash must not leave a rank holding all device memory."""
    parent = mp.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)


def rank_main(cfg: Config, rank: int, commands: Queue, results: Connection, stop: Flag, idle_sync: Barrier, retired: Flag) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    threading.Thread(target=_watch_gateway, name="gateway-watch", daemon=True).start()
    stack = ExitStack()
    try:
        runner = (Native if cfg.backend == "native" else Fixture)(cfg, rank, stack)
        geometry = runner.geometry()
        if cfg.kv_shared_dir and cfg.split_engine:
            from .kv_shared import SharedKV

            link = runner.server or runner.client
            identity = f"{cfg.fingerprint()}/{geometry['layout']}/{geometry['block_size']}"
            path = Path(cfg.kv_shared_dir) / (hashlib.sha256(identity.encode()).hexdigest() + ".sqlite3")
            link.store.check_layout(geometry["block_bytes"], geometry["state_bytes"])
            link.store.shared = SharedKV(path, cfg.kv_shared_mb << 20)
            stack.callback(link.store.shared.close)
        depth = int(os.getenv("DEEPINFER_RANK_INBOX", "0"))
        inbox = _Inbox(commands, depth) if depth else commands
        if depth:
            stack.callback(inbox.close)
        active_limit = cfg.max_num_seqs
        if cfg.role == "prefill":
            active_limit = int(os.getenv("DEEPINFER_PREFILL_ACTIVE_LIMIT", "0")) or cfg.max_num_seqs
            if not 1 <= active_limit <= cfg.max_num_seqs:
                raise ValueError("Invalid prefill active limit")
        results.send((rank, "ready", geometry))
        pending = OrderedDict()
        # Wall time only. These counters never insert a device synchronization
        # and describe host-side work, including time waiting for other ranks.
        observe = isinstance(runner, Native) and os.getenv("DEEPINFER_SERVE_TIMING") == "1"
        if observe:
            from deepinfer.model_executor import eplb
            from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer

            runner.engine.rank_timing = runner.counters
            runner.engine.driver_worker.rank_timing = runner.counters
            if userbuffer.host_engram is not None:
                userbuffer.host_engram.rank_timing = runner.counters
        last = 0
        while True:
            if observe:
                begin = time.perf_counter_ns()
            cancels = set()
            for _ in range(64):
                try:
                    command = inbox.get_nowait()
                except queue.Empty:
                    break
                if isinstance(command, Job):
                    pending[command.id] = command
                elif isinstance(command, Release):
                    if runner.server:
                        runner.server.discard({"id": command.ticket_id})
                elif pending.pop(command, None) is None:
                    cancels.add(command)
            packets = []
            while pending and len(runner.seqs) + len(runner.receiving) < active_limit:
                rid, job = next(iter(pending.items()))
                try:
                    if not runner.accept(job):
                        break
                except Exception as exc:
                    LOG.warning("Request %s refused by rank %s: %s", rid, rank, type(exc).__name__)
                    packets.append(failed(rid, exc))
                pending.pop(rid)
            if observe:
                submitted = time.perf_counter_ns()
                active_before = len(runner.seqs)
            busy, produced = runner.tick(cancels)
            if observe and (busy or produced):
                finished = time.perf_counter_ns()
                runner.counters.update(
                    active_ticks=1,
                    active_before_tick=active_before,
                    pending_before_tick=len(pending),
                    full_before_ticks=int(active_before == active_limit),
                    empty_before_ticks=int(not active_before),
                    command_us=(submitted - begin) // 1000,
                    tick_us=(finished - submitted) // 1000,
                    output_events=sum(bool(p.tokens) for p in produced),
                    output_tokens=sum(len(p.tokens) for p in produced),
                )
            packets.extend(produced)
            if packets:
                results.send((rank, "tokens", packets))
            now = time.monotonic()
            if now - last >= 1:
                link = runner.server or runner.client
                stats = {"running": len(runner.seqs), "fetching": len(runner.receiving), "waiting": len(pending)}
                if isinstance(runner, Native):
                    stats.update(runner.counters)
                    if observe:
                        stats.update(_native_times(eplb.current()))
                    if runner.normal_cache is not None:
                        stats.update({"kv_" + k: v for k, v in runner.normal_cache.stats().items()})
                    stats.update(block_capacity=runner.capacity, reserved_blocks=sum(runner.reserved.values()))
                    if runner.decode_zos:
                        stats.update(retiring=len(runner.retiring), zos_pending=int(runner.inflight))
                if link:
                    stats.update({"kv_" + k: v for k, v in link.store.stats().items()})
                    stats.update({"transfer_" + k: v for k, v in link.stats().items()})
                results.send((rank, "status", stats))
                last = now
            if cfg.backend == "fixture":
                if stop.value:
                    break
                if not busy:
                    time.sleep(0.003)
            elif not busy:
                # has_unfinished_requests was a DP-wide MAX, so every peer
                # reaches the same idle point before making shutdown decisions.
                if rank == 0 and stop.value:
                    retired.value = 1
                idle_sync.wait(timeout=cfg.timeout)
                if retired.value:
                    break
                time.sleep(0.004)
    except BaseException:
        traceback.print_exc()
        try:
            results.send((rank, "fatal", None))
        finally:
            raise

    finally:
        # A native close can block on peer collectives. Send a failure signal
        # above BEFORE entering cleanup so the gateway can stop all ranks.
        stack.close()
