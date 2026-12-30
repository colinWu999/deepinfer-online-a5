# SPDX-License-Identifier: Apache-2.0
"""Synchronous DeepInfer PE/CE ownership with asynchronous KV pulls.

One instance per engine rank. Only the engine thread may call these methods.
The PE hands off the exact state after the last prompt row and a sampled token
which is not yet in KV. No device IDs, Python objects or pointers go on the wire.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import zlib
from concurrent.futures import Future
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from .errors import ServiceError
from .kv import HostRows, _rows
from .wire import PACK_THRESHOLD, encode, unpack_ids

if TYPE_CHECKING:
    from torch import Tensor

    from deepinfer._C.engine import SchedulerOutputs, Sequence
    from deepinfer.engine.llm_engine import LLMEngine
    from deepinfer.sampling_params import SamplingParams
    from deepinfer.worker.cache_engine import CacheEngine

    from .kv import DecodeRows
    from .kv_transfer import KVClient, KVServer

log = logging.getLogger(__name__)


def _json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sampling_key(params: SamplingParams) -> str:
    # The PE chooses a random seed if the caller did not supply one. Send it separately.
    fields = ("max_tokens", "ignore_eos", "first_n_token_no_eos", "top_k", "top_p", "temperature", "top_logprobs", "so_args")
    return hashlib.sha256(_json({field: getattr(params, field) for field in fields})).hexdigest()


def _cache_views(cache: CacheEngine) -> list[tuple]:
    """Describe actual per-layer ring views, independently of the local pool sizes.

    Alignment can hide a changed SWA or compressor window in two equally
    wide state rows. Only the first dimension counts local blocks or slots.
    """

    def describe(tensor: Tensor | None, base: Tensor) -> tuple | None:
        if tensor is None:
            return None
        offset = tensor.storage_offset() * tensor.element_size() - base.storage_offset() * base.element_size()
        return str(tensor.dtype), offset, tuple(tensor.shape[1:]), tensor.stride()[1:]

    return [
        (
            describe(layer.ica_cache, cache.gpu_blocks),
            describe(layer.ca_cache, cache.gpu_blocks),
            describe(layer.swa_cache, cache.gpu_states),
            describe(layer.ica_state, cache.gpu_states),
            describe(layer.ca_state, cache.gpu_states),
        )
        for layer in cache.gpu_cache.cache_list
    ]


def _layout(engine: LLMEngine, model_id: str) -> str:
    cfg = engine.cache_config
    cache = engine.driver_worker.cache_engine
    model = engine.model_config
    h = hashlib.sha256(
        _json(
            [
                "di-pd-v2",
                model_id,
                model.load_format,
                model.get_vocab_size(),
                engine.eos_id,
                model.use_compressed_tokenizer,
                engine.driver_worker.nextn,
                cfg.block_size,
                cfg.bytes_per_block,
                cfg.bytes_of_state_per_seqs,
                cache.kvcache_layout,
                _cache_views(cache),
            ]
        )
    )
    for path in (Path(model.model) / "config.json", Path(model.tokenizer) / "tokenizer.json"):
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


@dataclass
class _Prompt:
    ids: list[int] | NDArray[np.int32]
    image_digest: str
    checkpoints: set[int]
    host_rows: HostRows = ()


class _DeviceCache:
    """KV and full state rows owned by one driver, with the CP=1 layout."""

    def __init__(self, engine: LLMEngine) -> None:
        import torch

        self.torch = torch
        cache = engine.driver_worker.cache_engine
        self.blocks, self.states = cache.gpu_blocks, cache.gpu_states
        for tensor in (self.blocks, self.states):
            if tensor.ndim != 2 or tensor.shape[1] <= 0 or tensor.dtype != torch.uint8 or not tensor.is_contiguous():
                raise ValueError("Expected contiguous uint8 KV and recurrent state matrices")
        self.grain = engine.cache_config.block_size

    def _table(self, seq: Sequence, length: int) -> tuple[list[int], int]:
        table = seq.block_table
        count = (length + self.grain - 1) // self.grain
        if not (0 < count <= len(table) and len(set(table)) == len(table) and min(table) > 0 and max(table) < len(self.blocks)):
            raise ValueError("Invalid or incomplete local KV block table")
        if not 0 < seq.state_id < len(self.states):
            raise ValueError("Invalid local state slot")
        return table, count

    def _indices(self, ids: list[int]) -> Any:
        return self.torch.tensor(ids, dtype=self.torch.int64, device=self.blocks.device)

    def clear(self, seq: Sequence) -> None:
        # New rows may contain bytes left by an earlier request, including padding
        # and the unwritten portion of a partial final block. Never transmit those.
        table, _ = self._table(seq, seq.get_prompt_len())
        with self.torch.inference_mode():
            self.blocks.index_fill_(0, self._indices(table), 0)
            self.states[seq.state_id].zero_()

    def snapshot(self, seq: Sequence, length: int, retained: tuple[bytes, ...] = ()) -> tuple[Any, Any]:
        table, count = self._table(seq, length)
        if len(retained) >= count:
            raise ValueError("Snapshot must gather at least its last active block")
        with self.torch.inference_mode():
            blocks = self.blocks.index_select(0, self._indices(table[len(retained) : count]))
            # Unlike disk checkpoints we need both SWA regions and all compressor
            # rings. P and D have identical physical layouts, even on partial rows.
            state = self.states[seq.state_id].clone()
            if retained:
                # Only the suffix crosses the device boundary. Reuse owns
                # immutable Host bytes, including through subsequent eviction.
                return [*retained, *_rows(blocks)], state
            return blocks, state

    def restore(self, seq: Sequence, length: int, blocks: Any, state: Any) -> bool:
        """Restore into exclusive slots. Return whether the table was a single ascending run."""
        table, count = self._table(seq, length)
        if (
            blocks.shape != (count, self.blocks.shape[1])
            or state.shape != (self.states.shape[1],)
            or blocks.dtype != self.torch.uint8
            or state.dtype != self.torch.uint8
        ):
            raise ValueError("Unexpected imported KV or full state size")
        with self.torch.inference_mode():
            first = table[0]
            # The buddy allocator usually returns one ascending range. Verify
            # the entire table, not just its endpoints. Contiguous copies
            # avoid two host-to-device index transfers and a large scatter.
            contiguous = table == list(range(first, first + len(table)))
            if contiguous:
                self.blocks[first : first + count].copy_(blocks)
                if len(table) > count:
                    self.blocks[first + count : first + len(table)].zero_()
            else:
                indices = self._indices(table)
                if len(table) > count:
                    self.blocks.index_fill_(0, indices[count:], 0)
                self.blocks.index_copy_(0, indices[:count], blocks.to(self.blocks.device))
            self.states[seq.state_id].copy_(state)
            return contiguous


class NativePD:
    """Attach a PE or CE to the synchronous LLMEngine callbacks."""

    replay_tokens: int = 1

    def __init__(
        self,
        engine: LLMEngine,
        *,
        server: KVServer | None = None,
        client: KVClient | None = None,
        model_id: str,
        prefill_only_yoco: bool = False,
    ) -> None:
        from deepinfer import envs

        role = engine.engine_type.name
        if (role, server is not None, client is not None) not in (("PROMPT", True, False), ("COMPLETION", False, True)):
            raise ValueError("Supply a KV server for PROMPT or a KV client for COMPLETION")
        if engine.split_bridge is not None or engine.parallel_config.context_parallel_size != 1:
            raise ValueError("NativePD requires one owner per CP=1 rank")
        if (server is not None and envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING) or envs.DEEPINFER_PREFILL_STORE_EXTRA_STATE:
            raise ValueError("NativePD requires ZOS=0 on P and DEEPINFER_PREFILL_STORE_EXTRA_STATE=0 on both peers")
        if engine.cache_config.lookahead_tokens > 1:
            raise ValueError("NativePD requires at most one lookahead token")
        if prefill_only_yoco:
            if server is None or engine.yoco_prefill_truncation_mode != "compact" or engine.yoco_truncate_len != 140:
                raise ValueError("Prefill-only YoCo requires a PROMPT engine in compact mode with 140 retained tokens")
            self.replay_tokens = engine.yoco_truncate_len
        elif engine.yoco_prefill_truncation_mode != "off":
            raise ValueError("Split P/D requires YoCo off")
        if not model_id or not hasattr(engine.scheduler, "reserve_completion"):
            raise RuntimeError("Provide a model revision and rebuild the DeepInfer extension with split-engine bindings")
        self.engine = engine
        self.server, self.client = server, client
        self.decode_zos = bool(client is not None and envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING)
        self.store = (server or client).store
        # For traffic with long shared contexts and mostly unique tails, keep
        # periodic checkpoints instead of gathering every terminal KV snapshot.
        # Handoff and generated tokens are unaffected.
        self.periodic_only = os.getenv("DEEPINFER_KV_PERIODIC_ONLY", "0") == "1"
        if self.periodic_only and server is not None and not self.store.checkpoint_tokens:
            raise ValueError("Periodic retention requires a nonzero checkpoint interval")
        cfg = engine.cache_config
        if self.store.block_size != cfg.block_size:
            raise ValueError("KV store and engine block sizes differ")
        self.store.check_layout(cfg.bytes_per_block, cfg.bytes_of_state_per_seqs)
        # Separate both peer admission and persisted SharedKV namespaces even
        # if layer packing happens to produce identical row widths.
        self.layout = _layout(engine, model_id + ("/compact140/one-token" if prefill_only_yoco else ""))
        self.cache = _DeviceCache(engine)
        if self.cache.blocks.shape[1] != cfg.bytes_per_block or self.cache.states.shape[1] != cfg.bytes_of_state_per_seqs:
            raise ValueError("KV or state matrix disagrees with the advertised row size")
        if self.cache.blocks.device != self.cache.states.device:
            raise ValueError("KV and state matrices must reside on the same device")
        # Match the real accelerator selected by the engine (including NPU device index).
        self.store.device = str(self.cache.blocks.device)
        if client is not None:
            client.enable_device_hits()
        self.limit = engine.model_config.max_model_len
        self.vocab = engine.model_config.get_vocab_size()
        self._pending: dict[str, _Prompt] = {}
        self._ready: dict[str, tuple[bytes, dict] | Exception] = {}
        self._checkpoints: list[Sequence] = []
        self._active: set[str] = set()
        self._fetches: dict[str, tuple[bytes, Future[DecodeRows], dict]] = {}
        self._closed = False
        engine.split_bridge = self

    def _new(self, rid: str) -> None:
        if self._closed:
            raise RuntimeError("Bridge closed")
        if not rid or rid == "placeholder" or rid in self._pending or rid in self._ready or rid in self._active:
            raise ValueError("Missing, reserved or duplicate request ID")

    def _sequence(self, rid: str, user: str, ids: Any, params: SamplingParams | dict, mm: dict | None) -> Sequence:
        tokens = np.asarray(ids)
        if (
            tokens.ndim != 1
            or not 0 < tokens.size < self.limit
            or tokens.dtype.kind not in "iu"
            or tokens.min() < 0
            or tokens.max() >= self.vocab + (5 if self.client and mm is not None else 0)
        ):
            raise ValueError("Invalid prompt tokens or context length")
        seq = self.engine.add_request(user, rid, params, np.ascontiguousarray(tokens, dtype=np.int32), multi_modal_data=mm, enqueue=False)
        if seq is None or seq.is_finished() or (seq.so_matcher is not None and seq.so_matcher.is_aborted()):
            raise ValueError("Invalid prompt, image or structured-output grammar")
        if seq.get_prompt_len() + seq.sampling_params.max_tokens > self.limit:
            raise ValueError("Expanded prompt and completion exceed the model context")
        if seq.sampling_params.golden_token_ids:
            raise ValueError("Split requests do not support forced golden tokens")
        return seq

    def prefill(
        self,
        request_id: str,
        token_ids: Any,
        sampling_params: SamplingParams | dict,
        multi_modal_data: dict | None = None,
        user_id: str = "online",
        image_digest: str = "",
    ) -> Sequence:
        """Submit a PE request. Avoid placing preallocated hits behind unallocated work."""
        if self.server is None:
            raise RuntimeError("Not a prompt engine")
        self._new(request_id)
        if self.replay_tokens > 1:
            # Check before add_request: upstream silently disables scoring
            # when consumer rows are clipped, which would break scored echo.
            if isinstance(sampling_params, dict):
                maximum, scores = sampling_params.get("max_tokens"), sampling_params.get("prompt_logprobs")
            else:
                maximum, scores = sampling_params.max_tokens, sampling_params.prompt_logprobs
            if maximum != 1 or scores:
                raise ServiceError(400, "Prefill-only YoCo requires max_tokens=1 and does not support prompt_logprobs")
        mm = copy(multi_modal_data) if multi_modal_data else None
        if image_digest and mm is None:
            raise ValueError("Image digest supplied without images")
        if mm is not None:
            images = mm.get("image_bytes")
            if not images or self.engine.multi_modal_processor is None:
                raise ValueError("Missing image data or vision processor")
            if len(mm.get("image_sizes", ())) != len(images):
                raise ValueError("Expected one image size per image")
            image_token = self.engine.multi_modal_processor.mm_config.image_token_id
            if np.count_nonzero(np.asarray(token_ids) == image_token) != len(images):
                raise ValueError("Image placeholder count does not match the images")
            actual = hashlib.sha256(b"".join(hashlib.sha256(x).digest() for x in images)).hexdigest()
            if image_digest and image_digest != actual:
                raise ValueError("Mismatched image digest")
            image_digest = actual
        seq = self._sequence(request_id, user_id, token_ids, sampling_params, mm)
        # For text, _sequence validated and passed these exact IDs to the
        # engine. Own a stable copy for later checkpoints without converting
        # the C++ vector back into a Python list. Vision may expand the prompt.
        if mm is None and len(token_ids) >= PACK_THRESHOLD:
            ids = np.array(token_ids, dtype=np.int32, copy=True)
        else:
            ids = seq.data.get_token_ids()
        spans = mm["segment_input"].meta["image_spans"] if mm is not None else []
        scheduler = self.engine.scheduler
        # Pull only references here. Materializing a multi-GB accelerator copy
        # before the admission check would waste bandwidth on a queued request.
        # Prompt scores need logits for every position. An existing KV hit only
        # carries attention state, so computing the full prompt is mandatory.
        # _store_yoco_full_kv writes every compressed row, including on the
        # compact consumer layers. Their SWA rings, however, depend on the OLD
        # prompt length. Never read that history: replay from at or before
        # the NEW rectangle start so yoco_swa_visibility excludes all of it.
        match_start = perf_counter_ns()
        hit = (
            None
            if seq.sampling_params.prompt_logprobs
            else self.store.match(ids, image_digest, defer=True, replay_tokens=self.replay_tokens)
        )
        match_us = (perf_counter_ns() - match_start) // 1000
        if hit and hit.hit_tokens and hit.hit_tokens > len(ids) - self.replay_tokens:
            raise ValueError("KV restore would skip required prompt replay")
        # The full expanded prompt contains IMAGE_PAD sentinels. No split or
        # resume point may land inside an image.
        if any(size > self.engine.scheduler_config.max_num_batched_tokens for _, size in spans):
            raise ValueError("One image exceeds the prefill batch budget")

        def safe(pos: int) -> bool:
            return 0 < pos < len(ids) and not any(start < pos < start + size for start, size in spans)

        points = set()
        if hit and self.engine.scheduler_config.chunked_prefill:
            points.update(pos for pos in hit.checkpoints if safe(pos))
            seq.chunk_checkpoints = sorted(points)
        allocated = False
        try:
            # Multiple cache hits arriving together can reserve their own slots.
            # Leave enough room for older requests that still need allocation.
            # All V4.1 reservations acquire both a state slot and a block table.
            # Reading each full table via pybind copies hundreds of ints per waiter.
            if hit and safe(hit.hit_tokens) and all(q.state_id > 0 for q in scheduler.waiting) and scheduler.try_allocate_seq(seq):
                allocated = True
                dispatch_start = perf_counter_ns()
                contiguous = self.cache.restore(seq, hit.hit_tokens, *self.store.restore_prefix(hit, borrow_state=True))
                self.store.record_restore(contiguous, match_us, (perf_counter_ns() - dispatch_start) // 1000)
                seq.num_cached_tokens = seq.cached_hit_tokens = hit.hit_tokens
            self._pending[request_id] = _Prompt(ids, image_digest, points, hit.host_rows if allocated else ())
            if mm is not None:
                self.engine.multi_modal_processor.add(request_id, mm, num_cached_tokens=seq.num_cached_tokens)
            scheduler.add_sequence(seq)
        except BaseException:
            self._pending.pop(request_id, None)
            if mm is not None:
                self.engine.multi_modal_processor.abort([request_id])
            if allocated:
                scheduler.free_seq(seq)
            raise
        return seq

    def post_schedule(self, outputs: SchedulerOutputs) -> None:
        """Before forward, sanitize fresh slot padding. Track checkpoint ownership."""
        if self.client:
            for seq in outputs.finished_seqs + outputs.ignored_seqs:
                self._active.discard(seq.request_id)
            return
        for seq in outputs.ignored_seqs:
            self._pending.pop(seq.request_id, None)
        for seq in outputs.scheduled_seqs:
            prompt = self._pending[seq.request_id]
            if len(prompt.host_rows) * self.cache.grain > seq.num_cached_tokens:
                # A restarted or shortened sequence lost the covered rows.
                prompt.host_rows = ()
            if not seq.num_cached_tokens:
                self.cache.clear(seq)
            if seq.chunked_rest_len and prompt.checkpoints:
                self._checkpoints.append(seq)

    def _publish(self, seq: Sequence, prompt: _Prompt) -> tuple[bytes, dict]:
        if self.replay_tokens > 1:
            raise RuntimeError("Prefill-only YoCo cannot publish a decode handoff")
        if seq.num_cached_tokens != len(prompt.ids) or seq.get_len() != len(prompt.ids) + 1:
            raise ValueError("PE must commit exactly the prompt and one output token")
        if seq.so_status != (2 if seq.sampling_params.so_args is not None else 0):
            raise ValueError("Unexpected PE grammar state")
        cfg = self.engine.cache_config
        count = (seq.num_cached_tokens + cfg.block_size - 1) // cfg.block_size
        # Avoid the device gather for a request that cannot fit in the staging
        # pool. stage() still performs the atomic capacity check and reservation.
        self.server.check_capacity(count * cfg.bytes_per_block + cfg.bytes_of_state_per_seqs)
        retained = self.store.gather_prefix(prompt.host_rows, seq.num_cached_tokens)
        blocks, state = self.cache.snapshot(seq, seq.num_cached_tokens, retained)
        # The snapshot already contains the exact retained rows. Looking up
        # the prefix a second time could substitute a later request's data.
        ticket = self.server.stage(prompt.ids, blocks, state, prompt.image_digest, take_ownership=True)
        del blocks, state
        try:
            body = _json(
                {
                    "layout": self.layout,
                    "id": seq.request_id,
                    "ids": encode(zlib.compress(np.asarray(prompt.ids, "<i4").tobytes(), 1)),
                    "length": len(prompt.ids),
                    "images": prompt.image_digest,
                    "params": _sampling_key(seq.sampling_params),
                    "seed": seq.sampling_params.seq_seed,
                    "first": seq.last_output_token,
                    "hit": seq.cached_hit_tokens,
                    "ticket": ticket,
                }
            )
            return self.server.sign_header(body).encode("ascii") + body, ticket
        except BaseException:
            self.server.discard(ticket)
            raise

    def send_processed_prompts(self) -> None:
        """Called after the worker sample event and scheduler.process_outputs."""
        for seq in self._checkpoints:
            prompt = self._pending[seq.request_id]
            n = seq.num_cached_tokens
            if n in prompt.checkpoints and not seq.is_finished():
                try:
                    # Do not keep references to these potentially large temporary
                    # tensors when exporting the next sequence in the same batch.
                    # A completed checkpoint is itself a safe source for the
                    # next chunk, even if this request started entirely cold.
                    saved = self.store.save(
                        prompt.ids[:n],
                        *self.cache.snapshot(seq, n, self.store.gather_prefix(prompt.host_rows, n)),
                        prompt.image_digest,
                        track_host=True,
                    )
                    prompt.host_rows = saved or ()
                except Exception:
                    log.exception("Could not retain optional prompt checkpoint at %d", n)
        self._checkpoints.clear()
        scheduler = self.engine.scheduler
        for seq in scheduler.take_processed_prompts():
            rid = seq.request_id
            try:
                prompt = self._pending.pop(rid)
                if not seq.is_finished():
                    self._ready[rid] = self._publish(seq, prompt)
                elif (
                    seq.num_cached_tokens == len(prompt.ids)
                    and seq.get_len() == len(prompt.ids) + 1
                    and seq.so_status != -1
                    and str(seq.status).split(".")[-1] in {"FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED"}
                    and (not self.periodic_only or len(prompt.ids) % self.store.checkpoint_tokens == 0)
                    and self.store.can_retain_state(self.engine.cache_config.bytes_of_state_per_seqs)
                ):
                    # Even a one-token request can establish a new common-prefix
                    # boundary. Save it locally without allocating a D ticket.
                    try:
                        self.store.save(
                            prompt.ids,
                            *self.cache.snapshot(seq, len(prompt.ids), self.store.gather_prefix(prompt.host_rows, len(prompt.ids))),
                            prompt.image_digest,
                        )
                    except Exception:
                        log.exception("Could not retain optional terminal prompt checkpoint")
            except Exception as exc:
                # A transport capacity error must not stop the other ranks.
                self._ready[rid] = exc.with_traceback(None)
            finally:
                scheduler.free_seq(seq)

    def take(self, request_id: str) -> bytes | None:
        """Consume one handoff. Already terminal PE outputs need no decode request."""
        ready = self._ready.pop(request_id, None)
        if isinstance(ready, Exception):
            raise ready
        return ready[0] if ready else None

    def _header(self, rid: str, payload: bytes, *, metadata_only: bool = False) -> dict:
        if self.client is None or not 64 < len(payload) <= 4096 + 12 * self.limit:
            raise ValueError("Invalid handoff size or engine role")
        body = payload[64:]
        self.client.verify_header(body, payload[:64].decode("ascii"))
        data = json.loads(body)
        if data["id"] != rid or data["layout"] != self.layout:
            raise ValueError("Handoff ID or model/layout mismatch")
        ticket = data["ticket"]
        cfg = self.engine.cache_config
        if ticket["width"] != cfg.bytes_per_block or ticket["state"] != cfg.bytes_of_state_per_seqs:
            raise ValueError("Handoff row widths differ from this engine")
        if type(data["length"]) is not int or not 0 < data["length"] < self.limit:
            raise ValueError("Invalid prompt length")
        if metadata_only:
            return data
        ids = data["ids"] = unpack_ids(data["ids"], data["length"])
        if (
            len(ids) != data["length"]
            or not isinstance(data["images"], str)
            or any(type(i) is not int or not 0 <= i < self.vocab + (5 if data["images"] else 0) for i in ids)
            or type(data["first"]) is not int
            or not 0 <= data["first"] < self.vocab
            or type(data["seed"]) is not int
            or not 0 <= data["seed"] < 2**64
            or type(data["hit"]) is not int
            or not 0 <= data["hit"] < len(ids)
        ):
            raise ValueError("Invalid PE token, seed or prefix metadata")
        return data

    def decode_budget(self, request_id: str, payload: bytes, max_tokens: int) -> int:
        """Worst-case local blocks including draft rows and one allocator spare."""
        n = self._header(request_id, payload, metadata_only=True)["length"]
        if not 1 < max_tokens <= self.limit - n:
            raise ValueError("Invalid remaining decode budget")
        grain = self.engine.cache_config.block_size
        draft = self.engine.driver_worker.nextn
        inflight = draft + 1 if self.decode_zos else 0
        return (n + max_tokens + draft + inflight + grain - 1) // grain + 1

    def fetch_async(self, request_id: str, payload: bytes) -> Future[DecodeRows]:
        """Start the isolated KV pull. Poll .done() outside engine.step()."""
        self._new(request_id)
        data = self._header(request_id, payload)
        if request_id in self._fetches:
            raise ValueError("Duplicate CE fetch")
        future = self.client.fetch_async(data["ticket"], data["ids"], data["images"])
        self._fetches[request_id] = payload, future, data
        return future

    def resume(
        self,
        request_id: str,
        payload: bytes,
        sampling_params: SamplingParams | dict,
        user_id: str = "online",
        *,
        fetched: DecodeRows | None = None,
    ) -> Sequence:
        """Import one PE result. The caller emits seq.last_output_token only on success."""
        self._new(request_id)
        if request_id not in self._fetches:
            if fetched is not None:
                raise ValueError("Unknown or cancelled handoff")
            self.fetch_async(request_id, payload)
        expected, future, data = self._fetches[request_id]
        if expected != payload or (fetched is not None and (not future.done() or fetched is not future.result())):
            raise ValueError("Fetched KV belongs to another handoff")
        try:
            rows = future.result()
            params = copy(sampling_params)
            if isinstance(params, dict):
                params["seq_seed"] = data["seed"]
                params.pop("prompt_logprobs", None)
            else:
                params.seq_seed = data["seed"]
                params.prompt_logprobs = False
            # The empty mapping allows the PE's expanded sentinels through
            # add_request's vocabulary check. A CE has no image processor.
            seq = self._sequence(request_id, user_id, data["ids"], params, {} if data["images"] else None)
            seq.multi_modal_data = None
            if _sampling_key(seq.sampling_params) != data["params"]:
                raise ValueError("Sampling or grammar mismatch between PE and CE")
            if seq.so_matcher is not None:
                # The fresh CE matcher will consume last_output_token exactly
                # once in mask.update_so_status at the start of decode.
                seq.so_status = 2
            seq.cached_hit_tokens = data["hit"]
        except BaseException:
            self._fetches.pop(request_id, None)
            raise
        scheduler = self.engine.scheduler
        if not scheduler.reserve_completion(seq, data["first"]):
            # Do not pull a one-shot ticket twice on an admission retry.
            raise BufferError("Insufficient local KV or state slots for decode")
        self._fetches.pop(request_id, None)
        try:
            self.cache.restore(seq, len(data["ids"]), *self.client.as_tensors(*rows))
            scheduler.commit_completion(seq)
        except BaseException:
            scheduler.free_seq(seq)
            raise
        self._active.add(request_id)
        return seq

    def abort(self, request_id: str) -> None:
        """Cancel at a step boundary. Never release slots while a kernel can still read them."""
        pending = self._fetches.pop(request_id, None)
        if pending:
            pending[1].cancel()
        ready = self._ready.pop(request_id, None)
        if isinstance(ready, tuple):
            self.server.discard(ready[1])
        if request_id in self._pending or request_id in self._active:
            self.engine.abort_request(request_id)
            self.engine.scheduler.reap_split_request(request_id)
            self._pending.pop(request_id, None)
            self._active.discard(request_id)

    def close(self) -> None:
        """Release bridge-owned requests before the caller closes the engine and peers."""
        if self._closed:
            return
        if self.decode_zos:
            self.engine.flush_inflight_reqs()
            self.engine.deferred_release.release()
        for rid in self._active.union(self._fetches, self._pending, self._ready):
            self.abort(rid)
        self._checkpoints.clear()
        self.engine.split_bridge = None
        self._closed = True
