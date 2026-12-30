# SPDX-License-Identifier: Apache-2.0
"""Optional Ascend Engram lookup in host-resident, file-backed tables.

Preserve the model's hash kernel, global row numbering and raw FP8/UE8M0
bytes. Each process maps the same checkpoint files. The OS page cache
shares clean pages across local ranks. No hash result is reused across steps.

Only the rank's main thread allocates pinned storage or touches a device.
Eager execution rolls a window of CPU lookups. Decode graphs share one set
of fixed buffers per rank, filled outside capture and fenced across streams.
"""

from __future__ import annotations

import sys
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from functools import partial
from time import perf_counter_ns
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from deepinfer.model_executor.input_metadata import InputMetadata

Pair = tuple[torch.Tensor, torch.Tensor]
Upload = Callable[[Sequence[torch.Tensor]], Sequence[torch.Tensor]]


def require_host_mode(*, accelerator: str, workers: int, cp: int, skip_load: bool) -> None:
    if accelerator != "ascend" or cp != 1 or skip_load or sys.byteorder != "little":
        raise ValueError("Host Engram requires Ascend, CP1, little endian and a real HF checkpoint")
    _check_workers(workers)


def _check_workers(workers: int) -> None:
    if not 1 <= workers <= 8:
        raise ValueError("DEEPINFER_ENGRAM_HOST_WORKERS must be between 1 and 8 per rank")


class HostTable:
    """Views into safetensors storage. These must never be mutated, pinned or cloned in full."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor, rows: int, width: int) -> None:
        if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.float8_e8m0fnu:
            raise ValueError("Engram tables require F8_E4M3 weights and F8_E8M0 scales")
        if not all(t.device.type == "cpu" and t.ndim == 2 and t.is_contiguous() for t in (weight, scale)):
            raise ValueError("Expected contiguous 2D CPU tables")
        if width <= 0 or width % 128 or rows <= 0 or weight.size(0) < rows or weight.size(1) != width:
            raise ValueError("Invalid Engram table dimensions")
        if tuple(scale.shape) != (weight.size(0), width // 32):
            raise ValueError("Expected one UE8M0 byte per 32 weight bytes")
        self.rows = rows
        self.width = width
        self.data = weight[:rows].view(torch.uint8)
        self.scales = scale[:rows].view(torch.uint8)

    def allocate(self, count: int, entries: int, pinned: bool) -> Pair:
        data = torch.empty((count * entries, self.width), device="cpu", dtype=torch.uint8, pin_memory=pinned)
        # Ascend DeepEP returns SF strides (1, num_tokens), with two exponent
        # bytes packed into each int16. No CUDA TMA row padding on this path.
        sf = torch.empty((entries * self.width // 64, count), device="cpu", dtype=torch.int16, pin_memory=pinned)
        return data, sf

    @torch.inference_mode()
    def gather(self, indices: torch.Tensor, out: Pair) -> Pair:
        count, entries = indices.shape
        data, sf = out
        flat = indices.reshape(-1)
        if flat.numel() and (int(flat.min()) < -1 or int(flat.max()) >= self.rows):
            raise ValueError("Invalid global Engram row index")
        # TileKernels uses -1 for image positions. Do not let it wrap around
        # to the last vocabulary row; gate_fwd masks these positions.
        invalid = flat.eq(-1)
        selected = flat.masked_fill(invalid, 0)
        torch.index_select(self.data, 0, selected, out=data)
        scales = torch.index_select(self.scales, 0, selected)
        if invalid.any():
            data[invalid] = 0
            scales[invalid] = 127  # unit scale
        sf.copy_(scales.view(torch.int16).view(count, entries * self.width // 64).mT)
        return data.view(count, entries * self.width), sf


def _drain(tasks: Sequence[Future[Pair]]) -> None:
    # Cancel queued work and wait for running CPU readers/writers before releasing their tables/slots.
    running = [f for f in tasks if not f.cancel()]
    if running:
        wait(running)


class HostEngram:
    """Per-rank owner. One forward at a time, including graph input preparation."""

    def __init__(self, layers: Sequence[tuple[int, HostTable]], upload: Upload, *, pinned: bool = True, workers: int = 2) -> None:
        _check_workers(workers)
        self.ids = [key for key, _ in layers]
        if not layers or len(set(self.ids)) != len(self.ids) or any(not isinstance(t, HostTable) for _, t in layers):
            raise ValueError("Host Engram requires one loaded table per layer")
        # Kernel output follows configuration order; the decoder consumes layers in model order.
        self.order = sorted(range(len(self.ids)), key=self.ids.__getitem__)
        self.tables = [table for _, table in layers]
        self.upload = upload
        self.pinned = pinned
        self.workers = min(workers, len(layers))
        self.executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="engram-cpu")
        self._lock = threading.RLock()
        self._lookup: _Lookup | None = None
        self._graph: _GraphBuffers | None = None
        self._in_graph = False
        self.rank_timing: Counter[str] | None = None

    def _check_idle(self) -> None:
        if not self.tables:
            raise RuntimeError("Host Engram already destroyed")
        if self._lookup is not None or self._in_graph:
            raise RuntimeError("Previous Host Engram step has not finished")

    def _readback(self, hashes: torch.Tensor) -> torch.Tensor:
        if hashes.dim() != 3 or hashes.size(0) != len(self.tables) or hashes.dtype != torch.int32 or min(hashes.shape[1:]) <= 0:
            raise ValueError("Expected int32 Engram hashes [layers, tokens, entries]")
        # Snapshot even CPU inputs. A subsequent batch must not change the in-flight lookup.
        return hashes.to("cpu", non_blocking=False, copy=True).contiguous()

    def fetch(self, hashes: torch.Tensor) -> list[Callable[[], Pair]]:
        """Start eager prefetch before the guarded kernel launch."""
        with self._lock:
            self._check_idle()
            timing = self.rank_timing
            start = perf_counter_ns() if timing is not None else 0
            host_rows = self._readback(hashes)
            copied = perf_counter_ns() if timing is not None else 0
            lookup = _Lookup(self, host_rows)
            self._lookup = lookup
            try:
                lookup.fill()
                if timing is not None:
                    # Includes preceding work queued on this stream, not pure DMA.
                    timing.update(
                        engram_batches=1,
                        engram_rows=hashes.size(1),
                        engram_readback_us=(copied - start) // 1000,
                        engram_submit_us=(perf_counter_ns() - copied) // 1000,
                    )
                return [partial(lookup.consume, i) for i in range(len(self.tables))]
            except BaseException:
                self.cancel_pending()
                raise

    def cancel_pending(self) -> None:
        """Retire any unconsumed eager hooks, including after a failed model call."""
        with self._lock:
            if self._lookup is not None:
                _drain(list(self._lookup.pending.values()))
                self._lookup.pending.clear()
                self._lookup = None

    def reserve_graph(self, capacity: int, entries: int, device: torch.device) -> None:
        """Reserve once, before KV memory profiling. All captured batch sizes reuse these allocations."""
        with self._lock:
            self._check_idle()
            if self._graph is not None:
                raise RuntimeError("Host Engram graph addresses already reserved")
            self._graph = _GraphBuffers(self.tables, capacity, entries, device, self.pinned)

    @contextmanager
    def graph_inputs(
        self, source: InputMetadata, hash_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor], *, bind: bool = False
    ) -> Iterator[dict[int, Callable[[], Pair]] | None]:
        # Use *source*, not the tensors consumed by the captured forward. Without ZOS the H2D
        # metadata copy lives INSIDE the graph, so those tensors still describe the last step.
        # With ZOS, source already contains the current remapped, speculative device rows.
        with self._lock:
            self._check_idle()
            if self._graph is None or source.is_prompt or source.ngram_token_ids is None:
                raise RuntimeError("Host Engram graph needs prepared decode token windows")
            device = self._graph.device[0][0].device
            ids = source.ngram_token_ids.to(device=device, non_blocking=True)
            mask = getattr(source, "images_seq_mask", None)
            if mask is not None:
                mask = mask.to(device=device, non_blocking=True)
            hashes = hash_fn(ids, mask)
            if hashes.ndim != 3 or hashes.size(1) != ids.size(0):
                raise ValueError("Hash count does not match the padded graph input")
            with self.graph_step(hashes, bind=bind) as hooks:
                yield hooks

    @contextmanager
    def graph_step(self, hashes: torch.Tensor, *, bind: bool = False) -> Iterator[dict[int, Callable[[], Pair]] | None]:
        """Populate before replay and fence the fixed slots after the graph has enqueued its reads."""
        with self._lock:
            self._check_idle()
            buffers = self._graph
            if buffers is None:
                raise RuntimeError("Reserve Host Engram graph inputs before use")
            buffers.validate(hashes)
            self._in_graph = True
            try:
                # Wait on this producer stream if the preceding launch was on a different one.
                # The following blocking D2H also fences host staging reuse. No device-wide sync.
                buffers.wait_for_reads()
                rows = self._readback(hashes)
                self._populate(buffers, rows)
                yield buffers.hooks(self.ids, rows.size(1)) if bind else None
            finally:
                try:
                    buffers.record_reads()
                finally:
                    self._in_graph = False

    def _populate(self, buffers: _GraphBuffers, rows: torch.Tensor) -> None:
        # Submit later layers before looking up the first layer on the calling thread.
        # CPU workers write disjoint, preallocated slices. Only the caller submits H2D.
        pending: dict[int, Future[Pair]] = {}
        first, *later = self.order
        count = rows.size(1)
        try:
            for i in later:
                pending[i] = self.executor.submit(self.tables[i].gather, rows[i], buffers.staging(i, count))
            pair = self.tables[first].gather(rows[first], buffers.staging(first, count))
            buffers.copy(first, count, pair)
            for i in later:
                buffers.copy(i, count, pending[i].result())
                del pending[i]
        finally:
            _drain(list(pending.values()))

    def destroy(self) -> None:
        with self._lock:
            if self._in_graph:
                raise RuntimeError("Cannot destroy Host Engram during graph replay")
            self.cancel_pending()
            self.executor.shutdown(wait=True, cancel_futures=True)
            if self._graph is not None:
                self._graph.close()
                self._graph = None
            self.tables.clear()


class _Lookup:
    """Bounded eager lookahead. The copy-stream allocator owns staging lifetime after upload."""

    def __init__(self, owner: HostEngram, hashes: torch.Tensor) -> None:
        self.owner = owner
        self.hashes = hashes
        self.remaining = iter(owner.order)
        self.pending: dict[int, Future[Pair]] = {}

    def fill(self) -> None:
        while len(self.pending) < self.owner.workers:
            index = next(self.remaining, None)
            if index is None:
                break
            rows = self.hashes[index]
            table = self.owner.tables[index]
            out = table.allocate(rows.size(0), rows.size(1), self.owner.pinned)
            self.pending[index] = self.owner.executor.submit(table.gather, rows, out)

    def consume(self, index: int) -> Pair:
        with self.owner._lock:
            if self.owner._lookup is not self or next(iter(self.pending), None) != index:
                raise RuntimeError("Engram hooks must run exactly once in decoder layer order")
            try:
                timing = self.owner.rank_timing
                start = perf_counter_ns() if timing is not None else 0
                pair = self.pending[index].result()
                ready = perf_counter_ns() if timing is not None else 0
                del self.pending[index]
                self.fill()
                submitted = perf_counter_ns() if timing is not None else 0
                data, sf = self.owner.upload(pair)
                if timing is not None:
                    # The CPU gather may already have overlapped earlier layers.
                    # Count only the exposed wait and H2D submission wall time.
                    timing.update(
                        engram_layers=1,
                        engram_wait_us=(ready - start) // 1000,
                        engram_submit_us=(submitted - ready) // 1000,
                        engram_upload_us=(perf_counter_ns() - submitted) // 1000,
                    )
                if not self.pending:
                    self.owner._lookup = None
                return data.view(torch.float8_e4m3fn), sf.mT
            except BaseException:
                self.owner.cancel_pending()
                raise


def _fixed_pair(pair: Pair) -> Pair:
    return pair


class _GraphBuffers:
    """One reusable staging/device pair per layer. No captured tensor is resized or replaced."""

    def __init__(self, tables: Sequence[HostTable], capacity: int, entries: int, device: torch.device, pinned: bool) -> None:
        if capacity <= 0 or entries <= 0:
            raise ValueError("Invalid Host Engram graph shape")
        self.capacity = capacity
        self.entries = entries
        self.host = [t.allocate(capacity, entries, pinned) for t in tables]
        self.device = [
            (
                torch.empty((capacity, entries * t.width), dtype=torch.uint8, device=device),
                torch.empty((capacity * entries * t.width // 64,), dtype=torch.int16, device=device),
            )
            for t in tables
        ]
        self.last_read = torch.cuda.Event() if self.device[0][0].device.type != "cpu" else None
        self.recorded = False

    def validate(self, hashes: torch.Tensor) -> None:
        if hashes.ndim != 3 or not 0 < hashes.size(1) <= self.capacity or hashes.size(2) != self.entries:
            raise ValueError("Host Engram graph input does not match reserved shape")
        if hashes.device != self.device[0][0].device:
            raise ValueError("Hash producer and Host Engram graph must use the same device")

    def staging(self, i: int, count: int) -> Pair:
        data, sf = self.host[i]
        # Reshape a contiguous prefix, not sf[:, :count]. The latter would retain the maximum
        # bucket's row stride, breaking the (1, count) packed scale layout required by DeepGEMM.
        return data[: count * self.entries], sf.view(-1)[: count * sf.size(0)].view(sf.size(0), count)

    def _destination(self, i: int, count: int) -> Pair:
        data, sf = self.device[i]
        packs = data.size(1) // 64
        return data[:count], sf[: count * packs].view(packs, count)

    def copy(self, i: int, count: int, pair: Pair) -> None:
        data, sf = self._destination(i, count)
        data.copy_(pair[0], non_blocking=True)
        sf.copy_(pair[1], non_blocking=True)

    def hooks(self, ids: Sequence[int], count: int) -> dict[int, Callable[[], Pair]]:
        result = {}
        for i, layer in enumerate(ids):
            data, sf = self._destination(i, count)
            result[layer] = partial(_fixed_pair, (data.view(torch.float8_e4m3fn), sf.mT))
        return result

    def wait_for_reads(self) -> None:
        if self.last_read is not None and self.recorded:
            self.last_read.wait()

    def record_reads(self) -> None:
        if self.last_read is not None:
            self.last_read.record()
            self.recorded = True

    def close(self) -> None:
        if self.last_read is not None and self.recorded:
            self.last_read.synchronize()
