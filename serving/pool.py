# SPDX-License-Identifier: Apache-2.0
"""Bounded admission, per-stream flow control and supervision of a local EP group."""

from __future__ import annotations

import asyncio
import logging
import multiprocessing as mp
import queue
import tempfile
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from multiprocessing.connection import wait
from uuid import uuid4

from .config import Config
from .errors import ServiceError
from .placement import Capacity, capacities, contract
from .wire import Job, Packet, Release
from .worker import rank_main

LOG = logging.getLogger(__name__)


def _finish_feeders(threads: list, budget: float = 0.5) -> None:
    """Bound the total wait even if a dead reader left a feeder blocked."""
    end = time.monotonic() + budget
    for thread in threads:
        thread.join(timeout=max(0.0, end - time.monotonic()))


@dataclass(slots=True)
class Slot:
    rank: int
    queue: asyncio.Queue
    size: int
    terminal: bool = False


class RankPool:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.workers = []
        self.inputs = []
        self.outputs = []
        self.slots = {}
        self.sizes = 0
        self.loads = [0] * cfg.dp
        self.status = [{} for _ in range(cfg.dp)]
        self.geometry = [{} for _ in range(cfg.dp)]
        self.limits: list[Capacity] = []
        self.deployment_id: str | None = None
        self.pulses = [0.0] * cfg.dp
        self.online = set()
        self.broken = False
        self.stopping = False
        self.listener = None
        self.dropped = 0
        self.shared = None

    def ready(self) -> bool:
        return not self.broken and not self.stopping and len(self.online) == self.cfg.dp

    async def start(self) -> None:
        ctx = mp.get_context("spawn")
        # Single writer flags. A killed process waiting on multiprocessing.Event
        # can leave Condition.notify_all permanently waiting for its acknowledgement.
        self.stop = ctx.RawValue("b", 0)
        retired = ctx.RawValue("b", 0)
        barrier = ctx.Barrier(self.cfg.dp)
        worker_cfg = self.cfg
        if self.cfg.kv_shared_dir and self.cfg.split_engine:
            self.shared = tempfile.TemporaryDirectory(prefix="deepinfer-" + self.cfg.role + "-", dir=self.cfg.kv_shared_dir)
            worker_cfg = replace(self.cfg, kv_shared_dir=self.shared.name)
        for rank in range(self.cfg.dp):
            channel = ctx.Queue(maxsize=2 * (self.cfg.max_pending + self.cfg.max_num_seqs) + 32)
            self.inputs.append(channel)
            reader, writer = ctx.Pipe(duplex=False)
            self.outputs.append(reader)
            p = ctx.Process(
                target=rank_main,
                args=(worker_cfg, rank, channel, writer, self.stop, barrier, retired),
                name=f"deepinfer-{self.cfg.role}-{rank}",
            )
            p.start()
            writer.close()
            self.workers.append(p)
        self.listener = asyncio.create_task(self._listen())
        async with asyncio.timeout(self.cfg.startup_timeout):
            while not self.ready():
                if self.broken:
                    raise RuntimeError("Rank startup failed, see worker traceback")
                await asyncio.sleep(0.05)
        if self.cfg.standalone:
            # Apply the same admission accounting as the prefill-only proxy
            # against the actual per-rank geometry, without an HTTP status hop.
            pc = await asyncio.to_thread(contract, self.cfg)
            peer = {"geometry": self.geometry, "contract": pc, "loads": self.loads, "ranks": self.status}
            self.limits = capacities({"prefill": peer}, self.cfg.dp)
            self.deployment_id = uuid4().hex
        LOG.info("All %s %s ranks are ready", self.cfg.dp, self.cfg.role)

    def _abort(self, rid: str, slot: Slot) -> None:
        if slot.terminal:
            return
        slot.terminal = True
        try:
            self.inputs[slot.rank].put_nowait(rid)
        except queue.Full:
            # An unresponsive worker could keep processing orphaned requests.
            # Treat loss of cancellation delivery as a group-level failure.
            self._fail("Rank command backlog exceeded the reserved cancellation capacity")

    def release(self, rank: int, ticket_id: str) -> bool:
        if not self.ready() or self.cfg.role != "prefill" or self.cfg.standalone:
            return False
        try:
            self.inputs[rank].put_nowait(Release(ticket_id))
        except queue.Full:
            return False  # The stage TTL remains the fallback on notification loss.
        return True

    def _force(self, slot: Slot, packet: Packet) -> None:
        while not slot.queue.empty():
            slot.queue.get_nowait()
        slot.queue.put_nowait(packet)

    def _fail(self, reason: str) -> None:
        if self.broken:
            return
        LOG.error("%s", reason)
        self.broken = True
        self.stop.value = 1
        for rid, slot in self.slots.items():
            slot.terminal = True
            self._force(slot, Packet(rid, error=(503, "Engine group unavailable", "worker_error")))
        # A surviving peer may be blocked forever in a collective after a crash.
        for proc in self.workers:
            if proc.is_alive():
                proc.terminate()

    def _dispatch(self, rank: int, kind: str, value: list[Packet] | dict[str, int] | None) -> None:
        self.pulses[rank] = time.monotonic()
        if kind == "ready":
            self.geometry[rank] = value
            self.online.add(rank)
        elif kind == "fatal":
            self._fail(f"Rank {rank} has failed")
        elif kind == "status":
            self.status[rank] = value
        elif kind == "tokens":
            for packet in value:
                slot = self.slots.get(packet.id)
                if not slot or slot.terminal or slot.rank != rank:
                    continue
                if slot.queue.full():
                    self.dropped += 1
                    self._abort(packet.id, slot)
                    self._force(slot, Packet(packet.id, error=(503, "Stream backpressure limit reached", "slow_consumer")))
                else:
                    slot.terminal = packet.terminal
                    slot.queue.put_nowait(packet)

    def _read(self) -> list[tuple]:
        # One writer per pipe. A crashed rank cannot leave a partially written
        # shared queue frame blocking the surviving ranks. Round-robin draining
        # also prevents a busy peer from starving heartbeat delivery.
        batch = []
        for pipe in wait(self.outputs, timeout=0.25):
            for _ in range(8):
                try:
                    batch.append(pipe.recv())
                except (EOFError, OSError):
                    batch.append((self.outputs.index(pipe), "closed", None))
                    break
                if not pipe.poll():
                    break
        return batch

    async def _listen(self) -> None:
        try:
            while not self.broken:
                for rank, kind, data in await asyncio.to_thread(self._read):
                    if kind == "closed":
                        if not self.stopping:
                            self._fail(f"Rank {rank} lost its result pipe")
                        else:
                            self.outputs[rank].close()
                            return
                    else:
                        self._dispatch(rank, kind, data)
                if not self.stopping:
                    for rank, p in enumerate(self.workers):
                        if p.exitcode is not None:
                            self._fail(f"Rank {rank} exited with code {p.exitcode}")
                        if self.ready() and time.monotonic() - self.pulses[rank] > max(self.cfg.timeout, 30):
                            self._fail(f"No heartbeat from rank {rank}")
        except Exception:
            LOG.exception("Rank output channel failed")
            self._fail("Lost rank output channel")

    async def stream(self, rank: int, job: Job) -> AsyncIterator[Packet]:
        if not self.ready():
            raise ServiceError(503, "Rank group is unavailable", "not_ready")
        if self.cfg.standalone and (job.params.get("max_tokens") != 1 or job.handoff):
            raise ServiceError(400, "Standalone prefill requires max_tokens=1 without a handoff")
        if job.id in self.slots:
            raise ServiceError(409, "Request ID is already active", "duplicate_request")
        size = job.bytes
        if self.loads[rank] >= self.cfg.max_pending + self.cfg.max_num_seqs or size + self.sizes > self.cfg.queue_bytes_mb << 20:
            raise ServiceError(429, "Rank queue or memory limit reached", "overloaded")
        try:
            self.inputs[rank].put_nowait(job)
        except queue.Full as exc:
            raise ServiceError(429, "Command queue is full", "overloaded") from exc
        slot = Slot(rank, asyncio.Queue(self.cfg.stream_buffer), size)
        self.slots[job.id] = slot
        self.sizes += size
        self.loads[rank] += 1
        deadline = time.monotonic() + self.cfg.timeout
        try:
            while True:
                async with asyncio.timeout(deadline - time.monotonic()):
                    packet = await slot.queue.get()
                yield packet.check()
                if packet.terminal:
                    break
        except TimeoutError as exc:
            raise ServiceError(504, "Generation deadline exceeded", "timeout") from exc
        finally:
            self._abort(job.id, slot)
            self.slots.pop(job.id, None)
            self.sizes -= size
            self.loads[rank] -= 1

    def cancel(self, rid: str) -> bool:
        slot = self.slots.get(rid)
        if not slot:
            return False
        self._abort(rid, slot)
        self._force(slot, Packet(rid, error=(499, "Request cancelled", "cancelled")))
        return True

    async def close(self) -> None:
        self.stopping = True
        for rid in list(self.slots):
            self.cancel(rid)
        if hasattr(self, "stop"):
            self.stop.value = 1
        end = time.monotonic() + self.cfg.drain_timeout
        while any(p.is_alive() for p in self.workers) and time.monotonic() < end:
            await asyncio.sleep(0.05)
        for p in self.workers:
            if p.is_alive():
                p.kill()
            await asyncio.to_thread(p.join, 2)
            p.close()
        if self.listener:
            self.listener.cancel()
            await asyncio.gather(self.listener, return_exceptions=True)
        for pipe in self.outputs:
            pipe.close()
        # Release each spawn queue while the HTTP lifespan is still running.
        # Queue.close() alone keeps its three SemLocks alive as long as the
        # app references this pool. Uvicorn may re-raise SIGTERM on shutdown,
        # before Python's interpreter-exit finalizers have run.
        feeders = []
        while self.inputs:
            q = self.inputs.pop()
            # Queue.join_thread has no timeout. CPython's feeder holds two
            # semaphore references until it has consumed its close sentinel.
            feeder = getattr(q, "_thread", None)
            if feeder is not None and feeder.is_alive():
                feeders.append(feeder)
            q.cancel_join_thread()
            q.close()
            del q
        if feeders:
            await asyncio.to_thread(_finish_feeders, feeders)
        if self.shared is not None:
            await asyncio.to_thread(self.shared.cleanup)
            self.shared = None
