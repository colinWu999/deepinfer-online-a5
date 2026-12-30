# SPDX-License-Identifier: Apache-2.0
"""Public inference pipeline, shared by all supported API protocols."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from .api_stream import PacketText
from .cluster import Remote, Router, private_app
from .codec import Codec
from .config import Config
from .errors import ServiceError
from .pool import RankPool

LOG = logging.getLogger(__name__)


@dataclass
class Active:
    cancelled: bool = False
    waiter: asyncio.Task | None = None


class Gateway:
    def __init__(self, cfg: Config, backend: RankPool | Remote) -> None:
        self.cfg = cfg
        self.model = cfg.model if cfg.backend == "native" else cfg.model + "-fixture"
        self.backend = backend
        self.fast_sse = os.getenv("DEEPINFER_FAST_SSE") == "1"
        self.packet_delta = self.fast_sse and os.getenv("DEEPINFER_PACKET_DELTA") == "1"
        self.early_delta = self.packet_delta and os.getenv("DEEPINFER_EARLY_DELTA") == "1"
        self.codec = Codec(cfg)
        self.router = Router(cfg)
        self.active = {}
        self.registry = CollectorRegistry()
        options = {"registry": self.registry}
        self.finished = Counter("deepinfer_requests", "Completed sequences", ["outcome"], **options)
        self.tokens = Counter("deepinfer_tokens", "Tokens by stage", ["kind"], **options)
        self.gauge = Gauge("deepinfer_inflight", "Sequences including admission and encoding", **options)
        self.rank_gauge = Gauge("deepinfer_rank", "Per rank instantaneous counters and gauges", ["role", "rank", "field"], **options)
        buckets = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600)
        self.ttft = Histogram("deepinfer_first_token_seconds", "Admission through first returned token", buckets=buckets, **options)
        self.total = Histogram("deepinfer_duration_seconds", "End-to-end sequence duration", buckets=buckets, **options)
        self.accepting = False

    def ready(self) -> bool:
        return self.accepting and self.backend.ready()

    def metrics(self) -> str:
        if self.codec.tokenizer:
            self.rank_gauge.labels("gateway", "0", "tokenizer_cache_hit_tokens").set(self.codec.cache.hits)
            self.rank_gauge.labels("gateway", "0", "tokenizer_cache_bytes").set(self.codec.cache.used)
        stats = (
            self.backend.status
            if self.cfg.role == "proxy"
            else {self.cfg.role: {"ranks": self.backend.status, "loads": self.backend.loads}}
        )
        for role, group in stats.items():
            for i, data in enumerate(group["ranks"]):
                for field, value in {**data, "inflight": group["loads"][i]}.items():
                    self.rank_gauge.labels(role, str(i), field).set(value)
        return generate_latest(self.registry).decode()

    async def cancel(self, request_id: str) -> bool:
        item = self.active.get(request_id)
        if not item:
            return False
        item.cancelled = True
        if item.waiter:
            item.waiter.cancel()
        return True

    async def generate(self, request_id: str, body: dict, *, early_delta: bool = False) -> AsyncIterator[dict]:
        if not self.ready():
            raise ServiceError(503, "Inference workers are not ready", "not_ready")
        if len(self.active) >= (self.cfg.max_pending + self.cfg.max_num_seqs) * self.cfg.dp:
            self.finished.labels("rejected").inc()
            raise ServiceError(429, "All request slots are busy", "overloaded")
        if request_id in self.active:
            raise ServiceError(409, "Request already in progress", "duplicate_request")
        start = time.monotonic()
        deadline = start + self.cfg.timeout
        slot = self.active[request_id] = Active()
        self.gauge.inc()
        lease = None
        first = True
        outcome = "cancelled"
        try:
            async with asyncio.timeout(deadline - time.monotonic()):
                job, decoder = await asyncio.to_thread(self.codec.prepare, request_id, body)
            early_delta = self.early_delta and early_delta
            if slot.cancelled:
                raise ServiceError(499, "Cancelled", "cancelled")
            if self.cfg.standalone and job.params["max_tokens"] != 1:
                raise ServiceError(400, "Standalone prefill requires max_tokens=1")
            if self.cfg.routed:
                try:
                    slot.waiter = asyncio.current_task()
                    async with asyncio.timeout(deadline - time.monotonic()):
                        lease = await self.router.reserve(job, self.backend)
                except asyncio.CancelledError as exc:
                    if slot.cancelled:
                        raise ServiceError(499, "Cancelled", "cancelled") from exc
                    raise
                finally:
                    slot.waiter = None
            else:
                lease = self.router.acquire(job)
            stream = self.backend.stream(lease if self.cfg.role == "proxy" else lease.rank, job)
            async with aclosing(stream):
                while True:
                    if slot.cancelled:
                        raise ServiceError(499, "Cancelled", "cancelled")
                    # A stream can be advanced by different HTTP tasks. Never keep a
                    # timeout scope or task reference across a yield to the consumer.
                    async with asyncio.timeout(deadline - time.monotonic()):
                        slot.waiter = asyncio.create_task(anext(stream))
                        try:
                            packet = await slot.waiter
                        except asyncio.CancelledError as exc:
                            if slot.cancelled:
                                raise ServiceError(499, "Cancelled", "cancelled") from exc
                            raise
                        finally:
                            slot.waiter = None
                    if self.cfg.standalone:
                        if packet.handoff or not packet.finish or len(packet.tokens) != 1:
                            raise ServiceError(502, "Expected a single terminal prefill token", "worker_error")
                        lease.prefilled()
                    events = decoder.feed(packet, early_delta=early_delta)
                    if first:
                        if self.cfg.role == "normal" and packet.tokens:
                            lease.first_token()
                        self.ttft.observe(time.monotonic() - start)
                        self.tokens.labels("prompt").inc(packet.prompt_len)
                        self.tokens.labels("cached").inc(packet.cached)
                        first = False
                    # Even a nonterminal engine packet can contain a local stop.
                    merge = self.packet_delta and not packet.terminal and not decoder.finished
                    for index, event in enumerate(events):
                        if event.get("finish_reason"):
                            outcome = event["finish_reason"]
                            self.tokens.labels("generated").inc(event["usage"]["completion_tokens"])
                        elif self.fast_sse and len(event) == 1 and event.get("content"):
                            # Only coalesce adjacent plain text from this one
                            # completed decoder call. Never wait for a later
                            # packet, usage event, stream close or tool call.
                            following = events[index + 1] if index + 1 < len(events) else None
                            more = bool(following and len(following) == 1 and following.get("content"))
                            event = PacketText(event, more=more, merge=merge)
                        yield event
                    if decoder.finished:
                        return
        except TimeoutError as exc:
            outcome = "timeout"
            raise ServiceError(504, "Generation deadline exceeded", "timeout") from exc
        except ServiceError as exc:
            outcome = exc.code
            raise
        except StopAsyncIteration as exc:
            outcome = "worker_error"
            raise ServiceError(502, "Inference ended prematurely", "worker_error") from exc
        except Exception:
            outcome = "server_error"
            raise
        finally:
            if lease:
                lease.close()
            self.active.pop(request_id, None)
            self.gauge.dec()
            self.total.observe(time.monotonic() - start)
            self.finished.labels(outcome).inc()


def build_app(cfg: Config) -> FastAPI:
    cfg.validate()
    if cfg.backend == "fixture":
        LOG.warning("TEST FIXTURE ACTIVE: no weights and no model inference")
    backend = Remote(cfg) if cfg.role == "proxy" else RankPool(cfg)
    gateway = None if cfg.private else Gateway(cfg, backend)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            await backend.start()
            if gateway:
                gateway.accepting = True
            yield
        finally:
            if gateway:
                gateway.accepting = False
                for rid in list(gateway.active):
                    await gateway.cancel(rid)
            await backend.close()

    if cfg.private:
        return private_app(cfg, backend, lifespan)
    from .api import create_app

    store = None
    if cfg.responses_db or cfg.responses_url:
        from .responses_persistent import PersistentStore

        store = PersistentStore(cfg.responses_db or cfg.responses_url, cfg.model + "/" + cfg.fingerprint())
    return create_app(gateway, api_key=cfg.public_key, lifespan=lifespan, response_store=store)
