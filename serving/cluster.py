"""Control plane for paired prefill/decode ranks. All tensor traffic uses kv_transfer."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
from collections import OrderedDict
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, aclosing, suppress
from typing import TYPE_CHECKING, Literal, TypedDict
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from .config import Config
from .errors import ServiceError
from .placement import Capacity, Cost, capacities, contract
from .wire import Job, Packet

if TYPE_CHECKING:
    from .pool import RankPool


class PeerStatus(TypedDict):
    ready: bool
    instance: str
    fingerprint: str
    role: str
    ranks: list[dict[str, int | float]]
    loads: list[int]
    dropped: int
    contract: dict
    geometry: list[dict]


LOG = logging.getLogger(__name__)


class Router:
    """Cache location is a routing hint only. The KV store proves actual reuse."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.p = [0] * cfg.dp
        self.d = [0] * cfg.dp
        self.tokens = [0] * cfg.dp
        self.p_blocks = [0] * cfg.dp
        self.d_blocks = [0] * cfg.dp
        self.staged = [0] * cfg.dp
        self.decodes = [0] * cfg.dp
        self.changed = asyncio.Event()
        self.waiting_bytes = 0
        self.cursor = 0
        # When many ranks hold the same hot prefix, a single last-owner
        # hint can starve idle replicas. Balance by live load in that mode.
        # This never changes a rank's KV lookup or cache-hit accounting.
        self.use_affinity = not cfg.standalone or os.getenv("DEEPINFER_PREFILL_AFFINITY", "1") != "0"
        self.affinity: OrderedDict[bytes, int] = OrderedDict()
        self.normal_affinity = (
            cfg.role == "normal"
            and cfg.checkpoint_tokens > 0
            and os.getenv("DEEPINFER_NORMAL_PREFIX_CACHE") == "1"
            and os.getenv("DEEPINFER_NORMAL_AFFINITY", "1") == "1"
        )
        self.replicas: OrderedDict[bytes, set[int]] = OrderedDict()

    def _normal_key(self, job: Job) -> bytes | None:
        # A routing hint only. The rank still validates KV rows and full
        # recurrent state and replays the necessary SWA/DFlash history.
        n = self.cfg.checkpoint_tokens
        if not self.normal_affinity or len(job.ids) < n or job.images:
            return None
        if job.params.get("prompt_logprobs") or job.params.get("so_args") is not None or job.params.get("golden_token_ids"):
            return None
        return hashlib.sha256(np.asarray(job.ids[:n], dtype="<i4")).digest()

    @staticmethod
    def hints(job: Job) -> list[bytes]:
        raw = memoryview(np.asarray(job.ids, "<i4")).cast("B")
        if len(raw) < 512:
            return []
        # Keep full-prefix coverage and 96-bit hints. SHA-256 uses hardware
        # acceleration on common hosts. Only the store determines KV reuse.
        base = hashlib.sha256(job.image_digest.encode())
        start = 0
        keys = []
        for stop in (512, 8192, 65536, 262144, len(raw) // 512 * 512):
            if start < stop <= len(raw):
                base.update(raw[start:stop])
                keys.append(base.digest()[:12])
                start = stop
        return keys

    async def reserve(self, job: Job, remote: Remote | RankPool) -> Lease:
        """Queue before P computes. A staged ticket must not wait for D slots."""
        size = job.bytes
        if size + self.waiting_bytes > self.cfg.queue_bytes_mb << 20:
            raise ServiceError(429, "Proxy admission memory budget exceeded", "overloaded")
        self.waiting_bytes += size
        try:
            hints = self.hints(job) if self.use_affinity else []
            while remote.ready():
                self.changed.clear()
                try:
                    return self.acquire(job, remote.limits, hints)
                except ServiceError as exc:
                    if exc.status_code != 429:
                        raise
                # Existing leases wake all waiters as soon as a slot, transfer
                # reservation or block budget is returned. Recheck peer health too.
                with suppress(TimeoutError):
                    await asyncio.wait_for(self.changed.wait(), 2.0)
            raise ServiceError(503, "P/D group is unavailable", "not_ready")
        finally:
            self.waiting_bytes -= size

    def acquire(self, job: Job, limits: list[Capacity] | None = None, hints: list[bytes] | None = None) -> Lease:
        key = self._normal_key(job)
        replicas = self.replicas.get(key) if key is not None else None
        if not self.cfg.routed or not self.use_affinity:
            hints = []
        elif hints is None:
            hints = self.hints(job)
        size = len(job.ids) + job.params["max_tokens"]
        cap = self.cfg.max_num_seqs + self.cfg.max_pending
        eligible = [i for i in range(self.cfg.dp) if max(self.d[i], self.p[i]) < cap]
        if limits:
            costs = [limit.cost(job, self.cfg.max_model_len) for limit in limits]
            if not any(limit.fits(cost) for limit, cost in zip(limits, costs, strict=True)):
                raise ServiceError(503, "Request exceeds per-rank KV or transfer budget", "insufficient_capacity")
            eligible = [
                i
                for i in eligible
                if self.p[i] < limits[i].p_seqs
                and (not costs[i].d or self.decodes[i] < limits[i].d_seqs)
                and self.p_blocks[i] + costs[i].p <= limits[i].p_blocks
                and self.d_blocks[i] + costs[i].d <= limits[i].d_blocks
                and self.staged[i] + costs[i].stage <= limits[i].stage_bytes
            ]
        if not eligible:
            raise ServiceError(429, "All ranks are at capacity", "overloaded")
        preferred = next((self.affinity[k] for k in reversed(hints) if k in self.affinity), None)

        def score(i: int) -> tuple[float, int, int]:
            weight = self.d[i] + 0.65 * self.p[i] + self.tokens[i] / self.cfg.max_model_len
            if i == preferred and self.cfg.routed:
                weight -= min(2.5, 0.25 + size / 8192)
            # Prefer a known replica on load ties. A busy rank must never
            # accumulate a queue while another is idle.
            return weight, int(bool(replicas) and i not in replicas), (i - self.cursor) % self.cfg.dp

        rank = min(eligible, key=score)
        self.cursor = (rank + 1) % self.cfg.dp
        self.d[rank] += 1
        self.tokens[rank] += size
        if self.cfg.routed:
            self.p[rank] += 1
        cost = costs[rank] if limits else Cost()
        self.p_blocks[rank] += cost.p
        self.d_blocks[rank] += cost.d
        self.decodes[rank] += int(cost.d > 0)
        self.staged[rank] += cost.stage
        return Lease(self, rank, size, hints, cost, key)


class Lease:
    def __init__(self, router: Router, rank: int, size: int, hints: list[bytes], cost: Cost, normal_key: bytes | None = None) -> None:
        self.router, self.rank, self.size, self.hints = router, rank, size, hints
        self.prefilling = router.cfg.routed
        self.closed = False
        self.cost = cost
        self.pending_stage = cost.stage
        self.normal_key = normal_key

    def first_token(self) -> None:
        """Learn a NORMAL replica only after successful prefill."""
        key = self.normal_key
        if self.closed or key is None:
            return
        self.normal_key = None
        replicas = self.router.replicas
        replicas.setdefault(key, set()).add(self.rank)
        replicas.move_to_end(key)
        if len(replicas) > 4096:
            replicas.popitem(last=False)

    def restored(self) -> None:
        if self.pending_stage:
            self.router.staged[self.rank] -= self.pending_stage
            self.pending_stage = 0
            self.router.changed.set()

    def prefilled(self, remember: bool = True) -> None:
        if self.prefilling:
            self.prefilling = False
            self.router.p[self.rank] -= 1
            self.router.p_blocks[self.rank] -= self.cost.p
            self.router.changed.set()
            if remember:
                cache = self.router.affinity
                for key in self.hints:
                    cache[key] = self.rank
                    cache.move_to_end(key)
                    if len(cache) > 16384:
                        cache.popitem(last=False)

    def close(self) -> None:
        if not self.closed:
            self.prefilled(False)
            self.restored()
            self.router.d_blocks[self.rank] -= self.cost.d
            self.router.decodes[self.rank] -= int(self.cost.d > 0)
            self.router.changed.set()
            self.router.d[self.rank] -= 1
            self.router.tokens[self.rank] -= self.size
            self.closed = True


class Remote:
    """Proxy to two private nodes. Never retry a partial stream or a consumed ticket."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.fingerprint = cfg.fingerprint()
        nodes = ("prefill",) if cfg.prefill_only else ("prefill", "decode")
        self.urls = {name: getattr(cfg, name + "_url").rstrip("/") for name in nodes}
        self.local = {name: urlsplit(url).hostname in {"127.0.0.1", "::1"} for name, url in self.urls.items()}
        self.healthy = False
        self.last_error = ""
        self.status: dict[str, PeerStatus] = {}
        self.limits: list[Capacity] = []
        self.monitor: asyncio.Task[None] | None = None
        self.client: httpx.AsyncClient | None = None

    async def start(self) -> None:
        connections = self.cfg.dp * (self.cfg.max_pending + self.cfg.max_num_seqs) + 16
        self.client = httpx.AsyncClient(
            headers={"Authorization": "Bearer " + self.cfg.secret},
            timeout=httpx.Timeout(self.cfg.timeout, connect=5, pool=3),
            # Keep a full wave of busy ranks reusable, with room for health checks.
            limits=httpx.Limits(max_connections=connections, max_keepalive_connections=min(connections, 272), keepalive_expiry=5),
            trust_env=False,
        )
        await self._probe()
        self.monitor = asyncio.create_task(self._poll())

    async def _probe(self) -> None:
        async def status(name: str, url: str) -> PeerStatus:
            r = await self.client.get(url + "/internal/status", timeout=3)
            r.raise_for_status()
            d = r.json()
            if not d["ready"] or d["role"] != name or d["fingerprint"] != self.fingerprint:
                raise ValueError(f"{name} role, deployment fingerprint or readiness mismatch")
            return d

        try:
            states = await asyncio.gather(*(status(k, v) for k, v in self.urls.items()))
            peers = dict(zip(self.urls, states, strict=True))
            self.limits = capacities(peers, self.cfg.dp)
            self.status = peers
            self.healthy = True
            self.last_error = ""
        except (ValueError, TypeError, KeyError, httpx.HTTPError) as exc:
            detail = f"{type(exc).__name__} · {exc}"
            if detail != self.last_error:
                LOG.warning("Waiting for compatible P/D nodes: %s", detail)
            self.last_error = detail
            self.healthy = False

    async def _poll(self) -> None:
        while True:
            await asyncio.sleep(2)
            await self._probe()

    def ready(self) -> bool:
        return self.healthy and self.monitor is not None and not self.monitor.done()

    @property
    def deployment_id(self) -> str:
        # A public probe must refer to these exact running peers, even when
        # another proxy on this host happens to use the same model revision.
        ids = [self.status[name]["instance"] for name in self.urls]
        return hashlib.sha256("/".join(ids).encode()).hexdigest()

    async def close(self) -> None:
        if self.monitor:
            self.monitor.cancel()
            await asyncio.gather(self.monitor, return_exceptions=True)
        if self.client:
            await self.client.aclose()

    async def _call(self, node: Literal["prefill", "decode"], rank: int, job: Job) -> AsyncGenerator[Packet]:
        url = self.urls[node] + "/internal/generate"
        body = await asyncio.to_thread(lambda: json.dumps(job.remote(local=self.local[node]), separators=(",", ":")).encode())
        headers = {"X-PD-Rank": str(rank), "X-Model-Fingerprint": self.fingerprint, "content-type": "application/json"}
        try:
            async with self.client.stream("POST", url, headers=headers, content=body) as r:
                if r.status_code != 200:
                    raise ServiceError(503 if r.status_code != 429 else 429, f"{node} rejected request", "peer_error")
                terminal = None
                async for line in r.aiter_lines():
                    if not line:
                        continue
                    if terminal is not None:
                        raise ServiceError(502, f"{node} sent data after its final packet", "peer_error")
                    packet = Packet.parse(line)
                    if job.id != packet.id:
                        raise ServiceError(502, "Peer returned another request ID", "peer_error")
                    if packet.terminal:
                        # Consumers close the generator immediately on this packet.
                        # Read HTTP EndOfMessage first so the socket is reusable.
                        terminal = packet
                    elif node == "prefill":
                        raise ServiceError(502, "Expected a single prefill result", "peer_error")
                    else:
                        yield packet.check()
                if terminal is None:
                    raise ServiceError(502, f"{node} stream ended early", "peer_error")
            yield terminal.check()
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            LOG.warning("Internal %s request failed on rank %s (%s)", node, rank, type(exc).__name__)
            raise ServiceError(502, f"{node} control connection failed", "peer_error") from exc

    async def stream(self, lease: Lease, job: Job) -> AsyncGenerator[Packet]:
        if self.cfg.prefill_only and job.params["max_tokens"] != 1:
            raise ServiceError(400, "This prefill-only proxy requires max_tokens=1", "invalid_request_error")
        async with aclosing(self._call("prefill", lease.rank, job)) as prefill:
            first = await anext(prefill)
        lease.prefilled(bool(first.handoff or first.finish))
        if first.finish:
            yield first
            return
        if self.cfg.prefill_only or not first.handoff:
            raise ServiceError(502, "Missing P/D transfer ticket", "peer_error")
        # The authenticated handoff already contains the expanded input IDs.
        # D receives neither the original user messages nor image bytes.
        resume = Job(job.id, [], job.params, handoff=first.handoff)
        resumed = False
        try:
            async with aclosing(self._call("decode", lease.rank, resume)) as decode:
                async for packet in decode:
                    if packet.handoff or packet.prompt_len != first.prompt_len:
                        raise ServiceError(502, "Mismatched decode continuation", "peer_error")
                    if not resumed:
                        if len(packet.tokens) != 1 or packet.scores:
                            raise ServiceError(502, "Invalid first token after resume", "peer_error")
                        packet.scores, packet.prompt_scores = first.scores, first.prompt_scores
                        resumed = True
                        lease.restored()
                    packet.cached = first.cached
                    yield packet
        finally:
            if not resumed and self.client and not self.client.is_closed:
                # A down or overloaded D may never claim its single-use ticket.
                # Best effort, bounded. P also expires unclaimed tickets on a timer.
                try:
                    ticket = json.loads(first.handoff)[2] if self.cfg.backend == "fixture" else json.loads(first.handoff[64:])["ticket"]
                    r = await self.client.post(
                        self.urls["prefill"] + "/internal/release", json={"rank": lease.rank, "ticket_id": ticket["id"]}, timeout=1.0
                    )
                    r.raise_for_status()
                except (TypeError, ValueError, KeyError, IndexError, httpx.HTTPError):
                    LOG.warning("Unacknowledged P ticket will use TTL cleanup")


def private_app(cfg: Config, pool: RankPool, lifespan: Callable[[FastAPI], AbstractAsyncContextManager[None]]) -> FastAPI:
    from .api import Boundary, ParsedRoute, Stream

    app = FastAPI(lifespan=lifespan, openapi_url=None)
    app.router.route_class = ParsedRoute
    app.add_middleware(Boundary, api_key=cfg.secret, max_body_bytes=32 << 20)
    fingerprint = cfg.fingerprint()
    runtime = contract(cfg)
    instance = uuid4().hex

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> JSONResponse:
        ok = pool.ready()
        return JSONResponse({"ready": ok}, 200 if ok else 503)

    @app.get("/internal/status")
    async def status() -> PeerStatus:
        return {
            "ready": pool.ready(),
            "instance": instance,
            "fingerprint": fingerprint,
            "role": cfg.role,
            "ranks": pool.status,
            "loads": pool.loads,
            "dropped": pool.dropped,
            "contract": runtime,
            "geometry": pool.geometry,
        }

    @app.post("/internal/release")
    async def release(request: Request) -> JSONResponse:
        try:
            data = await request.json()
            rank, key = data["rank"], data["ticket_id"]
            if cfg.role != "prefill" or type(rank) is not int or not 0 <= rank < cfg.dp or not re.fullmatch("[a-f0-9]{32}", key):
                raise ValueError()
        except (KeyError, TypeError, ValueError):
            return JSONResponse({"error": "Invalid release"}, 400)
        queued = pool.release(rank, key)
        return JSONResponse({"queued": queued}, 202 if queued else 503)

    @app.post("/internal/generate")
    async def generate(request: Request) -> Response:
        try:
            rank = int(request.headers["x-pd-rank"])
            if not 0 <= rank < cfg.dp or request.headers["x-model-fingerprint"] != fingerprint:
                raise ValueError()
            data = await request.json()
            job = await asyncio.to_thread(Job.parse, data, cfg.max_model_len, compact=cfg.backend == "native")
            if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,160}", job.id):
                raise ValueError()
            params = job.params
            if not 0 < params["max_tokens"] <= cfg.max_model_len:
                raise ValueError()
            if cfg.role == "prefill" and (not job.ids or job.handoff or len(job.ids) + params["max_tokens"] > cfg.max_model_len):
                raise ValueError()
            if cfg.role == "decode" and (not job.handoff or job.ids or job.images):
                raise ValueError()
        except (ValueError, TypeError, AttributeError, KeyError, ServiceError, OverflowError):
            return JSONResponse({"error": "Invalid control message"}, 400)

        async def ndjson() -> AsyncGenerator[bytes]:
            try:
                async with aclosing(pool.stream(rank, job)) as stream:
                    async for packet in stream:
                        yield packet.line()
            except ServiceError as exc:
                yield Packet(job.id, error=(exc.status_code, exc.message, exc.code)).line()

        return Stream(ndjson(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"})

    return app
