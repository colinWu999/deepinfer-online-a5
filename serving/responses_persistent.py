# SPDX-License-Identifier: Apache-2.0
"""Leased Responses tasks. Only committed events are visible to subscribers."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import logging
import secrets
import sqlite3
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi.responses import StreamingResponse

from .api_stream import event
from .errors import ServiceError
from .response_db import ResponseDB
from .responses import CreateResponse, Record, ResponseStore, run_response

LOG = logging.getLogger(__name__)


class PersistentStore(ResponseStore):
    def __init__(self, path: Path | str, deployment: str, *, lease: float = 8, **limits: Any) -> None:
        super().__init__(**limits)
        settings = (deployment, self.capacity, self.ttl, self.max_bytes, self.journal_bytes, lease)
        self.remote = isinstance(path, str) and path.startswith(("https://", "http://"))
        if self.remote:
            from .response_hub import RemoteResponseDB

            self.db = RemoteResponseDB(str(path), *settings)
        else:
            self.db = ResponseDB(Path(path), *settings)
        self.jobs: dict[str, tuple[str, asyncio.Task]] = {}
        self.closing = False
        self.interval = min(0.4, lease / 4)
        self.poll = min(0.025, self.interval)
        self.service = None

    async def _db(self, fn: Callable, *args: Any) -> Any:
        try:
            return await asyncio.to_thread(fn, *args)
        except sqlite3.Error as exc:
            raise ServiceError(503, "Persistent response store unavailable", "store_unavailable") from exc

    def start(self, service: Any = None) -> None:
        self.service = service
        self.closing = False
        self.wake = asyncio.Event()
        self.manager = asyncio.create_task(self._manage())

    async def _manage(self) -> None:
        while not self.closing:
            try:
                owners = {rid: value[0] for rid, value in self.jobs.items()}
                lost, claims = await self._db(self.db.tick, owners, self.service.ready())
                for rid in lost:
                    current = self.jobs.get(rid)
                    if current and current[0] == owners[rid]:
                        current[1].cancel()
                for job in claims:
                    self._launch(**job)
            except Exception:
                LOG.exception("Response lease renewal failed")
            with suppress(TimeoutError):
                await asyncio.wait_for(self.wake.wait(), self.interval)

    def _launch(self, owner: str, data: dict, history: list, body: dict, seq: int, chain: bytes) -> asyncio.Task:
        rid = data["id"]
        task = asyncio.create_task(self._execute(owner, data, history, body, seq, chain))
        self.jobs[rid] = (owner, task)
        self.tasks.add(task)

        def done(finished: asyncio.Task) -> None:
            self.tasks.discard(finished)
            if self.jobs.get(rid) == (owner, finished):
                del self.jobs[rid]
            if not finished.cancelled() and (exc := finished.exception()) is not None:
                LOG.error("Persistent generation stopped (%s). Lease will expire.", type(exc).__name__)

        task.add_done_callback(done)
        return task

    async def _execute(self, owner: str, data: dict, history: list, body: dict, seq: int, chain: bytes) -> Record:
        rid = data["id"]
        start = 2 if data["background"] else 1
        # Restore the original in_progress event. No partial item from the
        # crashed attempt may be prepended to the replayed output.
        data["output"] = []
        rec = Record(data, history, None, b"", self.journal_bytes, seq=start, persistent=True)
        offset = seq
        expected = chain
        rolling = b""
        mismatch = False
        pending = []

        def observe(index: int, frame: str) -> None:
            nonlocal rolling, mismatch
            rolling = hashlib.sha256(rolling + frame.encode()).digest()
            if index + 1 == seq and rolling != expected:
                mismatch = True
            if index >= seq:
                pending.append(frame)

        async def checkpoint() -> None:
            nonlocal offset
            if mismatch or (rec.ended is not None and rec.seq < seq):
                await self._db(self.db.stop, rid, False, owner)
                raise asyncio.CancelledError
            if not pending:
                return
            error = [rec.error.status_code, rec.error.message, rec.error.code] if rec.error else None
            frames = pending.copy()
            if not await self._db(
                self.db.save,
                rid,
                owner,
                offset,
                frames,
                rolling,
                copy.deepcopy(rec.data),
                rec.history if rec.ended is not None else None,
                error,
            ):
                raise asyncio.CancelledError
            offset += len(frames)
            pending.clear()

        rec.observe = observe
        try:
            await run_response(self.service, rec, body, checkpoint, execution_id=rid + "-" + owner)
            await checkpoint()
            return rec
        finally:
            rec.observe = None
            # A late release cannot disturb another generation's lease.
            await self._db(self.db.release, rid, owner)

    async def submit(self, service: Any, data: CreateResponse, key: str | None) -> tuple[Record, bool]:
        if not data.store:
            if data.previous_response_id and key is None:
                prev = await self.fetch(data.previous_response_id, history=True)
                if prev.data["status"] not in ("completed", "incomplete"):
                    raise ServiceError(409, "Previous response must be complete")
                # Preserve store=false: only read the previous history.
                return self.create(service, data, None, history_override=prev.history)
            return self.create(service, data, key)
        if data.model != service.model:
            raise ServiceError(404, "Unknown model", "model_not_found")
        digest = hashlib.sha256(data.model_dump_json().encode()).digest()
        if key is not None:
            if not key or len(key) > 256:
                raise ServiceError(400, "Invalid Idempotency-Key")
            if rid := await self._db(self.db.existing, key, digest):
                return await self.fetch(rid), False
        history = []
        if data.previous_response_id:
            prev = await self.fetch(data.previous_response_id, history=True)
            if prev.data["status"] not in ("completed", "incomplete"):
                raise ServiceError(409, "Previous response must be complete")
            history = prev.history
        rec, body = self.prepare(service, data, key, digest, history)
        if body.get("seed") is None:
            body["seed"] = secrets.randbits(63)
        owner = uuid4().hex
        frames = [frame for _, frame, _ in rec.journal]
        if len(frames) != rec.seq:
            raise ServiceError(413, "Initial events exceed the persistent journal window", "request_too_large")
        rid, created = await self._db(self.db.insert, rec.data, rec.history, body, key, digest, frames, owner)
        if not created:
            return await self.fetch(rid), False
        rec.persistent = True
        rec.task = self._launch(owner, copy.deepcopy(rec.data), list(rec.history), body, rec.seq, b"")
        return rec, True

    async def fetch(self, response_id: str, history: bool = False) -> Record:
        row = await self._db(self.db.read, response_id, history)
        error = ServiceError(*row["error"]) if row["error"] else None
        rec = Record(
            row["data"], row["history"], None, b"", self.journal_bytes, error=error, ended=row["ended"], seq=row["seq"], persistent=True
        )
        rec.journal.append((row["head"], "", 0))
        return rec

    async def wait(self, rec: Record) -> Record:
        if not rec.persistent:
            return await super().wait(rec)
        if rec.task:
            # A finished foreground POST must receive its own result even if
            # the next insertion evicts that job before the next poll.
            (committed,) = await asyncio.gather(asyncio.shield(rec.task), return_exceptions=True)
            if isinstance(committed, Record):
                return committed
        while rec.ended is None:
            await asyncio.sleep(self.poll)
            rec = await self.fetch(rec.data["id"])
        return rec

    def stream(self, rec: Record, after: int = -1) -> StreamingResponse:
        if not rec.persistent:
            return super().stream(rec, after)
        rid = rec.data["id"]
        if after < -1 or after >= rec.seq:
            raise ServiceError(400, "starting_after must refer to an existing event")
        if after + 1 < rec.journal[0][0]:
            raise ServiceError(410, "Requested events have expired", "events_expired")

        async def read() -> AsyncIterator[str]:
            pos = after
            while True:
                try:
                    frames, ended = await self._db(self.db.page, rid, pos)
                except ServiceError as exc:
                    yield event("error", code=exc.code, message=exc.message, sequence_number=pos + 1)
                    return
                for index, frame in frames:
                    if index != pos + 1:
                        yield event("error", code="events_expired", message="Retrieve the final response.", sequence_number=pos + 1)
                        return
                    pos = index
                    yield frame
                if ended:
                    return
                if not frames:
                    await asyncio.sleep(self.poll)

        return StreamingResponse(
            read(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no", "X-Request-ID": rid}
        )

    async def stop(self, rec: Record, *, delete: bool = False) -> Record:
        if not rec.persistent:
            return await super().stop(rec, delete=delete)
        rid = rec.data["id"]
        await self._db(self.db.stop, rid, delete)
        if current := self.jobs.get(rid):
            current[1].cancel()
            await asyncio.gather(current[1], return_exceptions=True)
        return rec if delete else await self.fetch(rid)

    async def close(self) -> None:
        self.closing = True
        if hasattr(self, "manager"):
            # A cancelled to_thread could still acquire leases after shutdown.
            # Wait for the current transaction before stopping owned tasks.
            self.wake.set()
            await asyncio.gather(self.manager, return_exceptions=True)
        held = [(rid, owner) for rid, (owner, _) in self.jobs.items()]
        await super().close()
        try:
            await asyncio.gather(*(self._db(self.db.release, rid, owner) for rid, owner in held), return_exceptions=True)
        finally:
            if self.remote:
                await asyncio.to_thread(self.db.close)
