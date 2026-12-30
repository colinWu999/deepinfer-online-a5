# SPDX-License-Identifier: Apache-2.0
"""Responses API with a local default store and an optional persistent implementation.

Each event is serialized once. A bounded journal serves both live listeners and
reconnects. Slow consumers never suspend generation or hold engine resources.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import Field

from .api_stream import Result, event, safe_error
from .errors import ServiceError
from .protocol import Sampling, as_chat, image, text_blocks, tool_call


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def input_messages(items: str | list[dict]) -> list[dict]:
    if isinstance(items, str):
        return [{"role": "user", "content": items}]
    messages = []
    for item in items:
        kind = item.get("type", "message")
        if kind == "function_call_output":
            messages.append({"role": "tool", "tool_call_id": item.get("call_id"), "content": text_blocks(item.get("output"))})
        elif kind == "function_call":
            call = tool_call(item.get("call_id"), item.get("name"), item.get("arguments"))
            if not messages or messages[-1]["role"] != "assistant":
                messages.append({"role": "assistant", "content": ""})
            messages[-1].setdefault("tool_calls", []).append(call)
        elif kind == "message":
            content = item.get("content")
            if isinstance(content, list):
                blocks = []
                for part in content:
                    if not isinstance(part, dict):
                        raise ServiceError(400, "Invalid message part")
                    if part.get("type") == "input_image":
                        blocks.append(image(part.get("image_url")))
                    else:
                        blocks.append({"type": "text", "text": text_blocks([part])})
                content = blocks
            messages.append({"role": item.get("role"), "content": content})
        elif kind == "reasoning" and isinstance(item.get("summary"), list):
            # The Responses API replays reasoning alongside the corresponding assistant output.
            text = "".join(p.get("text", "") for p in item["summary"] if isinstance(p, dict) and isinstance(p.get("text"), str))
            if text:
                messages.append({"role": "assistant", "content": "", "reasoning_content": text})
        else:
            raise ServiceError(400, "Unsupported Responses input item")
    return messages


class CreateResponse(Sampling):
    input: str | list[dict]
    seed: int | None = Field(default=None, ge=-(2**63), lt=2**64)
    instructions: str | None = None
    max_output_tokens: int | None = Field(default=None, ge=1, le=2147483647)
    previous_response_id: str | None = None
    store: bool = True
    background: bool = False
    metadata: dict[str, str] = Field(default_factory=dict, max_length=16)
    tools: list[dict] = Field(default_factory=list, max_length=128)
    tool_choice: str | dict | None = None
    text: dict | None = None
    reasoning: dict | None = None
    truncation: Literal["disabled"] = "disabled"

    def job(self, history: list[dict]) -> tuple[dict, list[dict]]:
        if any(len(k) > 64 or len(v) > 512 for k, v in self.metadata.items()):
            raise ServiceError(400, "Metadata keys and values must be at most 64 and 512 characters respectively")
        if self.background and not self.store:
            raise ServiceError(400, "background=true requires store=true")
        if not self.input:
            raise ServiceError(400, "input must not be empty")
        body = self.model_dump(include={"model", "temperature", "top_p", "top_k", "tool_choice", "seed"}, exclude_none=True)
        body["max_tokens"] = self.max_output_tokens or 512
        messages = history + input_messages(self.input)
        body["messages"] = messages
        if self.instructions:
            body["messages"] = [{"role": "system", "content": self.instructions}, *messages]
        for t in self.tools:
            if t.get("type") != "function":
                raise ServiceError(400, "Only function tools are supported")
            fn = {k: v for k, v in t.items() if k != "type"}
            body.setdefault("tools", []).append({"type": "function", "function": fn})
        if isinstance(self.tool_choice, dict):
            if self.tool_choice.get("type") != "function":
                raise ServiceError(400, "Invalid tool_choice")
            body["tool_choice"] = {"type": "function", "function": {"name": self.tool_choice.get("name")}}
        if self.text:
            fmt = self.text.get("format")
            if set(self.text) != {"format"} or not isinstance(fmt, dict):
                raise ServiceError(400, "Only text.format is supported")
            if fmt.get("type") == "json_schema":
                body["response_format"] = {"type": "json_schema", "json_schema": {k: v for k, v in fmt.items() if k != "type"}}
            else:
                body["response_format"] = fmt
        if self.reasoning:
            if set(self.reasoning) != {"effort"}:
                raise ServiceError(400, "Only reasoning.effort is supported")
            effort = self.reasoning["effort"]
            if effort == "none":
                body["thinking"] = {"type": "disabled"}
            else:
                body.update(thinking={"type": "enabled"}, reasoning_effort=effort)
        return as_chat(body), messages


@dataclass
class Record:
    data: dict
    history: list[dict]
    key: str | None
    digest: bytes
    max_journal_bytes: int
    task: asyncio.Task | None = None
    error: ServiceError | None = None
    ended: float | None = None
    seq: int = 0
    journal: deque[tuple[int, str, int]] = field(default_factory=deque)
    journal_bytes: int = 0
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    size: int = 0
    persistent: bool = False
    observe: Callable[[int, str], None] | None = None

    def item_id(self, prefix: str) -> str:
        content = f"{self.data['id']}/{len(self.data['output'])}/{prefix}".encode()
        return prefix + "_" + hashlib.sha256(content).hexdigest()[:32]

    def emit(self, kind: str, **kwargs: Any) -> None:
        frame = event(f"response.{kind}", sequence_number=self.seq, **kwargs)
        if self.observe:
            self.observe(self.seq, frame)
        n = len(frame.encode("utf-8"))
        self.journal.append((self.seq, frame, n))
        self.seq += 1
        self.journal_bytes += n
        while self.journal_bytes > self.max_journal_bytes and len(self.journal) > 1:
            self.journal_bytes -= self.journal.popleft()[2]
        self.changed.set()
        self.changed = asyncio.Event()

    def finish(self, status: str) -> None:
        if self.ended is not None:
            return
        self.data["status"] = status
        if status == "completed":
            self.data["completed_at"] = int(time.time())
        if status == "failed":
            self.data["error"] = {"code": self.error.code, "message": self.error.message}
        if status == "incomplete":
            self.data["incomplete_details"] = {"reason": "max_output_tokens"}
        self.ended = time.monotonic()
        self.emit(status, response=self.data)

    def listen(self, after: int = -1) -> StreamingResponse:
        if after < -1:
            raise ServiceError(400, "starting_after must be at least -1")
        if self.journal and after + 1 < self.journal[0][0]:
            raise ServiceError(410, "Requested events have expired", "events_expired")
        if after >= self.seq:
            raise ServiceError(400, "starting_after must refer to an existing event")

        async def stream() -> AsyncIterator[str]:
            pos = after + 1
            while True:
                while pos < self.seq:
                    offset = pos - self.journal[0][0]
                    if offset < 0:
                        yield event(
                            "error",
                            code="events_expired",
                            message="Event buffer exceeded. Retrieve the final response.",
                            sequence_number=pos,
                        )
                        return
                    yield self.journal[offset][1]
                    pos += 1
                if self.ended is not None:
                    return
                await self.changed.wait()

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no", "X-Request-ID": self.data["id"]},
        )


class Output:
    """Accumulate just the open output item. Completed items are never mutated."""

    def __init__(self, rec: Record) -> None:
        self.rec = rec
        self.item: dict | None = None
        self.parts: list[str] = []

    @property
    def index(self) -> int:
        return len(self.rec.data["output"])

    def text(self, text: str, reasoning: bool = False) -> None:
        if not text:
            return
        kind = "reasoning" if reasoning else "message"
        if self.item and self.item["type"] != kind:
            self.close()
        if not self.item:
            if reasoning:
                self.item = {"id": self.rec.item_id("rs"), "type": "reasoning", "summary": [], "status": "in_progress"}
            else:
                self.item = {"id": self.rec.item_id("msg"), "type": "message", "content": [], "role": "assistant", "status": "in_progress"}
            self.rec.emit("output_item.added", output_index=self.index, item=self.item)
            if reasoning:
                self.rec.emit(
                    "reasoning_summary_part.added",
                    item_id=self.item["id"],
                    output_index=self.index,
                    summary_index=0,
                    part={"type": "summary_text", "text": ""},
                )
            else:
                self.rec.emit(
                    "content_part.added",
                    item_id=self.item["id"],
                    output_index=self.index,
                    content_index=0,
                    part={"type": "output_text", "text": "", "annotations": [], "logprobs": []},
                )
        self.parts.append(text)
        if reasoning:
            self.rec.emit("reasoning_summary_text.delta", item_id=self.item["id"], output_index=self.index, summary_index=0, delta=text)
        else:
            self.rec.emit("output_text.delta", item_id=self.item["id"], output_index=self.index, content_index=0, delta=text, logprobs=[])

    def close(self, status: str = "completed") -> None:
        if not self.item:
            return
        item = self.item
        text = "".join(self.parts)
        base = {"item_id": item["id"], "output_index": self.index}
        if item["type"] == "reasoning":
            part = {"type": "summary_text", "text": text}
            self.rec.emit("reasoning_summary_text.done", **base, summary_index=0, text=text)
            self.rec.emit("reasoning_summary_part.done", **base, summary_index=0, part=part)
            item["summary"].append(part)
        else:
            part = {"type": "output_text", "text": text, "annotations": [], "logprobs": []}
            self.rec.emit("output_text.done", **base, content_index=0, text=text, logprobs=[])
            self.rec.emit("content_part.done", **base, content_index=0, part=part)
            item["content"].append(part)
        item["status"] = status
        self.rec.emit("output_item.done", output_index=self.index, item=item)
        self.rec.data["output"].append(item)
        self.item = None
        self.parts = []

    def call(self, call: dict) -> None:
        self.close()
        fn = call["function"]
        item = {
            "type": "function_call",
            "id": self.rec.item_id("fc"),
            "call_id": call["id"],
            "name": fn["name"],
            "arguments": "",
            "status": "in_progress",
        }
        self.rec.emit("output_item.added", output_index=self.index, item=item)
        self.rec.emit("function_call_arguments.delta", output_index=self.index, item_id=item["id"], delta=fn["arguments"])
        self.rec.emit(
            "function_call_arguments.done", output_index=self.index, item_id=item["id"], name=fn["name"], arguments=fn["arguments"]
        )
        item.update(arguments=fn["arguments"], status="completed")
        self.rec.emit("output_item.done", output_index=self.index, item=item)
        self.rec.data["output"].append(item)


async def run_response(
    service: Any, rec: Record, body: dict, checkpoint: Callable[[], Awaitable[None]] | None = None, execution_id: str | None = None
) -> None:
    result = Result()
    out = Output(rec)
    try:
        rec.data["status"] = "in_progress"
        rec.emit("in_progress", response=rec.data)
        if checkpoint:
            await checkpoint()
        async with aclosing(service.generate(execution_id or rec.data["id"], body)) as gen:
            async for d in gen:
                # Model decoders can assign random external IDs. Use stable
                # identities in both the durable history and SSE replay.
                if rec.persistent and d.get("tool_calls"):
                    calls = []
                    for call in d["tool_calls"]:
                        ordinal = len(result.calls) + len(calls)
                        raw = f"{rec.data['id']}/call/{ordinal}".encode()
                        calls.append({**call, "id": "call_" + hashlib.sha256(raw).hexdigest()[:24]})
                    d = {**d, "tool_calls": calls}
                result.append(d)
                out.text(d.get("reasoning_content"), True)
                out.text(d.get("content"))
                for call in d.get("tool_calls") or []:
                    out.call(call)
                if result.reason:
                    break
                if checkpoint:
                    await checkpoint()
        if not result.reason:
            raise ServiceError(502, "Worker ended before the final token", "worker_error")
        status = "incomplete" if result.reason == "length" else "completed"
        out.close(status)
        rec.history.append(result.message())
        u = result.usage
        rec.data["usage"] = {
            "input_tokens": u.get("prompt_tokens", 0),
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, **(u.get("prompt_tokens_details") or {})},
            "output_tokens": u.get("completion_tokens", 0),
            "output_tokens_details": u.get("completion_tokens_details", {"reasoning_tokens": 0}),
            "total_tokens": u.get("total_tokens", u.get("prompt_tokens", 0) + u.get("completion_tokens", 0)),
        }
        rec.finish(status)
    except asyncio.CancelledError:
        out.close("incomplete")
        rec.finish("cancelled")
        raise
    except Exception as exc:
        err = safe_error(exc)
        # Keep only public fields. Retaining tracebacks would pin full input buffers.
        rec.error = ServiceError(err.status_code, err.message, err.code)
        out.close("incomplete")
        rec.finish("failed")


class ResponseStore:
    def __init__(self, capacity: int = 128, ttl: float = 1800, max_bytes: int = 128 << 20, journal_bytes: int = 2 << 20) -> None:
        if min(capacity, ttl, max_bytes, journal_bytes) <= 0:
            raise ValueError("Response store limits must be positive")
        self.capacity = capacity
        self.ttl = ttl
        self.max_bytes = max_bytes
        self.journal_bytes = journal_bytes
        self.rows: OrderedDict[str, Record] = OrderedDict()
        self.tasks: set[asyncio.Task] = set()

    def start(self, service: Any = None) -> None:
        async def expire() -> None:
            while True:
                await asyncio.sleep(min(60, self.ttl))
                self.prune()

        janitor = asyncio.create_task(expire())
        self.tasks.add(janitor)
        janitor.add_done_callback(self.tasks.discard)

    def prune(self, reserve: int = 0, size: int = 0) -> None:
        now = time.monotonic()
        for id_, rec in list(self.rows.items()):
            if rec.ended is not None and now - rec.ended > self.ttl:
                del self.rows[id_]
        total = sum(r.size + r.journal_bytes for r in self.rows.values()) + size
        for id_, rec in list(self.rows.items()):
            if len(self.rows) + reserve <= self.capacity and total <= self.max_bytes:
                break
            if rec.ended is not None:
                total -= rec.size + rec.journal_bytes
                del self.rows[id_]
        if reserve and (len(self.rows) + reserve > self.capacity or total > self.max_bytes):
            raise ServiceError(429, "Response store full. Retry later or use store=false", "rate_limit_error")

    def lookup(self, id_: str) -> Record:
        self.prune()
        if id_ not in self.rows:
            raise ServiceError(404, "Unknown or expired response", "response_not_found")
        return self.rows[id_]

    def prepare(self, service: Any, data: CreateResponse, key: str | None, digest: bytes, history: list[dict]) -> tuple[Record, dict]:
        body, history = data.job(history)
        if not service.ready():
            raise ServiceError(503, "Engine unavailable", "not_ready")
        id_ = new_id("resp")
        fields = data.model_dump(exclude={"input", "stream", "top_k"})
        fields.update(
            id=id_,
            object="response",
            created_at=int(time.time()),
            completed_at=None,
            status="queued" if data.background else "in_progress",
            output=[],
            error=None,
            incomplete_details=None,
            usage=None,
            parallel_tool_calls=True,
            text=data.text or {"format": {"type": "text"}},
            tool_choice=data.tool_choice or "auto",
            max_output_tokens=body["max_tokens"],
        )
        if data.stream and data.background and len(json.dumps(fields, ensure_ascii=False).encode()) * 2 + 256 > self.journal_bytes:
            raise ServiceError(413, "Response metadata exceeds the streaming replay window", "request_too_large")
        rec = Record(fields, history, key, digest, self.journal_bytes)
        rec.emit("created", response=rec.data)
        if data.background:
            rec.emit("queued", response=rec.data)
        return rec, body

    def create(self, service: Any, data: CreateResponse, key: str | None, *, history_override: list | None = None) -> tuple[Record, bool]:
        if data.model != service.model:
            raise ServiceError(404, "Unknown model", "model_not_found")
        self.prune()
        digest = b""
        if key is not None:
            if not key or len(key) > 256 or not data.store:
                raise ServiceError(400, "Idempotency-Key requires store=true and 1 to 256 characters")
            digest = hashlib.sha256(data.model_dump_json().encode()).digest()
            for rec in self.rows.values():
                if rec.key == key:
                    if rec.digest != digest:
                        raise ServiceError(409, "Idempotency key reused with different parameters", "idempotency_conflict")
                    return rec, False
        history = history_override or []
        if data.previous_response_id and history_override is None:
            previous = self.lookup(data.previous_response_id)
            if previous.data["status"] not in ("completed", "incomplete"):
                raise ServiceError(409, "Previous response must be complete")
            history = previous.history
        rec, body = self.prepare(service, data, key, digest, history)
        history, fields = rec.history, rec.data
        id_ = fields["id"]
        if data.store:
            rec.size = len(json.dumps([history, fields], ensure_ascii=False).encode())
            self.prune(1, rec.size)
            self.rows[id_] = rec
        task = asyncio.create_task(run_response(service, rec, body))
        rec.task = task
        self.tasks.add(task)

        def complete(t: asyncio.Task) -> None:
            self.tasks.discard(t)
            if t.cancelled():
                rec.finish("cancelled")
            if data.store:
                rec.size = len(json.dumps([rec.history, rec.data], ensure_ascii=False).encode())
                self.prune()

        task.add_done_callback(complete)
        return rec, True

    async def submit(self, service: Any, data: CreateResponse, key: str | None) -> tuple[Record, bool]:
        return self.create(service, data, key)

    async def fetch(self, response_id: str) -> Record:
        return self.lookup(response_id)

    async def wait(self, rec: Record) -> Record:
        await asyncio.gather(asyncio.shield(rec.task), return_exceptions=True)
        return rec

    async def stop(self, rec: Record, *, delete: bool = False) -> Record:
        await cancel(rec)
        if delete:
            self.rows.pop(rec.data["id"], None)
        return rec

    def stream(self, rec: Record, after: int = -1) -> StreamingResponse:
        return rec.listen(after)

    async def close(self) -> None:
        tasks = list(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.rows.clear()


async def cancel(rec: Record) -> None:
    if rec.task and rec.ended is None:
        rec.task.cancel()
        await asyncio.gather(rec.task, return_exceptions=True)
        rec.finish("cancelled")


def add_routes(app: FastAPI, service: Any, store: ResponseStore) -> None:
    @app.post("/v1/responses", response_model=None)
    async def create(data: CreateResponse, request: Request) -> JSONResponse | StreamingResponse:
        rec, new = await store.submit(service, data, request.headers.get("idempotency-key"))
        if new and not data.background:
            request.state.foreground_response = (store, rec)
        if data.stream:
            return store.stream(rec)
        if not data.background:
            rec = await store.wait(rec)
            if rec.error:
                raise ServiceError(rec.error.status_code, rec.error.message, rec.error.code)
        return JSONResponse(rec.data, headers={"X-Request-ID": rec.data["id"]})

    @app.get("/v1/responses/{response_id}", response_model=None)
    async def get(response_id: str, stream: bool = False, starting_after: int = -1) -> dict | StreamingResponse:
        rec = await store.fetch(response_id)
        if stream:
            return store.stream(rec, starting_after)
        if starting_after != -1:
            raise ServiceError(400, "starting_after requires stream=true")
        return rec.data

    @app.post("/v1/responses/{response_id}/cancel")
    async def cancel_response(response_id: str) -> dict:
        rec = await store.stop(await store.fetch(response_id))
        return rec.data

    @app.delete("/v1/responses/{response_id}")
    async def delete(response_id: str) -> dict:
        await store.stop(await store.fetch(response_id), delete=True)
        return {"id": response_id, "object": "response.deleted", "deleted": True}
