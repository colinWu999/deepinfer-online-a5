# SPDX-License-Identifier: Apache-2.0
"""FastAPI entry point. No CUDA, NPU or torch imports in the HTTP process."""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.routing import APIRoute
from pydantic_core import from_json
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Receive, Scope, Send

from .api_parser import ParsePool
from .api_stream import error_body, messages_events, multiplex, openai_events, safe_error
from .errors import ServiceError
from .protocol import Chat, Messages, Text, validation_message
from .responses import ResponseStore, add_routes

logger = logging.getLogger(__name__)


class _ParsedRequest(Request):
    async def json(self) -> Any:
        return self.scope["deepinfer.parsed_json"]


class ParsedRoute(APIRoute):
    """Let FastAPI apply its normal schema to the JSON already checked by Boundary."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def route(request: Request) -> Response:
            if "deepinfer.parsed_json" in request.scope:
                request = _ParsedRequest(request.scope, request.receive)
            return await handler(request)

        return route


def failure(path: str, exc: ServiceError) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if exc.status_code == 401 else {}
    if exc.status_code in (429, 503):
        headers["Retry-After"] = "1"
    return JSONResponse(error_body(exc, path == "/v1/messages"), status_code=exc.status_code, headers=headers)


class Boundary:
    """Authorize before parsing. Limit both fixed-length and chunked bodies.

    Read the entire bounded body, then give a single task exclusive access to
    http.disconnect, even while waiting for a non-streaming model result.
    """

    def __init__(self, app: ASGIApp, api_key: str | None, max_body_bytes: int, parser: ParsePool | None = None) -> None:
        self.app = app
        self.parser = parser
        self.secret = api_key.encode() if api_key else None
        self.max_body = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        headers = Headers(scope=scope)
        if self.secret and path not in {"/health", "/ready"}:
            scheme, _, token = headers.get("authorization", "").partition(" ")
            if scheme.lower() != "bearer":
                token = headers.get("x-api-key", "")
            if not hmac.compare_digest(token.encode(), self.secret):
                await failure(path, ServiceError(401, "Invalid API key", "invalid_api_key"))(scope, receive, send)
                return
        try:
            size = int(headers.get("content-length", "0"))
            if size < 0:
                raise ValueError
        except ValueError:
            await failure(path, ServiceError(400, "Invalid content length"))(scope, receive, send)
            return
        buf = bytearray()
        while size <= self.max_body:
            packet = await receive()
            if packet["type"] == "http.disconnect":
                return
            chunk = packet.get("body", b"")
            size = len(buf) + len(chunk)
            if size > self.max_body:
                break
            buf.extend(chunk)
            if not packet.get("more_body"):
                break
        if size > self.max_body:
            await failure(path, ServiceError(413, "Request body too large", "request_too_large"))(scope, receive, send)
            return
        if size and headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
            await failure(path, ServiceError(415, "Expected application/json"))(scope, receive, send)
            return
        first = True

        async def replay() -> dict:
            nonlocal first
            if first:
                first = False
                body = bytes(buf)
                buf.clear()
                return {"type": "http.request", "body": body, "more_body": False}
            # The outer watcher owns the socket. Cancellation wakes this task.
            await asyncio.Future()

        async def disconnected() -> None:
            while (await receive())["type"] != "http.disconnect":
                await asyncio.sleep(0)

        done = False

        async def tracked_send(message: dict) -> None:
            nonlocal done
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).setdefault("Cache-Control", "no-store")
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                done = True

        async def dispatch() -> None:
            if buf:
                parsed = None
                if self.parser and path == "/v1/completions" and scope["method"] == "POST":
                    parsed = await self.parser.validate(buf)
                if parsed is None:
                    # Reject non-finite literals and lone surrogates before
                    # forwarding any text to tokenizers or replaying it in SSE.
                    try:
                        parsed = from_json(buf, allow_inf_nan=False, cache_strings=False)
                    except ValueError:
                        await failure(path, ServiceError(400, "Expected well-formed UTF-8 JSON"))(scope, replay, tracked_send)
                        return
                if path in ("/v1/completions", "/internal/generate"):
                    scope["deepinfer.parsed_json"] = parsed
                del parsed
            await self.app(scope, replay, tracked_send)

        watch = asyncio.create_task(disconnected())
        run = asyncio.create_task(dispatch())
        try:
            await asyncio.wait([run, watch], return_when=asyncio.FIRST_COMPLETED)
            if run.done() or done:
                await run
        finally:
            watch.cancel()
            if not run.done():
                run.cancel()
            await asyncio.gather(run, watch, return_exceptions=True)
            scope.pop("deepinfer.parsed_json", None)
            state = scope.get("state", {})
            if foreground := state.get("foreground_response"):
                store, rec = foreground
                if not done or not rec.persistent:
                    await store.stop(rec)
            if stack := state.get("generation_stack"):
                await stack.aclose()


class Stream(StreamingResponse):
    """Boundary already owns disconnect detection, including ASGI <2.4 servers."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await self.stream_response(send)
        finally:
            # A disconnect during send() leaves the generator paused at yield.
            # Close it here so private NDJSON streams also release their slot.
            close = getattr(self.body_iterator, "aclose", None)
            if close is not None:
                await close()


async def generate(service: Any, request: Request, data: Chat | Text | Messages) -> Response:
    if data.model != service.model:
        raise ServiceError(404, "Unknown model", "model_not_found")
    jobs = [data.job()] if isinstance(data, Messages) else data.jobs()
    if not service.ready():
        raise ServiceError(503, "Engine unavailable", "not_ready")
    prefix = "msg_" if isinstance(data, Messages) else "chatcmpl-" if isinstance(data, Chat) else "cmpl-"
    request_id = prefix + uuid4().hex
    stack = AsyncExitStack()
    request.state.generation_stack = stack
    requests = request.app.state.inflight
    requests[request_id] = len(jobs)
    stack.callback(requests.pop, request_id, None)
    openai = data if isinstance(data, (Chat, Text)) else None
    events = await stack.enter_async_context(aclosing(multiplex(service, request_id, jobs, openai=openai)))
    # Do admission and prompt validation before sending the SSE 200 status.
    first = await anext(events)

    async def replay() -> AsyncIterator:
        yield first
        async for item in events:
            yield item

    if isinstance(data, Messages):
        stream = messages_events(replay(), data.stream, request_id, data.model)
    else:
        stream = openai_events(replay(), data, request_id, jobs)
    await stack.enter_async_context(aclosing(stream))
    headers = {"X-Request-ID": request_id, "Cache-Control": "no-store"}
    if data.stream:
        return Stream(stream, media_type="text/event-stream", headers={**headers, "X-Accel-Buffering": "no"})
    return JSONResponse(await anext(stream), headers=headers)


def create_app(
    service: Any,
    *,
    api_key: str | None = None,
    max_body_bytes: int = 16 << 20,
    lifespan: Callable | None = None,
    response_store: ResponseStore | None = None,
) -> FastAPI:
    if max_body_bytes <= 0:
        raise ValueError("max_body_bytes must be positive")
    if api_key is not None and not api_key.strip():
        raise ValueError("Empty API key")
    store = response_store if response_store is not None else ResponseStore()
    parser = ParsePool(int(os.getenv("DEEPINFER_API_PARSE_WORKERS", "0")))
    created = int(time.time())

    @asynccontextmanager
    async def lifecycle(app: FastAPI) -> AsyncIterator:
        async with AsyncExitStack() as shutdown:
            state = await shutdown.enter_async_context(lifespan(app)) if lifespan else None
            await shutdown.enter_async_context(parser.lifecycle())
            store.start(service)
            shutdown.push_async_callback(store.close)
            yield state

    app = FastAPI(title="DeepInfer Online", lifespan=lifecycle, docs_url=None, redoc_url=None)
    app.router.route_class = ParsedRoute
    app.add_middleware(Boundary, api_key=api_key, max_body_bytes=max_body_bytes, parser=parser if parser.workers else None)
    app.state.service = service
    app.state.response_store = store
    app.state.inflight = {}

    @app.exception_handler(RequestValidationError)
    async def invalid(req: Request, exc: RequestValidationError) -> JSONResponse:
        return failure(req.url.path, ServiceError(400, validation_message(exc)))

    @app.exception_handler(ServiceError)
    async def service_error(req: Request, exc: ServiceError) -> JSONResponse:
        return failure(req.url.path, exc)

    @app.exception_handler(Exception)
    async def unexpected(req: Request, exc: Exception) -> JSONResponse:
        return failure(req.url.path, safe_error(exc))

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> JSONResponse:
        ok = service.ready()
        deployment = getattr(getattr(service, "backend", None), "deployment_id", None) if ok else None
        headers = {"X-DeepInfer-Deployment": deployment} if deployment else {}
        return JSONResponse({"status": "ready" if ok else "not_ready"}, status_code=200 if ok else 503, headers=headers)

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(service.metrics(), media_type="text/plain; version=0.0.4")

    def model_info() -> dict:
        return {"id": service.model, "object": "model", "created": created, "owned_by": "deepseek-ai"}

    @app.get("/v1/models")
    async def models() -> dict:
        return {"object": "list", "data": [model_info()]}

    @app.get("/v1/models/{model:path}")
    async def get_model(model: str) -> dict:
        if model != service.model:
            raise ServiceError(404, "Unknown model", "model_not_found")
        return model_info()

    @app.post("/v1/chat/completions")
    async def chat(request: Request, data: Chat) -> Response:
        return await generate(service, request, data)

    @app.post("/v1/completions")
    async def text(request: Request, data: Text) -> Response:
        return await generate(service, request, data)

    @app.post("/v1/messages")
    async def messages(request: Request, data: Messages) -> Response:
        return await generate(service, request, data)

    @app.post("/v1/requests/{request_id}/cancel")
    async def cancel_group(request_id: str) -> dict:
        count = app.state.inflight.get(request_id)
        if not count:
            raise ServiceError(404, "Unknown or completed request", "request_not_found")
        ids = [request_id] if count == 1 else [f"{request_id}-{i}" for i in range(count)]
        cancelled = sum(await asyncio.gather(*(service.cancel(rid) for rid in ids)))
        return {"id": request_id, "cancelled_sequences": cancelled}

    add_routes(app, service, store)
    return app
