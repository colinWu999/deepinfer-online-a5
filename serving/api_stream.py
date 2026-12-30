# SPDX-License-Identifier: Apache-2.0
"""Protocol-specific streams on top of one async generator per sequence."""

from __future__ import annotations

import asyncio
import codecs
import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from pydantic_core import to_json

from .errors import ServiceError
from .protocol import Chat, Text

logger = logging.getLogger(__name__)


class PacketText(dict):
    """An ordinary decoded text delta. The marker is never part of the wire dictionary."""

    __slots__ = ("more", "merge")

    def __init__(self, event: dict, *, more: bool, merge: bool = False) -> None:
        super().__init__(event)
        self.more = more
        self.merge = merge


def _plain_stream(data: Chat | Text, jobs: list[dict]) -> bool:
    """Only plain single-choice OpenAI streams may change text frame boundaries."""
    if not data.stream or data.n != 1 or len(jobs) != 1:
        return False
    if isinstance(data, Text):
        # logprobs=0 still requests actual token scores.
        return data.logprobs is None and not data.echo
    return (
        not data.logprobs
        and data.top_logprobs is None
        and not data.tools
        and data.tool_choice is None
        and data.reasoning_effort in (None, "none")
        and (data.thinking is None or data.thinking.type == "disabled")
        and (data.response_format is None or data.response_format.get("type") == "text")
        and all(
            isinstance(m["content"], str) and m["role"] != "tool" and not m.get("tool_calls") and "reasoning_content" not in m
            for m in jobs[0]["messages"]
        )
    )


def sse(obj: dict, event: str | None = None) -> str:
    prefix = f"event: {event}\n" if event else ""
    data = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return f"{prefix}data: {data}\n\n"


def error_body(exc: ServiceError, messages: bool = False) -> dict:
    if messages:
        kind = {
            401: "authentication_error",
            403: "permission_error",
            404: "not_found_error",
            413: "request_too_large",
            429: "rate_limit_error",
            503: "overloaded_error",
        }.get(exc.status_code, "api_error" if exc.status_code >= 500 else "invalid_request_error")
        return {"type": "error", "error": {"message": exc.message, "type": kind}}
    kind = "server_error" if exc.status_code >= 500 else "invalid_request_error"
    if exc.status_code == 429:
        kind = "rate_limit_error"
    return {"error": {"message": exc.message, "type": kind, "param": None, "code": exc.code}}


def safe_error(exc: Exception) -> ServiceError:
    if isinstance(exc, ServiceError):
        return exc
    logger.exception("Unexpected generation failure")
    return ServiceError(500, "Internal generation error", "server_error")


@dataclass
class Result:
    parts: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)
    reason: str | None = None
    stop_sequence: str | None = None
    scores: list[dict] = field(default_factory=list)
    offset: int = 0
    score_decoder: codecs.IncrementalDecoder | None = None
    usage: dict = field(default_factory=dict)

    def append(self, delta: dict, collect: bool = True) -> None:
        if collect and delta.get("reasoning_content"):
            self.reasoning.append(delta["reasoning_content"])
        if collect and delta.get("content"):
            self.parts.append(delta["content"])
        self.calls.extend(delta.get("tool_calls") or [])
        if delta.get("finish_reason"):
            self.reason = delta["finish_reason"]
        if delta.get("stop_sequence"):
            self.stop_sequence = delta["stop_sequence"]
        if delta.get("usage"):
            self.usage = delta["usage"]

    def message(self) -> dict:
        msg = {"role": "assistant", "content": "".join(self.parts) if self.parts or not self.calls else None}
        if self.reasoning:
            msg["reasoning_content"] = "".join(self.reasoning)
        if self.calls:
            msg["tool_calls"] = self.calls
        return msg


async def multiplex(
    service: Any, request_id: str, jobs: list[dict], *, openai: Chat | Text | None = None
) -> AsyncIterator[tuple[int, dict]]:
    """At most one unconsumed event per generator. Closing the stream cancels all siblings."""
    # A decoder cannot infer the protocol, batch size, echo or stream flag
    # from one job. Grant early joining only after checking the full request.
    if getattr(service, "early_delta", False) and openai is not None and not openai.stop and _plain_stream(openai, jobs):
        streams = [service.generate(request_id, jobs[0], early_delta=True)]
    else:
        streams = [service.generate(request_id if len(jobs) == 1 else f"{request_id}-{i}", body) for i, body in enumerate(jobs)]
    if len(streams) == 1:
        try:
            async for delta in streams[0]:
                if delta.get("finish_reason"):
                    await streams[0].aclose()
                    yield 0, delta
                    return
                yield 0, delta
            raise ServiceError(502, "Worker ended before the final token", "worker_error")
        finally:
            await streams[0].aclose()
    pending = {asyncio.ensure_future(anext(stream)): i for i, stream in enumerate(streams)}
    try:
        while pending:
            ready, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in sorted(ready, key=pending.get):
                i = pending.pop(task)
                try:
                    delta = task.result()
                except StopAsyncIteration as exc:
                    raise ServiceError(502, "Worker ended before the final token", "worker_error") from exc
                if delta.get("finish_reason"):
                    await streams[i].aclose()
                yield i, delta
                if not delta.get("finish_reason"):
                    pending[asyncio.ensure_future(anext(streams[i]))] = i
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await asyncio.gather(*(stream.aclose() for stream in streams), return_exceptions=True)


def usage(results: list[Result], n: int) -> dict:
    prompts = sum(r.usage.get("prompt_tokens", 0) for r in results[::n])
    outputs = sum(r.usage.get("completion_tokens", 0) for r in results)
    stats = {"prompt_tokens": prompts, "completion_tokens": outputs, "total_tokens": prompts + outputs}
    for name, group in [("prompt_tokens_details", results[::n]), ("completion_tokens_details", results)]:
        for r in group:
            for field_name, count in (r.usage.get(name) or {}).items():
                if isinstance(count, int):
                    totals = stats.setdefault(name, {})
                    totals[field_name] = totals.get(field_name, 0) + count
    return stats


def scores(chat: bool, items: list[dict] | None, result: Result) -> dict | None:
    if not items:
        return None
    if chat:
        return {"content": items, "refusal": None}
    # Byte-level BPE can split a single code point across tokens and SSE frames.
    # Count characters once, when the final byte arrives, per candidate.
    if result.score_decoder is None:
        result.score_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    offsets = []
    for item in items:
        offsets.append(result.offset)
        raw = item.get("bytes")
        result.offset += len(result.score_decoder.decode(bytes(raw)) if raw is not None else item["token"])
    return {
        "tokens": [item["token"] for item in items],
        "token_logprobs": [item["logprob"] for item in items],
        "top_logprobs": [{entry["token"]: entry["logprob"] for entry in item["top_logprobs"]} for item in items],
        "text_offset": offsets,
    }


async def openai_events(events: AsyncIterator, data: Chat | Text, request_id: str, jobs: list[dict]) -> AsyncIterator[str | dict]:
    chat = isinstance(data, Chat)
    base = {
        "id": request_id,
        "created": int(time.time()),
        "model": data.model,
        "object": ("chat.completion.chunk" if data.stream else "chat.completion") if chat else "text_completion",
    }
    results = [Result() for _ in jobs]
    include_usage = data.stream_options and data.stream_options.include_usage
    seen = set()
    pending: list[str] = []
    fragments: list[str] = []
    plain: bool | None = None
    sent_text = False
    try:
        async for i, d in events:
            result = results[i]
            piece = d.get("content", "")
            # A 'more' marker promises another plain delta from this very
            # decoder call. Never look ahead for the first visible fragment.
            if sent_text and isinstance(d, PacketText) and d.merge:
                if plain is None:
                    plain = _plain_stream(data, jobs)
                if plain and d.more:
                    fragments.append(piece)
                    continue
                if fragments:
                    fragments.append(piece)
                    piece = "".join(fragments)
                    fragments.clear()
                delta = {"content": piece}
            else:
                delta = {key: d[key] for key in ("content", "reasoning_content") if d.get(key)}
            if d.get("tool_calls"):
                delta["tool_calls"] = [{**call, "index": len(result.calls) + j} for j, call in enumerate(d["tool_calls"])]
            if i not in seen:
                if chat:
                    delta = {"role": "assistant", **delta}
                elif data.echo and not jobs[i].get("prompt_logprobs"):
                    # With scores the engine already returns a complete prompt frame.
                    piece = jobs[i]["prompt"] + piece
                    result.parts.append(jobs[i]["prompt"])
                seen.add(i)
            result.append(d, collect=not data.stream)
            if data.stream:
                choice = {"index": i, "finish_reason": result.reason, "logprobs": scores(chat, d.get("logprobs"), result)}
                if chat:
                    choice["delta"] = delta
                else:
                    choice["text"] = piece
                frame = {**base, "choices": [choice], **({"usage": None} if include_usage else {})}
                if isinstance(d, PacketText) and len(jobs) == 1:
                    # This path only contains strings, integers and null. Keep
                    # the standard serializer for scores and structured data.
                    encoded = "data: " + to_json(frame).decode() + "\n\n"
                    # Flush the first visible token immediately. Every following
                    # delta marked 'more' is already decoded in this same packet.
                    if d.more and sent_text:
                        pending.append(encoded)
                        continue
                else:
                    encoded = sse(frame)
                if piece:
                    sent_text = True
                if pending:
                    pending.append(encoded)
                    encoded = "".join(pending)
                    pending.clear()
                yield encoded
            elif d.get("logprobs"):
                result.scores.extend(d["logprobs"])
        stats = usage(results, data.n)
        if data.stream:
            if include_usage:
                yield sse({**base, "choices": [], "usage": stats})
        else:
            choices = []
            for i, r in enumerate(results):
                item = {"message": r.message()} if chat else {"text": "".join(r.parts)}
                choices.append({"index": i, **item, "finish_reason": r.reason, "logprobs": scores(chat, r.scores, r)})
            yield {**base, "choices": choices, "usage": stats}
    except Exception as exc:
        if not data.stream:
            raise
        yield sse(error_body(safe_error(exc)))
    if data.stream:
        yield "data: [DONE]\n\n"


def anthropic_call(call: dict) -> dict:
    fn = call["function"]
    try:
        args = json.loads(fn["arguments"])
        if not isinstance(args, dict):
            raise ValueError
    except (ValueError, TypeError) as exc:
        raise ServiceError(502, "Invalid function arguments from model", "tool_arguments_error") from exc
    return {"type": "tool_use", "id": call["id"], "name": fn["name"], "input": args}


def event(kind: str, **params: Any) -> str:
    return sse({"type": kind, **params}, kind)


async def messages_events(events: AsyncIterator, stream: bool, request_id: str, model: str) -> AsyncIterator[str | dict]:
    result = Result()
    base = {
        "id": request_id,
        "type": "message",
        "model": model,
        "role": "assistant",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
    }
    start = True
    block = None
    index = 0
    try:
        async for _, d in events:
            result.append(d, collect=not stream)
            if not stream:
                continue
            if start:
                yield event(
                    "message_start",
                    message={
                        **base,
                        "usage": {"input_tokens": d.get("prompt_tokens", result.usage.get("prompt_tokens", 0)), "output_tokens": 0},
                    },
                )
                start = False
            for key, kind in [("reasoning_content", "thinking"), ("content", "text")]:
                if d.get(key):
                    if block != kind:
                        if block:
                            yield event("content_block_stop", index=index)
                            index += 1
                        block = kind
                        yield event("content_block_start", index=index, content_block={"type": kind, kind: ""})
                    yield event("content_block_delta", index=index, delta={"type": f"{kind}_delta", kind: d[key]})
            for call in d.get("tool_calls") or []:
                if block:
                    yield event("content_block_stop", index=index)
                    block = None
                    index += 1
                yield event("content_block_start", index=index, content_block={**anthropic_call(call), "input": {}})
                yield event(
                    "content_block_delta", index=index, delta={"type": "input_json_delta", "partial_json": call["function"]["arguments"]}
                )
                yield event("content_block_stop", index=index)
                index += 1
        stats = {"input_tokens": result.usage.get("prompt_tokens", 0), "output_tokens": result.usage.get("completion_tokens", 0)}
        stop = {"stop_reason": {"length": "max_tokens", "tool_calls": "tool_use"}.get(result.reason, "end_turn"), "stop_sequence": None}
        if result.stop_sequence is not None:
            stop = {"stop_reason": "stop_sequence", "stop_sequence": result.stop_sequence}
        if stream:
            if block:
                yield event("content_block_stop", index=index)
            yield event("message_delta", delta=stop, usage=stats)
            yield event("message_stop")
        else:
            blocks = []
            if result.reasoning:
                blocks.append({"type": "thinking", "thinking": "".join(result.reasoning)})
            if result.parts:
                blocks.append({"type": "text", "text": "".join(result.parts)})
            blocks.extend(anthropic_call(call) for call in result.calls)
            yield {**base, **stop, "content": blocks, "usage": stats}
    except Exception as exc:
        if not stream:
            raise
        yield sse(error_body(safe_error(exc), True), "error")
