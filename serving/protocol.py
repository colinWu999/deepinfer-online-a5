# SPDX-License-Identifier: Apache-2.0
"""Validate public protocols and translate to the engine's single-choice request."""

from __future__ import annotations

import json
from array import array
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    FailFast,
    Field,
    PlainSerializer,
    StrictInt,
    ValidateAs,
    ValidationError,
    WithJsonSchema,
    model_validator,
)

from .errors import ServiceError
from .wire import PACK_THRESHOLD


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class StreamOptions(Strict):
    include_usage: bool = False


class Sampling(Strict):
    model: str = Field(min_length=1)
    temperature: float = Field(default=1, ge=0, le=2)
    top_p: float = Field(default=1, gt=0, le=1)
    top_k: int = Field(default=-1, ge=-1, le=2147483647)
    stream: bool = False

    @model_validator(mode="after")
    def validate_sampling(self) -> Sampling:
        if not self.top_k:
            raise ValueError("top_k must be -1 or positive")
        return self


class Completion(Sampling):
    n: int = Field(default=1, ge=1, le=16)
    seed: int | None = Field(default=None, ge=-(2**63), lt=2**64)
    max_tokens: int | None = Field(default=None, ge=1, le=2**31 - 1)
    stop: str | list[str] | None = None
    user: str | None = None
    stream_options: StreamOptions | None = None
    frequency_penalty: float = Field(default=0, ge=0, le=0)
    presence_penalty: float = Field(default=0, ge=0, le=0)

    def params(self) -> dict:
        result = self.model_dump(include={"max_tokens", "temperature", "top_p", "top_k", "seed", "stop"}, exclude_none=True)
        if self.stop is not None:
            stops = [self.stop] if isinstance(self.stop, str) else self.stop
            if not 1 <= len(stops) <= 16 or not all(0 < len(x) <= 1024 for x in stops):
                raise ServiceError(400, "stop must contain 1 to 16 nonempty strings of up to 1024 characters")
            result["stop"] = stops
        if self.stream_options and not self.stream:
            raise ServiceError(400, "stream_options requires stream=true")
        return result


def _checked_ids(values: list[int]) -> list[int] | array[int]:
    """Only called AFTER strict element validation. Never coerce floats or booleans."""
    if len(values) < PACK_THRESHOLD:
        if values and (min(values) < 0 or max(values) >= 2**31):
            raise ValueError("Token ID outside int32 range")
        return values
    # array('i') raises on overflow, unlike an unchecked NumPy conversion.
    # The same packed buffer goes to all choices and the rank transport.
    try:
        packed = array("i", values)
    except OverflowError as exc:
        raise ValueError("Token ID outside int32 range") from exc
    if packed.itemsize != 4 or np.asarray(packed).min() < 0:
        raise ValueError("Expected nonnegative int32 token IDs")
    return packed


# Reject an incompatible union arm on the first element. Otherwise a valid
# 100k-token array builds 100k validation errors for the list[str] branch.
TokenIds = Annotated[
    list[int] | array,
    ValidateAs(Annotated[list[StrictInt], FailFast()], _checked_ids),
    PlainSerializer(list, return_type=list[int]),
    WithJsonSchema({"type": "array", "items": {"type": "integer", "minimum": 0, "exclusiveMaximum": 2**31}}),
]


class Text(Completion):
    prompt: str | Annotated[list[str], FailFast()] | TokenIds | Annotated[list[TokenIds], FailFast()]
    echo: bool = False
    logprobs: int | None = Field(default=None, ge=0, le=20)

    def jobs(self) -> list[dict]:
        params = self.params()
        params.setdefault("max_tokens", 16)
        if self.logprobs is not None:
            if self.stop:
                raise ServiceError(400, "logprobs with stop is unsupported")
            if self.echo:
                if self.logprobs != 0:
                    raise ServiceError(400, "Scored echo requires logprobs=0. Prompt alternatives are unavailable.")
                params["prompt_logprobs"] = True
            params.update(logprobs=True, top_logprobs=self.logprobs)
        prompts = self.prompt
        if isinstance(prompts, str) or (prompts and isinstance(prompts[0], int)):
            prompts = [prompts]
        if not prompts or not all(prompts) or len(prompts) * self.n > 16:
            raise ServiceError(400, "Supply nonempty prompts. Batch size times n must be at most 16.")
        if self.echo and not all(isinstance(p, str) for p in prompts):
            raise ServiceError(400, "echo requires text prompts")
        return [{**params, "prompt": p} for p in prompts for _ in range(self.n)]


class Message(Strict):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict] | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    reasoning_content: str | None = None

    def normalize(self) -> dict:
        obj = self.model_dump(exclude_none=True)
        if self.role == "developer":
            obj["role"] = "system"
        if self.role == "tool" and not self.tool_call_id:
            raise ServiceError(400, "Tool results require tool_call_id")
        if self.role != "assistant" and self.reasoning_content is not None:
            raise ServiceError(400, "Only assistant messages can include reasoning_content")
        if self.role != "tool" and self.tool_call_id is not None:
            raise ServiceError(400, "Only tool messages can reference tool_call_id")
        if self.tool_calls and self.role != "assistant":
            raise ServiceError(400, "Only assistant messages can request tool calls")
        if self.content is None:
            if not self.tool_calls:
                raise ServiceError(400, "Message requires content or tool_calls")
            obj["content"] = ""
        if isinstance(self.content, list):
            if not self.content:
                raise ServiceError(400, "Empty content array")
            for part in self.content:
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    continue
                if part.get("type") == "image_url" and self.role == "user":
                    image = part.get("image_url")
                    uri = image.get("url") if isinstance(image, dict) else None
                    if isinstance(uri, str) and uri.startswith("data:image/") and ";base64," in uri:
                        continue
                raise ServiceError(400, "Expected text or an inline image_url data URI in user content")
            if all(p["type"] == "text" for p in self.content):
                obj["content"] = "".join(p["text"] for p in self.content)
        for call in self.tool_calls or []:
            fn = call.get("function")
            if (
                call.get("type") != "function"
                or not isinstance(call.get("id"), str)
                or not isinstance(fn, dict)
                or not isinstance(fn.get("name"), str)
                or not isinstance(fn.get("arguments"), str)
            ):
                raise ServiceError(400, "Invalid assistant tool call")
        return obj


class Function(Strict):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    description: str | None = None
    parameters: dict = Field(default_factory=lambda: {"type": "object", "properties": {}})
    strict: bool | None = None


class Tool(Strict):
    type: Literal["function"]
    function: Function


class Thinking(Strict):
    type: Literal["enabled", "disabled"]


class Chat(Completion):
    messages: list[Message] = Field(min_length=1)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=2**31 - 1)
    response_format: dict | None = None
    tools: list[Tool] | None = Field(default=None, max_length=128)
    tool_choice: Literal["auto", "none", "required"] | dict | None = None
    thinking: Thinking | None = None
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = Field(default=None, ge=0, le=20)
    store: Literal[False] | None = None

    def jobs(self) -> list[dict]:
        if self.reasoning_effort == "none":
            if self.thinking and self.thinking.type == "enabled":
                raise ServiceError(400, "reasoning_effort=none conflicts with enabled thinking")
            self.thinking = Thinking(type="disabled")
            self.reasoning_effort = None
        if self.reasoning_effort and self.thinking and self.thinking.type == "disabled":
            raise ServiceError(400, "reasoning_effort requires thinking")
        if self.max_tokens and self.max_completion_tokens:
            raise ServiceError(400, "Specify either max_tokens or max_completion_tokens")
        params = self.params()
        params["max_tokens"] = self.max_tokens or self.max_completion_tokens or 512
        params["messages"] = [m.normalize() for m in self.messages]
        if self.top_logprobs is not None and not self.logprobs:
            raise ServiceError(400, "top_logprobs requires logprobs=true")
        if self.logprobs:
            if (
                self.tools
                or self.stop
                or self.reasoning_effort
                or (self.thinking and self.thinking.type == "enabled")
                or (self.response_format and self.response_format.get("type") != "text")
            ):
                raise ServiceError(400, "logprobs requires plain generation without tools, thinking, stop strings or output constraints")
            params.update(logprobs=True, top_logprobs=self.top_logprobs or 0)
        if self.response_format is not None:
            fmt = self.response_format
            schema = fmt.get("json_schema")
            if fmt.get("type") == "json_schema":
                if not isinstance(schema, dict) or not isinstance(schema.get("schema"), dict):
                    raise ServiceError(400, "response_format.json_schema.schema is required")
            elif fmt.get("type") in ("regex", "ebnf"):
                grammar = fmt.get(fmt["type"])
                if not isinstance(grammar, str) or not grammar:
                    raise ServiceError(400, "Provide a nonempty grammar under the corresponding format key")
            elif fmt.get("type") not in ("text", "json_object"):
                raise ServiceError(400, "Invalid response_format.type")
        params.update(
            self.model_dump(include={"tools", "tool_choice", "response_format", "thinking", "reasoning_effort"}, exclude_none=True)
        )
        names = [tool.function.name for tool in self.tools or []]
        if len(names) != len(set(names)):
            raise ServiceError(400, "Duplicate tool names")
        choice = self.tool_choice
        if isinstance(choice, dict):
            fn = choice.get("function")
            if choice.get("type") != "function" or not isinstance(fn, dict) or fn.get("name") not in names:
                raise ServiceError(400, "tool_choice must reference an available function")
        elif choice == "required" and not names:
            raise ServiceError(400, "tool_choice=required needs tools")
        return [params.copy() for _ in range(self.n)]


def validation_message(exc: ValidationError) -> str:
    err = exc.errors()[0]
    loc = ".".join(str(x) for x in err["loc"])[:128]
    return f"{loc}: {err['msg']}"


def as_chat(data: dict) -> dict:
    try:
        return Chat.model_validate(data).jobs()[0]
    except ValidationError as exc:
        raise ServiceError(400, validation_message(exc)) from exc


def text_blocks(blocks: Any) -> str:
    if isinstance(blocks, str):
        return blocks
    if isinstance(blocks, list) and all(
        isinstance(b, dict) and b.get("type") in ("text", "input_text", "output_text") and isinstance(b.get("text"), str) for b in blocks
    ):
        return "".join(b["text"] for b in blocks)
    raise ServiceError(400, "Expected text or a list of text blocks")


def image(uri: Any) -> dict:
    return {"type": "image_url", "image_url": {"url": uri}}


def tool_call(id_: str, name: str, args: str) -> dict:
    return {"type": "function", "id": id_, "function": {"name": name, "arguments": args}}


class Messages(Sampling):
    max_tokens: int = Field(ge=1, le=2**31 - 1)
    messages: list[dict] = Field(min_length=1)
    system: str | list[dict] | None = None
    tools: list[dict] | None = None
    tool_choice: dict | None = None
    thinking: Thinking | None = None
    stop_sequences: list[str] | None = None

    def job(self) -> dict:
        history = []
        if self.system:
            history.append({"role": "system", "content": text_blocks(self.system)})
        for msg in self.messages:
            role = msg.get("role")
            if role not in ("user", "assistant"):
                raise ServiceError(400, "Messages role must be user or assistant")
            content = msg.get("content")
            if isinstance(content, str):
                history.append(msg)
                continue
            if not isinstance(content, list) or not content:
                raise ServiceError(400, "Message requires a nonempty content array")
            text, calls, thought = [], [], ""
            for b in content:
                if not isinstance(b, dict):
                    raise ServiceError(400, "Invalid content block")
                kind = b.get("type")
                if kind == "text":
                    text.append({"type": "text", "text": b.get("text")})
                elif kind == "tool_use" and role == "assistant":
                    calls.append(tool_call(b.get("id"), b.get("name"), json.dumps(b.get("input", {}), ensure_ascii=False)))
                elif kind == "thinking" and role == "assistant" and isinstance(b.get("thinking"), str):
                    thought += b["thinking"]
                elif kind == "tool_result" and role == "user":
                    if text:
                        raise ServiceError(400, "Place tool_result blocks before text")
                    history.append({"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": text_blocks(b.get("content"))})
                elif kind == "image" and isinstance(b.get("source"), dict) and b["source"].get("type") == "base64":
                    source = b["source"]
                    text.append(image(f"data:{source.get('media_type')};base64,{source.get('data')}"))
                else:
                    raise ServiceError(400, "Unsupported Messages content block")
            if text or calls or thought:
                history.append({"role": role, "content": text or "", "tool_calls": calls or None, "reasoning_content": thought or None})
        body = self.model_dump(exclude_none=True, exclude={"messages", "system", "tools", "tool_choice", "stop_sequences"})
        body["messages"] = history
        if self.stop_sequences:
            body["stop"] = self.stop_sequences
        if self.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.get("name"),
                        "description": t.get("description"),
                        "parameters": t.get("input_schema"),
                        "strict": t.get("strict"),
                    },
                }
                for t in self.tools
            ]
        if self.tool_choice:
            choice = self.tool_choice.get("type")
            if choice == "tool":
                body["tool_choice"] = {"type": "function", "function": {"name": self.tool_choice.get("name")}}
            elif choice in ("auto", "any", "none"):
                body["tool_choice"] = "required" if choice == "any" else choice
            else:
                raise ServiceError(400, "Invalid tool_choice")
        return as_chat(body)
