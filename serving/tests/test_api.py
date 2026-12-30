# SPDX-License-Identifier: Apache-2.0
"""End-to-end HTTP and disconnect tests using a controlled async engine."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator

import pytest
from fastapi.testclient import TestClient

from serving.api import create_app
from serving.errors import ServiceError
from serving.responses import ResponseStore

MODEL = "deepseek/v4"
CHAT = "/v1/chat/completions"
RESP = "/v1/responses"
MSG = "/v1/messages"
TEXT = "/v1/completions"
BASE = {"model": MODEL, "messages": [{"role": "user", "content": "test"}]}
TOOL = {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}
CALL = {"type": "function", "id": "call_1", "function": {"name": "get_time", "arguments": '{"city":"深圳"}'}}
STATS = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5, "prompt_tokens_details": {"cached_tokens": 1}}


class Stub:
    model = MODEL
    online = True
    mode = "ok"

    def __init__(self) -> None:
        self.inputs = []
        self.closed = []
        self.started = asyncio.Event()

    def ready(self) -> bool:
        return self.online

    def metrics(self) -> str:
        return "test_metric 1\n"

    async def generate(self, request_id: str, body: dict) -> AsyncIterator[dict]:
        self.inputs.append((request_id, body))
        self.started.set()
        try:
            if self.mode == "wait":
                await asyncio.Future()
            if self.mode == "overload":
                raise ServiceError(429, "Queue full", "busy")
            if self.mode == "thought":
                yield {"reasoning_content": "算一算"}
            if body.get("tools"):
                yield {"tool_calls": [CALL], "finish_reason": "tool_calls", "usage": STATS}
                return
            yield {"content": "你"}
            if self.mode == "late":
                raise ServiceError(503, "Lost worker", "worker_error")
            if self.mode == "stall":
                await asyncio.Future()
            yield {"content": "好", "finish_reason": "length" if self.mode == "limit" else "stop", "usage": STATS}
        finally:
            self.closed.append(request_id)


@pytest.fixture()
def client() -> Iterator[TestClient]:
    with TestClient(create_app(Stub())) as c:
        yield c


def events(text: str) -> list[dict]:
    return [json.loads(s[6:]) for s in text.splitlines() if s.startswith("data: ") and s != "data: [DONE]"]


def test_boundary() -> None:
    with TestClient(create_app(Stub(), api_key="token", max_body_bytes=256)) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").status_code == 200
        assert c.get("/metrics").status_code == 401
        assert c.get("/v1/models", headers={"Authorization": "Bearer z"}).status_code == 401
        assert c.post(MSG, json=BASE).json()["error"]["type"] == "authentication_error"
        assert c.get("/v1/models", headers={"x-api-key": "token"}).json()["data"][0]["id"] == MODEL
        c.headers["authorization"] = "Bearer token"
        assert c.get("/v1/models/" + MODEL).json()["id"] == MODEL
        assert c.get("/v1/models/z").status_code == 404
        assert c.get("/metrics").text == "test_metric 1\n"
        assert c.post(CHAT, content="abc").status_code == 415
        assert c.post(CHAT, json={"data": "x" * 512}).status_code == 413
        assert c.post(CHAT, content=iter([b"x" * 150, b"y" * 150]), headers={"content-type": "application/json"}).status_code == 413
        assert c.post(CHAT, content="{", headers={"content-type": "application/json"}).status_code == 400
        c.app.state.service.online = False
        assert c.get("/ready").status_code == 503
        assert c.post(CHAT, json=BASE).status_code == 503


@pytest.mark.parametrize(
    "invalid",
    [
        {"n": 0},
        {"max_tokens": 0},
        {"messages": []},
        {"temperature": 10},
        {"seed": True},
        {"top_p": 0},
        {"top_k": 0},
        {"max_tokens": 5, "max_completion_tokens": 2},
        {"stop": [""]},
        {"not_implemented": True},
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}}]}]},
        {"top_logprobs": 5},
        {"logprobs": True, "stop": "END"},
        {"messages": [{"role": "tool", "content": "result"}]},
        {"tool_choice": "required"},
        {"response_format": {"type": "json_schema"}},
        {"tools": [TOOL, TOOL]},
    ],
)
def test_bad_chat(client: TestClient, invalid: dict) -> None:
    r = client.post(CHAT, json={**BASE, **invalid})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"
    assert not client.app.state.service.inputs


def test_chat(client: TestClient) -> None:
    service = client.app.state.service
    service.mode = "thought"
    r = client.post(CHAT, json={**BASE, "max_completion_tokens": 12, "stop": "!", "n": 2, "temperature": 0, "seed": 123})
    data = r.json()
    assert data["id"] == r.headers["x-request-id"]
    assert data["usage"]["total_tokens"] == 7
    assert data["usage"]["prompt_tokens_details"]["cached_tokens"] == 1
    assert data["choices"][0]["message"] == {"role": "assistant", "content": "你好", "reasoning_content": "算一算"}
    assert data["choices"][1]["finish_reason"] == "stop"
    assert len(set(service.closed)) == 2
    job = service.inputs[0][1]
    assert job["stop"] == ["!"] and job["max_tokens"] == 12 and job["seed"] == 123
    assert client.post(CHAT, json={**BASE, "model": "z"}).status_code == 404


def test_chat_stream(client: TestClient) -> None:
    body = {**BASE, "stream": True, "stream_options": {"include_usage": True}}
    r = client.post(CHAT, json=body)
    frames = events(r.text)
    assert r.text.endswith("data: [DONE]\n\n")
    assert frames[-1]["choices"] == [] and frames[-1]["usage"] == STATS
    assert frames[0]["choices"][0]["delta"]["role"] == "assistant"
    assert "".join(x["choices"][0]["delta"]["content"] for x in frames[:-1]) == "你好"
    assert all(f["id"] == r.headers["x-request-id"] for f in frames)
    assert frames[-2]["choices"][0]["finish_reason"] == "stop"
    assert client.app.state.service.closed == [r.headers["x-request-id"]]


def test_fanout(client: TestClient) -> None:
    payload = {"model": MODEL, "prompt": ["A", "B"], "n": 2, "echo": True}
    body = client.post(TEXT, json=payload).json()
    assert [c["text"] for c in body["choices"]] == ["A你好", "A你好", "B你好", "B你好"]
    assert body["usage"]["total_tokens"] == 14
    assert len(client.app.state.service.closed) == 4
    r = client.post(TEXT, json={**payload, "stream": True})
    assert [x["choices"][0]["index"] for x in events(r.text)][:4] == [0, 1, 2, 3]
    r = client.post(TEXT, json={"model": MODEL, "prompt": [1, 2, 3]})
    assert len(r.json()["choices"]) == 1
    assert client.post(TEXT, json={**payload, "n": 9}).status_code == 400


def test_chat_tools(client: TestClient) -> None:
    r = client.post(CHAT, json={**BASE, "tools": [TOOL], "tool_choice": "required"})
    assert r.json()["choices"][0]["message"]["tool_calls"] == [CALL]
    assert r.json()["choices"][0]["finish_reason"] == "tool_calls"
    r = client.post(CHAT, json={**BASE, "tools": [TOOL], "stream": True})
    delta = events(r.text)[0]["choices"][0]["delta"]
    assert delta["tool_calls"] == [{**CALL, "index": 0}]


def test_messages(client: TestClient) -> None:
    payload = {**BASE, "max_tokens": 12, "system": [{"type": "text", "text": "sys"}], "stop_sequences": ["#"]}
    r = client.post(MSG, json=payload)
    assert r.json()["content"] == [{"type": "text", "text": "你好"}]
    assert r.json()["stop_reason"] == "end_turn"
    job = client.app.state.service.inputs[-1][1]
    assert job["stop"] == ["#"] and job["messages"][0] == {"role": "system", "content": "sys"}
    frames = events(client.post(MSG, json={**payload, "stream": True}).text)
    assert [f["type"] for f in frames] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert frames[-2]["usage"] == {"input_tokens": 3, "output_tokens": 2}
    payload.update(tools=[{"name": "get_time", "input_schema": {"type": "object"}}], tool_choice={"type": "any"})
    r = client.post(MSG, json=payload).json()
    assert r["content"] == [{"type": "tool_use", "name": "get_time", "input": {"city": "深圳"}, "id": "call_1"}]
    assert r["stop_reason"] == "tool_use"
    payload["messages"] = [
        *payload["messages"],
        {"role": "assistant", "content": r["content"]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "12:00"}]},
    ]
    frames = events(client.post(MSG, json={**payload, "stream": True}).text)
    assert frames[2]["delta"]["type"] == "input_json_delta"
    assert client.app.state.service.inputs[-1][1]["messages"][-1] == {"role": "tool", "tool_call_id": "call_1", "content": "12:00"}


def test_responses_history(client: TestClient) -> None:
    base = {"model": MODEL, "input": "hello", "instructions": "temporary"}
    resp = client.post(RESP, json=base).json()
    uri = RESP + "/" + resp["id"]
    assert resp["status"] == "completed"
    assert resp["output"][0]["content"][0]["text"] == "你好"
    assert resp["usage"]["total_tokens"] == 5
    assert client.get(uri).json() == resp
    nxt = client.post(RESP, json={"model": MODEL, "input": "follow", "previous_response_id": resp["id"], "store": False}).json()
    assert client.get(RESP + "/" + nxt["id"]).status_code == 404
    turns = client.app.state.service.inputs[-1][1]["messages"]
    assert [m["content"] for m in turns] == ["hello", "你好", "follow"]
    assert client.delete(uri).json()["deleted"]
    assert client.get(uri).status_code == 404


def test_responses_replay(client: TestClient) -> None:
    client.app.state.service.mode = "thought"
    r = client.post(RESP, json={"model": MODEL, "input": "hi", "stream": True})
    frames = events(r.text)
    assert [f["sequence_number"] for f in frames] == list(range(len(frames)))
    assert frames[0]["type"] == "response.created"
    assert frames[-1]["type"] == "response.completed"
    assert [item["type"] for item in frames[-1]["response"]["output"]] == ["reasoning", "message"]
    uri = RESP + "/" + r.headers["x-request-id"]
    assert events(client.get(uri + "?stream=true&starting_after=2").text) == frames[3:]


def test_responses_tools(client: TestClient) -> None:
    payload = {"model": MODEL, "input": "test", "stream": True, "tools": [{"type": "function", **TOOL["function"]}]}
    frames = events(client.post(RESP, json=payload).text)
    item = frames[-1]["response"]["output"][0]
    assert item["type"] == "function_call"
    assert item["arguments"] == CALL["function"]["arguments"]
    assert any(f["type"] == "response.function_call_arguments.delta" for f in frames)
    r = client.post(
        RESP, json={"model": MODEL, "input": [item, {"type": "function_call_output", "call_id": item["call_id"], "output": "12:00"}]}
    )
    assert r.status_code == 200
    assert client.app.state.service.inputs[-1][1]["messages"][-1]["tool_call_id"] == "call_1"


def test_idempotency_and_background(client: TestClient) -> None:
    service = client.app.state.service
    service.mode = "wait"
    data = {"model": MODEL, "input": "first", "background": True}
    headers = {"Idempotency-Key": "once"}
    r = client.post(RESP, json=data, headers=headers).json()
    uri = RESP + "/" + r["id"]
    assert r["status"] == "queued"
    assert client.post(RESP, json=data, headers=headers).json()["id"] == r["id"]
    assert client.post(RESP, json={**data, "input": "second"}, headers=headers).status_code == 409
    assert client.post(uri + "/cancel").json()["status"] == "cancelled"
    assert client.get(uri).json()["status"] == "cancelled"
    assert len(service.inputs) == 1
    assert service.closed == [r["id"]]


def test_store_limit() -> None:
    with TestClient(create_app(Stub(), response_store=ResponseStore(capacity=1, journal_bytes=120))) as c:
        payload = {"model": MODEL, "input": "test"}
        first = c.post(RESP, json=payload).json()["id"]
        assert c.get(RESP + "/" + first + "?stream=true").status_code == 410
        c.post(RESP, json=payload)
        assert c.get(RESP + "/" + first).status_code == 404


def test_failure_modes(client: TestClient) -> None:
    service = client.app.state.service
    service.mode = "overload"
    assert client.post(CHAT, json={**BASE, "stream": True}).status_code == 429
    assert client.post(RESP, json={"model": MODEL, "input": "test"}).status_code == 429
    service.mode = "late"
    assert client.post(CHAT, json=BASE).status_code == 503
    frames = events(client.post(CHAT, json={**BASE, "stream": True}).text)
    assert frames[-1]["error"]["code"] == "worker_error"
    service.mode = "limit"
    assert client.post(RESP, json={"model": MODEL, "input": "test"}).json()["status"] == "incomplete"


@pytest.mark.parametrize(
    ("path", "body", "mode"),
    [
        (CHAT, BASE, "wait"),
        (CHAT, {**BASE, "stream": True}, "stall"),
        (TEXT, {"model": MODEL, "prompt": ["A", "B"], "n": 2, "stream": True}, "stall"),
        (MSG, {**BASE, "stream": True, "max_tokens": 16}, "stall"),
        (RESP, {"model": MODEL, "input": "abc"}, "wait"),
        (RESP, {"model": MODEL, "input": "abc", "stream": True}, "stall"),
    ],
)
def test_disconnect_ownership(path: str, body: dict, mode: str) -> None:
    async def scenario() -> None:
        service = Stub()
        service.mode = mode
        app = create_app(service)
        queue = asyncio.Queue()
        triggered = asyncio.Event()

        async def send(message: dict) -> None:
            if message["type"] == "http.response.body" and "你" in message.get("body", b"").decode():
                triggered.set()

        scope = {
            "type": "http",
            "method": "POST",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "headers": [(b"content-type", b"application/json")],
            "path": path,
            "query_string": b"",
        }
        queue.put_nowait({"type": "http.request", "body": json.dumps(body).encode()})
        run = asyncio.create_task(app(scope, queue.get, send))
        await asyncio.wait_for(service.started.wait(), 2)
        if mode == "stall":
            await asyncio.wait_for(triggered.wait(), 2)
        queue.put_nowait({"type": "http.disconnect"})
        await asyncio.wait_for(run, 2)
        assert set(service.closed) == {rid for rid, _ in service.inputs}
        if path == RESP:
            assert app.state.response_store.lookup(service.inputs[0][0]).data["status"] == "cancelled"

    asyncio.run(scenario())


def test_scores() -> None:
    class Scoring(Stub):
        async def generate(self, request_id: str, body: dict) -> AsyncIterator[dict]:
            assert body["logprobs"] and body["top_logprobs"] == 1
            for piece in ["你", "好"]:
                entry = {"token": piece, "bytes": list(piece.encode()), "logprob": -0.1}
                yield {"content": piece, "logprobs": [{**entry, "top_logprobs": [entry]}]}
            yield {"finish_reason": "stop", "usage": STATS}

    with TestClient(create_app(Scoring())) as client:
        r = client.post(CHAT, json={**BASE, "logprobs": True, "top_logprobs": 1})
        content = r.json()["choices"][0]["logprobs"]["content"]
        assert [t["token"] for t in content] == ["你", "好"]
        r = client.post(TEXT, json={"model": MODEL, "prompt": "test", "logprobs": 1})
        scores = r.json()["choices"][0]["logprobs"]
        assert scores["text_offset"] == [0, 1] and scores["top_logprobs"] == [{"你": -0.1}, {"好": -0.1}]
        r = client.post(TEXT, json={"model": MODEL, "prompt": "test", "stream": True, "logprobs": 1})
        assert events(r.text)[1]["choices"][0]["logprobs"]["text_offset"] == [1]


class ScoredEcho(Stub):
    """One prompt frame followed by a character split between two byte-level tokens."""

    async def generate(self, request_id: str, body: dict) -> AsyncIterator[dict]:
        assert body["prompt_logprobs"] is True and body["logprobs"] is True and body["top_logprobs"] == 0
        prompt = body["prompt"]

        def score(raw: bytes, value: float | None) -> dict:
            return {"token": raw.decode(errors="replace"), "bytes": list(raw), "logprob": value, "top_logprobs": []}

        yield {"content": prompt, "logprobs": [score(prompt[0].encode(), None), score(prompt[1:].encode(), -0.1)]}
        raw = "猫".encode()
        yield {"content": "", "logprobs": [score(raw[:1], -0.2)]}
        yield {"content": "猫", "logprobs": [score(raw[1:], -0.3)]}
        yield {
            "content": "!",
            "logprobs": [score(b"!", -0.4)],
            "finish_reason": "length",
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        }


def test_scored_echo() -> None:
    prompts = ["甲乙", "🌙 moon"]
    payload = {"model": MODEL, "prompt": prompts, "n": 2, "echo": True, "logprobs": 0}
    with TestClient(create_app(ScoredEcho())) as client:
        reply = client.post(TEXT, json=payload).json()
        streamed = client.post(TEXT, json={**payload, "stream": True, "stream_options": {"include_usage": True}})
    frames = events(streamed.text)
    assert streamed.text.endswith("data: [DONE]\n\n")
    assert frames[-1]["usage"] == reply["usage"] == {"prompt_tokens": 4, "completion_tokens": 12, "total_tokens": 16}
    assert len(reply["choices"]) == 4
    for i, choice in enumerate(reply["choices"]):
        prompt = prompts[i // 2]
        scores = choice["logprobs"]
        chunks = [c for frame in frames for c in frame["choices"] if c["index"] == i]
        assert chunks[0]["text"] == prompt
        assert choice["text"] == "".join(c["text"] for c in chunks) == prompt + "猫!"
        assert scores["tokens"][:2] == [prompt[0], prompt[1:]]
        assert scores["text_offset"] == [0, 1, len(prompt), len(prompt), len(prompt) + 1]
        assert scores["token_logprobs"] == [None, -0.1, -0.2, -0.3, -0.4]
        assert scores["top_logprobs"] == [{}] * 5
        for key, values in scores.items():
            assert [value for c in chunks for value in c["logprobs"][key]] == values


@pytest.mark.parametrize(
    "invalid",
    [
        {"logprobs": 1},
        {"logprobs": False},
        {"prompt": [1, 2]},
        {"prompt": [[1], [2]]},
        {"stop": ["!"]},
        {"echo": False, "stop": "!"},
        {"prompt_logprobs": True},
    ],
)
def test_bad_scored_echo(client: TestClient, invalid: dict) -> None:
    r = client.post(TEXT, json={"model": MODEL, "prompt": "test", "logprobs": 0, "echo": True, **invalid})
    assert r.status_code == 400 and not client.app.state.service.inputs


def test_multimodal_and_schema(client: TestClient) -> None:
    url = "data:image/png;base64,AAAA"
    media = {"type": "image_url", "image_url": {"url": url}}
    fmt = {"type": "json_schema", "name": "sample", "schema": {"type": "object"}, "strict": True}
    inputs = [{"role": "user", "content": [{"type": "input_text", "text": "describe"}, {"type": "input_image", "image_url": url}]}]
    assert client.post(RESP, json={"model": MODEL, "input": inputs, "text": {"format": fmt}}).status_code == 200
    job = client.app.state.service.inputs[-1][1]
    assert job["messages"][0]["content"][-1] == media
    assert job["response_format"]["json_schema"]["schema"] == {"type": "object"}
    blocks = [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]}]
    assert client.post(MSG, json={"model": MODEL, "messages": blocks, "max_tokens": 32}).status_code == 200
    assert client.app.state.service.inputs[-1][1]["messages"][0]["content"] == [media]


def test_concurrent_pairs() -> None:
    import httpx

    async def scenario() -> None:
        service = Stub()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(service)), base_url="http://in-process") as client:
            tasks = [client.post(CHAT, json={**BASE, "stream": bool(i % 2), "n": 2}) for i in range(24)]
            replies = await asyncio.gather(*tasks)
            assert all(r.status_code == 200 for r in replies)
            assert len({r.headers["x-request-id"] for r in replies}) == 24
            assert len(set(service.closed)) == 48
            repeat = [client.post(RESP, json={"model": MODEL, "input": "same"}, headers={"Idempotency-Key": "duplicate"}) for _ in range(8)]
            results = await asyncio.gather(*repeat)
            assert len({r.json()["id"] for r in results}) == 1
            assert len(service.inputs) == 49

    asyncio.run(scenario())
