# SPDX-License-Identifier: Apache-2.0
"""Exercise real protocol translation, reference template, and streaming decoder."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from serving.api import create_app
from serving.config import Config
from serving.service import Gateway
from serving.tests.test_api import CHAT, MSG, RESP, TEXT, TOOL, events
from serving.wire import Job, Packet


class ControlledRank:
    def __init__(self) -> None:
        self.jobs = []
        self.text = '{"name":"get_time","arguments":{"city":"深圳"}}'

    def ready(self) -> bool:
        return True

    async def stream(self, rank: int, job: Job) -> AsyncIterator[Packet]:
        self.jobs.append(job)
        for start in range(0, len(self.text), 2):
            yield Packet(job.id, list(map(ord, self.text[start : start + 2])), prompt_len=len(job.ids))
        if self.text == "hold":
            await asyncio.Future()
        yield Packet(job.id, finish="stop", prompt_len=len(job.ids))


def test_tool_roundtrip() -> None:
    rank = ControlledRank()
    gateway = Gateway(Config(backend="fixture", dp=1, ep=1), rank)
    gateway.accepting = True
    with TestClient(create_app(gateway)) as client:
        first = {"role": "user", "content": "time in Shenzhen?"}
        for path in (MSG, RESP, CHAT):
            rank.text = '{"name":"get_time","arguments":{"city":"深圳"}}'
            request = {"model": gateway.model}
            if path == MSG:
                request.update(
                    messages=[first],
                    max_tokens=128,
                    tools=[{"name": "get_time", "input_schema": {"type": "object"}}],
                    tool_choice={"type": "any"},
                )
            elif path == RESP:
                request.update(input=[first], tools=[{"type": "function", **TOOL["function"]}], tool_choice="required")
            else:
                request.update(messages=[first], tools=[TOOL], tool_choice="required")
            generated = client.post(path, json=request)
            assert generated.status_code == 200, generated.text
            assert rank.jobs[-1].params["so_args"]["schema_type"] == "json"
            data = generated.json()
            if path == MSG:
                content = data["content"]
                assert content[0]["input"]["city"] == "深圳"
                payload = {
                    "messages": [
                        first,
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": content[0]["id"], "content": "12:00"}]},
                    ],
                    "max_tokens": 128,
                }
            elif path == RESP:
                call = data["output"][0]
                payload = {
                    "previous_response_id": data["id"],
                    "input": [{"type": "function_call_output", "call_id": call["call_id"], "output": "12:00"}],
                }
            else:
                msg = data["choices"][0]["message"]
                payload = {"messages": [first, msg, {"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"], "content": "12:00"}]}
            rank.text = "这是结果"
            reply = client.post(path, json={**payload, "model": gateway.model, "stream": True})
            assert reply.status_code == 200, reply.text
            assert "12:00" in "".join(map(chr, rank.jobs[-1].ids))
            frames = events(reply.text)
            if path == MSG:
                text = "".join(e["delta"]["text"] for e in frames if e["type"] == "content_block_delta")
            elif path == RESP:
                text = "".join(e["delta"] for e in frames if e["type"] == "response.output_text.delta")
            else:
                text = "".join(e["choices"][0]["delta"].get("content", "") for e in frames)
            assert text == rank.text
            assert not gateway.active


def test_scored_echo_native_codec(monkeypatch: pytest.MonkeyPatch) -> None:
    class ScoreRank(ControlledRank):
        incomplete = False

        async def stream(self, rank: int, job: Job) -> AsyncIterator[Packet]:
            assert job.params["prompt_logprobs"] and job.params["top_logprobs"] == 0
            n = len(job.ids)
            yield Packet(
                job.id,
                gateway.codec.encode("!"),
                finish="length",
                prompt_len=n,
                scores=[(-0.1, [], [])],
                prompt_scores=[] if self.incomplete else [-0.2] * (n - 1),
            )

    monkeypatch.setenv("DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE", "off")
    rank = ScoreRank()
    model_dir = Path(__file__).resolve().parents[1] / "vendor" / "v41-tokenizer"
    gateway = Gateway(Config(dp=1, ep=1, model_dir=str(model_dir), max_model_len=200000), rank)
    gateway.accepting = True
    prompt = "❤️🌊中文"
    request = {"model": gateway.model, "prompt": prompt, "echo": True, "logprobs": 0, "max_tokens": 1}
    with TestClient(create_app(gateway)) as client:
        reply = client.post(TEXT, json=request).json()
        choice = reply["choices"][0]
        n = reply["usage"]["prompt_tokens"]
        assert n > 1 and choice["text"] == prompt + "!"
        assert choice["logprobs"]["text_offset"][-1] == len(prompt)
        assert choice["logprobs"]["token_logprobs"] == [None] + [-0.2] * (n - 1) + [-0.1]
        r = client.post(TEXT, json={**request, "prompt": "A " * 32769})
        assert r.status_code == 400 and "32768" in r.json()["error"]["message"]
        rank.incomplete = True
        failed = client.post(TEXT, json={**request, "stream": True})
        assert failed.status_code == 502 and failed.json()["error"]["code"] == "engine_error"
        assert not gateway.active


def test_cancel_after_opening_chunk() -> None:
    async def scenario() -> None:
        import httpx

        rank = ControlledRank()
        rank.text = "hold"
        gateway = Gateway(Config(backend="fixture", dp=1, ep=1), rank)
        gateway.accepting = True
        app = create_app(gateway)
        queue = asyncio.Queue()
        chunks = []
        first = asyncio.Event()

        async def send(message: dict) -> None:
            if message.get("body"):
                chunks.append(message["body"])
                first.set()

        scope = {
            "type": "http",
            "method": "POST",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "headers": [(b"content-type", b"application/json")],
            "path": CHAT,
            "query_string": b"",
        }
        body = {"model": gateway.model, "stream": True, "messages": [{"role": "user", "content": "hello"}]}
        queue.put_nowait({"type": "http.request", "body": json.dumps(body).encode()})
        task = asyncio.create_task(app(scope, queue.get, send))
        await asyncio.wait_for(first.wait(), 2)
        rid = events(chunks[0].decode())[0]["id"]
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://in-process") as client:
            r = await client.post("/v1/requests/" + rid + "/cancel")
            assert r.json()["cancelled_sequences"] == 1
            await asyncio.wait_for(task, 2)
            assert events(b"".join(chunks).decode())[-1]["error"]["code"] == "cancelled"
            assert not gateway.active and not app.state.inflight

    asyncio.run(scenario())
