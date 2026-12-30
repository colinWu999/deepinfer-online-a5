"""Same HTTP contracts with and without spawned parser workers."""

from __future__ import annotations

import asyncio
import json
from array import array
from concurrent.futures.process import BrokenProcessPool

import pytest
from fastapi.testclient import TestClient

from serving.api import create_app
from serving.api_parser import ParsePool
from serving.bench950 import Prompts, options
from serving.tests.test_api import MODEL, TEXT, Stub


def test_large_prompts_use_spun_up_pool_and_return_exact_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPINFER_API_PARSE_WORKERS", "2")
    body = Prompts(options([]), MODEL, bytes(16)).make(17)
    raw = body.head + body.marker + body.tail
    expected = json.loads(raw)["prompt"]
    assert len(expected) == 100352
    original = ParsePool.validate
    parsed = []

    async def track(self: ParsePool, buf: bytearray):
        result = await original(self, buf)
        if result is not None:
            parsed.append(result)
        return result

    monkeypatch.setattr(ParsePool, "validate", track)
    service = Stub()
    with TestClient(create_app(service, api_key="public-test-key", max_body_bytes=2 << 20)) as client:
        headers = {"Content-Type": "application/json"}
        assert client.post(TEXT, headers=headers, content=raw).status_code == 401
        headers["Authorization"] = "Bearer public-test-key"
        assert client.post(TEXT, headers=headers, content=raw * 5).status_code == 413
        assert not parsed
        reply = client.post(TEXT, headers=headers, content=iter((body.head, body.marker, body.tail)))
        assert reply.status_code == 200, reply.text
        assert len(parsed) == 1 and isinstance(parsed[0].prompt, array)
        assert service.inputs[-1][1]["prompt"] is parsed[0].prompt
        assert parsed[0].prompt.tolist() == expected
        batch = {"model": MODEL, "prompt": [expected, [0, 1]], "n": 2, "stream": True}
        result = client.post(TEXT, headers=headers, json=batch)
        assert result.status_code == 200 and "data: [DONE]" in result.text
        assert [list(item[1]["prompt"]) for item in service.inputs[-4:]] == [expected, expected, [0, 1], [0, 1]]
        assert len(parsed) == 2
        assert client.post(TEXT, headers=headers, json={"model": MODEL, "prompt": "中英 text" * 13000}).status_code == 200
        assert len(parsed) == 3


def test_large_invalid_prompts_preserve_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = b'{"model":' + json.dumps(MODEL).encode() + b',"prompt":[' + b"2047," * 15000
    invalid = [prefix + token + b"]}" for token in (b"-1", b"2147483648", b"true", b"1.0", b"null", b"NaN", b'"2"', b"1,")]
    invalid.extend([prefix + b'1],"user":"\\ud800"}', prefix + b'1],"extra":1}', prefix + b"-"])
    results = []
    for workers in ("0", "1"):
        monkeypatch.setenv("DEEPINFER_API_PARSE_WORKERS", workers)
        with TestClient(create_app(Stub())) as client:
            responses = [client.post(TEXT, content=raw, headers={"Content-Type": "application/json"}) for raw in invalid]
            assert all(r.status_code == 400 for r in responses)
            results.append([r.json() for r in responses])
    assert results[0] == results[1]


def test_disconnect_keeps_slot_until_child_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    asyncio.run(_disconnect(monkeypatch))


async def _disconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = ParsePool(1)
    body = bytearray(70000)
    loop = asyncio.get_running_loop()
    async with parser.lifecycle():
        future = loop.create_future()
        with monkeypatch.context() as patch:
            patch.setattr(loop, "run_in_executor", lambda *args: future)
            task = asyncio.create_task(parser.validate(body))
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not future.cancelled()
            await parser.slots.acquire()
            assert parser.slots.locked()
            future.set_result(None)
            await asyncio.sleep(0)
            assert not parser.slots.locked()
            parser.slots.release()
    assert parser.pool is None


def test_broken_process_uses_inline_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    asyncio.run(_broken_process(monkeypatch))


async def _broken_process(monkeypatch: pytest.MonkeyPatch) -> None:
    for value in (-1, 17):
        with pytest.raises(ValueError, match="PARSE_WORKERS"):
            ParsePool(value)
    parser = ParsePool(1)
    async with parser.lifecycle():

        def crashed(*args: object) -> None:
            raise BrokenProcessPool()

        with monkeypatch.context() as patch:
            patch.setattr(asyncio.get_running_loop(), "run_in_executor", crashed)
            assert await parser.validate(bytearray(70000)) is None
            assert parser.pool is None
