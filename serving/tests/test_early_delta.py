# SPDX-License-Identifier: Apache-2.0
"""Check the early decoder join against the existing packet-delta wire format."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from pathlib import Path
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from serving import api
from serving.api_stream import multiplex, openai_events
from serving.codec import BYTE_MAP, Codec, Decoder
from serving.config import Config
from serving.protocol import Chat, Text
from serving.tests.test_api import CHAT, MSG, TEXT, TOOL
from serving.tests.test_fast_sse import Packets, setup
from serving.wire import Packet


@pytest.mark.parametrize(
    "path,options,eligible",
    [
        (CHAT, {"reasoning_effort": "none"}, True),
        (TEXT, {}, True),
        (CHAT, {"stream": False}, False),
        (CHAT, {"stop": ["STOP"]}, False),
        (CHAT, {"thinking": {"type": "enabled"}}, False),
        (CHAT, {"response_format": {"type": "json_object"}}, False),
        (CHAT, {"tools": [TOOL]}, False),
        (TEXT, {"echo": True}, False),
        (MSG, {}, False),
    ],
)
def test_http_matches_packet_delta(monkeypatch: pytest.MonkeyPatch, path: str, options: dict, eligible: bool) -> None:
    # Freeze request IDs and timestamps so we can compare every byte.
    monkeypatch.setattr(api, "uuid4", lambda: UUID(int=999))
    feed = Decoder.feed
    observed: list[tuple[bool, int]] = []

    def record(self: Decoder, packet: Packet, *, early_delta: bool = False) -> list[dict]:
        events = feed(self, packet, early_delta=early_delta)
        observed.append((early_delta, len(events)))
        return events

    monkeypatch.setattr(Decoder, "feed", record)

    def run(early: bool) -> bytes:
        observed.clear()
        monkeypatch.setenv("DEEPINFER_EARLY_DELTA", "1" if early else "0")
        start = "想</think>甲乙丙" if "thinking" in options else "甲乙丙"
        backend = Packets((start, "🚀\n\t\r", '引号"\\\x00ST', "OP余文"))
        service = setup(monkeypatch, backend, True, merge=True)
        payload = {"model": service.model, "max_tokens": 64, "stream": True, **options}
        if path == TEXT:
            payload["prompt"] = "hello"
        else:
            payload["messages"] = [{"role": "user", "content": "hello"}]
        if path != MSG and payload["stream"]:
            payload["stream_options"] = {"include_usage": True}
        with TestClient(api.create_app(service)) as client:
            result = client.post(path, json=payload)
            assert result.status_code == 200, result.text
            assert b'"error"' not in result.content
        assert not service.active and backend.closed.is_set()
        assert observed and all(flag == (early and eligible) for flag, _ in observed)
        if eligible:
            # Neither the first nor the last packet is joined in Decoder.feed.
            assert [n for _, n in observed] == [3, 1 if early else 4, 1 if early else 7, 5]
        return result.content

    assert run(False) == run(True)


@pytest.mark.parametrize("fast,merge", [(False, False), (True, False), (False, True)])
def test_requires_both_existing_flags(monkeypatch: pytest.MonkeyPatch, fast: bool, merge: bool) -> None:
    monkeypatch.setenv("DEEPINFER_EARLY_DELTA", "1")
    assert not setup(monkeypatch, Packets(("abc",)), fast, merge=merge).early_delta


@pytest.mark.parametrize("options", [{"n": 2}, {"prompt": ["one", "two"]}, {"logprobs": 0}, {"echo": True, "logprobs": 0}])
def test_never_enables_for_multiple_jobs_or_scores(options: dict) -> None:
    class Stub:
        early_delta = True

        async def generate(self, request_id: str, body: dict) -> AsyncIterator[dict]:
            # The normal service interface does not take an early_delta argument.
            yield {"finish_reason": "length"}

    async def run() -> None:
        data = Text.model_validate({"model": "test", "stream": True, "prompt": "x", **options})
        jobs = data.jobs()
        assert len([d async for _, d in multiplex(Stub(), "id", jobs, openai=data)]) == len(jobs)

    asyncio.run(run())


def test_real_bpe_invisible_tokens_and_local_eos() -> None:
    model = Path(__file__).resolve().parents[1] / "vendor" / "v41-tokenizer"
    codec = Codec(Config(model_dir=str(model)))
    byte_ids = {n: codec.tokenizer.token_to_id(c) for c, n in BYTE_MAP.items()}
    parts = [b"\xe9", b"\xa6\x96abc", b"\xf0\x9f", b"\x9a\x80xy", b"end"]
    packets = [Packet("id", [byte_ids[b] for b in part], prompt_len=11, cached=4) for part in parts]
    # An EOS embedded in an otherwise nonterminal packet must take the normal
    # path and stop counting immediately, even with trailing token IDs.
    packets[-1].tokens.extend((codec.eos, byte_ids[65]))

    def decode(early: bool) -> list[list[dict]]:
        _, decoder = codec.prepare("id", {"prompt": "test"})
        return [decoder.feed(packet, early_delta=early) for packet in packets]

    before, after = decode(False), decode(True)
    assert after[0] == after[2] == []
    assert after[:3] == before[:3]
    assert after[1][0] == {"content": "首", "prompt_tokens": 11}
    assert after[3] == [{"content": "🚀xy"}]
    assert "".join(d["content"] for d in before[3]) == after[3][0]["content"]
    assert after[4] == before[4] and len(after[4]) == 4
    last = after[4][-1]
    assert last["finish_reason"] == "stop"
    assert last["usage"]["completion_tokens"] == sum(map(len, parts)) + 1
    assert last["usage"]["prompt_tokens_details"] == {"cached_tokens": 4}


def test_first_visible_and_cancel_while_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        monkeypatch.setenv("DEEPINFER_EARLY_DELTA", "1")
        backend = Packets(("甲乙丙", "never"), wait=True)
        service = setup(monkeypatch, backend, True, merge=True)
        data = Chat(model=service.model, messages=[{"role": "user", "content": "hello"}], stream=True)
        jobs = data.jobs()
        async with (
            asyncio.timeout(3),
            aclosing(multiplex(service, "id", jobs, openai=data)) as raw,
            aclosing(openai_events(raw, data, "id", jobs)) as frames,
        ):
            for text in ("甲", "乙丙"):
                frame = await anext(frames)
                assert isinstance(frame, str) and json.loads(frame[6:])["choices"][0]["delta"]["content"] == text
                assert backend.read == 1 and not backend.stalled.is_set()
            waiting = asyncio.create_task(anext(frames))
            await backend.stalled.wait()
            assert await service.cancel("id")
            cancelled = await waiting
            assert isinstance(cancelled, str) and json.loads(cancelled[6:])["error"]["code"] == "cancelled"
            assert await anext(frames) == "data: [DONE]\n\n"
        assert backend.closed.is_set() and not service.active

    asyncio.run(run())
