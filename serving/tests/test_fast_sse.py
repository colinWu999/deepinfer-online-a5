# SPDX-License-Identifier: Apache-2.0
"""Verify write coalescing and optional plain-text deltas at worker packet boundaries."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from types import SimpleNamespace

import pytest

from serving import api_stream
from serving.api_stream import multiplex, openai_events
from serving.config import Config
from serving.pool import RankPool
from serving.protocol import Chat, Text
from serving.service import Gateway
from serving.wire import Job, Packet


class Packets(RankPool):
    def __init__(self, pieces: tuple[str, ...], *, wait: bool = False) -> None:
        self.pieces = pieces
        self.wait = wait
        self.stalled = asyncio.Event()
        self.closed = asyncio.Event()
        self.read = 0

    def ready(self) -> bool:
        return True

    async def stream(self, rank: int, job: Job) -> AsyncIterator[Packet]:
        try:
            for i, piece in enumerate(self.pieces):
                if self.wait and i == 1:
                    self.stalled.set()
                    await asyncio.Future()
                self.read += 1
                yield Packet(job.id, list(map(ord, piece)), "length" if i == len(self.pieces) - 1 else "", len(job.ids))
        finally:
            self.closed.set()


def setup(monkeypatch: pytest.MonkeyPatch, packets: Packets, fast: bool, *, merge: bool = False) -> Gateway:
    monkeypatch.setenv("DEEPINFER_FAST_SSE", "1" if fast else "0")
    monkeypatch.setenv("DEEPINFER_PACKET_DELTA", "1" if merge else "0")
    monkeypatch.setattr(api_stream, "time", SimpleNamespace(time=lambda: 1700000000))
    service = Gateway(Config(backend="fixture", dp=1, ep=1), packets)
    service.accepting = True
    return service


async def chunks(service: Gateway, data: Chat | Text) -> AsyncIterator[str]:
    jobs = data.jobs()
    async with (
        aclosing(multiplex(service, "request", jobs)) as raw,
        aclosing(openai_events(raw, data, "request", jobs)) as encoded,
    ):
        async for chunk in encoded:
            assert isinstance(chunk, str)
            yield chunk


@pytest.mark.parametrize("chat", [True, False])
@pytest.mark.parametrize("usage", [False, True])
def test_packet_text_keeps_every_frame_and_order(monkeypatch: pytest.MonkeyPatch, chat: bool, usage: bool) -> None:
    asyncio.run(_packet_text_keeps_every_frame_and_order(monkeypatch, chat, usage))


async def _packet_text_keeps_every_frame_and_order(monkeypatch: pytest.MonkeyPatch, chat: bool, usage: bool) -> None:
    pieces = ("首字😊", "中\n\t\r", '"\\\x00', "\u2028~末")
    params = dict(model='model"测试', stream=True, stream_options={"include_usage": usage}, max_tokens=32)
    data = Chat(messages=[{"role": "user", "content": "hello"}], **params) if chat else Text(prompt="hello", echo=True, **params)
    ordinary = [x async for x in chunks(setup(monkeypatch, Packets(pieces), False), data)]
    backend = Packets(pieces)
    fast = [x async for x in chunks(setup(monkeypatch, backend, True), data)]
    assert "".join(fast).encode() == "".join(ordinary).encode()
    counts = [len(piece) for piece in pieces]
    assert [x.count("data: ") for x in fast] == [1, counts[0] - 1, *counts[1:], 1, *([1] if usage else []), 1]
    assert fast[0] == ordinary[0] and fast[-1] == "data: [DONE]\n\n"
    assert backend.closed.is_set()


@pytest.mark.parametrize("initial", ["甲", "甲乙丙"])
@pytest.mark.parametrize("merge", [False, True])
def test_never_waits_for_next_packet_and_cancels(monkeypatch: pytest.MonkeyPatch, initial: str, merge: bool) -> None:
    asyncio.run(_never_waits_for_next_packet_and_cancels(monkeypatch, initial, merge))


async def _never_waits_for_next_packet_and_cancels(monkeypatch: pytest.MonkeyPatch, initial: str, merge: bool) -> None:
    backend = Packets((initial, "never"), wait=True)
    service = setup(monkeypatch, backend, True, merge=merge)
    data = Chat(model="test", messages=[{"role": "user", "content": "hello"}], stream=True)
    async with asyncio.timeout(3), aclosing(chunks(service, data)) as frames:
        first = await anext(frames)
        assert json.loads(first[6:])["choices"][0]["delta"]["content"] == "甲"
        if len(initial) > 1:
            rest = await anext(frames)
            if merge:
                assert json.loads(rest[6:])["choices"][0]["delta"]["content"] == "乙丙"
            else:
                assert rest.count("data: ") == 2
        assert backend.read == 1 and not backend.stalled.is_set()
        waiting = asyncio.create_task(anext(frames))
        await backend.stalled.wait()
        assert await service.cancel("request")
        assert json.loads((await waiting)[6:])["error"]["code"] == "cancelled"
        assert await anext(frames) == "data: [DONE]\n\n"
    assert not service.active and backend.closed.is_set()


def test_first_visible_text_after_reasoning_is_immediate(monkeypatch: pytest.MonkeyPatch) -> None:
    asyncio.run(_first_visible_text_after_reasoning_is_immediate(monkeypatch))


async def _first_visible_text_after_reasoning_is_immediate(monkeypatch: pytest.MonkeyPatch) -> None:
    data = Chat(model="test", messages=[{"role": "user", "content": "hello"}], stream=True, thinking={"type": "enabled"})
    service = setup(monkeypatch, Packets(("想</think>甲乙丙", "丁戊", "己")), True, merge=True)
    result = [s async for s in chunks(service, data)]
    assert json.loads(result[0][6:])["choices"][0]["delta"]["reasoning_content"] == "想"
    assert json.loads(result[1][6:])["choices"][0]["delta"]["content"] == "甲"
    assert result[2].count("data: ") == 2
    assert result[3].count("data: ") == 2


@pytest.mark.parametrize("chat", [False, True])
def test_multi_choice_keeps_single_event_writes(monkeypatch: pytest.MonkeyPatch, chat: bool) -> None:
    asyncio.run(_multi_choice_keeps_single_event_writes(monkeypatch, chat))


async def _multi_choice_keeps_single_event_writes(monkeypatch: pytest.MonkeyPatch, chat: bool) -> None:
    service = setup(monkeypatch, Packets(("abc", "def")), True, merge=True)
    data = (
        Chat(model="test", messages=[{"role": "user", "content": "hello"}], stream=True, n=2)
        if chat
        else Text(model="test", prompt=["one", "two"], stream=True)
    )
    result = [s async for s in chunks(service, data)]
    assert result[-1] == "data: [DONE]\n\n"
    assert all(s.count("data: ") == 1 for s in result)
    choices = [json.loads(s[6:])["choices"][0] for s in result[:-1]]
    for i in (0, 1):
        assert [c["delta"].get("content", "") if chat else c["text"] for c in choices if c["index"] == i] == [*list("abcdef"), ""]


def test_stop_across_packets_flushes_held_text(monkeypatch: pytest.MonkeyPatch) -> None:
    asyncio.run(_stop_across_packets_flushes_held_text(monkeypatch))


async def _stop_across_packets_flushes_held_text(monkeypatch: pytest.MonkeyPatch) -> None:
    data = Text(model="test", prompt="hello", stream=True, stop=["STOP"])
    pieces = ("abcST", "O", "Pignored")
    old = [s async for s in chunks(setup(monkeypatch, Packets(pieces), False), data)]
    new = [s async for s in chunks(setup(monkeypatch, Packets(pieces), True), data)]
    assert "".join(old) == "".join(new)
    assert [json.loads(s[6:])["choices"][0]["text"] for s in old[:-1]] == ["a", "b", "c", ""]


def decode(chunks: list[str]) -> list[dict]:
    assert chunks[-1] == "data: [DONE]\n\n"
    return [json.loads(line.removeprefix("data: ")) for line in "".join(chunks[:-1]).split("\n\n") if line]


@pytest.mark.parametrize("chat", [True, False])
@pytest.mark.parametrize("usage", [True, False])
def test_packet_delta_keeps_text_usage_and_terminal_packet(monkeypatch: pytest.MonkeyPatch, chat: bool, usage: bool) -> None:
    async def run() -> None:
        pieces = ("首字😊", "中\n\t\r", '"\\\x00', "\u2028~末")
        params = dict(model='model"测试', stream=True, stream_options={"include_usage": usage}, max_tokens=32)
        data = (
            Chat(messages=[{"role": "user", "content": "hello"}], reasoning_effort="none", **params)
            if chat
            else Text(prompt="hello", **params)
        )
        baseline = [x async for x in chunks(setup(monkeypatch, Packets(pieces), False), data)]
        disabled = [x async for x in chunks(setup(monkeypatch, Packets(pieces), False, merge=True), data)]
        assert baseline == disabled  # DEEPINFER_PACKET_DELTA alone is inert.
        service = setup(monkeypatch, Packets(pieces), True, merge=True)
        merged = [x async for x in chunks(service, data)]
        assert merged[0] == baseline[0]  # Includes role and first visible token.
        before, after = decode(baseline), decode(merged)
        end = 2 if usage else 1
        assert after[-end:] == before[-end:]
        assert after[-end]["choices"][0]["finish_reason"] == "length"
        if usage:
            assert after[-1]["usage"]["completion_tokens"] == sum(map(len, pieces))
        assert service.tokens.labels("generated")._value.get() == sum(map(len, pieces))
        expected = ["首", "字😊", *pieces[1:-1], *list(pieces[-1])]
        assert len(after[:-end]) == len(expected)
        for frame, text in zip(after[:-end], expected, strict=True):
            choice = frame["choices"][0]
            assert choice["finish_reason"] is None and choice["logprobs"] is None
            assert (choice["delta"]["content"] if chat else choice["text"]) == text
            if chat:
                assert ("role" in choice["delta"]) == (text == "首")
            assert ("usage" in frame) == usage

    asyncio.run(run())


def test_disconnect_on_first_token_releases_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        backend = Packets(("abc", "never"), wait=True)
        service = setup(monkeypatch, backend, True, merge=True)
        data = Text(model="test", prompt="hello", stream=True)
        async with asyncio.timeout(3), aclosing(chunks(service, data)) as frames:
            assert json.loads((await anext(frames))[6:])["choices"][0]["text"] == "a"
        assert not service.active and backend.closed.is_set() and not backend.stalled.is_set()
        assert service.finished.labels("cancelled")._value.get() == 1

    asyncio.run(run())


@pytest.mark.parametrize("pieces", [("a", "bcdSTOPignored", "never"), ("abcdST", "OPignored", "never")])
def test_local_stop_does_not_merge_final_packet(monkeypatch: pytest.MonkeyPatch, pieces: tuple[str, ...]) -> None:
    async def run() -> None:
        data = Text(model="test", prompt="hello", stream=True, stop=["STOP"], stream_options={"include_usage": True})
        backend = Packets(pieces)
        frames = decode([x async for x in chunks(setup(monkeypatch, backend, True, merge=True), data)])
        assert backend.read == 2 and backend.closed.is_set()
        assert frames[-1]["usage"]["completion_tokens"] == len("abcdSTOP")
        assert frames[-2]["choices"][0]["finish_reason"] == "stop"
        expected = list("abcd") if pieces[0] == "a" else ["a", "bcd"]
        assert [x["choices"][0]["text"] for x in frames[:-2]] == expected

    asyncio.run(run())


@pytest.mark.parametrize(
    "params",
    [
        {"tools": [{"type": "function", "function": {"name": "test"}}]},
        {"response_format": {"type": "json_object"}},
        {"reasoning_effort": "low"},
        {"prompt": "hello", "echo": True},
    ],
)
def test_structured_reasoning_and_echo_keep_original_frames(monkeypatch: pytest.MonkeyPatch, params: dict) -> None:
    async def run() -> None:
        data = (
            Text(model="test", stream=True, **params)
            if "prompt" in params
            else Chat(model="test", messages=[{"role": "user", "content": "hello"}], stream=True, **params)
        )
        pieces = ("想</think>abc" if "reasoning_effort" in params else "abc", "def", "ghi")
        original = [x async for x in chunks(setup(monkeypatch, Packets(pieces), True), data)]
        opted_in = [x async for x in chunks(setup(monkeypatch, Packets(pieces), True, merge=True), data)]
        assert original == opted_in
        assert len(decode(original)) >= 10

    asyncio.run(run())


@pytest.mark.parametrize("chat", [False, True])
def test_logprobs_never_merge_even_if_some_deltas_have_no_scores(chat: bool) -> None:
    async def raw() -> AsyncIterator[tuple[int, dict]]:
        yield 0, {"content": "a", "logprobs": [{"token": "a", "logprob": -0.3, "top_logprobs": []}]}
        yield 0, api_stream.PacketText({"content": "b"}, more=True, merge=True)
        yield 0, api_stream.PacketText({"content": "c"}, more=False, merge=True)
        yield 0, {"finish_reason": "length"}

    async def run() -> None:
        data = (
            Chat(model="test", stream=True, messages=[{"role": "user", "content": "test"}], logprobs=True)
            if chat
            else Text(model="test", stream=True, prompt="test", logprobs=0)
        )
        frames = decode([x async for x in openai_events(raw(), data, "id", data.jobs()) if isinstance(x, str)])
        assert len(frames) == 4
        scores = frames[0]["choices"][0]["logprobs"]
        assert (scores["content"][0]["logprob"] if chat else scores["token_logprobs"][0]) == -0.3

    asyncio.run(run())
