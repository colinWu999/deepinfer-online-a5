# SPDX-License-Identifier: Apache-2.0
import asyncio
import base64
import hashlib
import json
import random
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from serving.codec import Codec, Decoder, validate_schema
from serving.config import Config
from serving.errors import ServiceError
from serving.prefix import TOKENIZER_SHA256, TokenCache
from serving.vendor import v41
from serving.wire import Job, Packet, unpack_ids

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "serving" / "vendor" / "v41-tokenizer"
TOOL = {
    "type": "function",
    "function": {
        "name": "city",
        "strict": True,
        "parameters": {"type": "object", "properties": {"place": {"type": "string"}}, "required": ["place"], "additionalProperties": False},
    },
}


@pytest.fixture(scope="module")
def codec() -> Codec:
    return Codec(Config(model_dir=str(MODEL), max_model_len=200000))


def outputs(decoder: Decoder, ids: list[int], end: str = "stop") -> list[dict]:
    events = []
    for token in ids:
        events.extend(decoder.feed(Packet("rid", [token], prompt_len=17)))
        if decoder.finished:
            break
    if not decoder.finished:
        events.extend(decoder.feed(Packet("rid", finish=end, prompt_len=17)))
    return events


def test_reference_text(codec: Codec) -> None:
    assert hashlib.sha256((MODEL / "tokenizer.json").read_bytes()).hexdigest() == TOKENIZER_SHA256
    messages = [{"role": "user", "content": "你是谁？"}]
    job, _ = codec.prepare("id", {"messages": messages, "temperature": 0, "seed": 42, "max_tokens": 10})
    assert codec.tokenizer.decode(job.ids, skip_special_tokens=False) == v41.encode_messages(messages, "chat")
    assert job.params["seq_seed"] == 42
    assert job.ids[0] == 0 and job.ids[-1] == 128822
    assert Job.parse(job.remote(), 200000) == job
    with pytest.raises(ValueError):
        unpack_ids(job.remote()["tokens"], 2)


def test_long_cache_reference(codec: Codec) -> None:
    randomizer = random.Random(137)
    fragments = [
        "📌✨",
        "a long word at a line end.\n",
        "你好世界\n",
        "\r\n",
        " ".join(map(str, range(14))),
        "👌\nA",
        "\n\n  \n",
        "русский",
        "\n测试",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<think>",
        "</think>",
        "e\u0301",
        "   ；。",
    ]
    cache = TokenCache(codec.tokenizer, 1 << 20, True)
    for _ in range(8):
        text = "".join(randomizer.choices(fragments, k=4200))
        for suffix in ("", "new tail", "文末"):
            expected = codec.tokenizer.encode(text + suffix, add_special_tokens=False).ids
            assert cache.encode(text + suffix) == expected
    assert cache.hits > 10000 and cache.used <= (1 << 20)
    cache = TokenCache(codec.tokenizer, 1 << 15, False)
    assert cache.encode(text) == codec.tokenizer.encode(text).ids
    assert cache.used <= 32768


def test_image_roundtrip(codec: Codec) -> None:
    image = (ROOT / "examples" / "images" / "carrots.jpeg").read_bytes()
    uri = "data:image/jpeg;base64," + base64.b64encode(image).decode()
    message = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": "说明这张图。"}]}
    job, _ = codec.prepare("id", {"messages": [message]})
    assert job.ids.count(129264) == 1 and job.images == [image]
    assert Job.parse(job.remote(), 1000).image_digest == job.image_digest
    message["content"][0]["image_url"]["url"] = "https://example.invalid/a.jpg"
    with pytest.raises(ServiceError):
        codec.prepare("id", {"messages": [message]})


def test_multibyte_stop_and_reasoning(codec: Codec) -> None:
    job, dec = codec.prepare(
        "id",
        {
            "messages": [{"role": "user", "content": "test"}],
            "thinking": {"type": "enabled"},
            "stop": ["终点🚩"],
            "response_format": {"type": "json_object"},
        },
    )
    assert job.params["so_args"]["trigger_token_ids"] == [128822]
    events = outputs(dec, codec.encode("a</think>你好🚀下一站终点🚩never print"))
    assert events[0]["prompt_tokens"] == 17
    assert "".join(x.get("reasoning_content", "") for x in events) == "a"
    assert "".join(x.get("content", "") for x in events) == "你好🚀下一站"
    assert events[-1]["stop_sequence"] == "终点🚩"
    assert events[-1]["finish_reason"] == "stop"


def test_dsml_and_required(codec: Codec) -> None:
    body = {"tools": [TOOL], "messages": [{"role": "user", "content": "tool?"}]}
    job, dec = codec.prepare("id", body)
    response = '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="city">\n<｜DSML｜ parameter name="place" string="true">杭州</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'
    events = outputs(dec, codec.encode(response))
    tool = next(e for e in events if e.get("tool_calls"))["tool_calls"][0]
    assert tool["function"]["name"] == "city" and json.loads(tool["function"]["arguments"]) == {"place": "杭州"}
    assert events[-1]["finish_reason"] == "tool_calls"
    _, dec = codec.prepare("id", body)
    with pytest.raises(ServiceError):
        outputs(dec, codec.encode(response.replace("place", "bad")))
    job, dec = codec.prepare("id", {**body, "tool_choice": "required"})
    assert job.params["so_args"]["schema_type"] == "json"
    events = outputs(dec, codec.encode('{"name":"city","arguments":{"place":"苏州"}}'))
    assert events[0]["tool_calls"][0]["type"] == "function"
    assert not any("content" in x for x in events)


def test_scored_echo_across_pd(codec: Codec, monkeypatch: pytest.MonkeyPatch) -> None:
    from serving.cluster import Remote, Router

    prompt = "甲乙丙 test"
    body = {"prompt": prompt, "logprobs": True, "prompt_logprobs": True, "top_logprobs": 0}
    monkeypatch.setenv("DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE", "off")
    job, dec = codec.prepare("echo", body)
    n = len(job.ids)
    assert job.params["prompt_logprobs"] and n > 1
    first, second = codec.encode("yes")[0], codec.encode("!")[0]
    proxy = Config(role="proxy", model_dir=str(MODEL))
    remote = Remote(proxy)
    lease = Router(proxy).acquire(job)

    async def fake_call(role: str, rank: int, task: Job) -> AsyncIterator[Packet]:
        if role == "prefill":
            yield Packet.parse(
                Packet("echo", prompt_len=n, handoff=b"ticket", scores=[(-1.5, [], [])], prompt_scores=[-2.0] * (n - 1)).line()
            )
        else:
            assert task.handoff and not task.ids
            yield Packet.parse(Packet("echo", [first], prompt_len=n).line())
            yield Packet.parse(Packet("echo", [second], "length", n, scores=[(-1.2, [], [])]).line())

    async def collect():
        return [event async for packet in remote.stream(lease, job) for event in dec.feed(packet)]

    monkeypatch.setattr(remote, "_call", fake_call)
    events = asyncio.run(collect())
    lease.close()
    assert events[0]["content"] == prompt
    assert [item["logprob"] for item in events[0]["logprobs"]] == [None] + [-2.0] * (n - 1)
    assert [event["logprobs"][0]["logprob"] for event in events[1:3]] == [-1.5, -1.2]
    assert events[-1]["usage"]["total_tokens"] == n + 2
    _, missing = codec.prepare("echo", body)
    with pytest.raises(ServiceError, match="Incomplete prompt"):
        missing.feed(Packet("echo", [first], prompt_len=n))
    monkeypatch.setenv("DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE", "mask")
    with pytest.raises(ServiceError, match="YOCO"):
        codec.prepare("echo", body)


def test_scores_roundtrip(codec: Codec) -> None:
    _, dec = codec.prepare("id", {"prompt": "a", "logprobs": True, "top_logprobs": 1})
    ids = codec.encode("❤️🌊中文")
    events = dec.feed(Packet("id", ids, finish="length", prompt_len=3, scores=[(-1.0, [i], [-1.0]) for i in ids]))
    parts = [s for e in events for s in e.get("logprobs", [])]
    assert b"".join(bytes(p["bytes"]) for p in parts).decode() == "❤️🌊中文"
    assert all(len(p["top_logprobs"]) == 1 for p in parts)


@pytest.mark.parametrize("bad", [[], [-1], [129280], [1.5], [True]])
def test_invalid_tokens(codec: Codec, bad: list) -> None:
    with pytest.raises(ServiceError):
        codec.prepare("rid", {"prompt": bad})


def test_invalid_schema() -> None:
    with pytest.raises(ServiceError):
        validate_schema({"properties": {"key": {"$ref": "https://example.invalid/remote"}}})


def test_marker_buffer_flush(codec: Codec) -> None:
    d = Decoder(codec, False, {}, False, ["ABCDE"], False)
    events = outputs(d, codec.encode("testABC"), end="length")
    assert "".join(x.get("content", "") for x in events) == "testABC"
    assert events[-1]["finish_reason"] == "length"
