# SPDX-License-Identifier: Apache-2.0
"""Optional SDK integration. Traffic stays in-process via ASGITransport."""

from __future__ import annotations

import asyncio

import pytest

from serving.api import create_app
from serving.tests.test_api import BASE, MODEL, TOOL, ScoredEcho, Stub


def client_for(sdk: object, service: Stub) -> object:
    if "httpx2" in sdk._base_client.__dict__:
        import httpx2 as transport
    else:
        transport = sdk._base_client.httpx
    return transport.AsyncClient(transport=transport.ASGITransport(app=create_app(service, api_key="token")))


def test_openai_sdk() -> None:
    sdk = pytest.importorskip("openai")
    service = Stub()

    async def scenario() -> None:
        async with sdk.AsyncOpenAI(
            api_key="token",
            max_retries=0,
            base_url="http://in-process/v1",
            http_client=client_for(sdk, service),
            _strict_response_validation=True,
        ) as client:
            assert (await client.models.list()).data[0].id == MODEL
            assert (await client.models.retrieve(MODEL)).id == MODEL
            chat = await client.chat.completions.create(**BASE)
            assert chat.choices[0].message.content == "你好"
            stream = await client.chat.completions.create(**BASE, stream=True, stream_options={"include_usage": True})
            chunks = [c async for c in stream]
            assert chunks[-1].usage.total_tokens == 5
            assert "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) == "你好"
            tool = await client.chat.completions.create(**BASE, tools=[TOOL], tool_choice="required")
            assert tool.choices[0].message.tool_calls[0].function.name == "get_time"
            batch = await client.completions.create(model=MODEL, prompt=["甲", "乙"], n=2)
            assert len(batch.choices) == 4
            rsp = await client.responses.create(model=MODEL, input="hi")
            assert rsp.output_text == "你好"
            follow = await client.responses.create(model=MODEL, input="again", previous_response_id=rsp.id)
            assert (await client.responses.retrieve(follow.id)).output_text == "你好"
            ev = await client.responses.create(model=MODEL, input="hi", stream=True)
            frames = [e async for e in ev]
            assert frames[-1].response.output_text == "你好"
            async with client.responses.stream(model=MODEL, input="call", tools=[{"type": "function", **TOOL["function"]}]) as tool_stream:
                answer = await tool_stream.get_final_response()
                assert answer.output[0].name == "get_time"
            await client.responses.delete(rsp.id)
            with pytest.raises(sdk.NotFoundError):
                await client.responses.retrieve(rsp.id)
            service.mode = "wait"
            bg = await client.responses.create(model=MODEL, input="hi", background=True)
            assert (await client.responses.cancel(bg.id)).status == "cancelled"

    asyncio.run(scenario())


def test_openai_sdk_scored_echo() -> None:
    sdk = pytest.importorskip("openai")

    async def scenario() -> None:
        # Default SDK parsing allows the unscored first token of a prompt.
        async with sdk.AsyncOpenAI(
            api_key="token",
            max_retries=0,
            base_url="http://in-process/v1",
            http_client=client_for(sdk, ScoredEcho()),
        ) as client:
            options = {"model": MODEL, "prompt": "你好", "echo": True, "logprobs": 0}
            choice = (await client.completions.create(**options)).choices[0]
            assert choice.text == "你好猫!"
            assert choice.logprobs.token_logprobs == [None, -0.1, -0.2, -0.3, -0.4]
            stream = await client.completions.create(**options, stream=True)
            chunks = [chunk.choices[0] async for chunk in stream]
            assert chunks[0].text == "你好" and chunks[0].logprobs.token_logprobs == [None, -0.1]
            assert "".join(c.text for c in chunks) == choice.text

    asyncio.run(scenario())


def test_anthropic_sdk() -> None:
    sdk = pytest.importorskip("anthropic")
    service = Stub()

    async def scenario() -> None:
        async with sdk.AsyncAnthropic(
            api_key="token",
            max_retries=0,
            base_url="http://in-process",
            http_client=client_for(sdk, service),
            _strict_response_validation=True,
        ) as client:
            message = await client.messages.create(**BASE, max_tokens=16)
            assert message.content[0].text == "你好"
            async with client.messages.stream(**BASE, max_tokens=16) as stream:
                assert "".join([part async for part in stream.text_stream]) == "你好"
                final = await stream.get_final_message()
                assert final.usage.output_tokens == 2
            async with client.messages.stream(
                **BASE, max_tokens=16, tools=[{"name": "get_time", "input_schema": {"type": "object"}}]
            ) as stream:
                result = await stream.get_final_message()
                assert result.content[0].type == "tool_use"
                assert result.content[0].input == {"city": "深圳"}

    asyncio.run(scenario())
