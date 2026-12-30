# SPDX-License-Identifier: Apache-2.0
"""Smoke-test the deployed public URL. Sends only built-in synthetic prompts."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
from pathlib import Path

import httpx


def require(condition: object, reason: str) -> None:
    if not condition:
        raise RuntimeError(reason)


async def verify(url: str, timeout: float = 300, allow_fixture: bool = False, vision: bool = False, advanced: bool = False) -> None:
    key = os.getenv("DEEPINFER_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with httpx.AsyncClient(base_url=url.rstrip("/"), timeout=timeout, headers=headers, trust_env=False) as client:
        for route in ("/health", "/ready"):
            (await client.get(route)).raise_for_status()
        model = (await client.get("/v1/models")).raise_for_status().json()["data"][0]["id"]
        if model.endswith("-fixture"):
            require(allow_fixture, "Use --allow-fixture only for simulated inference")
            require(not advanced, "Advanced checks require a real model")
            print("TEST ONLY · deterministic backend")
        print(f"Ready · {model}")

        async def post(path: str, **args: object) -> dict:
            response = await client.post("/v1/" + path, json={"model": model, **args})
            return response.raise_for_status().json()

        prompt = "用一个数字回答 2 + 3 等于几。"
        messages = [{"role": "user", "content": prompt}]
        args = {"model": model, "messages": messages, "max_tokens": 96, "temperature": 0}
        body = dict(args, stream=True, stream_options={"include_usage": True})
        done = False
        pieces = []
        terminal = []
        usage = None
        async with client.stream("POST", "/v1/chat/completions", json=body) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                value = line[5:].strip()
                if value == "[DONE]":
                    done = True
                    break
                event = json.loads(value)
                require("error" not in event, "Chat SSE returned an error")
                usage = event.get("usage") or usage
                for choice in event["choices"]:
                    pieces.append(choice["delta"].get("content") or "")
                    if choice.get("finish_reason"):
                        terminal.append(choice["finish_reason"])
        require(done and terminal in (["stop"], ["length"]) and "".join(pieces), "Missing stream text or invalid SSE termination")
        require(usage and usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"], "Invalid Chat usage")
        require(0 < usage["completion_tokens"] <= 96, "Completion length is outside budget")
        print(f"Chat SSE OK · {usage['prompt_tokens']} in / {usage['completion_tokens']} out")
        comp = await post("completions", prompt="The capital of France is", temperature=0, max_tokens=16)
        require(comp["choices"][0]["text"] and 0 < comp["usage"]["completion_tokens"] <= 16, "Empty completion")
        print("Completions OK")
        resp = await post("responses", input=prompt, max_output_tokens=96, store=False)
        require(resp["status"] in ("completed", "incomplete") and resp["output"], "Missing Responses output")
        print("Responses OK")
        msg = await post("messages", messages=messages, max_tokens=96)
        require(msg["content"] and msg["usage"]["output_tokens"] > 0, "Empty Messages result")
        print("Messages OK")
        if vision:
            photo = Path(__file__).resolve().parents[1] / "examples/images/carrots.jpeg"
            uri = "data:image/jpeg;base64," + base64.b64encode(photo.read_bytes()).decode("ascii")
            content = [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": "这是哪种蔬菜？"}]
            result = await post("chat/completions", messages=[{"role": "user", "content": content}], max_tokens=96)
            require(result["choices"][0]["message"]["content"], "No output on vision path")
            print("Image request OK · response content was not graded")
        if advanced:
            result = await post(
                "chat/completions", messages=messages, max_tokens=32, response_format={"type": "regex", "regex": "[0-9]{3}"}
            )
            text = result["choices"][0]["message"]["content"]
            require(len(text) == 3 and text.isascii() and text.isdigit(), "Regex constraint failed")
            tool = {
                "type": "function",
                "function": {
                    "name": "city",
                    "strict": True,
                    "parameters": {
                        "type": "object",
                        "properties": {"name": {"type": "string", "enum": ["上海"]}},
                        "required": ["name"],
                        "additionalProperties": False,
                    },
                },
            }
            result = await post(
                "chat/completions",
                messages=[{"role": "user", "content": "查询上海。"}],
                max_tokens=256,
                tools=[tool],
                tool_choice="required",
            )
            call = result["choices"][0]["message"]["tool_calls"][0]["function"]
            require(call["name"] == "city" and json.loads(call["arguments"]) == {"name": "上海"}, "Tool constraint failed")
            scored = await post("completions", prompt="The sky is", max_tokens=8, logprobs=0, echo=True)
            probs = scored["choices"][0]["logprobs"]["token_logprobs"]
            require(len(probs) >= scored["usage"]["prompt_tokens"] and probs[0] is None, "Incomplete prompt scores")
            print("Regex, strict tool and scored echo OK")
        metrics = (await client.get("/metrics")).raise_for_status().text
        require("deepinfer_requests_total" in metrics, "Missing request counter")
        print("Metrics OK")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--allow-fixture", action="store_true")
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--advanced", action="store_true", help="Check XGrammar, a strict tool and prompt scoring on native workers")
    try:
        asyncio.run(verify(**vars(parser.parse_args())))
    except (httpx.HTTPError, ValueError, RuntimeError, LookupError, TypeError, OSError) as exc:
        print(f"[FAIL] {type(exc).__name__} · {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
