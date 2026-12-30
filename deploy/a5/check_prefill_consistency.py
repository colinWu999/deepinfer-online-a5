"""Compare deterministic single-token output for two prewarmed 98K runs."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path

import httpx

from serving.bench950 import Prompts, options


async def run(args):
    base = "http://127.0.0.1:18081"
    key = os.getenv("DEEPINFER_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    nonce = bytes.fromhex("f34f7fb4c001aa6211a482ce5ffb0084")
    async with httpx.AsyncClient(base_url=base, headers=headers, trust_env=False, timeout=300) as client:
        name = (await client.get("/v1/models")).raise_for_status().json()["data"][0]["id"]

        async def one(body):
            response = await client.post("/v1/completions", content=body, headers={"Content-Type": "application/json"})
            data = response.raise_for_status().json()
            usage = data["usage"]
            if (usage["completion_tokens"], usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]) != (1, 100352, 97280):
                raise ValueError("Expected warm 98K prompt and one output token")
            return {"sha256": hashlib.sha256(body).hexdigest(), "text": data["choices"][0]["text"]}

        samples = []
        for mode in ("records", "phrase"):
            prompts = Prompts(options(["--suffix-mode", mode]), name, nonce)
            payloads = [prompts.make(i) for i in range(32)]
            samples.extend(await asyncio.gather(*(one(p.head + p.marker + p.tail) for p in payloads)))
        result = {"model": name, "samples": samples, "nonempty": sum(bool(p["text"]) for p in samples)}
        if args.reference:
            ref = json.loads(args.reference.read_text())["samples"]
            if [s["sha256"] for s in ref] != [s["sha256"] for s in samples]:
                raise ValueError("Mismatched request data")
            result["different"] = [i for i, (a, b) in enumerate(zip(samples, ref)) if a != b]
        with args.output.open("x", encoding="utf-8") as dest:
            json.dump(result, dest, ensure_ascii=False, indent=2)
        print(len(samples), "requests, nonempty", result["nonempty"], "differences", result.get("different", "reference"))
        if result.get("different"):
            raise SystemExit("Visible text differs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    asyncio.run(run(parser.parse_args()))

