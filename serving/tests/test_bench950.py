# SPDX-License-Identifier: Apache-2.0
"""Run with python -m pytest serving/tests/test_bench950.py. No NPU required."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
from types import SimpleNamespace

import httpx
import pytest

from serving import bench950 as bench


def small(*more: str) -> argparse.Namespace:
    base = ["--cards", "2", "--requests", "8", "--concurrency", "4", "--prompt-tokens", "384", "--shared-tokens", "256"]
    return bench.options([*base, "--warmup-rounds", "1", "--max-warmup-rounds", "3", "--metrics-timeout", "1", *more])


def test_article_shape_and_preencoded_payloads() -> None:
    args = bench.options([])
    assert (args.prompt_tokens, args.shared_tokens, args.cards, args.concurrency, args.requests) == (100352, 97280, 8, 256, 1280)
    a = bench.Prompts(args, "model", b"123")
    b = bench.Prompts(args, "model", b"456")
    bodies = [a.make(i) for i in range(1280 + 16 * 8)]
    assert len({body.marker for body in bodies}) == len(bodies)
    assert bodies[0].head is bodies[1234].head and bodies[0].tail is bodies[18].tail
    assert a.head == b.head and a.make(0).marker != b.make(0).marker
    first, last = [json.loads(body.head + body.marker + body.tail) for body in (bodies[0], bodies[-1])]
    assert len(first["prompt"]) == len(last["prompt"]) == args.prompt_tokens
    assert first["prompt"][:97280] == last["prompt"][:97280]
    assert first["prompt"][97280] != last["prompt"][97280]
    assert first["max_tokens"] == 1 and first["temperature"] == 0 and not first["stream"]
    shape = [bench.Sample(i, 0, 0.1, cached=97280, finish="length") for i in range(1280)]
    stats = bench.summary(shape, 1280 * 100352 / 7534736, args)
    assert stats["input_including_cache_per_s_per_card"] == pytest.approx(941842)
    assert stats["input_uncached_tokens"] == 1280 * 3072
    assert stats["cache_fraction"] == pytest.approx(97280 / 100352)
    assert stats["ttft_ms"] is None and stats["e2e_ms"]["p95"] == 100


@pytest.mark.parametrize("shared,prompt", [(0, 1), (0, 6), (128, 129), (128, 137), (256, 301)])
def test_short_suffixes(shared: int, prompt: int) -> None:
    args = small("--prompt-tokens", str(prompt), "--shared-tokens", str(shared))
    body = bench.Prompts(args, 'm"odel', b"key").make(1)
    data = json.loads(body.head + body.marker + body.tail)
    assert data["model"] == 'm"odel' and len(data["prompt"]) == prompt


@pytest.mark.parametrize("suffix", [128, 129, 257, 3072])
def test_records_exact_size_readable_and_independent(suffix: int) -> None:
    nonce = bytes.fromhex("31ab" * 8)
    length = str(256 + suffix)
    records = bench.Prompts(small("--prompt-tokens", length, "--suffix-mode", "records"), "model", nonce)
    original = bench.Prompts(small("--prompt-tokens", length), "model", nonce)
    assert original.records is None and records.head == original.head and records.markers == 6
    tokenizer = records.records.tokenizer
    seen = set()
    for index in (4, 0, 3, 1, 17):
        body = records.make(index)
        assert body.marker == original.make(index).marker and body.head is records.head
        prompt = json.loads(body.head + body.marker + body.tail)["prompt"]
        assert len(prompt) == int(length)
        tail = prompt[256 + records.markers :]
        text = tokenizer.decode(tail)
        assert tokenizer.encode(text, add_special_tokens=False).ids == tail
        assert "\ufffd" not in text and text.endswith(bench.RECORD_PROMPT) and "Latency samples (ms):" in text
        if suffix == 3072:
            assert all(part in text for part in ("工单", "INC-", "trace=", "p99_ms"))
        seen.add(text)
    assert len(seen) == 5 and body == records.make(17)
    assert records.make(0).tail != bench.Prompts(small("--prompt-tokens", length, "--suffix-mode", "records"), "model", b"a").make(0).tail


def test_records_validate_nonce_length_and_vocabulary(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit):
        small("--nonce", "0" * 31)
    with pytest.raises(SystemExit):
        small("--suffix-mode", "records", "--prompt-tokens", "383")
    monkeypatch.setattr(bench, "VOCAB", bench.VOCAB.with_name("absent.json"))
    with pytest.raises(ValueError, match="tokenizer.json"):
        bench.Prompts(small("--suffix-mode", "records"), "model", bytes(16))
    assert bench.Prompts(small(), "model", bytes(16)).make(0).marker


class Gateway:
    """Lazily create rank counters and delay cache hits until the second batch."""

    def __init__(self, fault: str = "", normal: bool = False) -> None:
        self.fault = fault
        self.normal = normal
        self.counts = [0, 0]
        self.restored = [0, 0]
        self.delayed = False
        self.requests = 0
        self.deployment_calls = 0
        self.prompts = set()

    async def reply(self, req: httpx.Request) -> httpx.Response:
        assert req.headers.get("authorization") == "Bearer test-public"
        path = req.url.path
        if path == "/ready":
            self.deployment_calls += 1
            restart = self.fault == "restart" and self.deployment_calls == 3
            headers = {} if self.normal else {"X-DeepInfer-Deployment": "new" if restart else "old"}
            return httpx.Response(200, headers=headers, json={"status": "ready"})
        if path == "/v1/models":
            item = {"id": "small-fixture" if self.fault == "fixture" else "model"}
            if self.normal and self.fault != "no_stamp":
                item["created"] = 9876 if self.fault == "restart" and self.deployment_calls == 3 else 1234
            return httpx.Response(200, json={"data": [item]})
        if path == "/metrics":
            rows = []
            role = "normal" if self.normal else "prefill"
            for rank, n in enumerate(self.counts):
                rows.append(f'deepinfer_rank{{role="{role}",rank="{rank}",field="inflight"}} 0.0')
                if n and self.fault != "missing_counters":
                    rows.append(f'deepinfer_rank{{field="kv_requests",rank="{rank}",role="{role}"}} {float(n):e}')
                if self.normal and self.fault != "missing_counters":
                    restored = self.restored[rank]
                    if self.fault == "lag" and self.requests == 16 and not self.delayed:
                        restored -= 256
                        self.delayed = True
                    rows.append(f'deepinfer_rank{{field="kv_hit_tokens",rank="{rank}",role="{role}"}} {restored}')
            return httpx.Response(200, text="\n".join(rows))
        assert path == "/v1/completions"
        assert req.headers["content-type"] == "application/json" and "transfer-encoding" not in req.headers
        raw = await req.aread()
        assert len(raw) == int(req.headers["content-length"])
        payload = json.loads(raw)
        prompt = tuple(payload["prompt"])
        assert len(prompt) == 384 and prompt not in self.prompts
        self.prompts.add(prompt)
        assert payload["max_tokens"] == 1
        self.requests += 1
        n = self.requests
        rank = 0 if self.fault == "rank" else n % 2
        self.counts[rank] += 1
        await asyncio.sleep(0)
        hit = 0 if n <= 4 else 256
        usage = {"prompt_tokens": 384, "completion_tokens": 1, "total_tokens": 385, "prompt_tokens_details": {"cached_tokens": hit}}
        choice = {"text": "x", "index": 0, "finish_reason": "length"}
        if n == 9:
            if self.fault == "http":
                return httpx.Response(429)
            if self.fault == "cache":
                usage["prompt_tokens_details"]["cached_tokens"] = 128
            if self.fault == "missing":
                del usage["prompt_tokens_details"]
            if self.fault == "empty":
                choice["text"] = ""
            if self.fault == "overlap":
                usage["prompt_tokens_details"]["cached_tokens"] = 384
            if self.fault == "count":
                usage["completion_tokens"] = 2
            if self.fault == "noise":
                self.counts[0] += 1
            if self.fault == "cross_rank":
                self.restored[0] += 256
                self.restored[1] -= 256
        if self.fault == "warmup_mismatch" and n == 5:
            self.restored[rank] += 256
        self.restored[rank] += (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        if payload["stream"]:
            assert payload["stream_options"]["include_usage"]
            data = [
                {"choices": [{**choice, "finish_reason": None}]},
                {"choices": [{**choice, "text": ""}]},
                {"choices": [], "usage": usage},
            ]
            if n == 9 and self.fault == "error":
                data.append({"error": {"code": "private_message"}})
            sse = "".join(f"data: {json.dumps(item)}\n\n" for item in data)
            if not (n == 9 and self.fault == "truncated"):
                sse += "data: [DONE]\n\n"
            if n == 9 and self.fault == "after_done":
                sse += "data: [DONE]\n\n"
            return httpx.Response(200, text=sse)
        return httpx.Response(200, json={"choices": [choice], "usage": usage})


def measure(monkeypatch: pytest.MonkeyPatch, fault: str = "", *flags: str, serve_normal: bool | None = None) -> tuple[int, dict]:
    monkeypatch.setenv("DEEPINFER_API_KEY", "test-public")
    args = small(*flags)
    gateway = Gateway(fault, args.normal if serve_normal is None else serve_normal)
    # No external service, report files or accelerator assumptions.
    buffer = io.StringIO()
    args.output = SimpleNamespace(open=lambda mode, encoding: buffer)
    monkeypatch.setattr(buffer, "close", lambda: None)
    code = asyncio.run(bench.benchmark(args, httpx.MockTransport(gateway.reply)))
    assert "test-public" not in buffer.getvalue() and "private_message" not in buffer.getvalue()
    return code, json.loads(buffer.getvalue())


def test_records_nonce_replay_and_exact_hit_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    flags = ("--normal", "--suffix-mode", "records", "--nonce", "a1" * 16)
    code, report = measure(monkeypatch, "", *flags)
    assert not code and report["passed"] and report["records_tokenizer_sha256"] == bench.VOCAB_SHA256
    assert report["nonce"] == "a1" * 16 and report["suffix_mode"] == "records" and report["suffix_tokens"] == 128
    assert report["records_instruction"] == bench.RECORD_PROMPT.strip() and report["preparation_s"] > 0
    assert report["stats"]["cached_tokens_histogram"] == {"256": 8} and "synthetic_comparison" not in report
    code, repeat = measure(monkeypatch, "cache", *flags, "--stream")
    assert code and not repeat["passed"] and not repeat["checks"]["actual_cache_hits"]
    assert report["measured_suffix_sha256"] == repeat["measured_suffix_sha256"]
    code, changed = measure(monkeypatch, "", *flags[:-1], "e7" * 16)
    assert not code and report["measured_suffix_sha256"] != changed["measured_suffix_sha256"]


@pytest.mark.parametrize("stream", [False, True])
def test_success_verify_warmup_and_time_scope(monkeypatch: pytest.MonkeyPatch, stream: bool) -> None:
    rc, report = measure(monkeypatch, "", *(["--stream"] if stream else []))
    assert rc == 0 and report["passed"] and all(report["checks"].values())
    assert report["mode"] == "prefill" and report["dedicated_prefill"]
    assert len(report["warmup"]) == 2 and report["warmup"][-1]["requests_by_rank"] == [2, 2]
    assert report["requests_by_rank"] == [4, 4] and report["peak_inflight"] == 4
    stats = report["stats"]
    assert stats["input_tokens"] == 8 * 384 and stats["output_tokens"] == 8 and stats["cached_tokens"] == 8 * 256
    assert stats["input_including_cache_per_s_per_card"] == pytest.approx(4 * 384 / stats["elapsed_s"])
    assert stats["cached_tokens_histogram"] == {"256": 8}
    assert (stats["ttft_ms"] is not None) is stream
    assert "synthetic_comparison" not in report


@pytest.mark.parametrize("fault", ["http", "count", "empty", "missing", "error", "truncated", "after_done"])
def test_bad_replies_fail_and_do_not_inflate_totals(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    code, report = measure(monkeypatch, fault, "--stream")
    assert code and not report["passed"]
    assert report["stats"]["failed"] == 1 and report["stats"]["input_tokens"] == 7 * 384
    assert len(report["samples"]) == 8


@pytest.mark.parametrize("fault", ["cache", "overlap", "noise", "restart", "rank", "fixture"])
def test_ineligible_measurement_fails(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    code, report = measure(monkeypatch, fault)
    assert code and not report["passed"]
    if fault == "rank":
        assert len(report["warmup"]) == 3 and "stats" not in report
    if fault in {"cache", "overlap"}:
        assert not report["checks"]["actual_cache_hits"]


def test_fixture_opt_in_and_rank_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    code, report = measure(monkeypatch, "fixture", "--allow-fixture")
    assert not code and report["fixture"] and "synthetic_comparison" not in report
    with pytest.raises(ValueError, match="prefill-only"):
        bench.ranks('deepinfer_rank{field="inflight",rank="0",role="decode"} 1.0', 1)
    with pytest.raises(ValueError, match="rank"):
        bench.ranks('deepinfer_rank{field="inflight",rank="0",role="prefill"} 1.0', 2)


@pytest.mark.parametrize("fault", ["", "lag"])
def test_normal_one_token_restore_counts_and_tps(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    code, report = measure(monkeypatch, fault, "--normal", "--stream")
    assert code == 0 and report["passed"] and all(report["checks"].values())
    assert report["mode"] == "normal" and not report["dedicated_prefill"] and report["deployment"] == "normal:1234"
    assert "synthetic_comparison" not in report
    assert report["warmup"][0]["restored_tokens_by_rank"] == [0, 0]
    assert report["warmup"][1]["restored_tokens_by_rank"] == [512, 512]
    assert report["requests_by_rank"] == [4, 4] and report["restored_tokens_by_rank"] == [1024, 1024]
    assert report["checks"]["restored_hit_tokens"]
    elapsed = report["stats"]["elapsed_s"]
    assert report["normal_input_including_cache_per_s_per_card"] == pytest.approx(4 * 384 / elapsed)
    assert report["normal_input_uncached_per_s_per_card"] == pytest.approx(4 * 128 / elapsed)


@pytest.mark.parametrize("fault", ["no_stamp", "restart", "fixture", "cache", "noise", "cross_rank", "warmup_mismatch", "missing_counters"])
def test_normal_refuses_unverifiable_hits(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    code, report = measure(monkeypatch, fault, "--normal", "--metrics-timeout", "0.1")
    assert code and not report["passed"]
    assert "normal_input_including_cache_per_s_per_card" not in report
    assert "synthetic_comparison" not in report
    if fault == "cross_rank":
        assert report["checks"]["actual_cache_hits"] and not report["checks"]["restored_hit_tokens"]
    if fault == "missing_counters":
        assert "DEEPINFER_NORMAL_PREFIX_CACHE" in report["error"]


def test_role_requires_explicit_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    code, result = measure(monkeypatch, serve_normal=True)
    assert code and "--normal" in result["error"]
    code, result = measure(monkeypatch, "", "--normal", serve_normal=False)
    assert code and not result["passed"]
    for role in ("prefill", "decode"):
        with pytest.raises(ValueError, match="NORMAL"):
            bench.ranks(f'deepinfer_rank{{field="inflight",rank="0",role="{role}"}} 1', 1, True)


@pytest.mark.parametrize("normal", [True, False])
def test_full_shape_comparison_exclusive_to_prefill(monkeypatch: pytest.MonkeyPatch, normal: bool) -> None:
    """Exercise the real shape and report gates without sending 1280 large HTTP bodies."""
    args = bench.options(["--normal"] if normal else [])
    gateway = Gateway(normal=normal)
    gateway.counts = [0] * args.cards
    gateway.restored = [0] * args.cards
    monkeypatch.setenv("DEEPINFER_API_KEY", "test-public")

    async def synthetic_batch(
        client: httpx.AsyncClient, args: argparse.Namespace, bodies: list[bench.Payload], concurrency: int
    ) -> tuple[list[bench.Sample], float, int]:
        samples = []
        for i in range(len(bodies)):
            rank = i % args.cards
            gateway.counts[rank] += 1
            gateway.restored[rank] += args.shared_tokens
            samples.append(bench.Sample(i, 0, 0.1, cached=args.shared_tokens, finish="length"))
        return samples, 15, concurrency

    monkeypatch.setattr(bench, "batch", synthetic_batch)
    headers = {"Authorization": "Bearer test-public"}
    client = httpx.AsyncClient(base_url=args.url, transport=httpx.MockTransport(gateway.reply), headers=headers)
    result = {}

    async def verify() -> None:
        async with client:
            await bench.evaluate(client, args, result)

    asyncio.run(verify())
    assert result["passed"] and len(result["requests_by_rank"]) == 8
    assert ("synthetic_comparison" in result) is not normal
    assert ("normal_input_including_cache_per_s_per_card" in result) is normal
