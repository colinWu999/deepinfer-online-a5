# SPDX-License-Identifier: Apache-2.0
"""Real loopback HTTP/1.1 and spawned clients. No device, external server or pytest-asyncio."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pytest

from serving import bench_compare950 as bench


def flags(workers: int, concurrency: int, requests: int, warmup: int) -> list[str]:
    return [
        "--profile",
        "short",
        "--thinking-style",
        "effort",
        "--max-tokens",
        "96",
        "--client-processes",
        str(workers),
        "--concurrency",
        str(concurrency),
        "--requests",
        str(requests),
        "--warmup",
        str(warmup),
        "--repeat",
        "1",
        "--seed",
        "81512",
    ]


@pytest.mark.parametrize("workers,concurrency,warmup", [(0, 8, 0), (3, 8, 8), (8, 4, 8), (8, 8, 7)])
def test_invalid_shards(workers: int, concurrency: int, warmup: int) -> None:
    with pytest.raises(SystemExit):
        bench.options(["--engine", "deepinfer", *flags(workers, concurrency, 32, warmup)])


@pytest.mark.parametrize("concurrency", [128, 256, 512])
def test_high_load_assignment(concurrency: int) -> None:
    args = bench.options(["--engine", "deepinfer", *flags(8, concurrency, 2048, concurrency)])
    warm, (batch,) = bench.prepare(args, "model", "short")
    assert len({item.input_sha256 for item in warm + batch}) == len(warm) + len(batch)
    assert [len(warm[rank::8]) for rank in range(8)] == [concurrency // 8] * 8
    assert [len(batch[rank::8]) for rank in range(8)] == [256] * 8


def test_peak_uses_shared_timeline_and_counts_failed_tail() -> None:
    args = bench.options(["--engine", "deepinfer", *flags(2, 2, 2, 0)])
    _, (batch,) = bench.prepare(args, "model", "short")
    shards = [
        [
            dict(
                index=i,
                client_process=i,
                input_sha256=item.input_sha256,
                start_s=i + 0.01,
                client_done_s=i + 0.2,
                failure="http_429",
                ok=False,
                unexpected_reasoning=False,
            )
        ]
        for i, item in enumerate(batch)
    ]
    merged = bench.merge(args, batch, shards)
    assert merged["peak_inflight"] == 1 and merged["stats"]["elapsed_s"] == 1.2
    assert merged["stats"]["failed"] == 2
    for damaged in (shards[:1], [shards[0], shards[0]], [shards[0], [dict(shards[1][0], input_sha256="wrong")]]):
        with pytest.raises(bench.Invalid):
            bench.merge(args, batch, damaged)


def test_reference_process_check_before_network(tmp_path: Path) -> None:
    assert bench._check_processes({"client_processes": 1}, {}) == 1
    for value in (True, None, 1.0, "1", -1, 2):
        with pytest.raises(bench.Invalid):
            bench._check_processes({"client_processes": 1}, {"client_processes": value})
    prior = tmp_path / "one.json"
    prior.write_text('{"settings": {}}', encoding="utf8")
    path = tmp_path / "multi.json"
    args = bench.options(["--engine", "vllm", *flags(2, 2, 2, 0), "--reference", str(prior), "--output", str(path)])
    assert asyncio.run(bench.benchmark(args)) == 1
    result = json.loads(path.read_bytes())
    assert "client_processes" in result["error"] and "server" not in result


class Loopback:
    def __init__(self, limit: int, warm: int, fail: bool = False) -> None:
        self.limit, self.warm, self.fail = limit, warm, fail
        self.posts: list[tuple[bytes, int, bytes]] = []
        self.connections = self.active = self.peak = self.gets = 0
        self.gates = [asyncio.Event(), asyncio.Event()]
        self.errors: list[Exception] = []

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        conn = self.connections
        try:
            while line := await reader.readline():
                headers = {}
                while (hdr := await reader.readline()) not in (b"\r\n", b""):
                    key, value = hdr.strip().split(b":", 1)
                    headers[key.lower()] = value.strip()
                status = b"200 OK"
                if line.startswith(b"GET /v1/models "):
                    self.gets += 1
                    content = b'{"data":[{"id":"model-fixture"}]}'
                else:
                    assert line.startswith(b"POST /v1/chat/completions ")
                    body = await reader.readexactly(int(headers[b"content-length"]))
                    seq = len(self.posts)
                    self.posts.append((body, conn, headers[b"authorization"]))
                    phase = int(seq >= self.warm)
                    self.active += 1
                    self.peak = max(self.peak, self.active)
                    if self.active == (self.limit if phase else self.warm):
                        self.gates[phase].set()
                    await asyncio.wait_for(self.gates[phase].wait(), 10)
                    if self.fail and seq == 0:
                        status = b"429 Too Many Requests"
                        content = b"private server failure"
                    else:
                        content = (
                            b'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
                            b'data: {"choices":[],"usage":{"prompt_tokens":148,"completion_tokens":4,"total_tokens":152,'
                            b'"prompt_tokens_details":{"cached_tokens":0}}}\n\ndata: [DONE]\n\n'
                        )
                    self.active -= 1
                writer.write(b"HTTP/1.1 " + status + b"\r\nContent-Length: " + str(len(content)).encode() + b"\r\n\r\n" + content)
                await writer.drain()
        except Exception as exc:
            self.errors.append(exc)
        finally:
            writer.close()


async def launch(tmp: Path, engine: str, n: int, fresh: bool, fail: bool = False, ref: Path | None = None) -> tuple[dict, Path]:
    limit, warm, measured = n * 2, n, n * 4 + 1  # Deliberately uneven final wave.
    api = Loopback(limit, warm, fail)
    out = tmp / f"{engine}.json"
    extra = (["--fresh-connections"] if fresh else []) + (["--reference", str(ref)] if ref else [])
    cli = ["--engine", engine, *flags(n, limit, measured, warm), "--allow-fixture", "--output", str(out), *extra]
    args = bench.options(cli)
    async with await asyncio.start_server(api.handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "serving.bench_compare950",
            "--url",
            f"http://127.0.0.1:{port}",
            *cli,
            cwd=Path(__file__).resolve().parents[2],
            env={**os.environ, f"{engine.upper()}_API_KEY": "test-key"},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), 45)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        assert proc.returncode == int(fail), (stdout, stderr)
        assert not api.errors and api.gets == (1 if fail else 2)
    raw = out.read_bytes()
    assert b"test-key" not in stdout + stderr + raw and b"private server failure" not in stdout + stderr + raw
    report = json.loads(raw)
    assert report["passed"] is not fail and report["settings"]["client_processes"] == n
    group = report["profiles"]["short"]
    assert group["warmup"]["stats"]["failed"] == int(fail)
    assert len(api.posts) == warm + (0 if fail else measured)
    warm_items, (items,) = bench.prepare(args, "model-fixture", "short")
    assert Counter(row[0] for row in api.posts[:warm]) == Counter(item.body for item in warm_items)
    assert all(auth == b"Bearer test-key" for _, _, auth in api.posts)
    if fail:
        assert not group["rounds"] and "warmup failed" in report["error"]
        return report, out
    assert Counter(row[0] for row in api.posts[warm:]) == Counter(item.body for item in items)
    requests_by_conn = Counter(conn for _, conn, _ in api.posts)
    assert (len(requests_by_conn) == len(api.posts)) == fresh
    (batch,) = group["rounds"]
    assert api.peak == batch["peak_inflight"] == limit
    for part, inputs in [(group["warmup"], warm_items), (batch, items)]:
        records = part["samples"]
        assert part["stats"]["elapsed_s"] == max(s["client_done_s"] for s in records)
        for i, (sample, item) in enumerate(zip(records, inputs, strict=True)):
            assert sample["index"] == i and sample["client_process"] == i % n
            assert sample["input_sha256"] == hashlib.sha256(item.body).hexdigest()
            assert sample["client_done_s"] >= sample["start_s"] + sample["e2e_ms"] / 1000 > 0
    assert group["aggregate"]["output_per_s"] == pytest.approx(4 * measured / batch["stats"]["elapsed_s"])
    return report, out


def test_real_loopback_both_engines(tmp_path: Path) -> None:
    async def run() -> None:
        _, ref = await launch(tmp_path, "deepinfer", 8, True)
        report, _ = await launch(tmp_path, "vllm", 8, True, ref=ref)
        audit = report["audit"]
        assert audit["reference_client_processes"] == 8 and audit["same_load_settings"] and audit["both_passed"]
        checks = audit["profiles"]["short"]
        assert checks["same_warmup_bytes"] and checks["same_request_bytes"] and checks["same_reported_cache_hits"]

    asyncio.run(run())


@pytest.mark.parametrize("fail", [True, False])
def test_keepalive_and_warmup_failure(tmp_path: Path, fail: bool) -> None:
    asyncio.run(launch(tmp_path, "deepinfer", 2, False, fail=fail))
