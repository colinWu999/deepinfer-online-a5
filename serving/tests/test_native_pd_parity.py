"""Two-phase native parity probe. Only explicit CLI invocation starts workers or contacts services.

    python -m serving.tests.test_native_pd_parity record normal.json --model-dir /models/V41
    python -m serving.tests.test_native_pd_parity compare normal.json --model-dir /models/V41

Use the same --dp, --ep, --revision and --max-model-len for both runs. Compare contacts
the configured private P and D services, with DEEPINFER_PD_SECRET in the environment.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import sys
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from serving.cluster import Remote, Router
from serving.codec import Codec
from serving.config import Config, arguments
from serving.placement import checkpoint_stamp
from serving.pool import RankPool
from serving.wire import Job, Packet


def _cases(cfg: Config) -> dict[str, Job]:
    codec = Codec(cfg)
    seed = 1729
    text = "Compare the next two consecutive prime numbers. "
    ids = codec.encode(text * 96)
    if len(ids) < 257:
        raise RuntimeError("Synthetic prompt is shorter than the boundary cases")
    cases = {}

    def add(name: str, **fields: Any) -> None:
        body = {"seed": seed, "temperature": 0.0, "max_tokens": 16, **fields}
        job, _ = codec.prepare("parity-" + uuid4().hex, body)
        # Force the first token to exercise decode even for a raw continuation.
        job.params["first_n_token_no_eos"] = 1
        cases[name] = job

    add("one-output", prompt=text, max_tokens=1)
    for n in (127, 128, 129, 257):
        add(f"prompt-{n}", prompt=ids[:n])
    add("seeded", prompt=ids[:257], temperature=0.65, top_p=0.9)
    add("scored", prompt=text * 6, logprobs=True, prompt_logprobs=True, temperature=1.0)
    add("regex", messages=[{"role": "user", "content": "Return three digits."}], response_format={"type": "regex", "regex": "[0-9]{3}"})
    image = Path(__file__).resolve().parents[2] / "examples" / "images" / "carrots.jpeg"
    data = "data:image/jpeg;base64," + base64.b64encode(image.read_bytes()).decode("ascii")
    add(
        "vision",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data}},
                    {"type": "text", "text": "Name the vegetable in one word."},
                ],
            }
        ],
    )
    return cases


def _case_key(job: Job) -> str:
    value = [job.ids, job.params, job.image_digest]
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class _CheckedRemote(Remote):
    """Observe raw PE and CE messages, preserving the production join and ticket cleanup."""

    async def _call(self, node: Literal["prefill", "decode"], rank: int, job: Job) -> AsyncGenerator[Packet]:
        first = True
        async with aclosing(super()._call(node, rank, job)) as stream:
            async for packet in stream:
                if first:
                    first = False
                    if node == "prefill":
                        if job.params["max_tokens"] == 1:
                            if not packet.finish or len(packet.tokens) != 1 or packet.handoff:
                                raise RuntimeError("Unexpected PE terminal packet")
                        elif not packet.handoff or packet.tokens or packet.finish:
                            raise RuntimeError("PE did not produce a clean handoff")
                    elif packet.tokens != [json.loads(job.handoff[64:])["first"]] or packet.finish:
                        raise RuntimeError("CE did not publish exactly the sampled PE token on admission")
                yield packet


async def _split_stream(remote: Remote, job: Job) -> AsyncGenerator[Packet]:
    # Use a fresh router for each request so that 128 -> 129 exercises prefix reuse on rank 0.
    lease = Router(remote.cfg).acquire(job)
    try:
        async with aclosing(remote.stream(lease, job)) as stream:
            async for packet in stream:
                yield packet
    finally:
        lease.close()


async def _collect(stream: AsyncGenerator[Packet], job: Job) -> dict:
    ids = []
    prompt_scores, scores, packet_sizes = [], [], []
    finish = ""
    prompt_len = cached = 0
    async with aclosing(stream):
        async for packet in stream:
            packet.check()
            if packet.id != job.id or finish or (prompt_len and prompt_len != packet.prompt_len):
                raise RuntimeError("Inconsistent sequence or unexpected packet after termination")
            if not ids and job.params.get("prompt_logprobs"):
                if packet.cached or len(packet.prompt_scores) != packet.prompt_len - 1:
                    raise RuntimeError("Scored prompt was cached or has incomplete logprobs")
                prompt_scores = packet.prompt_scores
            elif packet.prompt_scores:
                raise RuntimeError("Unexpected or repeated prompt scores")
            if len(packet.scores) != (len(packet.tokens) if job.params.get("logprobs") else 0):
                raise RuntimeError("Token scores do not match emitted tokens")
            scores.extend(value for value, _, _ in packet.scores)
            packet_sizes.append(len(packet.tokens))
            ids.extend(packet.tokens)
            prompt_len, cached, finish = packet.prompt_len, packet.cached, packet.finish
    if not 0 < len(ids) <= job.params["max_tokens"] or not finish or prompt_len < len(job.ids):
        raise RuntimeError("Missing tokens, prompt length or stop reason")
    if not all(map(math.isfinite, prompt_scores + scores)):
        raise RuntimeError("Nonfinite token scores")
    return {
        "key": _case_key(job),
        "prompt_len": prompt_len,
        "tokens": ids,
        "finish": finish,
        "cached": cached,
        "prompt_scores": prompt_scores,
        "scores": scores,
        "packet_sizes": packet_sizes,
    }


def _difference(left: dict, right: dict) -> str:
    for field in ("key", "prompt_len", "finish"):
        if left[field] != right[field]:
            return f"{field} differs"
    for index, (a, b) in enumerate(zip(left["tokens"], right["tokens"], strict=False), 1):
        if a != b:
            return f"output token {index} differs ({a} vs {b})"
    if len(left["tokens"]) != len(right["tokens"]):
        return "output length differs"
    for name in ("prompt_scores", "scores"):
        a, b = left.get(name, []), right.get(name, [])
        if len(a) != len(b):
            return f"{name} count differs"
        for i, (a_i, b_i) in enumerate(zip(a, b, strict=True)):
            if not math.isclose(a_i, b_i, rel_tol=0, abs_tol=1e-4):
                return f"{name}[{i}] differs ({a_i} vs {b_i})"
    return ""


async def _cancel_race(remote: Remote, template: Job, baseline: dict) -> None:
    """Disconnect a long stream on rank 0 after another stream has entered CE."""
    if remote.limits[0].d_seqs < 2:
        raise RuntimeError("The cancellation check requires at least two decode slots on rank 0")
    params = dict(template.params, max_tokens=512, ignore_eos=True)
    victim = replace(template, id="cancel-" + uuid4().hex, params=params)
    neighbour = replace(template, id="keep-" + uuid4().hex)
    async with aclosing(_split_stream(remote, victim)) as cancel:
        if (await anext(cancel)).terminal or (await anext(cancel)).terminal:
            raise RuntimeError("Cancellation target stopped before overlapping the neighbour")

        async def survivor() -> AsyncGenerator[Packet]:
            async with aclosing(_split_stream(remote, neighbour)) as keep:
                first = await anext(keep)
                await cancel.aclose()
                yield first
                async for packet in keep:
                    yield packet

        result = await _collect(survivor(), neighbour)
    if problem := _difference(baseline, result):
        raise RuntimeError("Cancellation damaged the concurrent request: " + problem)
    followup = replace(template, id="after-" + uuid4().hex)
    if problem := _difference(baseline, await _collect(_split_stream(remote, followup), followup)):
        raise RuntimeError("Post-cancellation request failed parity: " + problem)


async def _check_drain(remote: Remote, instance: str, before: dict, cancel_race: bool, expected_restores: int) -> None:
    # Per-rank counters are sent once a second. Require a new observation,
    # not a stale zero-load sample from before the probes were admitted.
    counters = ["zos_overlap_steps", "restores"]
    if cancel_race:
        counters.extend(("zos_cancel_flushes", "zos_preserved_packets"))
    idle = ("running", "waiting", "fetching", "retiring", "reserved_blocks", "zos_pending")
    for _ in range(20):
        await asyncio.sleep(0.5)
        await remote._probe()
        node = remote.status["decode"]
        if not remote.ready() or node["instance"] != instance:
            raise RuntimeError("Decode service restarted or became unavailable during ZOS checks")
        stats = node["ranks"][0]
        delta = {k: stats.get(k, 0) - before.get(k, 0) for k in counters}
        pending = {k: stats.get(k) for k in idle if stats.get(k) != 0}
        if all(n > 0 for n in delta.values()) and delta["restores"] >= expected_restores and not pending and node["loads"][0] == 0:
            print(f"ZOS rank 0 drained, observed increments {delta}", flush=True)
            return
    raise RuntimeError(f"Missing ZOS overlap, cancellation evidence or cleanup: {delta=}, {pending=}")


async def _run(
    mode: str, path: Path, cfg: Config, *, require_cache: bool = False, require_zos: bool = False, cancel_race: bool = False
) -> None:
    if cfg.backend != "native" or cfg.cp != 1 or cfg.role != ("normal" if mode == "record" else "proxy"):
        raise ValueError("Use native CP=1 with the role selected by the probe")
    require_zos |= cancel_race
    if mode != "compare" and require_zos:
        raise ValueError("--require-zos and --cancel-race are only available in compare mode")
    cases = _cases(cfg)
    fingerprint = cfg.fingerprint()
    if mode == "record":
        if path.exists():
            raise FileExistsError(f"Choose a new baseline file: {path}")
        backend = RankPool(cfg)
        digest = checkpoint_stamp(Path(cfg.model_dir), full=cfg.hash_weights)
        baseline: dict[str, Any] = {"format": 2, "fingerprint": fingerprint, "checkpoint": digest, "cases": {}}
    else:
        baseline = json.loads(path.read_text(encoding="utf-8"))
        if baseline.get("format") != 2 or baseline.get("fingerprint") != fingerprint or set(baseline["cases"]) != set(cases):
            raise ValueError("Incompatible baseline or model fingerprint")
        backend = _CheckedRemote(cfg)
    failures = []
    try:
        await backend.start()
        if not backend.ready():
            raise RuntimeError("Start the matching PE and CE and wait for readiness")
        if mode == "compare" and backend.status["prefill"]["contract"]["checkpoint"] != baseline.get("checkpoint"):
            raise ValueError("Checkpoint digest or hashing mode differs from NORMAL. Re-record with the same deployment file")
        if require_zos:
            node = backend.status["decode"]
            if not all(row.get("zos") is True for row in node["geometry"]):
                raise RuntimeError("All decode ranks must have native ZOS enabled")
            instance, before = node["instance"], node["ranks"][0]
        for name, job in cases.items():
            async with asyncio.timeout(cfg.timeout):
                stream = backend.stream(0, job) if mode == "record" else _split_stream(backend, job)
                result = await _collect(stream, job)
            if mode == "record":
                baseline["cases"][name] = result
                status = "recorded"
            else:
                problem = _difference(baseline["cases"][name], result)
                if require_cache and name == "prompt-129" and result["cached"] != 128:
                    problem = problem or "expected a 128-token cache hit"
                if problem:
                    failures.append(name)
                status = problem or "matched"
            print(
                f"{name}: {status}, generated={len(result['tokens'])}, cached={result['cached']}, tokens_per_step={result['packet_sizes']}",
                flush=True,
            )
        if require_zos:
            async with asyncio.timeout(cfg.timeout):
                if cancel_race:
                    await _cancel_race(backend, cases["prompt-257"], baseline["cases"]["prompt-257"])
                restores = sum(case.params["max_tokens"] > 1 for case in cases.values())
                await _check_drain(backend, instance, before, cancel_race, restores + (3 if cancel_race else 0))
    finally:
        await backend.close()
    if mode == "record":
        with path.open("x", encoding="utf-8") as output:
            json.dump(baseline, output, indent=2)
    if failures:
        raise SystemExit("Token parity failed for " + ", ".join(failures))


def test_comparison_detects_first_token_and_budget_errors() -> None:
    baseline = {"key": "x", "prompt_len": 7, "tokens": [3, 8], "finish": "length", "cached": 0}
    assert _difference(baseline, {**baseline, "cached": 4}) == ""
    assert "token 1" in _difference(baseline, {**baseline, "tokens": [7, 8]})
    assert "length" in _difference(baseline, {**baseline, "tokens": [3, 8, 8]})
    assert "finish" in _difference(baseline, {**baseline, "finish": "stop"})


def test_checked_remote_includes_pe_and_accepted_token_scores() -> None:
    from unittest.mock import patch

    import pytest

    remote = _CheckedRemote(Config(backend="fixture", role="proxy"))
    job = Job("scored", [5, 6, 7], {"logprobs": True, "prompt_logprobs": True, "max_tokens": 3})
    first = 9

    async def packets(self: Remote, node: str, rank: int, request: Job) -> AsyncGenerator[Packet]:
        assert rank == 0
        if node == "prefill":
            yield Packet(
                request.id,
                handoff=b"a" * 64 + b'{"first":9}',
                prompt_len=3,
                prompt_scores=[-0.4, -0.5],
                scores=[(-0.1, [], [])],
            )
        else:
            yield Packet(request.id, [first], prompt_len=3)
            yield Packet(request.id, [10, 11], "length", 3, scores=[(-0.2, [], []), (-0.3, [], [])])

    with patch.object(Remote, "_call", packets):
        result = asyncio.run(_collect(_split_stream(remote, job), job))
        assert result["tokens"] == [9, 10, 11] and result["packet_sizes"] == [1, 2]
        assert result["scores"] == [-0.1, -0.2, -0.3] and result["prompt_scores"] == [-0.4, -0.5]
        assert not _difference(result, {**result, "scores": [-0.10001, -0.2, -0.3]})
        assert "scores[0]" in _difference(result, {**result, "scores": [-0.15, -0.2, -0.3]})
        assert "prompt_scores[1]" in _difference(result, {**result, "prompt_scores": [-0.4, -0.2]})
        first = 12
        with pytest.raises(RuntimeError, match="CE did not publish"):
            asyncio.run(_collect(_split_stream(remote, job), job))


def test_cancellation_probe_exercises_real_stream_close() -> None:
    from types import SimpleNamespace
    from unittest.mock import patch

    remote = _CheckedRemote(Config(backend="fixture", role="proxy"))
    remote.limits = [SimpleNamespace(d_seqs=2)]
    job = Job("control", [5, 6, 7], {"max_tokens": 3})
    expected = {"key": _case_key(job), "prompt_len": 3, "tokens": [9, 10, 11], "finish": "length"}
    cancelled = []

    async def packets(self: Remote, node: str, rank: int, request: Job) -> AsyncGenerator[Packet]:
        assert rank == 0
        if node == "prefill":
            yield Packet(request.id, handoff=b"a" * 64 + b'{"first":9}', prompt_len=3)
            return
        victim = request.id.startswith("cancel-")
        if request.id.startswith("keep-"):
            assert not cancelled
        yield Packet(request.id, [9], prompt_len=3)
        if victim:
            try:
                yield Packet(request.id, [10], prompt_len=3)
                raise AssertionError("Expected early stream close")
            finally:
                cancelled.append(request.id)
        assert len(cancelled) == 1
        yield Packet(request.id, [10, 11], "length", 3)

    with patch.object(Remote, "_call", packets):
        asyncio.run(_cancel_race(remote, job, expected))
    assert len(cancelled) == 1


def test_drain_waits_for_final_restore_and_release() -> None:
    from unittest.mock import AsyncMock, patch

    remote = _CheckedRemote(Config(backend="fixture", role="proxy"))
    remote.healthy = True
    stats = dict.fromkeys(("running", "waiting", "fetching", "retiring", "reserved_blocks", "zos_pending"), 0)
    stats.update(zos_overlap_steps=2, zos_cancel_flushes=1, zos_preserved_packets=1)
    observations = iter(((1, 0), (3, 1), (3, 0)))

    async def probe() -> None:
        stats["restores"], stats["retiring"] = next(observations)
        remote.status["decode"] = {"ranks": [stats], "loads": [0], "instance": "ce"}

    with (
        patch.object(remote, "_probe", probe),
        patch.object(remote, "ready", return_value=True),
        patch.object(asyncio, "sleep", new_callable=AsyncMock) as wait,
    ):
        asyncio.run(_check_drain(remote, "ce", {}, True, 3))
        assert wait.await_count == 3


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in {"record", "compare"}:
        print(__doc__)
        raise SystemExit(0 if "--help" in sys.argv else 2)
    mode, path, opts = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    flags = {name: True for name in ("require_cache", "require_zos", "cancel_race") if "--" + name.replace("_", "-") in opts}
    for name in flags:
        opts.remove("--" + name.replace("_", "-"))
    os.environ["DEEPINFER_ENABLE_MTP_VARLEN"] = "0"
    os.environ["DEEPINFER_BATCH_INVARIANT"] = "1"
    os.environ["DEEPINFER_ZERO_OVERHEAD_SCHEDULING"] = "0"
    os.environ["DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE"] = "off"
    cfg = arguments(["--role", "normal" if mode == "record" else "proxy", *opts])
    asyncio.run(_run(mode, path, cfg, **flags))
