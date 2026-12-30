# SPDX-License-Identifier: Apache-2.0
"""Operator-only acceptance from the decode host. Uses synthetic requests per rank."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import aclosing
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import httpx

from .cluster import Lease, Remote, Router
from .codec import Codec
from .config import arguments
from .errors import ServiceError
from .pair import PROFILES, Pair
from .verify import require, verify


async def exercise(remote: Remote, codec: Codec, rank: int, ids: list[int]) -> dict:
    rid = "accept-" + uuid4().hex
    job, _ = codec.prepare(rid, {"prompt": ids, "temperature": 0, "max_tokens": 4, "seed": 1729})
    job.params["first_n_token_no_eos"] = 1
    router = Router(remote.cfg)
    router.cursor = rank
    lease: Lease = router.acquire(job, remote.limits)
    require(lease.rank == rank, f"Rank {rank} cannot admit an acceptance prompt")
    started = time.monotonic()
    count = 0
    hit = 0
    finish = ""
    try:
        async with asyncio.timeout(remote.cfg.timeout), aclosing(remote.stream(lease, job)) as stream:
            async for pkt in stream:
                if not count:
                    require(len(pkt.tokens) == 1 and not pkt.finish, "Expected exactly one nonterminal token on D admission")
                    hit = pkt.cached
                require(pkt.prompt_len == len(ids), "Prompt count mismatch")
                count += len(pkt.tokens)
                finish = pkt.finish
    finally:
        lease.close()
    require(1 < count <= 4 and finish in {"stop", "length"}, "Decode did not complete within budget")
    return {
        "prompt": len(ids),
        "cached": hit,
        "generated": count,
        "finish": finish,
        "elapsed_ms": round((time.monotonic() - started) * 1000, 2),
    }


async def acceptance(remote: Remote, plan: Pair) -> list[dict]:
    codec = Codec(remote.cfg)
    salt = uuid4().hex
    # A shared D cache may satisfy the entire cold request from another
    # rank. Salt each pair separately to require real transport on every link.
    ids = [codec.encode(f"{salt}-{rank}\n" + ("Compare two neighboring integers in a simple sequence. " * 120)) for rank in range(plan.dp)]
    require(all(len(prompt) >= 257 for prompt in ids), "Insufficient prompt tokens")
    # Run the same phase concurrently across all ranks to avoid forcing every
    # other EP rank through hundreds of empty placeholder forwards.
    results = [{"rank": i} for i in range(plan.dp)]
    before = remote.status["decode"]["ranks"]
    for label, n in (("cold", 256), ("extend", 257)):
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(exercise(remote, codec, rank, ids[rank][:n])) for rank in range(plan.dp)]
        for row, task in zip(results, tasks, strict=True):
            row[label] = task.result()
            if label == "extend":
                require(row[label]["cached"] == 256, f"Rank {row['rank']} did not restore its 256-token checkpoint")
    for _ in range(12):
        await asyncio.sleep(0.5)
        await remote._probe()
        require(remote.ready(), "P/D readiness was lost during transport verification")
        after = remote.status["decode"]["ranks"]
        if all(b.get("transfer_transfers", 0) - a.get("transfer_transfers", 0) >= 2 for a, b in zip(before, after, strict=True)):
            break
    else:
        raise RuntimeError("D did not report both completed KV transfers on every rank")
    for row, old, new in zip(results, before, after, strict=True):
        fields = (
            "fabric_bytes",
            "tcp_bytes",
            "fabric_failures",
            "missing_blocks",
            "missing_states",
            "transfer_microseconds",
            "direct_bytes",
            "direct_failures",
        )
        delta = {k: new.get("transfer_" + k, 0) - old.get("transfer_" + k, 0) for k in fields}
        row["transport_delta"] = delta
        if plan.zero_bounce:
            require(
                delta["direct_bytes"] == delta["fabric_bytes"] > 0
                and not delta["direct_failures"]
                and not new.get("transfer_direct_disabled"),
                f"Rank {row['rank']} did not use the device-direct path exclusively",
            )
        if plan.decode_zos:
            row["zos_steps"] = new.get("zos_steps", 0) - old.get("zos_steps", 0)
            require(row["zos_steps"] > 0, f"Rank {row['rank']} has no decode ZOS steps")
        if plan.transport == "tcp":
            require(delta["tcp_bytes"] > 0, f"Rank {row['rank']} has no measured TCP payload")
        else:
            require(
                delta["fabric_bytes"] > 0
                and not delta["tcp_bytes"]
                and not delta["fabric_failures"]
                and not new.get("transfer_fabric_disabled"),
                f"Rank {row['rank']} used a fallback or did not move bytes on {plan.transport}",
            )
    return results


def verify_plan(plan: Pair, peers: dict) -> None:
    """Reject a stale, mutually compatible P/D pair running different settings."""
    _, p_seqs, d_seqs, *_ = PROFILES[plan.profile]
    for role in ("prefill", "decode"):
        p = role == "prefill"
        info = peers[role]["contract"]
        expected = {
            "accelerator": "ascend",
            "transport": plan.transport,
            "kv_host": plan.p_ip,
            "kv_port": plan.kv_port,
            "fabric_port": plan.fabric_port if plan.transport != "tcp" else 0,
            "sequences": p_seqs if p else d_seqs,
            "batch_tokens": 32768 if p else 16384,
            "memory_fraction": 0.80 if p else 0.72,
            "stage": plan.stage_mb << 20,
            "host_mb": plan.host_mb,
            "device_mb": plan.device_budget(p),
            "zero_bounce": plan.zero_bounce,
            "shared_mb": plan.kv_shared_mb if plan.kv_shared_dir else 0,
        }
        for key, value in expected.items():
            require(info[key] == value, f"{role} {key} differs from the deployment plan")
        if plan.hash_weights and not plan.fixture:
            require(info["checkpoint"].startswith("full:"), f"{role} did not hash checkpoint payloads")
        if not plan.fixture:
            require(all(g["nextn"] == 5 for g in peers[role]["geometry"]), f"{role} draft count differs from the plan")
            require(all(g["zos"] == (not p and plan.decode_zos) for g in peers[role]["geometry"]), f"{role} ZOS differs from plan")
            env = plan.env(role)
            for key, value in {
                "engram_host": plan.host_engram,
                "engram_workers": plan.engram_workers,
                "eager": env["DEEPINFER_ENFORCE_EAGER"] == "1",
                "varlen": env["DEEPINFER_ENABLE_MTP_VARLEN"] == "1",
            }.items():
                require(info[key] == value, f"{role} {key} differs from plan")


async def check(plan: Pair, accept: bool, report: str | None, advanced: bool = False) -> None:
    if report and Path(report).exists():
        raise ValueError("Report path already exists")
    cfg = arguments(plan.flags("proxy"))
    remote = Remote(cfg)
    result = {"passed": False, "profile": plan.profile, "backend": cfg.backend, "transport": cfg.kv_transport, "dp": cfg.dp}
    try:
        await remote.start()
        require(remote.ready(), "P or D is down or incompatible. Check addresses, shared secret and deployment revision")
        verify_plan(plan, remote.status)
        async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
            response = (await client.get(plan.url + "/ready")).raise_for_status()
            require(response.json().get("status") == "ready", "The public API is not ready")
            result["deployment"] = remote.deployment_id
            require(response.headers.get("X-DeepInfer-Deployment") == remote.deployment_id, "Public API points to a different P/D group")
        result["capacity"] = [asdict(cap) for cap in remote.limits]
        result["fingerprint"] = remote.fingerprint
        result["checkpoint"] = remote.status["prefill"]["contract"]["checkpoint"]
        if accept:
            result["probes"] = await acceptance(remote, plan)
            await verify(plan.url, plan.request_timeout, plan.fixture, vision=advanced, advanced=advanced)
        await remote._probe()
        require(remote.ready(), "Peers lost readiness")
        require(remote.deployment_id == result["deployment"], "P/D restarted during acceptance")
        result["peers"] = remote.status
        result["passed"] = True
    except (httpx.HTTPError, ServiceError, ExceptionGroup, TimeoutError) as exc:
        if isinstance(exc, ExceptionGroup):
            for cause in exc.exceptions:
                print(f"Rank acceptance error · {type(cause).__name__} · {cause}")
        raise RuntimeError(f"Deployment verification failed · {exc}") from exc
    finally:
        await remote.close()
        if report:
            with Path(report).open("x", encoding="utf8") as stream:
                json.dump(result, stream, indent=2)
    print(f"PASS · {cfg.backend} · {cfg.dp} rank pairs · {cfg.kv_transport} · {result['checkpoint']}")
    for rank, cap in enumerate(remote.limits):
        print(f"rank {rank} · safe P blocks {cap.p_blocks} · safe D blocks {cap.d_blocks} · staged MiB {cap.stage_bytes >> 20}")
