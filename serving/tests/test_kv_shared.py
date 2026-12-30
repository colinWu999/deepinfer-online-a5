# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import hashlib
import json
import multiprocessing as mp
import sqlite3
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import pytest

from serving.config import Config
from serving.kv import KVStore
from serving.kv_shared import SharedKV
from serving.pool import RankPool
from serving.wire import Job


def rank(stack: ExitStack, path: Path, budget: int = 1000, local: int = 0) -> KVStore:
    cache = KVStore("same-model", block_size=4, host_bytes=local, checkpoint_tokens=8)
    cache.shared = SharedKV(path, budget)
    stack.callback(cache.shared.close)
    return cache


def test_full_state_and_image_isolation(tmp_path: Path) -> None:
    with ExitStack() as stack:
        a, b = [rank(stack, tmp_path / "test.sqlite") for _ in range(2)]
        a.save([1] * 8, [b"ab", b"cd"], b"1", "image")
        a.save([1] * 12, [b"ab", b"cd", b"ef"], b"2", "image")
        a.shared.flush()
        assert b.match([1] * 13).hit_tokens == 0
        assert b.match([1] * 8, "image").hit_tokens == 0
        assert b.match([1] * 12, "image").state == b"1"
        hit = b.match([1] * 13, "image")
        assert hit.state == b"2" and hit.blocks == [b"ab", b"cd", b"ef"] and hit.hit_tokens == 12
        digest = lambda data: hashlib.sha256(data).digest()
        rows = b.local_rows(b.prefix([3] * 8), [digest(b"ef"), digest(b"XX"), digest(b"1")])
        assert rows == [b"ef", None, b"1"]
        assert b.stats()["shared_wire_hits"] == 2 and a.stats()["shared_last_live_bytes"] == 8


def test_only_one_generation_and_skip_corrupt(tmp_path: Path) -> None:
    path = tmp_path / "test.db"
    with ExitStack() as stack:
        a, b = [rank(stack, path, local=40) for _ in range(2)]
        b.save([1] * 4, [b"zz"], b"3")
        b.shared.flush()
        a.save([1] * 8, [b"aa", b"bb"], b"2")
        a.shared.flush()
        hit = b.match([1] * 9, defer=True)
        assert hit.blocks == [b"aa", b"bb"] and hit.state == b"2" and not hit.host_rows
        with sqlite3.connect(path) as db:
            db.execute("UPDATE buffers SET value=? WHERE value=?", (b"xx", b"bb"))
        assert b.match([1] * 9).hit_tokens == 4
        assert b.stats()["shared_failures"] == 1
        with sqlite3.connect(path) as db:
            db.execute("UPDATE snapshots SET seal=X'00'")
        assert b.match([1] * 9).hit_tokens == 4
        assert b.stats()["shared_failures"] == 2


def test_budgets_dedup_and_complete_eviction(tmp_path: Path) -> None:
    with ExitStack() as stack:
        a, b = [rank(stack, tmp_path / "bounded", budget=8) for _ in range(2)]
        for i in range(3):
            a.save([i] * 8, [b"ab", bytes([i, i])], bytes([i]))
            a.shared.flush()
        assert a.stats()["shared_last_live_bytes"] == 8 and a.stats()["shared_evictions"] == 1
        assert not b.match([0] * 9).hit_tokens
        for i in (1, 2):
            assert b.match([i] * 9).hit_tokens == 8
        a.save([3] * 16, [b"ab"] * 4, b"z")
        assert a.stats()["shared_dropped"] == 1


def test_same_checkpoint_deduplicated_and_replaced(tmp_path: Path) -> None:
    with ExitStack() as stack:
        a, b = [rank(stack, tmp_path / "shared") for _ in range(2)]
        for _ in range(2):
            a.save([1] * 8, [b"ab", b"cd"], b"1")
            a.shared.flush()
        assert a.stats()["shared_deduplicated"] == 1
        assert b.match([1] * 9).state == b"1"
        a.save([1] * 8, [b"ab", b"ef"], b"2")
        a.shared.flush()
        assert a.stats()["shared_last_live_bytes"] == 5
        hit = b.match([1] * 9)
        assert hit.blocks == [b"ab", b"ef"] and hit.state == b"2"


def _concurrent(path: Path, value: int) -> None:
    with ExitStack() as stack:
        a = rank(stack, path, budget=4096)
        for i in range(12):
            row = bytes([value, i])
            a.save([1] * 8, [row] * 2, row)
            a.shared.flush()
            hit = a.match([1] * 9)
            assert hit.blocks == [hit.state] * 2
        assert not a.stats()["shared_failures"]


def test_multiple_publishers_are_atomic(tmp_path: Path) -> None:
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_concurrent, args=(tmp_path / "group", v)) for v in range(3)]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(35)
            assert p.exitcode == 0
    finally:
        for p in procs:
            if p.is_alive():
                p.kill()
                p.join(5)


def test_rank_pool_cross_rank_restore_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from serving.tests.test_cluster import free_port

    monkeypatch.setenv("DEEPINFER_PD_SECRET", "test-only-local-pair")
    monkeypatch.delenv("DEEPINFER_API_KEY", raising=False)
    cfg = Config(
        role="prefill", dp=2, ep=2, backend="fixture", kv_shared_dir=str(tmp_path), kv_shared_mb=1, kv_host_mb=0, kv_port=free_port()
    )

    async def run() -> None:
        with pytest.raises(ValueError, match="shared"):
            replace(cfg, kv_shared_mb=0).validate()
        pool = RankPool(cfg.validate())
        try:
            await pool.start()

            async def request(i: int, n: int) -> int:
                events = [pkt async for pkt in pool.stream(i, Job(f"x-{n}", [1] * n, {"max_tokens": 1}))]
                assert len(events) == 1 and events[0].finish == "length"
                return events[0].cached

            assert await request(0, 256) == 0
            deadline = time.monotonic() + 8
            while pool.status[0].get("kv_shared_published", 0) == 0 and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert await request(1, 257) == 256, json.dumps(pool.status)
        finally:
            await pool.close()
        assert not list(tmp_path.iterdir())

    asyncio.run(run())
