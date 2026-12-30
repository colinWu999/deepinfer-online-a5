# SPDX-License-Identifier: Apache-2.0
"""Real SQLite transactions, independent ASGI workers and abrupt owner death."""

from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import sqlite3
import time
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from serving import response_db
from serving.api import create_app
from serving.responses import CreateResponse
from serving.responses_persistent import PersistentStore
from serving.tests.test_api import MODEL, RESP, STATS, Stub
from serving.tests.test_cluster import free_port

REQUEST = {"model": MODEL, "input": "第一句", "background": True}
KEY = {"Idempotency-Key": "same-request"}


@pytest.mark.parametrize(
    "statement,code,failures,opens",
    [
        ("SELECT 1 FROM sqlite_master", sqlite3.SQLITE_IOERR_TRUNCATE, 1, 2),
        ("BEGIN IMMEDIATE", sqlite3.SQLITE_IOERR_TRUNCATE, 1, 2),
        ("SELECT 1 FROM sqlite_master", sqlite3.SQLITE_IOERR_TRUNCATE, 5, 4),
        ("SELECT 1 FROM sqlite_master", sqlite3.SQLITE_IOERR_READ, 1, 1),
        ("UPDATE di_jobs", sqlite3.SQLITE_IOERR_TRUNCATE, 1, 1),
        ("COMMIT", sqlite3.SQLITE_IOERR_TRUNCATE, 1, 1),
    ],
)
def test_wal_retry_only_during_transaction_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, statement: str, code: int, failures: int, opens: int
) -> None:
    repo = PersistentStore(tmp_path / "jobs", MODEL).db
    data = {"id": "resp_A", "status": "in_progress", "background": True}
    repo.insert(data, [], {}, None, b"", ["first", "delta"], "owner")
    connects = 0
    fired = 0

    class Connection(sqlite3.Connection):
        def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
            nonlocal fired
            if sql.startswith(statement) and fired < failures:
                fired += 1
                exc = sqlite3.OperationalError("disk I/O error")
                exc.sqlite_errorcode = code
                raise exc
            return super().execute(sql, *args)

    original = sqlite3.connect

    def connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        nonlocal connects
        connects += 1
        return original(*args, **kwargs, factory=Connection)

    def run() -> None:
        if statement.startswith("SELECT"):
            assert repo.page("resp_A", 0) == ([(1, "delta")], False)
        else:
            repo.release("resp_A", "owner")

    # Exercise the Windows deferred-read path on Linux CI as well.
    monkeypatch.setattr(response_db, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(sqlite3, "connect", connect)
    if opens == 2:
        run()
    else:
        with pytest.raises(sqlite3.OperationalError):
            run()
    assert connects == opens and fired == min(opens, failures)


def test_expired_fence_and_no_new_worker(tmp_path: Path) -> None:
    repo = PersistentStore(tmp_path / "responses", MODEL, lease=1).db
    data = {"id": "resp_A", "status": "in_progress", "background": False}
    assert repo.insert(data, [], {"prompt": "secret"}, None, b"", ["first"], "worker-A") == ("resp_A", True)
    repo.release("resp_A", "worker-A")
    repo.stop("resp_A", False, "worker-A")
    assert repo.read("resp_A")["ended"] is None
    assert not repo.save("resp_A", "worker-A", 1, [], b"", data, [], None)
    repo.tick({}, False)
    assert repo.read("resp_A")["error"][2] == "interrupted"


def test_first_post_can_receive_committed_result_after_eviction(tmp_path: Path) -> None:
    async def run() -> None:
        store = PersistentStore(tmp_path / "tiny", MODEL, capacity=1)
        service = Stub()
        store.start(service)
        try:
            first, _ = await store.submit(service, CreateResponse(model=MODEL, input="first"), None)
            await first.task
            second, _ = await store.submit(service, CreateResponse(model=MODEL, input="second"), None)
            assert (await store.wait(first)).data["status"] == "completed"
            assert (await store.wait(second)).data["status"] == "completed"
        finally:
            await store.close()

    asyncio.run(run())


def app(path: Path, stub: Stub, **options: Any) -> Any:
    return create_app(stub, response_store=PersistentStore(path, MODEL, lease=0.8, **options))


def wait(client: Any, route: str, target: tuple[str, ...] = ("completed",)) -> dict:
    until = time.monotonic() + 12
    while time.monotonic() < until:
        response = client.get(route)
        assert response.status_code == 200, response.text
        data = response.json()
        if data["status"] in target:
            return data
        time.sleep(0.02)
    pytest.fail(f"Job did not reach {target}: {data}")


def frames(text: str) -> list[dict]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def test_restart_history_stream_and_no_store(tmp_path: Path) -> None:
    path = tmp_path / "store.db"
    first, second = Stub(), Stub()
    with TestClient(app(path, first)) as c:
        job = c.post(RESP, json=REQUEST, headers=KEY).json()
        route = RESP + "/" + job["id"]
        expected = wait(c, route)
        assert len(first.inputs) == 1
    with TestClient(app(path, second)) as c:
        assert c.get(route).json() == expected
        assert c.post(RESP, json=REQUEST, headers=KEY).json() == expected
        assert c.post(RESP, json={**REQUEST, "input": "different"}, headers=KEY).status_code == 409
        assert not second.inputs
        replay = frames(c.get(route + "?stream=true&starting_after=2").text)
        assert [e["sequence_number"] for e in replay] == list(range(3, 3 + len(replay)))
        assert replay[-1]["type"] == "response.completed"
        for should_store in (True, False):
            res = c.post(
                RESP, json={"model": MODEL, "input": "第二句", "previous_response_id": job["id"], "store": should_store, "seed": 13}
            )
            assert res.status_code == 200, res.text
            assert c.get(RESP + "/" + res.json()["id"]).status_code == (200 if should_store else 404)
            assert second.inputs[-1][1]["messages"][1]["content"] == "你好"
            assert second.inputs[-1][1]["seed"] == 13
        fg = frames(c.post(RESP, json={"model": MODEL, "input": "stream", "stream": True}).text)
        assert fg[0]["type"] == "response.created" and fg[-1]["type"] == "response.completed"
        assert c.delete(route).status_code == 200 and c.get(route).status_code == 404
    with pytest.raises(ValueError, match="deployment"):
        PersistentStore(path, "different", lease=0.8)


def test_multi_gateway_racing_submit_remote_cancel(tmp_path: Path) -> None:
    a, b = Stub(), Stub()
    a.mode = b.mode = "wait"
    path = tmp_path / "jobs.db"
    with TestClient(app(path, a)) as left, TestClient(app(path, b)) as right:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(client.post, RESP, json=REQUEST, headers=KEY) for client in [left, right] * 4]
            results = [f.result() for f in futures]
        assert all(r.status_code == 200 for r in results)
        assert len({r.json()["id"] for r in results}) == 1
        route = RESP + "/" + results[0].json()["id"]
        wait(left, route, ("in_progress",))
        until = time.monotonic() + 3
        while not (a.inputs or b.inputs) and time.monotonic() < until:
            time.sleep(0.01)
        assert len(a.inputs) + len(b.inputs) == 1
        other = right if a.inputs else left
        assert other.post(route + "/cancel").json()["status"] == "cancelled"
        assert left.get(route).json() == right.get(route).json()
        assert frames(left.get(route + "?stream=true").text)[-1]["type"] == "response.cancelled"
        until = time.monotonic() + 3
        while not (a.closed or b.closed) and time.monotonic() < until:
            time.sleep(0.02)
        assert len(a.closed) + len(b.closed) == 1


def test_budget_retention_and_failure(tmp_path: Path) -> None:
    stub = Stub()
    with TestClient(app(tmp_path / "jobs", stub, capacity=1, journal_bytes=2800, ttl=0.75)) as c:
        stub.mode = "wait"
        route = RESP + "/" + c.post(RESP, json=REQUEST).json()["id"]
        assert c.post(RESP, json=REQUEST).status_code == 429
        assert c.post(route + "/cancel").status_code == 200
        stub.mode = "overload"
        res = c.post(RESP, json={**REQUEST, "background": False})
        assert res.status_code == 429
        assert c.get(route).status_code == 404
        stub.mode = "ok"
        route = RESP + "/" + c.post(RESP, json=REQUEST).json()["id"]
        wait(c, route)
        assert c.get(route + "?stream=true").status_code == 410
        time.sleep(0.8)
        assert c.get(route).status_code == 404


class RecoveryStub(Stub):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode

    async def generate(self, request_id: str, body: dict) -> AsyncIterator[dict]:
        # Include the persisted seed. Restart must not accidentally resample.
        if self.mode in ("call", "call-stall"):
            yield {"tool_calls": [{"id": uuid4().hex, "type": "function", "function": {"name": "weather", "arguments": "{}"}}]}
            if self.mode == "call-stall":
                await asyncio.Future()
            yield {"finish_reason": "tool_calls", "usage": STATS}
            return
        yield {"content": ("错" if self.mode == "different" else "你") + str(body["seed"])}
        if self.mode == "stall":
            await asyncio.Future()
        yield {"content": "好", "finish_reason": "stop", "usage": STATS}


def host(port: int, path: Path, mode: str) -> None:
    uvicorn.run(app(path, RecoveryStub(mode)), host="127.0.0.1", port=port, log_level="error")


@pytest.mark.parametrize("mode", ["continue", "different", "call"])
def test_real_process_crash_and_replay(tmp_path: Path, mode: str) -> None:
    path = tmp_path / "jobs"
    processes = []
    ctx = mp.get_context("spawn")
    clients = []
    try:
        for variant in ("call-stall" if mode == "call" else "stall", mode):
            port = free_port()
            p = ctx.Process(target=host, args=(port, path, variant))
            p.start()
            processes.append(p)
            c = httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=10)
            clients.append(c)
            until = time.monotonic() + 20
            while time.monotonic() < until and p.is_alive():
                try:
                    if c.get("/ready").status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(0.05)
            else:
                pytest.fail("Worker did not start")
        one, two = clients
        route = RESP + "/" + one.post(RESP, json=REQUEST, headers=KEY).json()["id"]
        with two.stream("GET", route + "?stream=true") as stream:
            items = []
            for line in stream.iter_lines():
                if not line.startswith("data: "):
                    continue
                item = json.loads(line[6:])
                items.append(item)
                if item["type"] in {"response.output_text.delta", "response.function_call_arguments.delta"} and processes[0].is_alive():
                    processes[0].kill()
                    processes[0].join(5)
                    assert not processes[0].is_alive()
        assert [item["sequence_number"] for item in items] == list(range(len(items)))
        observed = [e["delta"] for e in items if e["type"] == "response.output_text.delta"]
        again = two.post(RESP, json=REQUEST, headers=KEY).json()
        assert route.endswith(again["id"])
        assert items[-1]["response"] == again
        if mode == "call":
            assert again["status"] == "completed"
            items_added = [e["item"] for e in items if e["type"] == "response.output_item.added"]
            assert len(items_added) == 1
            call_id = again["output"][0]["call_id"]
            assert items_added[0]["call_id"] == call_id
            with sqlite3.connect(path) as db:
                history = json.loads(db.execute("SELECT history FROM di_jobs").fetchone()[0])
                assert history[-1]["tool_calls"][0]["id"] == call_id
        elif mode == "continue":
            assert len(observed) == 2 and observed[0].startswith("你") and observed[1] == "好"
            assert again["status"] == "completed" and again["output"][0]["content"][0]["text"] == "".join(observed)
        else:
            assert len(observed) == 1 and again["error"]["code"] == "replay_mismatch"
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT attempts,body,owner FROM di_jobs").fetchone() == (2, None, None)
    finally:
        for c in clients:
            c.close()
        for p in processes:
            if p.is_alive():
                p.kill()
            p.join(5)
