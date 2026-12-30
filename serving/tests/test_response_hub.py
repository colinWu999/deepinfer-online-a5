# SPDX-License-Identifier: Apache-2.0
"""Real HTTP between two gateway processes and one private SQLite owner."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import shutil
import sqlite3
import ssl
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from serving import response_hub
from serving.api import create_app
from serving.errors import ServiceError
from serving.response_hub import ROOT, RemoteResponseDB
from serving.responses_persistent import PersistentStore
from serving.tests.test_api import MODEL, RESP, Stub
from serving.tests.test_cluster import free_port
from serving.tests.test_responses_persistent import KEY, REQUEST, RecoveryStub, frames, wait

SECRET = "test-hub-credential-not-for-deployment-123"
HEADERS = {"Authorization": "Bearer " + SECRET}


@pytest.fixture(autouse=True)
def credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPINFER_RESPONSES_SECRET", SECRET)
    monkeypatch.delenv("DEEPINFER_RESPONSES_CA", raising=False)


def serve(port: int, path: Path | str, mode: str, cert: Path | None) -> None:
    if mode == "hub":
        sys.argv = ["serving.response_hub", "--db", str(path), "--port", str(port)]
        if cert:
            sys.argv += ["--ssl-certfile", str(cert), "--ssl-keyfile", str(cert.with_suffix(".key"))]
        response_hub.main()
    else:
        store = PersistentStore(path, MODEL, lease=0.8)
        app = create_app(RecoveryStub(mode), response_store=store)
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="error")


@contextmanager
def live(path: Path | str, mode: str = "hub", *, cert: Path | None = None, port: int = 0) -> Iterator[tuple[str, mp.Process]]:
    port = port or free_port()
    worker = mp.get_context("spawn").Process(target=serve, args=(port, path, mode, cert))
    worker.start()
    url = ("https" if cert else "http") + f"://127.0.0.1:{port}"
    try:
        with httpx.Client(trust_env=False, timeout=2, verify=ssl.create_default_context(cafile=cert) if cert else True) as c:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and worker.is_alive():
                try:
                    if c.get(url + "/health").is_success:
                        break
                except httpx.HTTPError:
                    time.sleep(0.04)
            else:
                pytest.fail(f"{mode} failed to start")
        yield url, worker
    finally:
        if worker.is_alive():
            worker.kill()
        worker.join(5)
        worker.close()


def connect(url: str, *, deployment: str = MODEL, capacity: int = 128) -> RemoteResponseDB:
    return RemoteResponseDB(url, deployment, capacity, 1800, 128 << 20, 2 << 20, 0.8)


def test_validate_before_parsing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "private.db"
    for invalid in ("short", " " + SECRET, "不" * 32):
        monkeypatch.setenv("DEEPINFER_RESPONSES_SECRET", invalid)
        with pytest.raises(ValueError, match="independent"):
            response_hub.create_hub(path)
    monkeypatch.setenv("DEEPINFER_RESPONSES_SECRET", SECRET)
    with monkeypatch.context() as m:
        m.setenv("DEEPINFER_API_KEY", SECRET)
        with pytest.raises(ValueError, match="independent"):
            response_hub.create_hub(path)
    for url in ("http://user:pass@host", "http://host/a", "file:///bad", "http://127.0.0.1?oops"):
        with pytest.raises(ValueError):
            connect(url)
    monkeypatch.setattr(response_hub, "MAX_REQUEST", 256)
    with TestClient(response_hub.create_hub(path, deployment="expected")) as c:
        assert c.post(ROOT + "/open", content=b"x" * 257).status_code == 401
        assert c.post(ROOT + "/open", content=b"x" * 257, headers=HEADERS).status_code == 413
        bad = dict(deployment="foreign", capacity=1, ttl=7, limit=20, window=4, lease=2)
        assert c.post(ROOT + "/open", json={"policy": bad}, headers=HEADERS).status_code == 409
        assert not path.exists()


def test_authenticated_protocol_policy_and_lease_fencing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "hub.db"
    with live(path) as (url, _), httpx.Client(base_url=url, trust_env=False) as c, closing(connect(url)) as db:
        assert c.post(ROOT + "/read", json={}).status_code == 401
        assert c.get("/v1/responses").status_code == 401
        assert c.get("/v1/responses", headers=HEADERS).status_code == 404
        assert c.get("/openapi.json", headers=HEADERS).status_code == 404
        assert c.post(ROOT + "/execute", json={"sql": "SELECT 1"}, headers=HEADERS).status_code == 404
        payload = {"policy": db.policy, "rid": "resp_test", "history": True}
        for extra in ({"sql": "SELECT 1"}, {"history": 1}, {"rid": "../x"}):
            assert c.post(ROOT + "/read", json={**payload, **extra}, headers=HEADERS).status_code == 400
        with monkeypatch.context() as m:
            m.setenv("DEEPINFER_RESPONSES_SECRET", "other-" + SECRET)
            with pytest.raises(ServiceError, match="authentication"):
                connect(url)
        for kwargs in ({"deployment": "another deployment"}, {"capacity": 1}):
            with pytest.raises(ServiceError) as exc:
                connect(url, **kwargs)
            assert exc.value.status_code == 409 and exc.value.code == "store_mismatch"
        digest = hashlib.sha256(b"same").digest()
        key, rid = "idempotency", "resp_a"
        data = {"id": rid, "background": True, "status": "in_progress", "store": True}
        assert db.insert(data, [], {"seed": 5}, key, digest, ["created", "queued"], "A") == (rid, True)
        assert db.existing(key, digest) == rid
        assert db.save(rid, "A", 2, ["delta"], digest, data, None, None)
        assert not db.save(rid, "A", 2, ["duplicate"], digest, data, None, None)
        db.release(rid, "A")
        lost, claimed = db.tick({rid: "A"}, True)
        assert lost == [rid] and len(claimed) == 1
        job = claimed[0]
        assert job["body"]["seed"] == 5 and job["chain"] == digest and job["seq"] == 3
        assert not db.save(rid, "A", 3, ["stale"], digest, data, [], None)
        db.stop(rid, owner="A")
        assert db.read(rid)["ended"] is None
        assert db.save(rid, job["owner"], 3, ["done"], digest, {**data, "status": "completed"}, [], None)
        assert db.page(rid, 1) == ([(2, "delta"), (3, "done")], True)
        db.stop(rid, delete=True)
        with pytest.raises(ServiceError) as exc:
            db.read(rid)
        assert exc.value.status_code == 404


def test_idempotent_race_cancel_and_temporary_requests(tmp_path: Path) -> None:
    path = tmp_path / "jobs"
    a, b = Stub(), Stub()
    a.mode = b.mode = "wait"
    with (
        live(path) as (url, _),
        TestClient(create_app(a, response_store=PersistentStore(url, MODEL, lease=0.8))) as left,
        TestClient(create_app(b, response_store=PersistentStore(url, MODEL, lease=0.8))) as right,
    ):
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = [pool.submit(c.post, RESP, json=REQUEST, headers=KEY) for c in (left, right) * 3]
        replies = [r.result() for r in results]
        assert all(r.status_code == 200 for r in replies)
        assert len({r.json()["id"] for r in replies}) == 1
        route = RESP + "/" + replies[0].json()["id"]
        wait(left, route, ("in_progress",))
        # The owner publishes in_progress before it advances its generator.
        deadline = time.monotonic() + 3
        while not a.inputs and not b.inputs and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(a.inputs) + len(b.inputs) == 1
        other = right if a.inputs else left
        assert other.post(route + "/cancel").json()["status"] == "cancelled"
        assert left.get(route).json() == right.get(route).json()
        assert frames(left.get(route + "?stream=true").text)[-1]["type"] == "response.cancelled"
        assert other.post(RESP, json={**REQUEST, "input": "new"}, headers=KEY).status_code == 409
        assert other.post(ROOT + "/open", json={}).status_code == 404
        a.mode = b.mode = "ok"
        complete = left.post(RESP, json={"model": MODEL, "input": "hello"}).json()
        temp = right.post(RESP, json={"model": MODEL, "input": "private", "store": False, "previous_response_id": complete["id"]})
        assert temp.status_code == 200 and b.inputs[-1][1]["messages"][1]["content"] == "你好"
        assert left.get(RESP + "/" + temp.json()["id"]).status_code == 404
    with closing(sqlite3.connect(path)) as sql:
        assert sql.execute("SELECT count(*) FROM di_jobs").fetchone()[0] == 2


def test_hub_failure_and_reconnect(tmp_path: Path) -> None:
    path, port = tmp_path / "store", free_port()
    with live(path, port=port) as (url, worker), closing(connect(url)) as db:
        assert db.existing("probe-only", b"") is None
        worker.kill()
        worker.join(5)
        with pytest.raises(ServiceError) as exc:
            db.read("resp_unavailable")
        assert exc.value.status_code == 503 and exc.value.code == "store_unavailable"
        with live(path, port=port):
            # The same client must re-bind without a manual open or restart.
            assert db.existing("probe-only", b"") is None
            with pytest.raises(ServiceError) as exc:
                db.read("resp_unknown")
            assert exc.value.status_code == 404


def test_gateway_crash_resume_and_hub_restart(tmp_path: Path) -> None:
    path = tmp_path / "jobs"
    port = free_port()
    with (
        live(path, port=port) as (url, _),
        live(url, "stall") as (first, worker),
        live(url, "continue") as (second, _),
        httpx.Client(trust_env=False, timeout=15) as c,
    ):
        rid = c.post(first + RESP, json=REQUEST, headers=KEY).json()["id"]
        stream = second + RESP + "/" + rid + "?stream=true"
        events = []
        with c.stream("GET", stream) as response:
            for line in response.iter_lines():
                if line.startswith("data: "):
                    event = json.loads(line[6:])
                    events.append(event)
                    if event["type"] == "response.output_text.delta" and worker.is_alive():
                        worker.kill()
                        worker.join(5)
                        assert not worker.is_alive()
        assert [e["sequence_number"] for e in events] == list(range(len(events)))
        assert events[-1]["type"] == "response.completed"
        text = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
        assert text.startswith("你") and text.endswith("好") and text.count("你") == 1
        assert events[-1]["response"]["output"][0]["content"][0]["text"] == text
        assert c.post(second + RESP, json=REQUEST, headers=KEY).json()["id"] == rid
        assert frames(c.get(stream + "&starting_after=2").text) == events[3:]
    with live(path, port=port) as (url, _), closing(connect(url)) as db:
        assert db.read(rid)["data"] == events[-1]["response"]
        with pytest.raises(ServiceError, match="deployment"):
            connect(url, deployment="wrong")


def test_https_requires_site_trust(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    openssl = shutil.which("openssl")
    if not openssl and (git := shutil.which("git")):
        bundled = Path(git).resolve().parents[1] / "usr" / "bin" / "openssl.exe"
        if bundled.is_file():
            openssl = str(bundled)
    if not openssl:
        pytest.skip("OpenSSL CLI required to issue a temporary test certificate")
    cert = tmp_path / "site.pem"
    subprocess.run(
        [
            openssl,
            "req",
            "-x509",
            "-nodes",
            "-newkey",
            "rsa:2048",
            "-days",
            "1",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
            "-keyout",
            str(cert.with_suffix(".key")),
            "-out",
            str(cert),
        ],
        check=True,
        timeout=15,
        capture_output=True,
    )
    with live(tmp_path / "tls.db", cert=cert) as (url, _):
        with pytest.raises(ServiceError, match="unavailable"):
            connect(url)
        monkeypatch.setenv("DEEPINFER_RESPONSES_CA", str(cert))
        with closing(connect(url)) as db:
            assert db.existing("unseen", hashlib.sha256(b"x").digest()) is None
