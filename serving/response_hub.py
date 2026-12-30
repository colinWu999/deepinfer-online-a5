# SPDX-License-Identifier: Apache-2.0
"""Private, single-host Responses WAL owner for gateways on separate hosts."""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
import ssl
import stat
import threading
from pathlib import Path
from typing import Annotated, Any

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import Field
from pydantic_core import from_json

from .api import Boundary
from .config import validate_responses_url
from .errors import ServiceError
from .protocol import Strict
from .response_db import ResponseDB, encode, unknown

ROOT = "/internal/responses/v1"
MAX_REQUEST = 64 << 20
# A tick can return four claims, each with its original body/history and a
# newer output snapshot. Bound even that compound reply on both hosts.
MAX_REPLY = 8 * MAX_REQUEST + (2 << 20)
TOKEN = r"^[A-Za-z0-9_.-]{1,160}$"
Token = Annotated[str, Field(pattern=TOKEN)]
Digest = Annotated[str, Field(pattern=r"^([0-9a-f]{64})?$")]
Key = Annotated[str, Field(min_length=1, max_length=256)]
Frames = Annotated[list[str], Field(max_length=1024)]


def _secret() -> str:
    value = os.getenv("DEEPINFER_RESPONSES_SECRET", "")
    if (
        len(value) < 32
        or not value.isascii()
        or not value.isprintable()
        or value.strip() != value
        or value in (os.getenv("DEEPINFER_API_KEY"), os.getenv("DEEPINFER_PD_SECRET"))
    ):
        raise ValueError("Use an independent DEEPINFER_RESPONSES_SECRET of at least 32 printable ASCII characters")
    return value


class Policy(Strict):
    deployment: str = Field(min_length=1, max_length=1024)
    capacity: int = Field(gt=0, le=4096)
    ttl: int | float = Field(gt=0, le=365 * 86400)
    limit: int = Field(gt=0, le=1 << 40)
    window: int = Field(gt=0, le=MAX_REQUEST)
    lease: int | float = Field(gt=0, le=3600)


class Open(Strict):
    policy: Policy


class Existing(Open):
    key: Key
    digest: Digest


class Insert(Open):
    data: dict
    history: list[dict]
    body: dict
    key: Key | None
    digest: Digest
    frames: Frames
    owner: Token


class JobRef(Open):
    rid: Token


class Read(JobRef):
    history: bool


class Page(JobRef):
    after: int = Field(ge=-1, le=2**63 - 1)


class Stop(JobRef):
    delete: bool
    owner: Token | None


class Release(JobRef):
    owner: Token


class Save(Release):
    seq: int = Field(ge=1, le=2**63 - 1025)
    frames: Frames
    chain: Digest
    data: dict
    history: list[dict] | None
    error: list | None


class Tick(Open):
    active: dict[Token, Token] = Field(max_length=4096)
    ready: bool


def _reply(result: Any) -> Response:
    raw = encode({"result": result}).encode()
    if len(raw) > MAX_REPLY:
        raise ServiceError(503, "Response hub reply too large", "store_unavailable")
    return Response(raw, media_type="application/json")


def create_hub(path: Path, *, deployment: str | None = None) -> FastAPI:
    """An authenticated first open binds the deployment and policy in di_config.

    Re-send that identity on every operation so existing gateways survive a
    restart of the hub. Only this process knows the filesystem path.
    """
    if not path.is_absolute() or path.is_symlink() or not path.parent.is_dir():
        raise ValueError("Provide an absolute, local SQLite database path")
    if path.exists() and (not path.is_file() or (os.name == "posix" and stat.S_IMODE(path.stat().st_mode) & 0o077)):
        raise ValueError("Require a private 0600 SQLite database")
    guard = threading.Lock()
    policy: Policy | None = None
    repo: ResponseDB | None = None
    app = FastAPI(openapi_url=None, redirect_slashes=False)
    app.add_middleware(Boundary, api_key=_secret(), max_body_bytes=MAX_REQUEST)

    def database(msg: Open) -> ResponseDB:
        nonlocal policy, repo
        with guard:
            if (deployment is not None and msg.policy.deployment != deployment) or (policy and policy != msg.policy):
                raise ServiceError(409, "Response hub deployment or policy mismatch", "store_mismatch")
            if repo is None:
                try:
                    repo = ResponseDB(path, **msg.policy.model_dump())
                except ValueError:
                    raise ServiceError(409, "Response hub deployment or policy mismatch", "store_mismatch") from None
                policy = msg.policy
            return repo

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> Response:
        return JSONResponse({"code": "invalid_request_error"}, 400)

    @app.exception_handler(ServiceError)
    async def domain(_: Request, exc: ServiceError) -> Response:
        return JSONResponse({"code": exc.code, "message": exc.message}, exc.status_code)

    @app.exception_handler(sqlite3.Error)
    async def unavailable(_: Request, exc: sqlite3.Error) -> Response:
        return JSONResponse({"code": "store_unavailable"}, 503)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post(ROOT + "/open")
    def bind(msg: Open) -> Response:
        database(msg)
        return _reply(True)

    @app.post(ROOT + "/existing")
    def existing(msg: Existing) -> Response:
        return _reply(database(msg).existing(msg.key, bytes.fromhex(msg.digest)))

    @app.post(ROOT + "/insert")
    def insert(msg: Insert) -> Response:
        rid = msg.data.get("id")
        if not isinstance(rid, str) or not re.fullmatch(TOKEN, rid) or not msg.frames:
            raise ServiceError(400, "Invalid response ID")
        if type(msg.data.get("background")) is not bool or msg.data.get("store", True) is not True:
            raise ServiceError(400, "Expected a stored response")
        return _reply(database(msg).insert(msg.data, msg.history, msg.body, msg.key, bytes.fromhex(msg.digest), msg.frames, msg.owner))

    @app.post(ROOT + "/read")
    def read(msg: Read) -> Response:
        return _reply(database(msg).read(msg.rid, msg.history))

    @app.post(ROOT + "/page")
    def page(msg: Page) -> Response:
        return _reply(database(msg).page(msg.rid, msg.after))

    @app.post(ROOT + "/save")
    def save(msg: Save) -> Response:
        if msg.data.get("id") != msg.rid or msg.data.get("store", True) is not True:
            raise ServiceError(400, "Invalid response snapshot")
        if msg.error is not None and not (
            len(msg.error) == 3
            and type(msg.error[0]) is int
            and 400 <= msg.error[0] < 600
            and all(isinstance(x, str) for x in msg.error[1:])
            and msg.history is not None
        ):
            raise ServiceError(400, "Invalid response failure")
        return _reply(
            database(msg).save(msg.rid, msg.owner, msg.seq, msg.frames, bytes.fromhex(msg.chain), msg.data, msg.history, msg.error)
        )

    @app.post(ROOT + "/stop")
    def stop(msg: Stop) -> Response:
        if msg.owner is not None and msg.delete:
            raise ServiceError(400, "Attempt owners cannot delete jobs")
        database(msg).stop(msg.rid, msg.delete, msg.owner)
        return _reply(None)

    @app.post(ROOT + "/release")
    def release(msg: Release) -> Response:
        database(msg).release(msg.rid, msg.owner)
        return _reply(None)

    @app.post(ROOT + "/tick")
    def tick(msg: Tick) -> Response:
        lost, claims = database(msg).tick(msg.active, msg.ready)
        for job in claims:
            job["chain"] = job["chain"].hex()
        return _reply([lost, claims])

    return app


class RemoteResponseDB:
    """Synchronous ResponseDB interface for PersistentStore's worker threads."""

    def __init__(self, url: str, deployment: str, capacity: int, ttl: float, limit: int, window: int, lease: float) -> None:
        validate_responses_url(url)
        self.policy = Policy(deployment=deployment, capacity=capacity, ttl=ttl, limit=limit, window=window, lease=lease).model_dump()
        ca = os.getenv("DEEPINFER_RESPONSES_CA")
        self.client = httpx.Client(
            base_url=url.rstrip("/") + ROOT + "/",
            headers={"Authorization": "Bearer " + _secret(), "Accept-Encoding": "identity", "Content-Type": "application/json"},
            verify=ssl.create_default_context(cafile=ca) if ca and url.startswith("https://") else True,
            follow_redirects=False,
            trust_env=False,
            timeout=httpx.Timeout(5, connect=2, pool=2),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        try:
            if self._send("open") is not True:
                raise ServiceError(503, "Invalid Responses hub", "store_unavailable")
        except BaseException:
            self.close()
            raise

    def _send(self, operation: str, **fields: Any) -> Any:
        body = encode({"policy": self.policy, **fields}).encode()
        if len(body) > MAX_REQUEST:
            raise ServiceError(413, "Responses hub message exceeds 64 MiB", "request_too_large")
        if self.client.is_closed:
            raise ServiceError(503, "Responses hub client closed", "store_unavailable")
        try:
            # Do not retry writes after a timeout. A commit may have succeeded.
            with self.client.stream("POST", operation, content=body) as response:
                if response.headers.get("content-encoding", "identity") != "identity":
                    raise ValueError
                limit = MAX_REPLY if operation == "tick" else 2 * MAX_REQUEST
                if operation not in {"read", "page", "tick"} or response.status_code != 200:
                    limit = 4096
                buf = bytearray()
                for chunk in response.iter_raw():
                    if len(buf) + len(chunk) > limit:
                        raise ValueError
                    buf.extend(chunk)
                payload = from_json(buf, allow_inf_nan=False, cache_strings=False)
                if not isinstance(payload, dict):
                    raise ValueError
                if response.status_code == 200:
                    return payload["result"]
                if isinstance(payload.get("message"), str) and (response.status_code, payload.get("code")) in (
                    (404, "response_not_found"),
                    (409, "idempotency_conflict"),
                    (429, "rate_limit_error"),
                    (409, "store_mismatch"),
                ):
                    raise ServiceError(response.status_code, payload["message"], payload["code"])
        except (httpx.HTTPError, ValueError, KeyError, RuntimeError):
            pass
        raise ServiceError(503, "Responses hub unavailable or authentication failed", "store_unavailable")

    def existing(self, key: str, digest: bytes) -> str | None:
        return self._send("existing", key=key, digest=digest.hex())

    def insert(
        self, data: dict, history: list, body: dict, key: str | None, digest: bytes, frames: list[str], owner: str
    ) -> tuple[str, bool]:
        rid, created = self._send("insert", data=data, history=history, body=body, key=key, digest=digest.hex(), frames=frames, owner=owner)
        return rid, created

    def read(self, rid: str, history: bool = False) -> dict:
        if not re.fullmatch(TOKEN, rid):
            raise unknown()
        return self._send("read", rid=rid, history=history)

    def page(self, rid: str, after: int) -> tuple[list[tuple[int, str]], bool]:
        rows, ended = self._send("page", rid=rid, after=after)
        return [(n, frame) for n, frame in rows], ended

    def save(
        self, rid: str, owner: str, seq: int, frames: list[str], chain: bytes, data: dict, history: list | None, error: list | None
    ) -> bool:
        return self._send("save", rid=rid, owner=owner, seq=seq, frames=frames, chain=chain.hex(), data=data, history=history, error=error)

    def stop(self, rid: str, delete: bool = False, owner: str | None = None) -> None:
        self._send("stop", rid=rid, delete=delete, owner=owner)

    def release(self, rid: str, owner: str) -> None:
        self._send("release", rid=rid, owner=owner)

    def tick(self, active: dict[str, str], ready: bool) -> tuple[list[str], list[dict]]:
        lost, claims = self._send("tick", active=active, ready=ready)
        for job in claims:
            job["chain"] = bytes.fromhex(job["chain"])
        return lost, claims

    def close(self) -> None:
        self.client.close()


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8300)
    parser.add_argument("--deployment", help="Restrict first open to this exact deployment identity")
    parser.add_argument("--ssl-certfile")
    parser.add_argument("--ssl-keyfile")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or bool(args.ssl_certfile) != bool(args.ssl_keyfile):
        parser.error("Specify a valid port and supply both TLS certificate and key when using HTTPS")
    try:
        app = create_hub(args.db, deployment=args.deployment)
    except ValueError as exc:
        parser.error(str(exc))
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
        workers=1,
        proxy_headers=False,
        access_log=False,
        server_header=False,
        limit_concurrency=128,
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    main()
