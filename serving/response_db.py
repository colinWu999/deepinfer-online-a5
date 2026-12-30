# SPDX-License-Identifier: Apache-2.0
"""Single-host SQLite WAL repository shared by API processes in one trust domain."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from .api_stream import event
from .errors import ServiceError

SCHEMA = """
CREATE TABLE IF NOT EXISTS di_config(id INTEGER PRIMARY KEY, deployment TEXT);
CREATE TABLE IF NOT EXISTS di_jobs(
 id TEXT PRIMARY KEY, idem BLOB UNIQUE, digest BLOB, data TEXT NOT NULL, history TEXT NOT NULL, body TEXT,
 bg INTEGER, owner TEXT, expires REAL, attempts INTEGER, ended REAL, error TEXT, seq INTEGER,
 chain BLOB, bytes INTEGER, journal INTEGER);
CREATE INDEX IF NOT EXISTS di_leases ON di_jobs(ended,expires);
CREATE TABLE IF NOT EXISTS di_events(
 id TEXT REFERENCES di_jobs(id) ON DELETE CASCADE, n INTEGER, frame TEXT, size INTEGER, PRIMARY KEY(id,n));
"""


def encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def unknown() -> ServiceError:
    return ServiceError(404, "Unknown or expired response", "response_not_found")


class ResponseDB:
    """Every mutation is fenced by a random attempt ID. Never store Python objects."""

    def __init__(self, path: Path, deployment: str, capacity: int, ttl: float, limit: int, window: int, lease: float) -> None:
        self.path, self.capacity, self.ttl = path, capacity, ttl
        self.limit, self.window, self.lease = limit, window, lease
        if not path.is_absolute() or path.is_symlink() or lease <= 0:
            raise ValueError("Use an absolute, local Responses database and positive lease")
        try:
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        except FileExistsError:
            if not path.is_file() or (os.name == "posix" and stat.S_IMODE(path.stat().st_mode) & 0o077):
                raise ValueError("Require a private 0600 SQLite database") from None
        identity = encode([1, deployment, capacity, ttl, limit, window, lease])
        for attempt in range(30):
            try:
                with self._transaction(init=True) as db:
                    if db.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() != "wal":
                        raise ValueError("Responses database requires local WAL support")
                    db.executescript(SCHEMA)
                    db.execute("INSERT OR IGNORE INTO di_config VALUES(1,?)", (identity,))
                    if db.execute("SELECT deployment FROM di_config").fetchone()[0] != identity:
                        raise ValueError("Use the same model, policy and deployment for this Responses store")
                break
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) or attempt == 29:
                    raise
                time.sleep(0.02)

    @contextmanager
    def _transaction(self, *, read: bool = False, init: bool = False) -> Iterator[sqlite3.Connection]:
        # After abrupt owner death Windows can briefly deny truncation of the
        # WAL shared-memory file. Reopen only before handing out the transaction.
        for attempt in range(4):
            with closing(sqlite3.connect(self.path, timeout=3, isolation_level=None)) as db:
                try:
                    db.row_factory = sqlite3.Row
                    db.execute("PRAGMA foreign_keys=ON")
                    if not init:
                        db.execute("BEGIN" if read else "BEGIN IMMEDIATE")
                        if read and os.name == "nt":
                            # Deferred BEGIN opens the WAL on its first database read.
                            db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
                except sqlite3.OperationalError as exc:
                    if getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_IOERR_TRUNCATE or attempt == 3:
                        raise
                else:
                    # Never retry application statements or an ambiguous COMMIT.
                    yield db
                    if db.in_transaction:
                        db.execute("COMMIT")
                    return
            time.sleep(0.01 * (2**attempt))

    def _prune(self, db: sqlite3.Connection, reserve: int = 0, size: int = 0) -> None:
        db.execute("DELETE FROM di_jobs WHERE ended < ?", (time.time() - self.ttl,))
        count, total = db.execute("SELECT count(*),coalesce(sum(bytes+journal),0) FROM di_jobs").fetchone()
        if count + reserve <= self.capacity and total + size <= self.limit:
            return
        for rid, cost in db.execute("SELECT id,bytes+journal FROM di_jobs WHERE ended IS NOT NULL ORDER BY ended").fetchall():
            db.execute("DELETE FROM di_jobs WHERE id=?", (rid,))
            count -= 1
            total -= cost
            if count + reserve <= self.capacity and total + size <= self.limit:
                return
        if reserve:
            raise ServiceError(429, "Persistent response store full", "rate_limit_error")

    def _existing(self, db: sqlite3.Connection, key: str | None, digest: bytes) -> str | None:
        if key is None:
            return None
        row = db.execute(
            "SELECT id,digest FROM di_jobs WHERE idem=? AND (ended IS NULL OR ended>=?)",
            (hashlib.sha256(key.encode()).digest(), time.time() - self.ttl),
        ).fetchone()
        if row is not None and row["digest"] != digest:
            raise ServiceError(409, "Idempotency key reused with different parameters", "idempotency_conflict")
        return row["id"] if row else None

    def existing(self, key: str, digest: bytes) -> str | None:
        with self._transaction(read=True) as db:
            return self._existing(db, key, digest)

    def _append(self, db: sqlite3.Connection, rid: str, seq: int, frames: list[str], size: int) -> None:
        for frame in frames:
            n = len(frame.encode())
            db.execute("INSERT INTO di_events VALUES(?,?,?,?)", (rid, seq, frame, n))
            seq += 1
            size += n
        while size > self.window:
            first, n = db.execute("SELECT n,size FROM di_events WHERE id=? ORDER BY n LIMIT 1", (rid,)).fetchone()
            if first == seq - 1:
                break
            db.execute("DELETE FROM di_events WHERE id=? AND n=?", (rid, first))
            size -= n
        db.execute("UPDATE di_jobs SET seq=?,journal=? WHERE id=?", (seq, size, rid))

    def insert(
        self, data: dict, history: list, body: dict, key: str | None, digest: bytes, frames: list[str], owner: str
    ) -> tuple[str, bool]:
        rid = data["id"]
        payload = [encode(o) for o in (data, history, body)]
        cost = sum(len(x.encode()) for x in payload)
        with self._transaction() as db:
            found = self._existing(db, key, digest)
            if found:
                return found, False
            self._prune(db, 1, cost + sum(len(f.encode()) for f in frames))
            db.execute(
                "INSERT INTO di_jobs VALUES(?,?,?,?,?,?,?,?,?,1,NULL,NULL,0,?,?,0)",
                (
                    rid,
                    hashlib.sha256(key.encode()).digest() if key else None,
                    digest,
                    *payload,
                    int(data["background"]),
                    owner,
                    time.time() + self.lease,
                    b"",
                    cost,
                ),
            )
            self._append(db, rid, 0, frames, 0)
            return rid, True

    def read(self, rid: str, history: bool = False) -> dict:
        with self._transaction(read=True) as db:
            column = "history" if history else "NULL"
            row = db.execute(
                f"SELECT data,error,ended,seq,{column} AS history FROM di_jobs WHERE id=? AND (ended IS NULL OR ended>=?)",
                (rid, time.time() - self.ttl),
            ).fetchone()
            if not row:
                raise unknown()
            head = db.execute("SELECT min(n) FROM di_events WHERE id=?", (rid,)).fetchone()[0]
            return dict(
                data=json.loads(row["data"]),
                error=json.loads(row["error"]) if row["error"] else None,
                history=json.loads(row["history"]) if history else [],
                ended=row["ended"],
                seq=row["seq"],
                head=head,
            )

    def page(self, rid: str, after: int) -> tuple[list[tuple[int, str]], bool]:
        with self._transaction(read=True) as db:
            row = db.execute("SELECT ended,seq FROM di_jobs WHERE id=?", (rid,)).fetchone()
            if not row:
                raise unknown()
            frames = [
                (r[0], r[1]) for r in db.execute("SELECT n,frame FROM di_events WHERE id=? AND n>? ORDER BY n LIMIT 64", (rid, after))
            ]
            return frames, row["ended"] is not None and after + len(frames) + 1 >= row["seq"]

    def save(
        self, rid: str, owner: str, seq: int, frames: list[str], chain: bytes, data: dict, history: list | None, error: list | None
    ) -> bool:
        with self._transaction() as db:
            row = db.execute(
                "SELECT journal FROM di_jobs WHERE id=? AND owner=? AND seq=? AND ended IS NULL AND expires>=?",
                (rid, owner, seq, time.time()),
            ).fetchone()
            if not row:
                return False
            db.execute("UPDATE di_jobs SET data=?,chain=?,expires=? WHERE id=?", (encode(data), chain, time.time() + self.lease, rid))
            self._append(db, rid, seq, frames, row["journal"])
            if history is not None:
                contents = encode(history)
                size = len(encode(data).encode()) + len(contents.encode())
                db.execute(
                    """UPDATE di_jobs SET history=?,bytes=?,error=?,ended=?,body=NULL,owner=NULL
                              WHERE id=?""",
                    (contents, size, encode(error) if error else None, time.time(), rid),
                )
            return True

    def _end(self, db: sqlite3.Connection, rid: str, code: str | None) -> None:
        row = db.execute("SELECT data,seq,journal FROM di_jobs WHERE id=? AND ended IS NULL", (rid,)).fetchone()
        if not row:
            return
        data = json.loads(row["data"])
        data["status"] = "failed" if code else "cancelled"
        error = None
        if code:
            error = [503, "Generation could not be safely resumed", code]
            data["error"] = {"code": code, "message": error[1]}
        frame = event("response." + data["status"], sequence_number=row["seq"], response=data)
        db.execute(
            """UPDATE di_jobs SET data=?,ended=?,owner=NULL,body=NULL,error=?,
            bytes=length(CAST(history AS BLOB))+? WHERE id=?""",
            (encode(data), time.time(), encode(error) if error else None, len(encode(data).encode()), rid),
        )
        self._append(db, rid, row["seq"], [frame], row["journal"])

    def stop(self, rid: str, delete: bool = False, owner: str | None = None) -> None:
        with self._transaction() as db:
            row = db.execute("SELECT owner,expires FROM di_jobs WHERE id=?", (rid,)).fetchone()
            if not row:
                raise unknown()
            if owner is not None and (owner != row["owner"] or row["expires"] < time.time()):
                return
            if delete:
                db.execute("DELETE FROM di_jobs WHERE id=?", (rid,))
            else:
                self._end(db, rid, "replay_mismatch" if owner else None)

    def release(self, rid: str, owner: str) -> None:
        with self._transaction() as db:
            db.execute("UPDATE di_jobs SET expires=0 WHERE id=? AND owner=?", (rid, owner))

    def tick(self, active: dict[str, str], ready: bool) -> tuple[list[str], list[dict]]:
        lost = []
        claimed = []
        with self._transaction() as db:
            now = time.time()
            for rid, owner in active.items():
                if not db.execute(
                    "UPDATE di_jobs SET expires=? WHERE id=? AND owner=? AND expires>=?", (now + self.lease, rid, owner, now)
                ).rowcount:
                    lost.append(rid)
            self._prune(db)
            interrupted = db.execute(
                "SELECT id FROM di_jobs WHERE ended IS NULL AND expires<? AND (bg=0 OR attempts>=3)", (now,)
            ).fetchall()
            for row in interrupted:
                self._end(db, row["id"], "interrupted")
            if ready:
                expired = db.execute(
                    """SELECT id,data,history,body,seq,chain,attempts,bg FROM di_jobs
                                      WHERE ended IS NULL AND expires<? ORDER BY expires LIMIT 4""",
                    (now,),
                ).fetchall()
                for row in expired:
                    rid = row["id"]
                    owner = uuid4().hex
                    db.execute("UPDATE di_jobs SET owner=?,expires=?,attempts=attempts+1 WHERE id=?", (owner, now + self.lease, rid))
                    claimed.append(
                        dict(
                            owner=owner,
                            data=json.loads(row["data"]),
                            history=json.loads(row["history"]),
                            body=json.loads(row["body"]),
                            seq=row["seq"],
                            chain=row["chain"],
                        )
                    )
        return lost, claimed
