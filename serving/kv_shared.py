# SPDX-License-Identifier: Apache-2.0
"""CP1, node-local, process-shared host tier. Use a private directory on tmpfs.

A writer publishes immutable bytes and the matching state in one transaction.
The index lists physical digests, never rank-specific slot numbers. All ranks
in a pool see the same database, but a different engine launch gets a new one.
"""

from __future__ import annotations

import hashlib
import logging
import queue
import sqlite3
import struct
import threading
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from .kv import Prefix

LOG = logging.getLogger(__name__)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS buffers(d BLOB PRIMARY KEY, refs INTEGER NOT NULL, value BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS snapshots(
 k BLOB PRIMARY KEY, width INTEGER, state_bytes INTEGER, manifest BLOB, seal BLOB, touched INTEGER);
CREATE INDEX IF NOT EXISTS age ON snapshots(touched);
CREATE TABLE IF NOT EXISTS usage(id INTEGER PRIMARY KEY, live INTEGER NOT NULL, capacity INTEGER NOT NULL);
"""


def _sha(value: bytes) -> bytes:
    return hashlib.sha256(value).digest()


def _split(data: bytes) -> list[bytes]:
    if len(data) % 32:
        raise ValueError("Truncated shared KV manifest")
    return [data[i : i + 32] for i in range(0, len(data), 32)]


def _seal(key: bytes, width: int, tail: int, manifest: bytes) -> bytes:
    return _sha(key + struct.pack("<QQ", width, tail) + manifest)


def _get(db: sqlite3.Connection, keys: Iterable[bytes]) -> Iterator[tuple[bytes, bytes]]:
    unique = list(dict.fromkeys(keys))
    # Cap SQLite variables as well as the transient Python memory of each query.
    for i in range(0, len(unique), 64):
        part = unique[i : i + 64]
        marks = ",".join("?" for _ in part)
        for digest, value in db.execute(f"SELECT d,value FROM buffers WHERE d IN ({marks})", part):
            if _sha(value) != digest:
                raise ValueError("Invalid shared KV row digest")
            yield digest, value


class SharedKV:
    """One bounded async publisher per rank and a shared, deduplicated payload budget."""

    def __init__(self, path: Path, budget: int, *, pending_bytes: int = 256 << 20) -> None:
        if min(budget, pending_bytes) <= 0:
            raise ValueError("Positive shared KV budgets required")
        self.path = path
        self.budget = budget
        self.limit = min(pending_bytes, budget)
        self._lock = threading.Lock()
        self._stats: Counter[str] = Counter(pending_bytes=0, published=0, failures=0, dropped=0, hits=0, wire_hits=0)
        self._closed = False
        self._work: queue.Queue = queue.Queue(maxsize=32)
        self._warned = False
        self._thread = threading.Thread(target=self._publish, name="kv-host-publisher", daemon=True)
        # During parallel startup other ranks can be switching the journal mode.
        for attempt in range(50):
            try:
                with self._db(write=True) as db:
                    if db.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() != "wal":
                        raise ValueError("Shared KV needs a local WAL-capable filesystem")
                    db.executescript(_SCHEMA)
                    db.execute("INSERT OR IGNORE INTO usage VALUES(1,0,?)", (budget,))
                    if db.execute("SELECT capacity FROM usage").fetchone() != (budget,):
                        raise ValueError("Conflicting node-wide shared KV capacities")
                break
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc) or attempt == 49:
                    raise
                time.sleep(0.02)
        self._thread.start()

    @contextmanager
    def _db(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=4 if write else 0.02, isolation_level=None)
        try:
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA mmap_size=268435456")
            conn.execute("PRAGMA cache_size=-4096")
            if not write:
                conn.execute("PRAGMA query_only=1")
                conn.execute("BEGIN")
            yield conn
        finally:
            conn.close()

    def _error(self, exc: Exception) -> None:
        with self._lock:
            self._stats["failures"] += 1
            first, self._warned = not self._warned, True
        if first:
            LOG.warning("Shared KV unavailable or invalid. Using rank-local data: %s", exc)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"shared_" + k: v for k, v in self._stats.items()}

    def submit(self, prefix: Prefix, rows: tuple[bytes, ...]) -> None:
        if len(prefix.keys) + 1 != len(rows) or not all(type(x) is bytes and x for x in rows):
            raise ValueError("Shared KV expects a complete immutable host snapshot")
        size = sum(map(len, rows))
        with self._lock:
            if self._closed or self._work.full() or self._stats["pending_bytes"] + size > self.limit:
                self._stats["dropped"] += 1
                return
            self._stats["pending_bytes"] += size
            self._work.put_nowait((prefix.state_key, rows, size))

    def _publish(self) -> None:
        while True:
            entry = self._work.get()
            if entry is None:
                self._work.task_done()
                return
            key, rows, size = entry
            try:
                self._store(key, rows)
            except Exception as exc:
                self._error(exc)
            finally:
                del entry, rows
                with self._lock:
                    self._stats["pending_bytes"] -= size
                self._work.task_done()

    def _store(self, key: bytes, rows: tuple[bytes, ...]) -> None:
        digests = [_sha(x) for x in rows]
        values = dict(zip(digests, rows, strict=True))
        manifest = b"".join(digests)
        width, tail = len(rows[0]), len(rows[-1])
        seal = _seal(key, width, tail, manifest)
        with self._db(write=True) as db:
            db.execute("BEGIN IMMEDIATE")
            live = db.execute("SELECT live FROM usage").fetchone()[0]
            prior = db.execute("SELECT manifest,seal FROM snapshots WHERE k=?", (key,)).fetchone()
            if prior and prior == (manifest, seal):
                db.execute("UPDATE snapshots SET touched=? WHERE k=?", (time.time_ns(), key))
                db.execute("COMMIT")
                with self._lock:
                    self._stats.update(published=1, deduplicated=1)
                    self._stats["last_live_bytes"] = live
                return
            for digest, value in values.items():
                if not db.execute("UPDATE buffers SET refs=refs+1 WHERE d=?", (digest,)).rowcount:
                    db.execute("INSERT INTO buffers VALUES(?,1,?)", (digest, value))
                    live += len(value)
            if prior:
                live -= self._remove(db, key, prior[0])
            removed = 0
            # Bound tiny synthetic snapshots and manifests independently.
            count = db.execute("SELECT count(*) FROM snapshots").fetchone()[0]
            while live > self.budget or count - removed >= 4096:
                oldest, ids = db.execute("SELECT k,manifest FROM snapshots ORDER BY touched LIMIT 1").fetchone()
                live -= self._remove(db, oldest, ids)
                removed += 1
            db.execute("INSERT INTO snapshots VALUES(?,?,?,?,?,?)", (key, width, tail, manifest, seal, time.time_ns()))
            db.execute("UPDATE usage SET live=?", (live,))
            db.execute("COMMIT")
        with self._lock:
            self._stats.update(published=1, evictions=removed)
            self._stats["last_live_bytes"] = live

    @staticmethod
    def _remove(db: sqlite3.Connection, key: bytes, manifest: bytes) -> int:
        released = 0
        for digest in set(_split(manifest)):
            refs, size = db.execute("SELECT refs,length(value) FROM buffers WHERE d=?", (digest,)).fetchone()
            if refs == 1:
                released += size
                db.execute("DELETE FROM buffers WHERE d=?", (digest,))
            else:
                db.execute("UPDATE buffers SET refs=refs-1 WHERE d=?", (digest,))
        db.execute("DELETE FROM snapshots WHERE k=?", (key,))
        return released

    def restore(self, keys: tuple[bytes, ...], minimum: int, layout: tuple[int, int] | None) -> tuple[list[bytes], bytes] | None:
        """Read a single complete snapshot, never mix non-identical rank outputs."""
        if len(keys) <= minimum:
            return None
        try:
            with self._db() as db:
                positions = {b"S" + k[1:]: i + 1 for i, k in enumerate(keys) if i >= minimum and k[:1] == b"B"}
                order = list(reversed(positions))
                for start in range(0, len(order), 400):
                    group = order[start : start + 400]
                    marks = ",".join("?" for _ in group)
                    found = db.execute(f"SELECT k FROM snapshots WHERE k IN ({marks})", group).fetchall()
                    if not found:
                        continue
                    key = max((r[0] for r in found), key=positions.get)
                    w, s, manifest, check = db.execute("SELECT width,state_bytes,manifest,seal FROM snapshots WHERE k=?", (key,)).fetchone()
                    if (layout and (w, s) != layout) or check != _seal(key, w, s, manifest):
                        raise ValueError("Shared KV layout or state mismatch")
                    hashes = _split(manifest)
                    if len(hashes) != positions[key] + 1 or w * positions[key] + s > self.limit:
                        raise ValueError("Shared KV dimensions differ")
                    values = dict(_get(db, hashes))
                    rows = [values[d] for d in hashes]
                    state = rows.pop()
                    if len(state) != s or any(len(row) != w for row in rows):
                        raise ValueError("Shared KV width mismatch")
                    with self._lock:
                        self._stats.update(hits=1, hit_rows=len(rows))
                    return rows, state
        except (sqlite3.Error, KeyError, ValueError, TypeError, OverflowError, struct.error) as exc:
            self._error(exc)
        return None

    def missing(self, digests: list[bytes]) -> dict[bytes, bytes]:
        """D-side lookups use only digests from an authenticated Host transfer."""
        if not digests:
            return {}
        try:
            with self._db() as db:
                values = dict(_get(db, digests))
            with self._lock:
                self._stats["wire_hits"] += len(values)
            return values
        except (sqlite3.Error, ValueError) as exc:
            self._error(exc)
            return {}

    def flush(self) -> None:
        self._work.join()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._work.put(None)
        self._thread.join()
