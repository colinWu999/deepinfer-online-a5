"""One-use, authenticated P→D block transfer on an isolated TCP network.

The control plane carries a short signed ticket, not tensor data. Neither peer
unpickles data or accepts network-provided object types. HMAC authenticates
peers and data but does NOT encrypt them. Use a private encrypted network for
sensitive prompts, including the control plane.
"""

from __future__ import annotations

import contextlib
import hmac
import logging
import math
import secrets
import socket
import threading
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .kv import DecodeRow, DecodeRows, KVStore, Prefix, VerifiedRows, _DeviceRef, _hash, _host, _is_tensor, dimensions
from .kv_direct import DeviceRows, DirectLane, Receipt, Snapshot, freeze, local_device_rows
from .kv_fabric import MODES, PairFabric

# Control metadata has no variable-length fields on the wire.
_NONCE = 32
_MAC = 32
_ID = 16
_MAX_ROWS = 65536
_PROTOCOL = b"DI-KV-01"
LOG = logging.getLogger(__name__)


def _remaining(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("KV transfer deadline exceeded")
    return left


def _recv(sock: socket.socket, size: int, deadline: float) -> bytes:
    parts = bytearray(size)
    rest = memoryview(parts)
    while rest:
        sock.settimeout(_remaining(deadline))
        read = sock.recv_into(rest)
        if not read:
            raise ConnectionError("peer closed KV channel before completion")
        rest = rest[read:]
    return bytes(parts)


def _send(sock: socket.socket, payload: bytes, deadline: float) -> None:
    sock.settimeout(_remaining(deadline))
    sock.sendall(payload)


def _check(supplied: bytes, expected: bytes) -> None:
    if not hmac.compare_digest(supplied, expected):
        raise ValueError("KV integrity or compatibility check failed")


def _ticket_data(key: bytes, root: bytes, width: int, state: int) -> bytes:
    return key + root + width.to_bytes(8, "big") + state.to_bytes(8, "big")


class _Peer:
    def __init__(self, store: KVStore, secret: str | bytes, timeout: float) -> None:
        self.store = store
        self._secret = secret.encode() if isinstance(secret, str) else secret
        if len(self._secret) < 16:
            raise ValueError("use a random KV secret of at least 16 bytes")
        if timeout <= 0 or not math.isfinite(timeout):
            raise ValueError("KV timeout must be finite and positive")
        self.timeout = timeout
        self._lock = threading.Lock()
        self._stats: Counter[str] = Counter(
            transfers=0,
            transfer_errors=0,
            rejected=0,
            skipped_bytes=0,
            fabric_bytes=0,
            tcp_bytes=0,
            fabric_failures=0,
            direct_bytes=0,
            direct_fallback_bytes=0,
            direct_host_stages=0,
            direct_disabled=0,
            direct_failures=0,
            direct_ready=0,
        )
        self._direct: DirectLane | None = None

    def _mac(self, label: bytes, payload: bytes) -> bytes:
        return hmac.digest(self._secret, _PROTOCOL + label + payload, "sha256")

    def sign_header(self, header: bytes) -> str:
        return self._mac(b"header", header).hex()

    def verify_header(self, header: bytes, signature: str) -> None:
        _check(bytes.fromhex(signature), self._mac(b"header", header))

    def stats(self) -> dict[str, int]:
        with self._lock:
            merged = {**self._stats, **self._fabric.stats()}
            if self._direct:
                merged.update(self._direct.stats())
                merged["fabric_failures"] += merged["direct_failures"]
                merged["fabric_ready"] = merged["direct_ready"]
                merged["fabric_disabled"] = merged["direct_disabled"]
            return merged

    def _signal(self, sock: socket.socket, label: bytes, session: bytes, value: int, deadline: float) -> None:
        flag = bytes([value])
        _send(sock, flag + self._mac(label, session + flag), deadline)

    def _status(self, sock: socket.socket, label: bytes, session: bytes, deadline: float) -> int:
        packet = _recv(sock, 1 + _MAC, deadline)
        _check(packet[1:], self._mac(label, session + packet[:1]))
        return packet[0]

    def _downgrade(self) -> None:
        LOG.warning("KV private process group disabled for this rank; using authenticated TCP")
        with self._lock:
            self._stats["fabric_failures"] += 1
        self._fabric.close()


@dataclass(frozen=True, slots=True)
class _Stage:
    deadline: float
    prefix: Prefix
    payloads: tuple[bytes, ...]
    size: int
    device: Snapshot | None = None


class KVServer(_Peer):
    """One server per P rank. Capacity includes requests being served."""

    def __init__(
        self,
        store: KVStore,
        bind: tuple[str, int],
        secret: str | bytes,
        *,
        timeout: float = 10.0,
        max_staged_bytes: int = 2 << 30,
        ttl: float = 60.0,
        max_staged: int = 256,
        workers: int = 8,
        transport: str = "tcp",
        fabric_port: int | None = None,
        fabric_device: str | None = None,
        zero_bounce: bool = False,
    ) -> None:
        super().__init__(store, secret, timeout)
        master = bind[0] if bind[0] not in ("", "0.0.0.0", "::") else "127.0.0.1"
        self._fabric = PairFabric("tcp" if zero_bounce else transport, 0, master, fabric_port, timeout, fabric_device)
        if zero_bounce:
            self._direct = DirectLane(transport, 0, master, fabric_port, timeout)
        if min(max_staged, max_staged_bytes, workers) <= 0 or not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("invalid KV staging capacity or TTL")
        self.address = bind
        self._ttl = ttl
        self._capacity = max_staged_bytes
        self._max_staged = max_staged
        self._stats.update(staged_count=0, staged_bytes=0, expired=0, sent_bytes=0)
        self._staged: dict[bytes, _Stage] = {}
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="kv-tx")
        self._slots = threading.BoundedSemaphore(workers)
        # One exceptional device-to-host bounce per rank. A blocked driver
        # must neither accumulate snapshots nor prevent the socket pool exiting.
        self._bounce = threading.BoundedSemaphore(1)
        self._closed = threading.Event()
        self._listener: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._connections: set[socket.socket] = set()

    def start(self) -> KVServer:
        if self._closed.is_set() or self._listener is not None:
            raise RuntimeError("KV server already started or closed")
        self._listener = socket.create_server(self.address)
        self.address = self._listener.getsockname()[:2]
        self._listener.settimeout(0.25)
        self._thread = threading.Thread(target=self._serve, name="kv-accept", daemon=True)
        self._thread.start()
        return self

    def _release(self, size: int) -> None:
        self._stats["staged_bytes"] -= size
        self._stats["staged_count"] -= 1

    def _expire(self) -> None:
        now = time.monotonic()
        for key in [k for k, value in self._staged.items() if value.deadline <= now]:
            self._release(self._staged.pop(key).size)
            self._stats["expired"] += 1

    def _check_capacity(self, size: int) -> None:
        self._expire()
        if self._closed.is_set() or self._listener is None:
            raise RuntimeError("KV server unavailable")
        if size <= 0:
            raise ValueError("KV snapshot size must be positive")
        if self._stats["staged_bytes"] + size > self._capacity or self._stats["staged_count"] >= self._max_staged:
            self._stats["rejected"] += 1
            raise BufferError("KV staging capacity exceeded")

    def check_capacity(self, size: int) -> None:
        """Preflight before creating device snapshots. Stage reserves atomically."""
        with self._lock:
            self._check_capacity(size)

    def stage(
        self,
        token_ids: Any,
        blocks: Any,
        state: Any,
        image_digest: str | bytes = "",
        *,
        reused_tokens: int = 0,
        take_ownership: bool = False,
    ) -> dict[str, Any]:
        """Only independent engine snapshots may opt in to transferring ownership."""
        prefix = self.store.prefix(token_ids, image_digest)
        if len(prefix.keys) > _MAX_ROWS:
            raise ValueError("too many KV rows")
        width, state_size = dimensions(prefix, blocks, state)
        size = len(prefix.keys) * width + state_size
        with self._lock:
            self._check_capacity(size)
            self._stats.update(staged_bytes=size, staged_count=1)
        try:
            self.store.check_layout(width, state_size)
            device = None
            tensors = _is_tensor(blocks) and _is_tensor(state)
            if self._direct and tensors and self._direct.supports(blocks, state):
                try:
                    device = freeze(self.store, prefix, blocks, state, take_ownership)
                except (RuntimeError, NotImplementedError) as exc:
                    LOG.warning("Device snapshot unavailable (%s), disabling direct KV", type(exc).__name__)
                    self._direct.disable()
            payloads = ()
            if device is None:
                if self._direct:
                    with self._lock:
                        self._stats["direct_host_stages"] += 1
                rows, tail_state = self.store.export_host(prefix, blocks, reused_tokens), _host(state)
                if self.store._device.budget and tensors:
                    self.store.save(token_ids, blocks, state, image_digest)
                    self.store.publish_shared(prefix, rows, tail_state)
                else:
                    self.store.commit_host(prefix, rows, tail_state)
                payloads = (*rows, tail_state)
            key = secrets.token_bytes(_ID)
            body = _ticket_data(key, prefix.keys[-1], width, state_size)
            label = b"device-ticket" if device else b"ticket"
            ticket = {"id": key.hex(), "width": width, "state": state_size, "mac": self._mac(label, body).hex()}
            if device:
                ticket["direct"] = True
            with self._lock:
                if self._closed.is_set():
                    raise RuntimeError("KV server closed during staging")
                self._staged[key] = _Stage(time.monotonic() + self._ttl, prefix, payloads, size, device)
            return ticket
        except BaseException:
            with self._lock:
                self._release(size)
            raise

    def discard(self, ticket: dict[str, Any]) -> bool:
        """Release a cancelled request before D claims it; idempotent."""
        key = bytes.fromhex(ticket["id"])
        with self._lock:
            stage = self._staged.pop(key, None)
            if stage is not None:
                self._release(stage.size)
                return True
            return False

    def _serve(self) -> None:
        if self._listener is None:
            return
        while not self._closed.is_set():
            with self._lock:
                self._expire()
            # Wait in the bounded listen backlog when all workers are busy.
            # In particular the previous worker may still be closing the
            # socket after the client has already received its final frame.
            if not self._slots.acquire(timeout=0.25):
                continue
            try:
                conn, _ = self._listener.accept()
            except TimeoutError:
                self._slots.release()
                continue
            except OSError:
                self._slots.release()
                if self._closed.is_set():
                    return
                raise
            with self._lock:
                self._connections.add(conn)
            self._pool.submit(self._send_stage, conn)

    def _send_fabric(self, conn: socket.socket, session: bytes, offer: int, payloads: list[bytes], size: int, deadline: float) -> bool:
        mode = self._fabric.claim(size, offer)
        if not mode:
            self._signal(conn, b"mode", session, 0, deadline)
            return False
        ok = False
        try:
            self._signal(conn, b"mode", session, mode, deadline)
            sent = False
            try:
                self._fabric.exchange(self._mac(b"fabric", session), size, payloads, deadline)
                sent = True
            except Exception as exc:
                LOG.warning("P KV helper failed (%s)", type(exc).__name__)
            received = self._status(conn, b"rx", session, deadline)
            self._signal(conn, b"tx", session, int(sent and received == 1), deadline)
            ok = sent and received == 1
            return ok
        finally:
            if not ok:
                self._downgrade()
            self._fabric.release()

    def _fallback(self, source: Snapshot, mask: bytes, deadline: float) -> bytes:
        """Keep the owner on a bounded daemon if a device copy will not return."""
        result: Future[bytes] = Future()

        def copy() -> None:
            try:
                result.set_result(source.fallback(mask))
            except Exception as exc:
                result.set_exception(exc.with_traceback(None))
            finally:
                self._bounce.release()

        while not self._closed.is_set():
            if self._bounce.acquire(timeout=min(0.1, _remaining(deadline))):
                break
        else:
            raise RuntimeError("KV server closed before device fallback")
        try:
            threading.Thread(target=copy, name="kv-direct-fallback", daemon=True).start()
        except BaseException:
            self._bounce.release()
            raise
        while not self._closed.is_set():
            try:
                return result.result(timeout=min(0.1, _remaining(deadline)))
            except TimeoutError:
                if result.done():
                    return result.result()
                _remaining(deadline)
        raise RuntimeError("KV server closed during device fallback")

    def _send_direct(
        self, conn: socket.socket, session: bytes, source: Snapshot, offer: int, mask: bytes, deadline: float
    ) -> tuple[int, bool]:
        total = source.payload_size(mask)
        lane = self._direct
        mode = offer and lane.claim(total, offer)
        if mode:
            success = False
            try:
                self._signal(conn, b"mode", session, mode, deadline)
                tag = self._mac(b"device-packet", session)
                proof = None
                try:
                    sent = lane.exchange(source.blocks.device, tag, total, source, mask, deadline)
                    proof = self._mac(b"device-data", session + sent.checksum)
                except Exception as exc:
                    LOG.warning("P private device transfer failed (%s), retrying TCP", type(exc).__name__)
                _send(conn, proof or bytes(_MAC), deadline)
                received = self._status(conn, b"device-rx", session, deadline)
                success = proof is not None and received == 1
                self._signal(conn, b"device-tx", session, int(success), deadline)
                if success:
                    return total, True
            finally:
                if not success:
                    lane.disable()
                lane.release()
        elif offer:
            self._signal(conn, b"mode", session, 0, deadline)
        if total:
            data = self._fallback(source, mask, deadline)
            if len(data) != total:
                raise ValueError("Inconsistent direct fallback packet")
            _send(conn, self._mac(b"device-fallback", session + _hash(data)), deadline)
            _send(conn, data, deadline)
        return total, False

    def _send_rows(self, conn: socket.socket, session: bytes, stage: _Stage, deadline: float) -> tuple[int, bool]:
        # Compute the digests off the engine thread. Even when padding or
        # numeric results differ between replicas, D never mixes payloads.
        manifest = stage.device.manifest if stage.device else self.store.manifest(stage.prefix, stage.payloads)
        _send(conn, manifest + self._mac(b"manifest", session + manifest), deadline)
        mask = _recv(conn, 2 + len(stage.prefix.keys) + _MAC, deadline)
        _check(mask[-_MAC:], self._mac(b"need", session + mask[:-_MAC]))
        offer, needed = mask[0], mask[1:-_MAC]
        if max(needed) > 1 or offer not in MODES.values():
            raise ValueError("invalid KV block mask")
        if stage.device:
            return self._send_direct(conn, session, stage.device, offer, needed, deadline)
        payloads = [row for row, need in zip(stage.payloads, needed, strict=True) if need]
        sent = sum(map(len, payloads))
        private = bool(offer) and self._send_fabric(conn, session, offer, payloads, sent, deadline)
        if not private:
            for payload in payloads:
                _send(conn, payload, deadline)
        return sent, private

    def _send_stage(self, conn: socket.socket) -> None:
        deadline = time.monotonic() + self.timeout
        stage = None
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            challenge = secrets.token_bytes(_NONCE)
            _send(conn, _PROTOCOL + challenge, deadline)
            proof = _recv(conn, _ID + _NONCE + _MAC, deadline)
            key = proof[:_ID]
            session = challenge + proof[:-_MAC]
            _check(proof[-_MAC:], self._mac(b"client", session))
            with self._lock:
                self._expire()
                stage = self._staged.pop(key, None)
            if stage is None:
                raise ValueError("expired or consumed KV ticket")
            sent, private = self._send_rows(conn, session, stage, deadline)
            # Return capacity and commit counters before publishing completion.
            # D may immediately submit another request upon seeing this frame.
            size, direct = stage.size, stage.device is not None
            stage = None
            with self._lock:
                self._release(size)
                self._stats.update(transfers=1, sent_bytes=sent, skipped_bytes=size - sent)
                self._stats["fabric_bytes" if private else "tcp_bytes"] += sent
                if direct:
                    self._stats["direct_bytes" if private else "direct_fallback_bytes"] += sent
            _send(conn, self._mac(b"done", session), deadline)
        except (OSError, ValueError, RuntimeError):
            with self._lock:
                self._stats["transfer_errors"] += 1
        finally:
            with self._lock:
                self._connections.discard(conn)
                if stage is not None:
                    self._release(stage.size)
            self._slots.release()
            conn.close()

    def close(self) -> None:
        self._closed.set()
        if self._listener is not None:
            self._listener.close()
        if self._thread is not None:
            self._thread.join()
        with self._lock:
            for conn in self._connections:
                with contextlib.suppress(OSError):
                    conn.shutdown(socket.SHUT_RDWR)
                conn.close()
            for stage in self._staged.values():
                self._release(stage.size)
            self._staged.clear()
        self._fabric.close()
        self._pool.shutdown(wait=True)
        if self._direct:
            self._direct.close()


class KVClient(_Peer):
    """Pull only missing rows. A failed or truncated transfer publishes nothing."""

    def __init__(
        self,
        store: KVStore,
        address: tuple[str, int],
        secret: str | bytes,
        *,
        timeout: float = 10.0,
        workers: int = 4,
        max_pending: int = 64,
        max_transfer_bytes: int = 1 << 30,
        max_receiving_bytes: int = 2 << 30,
        transport: str = "tcp",
        fabric_port: int | None = None,
        fabric_device: str | None = None,
        zero_bounce: bool = False,
    ) -> None:
        super().__init__(store, secret, timeout)
        self._fabric = PairFabric("tcp" if zero_bounce else transport, 1, address[0], fabric_port, timeout, fabric_device)
        if zero_bounce:
            self._direct = DirectLane(transport, 1, address[0], fabric_port, timeout)
        if min(max_pending, max_transfer_bytes, max_receiving_bytes, workers) <= 0:
            raise ValueError("invalid KV client capacity")
        self.address = address
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="kv-rx")
        self._slots = threading.BoundedSemaphore(max_pending)
        self._limit = max_transfer_bytes
        self._capacity = max_receiving_bytes
        self._stats.update(
            receiving_bytes=0,
            received_bytes=0,
            missing_blocks=0,
            missing_states=0,
            transfer_microseconds=0,
            wire_host_hit_bytes=0,
            wire_device_hit_bytes=0,
            full_hits=0,
        )
        self._device_hits = False
        self._closed = False
        self._connections: set[socket.socket] = set()

    def enable_device_hits(self) -> None:
        """Native D only. Consume results via client.as_tensors() on the engine thread."""
        self._device_hits = bool(self.store._device.budget)

    def as_tensors(self, rows: list[Any], state: Any) -> tuple[Any, Any]:
        """Wait on the receiving stream and make independent engine-owned copies."""
        if isinstance(rows, DeviceRows):
            rows.wait()
        return self.store.as_tensors(rows, state)

    def _release_receiving(self, size: int) -> None:
        with self._lock:
            self._stats["receiving_bytes"] -= size

    @contextlib.contextmanager
    def _connect(self, deadline: float) -> Iterator[socket.socket]:
        with socket.create_connection(self.address, timeout=_remaining(deadline)) as conn:
            with self._lock:
                if self._closed:
                    raise RuntimeError("KV client closed")
                self._connections.add(conn)
            try:
                yield conn
            finally:
                with self._lock:
                    self._connections.discard(conn)

    def fetch_async(self, ticket: dict[str, Any], token_ids: Any, image_digest: str | bytes = "") -> Future[DecodeRows]:
        if not self._slots.acquire(blocking=False):
            raise BufferError("KV receive queue full")
        try:
            future = self._pool.submit(self.fetch, ticket.copy(), token_ids, image_digest)
        except BaseException:
            self._slots.release()
            raise
        future.add_done_callback(lambda _: self._slots.release())
        return future

    def _pull(
        self,
        conn: socket.socket,
        session: bytes,
        local: list[DecodeRow | None],
        digests: list[bytes],
        widths: list[int],
        total: int,
        needed: bytes,
        deadline: float,
    ) -> list[DecodeRow]:
        def rows(packet: bytearray | None = None) -> list[DecodeRow]:
            result = []
            start = 0
            for row, expected, size in zip(local, digests, widths, strict=True):
                if row is None:
                    if packet is None:
                        row = _recv(conn, size, deadline)
                    else:
                        row = bytes(memoryview(packet)[start : start + size])
                        start += size
                    _check(_hash(row), expected)
                result.append(row)
            return result

        offer = self._fabric.claim(total)
        active = False
        try:
            mask = bytes([offer]) + needed
            _send(conn, mask + self._mac(b"need", session + mask), deadline)
            if offer:
                mode = self._status(conn, b"mode", session, deadline)
                if mode:
                    active = True
                    if mode != offer:
                        raise ValueError("KV transfer mode mismatch")
                    verified = None
                    try:
                        packet = self._fabric.exchange(self._mac(b"fabric", session), total, None, deadline)
                        if packet is not None and len(packet) == total:
                            verified = rows(packet)
                        del packet
                    except Exception as exc:
                        LOG.warning("D KV helper failed (%s)", type(exc).__name__)
                    self._signal(conn, b"rx", session, int(verified is not None), deadline)
                    if self._status(conn, b"tx", session, deadline) == 1 and verified is not None:
                        active = False
                        with self._lock:
                            self._stats["fabric_bytes"] += total
                        return verified
                    del verified
        finally:
            if active:
                self._downgrade()
            if offer:
                self._fabric.release()
        received = rows()
        with self._lock:
            self._stats["tcp_bytes"] += total
        return received

    def _pull_direct(
        self,
        conn: socket.socket,
        session: bytes,
        local: list[DecodeRow | None],
        widths: list[int],
        total: int,
        needed: bytes,
        deadline: float,
    ) -> tuple[list[Any], Receipt | None]:
        lane = self._direct
        offer = lane.claim(total) if lane else 0
        active = False
        try:
            mask = bytes([offer]) + needed
            _send(conn, mask + self._mac(b"need", session + mask), deadline)
            if offer:
                mode = self._status(conn, b"mode", session, deadline)
                if mode:
                    active = True
                    if mode != offer:
                        raise ValueError("Direct KV mode mismatch")
                    receipt = None
                    try:
                        tag = self._mac(b"device-packet", session)
                        receipt = lane.exchange(self.store.device, tag, total, None, needed, deadline)
                    except Exception as exc:
                        LOG.warning("D private device transfer failed (%s), retrying TCP", type(exc).__name__)
                    proof = _recv(conn, _MAC, deadline)
                    ok = receipt is not None and hmac.compare_digest(proof, self._mac(b"device-data", session + receipt.checksum))
                    self._signal(conn, b"device-rx", session, int(ok), deadline)
                    if self._status(conn, b"device-tx", session, deadline) == 1 and ok:
                        active = False
                        return receipt.unpack(local, widths), receipt
                    del receipt
        finally:
            if active:
                lane.disable()
            if offer:
                lane.release()
        if not total:
            return list(local), None
        proof = _recv(conn, _MAC, deadline)
        packet = _recv(conn, total, deadline)
        _check(proof, self._mac(b"device-fallback", session + _hash(packet)))
        offset = 0
        result = []
        for hit, width in zip(local, widths, strict=True):
            if hit is None:
                hit = packet[offset : offset + width]
                offset += width
            result.append(hit)
        return result, None

    def fetch(self, ticket: dict[str, Any], token_ids: Any, image_digest: str | bytes = "") -> DecodeRows:
        start = time.monotonic()
        prefix = self.store.prefix(token_ids, image_digest)
        count = len(prefix.keys)
        key = bytes.fromhex(ticket["id"])
        width, state_size = ticket["width"], ticket["state"]
        if type(width) is not int or type(state_size) is not int or min(width, state_size) <= 0:
            raise ValueError("invalid KV ticket dimensions")
        size = count * width + state_size
        if len(key) != _ID or count > _MAX_ROWS or size > self._limit:
            raise ValueError("invalid KV ticket or transfer size")
        body = _ticket_data(key, prefix.keys[-1], width, state_size)
        direct = ticket.get("direct", False)
        if type(direct) is not bool:
            raise ValueError("Invalid KV transfer encoding")
        _check(bytes.fromhex(ticket["mac"]), self._mac(b"device-ticket" if direct else b"ticket", body))
        self.store.check_layout(width, state_size)
        with self._lock:
            if self._closed:
                raise RuntimeError("KV client closed")
            if self._stats["receiving_bytes"] + size > self._capacity:
                self._stats["rejected"] += 1
                raise BufferError("KV receiving capacity exceeded")
            self._stats["receiving_bytes"] += size
        local: list[DecodeRow | None] = []
        receipt = None
        reserved = True
        try:
            deadline = start + self.timeout
            with self._connect(deadline) as conn:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                hello = _recv(conn, len(_PROTOCOL) + _NONCE, deadline)
                _check(hello[:-_NONCE], _PROTOCOL)
                proof = key + secrets.token_bytes(_NONCE)
                session = hello[-_NONCE:] + proof
                _send(conn, proof + self._mac(b"client", session), deadline)
                table = _recv(conn, (count + 2) * _MAC, deadline)
                _check(table[-_MAC:], self._mac(b"manifest", session + table[:-_MAC]))
                digests = [table[i : i + _MAC] for i in range(0, len(table) - _MAC, _MAC)]
                if direct:
                    local = local_device_rows(self.store, prefix, digests) if self._device_hits else [None] * (count + 1)
                else:
                    local = self.store.local_rows(prefix, digests, device_hits=self._device_hits)
                needed = bytes(row is None for row in local)
                missing = sum(needed[:-1])
                total = width * missing + state_size * needed[-1]
                widths = [width] * count + [state_size]
                if direct:
                    received, receipt = self._pull_direct(conn, session, local, widths, total, needed, deadline)
                else:
                    received = self._pull(conn, session, local, digests, widths, total, needed, deadline)
                _check(_recv(conn, _MAC, deadline), self._mac(b"done", session))
            state = received.pop()
            if not direct:
                self.store.commit_host(prefix, received, state, digests)
            from_device = sum(len(row) for row in local if isinstance(row, _DeviceRef))
            with self._lock:
                if direct:
                    self._stats["direct_bytes" if receipt else "direct_fallback_bytes"] += total
                    self._stats["fabric_bytes" if receipt else "tcp_bytes"] += total
                self._stats.update(
                    transfers=1,
                    missing_blocks=missing,
                    missing_states=needed[-1],
                    received_bytes=total,
                    skipped_bytes=size - total,
                    wire_host_hit_bytes=size - total - from_device,
                    wire_device_hit_bytes=from_device,
                    full_hits=int(not total),
                    transfer_microseconds=int((time.monotonic() - start) * 1e6),
                )
            if receipt is not None:
                rows = DeviceRows(received, state, prefix, digests, receipt, lambda: self._release_receiving(size))
                reserved = False
                return rows, state
            return VerifiedRows(received, state, prefix, digests), state
        except BaseException:
            # Failed futures can retain traceback locals for a long time.
            for row in local:
                if isinstance(row, _DeviceRef):
                    row.release()
            with self._lock:
                self._stats["transfer_errors"] += 1
            raise
        finally:
            if reserved:
                self._release_receiving(size)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for conn in self._connections:
                with contextlib.suppress(OSError):
                    conn.shutdown(socket.SHUT_RDWR)
                conn.close()
        self._fabric.close()
        self._pool.shutdown(wait=True, cancel_futures=True)
        if self._direct:
            self._direct.close()
