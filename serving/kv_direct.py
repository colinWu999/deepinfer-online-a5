# SPDX-License-Identifier: Apache-2.0
"""Private two-rank KV transport on device tensors owned by the engine process.

The HCCL implementation uses a standalone HcclComm. It cannot attach to the
model's EP communicator or change the global torch.distributed process group.
CPU tests use a standalone ProcessGroupGloo with the same ordering protocol.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import hmac
import logging
import queue
import struct
import threading
import time
from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from .kv import KVStore, Prefix, VerifiedRows, _DeviceRef, _host, _physical_keys
from .kv_fabric import LIMIT, MODES

LOG = logging.getLogger(__name__)
_HEADER = struct.Struct("!QQ32s")
_ROOT_BYTES = 4108  # HcclRootInfo in hccl/hccl_types.h
_HCCL_UINT8 = 7
# Keep buffers alive until process exit if even HcclCommDestroy fails. There
# is at most one failed operation per lane and no automatic lane restart.
_QUARANTINED: list[Any] = []


def _remaining(end: float) -> float:
    left = end - time.monotonic()
    if left <= 0:
        raise TimeoutError("private KV exchange exceeded its budget")
    return left


def _record(device: Any) -> Any:
    if device.type == "cpu":
        return None
    import torch

    event = torch.npu.Event()
    event.record(torch.npu.current_stream(device))
    return event


@dataclass(frozen=True, slots=True)
class Snapshot:
    blocks: Any
    state: Any
    manifest: bytes
    ready: Any

    def payload_size(self, mask: bytes) -> int:
        return sum(mask[:-1]) * self.blocks.shape[1] + mask[-1] * self.state.numel()

    def gather(self, mask: bytes) -> list[Any]:
        """One tensor view per contiguous run. The state is an independent row."""
        parts = []
        begin = None
        for i, flag in enumerate(mask[:-1] + b"\0"):
            if flag and begin is None:
                begin = i
            elif not flag and begin is not None:
                parts.append(self.blocks[begin:i].reshape(-1))
                begin = None
        if mask[-1]:
            parts.append(self.state)
        return parts

    def fallback(self, mask: bytes) -> bytes:
        """Only explicit TCP fallback may copy the requested payload to host."""
        import torch

        if self.ready is None:
            return _host(torch.cat(self.gather(mask)))
        device = self.blocks.device
        torch.npu.set_device(device)
        stream = torch.npu.Stream(device=device)
        with torch.npu.stream(stream):
            stream.wait_event(self.ready)
            self.blocks.record_stream(stream)
            self.state.record_stream(stream)
            return _host(torch.cat(self.gather(mask)))


def freeze(store: KVStore, prefix: Prefix, blocks: Any, state: Any, owned: bool) -> Snapshot:
    """On the P engine stream, snapshot and issue fresh IDs for changed bytes."""
    import torch

    with torch.inference_mode():
        if not owned:
            blocks, state = blocks.detach().clone(), state.detach().clone()
        blocks, state = blocks.contiguous(), state.contiguous()
        manifest = store._save_device(prefix, blocks, state, direct=True)
        return Snapshot(blocks, state, manifest, _record(blocks.device))


def local_device_rows(store: KVStore, prefix: Prefix, identifiers: list[bytes]) -> list[_DeviceRef | None]:
    """Pin only exact direct-transport IDs. Host SHA-256 keys are independent."""
    keys = _physical_keys(prefix, identifiers)
    with store._lock:
        return [_DeviceRef(store, k, item) if (item := store._device.get(k)) is not None else None for k in keys]


@dataclass(slots=True)
class Receipt:
    checksum: bytes
    packet: Any
    ready: Any

    def unpack(self, local: list[Any], sizes: list[int]) -> list[Any]:
        if self.ready is not None:
            import torch

            # This is the network callback, not the native communication
            # thread. Bind its device before creating any tensor views.
            torch.npu.set_device(self.packet.device)
        offset = _HEADER.size
        rows = []
        for hit, width in zip(local, sizes, strict=True):
            if hit is not None:
                rows.append(hit)
            else:
                rows.append(self.packet[offset : offset + width])
                offset += width
        if offset != self.packet.numel():
            raise ValueError("KV device packet has unexpected trailing data")
        return rows


class DeviceRows(VerifiedRows):
    """Keep the packed receive storage and its admission reservation until consumption."""

    def __init__(self, rows: list[Any], state: Any, prefix: Prefix, ids: list[bytes], receipt: Receipt, release: Any) -> None:
        super().__init__(rows, state, prefix, ids)
        self.receipt = receipt
        self._release = release

    def wait(self) -> None:
        if self.receipt.ready is not None:
            import torch

            stream = torch.npu.current_stream(self.receipt.packet.device)
            stream.wait_event(self.receipt.ready)
            # Engine copies and stack operations may outlive the Python result.
            self.receipt.packet.record_stream(stream)

    def __del__(self) -> None:
        if release := getattr(self, "_release", None):
            release()


def _checksum(packet: Any) -> bytes:
    """Detect payload corruption; only compact per-stripe reductions reach CPU.

    Session authentication and immutable IDs are separate from this transport
    checksum. HCCL itself must be on a trusted, isolated network.
    """
    import torch

    stripe = 2048
    weights = torch.arange(1, stripe + 1, device=packet.device, dtype=torch.int32)
    pieces = []
    for segment in packet.split(4 << 20):
        if segment.numel() % stripe:
            segment = torch.nn.functional.pad(segment, (0, stripe - segment.numel() % stripe))
        words = segment.view(-1, stripe).to(torch.int32)
        # Both integer reductions are exact, even 255 * 2048 * 2049 / 2 fits int32.
        pieces.append(words.sum(dim=1, dtype=torch.int32))
        pieces.append((words * weights).sum(dim=1, dtype=torch.int32))
    return hashlib.sha256(torch.cat(pieces).cpu().numpy().tobytes()).digest()


class _HCCL:
    """CANN's standalone communicator, independent of torch_npu global groups."""

    def __init__(self, store: Any, rank: int, session: bytes) -> None:
        from .hccl_check import check_hccl_abi

        self.lib = ctypes.CDLL(check_hccl_abi()["library"])
        self.comm = ctypes.c_void_p()
        self.rank = rank
        ptr, u32 = ctypes.c_void_p, ctypes.c_uint32
        xfer = [ptr, ctypes.c_uint64, ctypes.c_int, u32, ptr, ptr]
        for name, types in (
            ("HcclGetRootInfo", [ptr]),
            ("HcclCommInitRootInfo", [u32, ptr, u32, ctypes.POINTER(ptr)]),
            ("HcclSend", xfer),
            ("HcclRecv", xfer),
            ("HcclCommDestroy", [ptr]),
        ):
            fn = getattr(self.lib, name)
            fn.argtypes = types
            fn.restype = ctypes.c_int
        root = ctypes.create_string_buffer(_ROOT_BYTES)
        if rank == 0:
            self._call("HcclGetRootInfo", root)
            store.set("root", root.raw + hmac.digest(session, root.raw, "sha256"))
        else:
            message = store.get("root")
            if len(message) != _ROOT_BYTES + 32 or not hmac.compare_digest(message[-32:], hmac.digest(session, message[:-32], "sha256")):
                raise ValueError("Invalid HCCL root information")
            root.raw = message[:-32]
        self._call("HcclCommInitRootInfo", 2, root, rank, ctypes.byref(self.comm))
        if not self.comm.value:
            raise RuntimeError("HCCL returned an empty communicator")

    def _call(self, name: str, *args: Any) -> None:
        code = getattr(self.lib, name)(*args)
        if code:
            raise RuntimeError(f"{name} returned HCCL error {code}")

    def transfer(self, packet: Any, stream: Any) -> None:
        if str(packet.dtype) != "torch.uint8" or packet.device.type != "npu" or not packet.is_contiguous():
            raise ValueError("HCCL requires a contiguous uint8 NPU packet")
        name = "HcclSend" if self.rank == 0 else "HcclRecv"
        self._call(name, packet.data_ptr(), packet.numel(), _HCCL_UINT8, 1 - self.rank, self.comm, stream.npu_stream)

    def close(self) -> None:
        if self.comm.value:
            self._call("HcclCommDestroy", self.comm)
            self.comm = ctypes.c_void_p()


class DirectLane:
    """One ordered worker and at most one native operation per P/D pair.

    If a driver call outlives its deadline, its worker retains all owners and
    the lane is permanently quarantined. No second request can reuse the group.
    """

    def __init__(self, transport: str, rank: int, host: str, port: int, timeout: float) -> None:
        if transport not in ("gloo", "hccl") or not port or not 1 <= port <= 65535:
            raise ValueError("Direct KV needs Gloo or HCCL and a dedicated rendezvous port")
        self.mode = MODES[transport]
        self.backend, self.rank, self.host, self.port, self.timeout = transport, rank, host, port, timeout
        self._lock = threading.Lock()
        self._lane = threading.Lock()
        self._jobs: queue.Queue[Any] = queue.Queue(maxsize=1)
        self._thread: threading.Thread | None = None
        self._disabled = False
        self._stats = Counter(direct_busy=0, direct_failures=0, direct_oversize=0, direct_mismatch=0, direct_ready=0)
        self._seq = 0
        self._inflight = None
        self.group = self.stream = self.store = None

    def supports(self, blocks: Any, state: Any) -> bool:
        target = "npu" if self.backend == "hccl" else "cpu"
        return not self._disabled and getattr(blocks.device, "type", None) == target and blocks.device == state.device

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {**self._stats, "direct_disabled": int(self._disabled)}

    def claim(self, size: int, offer: int | None = None) -> int:
        with self._lock:
            if self._disabled or not size:
                return 0
            if size > LIMIT:
                self._stats["direct_oversize"] += 1
            elif offer is not None and self.mode != offer:
                self._stats["direct_mismatch"] += 1
            elif not self._lane.acquire(blocking=False):
                self._stats["direct_busy"] += 1
            else:
                return self.mode
            return 0

    def release(self) -> None:
        self._lane.release()

    def _connect(self, tag: bytes, deadline: float) -> None:
        import torch.distributed as dist

        timeout = timedelta(seconds=_remaining(deadline))
        rendezvous = dist.TCPStore(self.host, self.port, 2, self.rank == 0, timeout, use_libuv=False)
        # Never put the HMAC key itself in a TCPStore key or value.
        self.store = dist.PrefixStore(hashlib.sha256(tag).hexdigest(), rendezvous)
        if self.backend == "hccl":
            self.group = _HCCL(self.store, self.rank, tag)
        else:
            self.group = dist.ProcessGroupGloo(self.store, self.rank, 2, timeout)

    def _transfer(self, device: Any, tag: bytes, size: int, source: Snapshot | None, mask: bytes, deadline: float) -> Receipt:
        import torch

        if self.group is None:
            self._connect(tag, deadline)
        header = _HEADER.pack(self._seq, size, hmac.digest(tag, b"packet", "sha256"))
        if source is not None:
            if source.ready is not None:
                self.stream.wait_event(source.ready)
                source.blocks.record_stream(self.stream)
                source.state.record_stream(self.stream)
            intro = torch.frombuffer(bytearray(header), dtype=torch.uint8).to(device)
            packet = torch.cat([intro, *source.gather(mask)])
        else:
            packet = torch.empty(_HEADER.size + size, dtype=torch.uint8, device=device)
        if packet.numel() != _HEADER.size + size:
            raise ValueError("Invalid KV pack length")
        if self.backend == "hccl":
            # Raw ACL/HCCL operations must follow the final queued packing op.
            self.stream.synchronize()
            # The C API only has a raw address. On a post-launch sync error,
            # retain its owner until the communicator is destroyed.
            self._inflight = packet
            try:
                self.group.transfer(packet, self.stream)
            finally:
                self.stream.synchronize()
            self._inflight = None
        else:
            work = self.group.send([packet], 1, 0) if self.rank == 0 else self.group.recv([packet], 0, 0)
            if not work.wait(timedelta(seconds=_remaining(deadline))):
                raise TimeoutError("KV Gloo exchange timed out")
        if source is None and not hmac.compare_digest(packet[: _HEADER.size].cpu().numpy().tobytes(), header):
            raise ValueError("Wrong direct KV packet sequence, size or session")
        checksum = _checksum(packet)
        done = _record(packet.device)
        self._seq += 1
        with self._lock:
            self._stats["direct_ready"] = int(not self._disabled)
        return Receipt(checksum, packet if source is None else None, done)

    def _worker(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                break
            future, device, args = job
            receipt = None
            try:
                import torch

                with contextlib.ExitStack() as stack:
                    stack.enter_context(torch.inference_mode())
                    if self.backend == "hccl":
                        torch.npu.set_device(device)
                        if self.stream is None:
                            self.stream = torch.npu.Stream(device=device)
                        stack.enter_context(torch.npu.stream(self.stream))
                    receipt = self._transfer(device, *args)
                # Publish only after the stream context has exited cleanly.
                future.set_result(receipt)
            except Exception as exc:
                future.set_exception(exc.with_traceback(None))
            finally:
                del future, args, job, receipt
        if self.group is not None:
            try:
                if self.backend == "hccl":
                    self.group.close()
                elif hasattr(self.group, "shutdown"):
                    self.group.shutdown()
            except Exception:
                LOG.warning("Private KV group cleanup failed")
                if self._inflight is not None:
                    _QUARANTINED.append((self.group, self.stream, self._inflight))
        self._inflight = None
        self.group = self.store = self.stream = None

    def exchange(self, device: Any, tag: bytes, size: int, source: Snapshot | None, mask: bytes, deadline: float) -> Receipt:
        end = time.monotonic() + 0.65 * _remaining(deadline)
        with self._lock:
            if self._disabled:
                raise RuntimeError("Private KV lane closed")
            if self._thread is None:
                self._thread = threading.Thread(target=self._worker, name="kv-direct", daemon=True)
                self._thread.start()
            result: Future[Receipt] = Future()
            self._jobs.put_nowait((result, device, (tag, size, source, mask, end)))
        return result.result(timeout=_remaining(end))

    def disable(self) -> None:
        with self._lock:
            if not self._disabled:
                self._stats["direct_failures"] += 1
        self.close(wait=False)

    def close(self, wait: bool = True) -> None:
        with self._lock:
            if not self._disabled:
                self._disabled = True
                self._stats["direct_ready"] = 0
                if self._thread is not None:
                    self._jobs.put(None)
        if wait and self._thread is not None:
            self._thread.join(timeout=min(self.timeout, 3.0))
            if self._thread.is_alive():
                LOG.warning("Quarantined private group still waiting for its native driver call")
