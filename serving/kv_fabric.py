"""Optional two-rank torch.distributed transport in isolated helper processes.

The engine's distributed runtime, world group and streams are never used by the
helper. A single ordered lane serves an authenticated P/D pair. No tensor
objects or pickled runtime objects are accepted from a remote peer.
"""

from __future__ import annotations

import contextlib
import hmac
import multiprocessing as mp
import os
import socket
import struct
import threading
import time
from datetime import timedelta
from typing import Any

MODES = {"tcp": 0, "gloo": 1, "hccl": 2}
# Limit extra per-helper staging and device storage for one contiguous packet.
LIMIT = 256 << 20
_HEADER = struct.Struct("!QQ32s")  # sequence, payload length, session authenticator


def _fill(sock: socket.socket, view: memoryview, deadline: float | None = None) -> None:
    while view:
        if deadline is not None:
            _timeout(sock, deadline)
        count = sock.recv_into(view)
        if not count:
            raise ConnectionError("KV helper closed")
        view = view[count:]


def _read(sock: socket.socket, length: int, deadline: float | None = None) -> bytearray:
    data = bytearray(length)
    _fill(sock, memoryview(data), deadline)
    return data


def _timeout(sock: socket.socket, deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("KV helper deadline expired")
    sock.settimeout(remaining)


def _parent_guard() -> None:
    parent = mp.parent_process()
    if parent is not None:
        parent.join()
        # The host rank died during an uncancellable device operation.
        os._exit(1)


def _run(sock: socket.socket, backend: str, rank: int, host: str, port: int, timeout: float, visible_device: str | None) -> None:
    """Only this child has a dedicated two-rank default process group."""
    threading.Thread(target=_parent_guard, name="kv-watch-parent", daemon=True).start()
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", MASTER_ADDR=host, MASTER_PORT=str(port), LOCAL_RANK="0")
    if backend == "hccl":
        # The engine already restricts visibility per rank. An independent
        # probe may launch many pairs from one parent, so bind in the child.
        if visible_device is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["ASCEND_RT_VISIBLE_DEVICES"] = visible_device
        # Match DeepInfer's PlatformNPU settings without importing its CUDA
        # compatibility patches or loading the model extension here.
        for key, default in (
            ("TASK_QUEUE_ENABLE", "0"),
            ("HCCL_BUFFSIZE", "16"),
            ("HCCL_HOST_SOCKET_PORT_RANGE", "auto"),
            ("HCCL_NPU_SOCKET_PORT_RANGE", "auto"),
        ):
            os.environ.setdefault(key, default)
    import torch
    import torch.distributed as dist

    if backend == "hccl":
        import torch_npu  # noqa: F401

        if torch.npu.device_count() != 1:
            raise RuntimeError("Each KV helper requires exactly one visible Ascend device")
        torch.npu.set_device(0)
        device = "npu:0"
    else:
        device = "cpu"
    duration = timedelta(seconds=timeout)
    try:
        with sock:
            seq = 0
            while True:
                try:
                    header = _read(sock, _HEADER.size)
                except ConnectionError:
                    break
                order, length, tag = _HEADER.unpack(header)
                if order != seq or not 0 < length <= LIMIT:
                    raise ValueError("invalid private KV transfer sequence")
                if not seq:
                    # Prefix the rendezvous keys with a per-session secret
                    # derived tag. TCPStore itself requires a private network.
                    store = dist.TCPStore(host, port, 2, rank == 0, duration, use_libuv=False)
                    group_store = dist.PrefixStore(tag.hex(), store)
                    dist.init_process_group(backend, store=group_store, rank=rank, world_size=2, timeout=duration)
                    if str(dist.get_backend()).lower() != backend:
                        raise RuntimeError("Unexpected KV process group backend")
                if rank == 0:
                    packet = bytearray(_HEADER.size + length)
                    packet[: _HEADER.size] = header
                    _fill(sock, memoryview(packet)[_HEADER.size :])
                    tensor = torch.frombuffer(packet, dtype=torch.uint8).to(device)
                    dist.send(tensor, dst=1)
                    if backend == "hccl":
                        torch.npu.synchronize()
                    del packet, tensor
                    sock.sendall(header)
                else:
                    tensor = torch.empty((_HEADER.size + length,), device=device, dtype=torch.uint8)
                    dist.recv(tensor, src=0)
                    if backend == "hccl":
                        torch.npu.synchronize()
                    packet = tensor.cpu().numpy()
                    if not hmac.compare_digest(header, packet[: _HEADER.size].tobytes()):
                        raise ValueError("KV helper received another request's packet")
                    sock.sendall(memoryview(packet))
                    del tensor, packet
                seq += 1
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class PairFabric:
    """Nonblocking reservation with a permanent circuit breaker on any error."""

    def __init__(self, transport: str, rank: int, host: str, port: int | None, timeout: float, visible_device: str | None = None) -> None:
        if transport not in MODES:
            raise ValueError("unsupported KV transport")
        if transport != "tcp" and (port is None or not 1 <= port <= 65535):
            raise ValueError("a dedicated KV fabric rendezvous port is required")
        self.mode = MODES[transport]
        if visible_device is not None and not visible_device.isdecimal():
            raise ValueError("invalid KV helper device")
        self._args = (transport, rank, host, port, timeout, visible_device)
        self._lane = threading.Lock()
        self._shutdown = threading.Lock()
        self._socket: socket.socket | None = None
        self._process: Any = None
        self._seq = 0
        self._disabled = False
        self._stats_lock = threading.Lock()
        self._stats = {"fabric_busy": 0, "fabric_oversize": 0, "fabric_offline": 0, "fabric_mismatch": 0}

    def stats(self) -> dict[str, int]:
        with self._stats_lock:
            return {
                **self._stats,
                "fabric_ready": int(self._seq > 0 and not self._disabled),
                "fabric_disabled": int(self._disabled and self.mode != 0),
            }

    def claim(self, size: int, offer: int | None = None) -> int:
        if size <= 0 or (not self.mode and not offer):
            return 0
        if offer is not None and self.mode != offer:
            reason = "fabric_mismatch"
        elif self._disabled:
            reason = "fabric_offline"
        elif size > LIMIT:
            reason = "fabric_oversize"
        elif not self._lane.acquire(blocking=False):
            reason = "fabric_busy"
        else:
            return self.mode
        with self._stats_lock:
            self._stats[reason] += 1
        return 0

    def release(self) -> None:
        self._lane.release()

    def _connect(self) -> socket.socket:
        with self._shutdown:
            if self._disabled:
                raise RuntimeError("KV helper is disabled")
            if self._socket is None:
                parent, child = socket.socketpair()
                try:
                    proc = mp.get_context("spawn").Process(name="deepinfer-kv-pair", target=_run, args=(child, *self._args), daemon=True)
                    proc.start()
                    self._process = proc
                    self._socket = parent
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
            return self._socket

    def exchange(self, tag: bytes, size: int, payloads: list[bytes] | None, deadline: float) -> bytearray | None:
        # Preserve time for authenticated fallback over the existing socket.
        limit = time.monotonic() + (deadline - time.monotonic()) * 0.60
        sock = self._connect()
        header = _HEADER.pack(self._seq, size, tag)
        _timeout(sock, limit)
        sock.sendall(header)
        if payloads is not None:
            for row in payloads:
                _timeout(sock, limit)
                sock.sendall(row)
        if not hmac.compare_digest(_read(sock, len(header), limit), header):
            raise ValueError("KV helper order or identity mismatch")
        self._seq += 1
        return None if payloads is not None else _read(sock, size, limit)

    def close(self) -> None:
        with self._shutdown:
            self._disabled = True
            if self._socket is not None:
                with contextlib.suppress(OSError):
                    self._socket.shutdown(socket.SHUT_RDWR)
                self._socket.close()
                self._socket = None
            if self._process is not None:
                self._process.join(timeout=0.15)
                if self._process.is_alive():
                    self._process.kill()
                    self._process.join(timeout=0.5)
                if not self._process.is_alive():
                    self._process.close()
                    self._process = None
