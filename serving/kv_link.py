# SPDX-License-Identifier: Apache-2.0
"""Run a strict, synthetic KV transport preflight between two hosts, before serving."""

from __future__ import annotations

import argparse
import hmac
import json
import math
import os
import secrets
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .config import Config, visible_devices
from .kv import KVStore
from .kv_fabric import MODES
from .kv_probe import check_transport, phases
from .kv_transfer import KVClient, KVServer, _recv, _remaining, _send

_MAX_FRAME = 65536


@dataclass(frozen=True)
class Plan:
    host: str
    dp: int = 1
    transport: str = "hccl"
    kv_port: int = 19700
    kv_fabric_port: int = 19800
    control_port: int = 19900
    timeout: float = 90.0
    rows: int = 784
    hot: int = 760
    width: int = 114048
    state_bytes: int = 9653952
    zero_bounce: bool = False

    def validate(self) -> None:
        if self.transport not in MODES or not 1 <= self.dp <= 64 or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Require a supported transport, DP 1..64 and a positive finite timeout")
        if not self.host or self.host in {"0.0.0.0", "::"}:
            raise ValueError("Use the same reachable address of P on both hosts")
        if self.zero_bounce and self.transport == "tcp":
            raise ValueError("Direct transport requires HCCL or Gloo")
        ports = [self.control_port, *range(self.kv_port, self.kv_port + self.dp)]
        if self.transport != "tcp":
            ports.extend(range(self.kv_fabric_port, self.kv_fabric_port + self.dp))
        if min(ports) < 1 or max(ports) > 65535 or len(ports) != len(set(ports)):
            raise ValueError("KV, fabric and control ports must be valid and disjoint")
        phases(self.rows, self.hot, self.width, self.state_bytes, self.transport)
        if (self.rows * self.width + self.state_bytes) * self.dp > 8 << 30:
            raise ValueError("Reduce DP or payload size to at most 8 GiB in aggregate")

    def devices(self) -> list[str | None]:
        if self.transport != "hccl":
            return [None] * self.dp
        return visible_devices(Config(accelerator="ascend", dp=self.dp, ep=self.dp))


class _Control:
    """Each bounded JSON frame is bound to both nonces, settings, direction and step."""

    def __init__(self, sock: socket.socket, plan: Plan, sender: bool, secret: bytes) -> None:
        self.sock = sock
        self.timeout = plan.timeout
        self.sequence = 0
        self.side = b"P" if sender else b"D"
        deadline = time.monotonic() + self.timeout
        nonce = secrets.token_bytes(32)
        _send(sock, nonce, deadline)
        remote = _recv(sock, 32, deadline)
        session = nonce + remote if sender else remote + nonce
        params = json.dumps(asdict(plan), sort_keys=True).encode()
        self.key = hmac.digest(secret, b"DeepInfer-link-v1" + session + params, "sha256")
        self.send("hello")
        if self.read() != "hello":
            raise ValueError("Unexpected probe handshake")

    def _tag(self, side: bytes, data: bytes) -> bytes:
        return hmac.digest(self.key, side + self.sequence.to_bytes(4, "big") + data, "sha256")

    def send(self, value: Any) -> None:
        data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
        if len(data) > _MAX_FRAME:
            raise ValueError("Probe frame too large")
        _send(self.sock, len(data).to_bytes(4, "big") + data + self._tag(self.side, data), time.monotonic() + self.timeout)

    def read(self) -> Any:
        deadline = time.monotonic() + self.timeout + 5
        size = int.from_bytes(_recv(self.sock, 4, deadline), "big")
        if not 0 < size <= _MAX_FRAME:
            raise ValueError("Invalid probe frame")
        data = _recv(self.sock, size, deadline)
        expected = self._tag(b"D" if self.side == b"P" else b"P", data)
        if not hmac.compare_digest(expected, _recv(self.sock, 32, deadline)):
            raise ValueError("Probe authentication failed. Verify the shared secret and identical probe parameters")
        return json.loads(data)


def _connect(plan: Plan) -> socket.socket:
    deadline = time.monotonic() + plan.timeout
    while True:
        try:
            return socket.create_connection((plan.host, plan.control_port), timeout=_remaining(deadline))
        except ConnectionRefusedError:
            time.sleep(min(0.2, _remaining(deadline)))


def run(role: str, plan: Plan) -> dict[str, Any]:
    plan.validate()
    secret = os.environ.get("DEEPINFER_PD_SECRET", "").encode()
    if len(secret) < 16:
        raise ValueError("Set DEEPINFER_PD_SECRET to the same random secret of at least 16 bytes on both hosts")
    if role not in {"send", "recv"}:
        raise ValueError("Expected send or recv")
    sender = role == "send"
    devices = plan.devices()
    if plan.zero_bounce:
        if plan.transport == "hccl":
            mask = ",".join(devices)
            os.environ["ASCEND_RT_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = mask
            os.environ["TASK_QUEUE_ENABLE"] = "0"
            os.environ.setdefault("HCCL_BUFFSIZE", "16")
            os.environ.setdefault("HCCL_HOST_SOCKET_PORT_RANGE", "auto")
            os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
        import torch

        if plan.transport == "hccl":
            import torch_npu  # noqa: F401

            if torch.npu.device_count() != plan.dp:
                raise ValueError("Probe could not bind the requested number of Ascend devices")

    def bind(rank: int) -> str:
        if plan.zero_bounce and plan.transport == "hccl":
            device = f"npu:{rank}"
            torch.npu.set_device(device)
            return device
        return "cpu"

    steps = phases(plan.rows, plan.hot, plan.width, plan.state_bytes, plan.transport)
    # Scope test tickets to a distinct key, never usable by the inference service.
    probe_key = hmac.digest(secret, b"DeepInfer-link-tickets-v1", "sha256")
    results = [{"rank": rank, "device": device} for rank, device in enumerate(devices)]
    with ExitStack() as stack:
        peers = []
        for rank, device in enumerate(devices):
            size = plan.rows * plan.width + plan.state_bytes
            store = KVStore(
                f"kv-link/{rank}",
                device=bind(rank),
                device_bytes=4 * size if plan.zero_bounce else 0,
                host_bytes=0 if plan.zero_bounce else 2 << 30,
            )
            endpoint = (plan.host, plan.kv_port + rank)
            opts = dict(
                timeout=plan.timeout,
                transport=plan.transport,
                fabric_port=plan.kv_fabric_port + rank,
                fabric_device=device,
                zero_bounce=plan.zero_bounce,
            )
            if sender:
                peer = KVServer(store, endpoint, probe_key, ttl=plan.timeout + 10, **opts).start()
            else:
                peer = KVClient(store, endpoint, probe_key, **opts)
                if plan.zero_bounce:
                    peer.enable_device_hits()
            stack.callback(peer.close)
            peers.append(peer)
        if sender:
            with socket.create_server((plan.host, plan.control_port)) as listener:
                listener.settimeout(plan.timeout)
                print(f"KV probe ready for {plan.dp} pairs on control port {plan.control_port}", file=sys.stderr, flush=True)
                sock, _ = listener.accept()
        else:
            sock = _connect(plan)
        control = _Control(stack.enter_context(sock), plan, sender, secret)
        pool = stack.enter_context(ThreadPoolExecutor(plan.dp))
        ranks = range(plan.dp)
        ids = np.arange(128 * plan.rows, dtype=np.int32)

        def sample(rank: int) -> tuple[Any, Any, Any]:
            # Both peers generate and independently validate synthetic rows.
            seed = int.from_bytes(hmac.digest(control.key, b"data" + bytes([rank]), "sha256"), "big")
            rng = np.random.default_rng(seed)
            if plan.zero_bounce:
                device = bind(rank)
                # Prepare synthetic input before measuring. Both endpoints
                # compare on device and never copy received rows to host.
                blocks = torch.from_numpy(rng.integers(256, size=(plan.rows, plan.width), dtype=np.uint8)).to(device)
                states = torch.from_numpy(rng.integers(256, size=(2, plan.state_bytes), dtype=np.uint8)).to(device)
                if device != "cpu":
                    torch.npu.current_stream(device).synchronize()
                return blocks, states[0], states[1]
            return [rng.bytes(plan.width) for _ in range(plan.rows)], rng.bytes(plan.state_bytes), rng.bytes(plan.state_bytes)

        samples = list(pool.map(sample, ranks))
        cumulative = 0
        for index, (name, count, reuse, expected) in enumerate(steps, 1):
            control.sequence = index
            tokens = ids[: count * 128]
            cumulative += expected
            tickets = None if sender else control.read()
            if not sender and (not isinstance(tickets, list) or len(tickets) != plan.dp):
                raise ValueError("Invalid KV probe rank count")

            def transfer(rank: int) -> dict[str, Any] | None:
                bind(rank)
                blocks, cold, warm = samples[rank]
                state = cold if name == "prime" else warm
                peer = peers[rank]
                if sender:
                    return peer.stage(tokens, blocks[:count], state, reused_tokens=128 * reuse)
                start = time.perf_counter()
                rows = peer.fetch(tickets[rank], tokens)
                elapsed = round(1000 * (time.perf_counter() - start), 2)
                if plan.zero_bounce:
                    restored, final = peer.as_tensors(*rows)
                    equal = torch.equal(restored, blocks[:count]) and torch.equal(final, state)
                else:
                    equal = rows == (blocks[:count], state)
                if not equal:
                    raise RuntimeError(f"Rank {rank} {name} content mismatch")
                results[rank][name] = {"payload_bytes": expected, "fetch_ms": elapsed}
                return None

            pending = list(pool.map(transfer, ranks))
            if sender:
                control.send(pending)
                if control.read() != name:
                    raise RuntimeError(f"Peer did not verify {name}")
            else:
                # All payloads and contents verified. Have both endpoints
                # check their own backend counters, including fallback errors.
                control.send(name)
            for rank, peer in enumerate(peers):
                stats = peer.stats()
                if stats["transfers"] != index or stats["sent_bytes" if sender else "received_bytes"] != cumulative:
                    raise RuntimeError(f"Rank {rank} {name} payload count mismatch")
                try:
                    check_transport(stats, plan.transport, cumulative)
                except RuntimeError as err:
                    raise RuntimeError(f"Rank {rank} {name}: {err}") from err
                if plan.zero_bounce and (
                    stats["direct_bytes"] != cumulative or not stats["direct_ready"] or stats["direct_fallback_bytes"]
                ):
                    raise RuntimeError(f"Rank {rank} {name}: not all bytes used the direct device transport")
                if sender:
                    results[rank][name] = {"payload_bytes": expected}
                fields = ("tcp_bytes", "fabric_bytes", "fabric_failures", "skipped_bytes", "direct_bytes", "direct_fallback_bytes")
                results[rank].update({key: stats[key] for key in fields})
        control.sequence += 1
        control.send("verified")
        if control.read() != "verified":
            raise RuntimeError("Missing remote verification")
    return {"verified": True, "role": role, "transport": plan.transport, "zero_bounce": plan.zero_bounce, "dp": plan.dp, "ranks": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("send", "recv"), required=True)
    parser.add_argument("--host", required=True, help="P server address, set identically on both hosts")
    parser.add_argument("--transport", choices=tuple(MODES), default=Plan.transport)
    parser.add_argument("--timeout", type=float, default=Plan.timeout)
    parser.add_argument("--zero-bounce", action="store_true", help="Require direct tensor packets and forbid a successful TCP fallback")
    for name in ("dp", "kv_port", "kv_fabric_port", "control_port", "rows", "hot", "width", "state_bytes"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(Plan, name))
    args = vars(parser.parse_args())
    try:
        result = run(args.pop("role"), Plan(**args))
    except (OSError, ValueError, RuntimeError, BufferError, ImportError) as exc:
        print(f"KV preflight failed ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
