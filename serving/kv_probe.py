"""Measure loopback transfer with synthetic uint8 data, without loading a model."""

from __future__ import annotations

import argparse
import json
import secrets
import socket
import time
from contextlib import ExitStack

import numpy as np

from .kv import KVStore
from .kv_fabric import LIMIT
from .kv_transfer import KVClient, KVServer


def phases(rows: int, hot: int, width: int, state_bytes: int, transport: str) -> tuple[tuple[str, int, int, int], ...]:
    """Cold, growth and exact-replay expectations shared with the two-host probe."""
    full_size = rows * width + state_bytes
    if not 0 < hot < rows <= 8192 or min(width, state_bytes) < 1 or full_size > 512 << 20:
        raise ValueError("Require 0 < hot < rows <= 8192 and a positive payload of at most 512 MiB")
    result = (
        ("prime", hot, 0, hot * width + state_bytes),
        ("extend", rows, hot, (rows - hot) * width + state_bytes),
        ("repeat", rows, hot, 0),
    )
    if transport != "tcp" and any(amount > LIMIT for _, _, _, amount in result):
        raise ValueError("Each private transport phase must fit in the 256 MiB helper buffer")
    return result


def check_transport(stats: dict[str, int], transport: str, expected: int) -> None:
    fabric = expected if transport != "tcp" else 0
    if stats["fabric_failures"] or stats["fabric_bytes"] != fabric or stats["tcp_bytes"] != expected - fabric:
        raise RuntimeError(
            f"Expected {expected} bytes exclusively over {transport}, got fabric={stats['fabric_bytes']} "
            f"tcp={stats['tcp_bytes']} failures={stats['fabric_failures']}"
        )


def run(rows: int = 784, hot: int = 760, width: int = 114048, state_bytes: int = 9653952, transport: str = "tcp") -> dict:
    """Prime D with 'hot' rows, check an extension, then replay it exactly."""
    plan = phases(rows, hot, width, state_bytes, transport)
    secret = secrets.token_bytes(32)
    rng = np.random.default_rng(2026)
    grain = 128
    ids = np.arange(rows * grain, dtype=np.int32)
    blocks = [rng.bytes(width) for _ in range(rows)]
    state = rng.bytes(state_bytes)
    result = {
        "mode": "synthetic_loopback",
        "transport": transport,
        "rows": rows,
        "hot": hot,
        "width": width,
        "state_bytes": state_bytes,
    }
    with ExitStack() as stack:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        p = KVServer(KVStore("probe"), ("127.0.0.1", 0), secret, timeout=30, transport=transport, fabric_port=port).start()
        stack.callback(p.close)
        d = KVClient(KVStore("probe"), p.address, secret, timeout=30, transport=transport, fabric_port=port)
        stack.callback(d.close)
        for index, (label, count, reused, expected) in enumerate(plan):
            tokens = ids[: grain * count]
            batch = blocks[:count]
            snapshot = rng.bytes(state_bytes) if label == "prime" else state
            before = d.stats().get("received_bytes", 0)
            start = time.perf_counter()
            ticket = p.stage(tokens, batch, snapshot, reused_tokens=grain * reused)
            got = d.fetch(ticket, tokens)
            duration = time.perf_counter() - start
            transferred = d.stats()["received_bytes"] - before
            if got != (batch, snapshot) or transferred != expected:
                raise RuntimeError(f"{label}: inconsistent KV data or payload count")
            check_transport(d.stats(), transport, sum(step[3] for step in plan[: index + 1]))
            result[label] = {"payload_bytes": transferred, "elapsed_ms": round(1000 * duration, 2)}
        result["fabric_bytes"] = d.stats().get("fabric_bytes", 0)
        result["tcp_bytes"] = d.stats().get("tcp_bytes", 0)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=784)
    parser.add_argument("--hot", type=int, default=760)
    parser.add_argument("--width", type=int, default=114048)
    parser.add_argument("--state-bytes", type=int, default=9653952)
    parser.add_argument("--transport", choices=("tcp", "gloo"), default="tcp")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
