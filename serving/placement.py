# SPDX-License-Identifier: Apache-2.0
"""P/D compatibility checks and per-rank, pre-transfer admission accounting."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import Config

if TYPE_CHECKING:
    from .wire import Job


def checkpoint_stamp(root: Path, *, full: bool = False) -> str:
    """Compare index + shard sizes without putting local filenames on the wire.

    For two directories copied independently, --hash-weights also reads each
    payload in deterministic order. Only the control process does this once.
    """
    h = hashlib.sha256()
    index = root / "model.safetensors.index.json"
    if index.is_file():
        table = json.loads(index.read_bytes())["weight_map"]
        h.update(json.dumps(table, sort_keys=True, separators=(",", ":")).encode())
        names = sorted(set(table.values()))
    else:
        names = sorted(p.name for p in root.glob("*.safetensors"))
    if not names:
        raise ValueError("No local checkpoint shards")
    for name in names:
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("Invalid shard name")
        path = root / name
        h.update(json.dumps([name, path.stat().st_size]).encode())
        if full:
            with path.open("rb") as stream:
                h.update(hashlib.file_digest(stream, "sha256").digest())
    return ("full:" if full else "index:") + h.hexdigest()


def contract(cfg: Config) -> dict:
    return {
        "format": 3,
        "zero_bounce": cfg.kv_zero_bounce,
        "shared_mb": cfg.kv_shared_mb if cfg.kv_shared_dir else 0,
        "engram_host": os.getenv("DEEPINFER_ENGRAM_HOST_LOOKUP", "").lower() in {"1", "true", "yes", "on"},
        "engram_workers": int(os.getenv("DEEPINFER_ENGRAM_HOST_WORKERS", "2")),
        "eager": os.getenv("DEEPINFER_ENFORCE_EAGER", "").lower() in {"1", "true", "yes", "on"},
        "varlen": os.getenv("DEEPINFER_ENABLE_MTP_VARLEN", "").lower() in {"1", "true", "yes", "on"},
        "checkpoint": checkpoint_stamp(Path(cfg.model_dir), full=cfg.hash_weights) if cfg.backend == "native" else "fixture",
        "accelerator": cfg.accelerator,
        "transport": cfg.kv_transport,
        "kv_host": cfg.kv_bind if cfg.role == "prefill" else cfg.kv_host,
        "kv_port": cfg.kv_port,
        "fabric_port": cfg.kv_fabric_port if cfg.kv_transport != "tcp" else 0,
        "sequences": cfg.max_num_seqs,
        "batch_tokens": cfg.batch_tokens,
        "memory_fraction": cfg.memory_fraction,
        "host_mb": cfg.kv_host_mb,
        "device_mb": cfg.kv_device_mb,
        "stage": cfg.kv_stage_mb << 20,
    }


@dataclass(frozen=True)
class Capacity:
    p_seqs: int
    d_seqs: int
    p_blocks: int
    d_blocks: int
    block_size: int
    block_bytes: int
    state_bytes: int
    stage_bytes: int
    nextn: int
    decode_zos: bool = False

    def cost(self, job: Job, limit: int) -> Cost:
        # Image expansion runs on P, so reserve the context ceiling until
        # the transfer is acknowledged. Text requests use the exact length.
        output = job.params["max_tokens"]
        prompt = limit - output if job.images else len(job.ids)
        rows = (prompt + self.block_size - 1) // self.block_size
        if output == 1:
            return Cost(rows + 1, 0, 0)
        lookahead = self.nextn + 1 if self.decode_zos else 0
        d = (prompt + output + self.nextn + lookahead + self.block_size - 1) // self.block_size + 1
        return Cost(rows + 1, d, rows * self.block_bytes + self.state_bytes)

    def fits(self, cost: Cost) -> bool:
        return cost.p <= self.p_blocks and cost.d <= self.d_blocks and cost.stage <= self.stage_bytes


@dataclass(frozen=True)
class Cost:
    p: int = 0
    d: int = 0
    stage: int = 0


def capacities(peers: dict[str, Any], dp: int) -> list[Capacity]:
    p = peers["prefill"]
    d = peers.get("decode", p)
    pc, dc = p["contract"], d["contract"]
    if pc["format"] != 3:
        raise ValueError("Unexpected P/D protocol version")
    for key in ("format", "checkpoint", "accelerator", "transport", "zero_bounce", "kv_port", "fabric_port"):
        if pc[key] != dc[key]:
            raise ValueError(f"P/D {key} mismatch")
    for peer in (p, d):
        if len(peer["geometry"]) != dp or len(peer["loads"]) != dp or len(peer["ranks"]) != dp:
            raise ValueError("Incomplete rank group")
    results = []
    for i, (src, dst) in enumerate(zip(p["geometry"], d["geometry"], strict=True)):
        for key in ("layout", "block_size", "block_bytes", "state_bytes", "nextn"):
            if src[key] != dst[key]:
                raise ValueError(f"P/D rank {i} {key} mismatch")
        cap = Capacity(
            pc["sequences"],
            dc["sequences"],
            src["blocks"],
            dst["blocks"],
            src["block_size"],
            src["block_bytes"],
            src["state_bytes"],
            min(pc["stage"], dc["stage"]),
            dst["nextn"],
            dst.get("zos", False),
        )
        if type(cap.decode_zos) is not bool or any(
            type(n) is not int or n < (0 if k == "nextn" else 1) for k, n in vars(cap).items() if k != "decode_zos"
        ):
            raise ValueError("Invalid engine capacity")
        results.append(cap)
    return results
