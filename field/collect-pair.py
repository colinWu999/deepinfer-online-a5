#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reduce local A5 P/D evidence to an allowlist. Never contact a server or load a model."""

import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys
from pathlib import Path

ROLES = ("prefill", "decode")
CHANNEL = {"p": "send", "d": "recv"}
PROFILES = ("safe", "long", "article")
TRANSPORTS = ("tcp", "gloo", "hccl")
PHASES = ("prime", "extend", "repeat")
WIRE = ("direct_bytes", "fabric_bytes", "tcp_bytes", "fabric_failures")
LINK = (*WIRE, "direct_fallback_bytes")
DELTAS = (*WIRE, "direct_failures", "missing_blocks", "missing_states", "transfer_microseconds")
COUNTERS = (
    "engram_batches",
    "engram_rows",
    "engram_layers",
    "engram_wait_us",
    "engram_upload_us",
    "zos_steps",
    "zos_overlap_steps",
    "zos_flushes",
    "zos_cancel_flushes",
    "transfer_direct_host_stages",
    *("transfer_" + key for key in (*LINK, "direct_failures", "direct_disabled", "fabric_disabled", "direct_ready")),
)
SUMMARY = (
    "requests",
    "succeeded",
    "failed",
    "truncated",
    "seconds",
    "cache_samples",
    "cache_hit_fraction",
    "ttft_samples",
    "ttft_p50_ms",
    "ttft_p90_ms",
    "prompt_tokens",
    "completion_tokens",
    "prompt_tokens_p50",
    "completion_tokens_p50",
    "total_tps",
    "total_tps_per_device",
    "output_tps",
    "output_tps_per_device",
    "uncached_input_tps",
    "correct",
    "accuracy",
    "extraction_rate",
)
CONFIG = ("concurrency", "warmup", "max_tokens", "measured_rows", "input_tokens", "shared_tokens", "devices")
RANKS = range(8)


def require(condition):
    if not condition:
        raise ValueError("Unsupported or inconsistent input")


def integer(x, maximum=2**63 - 1):
    return x if type(x) is int and 0 <= x <= maximum else None


def number(x):
    return x if type(x) in (int, float) and 0 <= x <= 2**63 - 1 and math.isfinite(x) else None


def flag(x):
    return x if type(x) is bool else None


def select(x, options):
    return x if isinstance(x, str) and x in options else None


def fields(data, keys, convert=integer):
    return {k: convert(data.get(k)) for k in keys}


def unique(items):
    out = dict(items)
    require(len(items) == len(out))
    return out


def file_size(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode))
    return info.st_size


def load(path):
    require(0 < file_size(path) <= 128 << 20)
    with path.open(encoding="utf-8-sig") as stream:
        obj = json.load(stream, object_pairs_hook=unique)
    require(isinstance(obj, dict))
    return obj


def lines(path, offset=0):
    require(0 <= offset <= file_size(path))
    with path.open("rb") as stream:
        stream.seek(offset)
        while True:
            line = stream.readline(1 << 20)
            if not line:
                break
            require(len(line) < 1 << 20)
            yield line.decode("utf-8", errors="replace")


def read_link(path):
    # kv_link prints one compact JSON line, mixed with possible startup diagnostics.
    record = None
    for line in lines(path):
        if '"verified"' not in line:
            continue
        require(record is None)
        record = json.loads(line[line.index("{") :], object_pairs_hook=unique)
        require(isinstance(record, dict))
    return record


def link_data(data, role):
    if data is None:
        return None
    require(data.get("role") == CHANNEL[role])
    dp = integer(data.get("dp"), 8)
    require(dp in (1, 8) and len(data["ranks"]) == dp)
    clean = {
        "role": CHANNEL[role],
        "dp": dp,
        "transport": select(data.get("transport"), TRANSPORTS),
        "verified": flag(data.get("verified")),
        "zero_bounce": flag(data.get("zero_bounce")),
        "ranks": [],
    }
    for i, row in enumerate(data["ranks"]):
        require(integer(row.get("rank")) == i)
        out = {"rank": i, **fields(row, LINK)}
        for phase in PHASES:
            out[phase] = {"payload_bytes": integer(row[phase].get("payload_bytes"))}
        clean["ranks"].append(out)
    return clean


def node(a):
    counts = None
    if a.log:
        counts = [0] * 8
        pattern = re.compile(
            r"Host Engram active, file-backed CPU lookup, ([1-8]) workers per rank, one hash readback per step"
        )
        for line in lines(a.log, a.log_offset):
            match = pattern.search(line)
            if match:
                counts[int(match[1]) - 1] += 1
    return {
        "format": "di-node-evidence-v1",
        "role": a.role,
        "engram_start_lines_by_workers_1_to_8": counts,
        "link": link_data(read_link(a.link), a.role) if a.link else None,
    }


def read_node(path, role):
    # Never trust even the other node's purportedly redacted file.
    src = load(path)
    require(src.get("format") == "di-node-evidence-v1" and src["role"] == role)
    count = src.get("engram_start_lines_by_workers_1_to_8")
    if count is not None:
        require(isinstance(count, list) and len(count) == 8 and all(integer(n) is not None for n in count))
    return {"engram_start_lines_by_workers_1_to_8": count, "link": link_data(src.get("link"), role)}


def link_consistency(nodes):
    sides = [nodes.get(role, {}).get("link") for role in CHANNEL]
    if not all(sides):
        return None
    for side in sides:
        if not (side["verified"] and side["zero_bounce"] and side["transport"] == "hccl" and side["dp"] == 8):
            return False
        for row in side["ranks"]:
            prime, extend, repeat = (row[phase]["payload_bytes"] for phase in PHASES)
            if not (
                prime
                and extend
                and repeat == 0
                and row["direct_bytes"] == row["fabric_bytes"] == prime + extend
                and row["tcp_bytes"] == row["fabric_failures"] == row["direct_fallback_bytes"] == 0
            ):
                return False
    return sides[0]["ranks"] == sides[1]["ranks"]


def service(data):
    # Preserve a failed/disconnected case as a negative observation. No raw exception or header is exported.
    out = {"reported_passed": flag(data.get("passed")), "native_8x2": False}
    if data.get("passed") is not True or data.get("backend") != "native" or integer(data.get("dp")) != 8:
        return out
    transport = select(data.get("transport"), TRANSPORTS)
    profile = select(data.get("profile"), PROFILES)
    require(transport and profile)
    ids = []
    peers = {}
    require(re.fullmatch(r"(index|full):[0-9a-f]{64}", data["checkpoint"]))
    require(re.fullmatch(r"[0-9a-f]{64}", data["fingerprint"]))
    for role in ROLES:
        peer = data["peers"][role]
        require(peer["ready"] is True and peer["role"] == role and peer["fingerprint"] == data["fingerprint"])
        require(re.fullmatch("[0-9a-f]{32}", peer["instance"]))
        ids.append(peer["instance"])
        info = peer["contract"]
        require(
            info["transport"] == transport
            and info["accelerator"] == "ascend"
            and info["checkpoint"] == data["checkpoint"]
        )
        require(len(peer["ranks"]) == len(peer["geometry"]) == 8)
        require(all(integer(g.get("nextn")) == 5 for g in peer["geometry"]))
        peers[role] = {
            "zero_bounce": flag(info.get("zero_bounce")),
            "engram_host": flag(info.get("engram_host")),
            "engram_workers": integer(info.get("engram_workers"), 8),
            "zos_by_rank": [flag(g.get("zos")) for g in peer["geometry"]],
            "ranks": [fields(row, COUNTERS) for row in peer["ranks"]],
        }
    require(ids[0] != ids[1] and hashlib.sha256("/".join(ids).encode()).hexdigest() == data["deployment"])
    out.update(
        native_8x2=True,
        transport=transport,
        profile=profile,
        full_hash=data["checkpoint"].startswith("full:"),
        peers=peers,
    )
    return out


def probes(data):
    rows = data.get("probes", [])
    require(len(rows) == 8)
    out = []
    for rank, row in enumerate(rows):
        require(integer(row.get("rank")) == rank)
        for phase, size in (("cold", 256), ("extend", 257)):
            sample = row[phase]
            require(integer(sample.get("prompt")) == size and integer(sample.get("generated")) in (2, 3, 4))
            require(sample["finish"] in ("length", "stop"))
        out.append(
            {
                "rank": rank,
                "cached": integer(row["extend"].get("cached"), 257),
                "zos_steps": integer(row.get("zos_steps")),
                **fields(row["transport_delta"], DELTAS),
            }
        )
    return out


def same_run(left, right):
    return all(left.get(k) == right.get(k) for k in ("deployment", "fingerprint", "checkpoint", "transport", "profile"))


def observed(row):
    return all((row[name] or 0) > 0 for name in ("engram_batches", "engram_layers", "engram_rows"))


def features(accepted, rows):
    peers = accepted["peers"]
    direct = accepted["transport"] == "hccl" and all(s["zero_bounce"] is True for s in peers.values())
    for probe in rows:
        direct = direct and (
            probe["direct_bytes"] == probe["fabric_bytes"]
            and (probe["direct_bytes"] or 0) > 0
            and probe["tcp_bytes"] == probe["direct_failures"] == probe["fabric_failures"] == 0
        )
        for peer in peers.values():
            rank = peer["ranks"][probe["rank"]]
            direct = direct and (
                rank["transfer_direct_disabled"] == rank["transfer_fabric_disabled"] == 0
                and rank["transfer_tcp_bytes"]
                == rank["transfer_direct_fallback_bytes"]
                == rank["transfer_direct_host_stages"]
                == 0
                and rank["transfer_direct_failures"] == rank["transfer_fabric_failures"] == 0
                and rank["transfer_direct_ready"] == 1
                and rank["transfer_direct_bytes"] == rank["transfer_fabric_bytes"]
                and (rank["transfer_direct_bytes"] or 0) >= probe["direct_bytes"]
            )
    host = all(p["engram_host"] is True and (p["engram_workers"] or 0) > 0 for p in peers.values())
    zos = peers["prefill"]["zos_by_rank"] == [False] * 8 and peers["decode"]["zos_by_rank"] == [True] * 8
    return {
        "all_extend_cached_256": all(row["cached"] == 256 for row in rows),
        "accept_hccl_direct_all_ranks": bool(direct),
        "host_engram_contract_both": host,
        "host_engram_ranks_with_cumulative_work": {r: sum(map(observed, peers[r]["ranks"])) for r in ROLES},
        "decode_only_zos_geometry": zos,
        "accept_decode_zos_steps_all_ranks": zos
        and all(
            0 < (row["zos_steps"] or 0) <= (rank["zos_steps"] or 0) for row, rank in zip(rows, peers["decode"]["ranks"])
        ),
        "decode_ranks_with_cumulative_overlap": sum(
            (r["zos_overlap_steps"] or 0) > 0 for r in peers["decode"]["ranks"]
        ),
    }


def window(before, after):
    out = {}
    for role in ROLES:
        rows = []
        for old, new in zip(before["peers"][role]["ranks"], after["peers"][role]["ranks"]):
            delta = {}
            for key in COUNTERS:
                if key.endswith(("_ready", "_disabled")):
                    continue
                a, b = old[key], new[key]
                delta[key] = b - a if a is not None and b is not None and b >= a else None
            rows.append(delta)
        out[role] = rows
    return out


def suite(data, identity):
    require(data["format"] == "di-pair-suite-v1" and integer(data["deployment"].get("devices")) == 16)
    stages = data["planned"]
    require(isinstance(stages, list) and 1 <= len(stages) <= 4 and len(data["cases"]) <= len(stages))
    require(all(select(stage, ("speed", "accuracy", "zero", "shared")) for stage in stages))
    require(len(set(stages)) == len(stages))
    same = bool(identity and data.get("begin", {}).get("deployment_id") == identity)
    cases = []
    for stage, case in zip(stages, data["cases"]):
        same = same and case.get("after", {}).get("deployment_id") == identity
        cfg = case["settings"]
        ds = "synthetic_98k" if stage in ("zero", "shared") else "gsm8k"
        require(cfg["dataset"] == ds and integer(cfg["devices"]) == 16)
        cases.append(
            {
                "stage": stage,
                "reported_ok": flag(case.get("ok")),
                "dataset": ds,
                "settings": fields(cfg, CONFIG),
                "summary": fields(case["summary"], SUMMARY, number),
            }
        )
    return {
        "reported_ok": flag(data.get("ok")),
        "all_stages_recorded": len(stages) == len(cases),
        "matches_accepted_deployment": same and bool(cases),
        "cases": cases,
    }


def report(a):
    nodes = {k: read_node(getattr(a, k), k) for k in CHANNEL if getattr(a, k)}
    out = {"format": "di-pair-evidence-v1", "nodes": nodes, "matching_hccl_link_8": link_consistency(nodes)}
    raw = {}
    for k in ("status", "accept", "after"):
        if getattr(a, k):
            data = load(getattr(a, k))
            out[k] = service(data)
            if out[k]["native_8x2"]:
                raw[k] = data
    if "accept" in raw:
        rows = probes(raw["accept"])
        out["accept"]["probes"] = rows
        out["observations"] = features(out["accept"], rows)
        for k in ("status", "after"):
            if k in raw:
                out[k]["matches_accept"] = same_run(raw[k], raw["accept"])
    if "status" in raw and "after" in raw and same_run(raw["status"], raw["after"]):
        out["status_to_after"] = window(out["status"], out["after"])
    if a.suite:
        out["suite"] = suite(load(a.suite), raw.get("accept", {}).get("deployment"))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="action", required=True)
    one = sub.add_parser("node", allow_abbrev=False)
    one.add_argument("--role", choices=("p", "d"), required=True)
    one.add_argument("--log-offset", type=int, default=0, help="Byte offset of this startup in server.log")
    both = sub.add_parser("report", allow_abbrev=False)
    for cmd, names in ((one, ("link", "log")), (both, ("p", "d", "status", "accept", "after", "suite"))):
        for name in names:
            cmd.add_argument("--" + name, type=Path)
        cmd.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    try:
        if a.action == "node":
            require((a.link or a.log) and (a.log or not a.log_offset))
            result = node(a)
        else:
            require(any((a.p, a.d, a.status, a.accept, a.after, a.suite)))
            result = report(a)
        payload = json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2) + "\n"
        with open(a.out, "x", encoding="ascii", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
            stream.write(payload)
        print("Evidence written. Exit 0 indicates collection only.")
    except (OSError, ValueError, AttributeError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
        print("Collection failed. Check input format, role, offsets and unused output filename.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
