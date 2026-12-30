#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Local P/D control-plane or strict HCCL device-path acceptance. Never loads model weights."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LOCAL = "127.0.0.1"


def args_for(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--mode", required=True, choices=("fixture", "hccl"))
    p.add_argument("--pairs", type=int, choices=(1, 4), default=1)
    p.add_argument("--report", required=True, type=Path)
    p.add_argument("--timeout", type=int, default=300, help="Overall wall-clock budget in seconds, plus cleanup")
    p.add_argument("--link-timeout", type=int, default=90)
    p.add_argument("--base-port", type=int, default=27300, help="HTTP +0..2, KV +10..13, fabric +20..23, control +30")
    p.add_argument("--rows", type=int, default=784)
    p.add_argument("--hot", type=int, default=760)
    p.add_argument("--width", type=int, default=114048)
    p.add_argument("--state-bytes", type=int, default=9653952)
    a = p.parse_args(argv)
    if not 1024 <= a.base_port <= 65505 or not 1 <= a.timeout <= 7200 or not 1 <= a.link_timeout <= 1800:
        p.error("Invalid base port or timeout")
    if a.mode == "fixture" and (a.rows, a.hot, a.width, a.state_bytes) != (784, 760, 114048, 9653952):
        p.error("Payload options apply only to --mode hccl")
    return a


def ports(a):
    offsets = [0, 1, 2] if a.mode == "fixture" else [30, *range(20, 20 + a.pairs)]
    return [a.base_port + n for n in (*offsets, *range(10, 10 + a.pairs))]


def check_ports(a):
    with contextlib.ExitStack() as stack:
        for port in ports(a):
            sock = stack.enter_context(socket.socket())
            if os.name == "posix":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((LOCAL, port))
                sock.listen()
            except OSError as exc:
                raise RuntimeError(f"Local TCP port {port} unavailable") from exc


def masks(n, env):
    selected = [*range(n), *range(4, 4 + n)]
    for key in ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        value = env.get(key)
        if not value or value == "all":
            continue
        parts = [s.strip() for s in value.split(",")]
        if (
            not all(s.isdecimal() for s in parts)
            or len(set(map(int, parts))) != len(parts)
            or not set(selected) <= set(map(int, parts))
        ):
            raise ValueError(f"{key} does not expose the requested numeric IDs {selected}")
    return {"send": list(map(str, selected[:n])), "recv": list(map(str, selected[n:]))}


def child_env(src, secret):
    e = {
        k: v
        for k, v in src.items()
        if not k.startswith(("DEEPINFER_", "TORCHELASTIC_", "PD_"))
        and k
        not in (
            "WORLD_SIZE",
            "RANK",
            "LOCAL_RANK",
            "LOCAL_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "DEVICE_OFFSET",
            "RANK_TABLE_FILE",
            "RANK_ID",
            "RANK_SIZE",
            "DEVICE_ID",
            "ASCEND_DEVICE_ID",
            "ASCEND_DEVICE_INDEX",
        )
    }
    e.update(
        DEEPINFER_PD_SECRET=secret,
        DEEPINFER_ACCELERATOR="ascend",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    return e


class Processes:
    def __init__(self, a, folder, tmp):
        self.folder, self.tmp = folder, tmp
        self.end = time.monotonic() + a.timeout
        self.children = {}
        self.stats = {}

    def start(self, name, module, flags, env):
        if time.monotonic() >= self.end:
            raise TimeoutError("Overall deadline exceeded before launch")
        log = self.folder / (name + ".log")
        if os.name == "nt" and module == "serving":
            env["DEEPINFER_SUPERVISOR_MARKER"] = str(self.tmp / name)
        cmd = [sys.executable, "-m", module, *flags]
        with log.open("xb") as f:
            child = subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=os.name == "posix",
            )
        self.children[name] = child
        self.stats[name] = {"pid": child.pid, "log": log.name}

    def wait(self, done, ready=None):
        while time.monotonic() < self.end:
            for name, p in self.children.items():
                rc = p.poll()
                if rc is not None and (name not in done or rc):
                    raise RuntimeError(f"{name} exited {rc}. See {name}.log")
            if all(self.children[n].poll() == 0 for n in done) and (ready is None or ready()):
                return
            time.sleep(0.12)
        raise TimeoutError("Overall verification deadline exceeded")

    def close(self):
        from serving.pair import _stop_child

        errors = []
        for name, p in reversed(self.children.items()):
            marker = self.tmp / name if os.name == "nt" and name in ("proxy", "prefill", "decode") else None
            try:
                _stop_child(p, grace=5, marker=marker)
            except (OSError, subprocess.SubprocessError) as exc:
                errors.append(f"{name}: {exc}")
            finally:
                self.stats[name]["exit_code"] = p.poll()
        if errors:
            raise RuntimeError("Failed to reap subprocesses: " + ", ".join(errors))


def fixture(a, proc, result, secret):
    import httpx
    import serving
    from serving.pair import Pair

    b = a.base_port
    sample = str(Path(serving.__file__).resolve().parent / "vendor" / "v41-tokenizer")
    plan = Pair(
        LOCAL,
        LOCAL,
        sample,
        sample,
        fixture=True,
        dp=a.pairs,
        api_port=b,
        p_port=b + 1,
        d_port=b + 2,
        kv_port=b + 10,
        fabric_port=b + 20,
        control_port=b + 30,
        startup_timeout=a.timeout,
        request_timeout=min(a.timeout, 90),
        kv_timeout=a.link_timeout,
        secret=secret,
    ).validate()
    cfg = proc.tmp / "pair.json"
    plan.save(cfg)

    def env(role):
        base = child_env(os.environ, secret)
        base["DEEPINFER_BATCH_INVARIANT"] = "1"
        base["DEEPINFER_ENFORCE_EAGER"] = "1"
        base["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        return base

    with httpx.Client(trust_env=False, timeout=0.6) as client:

        def ready(port):
            try:
                return client.get(f"http://{LOCAL}:{port}/ready").status_code == 200
            except httpx.HTTPError:
                return False

        for role in ("prefill", "decode"):
            proc.start(role, "serving", plan.flags(role), env(role))
        proc.wait(set(), lambda: ready(b + 1) and ready(b + 2))
        proc.start("proxy", "serving", plan.flags("proxy"), env("proxy"))
        proc.wait(set(), lambda: ready(b))
        for port in (b + 1, b + 2):
            if client.get(f"http://{LOCAL}:{port}/internal/status").status_code != 401:
                raise RuntimeError("Private endpoint did not require authorization")
        path = proc.tmp / "accepted.json"
        proc.start("accept", "serving.pair", ["accept", "-c", str(cfg), "--report", str(path)], env("proxy"))
        proc.wait({"accept"})
        verdict = json.loads(path.read_bytes())
        probes = verdict["probes"]
        if not verdict["passed"] or verdict["backend"] != "fixture" or len(probes) != a.pairs:
            raise RuntimeError("Incomplete fixture acceptance")
        for p in probes:
            counts = p["transport_delta"]
            if (
                p["extend"]["cached"] != 256
                or counts["tcp_bytes"] <= 0
                or counts["fabric_bytes"]
                or counts["fabric_failures"]
            ):
                raise RuntimeError("Unexpected fixture KV route")
        result.update(
            probes=probes,
            private_auth=True,
            deployment=verdict["deployment"],
            http_acceptance=True,
            tcp_payload_bytes=sum(p["transport_delta"]["tcp_bytes"] for p in probes),
        )


def read_link(path, role, devices, steps):
    value = None
    with path.open(encoding="utf8", errors="replace") as log:
        for line in log:
            start = line.find("{")
            if start < 0 or '"verified"' not in line:
                continue
            with contextlib.suppress(json.JSONDecodeError):
                item = json.JSONDecoder().raw_decode(line[start:])[0]
                if isinstance(item, dict) and "verified" in item:
                    value = item
    if (
        not value
        or value.get("verified") is not True
        or value.get("zero_bounce") is not True
        or value.get("transport") != "hccl"
        or value.get("role") != role
    ):
        raise RuntimeError(f"Missing strict HCCL result in {path.name}")
    total = sum(s[3] for s in steps)
    if value["dp"] != len(devices) or len(value["ranks"]) != len(devices):
        raise RuntimeError("Incorrect number of links")
    for i, row in enumerate(value["ranks"]):
        if (
            row["device"] != devices[i]
            or row["rank"] != i
            or row["direct_bytes"] != total
            or row["fabric_bytes"] != total
        ):
            raise RuntimeError("Unexpected device route or byte count")
        if any(row[k] != 0 for k in ("tcp_bytes", "fabric_failures", "direct_fallback_bytes")):
            raise RuntimeError("Device fallback or transfer failure")
        if any(row[step]["payload_bytes"] != amount for step, _, _, amount in steps):
            raise RuntimeError("Wrong prime/extend/repeat byte counts")
    return value


def hccl(a, proc, result, secret):
    from serving.kv_link import Plan
    from serving.kv_probe import phases

    devices = masks(a.pairs, os.environ)
    b = a.base_port
    plan = Plan(
        LOCAL, a.pairs, "hccl", b + 10, b + 20, b + 30, a.link_timeout, a.rows, a.hot, a.width, a.state_bytes, True
    )
    plan.validate()
    steps = phases(a.rows, a.hot, a.width, a.state_bytes, "hccl")
    result["device_masks"] = devices
    result["synthetic"] = {"rows": a.rows, "hot": a.hot, "width": a.width, "state_bytes": a.state_bytes}
    for role, ids in devices.items():
        env = child_env(os.environ, secret)
        mask = ",".join(ids)
        env.update(
            ASCEND_RT_VISIBLE_DEVICES=mask,
            CUDA_VISIBLE_DEVICES=mask,
            TASK_QUEUE_ENABLE="0",
            HCCL_HOST_SOCKET_PORT_RANGE="auto",
            HCCL_NPU_SOCKET_PORT_RANGE="auto",
            PD_HCCL_ZERO_BOUNCE="1",
        )
        env.setdefault("HCCL_BUFFSIZE", "16")
        env.setdefault("HCCL_CONNECT_TIMEOUT", str(max(120, a.link_timeout)))
        flags = ["--role", role, "--host", LOCAL, "--transport", "hccl", "--zero-bounce"]
        for field in (
            "dp",
            "kv_port",
            "kv_fabric_port",
            "control_port",
            "timeout",
            "rows",
            "hot",
            "width",
            "state_bytes",
        ):
            flags += ["--" + field.replace("_", "-"), str(getattr(plan, field))]
        proc.start(role, "serving.kv_link", flags, env)
    proc.wait(set(devices))
    result["endpoints"] = {
        role: read_link(proc.folder / (role + ".log"), role, ids, steps) for role, ids in devices.items()
    }
    result["direct_payload_bytes"] = sum(x[3] for x in steps) * a.pairs
    result["tcp_payload_bytes"] = 0


def main(argv=None):
    a = args_for(argv)
    # The published entrypoint runs from this path. When a file under
    # /state is invoked directly, CPython only adds /state to sys.path.
    root = Path("/di/DeepInfer")
    if os.name == "posix" and Path.cwd() == root and (root / "serving" / "pair.py").is_file():
        sys.path.insert(0, str(root))
    target = a.report.absolute()
    target.parent.mkdir(exist_ok=True, parents=True)
    folder = target.with_name(target.name + ".logs")
    if target.exists() or folder.exists():
        raise SystemExit("Choose a new --report path and log directory")
    folder.mkdir(mode=0o700)
    start = time.monotonic()
    secret = secrets.token_hex(32)
    result = {
        "passed": False,
        "mode": a.mode,
        "pairs": a.pairs,
        "scope": "single_host_synthetic",
        "model_loaded": False,
        "ports": ports(a),
        "log_directory": folder.name,
        "cleaned_up": False,
    }

    def stop(*_):
        raise InterruptedError("Signal received")

    prev = signal.signal(signal.SIGTERM, stop)
    try:
        with tempfile.TemporaryDirectory(prefix="di-pd-") as tmp:
            proc = Processes(a, folder, Path(tmp))
            result["processes"] = proc.stats
            check_ports(a)
            try:
                (hccl if a.mode == "hccl" else fixture)(a, proc, result, secret)
            finally:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                proc.close()
                check_ports(a)
                result["cleaned_up"] = all(p.poll() is not None for p in proc.children.values())
            result["passed"] = result["cleaned_up"]
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - persist failure details for offline diagnostics
        result["error"] = f"{type(exc).__name__}: {exc}".replace(secret, "[redacted]")
    finally:
        signal.signal(signal.SIGTERM, prev)
    result["elapsed_s"] = round(time.monotonic() - start, 3)
    with target.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
