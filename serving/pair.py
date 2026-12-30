# SPDX-License-Identifier: Apache-2.0
"""Bring up one 8x950DT P host and one 8x950DT D host with a shared JSON file."""

from __future__ import annotations

import argparse
import contextlib
import ipaddress
import json
import os
import secrets
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import MODEL, validate_responses_url

# The article's large device pools are opt-in and need measured free HBM.
# (context, P slots, D slots, P HBM MiB, D HBM MiB, D graph, D variable MTP)
PROFILES = {
    "safe": (32768, 8, 16, 0, 0, False, False),
    "long": (139264, 16, 32, 0, 0, True, False),
    "article": (139264, 64, 128, 15360, 18432, True, True),
}


def address(value: str) -> str:
    ip = ipaddress.IPv4Address(value)
    if ip.is_multicast or ip.is_unspecified or str(ip) == "255.255.255.255":
        raise ValueError("Specify the node's reachable unicast IPv4 address")
    return str(ip)


@dataclass(frozen=True)
class Pair:
    p_ip: str
    d_ip: str
    p_model: str
    d_model: str
    profile: str = "safe"
    revision: str = MODEL
    transport: str = "tcp"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    p_port: int = 8100
    d_port: int = 8200
    kv_port: int = 19700
    fabric_port: int = 19800
    control_port: int = 19900
    hash_weights: bool = False
    fixture: bool = False
    dp: int = 8
    startup_timeout: int = 3600
    request_timeout: int = 600
    kv_timeout: int = 90
    stage_mb: int = 2048
    host_mb: int = 2048
    zero_bounce: bool = False
    device_mb: int | None = None
    kv_shared_dir: str = ""
    kv_shared_mb: int = 4096
    decode_zos: bool = False
    host_engram: bool = False
    engram_workers: int = 2
    responses_db: str = ""
    responses_url: str = ""
    version: int = 1
    secret: str = field(default_factory=lambda: secrets.token_hex(32), repr=False)

    def validate(self) -> Pair:
        if self.version != 1 or self.profile not in PROFILES or self.transport not in {"tcp", "gloo", "hccl"}:
            raise ValueError("Invalid deployment version, profile or KV transport")
        if any(type(x) is not bool for x in (self.fixture, self.hash_weights, self.zero_bounce, self.decode_zos, self.host_engram)):
            raise ValueError("Expected boolean settings")
        if self.fixture and (self.decode_zos or self.host_engram or self.zero_bounce):
            raise ValueError("Device options require a native model")
        if type(self.engram_workers) is not int or not 1 <= self.engram_workers <= 8:
            raise ValueError("Expected 1..8 Host Engram workers per rank")
        if self.device_mb is not None and (type(self.device_mb) is not int or self.device_mb < 0):
            raise ValueError("Device pool must be a nonnegative MiB size")
        if self.zero_bounce and (self.transport != "hccl" or min(self.device_budget(True), self.device_budget(False)) < 1):
            raise ValueError("Device-direct P/D requires --transport hccl and a positive HBM pool on both sides (--device-mb)")
        if self.responses_url:
            validate_responses_url(self.responses_url)
            if self.responses_db:
                raise ValueError("Choose --responses-url or --responses-db")
        for path in (self.kv_shared_dir, self.responses_db):
            if path and not (path.startswith("/") or self.fixture and Path(path).is_absolute()):
                raise ValueError("Expected absolute local paths for shared KV and response persistence")
        if type(self.dp) is not int or not 1 <= self.dp <= 8 or (not self.fixture and self.dp != 8):
            raise ValueError("The native 950DT launcher is for DP8/EP8/CP1 on each host")
        for host in (self.p_ip, self.d_ip):
            address(host)
        if self.fixture:
            if self.transport == "hccl" or any(not ipaddress.ip_address(i).is_loopback for i in (self.p_ip, self.d_ip, self.api_host)):
                raise ValueError("Fixture mode requires loopback addresses and TCP or Gloo")
        elif self.p_ip == self.d_ip or any(ipaddress.ip_address(i).is_loopback for i in (self.p_ip, self.d_ip)):
            raise ValueError("Native P and D require distinct reachable node addresses")
        if self.api_host != "0.0.0.0":
            address(self.api_host)
        if not self.fixture and not (self.p_model.startswith("/") and self.d_model.startswith("/")):
            raise ValueError("Use an absolute model path on each Linux host")
        if not isinstance(self.secret, str) or len(self.secret) < 16 or not self.secret.isascii() or not self.secret.isprintable():
            raise ValueError("Invalid shared credential")
        if not self.revision or self.revision.startswith("-"):
            raise ValueError("Supply a deployment revision")
        if type(self.host_mb) is not int or self.host_mb < 0:
            raise ValueError("Rank-local Host budget must be a nonnegative integer")
        for value in (self.startup_timeout, self.request_timeout, self.kv_timeout, self.stage_mb, self.kv_shared_mb):
            if type(value) is not int or value <= 0:
                raise ValueError("Deployment limits must be positive integers")
        ports = [self.api_port, self.p_port, self.d_port, self.control_port, *range(self.kv_port, self.kv_port + self.dp)]
        ports.extend(range(self.fabric_port, self.fabric_port + self.dp))
        if any(type(p) is not int or not 1 <= p <= 65535 for p in ports) or len(ports) != len(set(ports)):
            raise ValueError("Overlapping or invalid service ports")
        return self

    def save(self, path: Path) -> None:
        self.validate()
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf8") as stream:
            json.dump(asdict(self), stream, ensure_ascii=False, indent=2)
            stream.write("\n")

    @classmethod
    def load(cls, path: Path) -> Pair:
        if os.name == "posix" and stat.S_IMODE(path.stat().st_mode) & 0o077:
            raise ValueError(f"Shared secret file is not private. Restrict permissions with chmod 600 {path}")
        data = json.loads(path.read_text(encoding="utf8"))
        if not isinstance(data, dict) or "secret" not in data or "version" not in data:
            raise ValueError("Expected a deployment file generated with pair init")
        return cls(**data).validate()

    @property
    def url(self) -> str:
        host = "127.0.0.1" if self.api_host == "0.0.0.0" else self.api_host
        return f"http://{host}:{self.api_port}"

    def device_budget(self, prefill: bool) -> int:
        if self.fixture:
            return 0
        return self.device_mb if self.device_mb is not None else PROFILES[self.profile][3 if prefill else 4]

    def flags(self, role: str) -> list[str]:
        context, p_slots, d_slots, *_ = PROFILES[self.profile]
        p = role == "prefill"
        args = {
            "role": role,
            "backend": "fixture" if self.fixture else "native",
            "accelerator": "ascend",
            "model-dir": self.p_model if p else self.d_model,
            "revision": self.revision,
            "dp": self.dp,
            "ep": self.dp,
            "cp": 1,
            "max-model-len": context,
            "max-num-seqs": p_slots if p else d_slots,
            "batch-tokens": 32768 if p else 16384,
            "memory-fraction": 0.80 if p else 0.72,
            "kv-device-mb": self.device_budget(p),
            "kv-host-mb": self.host_mb,
            "kv-stage-mb": self.stage_mb,
            "kv-transport": self.transport,
            "kv-port": self.kv_port,
            "kv-fabric-port": self.fabric_port,
            "kv-timeout": self.kv_timeout,
            "timeout": self.request_timeout,
            "startup-timeout": self.startup_timeout,
        }
        if role == "proxy":
            args.update(host=self.api_host, port=self.api_port)
            args["prefill-url"] = f"http://{self.p_ip}:{self.p_port}"
            args["decode-url"] = f"http://{self.d_ip}:{self.d_port}"
            if self.responses_db:
                args["responses-db"] = self.responses_db
            if self.responses_url:
                args["responses-url"] = self.responses_url
        elif p:
            args.update(host=self.p_ip, port=self.p_port)
            args["kv-bind"] = self.p_ip
        elif role == "normal":
            args.update(host="127.0.0.1", **{"batch-tokens": 32768, "kv-device-mb": 0})
        elif role == "decode":
            args.update(host=self.d_ip, port=self.d_port)
            args["kv-host"] = self.p_ip
        else:
            raise ValueError("Unknown role")
        if self.kv_shared_dir and role in ("prefill", "decode"):
            args.update({"kv-shared-dir": self.kv_shared_dir, "kv-shared-mb": self.kv_shared_mb})
        flags = [part for key, value in args.items() for part in ("--" + key, str(value))]
        flags.append("--kv-zero-bounce" if self.zero_bounce and role != "normal" else "--no-kv-zero-bounce")
        if role != "proxy" and self.hash_weights:
            flags.append("--hash-weights")
        return flags

    def env(self, role: str) -> dict[str, str]:
        d = role == "decode"
        graph, varlen = PROFILES[self.profile][-2:]
        env = dict(os.environ)
        if role != "proxy":
            env.pop("DEEPINFER_API_KEY", None)
            env.pop("DEEPINFER_RESPONSES_SECRET", None)
        env.update(
            DEEPINFER_PD_SECRET=self.secret,
            DEEPINFER_ACCELERATOR="ascend",
            DEEPINFER_USE_NEXTN_DECODE="5",
            DEEPINFER_ENFORCE_EAGER=str(int(not (graph and d))),
            DEEPINFER_ENABLE_MTP_VARLEN=str(int(varlen and d)),
            DEEPINFER_ZERO_OVERHEAD_SCHEDULING=str(int(self.decode_zos and d)),
            DEEPINFER_ENGRAM_HOST_LOOKUP=str(int(self.host_engram and role != "proxy")),
            DEEPINFER_ENGRAM_HOST_WORKERS=str(self.engram_workers),
            PD_HCCL_ZERO_BOUNCE=str(int(self.zero_bounce and role in ("prefill", "decode"))),
            DEEPINFER_PREFILL_STORE_EXTRA_STATE="0",
            DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off",
            DEEPINFER_BATCH_INVARIANT="1",
            DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL="0",
            DEEPINFER_FORCE_LOAD_BALANCE="0",
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=os.getenv("DI_LOCAL_MASTER_PORT", "23533" if d else "23333"),
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            PYTHONUNBUFFERED="1",
        )
        env.setdefault("OMP_NUM_THREADS", "1")
        return env

    def ports(self, node: str) -> list[tuple[str, int]]:
        if node == "p":
            ports = [(self.p_ip, self.p_port)]
            ports.extend((self.p_ip, self.kv_port + rank) for rank in range(self.dp))
            if self.transport != "tcp":
                ports.extend((self.p_ip, self.fabric_port + rank) for rank in range(self.dp))
        else:
            ports = [(self.d_ip, self.d_port), (self.api_host, self.api_port)]
        if not self.fixture:
            port = int(self.env("prefill" if node == "p" else "decode")["MASTER_PORT"]) - 50
            if not 1 <= port <= 65535:
                raise ValueError("Invalid DI_LOCAL_MASTER_PORT")
            ports.append(("127.0.0.1", port))
        return ports


def cmd(module: str, *flags: str) -> list[str]:
    return [sys.executable, "-m", "serving" + ("." + module if module else ""), *flags]


def _stop_child(child: subprocess.Popen, grace: int = 40, marker: Path | None = None) -> None:
    # Children own a new POSIX session. Give the service a chance to drain
    # requests and release distributed groups before reaping orphan workers.
    if child.poll() is None:
        if marker is not None:
            # Windows terminate() bypasses ASGI lifespan shutdown. A private
            # marker lets the server drain requests and workers first.
            marker.touch()
        else:
            child.terminate()
        try:
            child.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    if os.name == "posix":
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)


def preflight(cfg: Pair, node: str, stopped: Callable[[], bool] = lambda: False) -> None:
    with contextlib.ExitStack() as stack:
        for host, port in cfg.ports(node):
            try:
                listener = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
                if sys.platform != "win32":
                    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind((host, port))
                listener.listen()
            except OSError as exc:
                raise RuntimeError(f"Cannot bind {host}:{port} on {node} · {exc}") from exc
    for role in ["prefill"] if node == "p" else ["proxy", "decode"]:
        if stopped():
            return
        print(f"Checking {role} · {cfg.profile} · {cfg.transport} · DP{cfg.dp}", flush=True)
        command = cmd("doctor", *cfg.flags(role))
        child = subprocess.Popen(command, env=cfg.env(role), start_new_session=os.name == "posix")
        try:
            deadline = time.monotonic() + cfg.startup_timeout
            while child.poll() is None:
                if stopped():
                    return
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(command, cfg.startup_timeout)
                time.sleep(0.2)
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, command)
        finally:
            _stop_child(child, 5)


def supervise(cfg: Pair, node: str, stop_file: Path | None = None) -> None:
    """One foreground process per host. Never adopt or kill a pre-existing service."""
    import httpx

    if stop_file and stop_file.exists():
        raise ValueError("Stop marker already exists")
    roles = ["prefill"] if node == "p" else ["decode", "proxy"]
    endpoints = {"prefill": f"http://{cfg.p_ip}:{cfg.p_port}", "decode": f"http://{cfg.d_ip}:{cfg.d_port}", "proxy": cfg.url}
    children = {}
    stop = False

    def stopping(*_: object) -> None:
        nonlocal stop
        stop = True

    def stopped() -> bool:
        return stop or bool(stop_file and stop_file.exists())

    def healthy(role: str, client: httpx.Client) -> bool:
        try:
            response = client.get(endpoints[role] + "/ready")
            body = response.json()
            return response.is_success and (body.get("status") == "ready" if role == "proxy" else body.get("ready") is True)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return False

    control = tempfile.TemporaryDirectory(prefix="deepinfer-supervisor-") if os.name == "nt" else None
    previous = {sig: signal.signal(sig, stopping) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        preflight(cfg, node, stopped)
        for role in roles:
            if stopped():
                return
            env = cfg.env(role)
            if control:
                env["DEEPINFER_SUPERVISOR_MARKER"] = str(Path(control.name) / role)
            children[role] = subprocess.Popen(cmd("", *cfg.flags(role)), env=env, start_new_session=os.name == "posix")
        deadline = time.monotonic() + cfg.startup_timeout
        failures = 0
        announced = False
        with httpx.Client(trust_env=False, timeout=3) as client:
            while not stopped():
                for role, child in children.items():
                    if child.poll() is not None:
                        raise RuntimeError(f"{role} exited with status {child.returncode}")
                if all(healthy(role, client) for role in roles):
                    if not announced:
                        print(f"READY · {'fixture' if cfg.fixture else 'native'} · {endpoints[roles[-1]]}", flush=True)
                    announced = True
                    failures = 0
                elif not announced and time.monotonic() > deadline:
                    raise RuntimeError(f"Node {node} startup timeout. Inspect P/D logs, addresses and deployment file")
                elif announced:
                    failures += 1
                    if failures >= 15:
                        raise RuntimeError(f"Node {node} lost readiness for 15 checks")
                time.sleep(2 if announced else 1)
    finally:
        for role, child in reversed(list(children.items())):
            _stop_child(child, marker=Path(control.name) / role if control else None)
        if control:
            control.cleanup()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def run(opts: argparse.Namespace) -> None:
    path = Path(opts.config)
    if opts.action == "init":
        args = vars(opts).copy()
        for key in ("config", "action", "model_dir"):
            del args[key]
        args.update(p_model=opts.p_model or opts.model_dir, d_model=opts.d_model or opts.model_dir)
        cfg = Pair(**args)
        cfg.save(path)
        print(f"Created {path} · private file. Copy it securely to the other host and keep mode 0600.")
        return
    cfg = Pair.load(path)
    if opts.action == "plan":
        for role in ("prefill", "decode", "proxy"):
            env = cfg.env(role)
            print(
                f"{role} · eager={env['DEEPINFER_ENFORCE_EAGER']} varlen={env['DEEPINFER_ENABLE_MTP_VARLEN']} "
                f"zos={env['DEEPINFER_ZERO_OVERHEAD_SCHEDULING']} host_engram={env['DEEPINFER_ENGRAM_HOST_LOOKUP']} "
                f"workers={cfg.engram_workers}"
            )
            print(" ".join(cfg.flags(role)))
        print("P binds", cfg.ports("p"), "D binds", cfg.ports("d"), "probe control", cfg.control_port)
    elif opts.action == "check":
        preflight(cfg, opts.node)
    elif opts.action == "link":
        n = opts.pairs if opts.pairs is not None else cfg.dp
        if not 1 <= n <= cfg.dp:
            raise ValueError("Pair count exceeds node size")
        command = cmd(
            "kv_link",
            "--role",
            "send" if opts.node == "p" else "recv",
            "--host",
            cfg.p_ip,
            "--transport",
            cfg.transport,
            "--dp",
            str(n),
            "--kv-port",
            str(cfg.kv_port),
            "--kv-fabric-port",
            str(cfg.fabric_port),
            "--control-port",
            str(cfg.control_port),
            "--timeout",
            str(cfg.kv_timeout),
        )
        if cfg.zero_bounce:
            command.append("--zero-bounce")
        subprocess.run(command, env=cfg.env("prefill" if opts.node == "p" else "decode"), check=True)
    elif opts.action == "up":
        supervise(cfg, opts.node, opts.stop_file)
    elif opts.action in ("record", "compare"):
        if cfg.fixture:
            raise ValueError("Parity requires a native model on D")
        role = "normal" if opts.action == "record" else "proxy"
        args = cfg.flags(role)
        if opts.action == "compare":
            args.append("--require-cache")
            if cfg.decode_zos:
                args.append("--require-zos")
            if getattr(opts, "cancel_race", False):
                if not cfg.decode_zos:
                    raise ValueError("--cancel-race needs a deployment created with --decode-zos")
                args.append("--cancel-race")
        subprocess.run(
            cmd("tests.test_native_pd_parity", opts.action, opts.baseline, *args),
            env=cfg.env(role),
            check=True,
        )
    else:
        import asyncio

        os.environ.update(cfg.env("proxy"))
        from .pair_check import check

        asyncio.run(check(cfg, opts.action == "accept", opts.report, opts.advanced))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    for action in ("init", "plan", "check", "link", "up", "status", "accept", "record", "compare"):
        p = modes.add_parser(action)
        p.add_argument("-c", "--config", default="pd950.json")
        if action == "init":
            p.add_argument("--p-ip", required=True)
            p.add_argument("--d-ip", required=True)
            p.add_argument("--model-dir", default="/models/DeepSeek-V4.1-Flash-1017")
            p.add_argument("--p-model")
            p.add_argument("--d-model")
            p.add_argument("--revision", default=MODEL)
            p.add_argument("--profile", choices=PROFILES, default="safe")
            p.add_argument("--transport", choices=["tcp", "gloo", "hccl"], default="tcp")
            p.add_argument("--api-host", default="127.0.0.1")
            p.add_argument("--hash-weights", action="store_true")
            p.add_argument("--zero-bounce", "--kv-zero-bounce", action="store_true", help="Direct HCCL KV on both hosts")
            p.add_argument("--device-mb", type=int, help="Override reusable HBM per rank on both hosts")
            p.add_argument("--kv-shared-dir", default="", help="Shared node-local cache parent (use tmpfs)")
            p.add_argument("--decode-zos", action="store_true", help="Enable overlapped D scheduling")
            p.add_argument("--host-engram", action="store_true", help="Use mapped Engram weights with parallel lookups")
            p.add_argument("--responses-db", default="", help="Path to persistent Responses database on the gateway")
            p.add_argument("--responses-url", default="", help="Optional private Responses hub HTTP(S) origin")
            p.add_argument("--fixture", action="store_true", help="Loopback test only")
            for key in (
                "dp",
                "api_port",
                "p_port",
                "d_port",
                "kv_port",
                "fabric_port",
                "control_port",
                "startup_timeout",
                "request_timeout",
                "kv_timeout",
                "stage_mb",
                "host_mb",
                "kv_shared_mb",
                "engram_workers",
            ):
                p.add_argument("--" + key.replace("_", "-"), type=int, default=getattr(Pair, key))
        if action in ("check", "link", "up"):
            p.add_argument("node", choices=("p", "d"))
        if action == "up":
            p.add_argument("--stop-file", type=Path, help="Shut this host down when this marker appears")
        if action in ("record", "compare"):
            p.add_argument("baseline", help="Local NORMAL reference file on D (record before start, compare after)")
        if action == "compare":
            p.add_argument("--cancel-race", action="store_true", help="Also exercise overlapping cancellation on decode ZOS")
        if action == "link":
            p.add_argument("--pairs", type=int)
        if action in ("status", "accept"):
            p.add_argument("--report", help="Write a new JSON file")
        if action == "accept":
            p.add_argument("--advanced", action="store_true", help="Include native regex, scores, strict tool and vision checks")
        if action == "status":
            p.set_defaults(advanced=False)
    try:
        run(parser.parse_args())
    except (ValueError, OSError, RuntimeError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        print(f"[FAIL] {type(exc).__name__} · {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
