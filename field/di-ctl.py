#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Atlas 850E 单机 8 卡与双机 1P1D 的 Linux 宿主机工具。"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import platform
import re
import secrets
import shlex
import socket
import stat
import subprocess
import sys
import tarfile
import time
from pathlib import Path, PurePosixPath

IMAGE = "deepinfer-online:0.2.0-a5"
CTR_IMAGE = "docker.io/library/" + IMAGE
ARCHIVE = "deepinfer-online-0.2.0-a5-linux-arm64.tar"
ENTRY = "/opt/di-release/entry.sh"
LABEL = "io.deepinfer.a5.managed"
PROFILES = ("chat", "long", "long-eplb", "prefill")
CONTROL = ("logs", "status", "stop")
JOBS = ("check", "prepare", "test", "udma", "serve", "pair")
PAIR_PATH = "/run/di/pair.json"
REQUIRED = [f"/dev/davinci{i}" for i in range(8)] + ["/dev/ummu/tid"]
OPTIONAL = [
    "/dev/davinci_manager",
    "/dev/hisi_hdc",
    "/dev/devmm_svm",
    "/dev/hisi_soc_cache_mgmt",
    "/dev/ubagg",
    "/dev/migvm_queue_mem",
    "/dev/ubmempfd",
]
DRIVER = "/usr/local/Ascend/driver"
QUEUE = "/var/queue_schedule"
LIBS = [
    "/usr/local/dcmi",
    "/etc/ascend_install.info",
    "/etc/hccn.conf",
    "/etc/hccl_rootinfo.json",
    "/usr/lib64/urma",
    "/usr/lib64/liburma.so.0",
    "/usr/lib64/liburma_common.so.0",
    "/usr/lib64/libhrn5-rdmav34.so",
    "/etc/libibverbs.d/hrn5.driver",
]


def valid_path(path: str) -> bool:
    p = PurePosixPath(path)
    return p.is_absolute() and len(p.parts) > 1 and ".." not in p.parts and not any(c in path for c in ',:\n\r"')


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)

    def common(t: argparse.ArgumentParser, root: bool) -> None:
        t.add_argument("--engine", choices=("docker", "ctr"), default="docker" if root else argparse.SUPPRESS)
        t.add_argument("--namespace", default="deepinfer" if root else argparse.SUPPRESS, help="ctr 命名空间")
        t.add_argument("--name", default="di-a5" if root else argparse.SUPPRESS)
        t.add_argument(
            "--dry-run",
            action="store_true",
            default=False if root else argparse.SUPPRESS,
            help="预览命令，不执行外部程序",
        )

    common(p, True)
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("load", "version", *JOBS, *CONTROL):
        t = sub.add_parser(name, allow_abbrev=False)
        common(t, False)
        if name == "load":
            t.add_argument("--archive", required=True, help="单个 tar 文件或包含本版本归档的目录")
            t.add_argument("--sha256", help="默认读取同名 .sha256")
        if name == "pair":
            modes = t.add_subparsers(dest="mode", required=True)
            for mode in ("init", "plan", "check", "link", "up", "p", "d", "status", "accept", "record", "compare"):
                m = modes.add_parser(mode, allow_abbrev=False)
                common(m, False)
                m.add_argument("--config", required=True, help="宿主机共享 0600 配置的绝对路径")
                if mode == "init":
                    m.add_argument("--p-ip", required=True)
                    m.add_argument("--d-ip", required=True)
                    m.add_argument("--transport", choices=("tcp", "gloo", "hccl"), default="tcp")
                    m.add_argument("--profile", choices=("safe", "long", "article"), default="safe")
                    for flag in ("zero-bounce", "host-engram", "decode-zos", "hash-weights"):
                        m.add_argument("--" + flag, action="store_true")
                    for field, default in (
                        ("api-port", 8000),
                        ("kv-timeout", 180),
                        ("startup-timeout", 3600),
                        ("request-timeout", 600),
                        ("device-mb", None),
                        ("engram-workers", 2),
                    ):
                        m.add_argument("--" + field, type=int, default=default)
                    continue
                if mode in ("check", "link", "up"):
                    m.add_argument("node", choices=("p", "d"))
                if mode == "link":
                    m.add_argument("--pairs", type=int, choices=range(1, 9))
                if mode in ("status", "accept"):
                    m.add_argument("--report", help="写到状态目录内的新 JSON 文件名")
                if mode == "accept":
                    m.add_argument("--advanced", action="store_true")
                if mode in ("record", "compare"):
                    m.add_argument("--baseline", default="normal.json", help="状态目录内的基线文件名")
                if mode == "compare":
                    m.add_argument("--cancel-race", action="store_true")
                m.add_argument("--state", default="/var/lib/di-a5")
                m.add_argument("--model-dir", required=mode not in ("plan", "link"))
                m.add_argument("--ai-cores", choices=("auto", "28", "32"), default=os.getenv("DI_AI_CORES", "auto"))
                m.add_argument("--nic", help="本节点控制网卡，传给 HCCL 和 Gloo")
                m.add_argument("--shmem-wheel")
            continue
        if name in JOBS or name == "logs":
            t.add_argument("--state", default="/var/lib/di-a5", help="宿主机持久化的 build、JIT 与日志路径")
        if name in JOBS:
            t.add_argument("--model-dir", required=True, help="宿主机上的 DeepSeek-V4.1-Flash-1017 权重目录")
            t.add_argument("--ai-cores", choices=("auto", "28", "32"), default=os.getenv("DI_AI_CORES", "auto"))
            t.add_argument("--shmem-wheel", help="只读挂载主机的 CANN SHMEM wheel")
        if name == "serve":
            t.add_argument("profile", choices=PROFILES)
        if name == "logs":
            t.add_argument("--tail", type=int, default=160)
            t.add_argument("--follow", action="store_true")
    a = p.parse_args(argv)
    if a.action == "pair":
        if not valid_path(a.config):
            p.error("请用 Linux 绝对路径指定 --config")
        if a.mode == "init":
            if a.zero_bounce and (a.transport != "hccl" or (a.device_mb or 0) < 1):
                p.error("直传需要 --transport hccl 及正数 --device-mb")
            if a.device_mb is not None and a.device_mb < 0:
                p.error("设备缓存不可为负数")
            if (
                min(a.kv_timeout, a.startup_timeout, a.request_timeout) < 1
                or not 1 <= a.engram_workers <= 8
                or not 1 <= a.api_port <= 65535
                or a.api_port in (8100, 8200, 19900, *range(19700, 19708), *range(19800, 19808))
            ):
                p.error("无效超时、工作线程或端口")
            return a
        if a.mode in ("p", "d"):
            a.node = a.mode
            a.mode = "up"
        if not hasattr(a, "node"):
            a.node = "d"
        if a.nic is not None and not re.fullmatch("[A-Za-z0-9_][A-Za-z0-9_.-]{0,14}", a.nic):
            p.error("请使用本机网卡名")
        for filename in (getattr(a, "report", None), getattr(a, "baseline", None)):
            if filename is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}\.json", filename):
                p.error("请使用状态目录下的 JSON 文件名，不含路径")
        if a.mode != "up":
            a.name += "-" + a.mode
    if not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", n) for n in (a.name, a.namespace)):
        p.error("名称或命名空间无效")
    if a.action == "load" and a.sha256 is not None and not re.fullmatch("[0-9a-fA-F]{64}", a.sha256):
        p.error("SHA-256 格式错误")
    if hasattr(a, "state") and not valid_path(a.state):
        p.error("请指定有效的 Linux 绝对路径作为 --state")
    if a.action in JOBS:
        if a.ai_cores not in ("auto", "28", "32"):
            p.error("DI_AI_CORES 应为 auto、28 或 32")
        if (a.model_dir is not None and not valid_path(a.model_dir)) or (
            a.shmem_wheel is not None and (not valid_path(a.shmem_wheel) or not a.shmem_wheel.endswith(".whl"))
        ):
            p.error("路径必须使用 Linux 绝对路径，禁用根目录、上级目录、逗号、冒号、双引号及换行。wheel 以 .whl 结尾")
        m, s = PurePosixPath(a.model_dir or "/model"), PurePosixPath(a.state)
        if a.model_dir and (m == s or m in s.parents or s in m.parents):
            p.error("权重目录和状态目录须彼此独立")
    if a.action == "logs" and a.tail < 0:
        p.error("--tail 必须非负")
    return a


def ctr(a: argparse.Namespace) -> list[str]:
    return ["ctr", "-n", a.namespace]


def capture(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True).stdout.strip()


def execute(cmd: list[str], dry: bool) -> None:
    if dry:
        print(shlex.join(cmd))
    else:
        subprocess.run(cmd, check=True)


def verify_archive(path: Path, expected: str | None) -> None:
    if not path.is_file():
        raise ValueError("找不到镜像归档 " + str(path))
    side = Path(str(path) + ".sha256")
    if expected is None and side.is_file():
        parts = side.read_text(encoding="utf-8-sig").split()
        if not parts or not re.fullmatch("[a-fA-F0-9]{64}", parts[0]):
            raise ValueError("无效校验文件 " + str(side))
        expected = parts[0]
    if not expected:
        raise ValueError("请提供 --sha256 或把同名 .sha256 放在镜像归档旁")
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for part in iter(lambda: src.read(8 << 20), b""):
            digest.update(part)
    if digest.hexdigest() != expected.lower():
        raise ValueError("镜像归档 SHA-256 不匹配，未导入镜像")
    print("SHA-256 校验通过", flush=True)


def inspect_archive(path: Path, tags: set[str], arch: str) -> None:
    """Read metadata only. Never extract a member to the host."""
    try:
        with tarfile.open(path, "r:*") as tf:
            names = {}
            for m in tf:
                if m.name in names:
                    raise ValueError(f"镜像归档成员重名 {m.name}")
                names[m.name] = m

            def meta(name: str):
                entry = names.get(name)
                if not entry or not entry.isfile() or not 0 < entry.size <= 4 << 20:
                    raise ValueError(f"镜像缺少有效元数据 {name}")
                with tf.extractfile(entry) as stream:
                    return json.load(stream)

            manifest = meta("manifest.json")
            if not isinstance(manifest, list) or len(manifest) != 1 or not isinstance(manifest[0], dict):
                raise ValueError("仅支持单镜像 Docker 归档")
            entry = manifest[0]
            refs = entry.get("RepoTags")
            if not isinstance(refs, list) or not refs or any(not isinstance(s, str) or s not in tags for s in refs):
                raise ValueError(f"归档标签 {refs} 与预期不符，请检查机型和 --image")
            config_name = entry.get("Config")
            if not isinstance(config_name, str) or not config_name:
                raise ValueError("归档缺少镜像配置文件名")
            config = meta(config_name)
            if not isinstance(config, dict) or config.get("os") != "linux" or config.get("architecture") != arch:
                raise ValueError(f"镜像配置与 Docker 主机 linux/{arch} 不匹配")
            if "index.json" in names:
                index = meta("index.json")
                items = index.get("manifests") if isinstance(index, dict) else None
                if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
                    raise ValueError("OCI 索引只允许一份镜像清单")
                platform = items[0].get("platform")
                if platform is not None and (
                    not isinstance(platform, dict)
                    or platform.get("os") != "linux"
                    or platform.get("architecture") != arch
                ):
                    raise ValueError(f"OCI 平台与 Docker 主机 linux/{arch} 不匹配")
                annotations = items[0].get("annotations", {})
                if not isinstance(annotations, dict) or (
                    "io.containerd.image.name" in annotations
                    and annotations["io.containerd.image.name"] not in tuple(tags)
                ):
                    raise ValueError("OCI 镜像名称与预期不符")
    except (tarfile.TarError, EOFError) as exc:
        raise ValueError(f"无法解析 Docker 归档 {path}") from exc


def engine_check(a: argparse.Namespace) -> None:
    if sys.platform != "linux" or platform.machine().lower() not in ("aarch64", "arm64"):
        raise ValueError("需要 Linux arm64 的 Atlas 850E 主机，其他环境可使用 --dry-run")
    if a.engine == "docker" and capture(["docker", "info", "--format", "{{.OSType}}/{{.Architecture}}"]) not in (
        "linux/aarch64",
        "linux/arm64",
    ):
        raise ValueError("Docker 主机须为 Linux arm64")


def local_image(a: argparse.Namespace) -> str:
    if a.engine == "docker":
        if (
            not a.dry_run
            and capture(["docker", "image", "inspect", "--format", "{{.Os}}/{{.Architecture}}", IMAGE]) != "linux/arm64"
        ):
            raise ValueError("本地镜像不是 linux/arm64")
        return IMAGE
    if a.dry_run:
        return CTR_IMAGE
    refs = capture(ctr(a) + ["images", "ls", "-q"]).splitlines()
    for candidate in (CTR_IMAGE, IMAGE):
        if candidate in refs:
            return candidate
    raise ValueError("当前 containerd 命名空间没有目标镜像，请检查导入和 --namespace")


def load_image(a: argparse.Namespace) -> None:
    path = a.archive
    if Path(path).is_dir() or path.endswith("/") or (a.dry_run and PurePosixPath(path).name == "images"):
        path = str((PurePosixPath(path) if a.dry_run else Path(path)) / ARCHIVE)
    if not a.dry_run:
        verify_archive(Path(path), a.sha256)
        inspect_archive(Path(path), {IMAGE, CTR_IMAGE}, "arm64")
    else:
        print("# 实际导入前将检查归档摘要、标签及 Linux arm64 架构")
    cmd = (
        ["docker", "load", "--input"]
        if a.engine == "docker"
        else ctr(a) + ["images", "import", "--platform", "linux/arm64"]
    )
    execute(cmd + [path], a.dry_run)
    if not a.dry_run:
        print("本地镜像", local_image(a))


def pair_hosts(p: str, d: str) -> None:
    if p == d:
        raise ValueError("P 和 D 需要两个不同的主机 IPv4 地址")
    for x in (p, d):
        if not isinstance(x, str):
            raise TypeError("请输入 P/D IPv4 地址")
        ip = ipaddress.IPv4Address(x)
        if ip.is_unspecified or ip.is_multicast or ip.is_reserved or ip.is_loopback:
            raise ValueError("需要两台机器互通的主机 IP")


def pair_init(a: argparse.Namespace) -> None:
    pair_hosts(a.p_ip, a.d_ip)
    if a.dry_run:
        print(f"# 仅预览。将在 {a.config} 新建 0600 配置，P={a.p_ip} D={a.d_ip} transport={a.transport}")
        return
    if sys.platform != "linux":
        raise ValueError("请在 Linux 上创建受保护的共享配置")
    fields = (
        "p_ip",
        "d_ip",
        "transport",
        "profile",
        "zero_bounce",
        "device_mb",
        "host_engram",
        "engram_workers",
        "decode_zos",
        "api_port",
        "hash_weights",
        "kv_timeout",
        "startup_timeout",
        "request_timeout",
    )
    data = {k: getattr(a, k) for k in fields}
    data.update(version=1, secret=secrets.token_hex(32), p_model="/model", d_model="/model", api_host="127.0.0.1", dp=8)
    with os.fdopen(os.open(a.config, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print(f"已创建 {a.config}。请安全复制同一个文件到另一端，权限 0600。不要二次生成。")


def setup_pair(a: argparse.Namespace) -> None:
    path = Path(a.config)
    a.local_ip = None
    a.transport = None
    if a.dry_run and not path.is_file():
        return
    if path.is_symlink() or not path.is_file() or stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise ValueError("请提供真实配置文件，并使用 chmod 600 限制权限")
    if Path(a.state).resolve() in path.resolve().parents:
        raise ValueError("请将共享配置放到可写状态目录之外，确保只读挂载")
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("version") != 1
        or not isinstance(data.get("secret"), str)
        or len(data["secret"]) < 16
    ):
        raise ValueError("需要 pair init 创建的 1P1D 配置")
    if data.get("api_host", "127.0.0.1") != "127.0.0.1" or data.get("dp", 8) != 8 or data.get("fixture"):
        raise ValueError("只支持两端各 8 卡、API 仅监听回环的配置")
    if data.get("p_model") != "/model" or data.get("d_model") != "/model":
        raise ValueError("容器的 P/D 权重路径都必须为 /model")
    pair_hosts(data.get("p_ip"), data.get("d_ip"))
    a.transport = data.get("transport", "tcp")
    if a.transport not in ("tcp", "gloo", "hccl"):
        raise ValueError("无效传输配置")
    if a.mode in ("check", "link", "up", "record"):
        a.local_ip = data[a.node + "_ip"]
        if not a.dry_run:
            if a.nic:
                socket.if_nametoindex(a.nic)
            with socket.socket() as sock:
                sock.bind((a.local_ip, 0))


def uses_npu(a: argparse.Namespace) -> bool:
    if a.action != "pair":
        return a.action in JOBS
    if a.mode == "link":
        return getattr(a, "transport", None) in (None, "hccl")
    return a.mode in ("check", "up", "record")


def pair_args(a: argparse.Namespace) -> list[str]:
    out = [a.mode]
    if a.mode in ("check", "up", "link"):
        out.append(a.node)
    if a.mode in ("compare", "record"):
        out.append("/state/" + a.baseline)
    out += ["--config", PAIR_PATH]
    if getattr(a, "pairs", None):
        out += ["--pairs", str(a.pairs)]
    if getattr(a, "report", None):
        out += ["--report", "/state/" + a.report]
    if getattr(a, "advanced", False):
        out.append("--advanced")
    if getattr(a, "cancel_race", False):
        out.append("--cancel-race")
    return out


def check_host(a: argparse.Namespace) -> None:
    if a.action not in JOBS:
        return
    if uses_npu(a):
        for path in REQUIRED:
            if not Path(path).is_char_device():
                raise ValueError("缺少设备 " + path)
        for path in (DRIVER, QUEUE):
            if not Path(path).is_dir():
                raise ValueError("缺少驱动或队列目录 " + path)
    model = Path(a.model_dir).resolve(strict=True) if a.model_dir else None
    state = Path(a.state).resolve()
    if len(state.parts) < 2 or (
        model is not None
        and (model == state or model in state.parents or state in model.parents or len(model.parts) < 2)
    ):
        raise ValueError("实际挂载路径重叠或指向根目录")
    if model is not None:
        for filename in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
            if not (model / filename).is_file():
                raise ValueError("模型目录缺少 " + filename)
    if a.shmem_wheel and not Path(a.shmem_wheel).is_file():
        raise ValueError("未找到 --shmem-wheel 文件")
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not os.access(state, os.W_OK):
        raise ValueError("状态目录不可写")


def host_resources(a: argparse.Namespace) -> tuple[list[str], list[tuple[str, str, bool]]]:
    mounts = [(a.state, "/state", False)]
    if a.model_dir:
        mounts.append((a.model_dir, "/model", True))
    if a.action == "pair":
        mounts.append((a.config, PAIR_PATH, True))
    if not uses_npu(a):
        return [], mounts
    devices = REQUIRED.copy()
    extras = OPTIONAL.copy()
    for directory in ("/dev/ubcore", "/dev/uburma", "/dev/infiniband"):
        extras.extend(str(node) for node in Path(directory).glob("*"))
    devices += sorted(n for n in extras if Path(n).is_char_device())
    mounts += [(DRIVER, DRIVER, True), (QUEUE, QUEUE, False)]
    optional = LIBS.copy()
    if a.engine == "ctr":
        optional += ["/etc/hosts", "/etc/resolv.conf"]
    mounts += [(path, path, True) for path in optional if Path(path).exists()]
    if a.shmem_wheel:
        mounts.append((a.shmem_wheel, "/offline/cann_shmem.whl", True))
    return devices, mounts


def run_cmd(a: argparse.Namespace, ref: str) -> list[str]:
    docker = a.engine == "docker"
    cmd = ["docker", "run", "--pull=never", "--name", a.name] if docker else ctr(a) + ["run"]
    cmd += ["--label", f"{LABEL}=v1.{a.name}"]
    cmd.append("--detach" if a.action == "serve" or (a.action == "pair" and a.mode == "up") else "--rm")
    if a.action in JOBS:
        if docker:
            cmd += ["--network=host", "--shm-size=160g", "--stop-timeout=330", "--workdir", "/di/DeepInfer"]
        else:
            cmd += ["--net-host", "--mount", "type=tmpfs,src=tmpfs,dst=/dev/shm,options=size=160g:mode=1777"]
        if uses_npu(a):
            cmd += ["--cap-add", "CAP_IPC_LOCK", "--cap-add", "CAP_SYS_NICE"]
        if a.action == "pair":
            if a.mode == "up":
                # Publish eager Host Engram counters in the per-rank P/D reports.
                cmd += ["--env", "DEEPINFER_SERVE_TIMING=1"]
            if getattr(a, "local_ip", None):
                cmd += ["--env", "HCCL_IF_IP=" + a.local_ip]
            if a.nic:
                cmd += ["--env", "HCCL_SOCKET_IFNAME=" + a.nic, "--env", "GLOO_SOCKET_IFNAME=" + a.nic]
        for v in ("DEEPINFER_ACCELERATOR=ascend", "OMP_NUM_THREADS=1", f"DI_AI_CORES={a.ai_cores}"):
            cmd += ["--env", v]
        devices, mounts = host_resources(a)
        for d in devices:
            cmd += ["--device", d]
        for src, dest, read_only in mounts:
            bind = f"type=bind,src={src},dst={dest}"
            if docker:
                bind += ",readonly" if read_only else ""
            else:
                bind += ",options=rbind:" + ("ro" if read_only else "rw")
            cmd += ["--mount", bind]
    cmd += ["--entrypoint", ENTRY, ref] if docker else [ref, a.name, ENTRY]
    cmd.append(a.action)
    if a.action == "serve":
        cmd.append(a.profile)
    if a.action == "pair":
        cmd += pair_args(a)
    return cmd


def ctr_owner(a: argparse.Namespace) -> str:
    cmd = ctr(a) + ["containers", "info", a.name]
    if a.dry_run:
        print(shlex.join(cmd))
        return "preview"
    data = json.loads(capture(cmd))
    labels = data.get("Labels", data.get("labels")) or {}
    if labels.get(LABEL) != "v1." + a.name:
        raise ValueError("容器缺少本工具的归属标签，已停止操作")
    return str(data.get("CreatedAt", data.get("created_at", data.get("createdAt", ""))))


def ctr_state(a: argparse.Namespace) -> str:
    cmd = ctr(a) + ["tasks", "ls"]
    if a.dry_run:
        print(shlex.join(cmd))
        return "RUNNING"
    for row in capture(cmd).splitlines():
        fields = row.split()
        if len(fields) >= 3 and fields[0] == a.name:
            return fields[2].upper()
    return "ABSENT"


def ctr_control(a: argparse.Namespace) -> None:
    created = ctr_owner(a)
    state = ctr_state(a)
    if a.action == "status":
        if not a.dry_run:
            print(a.name, state)
        return
    if a.action == "logs":
        logs(a)
        return

    def same() -> None:
        if not a.dry_run and created != ctr_owner(a):
            raise ValueError("检测到同名容器被替换，停止清理")

    if state == "RUNNING":
        same()
        execute(ctr(a) + ["tasks", "kill", "--signal", "SIGTERM", a.name], a.dry_run)
        if a.dry_run:
            print("# 等待最多 330 秒，确认任务已退出才清理")
            state = "STOPPED"
        else:
            deadline = time.monotonic() + 330
            while state == "RUNNING" and time.monotonic() < deadline:
                time.sleep(1)
                state = ctr_state(a)
    if state == "STOPPED":
        same()
        execute(ctr(a) + ["tasks", "delete", a.name], a.dry_run)
    elif state != "ABSENT":
        raise ValueError(f"任务状态为 {state}，未删除容器。请检查日志和 NPU")
    same()
    execute(ctr(a) + ["containers", "delete", a.name], a.dry_run)


def logs(a: argparse.Namespace) -> None:
    cmd = ["tail", "-n", str(a.tail)]
    if a.follow:
        cmd += ["-F"]
    execute(cmd + [str(PurePosixPath(a.state) / "logs/server.log")], a.dry_run)


def docker_control(a: argparse.Namespace) -> None:
    cmd = ["docker", "container", "inspect", "--format", '{{index .Config.Labels "' + LABEL + '"}} {{.Id}}', a.name]
    if a.dry_run:
        print(shlex.join(cmd))
        cid = "<verified-id>"
    else:
        owner, _, cid = capture(cmd).partition(" ")
        if owner != "v1." + a.name or not re.fullmatch("[0-9a-f]{64}", cid):
            raise ValueError("容器缺少本工具的归属标签，已停止操作")
    if a.action == "status":
        execute(
            [
                "docker",
                "container",
                "inspect",
                "--format",
                "{{.Name}} {{.Config.Image}} {{.State.Status}} exit={{.State.ExitCode}}",
                cid,
            ],
            a.dry_run,
        )
    elif a.action == "logs":
        logs(a)
    else:
        execute(["docker", "stop", "--time", "330", cid], a.dry_run)
        execute(["docker", "rm", cid], a.dry_run)


def main(argv: list[str] | None = None) -> int:
    a = parse(argv)
    try:
        if a.action == "pair":
            if a.mode == "init":
                pair_init(a)
                return 0
            setup_pair(a)
        if not a.dry_run:
            engine_check(a)
        if a.action == "load":
            load_image(a)
        elif a.action in CONTROL:
            if a.engine == "docker":
                docker_control(a)
            else:
                ctr_control(a)
        else:
            image = local_image(a)
            if not a.dry_run:
                check_host(a)
            else:
                if a.action in JOBS:
                    print("# 预览只列出本机探测到的可选设备。运行时按宿主机实际节点补齐")
            execute(run_cmd(a, image), a.dry_run)
    except subprocess.CalledProcessError as exc:
        print(f"命令失败，退出码 {exc.returncode}", file=sys.stderr)
        return exc.returncode
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"部署失败。{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
