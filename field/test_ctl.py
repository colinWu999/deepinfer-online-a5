# SPDX-License-Identifier: Apache-2.0
"""Host-only regression tests. Every subprocess is intercepted; no container engine is used."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import shlex
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

SCRIPT = Path(__file__).with_name("di-ctl.py")
SPEC = importlib.util.spec_from_file_location("di_ctl", SCRIPT)
ctl = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ctl)

IMAGE = ctl.IMAGE
ID = "f" * 64
MODEL = ["--model-dir", "/weights/DeepSeek V4.1"]
LABEL_INFO = json.dumps({"Labels": {ctl.LABEL: "v1.di-a5"}, "CreatedAt": "t1"})


def write_archive(
    path: Path, tag: str = IMAGE, arch: str = "arm64", system: str = "linux", *, extra: dict | None = None
) -> None:
    entries = {
        "manifest.json": [{"RepoTags": [tag], "Config": "config.json"}],
        "config.json": {"architecture": arch, "os": system},
    }
    entries.update(extra or {})
    with tarfile.open(path, "w:gz" if path.suffix == ".gz" else "w") as writer:
        for name, obj in entries.items():
            data = json.dumps(obj).encode()
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            writer.addfile(entry, io.BytesIO(data))
    Path(str(path) + ".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "  " + path.name)


class TestCtl(unittest.TestCase):
    def setUp(self) -> None:
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.run = stack.enter_context(
            patch.object(ctl.subprocess, "run", side_effect=AssertionError("unexpected Docker call"))
        )
        stack.enter_context(patch.object(ctl.sys, "platform", "linux"))
        stack.enter_context(patch.object(ctl.platform, "machine", return_value="aarch64"))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        self.out = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def preview(self, *argv: str) -> list[str]:
        self.out.seek(0)
        self.out.truncate()
        self.assertEqual(ctl.main([*argv, "--dry-run"]), 0)
        self.run.assert_not_called()
        return shlex.split(self.out.getvalue().strip().splitlines()[-1])

    def test_py39_syntax(self) -> None:
        ast.parse(SCRIPT.read_text(encoding="utf-8"), feature_version=(3, 9))

    def test_actions(self) -> None:
        for engine in ("docker", "ctr"):
            for action in ("version", "check", "prepare", "test", "udma", "serve"):
                for profile in ctl.PROFILES if action == "serve" else ("",):
                    with self.subTest(engine=engine, action=action, profile=profile):
                        args = [action, profile] if profile else [action]
                        cmd = self.preview(*args, "--engine", engine, *([] if action == "version" else MODEL))
                        self.assertEqual(cmd[-len(args) :], args)
                        self.assertEqual(cmd[0], engine)
                        self.assertIn(ctl.ENTRY, cmd)
                        self.assertNotIn("--privileged", cmd)
                        self.assertEqual("--detach" in cmd, action == "serve")
                        self.assertEqual("--rm" in cmd, action != "serve")
                        self.assertEqual("--device" in cmd, action != "version")
                        self.assertEqual("--mount" in cmd, action != "version")

    def test_ctr_mounts(self) -> None:
        cmd = self.preview("serve", "long", "--engine", "ctr", *MODEL, "--state", "/data/a5")
        self.assertEqual(cmd[:4], ["ctr", "-n", "deepinfer", "run"])
        self.assertIn("type=bind,src=/weights/DeepSeek V4.1,dst=/model,options=rbind:ro", cmd)
        self.assertIn("type=bind,src=/data/a5,dst=/state,options=rbind:rw", cmd)
        self.assertIn("type=bind,src=/var/queue_schedule,dst=/var/queue_schedule,options=rbind:rw", cmd)
        self.assertIn("type=tmpfs,src=tmpfs,dst=/dev/shm,options=size=160g:mode=1777", cmd)
        self.assertFalse(any("dst=/di," in t for t in cmd))
        self.assertEqual(cmd[-5:], [ctl.CTR_IMAGE, "di-a5", ctl.ENTRY, "serve", "long"])

    def test_docker_mounts(self) -> None:
        cmd = self.preview("prepare", *MODEL, "--shmem-wheel", "/data/dep.whl", "--ai-cores", "28")
        self.assertIn("type=bind,src=/weights/DeepSeek V4.1,dst=/model,readonly", cmd)
        self.assertIn("type=bind,src=/data/dep.whl,dst=/offline/cann_shmem.whl,readonly", cmd)
        self.assertIn("type=bind,src=/var/lib/di-a5,dst=/state", cmd)
        for i in range(8):
            self.assertIn(f"/dev/davinci{i}", cmd)
        self.assertNotIn("/dev/davinci8", cmd)
        for flag in (
            "--pull=never",
            "DI_AI_CORES=28",
            "--shm-size=160g",
            "CAP_IPC_LOCK",
            "CAP_SYS_NICE",
            "/dev/ummu/tid",
            "--stop-timeout=330",
        ):
            self.assertIn(flag, cmd)
        self.assertEqual(cmd[-4:], ["--entrypoint", ctl.ENTRY, IMAGE, "prepare"])

    def test_optional_devices(self) -> None:
        with patch.object(Path, "is_char_device", return_value=True), patch.object(Path, "exists", return_value=True):
            cmd = self.preview("udma", *MODEL, "--engine", "ctr")
            for d in ctl.OPTIONAL:
                self.assertIn(d, cmd)
            self.assertIn("type=bind,src=/usr/lib64/urma,dst=/usr/lib64/urma,options=rbind:ro", cmd)

    def test_reject_invalid(self) -> None:
        for args in [
            ["serve", "other", *MODEL],
            ["check", "--model-dir", "/"],
            ["prepare", "--model-dir", "/data,src=foo"],
            ["verify", *MODEL],
            ["serve", "long"],
            ["test", *MODEL, "--state", "/weights"],
            ["test", *MODEL, "--state", "/weights/DeepSeek V4.1/tmp"],
            ["serve", "chat", *MODEL, "--ai-cores", "16"],
            ["udma", *MODEL, "--shmem-wheel", "/tmp/dep.py"],
            ["logs", "--tail", "-1"],
            ["stop", "--name", "--all"],
            ["version", "--namespace", "app/foo"],
            ["load", "--archive", "./images", "--sha256", "abc"],
        ]:
            with self.subTest(args=args), self.assertRaises(SystemExit):
                ctl.main(args)
        self.run.assert_not_called()

    def test_runtime_absent_device(self) -> None:
        with (
            patch.object(Path, "is_char_device", return_value=False),
            patch.object(ctl, "capture", return_value=ctl.CTR_IMAGE),
        ):
            self.assertEqual(ctl.main(["check", "--engine", "ctr", *MODEL]), 2)
        self.run.assert_not_called()

    def test_wrong_arch(self) -> None:
        with patch.object(ctl.platform, "machine", return_value="x86_64"):
            self.assertEqual(ctl.main(["version"]), 2)
        self.run.assert_not_called()

    def test_dry_load(self) -> None:
        cmd = self.preview("load", "--archive", "./images", "--engine", "ctr")
        self.assertEqual(
            cmd, ["ctr", "-n", "deepinfer", "images", "import", "--platform", "linux/arm64", "images/" + ctl.ARCHIVE]
        )
        self.assertEqual(
            self.preview("load", "--archive", "/data/offline.tar"), ["docker", "load", "--input", "/data/offline.tar"]
        )

    def test_valid_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ctl.ARCHIVE
            write_archive(path)
            self.run.side_effect = None
            for engine in ("docker", "ctr"):
                with (
                    self.subTest(engine=engine),
                    patch.object(
                        ctl,
                        "capture",
                        side_effect=["linux/aarch64", "linux/arm64"] if engine == "docker" else [ctl.CTR_IMAGE],
                    ),
                ):
                    self.run.reset_mock()
                    self.assertEqual(ctl.main(["load", "--engine", engine, "--archive", tmp]), 0)
                    self.assertEqual(self.run.call_count, 1)
                    self.assertEqual(self.run.call_args.args[0][-1], str(path))
                    self.assertEqual(self.run.call_args.args[0][0], engine)

    def test_wrong_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ctl.ARCHIVE
            for kwargs in (
                {"arch": "amd64"},
                {"tag": "other:tag"},
                {"extra": {"manifest.json": []}},
                {"system": "windows"},
            ):
                with self.subTest(kwargs=kwargs):
                    write_archive(path, **kwargs)
                    self.assertEqual(ctl.main(["load", "--engine", "ctr", "--archive", tmp]), 2)
            write_archive(path)
            self.assertEqual(ctl.main(["load", "--engine", "ctr", "--archive", tmp, "--sha256", "0" * 64]), 2)
        self.run.assert_not_called()

    def test_ctr_stop(self) -> None:
        running = "di-a5 500 RUNNING"
        stopped = "di-a5 500 STOPPED"
        self.run.side_effect = None
        with (
            patch.object(
                ctl, "capture", side_effect=[LABEL_INFO, running, LABEL_INFO, stopped, LABEL_INFO, LABEL_INFO]
            ),
            patch.object(ctl.time, "sleep"),
        ):
            self.assertEqual(ctl.main(["stop", "--engine", "ctr"]), 0)
            self.assertEqual(self.run.call_count, 3)
            self.assertEqual(self.run.call_args_list[0].args[0][-5:], ["tasks", "kill", "--signal", "SIGTERM", "di-a5"])
            self.assertEqual(self.run.call_args_list[-1].args[0][-3:], ["containers", "delete", "di-a5"])

    def test_ctr_stop_replacement(self) -> None:
        with patch.object(
            ctl, "capture", side_effect=[LABEL_INFO, "di-a5 500 RUNNING", LABEL_INFO.replace("t1", "t2")]
        ):
            self.assertEqual(ctl.main(["stop", "--engine", "ctr"]), 2)
        self.run.assert_not_called()

    def test_ctr_timeout(self) -> None:
        self.run.side_effect = None
        with (
            patch.object(ctl, "capture", side_effect=[LABEL_INFO, "di-a5 500 RUNNING", LABEL_INFO]),
            patch.object(ctl.time, "monotonic", side_effect=[0, 331]),
        ):
            self.assertEqual(ctl.main(["stop", "--engine", "ctr"]), 2)
        self.assertEqual(self.run.call_count, 1)

    def test_foreign_owner(self) -> None:
        for engine in ("docker", "ctr"):
            with self.subTest(engine=engine), patch.object(ctl, "capture", return_value="{}"):
                self.assertNotEqual(ctl.main(["stop", "--engine", engine]), 0)
        self.run.assert_not_called()

    def test_logs(self) -> None:
        cmd = self.preview("logs", "--engine", "ctr", "--state", "/data/run", "--tail", "50", "--follow")
        self.assertEqual(cmd, ["tail", "-n", "50", "-F", "/data/run/logs/server.log"])

    def test_docker_stop(self) -> None:
        self.run.side_effect = None
        with patch.object(ctl, "capture", side_effect=["linux/arm64", "v1.di-a5 " + ID]):
            self.assertEqual(ctl.main(["stop"]), 0)
            self.assertEqual(
                self.run.call_args_list,
                [call(["docker", "stop", "--time", "330", ID], check=True), call(["docker", "rm", ID], check=True)],
            )

    def test_error_code(self) -> None:
        self.run.side_effect = subprocess.CalledProcessError(9, ["ctr", "run"])
        with patch.object(ctl, "capture", return_value=ctl.CTR_IMAGE):
            self.assertEqual(ctl.main(["version", "--engine", "ctr"]), 9)

    def test_pair_up(self) -> None:
        for engine in ("ctr", "docker"):
            for node in ("p", "d"):
                cmd = self.preview(
                    "pair",
                    "up",
                    node,
                    "--config",
                    "/etc/di-a5/pair.json",
                    *MODEL,
                    "--name",
                    "di-" + node,
                    "--nic",
                    "ens2f0",
                    "--engine",
                    engine,
                )
                self.assertEqual(cmd[-5:], ["pair", "up", node, "--config", "/run/di/pair.json"])
                self.assertIn("--detach", cmd)
                self.assertIn("/dev/davinci7", cmd)
                self.assertIn("HCCL_SOCKET_IFNAME=ens2f0", cmd)
                self.assertIn("GLOO_SOCKET_IFNAME=ens2f0", cmd)
                timing = "DEEPINFER_SERVE_TIMING=1"
                self.assertEqual(cmd.count(timing), 1)
                self.assertEqual(cmd[cmd.index(timing) - 1], "--env")
                self.assertNotIn("proxy", cmd)
                self.assertIn(
                    "type=bind,src=/etc/di-a5/pair.json,dst=/run/di/pair.json,"
                    + ("readonly" if engine == "docker" else "options=rbind:ro"),
                    cmd,
                )

    def test_timing_only_for_pair_up(self) -> None:
        for engine in ("docker", "ctr"):
            for args in (
                ("serve", "chat"),
                ("pair", "check", "p"),
                ("pair", "link", "d"),
                ("pair", "record"),
                ("pair", "status"),
                ("pair", "accept"),
                ("pair", "compare"),
            ):
                with self.subTest(engine=engine, command=args):
                    extra = ["--config", "/data/plan.json"] if args[0] == "pair" else []
                    cmd = self.preview(*args, *extra, "--engine", engine, *MODEL)
                    self.assertFalse(any(v.startswith("DEEPINFER_SERVE_TIMING=") for v in cmd))

    def test_pair_shortcuts(self) -> None:
        for node in ("p", "d"):
            self.assertEqual(
                self.preview("pair", node, "--config", "/data/plan.json", *MODEL),
                self.preview("pair", "up", node, "--config", "/data/plan.json", *MODEL),
            )

    def test_pair_non_npu_commands(self) -> None:
        for mode in ("plan", "status", "compare", "accept"):
            extra = ["--report", "my01.json"] if mode in ("status", "accept") else []
            cmd = self.preview("pair", mode, "--config", "/data/plan.json", *MODEL, "--name", "di-d", *extra)
            self.assertIn("di-d-" + mode, cmd)
            self.assertNotIn("--device", cmd)
            self.assertNotIn("--cap-add", cmd)
            self.assertIn("--rm", cmd)
            if extra:
                self.assertIn("/state/my01.json", cmd)
            if mode == "compare":
                self.assertIn("/state/normal.json", cmd)

    def test_pair_record(self) -> None:
        cmd = self.preview("pair", "record", "--config", "/data/plan.json", *MODEL, "--baseline", "test01.json")
        self.assertIn("--device", cmd)
        self.assertIn("/state/test01.json", cmd)

    def test_pair_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for transport in ("tcp", "hccl"):
                path = Path(tmp) / (transport + ".json")
                extra = ["--zero-bounce", "--device-mb", "1024"] if transport == "hccl" else []
                a = ctl.parse(
                    [
                        "pair",
                        "init",
                        "--config",
                        "/data/plan.json",
                        "--p-ip",
                        "192.0.2.11",
                        "--d-ip",
                        "192.0.2.12",
                        "--transport",
                        transport,
                        *extra,
                    ]
                )
                a.config = str(path)
                ctl.pair_init(a)
                data = json.loads(path.read_bytes())
                self.assertEqual(data["d_model"], "/model")
                self.assertEqual(data["api_host"], "127.0.0.1")
                self.assertEqual(data["zero_bounce"], transport == "hccl")
                self.assertNotIn(data["secret"], self.out.getvalue())
                with self.assertRaises(FileExistsError):
                    ctl.pair_init(a)
                link = ctl.parse(["pair", "link", "d", "--pairs", "1", "--config", "/data/plan.json", "--dry-run"])
                link.config = str(path)
                with patch.object(ctl.stat, "S_IMODE", return_value=0o600):
                    ctl.setup_pair(link)
                cmd = ctl.run_cmd(link, IMAGE)
                self.assertEqual(cmd[-2:], ["--pairs", "1"])
                self.assertEqual("--device" in cmd, transport == "hccl")
                self.assertIn("HCCL_IF_IP=192.0.2.12", cmd)
                self.assertNotIn(data["secret"], str(cmd))
                with patch.object(ctl.stat, "S_IMODE", return_value=0o644), self.assertRaises(ValueError):
                    ctl.setup_pair(link)

    def test_pair_rules(self) -> None:
        base = ["--config", "/data/plan.json"]
        hosts = ["--p-ip", "192.0.2.11", "--d-ip", "192.0.2.12"]
        for bad in [
            ["init", *hosts, "--zero-bounce"],
            ["init", *hosts, "--api-port", "8100"],
            ["link", "p", "--pairs", "9"],
            ["accept", "--report", "../evil.json", *MODEL],
            ["up", "d", "--nic", "bad nic", *MODEL],
            ["proxy", *MODEL],
        ]:
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                ctl.main(["pair", *bad, *base, "--dry-run"])
        self.assertEqual(ctl.main(["pair", "init", *hosts, *base, "--d-ip", "192.0.2.11", "--dry-run"]), 2)
        self.assertEqual(ctl.main(["pair", "init", *hosts, *base, "--dry-run"]), 0)
        self.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
