"""Standalone P and D preflight, including the real private Gloo backend."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import pytest

from serving.kv_fabric import PairFabric
from serving.kv_link import Plan, run
from serving.kv_probe import check_transport


def make_plan(transport: str, dp: int) -> Plan:
    with ExitStack() as stack:

        def free(count: int) -> int:
            for _ in range(20):
                sock = stack.enter_context(socket.socket())
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
                if port + count > 65536:
                    continue
                try:
                    for offset in range(1, count):
                        stack.enter_context(socket.socket()).bind(("127.0.0.1", port + offset))
                except OSError:
                    continue
                return port
            raise RuntimeError("No consecutive ports available")

        return Plan("127.0.0.1", dp, transport, free(dp), free(dp), free(1), 30, 5, 3, 64, 12)


@pytest.mark.parametrize(("transport", "dp", "direct"), [("tcp", 2, False), ("gloo", 1, False), ("gloo", 2, True)])
def test_two_cli_processes_verify_each_rank(transport: str, dp: int, direct: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    if transport == "gloo" and not pytest.importorskip("torch.distributed").is_gloo_available():
        pytest.skip("Gloo unavailable")
    plan = make_plan(transport, dp)
    secret = os.urandom(32).hex()
    monkeypatch.setenv("DEEPINFER_PD_SECRET", secret)
    command = [sys.executable, "-m", "serving.kv_link"]
    for name, value in vars(plan).items():
        if name != "zero_bounce":
            command.extend(["--" + name.replace("_", "-"), str(value)])
    if direct:
        command.append("--zero-bounce")
    root = Path(__file__).resolve().parents[2]
    with ThreadPoolExecutor(2) as pool:
        jobs = [
            pool.submit(subprocess.run, [*command, "--role", role], cwd=root, capture_output=True, text=True, timeout=60)
            for role in ("send", "recv")
        ]
        for job in jobs:
            res = job.result()
            assert secret not in res.stdout + res.stderr
            assert res.returncode == 0, res.stderr
            result = json.loads(res.stdout.strip().splitlines()[-1])
            assert result["verified"] and len(result["ranks"]) == dp
            assert result["zero_bounce"] == direct
            for i, row in enumerate(result["ranks"]):
                assert row["rank"] == i
                assert row["prime"]["payload_bytes"] == 3 * 64 + 12
                assert row["extend"]["payload_bytes"] == 2 * 64 + 12
                assert row["repeat"]["payload_bytes"] == 0
                assert row["fabric_failures"] == 0
                assert row["direct_bytes"] == (5 * 64 + 24 if direct else 0)
                check_transport(row, transport, 5 * 64 + 24)


def test_fallback_never_passes_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = replace(make_plan("hccl", 1), timeout=5)
    monkeypatch.setenv("DEEPINFER_PD_SECRET", os.urandom(32).hex())
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4")

    def broken(self: PairFabric, *args: object) -> None:
        assert self._args[-1] == "4"
        raise TimeoutError()

    monkeypatch.setattr(PairFabric, "exchange", broken)
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(run, role, plan) for role in ("send", "recv")]
        for job in jobs:
            with pytest.raises(RuntimeError, match="Rank 0 prime.*exclusively over hccl"):
                job.result(timeout=12)
    # Receiving just the first packet over a private group is insufficient.
    with pytest.raises(RuntimeError):
        check_transport({"fabric_failures": 0, "fabric_bytes": 204, "tcp_bytes": 140}, "hccl", 344)


def test_preflight_configuration_and_authentication(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = replace(make_plan("tcp", 2), timeout=5)
    monkeypatch.delenv("DEEPINFER_PD_SECRET", raising=False)
    with pytest.raises(ValueError, match="SECRET"):
        run("send", plan)
    with pytest.raises(ValueError, match="disjoint"):
        replace(plan, control_port=plan.kv_port + 1).validate()
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6")
    assert replace(plan, transport="hccl").devices() == ["4", "5"]
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,4")
    with pytest.raises(ValueError, match="distinct"):
        replace(plan, transport="hccl").devices()
    monkeypatch.setenv("DEEPINFER_PD_SECRET", os.urandom(32).hex())
    with ThreadPoolExecutor(2) as pool:
        sender = pool.submit(run, "send", plan)
        receiver = pool.submit(run, "recv", replace(plan, width=plan.width + 1))
        for job in (sender, receiver):
            with pytest.raises(ValueError, match="authentication"):
                job.result(timeout=12)
