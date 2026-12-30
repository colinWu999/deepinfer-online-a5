# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the local transport verifier. HCCL results below are synthetic parser cases only."""

import json
import secrets
import socket
from contextlib import ExitStack

import pytest

if __package__:
    from . import test_pd_local as pd
else:
    import test_pd_local as pd


def free_block():
    for _ in range(50):
        with ExitStack() as stack:
            # Stay below the usual ephemeral range. Client connections made
            # during startup otherwise compete with the not-yet-bound KV ports.
            port = 20000 + secrets.randbelow(9000)
            try:
                for off in (0, 1, 2, 10, 11, 12, 13, 20, 21, 22, 23, 30):
                    stack.enter_context(socket.socket()).bind((pd.LOCAL, port + off))
            except OSError:
                continue
            return port
    raise RuntimeError("No available test ports")


def test_disjoint_roles():
    assert pd.masks(1, {}) == {"send": ["0"], "recv": ["4"]}
    assert pd.masks(4, {"ASCEND_VISIBLE_DEVICES": "all"}) == {"send": list("0123"), "recv": list("4567")}
    for key in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        with pytest.raises(ValueError):
            pd.masks(1, {key: "0,1,2,3"})
    scrubbed = pd.child_env(
        {"DEEPINFER_API_KEY": "x", "DEEPINFER_PD_SECRET": "old", "RANK_ID": "bad", "LD_LIBRARY_PATH": "sdk"}, "new"
    )
    assert "DEEPINFER_API_KEY" not in scrubbed and "RANK_ID" not in scrubbed
    assert scrubbed["DEEPINFER_PD_SECRET"] == "new" and scrubbed["LD_LIBRARY_PATH"] == "sdk"


@pytest.mark.parametrize(
    "key", ["tcp_bytes", "fabric_failures", "direct_bytes", "direct_fallback_bytes", "fabric_bytes", "rank", "device"]
)
def test_no_fallback(tmp_path, key):
    path = tmp_path / "mock.log"
    steps = [("prime", 3, 0, 14), ("extend", 5, 3, 10), ("repeat", 5, 3, 0)]
    row = {
        "rank": 0,
        "device": "4",
        "tcp_bytes": 0,
        "fabric_failures": 0,
        "direct_bytes": 24,
        "fabric_bytes": 24,
        "direct_fallback_bytes": 0,
    }
    row.update({phase: {"payload_bytes": amount} for phase, _, _, amount in steps})
    data = {"role": "recv", "verified": True, "zero_bounce": True, "transport": "hccl", "dp": 1, "ranks": [row]}
    path.write_text("before\n" + json.dumps(data) + "\nafter\n")
    assert pd.read_link(path, "recv", ["4"], steps) == data
    row[key] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(RuntimeError):
        pd.read_link(path, "recv", ["4"], steps)


def test_no_admission_on_busy_port(tmp_path):
    with socket.socket() as sock:
        sock.bind((pd.LOCAL, 0))
        sock.listen()
        report = tmp_path / "blocked.json"
        port = sock.getsockname()[1]
        if port > 65505:
            pytest.skip("Assigned port unsuitable for a block")
        assert pd.main(["--mode", "fixture", "--base-port", str(port), "--report", str(report)]) == 1
        verdict = json.loads(report.read_bytes())
        assert not verdict["passed"] and not verdict["processes"] and "unavailable" in verdict["error"]


def test_timeout_releases_ports(tmp_path):
    report = tmp_path / "timeout.json"
    args = ["--mode", "fixture", "--base-port", str(free_block()), "--report", str(report), "--timeout", "1"]
    assert pd.main(args) == 1
    result = json.loads(report.read_bytes())
    assert not result["passed"] and result["cleaned_up"]
    assert all(p["exit_code"] is not None for p in result["processes"].values())
    pd.check_ports(pd.args_for(args))


@pytest.mark.parametrize("n", [1, 4])
def test_hccl_child_arguments(tmp_path, monkeypatch, n):
    for key in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(key, "0,1,2,3,4,5,6,7")
    args = pd.args_for(["--mode", "hccl", "--pairs", str(n), "--report", str(tmp_path / "unused.json")])
    p = pd.Processes(args, tmp_path, tmp_path)
    calls = []
    monkeypatch.setattr(p, "start", lambda *call: calls.append(call))

    def no_execution(done):
        assert done == {"send", "recv"}
        raise InterruptedError("No hardware execution")

    monkeypatch.setattr(p, "wait", no_execution)
    with pytest.raises(InterruptedError):
        pd.hccl(args, p, {}, "test-only")
    assert [call[0] for call in calls] == ["send", "recv"]
    for role, module, flags, env in calls:
        expected = ",".join(pd.masks(n, {})[role])
        assert module == "serving.kv_link" and "--zero-bounce" in flags
        assert flags[flags.index("--transport") + 1] == "hccl"
        assert flags[flags.index("--host") + 1] == pd.LOCAL
        assert flags[flags.index("--dp") + 1] == str(n)
        assert env["ASCEND_RT_VISIBLE_DEVICES"] == env["CUDA_VISIBLE_DEVICES"] == expected
        assert env["PD_HCCL_ZERO_BOUNCE"] == "1" and env["TASK_QUEUE_ENABLE"] == "0"


@pytest.mark.parametrize("n", [1, 4])
def test_real_loopback_fixture(tmp_path, n, monkeypatch):
    sentinel = "must-not-appear-in-any-log"
    monkeypatch.setenv("DEEPINFER_API_KEY", sentinel)
    monkeypatch.setenv("DEEPINFER_PD_SECRET", sentinel)
    report = tmp_path / "fixture.json"
    args = [
        "--mode",
        "fixture",
        "--pairs",
        str(n),
        "--base-port",
        str(free_block()),
        "--report",
        str(report),
        "--timeout",
        "60",
    ]
    assert pd.main(args) == 0
    result = json.loads(report.read_bytes())
    assert result["passed"] and result["cleaned_up"] and result["private_auth"] and result["http_acceptance"]
    assert len(result["probes"]) == n and all(row["extend"]["cached"] == 256 for row in result["probes"])
    assert result["tcp_payload_bytes"] == 116 * n
    assert all(sentinel.encode() not in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
    pd.check_ports(pd.args_for(args))
    with pytest.raises(SystemExit):
        pd.main(args)
