# SPDX-License-Identifier: Apache-2.0
"""Exercise only a sandboxed copy of the host launcher with inert commands."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(not BASH, reason="Bash is unavailable")
SCRIPT = Path("DeepInfer/deploy/a5/start_profile.sh")
COMMON = "PARSE_WORKERS=4 TIMING=1 FUSED=1 NEXTN=5 BATCH_INVARIANT=1"
NORMAL = "FAST_SSE=1 PACKET_DELTA=1 VARLEN=1 GRAPH=1 GRAPH_STEP=96 DRAFT_STEP=16 N_BATCH=24576 DEEPINFER_NORMAL_AFFINITY=1"
LONG = NORMAL + " ZOS=0 NORMAL_YOCO=1 BLOCK_ALLOCATOR=buddy RANK_INBOX=32 ALL_INTERVAL=1 ANY_INTERVAL=1 WARM_SHAPES="
EXPECTED = {
    "chat": NORMAL + " ZOS=1 NORMAL_YOCO=0 BLOCK_ALLOCATOR=freelist RANK_INBOX=16 ALL_INTERVAL=8 ANY_INTERVAL=16 "
    "WARM_SHAPES=148x1-64 EARLY_DELTA=0 EPLB=0 EPLB_NORMAL_PREFILL=0",
    "long": LONG + " EARLY_DELTA=0 EPLB=0 EPLB_NORMAL_PREFILL=0",
    "long-eplb": LONG + " EARLY_DELTA=1 EPLB=1 EPLB_NORMAL_PREFILL=1 EPLB_EXTRA=32",
    "prefill": "P_AFFINITY=0 YOCO=1 P_BATCH=24576 P_ACTIVE=8 P_SEQS=64 RANK_INBOX=32 BLOCK_ALLOCATOR=buddy "
    "EPLB=1 EPLB_EXTRA=32 EPLB_NORMAL_PREFILL=0 WARM_SHAPES=",
}


def stub(path: Path, contents: str) -> None:
    path.write_text("#!/usr/bin/env bash\nset -eu\n" + contents, encoding="utf8", newline="\n")
    path.chmod(0o700)


@pytest.fixture
def host(tmp_path: Path) -> Path:
    root = tmp_path / "fake host"
    deploy = (root / SCRIPT).parent
    deploy.mkdir(parents=True)
    (root / "logs").mkdir()
    source = Path(__file__).with_name("start_profile.sh").read_text(encoding="utf8")
    (root / SCRIPT).write_text(source, encoding="utf8", newline="\n")
    stub(
        deploy / "service.sh",
        """
printf 'start %s %s\\n' "$1" "$2" >>events
for key in $SETTINGS; do printf '%s=%s\\n' "$key" "${!key}" >>events; done
exit "$START_RC"
""",
    )
    stub(root / "run", 'printf "check %s\\n" "$1" >>events\nexit "$CHECK_RC"\n')
    stub(root / "runjob", "exit 97\n")
    return root


def launch(root: Path, *args: str, start: int = 0, check: int = 0) -> subprocess.CompletedProcess[str]:
    assert BASH
    env = {k: os.environ[k] for k in ("PATH", "SystemRoot", "TEMP", "TMP", "WINDIR") if k in os.environ}
    profile = next((arg for arg in args if arg in EXPECTED), "chat")
    keys = [pair.partition("=")[0] for pair in (COMMON + " " + EXPECTED[profile]).split()]
    env.update({key: "stale" for key in keys})
    env.update(SETTINGS=" ".join(keys), START_RC=str(start), CHECK_RC=str(check))
    return subprocess.run(
        [BASH, SCRIPT.as_posix(), *args], cwd=root, env=env, text=True, encoding="utf8", capture_output=True, timeout=15, check=False
    )


@pytest.mark.parametrize("profile", list(EXPECTED))
def test_presets_keep_service_guards_and_verify(host: Path, profile: str) -> None:
    result = launch(host, profile, "run_42-a")
    assert result.returncode == 0, result.stderr
    calls = (host / "events").read_text(encoding="utf8").splitlines()
    prefill = profile == "prefill"
    assert calls[0] == f"start {'standalone' if prefill else 'normal'} run_42-a"
    assert sorted(calls[1:-1]) == sorted((COMMON + " " + EXPECTED[profile]).split())
    if prefill:
        assert calls[-1] == "check source /di/profile && python deploy/a5/check_prefill.py --port 18081 --rc /di/logs/run_42-a.rc"
    else:
        assert calls[-1] == "check source /di/mixed && python deploy/a5/check_chat.py --port 18088 --rc /di/logs/run_42-a.rc"
    assert ("UDMA" in result.stderr) == (profile in ("long-eplb", "prefill"))
    assert ("cache_parity.py" in result.stdout) == (profile in ("long", "long-eplb"))
    assert not any("stop" in line or "cache_parity" in line for line in calls)


def test_help_includes_udma_requirement_and_example(host: Path) -> None:
    result = launch(host, "--help")
    assert result.returncode == 0 and "N13" in result.stdout and "UDMA" in result.stdout
    assert "start_profile.sh --dry-run long-eplb n13_01" in result.stdout
    assert "start_profile.sh long-eplb n13_01" in result.stdout and not (host / "events").exists()


@pytest.mark.parametrize("profile,preset", [("chat", "N10"), ("long", "N12"), ("long-eplb", "N13"), ("prefill", "P9")])
def test_dry_run_without_host_setup(tmp_path: Path, profile: str, preset: str) -> None:
    (tmp_path / SCRIPT).parent.mkdir(parents=True)
    path = Path(__file__).with_name("start_profile.sh")
    (tmp_path / SCRIPT).write_text(path.read_text(encoding="utf8"), encoding="utf8", newline="\n")
    for args in (("--dry-run", profile, "job"), (profile, "job", "--dry-run")):
        result = launch(tmp_path, *args)
        assert result.returncode == 0 and preset in result.stdout
        assert "service.sh" in result.stdout and "/di/logs/job.rc" in result.stdout
        settings = [term for term in result.stdout.split() if "=" in term]
        keys = [term.partition("=")[0] for term in settings]
        assert len(keys) == len(set(keys))
        assert sorted(settings) == sorted((COMMON + " " + EXPECTED[profile]).split())
        assert "stale" not in result.stdout and not (tmp_path / "events").exists()


@pytest.mark.parametrize(
    "args",
    [
        (),
        ("chat",),
        ("other", "x"),
        ("chat", "", "extra"),
        ("prefill", "--dry-run"),
        ("long", "../x"),
        ("chat", "bad name"),
        ("chat", "x;exit"),
        ("long", "a\nb"),
        ("chat", "$(touch marker)"),
        ("chat", "job", "--stop"),
    ],
)
def test_reject_bad_args_before_launch(host: Path, args: tuple[str, ...]) -> None:
    assert launch(host, *args).returncode == 2
    assert not (host / "events").exists() and not (host / "marker").exists()


@pytest.mark.parametrize("suffix", ["log", "rc", "json"])
def test_preserve_existing_run(host: Path, suffix: str) -> None:
    path = host / "logs" / f"existing.{suffix}"
    path.write_text("previous", encoding="utf8")
    assert launch(host, "chat", "existing").returncode == 2
    assert path.read_text(encoding="utf8") == "previous" and not (host / "events").exists()


@pytest.mark.parametrize("start,check", [(23, 0), (0, 24)])
def test_propagate_failures_without_stopping_services(host: Path, start: int, check: int) -> None:
    result = launch(host, "long", "job", start=start, check=check)
    assert result.returncode == (start or check) and "Verified" not in result.stdout
    events = (host / "events").read_text(encoding="utf8")
    assert events.count("check source") == (0 if start else 1)
    assert "stop" not in events and events.count("start normal") == 1
    if check:
        assert "logs/job.log" in result.stderr


@pytest.mark.parametrize("profile", ["prefill", "long-eplb"])
@pytest.mark.parametrize("fault", ["", "rank", "duplicate", "layer"])
def test_existing_udma_evidence(host: Path, profile: str, fault: str) -> None:
    passed = [f"PASS rank={r} device=950DT intra-node EPLB netLayer=0 steps=4 layers=2 tensors=3" for r in range(8)]
    routes = [
        f"UDMA route selected, myRank {src}, targetRank {dst}, routeIdx {q}, netType 0, netLayer 0"
        for src in range(8)
        for dst in range(8)
        if src != dst
        for q in range(4)
    ]
    if fault == "rank":
        passed[-1] = passed[0]
    if fault == "duplicate":
        routes[-1] = routes[0]
    if fault == "layer":
        routes[1] = routes[1].replace("netLayer 0", "netLayer 1")
    (host / "logs/eptest.log").write_text("\n".join(passed + routes), encoding="utf8")
    result = launch(host, profile, "job")
    assert result.returncode == int(bool(fault)), result.stderr
    assert (host / "events").exists() == (not fault)
