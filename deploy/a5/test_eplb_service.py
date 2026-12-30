# SPDX-License-Identifier: Apache-2.0
"""Exercise the host launcher without a container, devices, or any service."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(not BASH, reason="Bash is unavailable")


def launch(root: Path, action: str, **settings: str) -> subprocess.CompletedProcess[str]:
    assert BASH
    service = Path("DeepInfer/deploy/a5/service.sh")
    (root / service).parent.mkdir(parents=True)
    source = Path(__file__).with_name("service.sh").read_text(encoding="utf8")
    (root / service).write_text(source, encoding="utf8", newline="\n")
    for name, body in (("run", "exit 0"), ("runjob", 'echo "job $1 $2"')):
        script = root / name
        script.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf8", newline="\n")
        script.chmod(0o700)
    env = {k: os.environ[k] for k in ("PATH", "SystemRoot", "TEMP", "TMP", "WINDIR") if k in os.environ}
    env.update(EPLB="1")
    env.update(settings)
    # Source the launcher with its normal $0 and arguments, replacing ctr locally.
    return subprocess.run(
        [BASH, "-c", 'ctr() { :; }; source "$0"', service.as_posix(), action, "test"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf8",
        timeout=15,
        check=False,
    )


@pytest.mark.parametrize(
    ("action", "settings", "interval", "window"),
    [
        ("standalone", {}, 30, 10),
        ("normal", {"EPLB_NORMAL_PREFILL": "1", "EPLB_INTERVAL": "8", "EPLB_WINDOW": "4"}, 8, 4),
        ("prefill", {"EPLB_INTERVAL": "60"}, 60, 10),
        ("standalone", {"EPLB_WINDOW": "30"}, 30, 30),
        ("standalone", {"EPLB_INTERVAL": "1", "EPLB_WINDOW": "1"}, 1, 1),
    ],
)
def test_step_settings(tmp_path: Path, action: str, settings: dict[str, str], interval: int, window: int) -> None:
    result = launch(tmp_path, action, **settings)
    assert result.returncode == 0, result.stderr
    assert f"DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL={interval} " in result.stdout
    assert f"DEEPINFER_EXPERT_COUNT_WINDOW_SIZE={window};" in result.stdout
    assert "DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=32 " in result.stdout


def test_disabled_eplb_leaves_profile_untouched(tmp_path: Path) -> None:
    result = launch(tmp_path, "normal", EPLB="0", EPLB_INTERVAL="8", EPLB_WINDOW="4")
    assert result.returncode == 0, result.stderr
    assert "DEEPINFER_EXPERT_" not in result.stdout


@pytest.mark.parametrize(
    ("interval", "window"),
    [("0", "1"), ("30", "0"), ("4", "5"), ("-1", "2"), ("01", "1"), ("4", "1.5"), ("9" * 32, "1"), ("8", "1;exit")],
)
def test_reject_before_launching_either_job(tmp_path: Path, interval: str, window: str) -> None:
    result = launch(tmp_path, "prefill", EPLB_INTERVAL=interval, EPLB_WINDOW=window)
    assert result.returncode == 2
    assert "EPLB_WINDOW" in result.stderr and "job " not in result.stdout
