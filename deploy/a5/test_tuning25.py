# SPDX-License-Identifier: Apache-2.0
"""Check benchmark overrides without accessing a runtime, the network or an NPU."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(not BASH, reason="Bash is unavailable")
DEPLOY = Path("DeepInfer/deploy/a5")

# Source the real host script with its expected $0 and replace both external
# services. Run the detached shell in a foreground subshell with /di redirected
# to our sandbox. Remove the host variable just as ctr exec would.
SANDBOX = r"""
curl() { return 7; }
ctr() (
    printf 'ctr\n' >>calls
    if [[ "$3 $4" == 'tasks ls' ]]; then
        if [[ ${PEER:-0} == 1 ]]; then echo 'di950serve 99 RUNNING'; fi
        return 0
    fi
    if [[ "${!#}" == check ]]; then return 0; fi
    while [[ $# -gt 0 && $1 != -c ]]; do shift; done
    [[ $# -ge 3 ]] || exit 90
    shift
    command=$1
    shift
    case $1 in
        vllm-launch)
            unset BATCH_TOKENS
            bash -c "${command//\/di\//.\/}" "$@" ;;
        benchmark)
            shift 2
            printf '%s\n' "$@" >arguments ;;
        *) exit 91 ;;
    esac
)
if [[ ${EMPTY_VALUE:-0} == 1 ]]; then export BATCH_TOKENS='' CHAT_TIMING=''; fi
source "$0"
"""


@pytest.fixture
def host(tmp_path: Path) -> Path:
    root = tmp_path / "mock host"
    target = root / DEPLOY
    target.mkdir(parents=True)
    (root / "logs").mkdir()
    for script in ("baseline.sh", "compare.sh", "start_profile.sh"):
        text = Path(__file__).with_name(script).read_text(encoding="utf-8")
        (target / script).write_text(text, encoding="utf-8", newline="\n")
    (target / "vllm.sh").write_text(
        'printf "%s %s %s\\n" "${BATCH_TOKENS:-4096}" "$#" "${1:-start}"\nexit 13\n',
        encoding="utf-8",
        newline="\n",
    )
    return root


def launch(host: Path, script: str, *args: str, **settings: str) -> subprocess.CompletedProcess[str]:
    assert BASH
    env = {k: os.environ[k] for k in ("PATH", "SystemRoot", "TEMP", "TMP", "WINDIR") if k in os.environ}
    return subprocess.run(
        [BASH, "--noprofile", "--norc", "-c", SANDBOX, (DEPLOY / script).as_posix(), *args],
        cwd=host,
        env={**env, **settings},
        text=True,
        capture_output=True,
        encoding="utf-8",
        timeout=15,
    )


@pytest.mark.parametrize("budget", [None, "4096", "12288", "24576"])
def test_batch_passed_to_container(host: Path, budget: str | None) -> None:
    opts = {} if budget is None else {"BATCH_TOKENS": budget}
    result = launch(host, "baseline.sh", "start", "base", **opts)
    assert result.returncode == 0, result.stderr
    assert (host / "logs/base.log").read_text().split() == [budget or "4096", "0", "start"]
    assert (host / "logs/base.rc").read_text().strip() == "13"
    assert (host / "calls").read_text().split() == ["ctr"] * 3


def test_probe_and_peer_guard(host: Path) -> None:
    result = launch(host, "baseline.sh", "probe", "info", BATCH_TOKENS="12288")
    assert result.returncode == 0, result.stderr
    assert (host / "logs/info.log").read_text().split() == ["4096", "1", "probe"]
    result = launch(host, "baseline.sh", "start", "busy", PEER="1", BATCH_TOKENS="12288")
    assert result.returncode == 1 and not (host / "logs/busy.log").exists()


@pytest.mark.parametrize("bad", ["", "-1", "01", " 1", "1.0", "1;touch marker", "$(touch marker)", "12\n88"])
def test_invalid_overrides(host: Path, bad: str) -> None:
    env = {"EMPTY_VALUE": "1"} if not bad else {"BATCH_TOKENS": bad, "CHAT_TIMING": bad}
    assert launch(host, "baseline.sh", "start", "invalid", **env).returncode == 2
    assert launch(host, "start_profile.sh", "--dry-run", "chat", "invalid", **env).returncode == 2
    assert not (host / "calls").exists() and not (host / "marker").exists()


def test_zero_budget_and_non_boolean_timing_rejected(host: Path) -> None:
    assert launch(host, "baseline.sh", "start", "invalid", BATCH_TOKENS="0").returncode == 2
    assert launch(host, "start_profile.sh", "--dry-run", "chat", "invalid", CHAT_TIMING="2").returncode == 2


@pytest.mark.parametrize("profile", ["chat", "long", "long-eplb", "prefill"])
def test_only_chat_disables_timing(host: Path, profile: str) -> None:
    default = launch(host, "start_profile.sh", "--dry-run", profile, "p")
    off = launch(host, "start_profile.sh", "--dry-run", profile, "p", CHAT_TIMING="0")
    assert default.returncode == off.returncode == 0
    assert "TIMING=1" in default.stdout
    assert off.stdout == (default.stdout.replace("TIMING=1", "TIMING=0") if profile == "chat" else default.stdout)


@pytest.mark.parametrize(("load", "seed"), [("u512", "81512"), ("ux512", "82512"), ("us512", "83512"), ("usx512", "84512")])
@pytest.mark.parametrize("engine", ["deepinfer", "vllm"])
def test_short_matching_settings(host: Path, load: str, seed: str, engine: str) -> None:
    result = launch(host, "compare.sh", engine, "trial", load)
    assert result.returncode == 0, result.stderr
    args = (host / "arguments").read_text().splitlines()
    assert args[-1] == "--fresh-connections"
    flags = dict(zip(args[:-1:2], args[1:-1:2], strict=True))
    assert flags["--engine"] == engine
    assert flags["--seed"] == seed
    assert flags["--client-processes"] == "1"
    assert flags["--thinking-style"] == "effort"
    assert [flags["--" + k] for k in ("profile", "concurrency", "requests", "warmup", "max-tokens", "repeat")] == [
        "short",
        "512",
        "2048",
        "512",
        "96",
        "1",
    ]
