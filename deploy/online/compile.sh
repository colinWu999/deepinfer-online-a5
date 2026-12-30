#!/usr/bin/env bash
# Keep phase boundaries identical for native builds and Docker layer caching.
set -euo pipefail
source deploy/online/environment.sh build

check_deps() {
    local issues
    if ! issues=$(python -m pip check); then
        echo "$issues" >&2
        # Torch cu132 pins 2.29.7, the upstream project overrides only this library.
        local prefix='torch 2.13.0+cu132 has requirement nvidia-nccl-cu13==2.29.7'
        local suffix=', but you have nvidia-nccl-cu13 2.32.3.'
        [[ "$DEEPINFER_ACCELERATOR" == nvidia && "$issues" != *$'\n'* && "$issues" == "$prefix"*"$suffix" ]] || return 1
    fi
}

dependencies() {
    [[ "$(uname -s)" == Linux ]] || { echo "Linux is required" >&2; exit 1; }
    for tool in git gcc g++ python sha256sum; do command -v "$tool" >/dev/null || {
        echo "Missing build tool: $tool" >&2; exit 1;
    }; done
    for cc in gcc g++ "${CC:-gcc}" "${CXX:-g++}"; do
        major="$("$cc" -dumpversion | cut -d. -f1)"
        [[ "$major" =~ ^[0-9]+$ && "$major" -ge 13 ]] || { echo "Need $cc >= 13" >&2; exit 1; }
    done
    python - <<'PY'
import os
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

if sys.version_info[:2] != (3, 12):
    sys.exit("Use Python 3.12")
if sys.prefix == sys.base_prefix and not os.environ.get("CONDA_PREFIX"):
    sys.exit("Activate a dedicated Python 3.12 venv first")
if not (Path(sysconfig.get_path("include")) / "Python.h").is_file():
    sys.exit("Install the Python 3.12 development headers")
with tempfile.TemporaryDirectory(dir=".") as tmp:
    binary = str(Path(tmp).resolve() / "format")
    program = '#include <format>\nint main() { return std::format("{}", 42) == "42" ? 0 : 1; }'
    subprocess.run([os.environ.get("CXX") or "g++", "-std=c++20", "-fopenmp", "-x", "c++", "-", "-o", binary],
                   input=program, text=True, check=True)
    subprocess.run([binary], check=True)
PY
    case "$DEEPINFER_ACCELERATOR" in
        ascend)
            [[ "$(uname -m)" == aarch64 ]] || { echo "Ascend 950 needs aarch64" >&2; exit 1; }
            for tool in bisheng cmake make; do
                command -v "$tool" || { echo "Need $tool with CANN 9.3 loaded" >&2; exit 1; }
            done
            : "${ASCEND_HOME_PATH:?Load CANN before building}"
            [[ -f "$ASCEND_HOME_PATH/aarch64-linux/lib64/libascendc_runtime.a" ]] || {
                echo "DeepSelect and FlashMLA need libascendc_runtime.a in ASCEND_HOME_PATH/aarch64-linux/lib64" >&2
                exit 1
            }
            ;;
        nvidia)
            command -v nvcc || { echo "Load CUDA 13.2 before building" >&2; exit 1; }
            cuda=$(nvcc --version)
            echo "$cuda"
            if [[ "$cuda" =~ release[[:space:]]+([0-9]+)\.([0-9]+) ]]; then
                (( BASH_REMATCH[1] > 13 || (BASH_REMATCH[1] == 13 && BASH_REMATCH[2] >= 2) )) || {
                    echo "Need CUDA >= 13.2" >&2; exit 1;
                }
            fi
            ;;
        *) echo "Unknown accelerator: $DEEPINFER_ACCELERATOR" >&2; exit 2 ;;
    esac
    python -m pip install setuptools==80.9.0 wheel==0.45.1
    python -m pip install -r "requirements-${DEEPINFER_ACCELERATOR}.txt" -r serving/requirements.txt
    if [[ "$DEEPINFER_ACCELERATOR" == nvidia ]]; then
        # The upstream build explicitly overrides torch's NCCL dependency.
        python -m pip install --no-deps --force-reinstall nvidia-nccl-cu13==2.32.3
    fi
    check_deps
    source deploy/online/environment.sh build
    if [[ "$DEEPINFER_ACCELERATOR" == ascend ]]; then
        python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__)'
    fi
}

engine() {
    source deploy/online/environment.sh build
    check_deps
    python -m deploy.online.audit operators
    bash scripts/build.sh build
    local tag="${DEEPINFER_ACCELERATOR}-$(uname -m)"
    compgen -G "deepinfer/_so/$tag/_C*.so" >/dev/null || {
        echo "Missing native extension for $tag" >&2; exit 1;
    }
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m deploy.online.audit engine
    local report="build/$tag/online-report"
    mkdir -p "$report"
    sha256sum deepinfer/_so/"$tag"/_C*.so > "$report/extension.sha256"
    python -m pip list --format=freeze > "$report/python.txt"
    printf 'Build report: %s\n' "$report"
}

case "${1:-}" in
    dependencies) dependencies ;;
    vendor) bash scripts/build_vendor.sh ;;
    engine) engine ;;
    all)
        dependencies
        bash scripts/build_vendor.sh
        engine
        python -m serving --help >/dev/null
        ;;
    *) echo "Expected dependencies, vendor, engine or all" >&2; exit 2 ;;
esac
