#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Source after activating the SDK and Python environment. Stubs are build-only.
_deepinfer_library_paths() {
    local site stdcpp root sdk item mode=${1:-runtime}
    local -a preferred=() existing=() roots=() stubs=()
    site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))') || return 1
    if command -v "${CXX:-g++}" >/dev/null; then
        stdcpp=$("${CXX:-g++}" -print-file-name=libstdc++.so.6) || return 1
        if [[ -f "$stdcpp" ]]; then
            preferred+=("$(dirname "$(readlink -f "$stdcpp")")")
        fi
    fi
    preferred+=("$site/torch/lib")
    if [[ "${DEEPINFER_ACCELERATOR:-}" == ascend ]]; then
        preferred+=("$site/torch_npu/lib")
        root=${DEEPINFER_SHMEM_ROOT:-$site/shmem}
        preferred+=("$root/lib" "$root/backends/950")
        sdk=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-}}
        if [[ -n "$sdk" ]]; then
            export ASCEND_HOME_PATH="$sdk"
            roots+=("$sdk" "$(readlink -f "$sdk")")
        fi
    fi
    # Never put devlib ahead of a real driver, even if the base image did.
    local IFS=:
    read -ra existing <<< "${LD_LIBRARY_PATH:-}"
    local -a paths=()
    for item in "${preferred[@]}" "${existing[@]}"; do
        [[ -n "$item" ]] || continue
        if [[ "${DEEPINFER_ACCELERATOR:-}" == ascend && "/$item/" == */devlib/* ]]; then
            stubs+=("$item")
        elif [[ -d "$item" && ":${paths[*]}:" != *":$item:"* ]]; then
            paths+=("$item")
        fi
    done
    if [[ "${DEEPINFER_ACCELERATOR:-}" == ascend && -n "$sdk" ]]; then
        for item in "$sdk/lib64" "$sdk/aarch64-linux/lib64"; do
            [[ ! -d "$item" || ":${paths[*]}:" == *":$item:"* ]] || paths+=("$item")
        done
        if [[ "$mode" == build ]]; then
            if [[ -n "${DEEPINFER_BUILD_DEVLIB:-}" ]]; then
                [[ "$DEEPINFER_BUILD_DEVLIB" == /* && -d "$DEEPINFER_BUILD_DEVLIB" ]] || {
                    echo 'DEEPINFER_BUILD_DEVLIB must be an absolute SDK library directory' >&2
                    return 1
                }
                stubs=("$DEEPINFER_BUILD_DEVLIB")
            else
                # Some CANN packages install the stubs only in the versioned release.
                roots+=(/usr/local/Ascend/cann-9.3* /usr/local/Ascend/ascend-toolkit/9.3*)
                for root in "${roots[@]}"; do
                    for item in "$root"/{aarch64-linux/,}devlib{,/linux/aarch64}; do
                        [[ ! -d "$item" ]] || stubs+=("$item")
                    done
                done
            fi
            for item in "${stubs[@]}"; do
                if [[ -d "$item" && ":${paths[*]}:" != *":$item:"* ]]; then
                    paths+=("$item")
                    export LIBRARY_PATH="${LIBRARY_PATH:+$LIBRARY_PATH:}$item"
                    echo "Build-only CANN library directory: $item" >&2
                fi
            done
        fi
    fi
    export LD_LIBRARY_PATH="${paths[*]}"
}
_deepinfer_library_paths "${1:-runtime}" || return 1
unset -f _deepinfer_library_paths
