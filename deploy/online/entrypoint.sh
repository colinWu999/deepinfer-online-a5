#!/usr/bin/env bash
# Source vendor-provided toolkit setup when required by the selected image.
set -e
load_toolkit() {
    local original_dir="$PWD"
    # Do not expose application CLI flags as setup-script arguments.
    # shellcheck disable=SC1090
    source "$DEEPINFER_TOOLKIT_ENV"
    cd "$original_dir"
}
if [[ -n "${DEEPINFER_TOOLKIT_ENV:-}" ]]; then
    [[ "$DEEPINFER_TOOLKIT_ENV" = /* && -r "$DEEPINFER_TOOLKIT_ENV" ]] || {
        echo 'DEEPINFER_TOOLKIT_ENV must be a readable absolute path' >&2
        exit 2
    }
    load_toolkit
fi
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    export PATH="$VIRTUAL_ENV/bin:$PATH"
fi
if [[ "${1:-}" != bash || "${2:-}" != deploy/online/compile.sh ]]; then
    source "$(dirname "${BASH_SOURCE[0]}")/environment.sh" runtime
fi
if [[ $# == 0 || "$1" == -* ]]; then
    set -- python -m serving "$@"
fi
exec "$@"
