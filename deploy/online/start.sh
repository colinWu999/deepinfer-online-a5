#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One local group or one API proxy per invocation. All options after the role
# go to the standard Config parser, so explicit CLI flags override defaults.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

case "${1:-}" in
    normal|prefill|decode|proxy|prefill-only) role=$1; shift ;;
    *) echo "Usage: bash deploy/online/start.sh {normal|prefill|decode|proxy|prefill-only} [--check] [serving flags]" >&2; exit 2 ;;
esac
module=serving
if [[ "${1:-}" == --check ]]; then
    module=serving.doctor
    shift
fi
p_ip="${P_IP:-127.0.0.1}"
d_ip="${D_IP:-127.0.0.1}"
p_port="${P_PORT:-8100}"
d_port="${D_PORT:-8200}"
backend="${BACKEND:-native}"
if [[ "$backend" == fixture ]]; then
    ranks="${DP:-1}"
else
    ranks="${DP:-8}"
fi
params=(--dp "$ranks" --ep "${EP:-$ranks}" --cp 1 --backend "$backend"
        --max-model-len "${CONTEXT:-32768}" --kv-transport "${KV_TRANSPORT:-tcp}"
        --kv-port "${KV_PORT:-19700}" --kv-fabric-port "${KV_FABRIC_PORT:-19800}")
case "$role" in
    normal)
        params+=(--role normal --host "${API_HOST:-127.0.0.1}" --port "${API_PORT:-8000}")
        ;;
    prefill)
        export DEEPINFER_ENFORCE_EAGER="${DEEPINFER_ENFORCE_EAGER:-1}"
        params+=(--role prefill --host "$p_ip" --port "$p_port" --kv-bind "$p_ip"
                 --batch-tokens 32768 --memory-fraction 0.80)
        ;;
    decode)
        params+=(--role decode --host "$d_ip" --port "$d_port" --kv-host "$p_ip"
                 --batch-tokens 16384 --memory-fraction 0.72)
        ;;
    proxy|prefill-only)
        params+=(--role proxy --host "${API_HOST:-127.0.0.1}" --port "${API_PORT:-8000}"
                 --model-dir "${DEEPINFER_MODEL_DIR:-serving/vendor/v41-tokenizer}"
                 --prefill-url "http://$p_ip:$p_port" --decode-url "http://$d_ip:$d_port")
        if [[ "$role" == prefill-only ]]; then params+=(--prefill-only); fi
        ;;
esac
exec python -m "$module" "${params[@]}" "$@"
