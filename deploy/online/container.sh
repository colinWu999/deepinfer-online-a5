#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Two-host, foreground launcher. Supply site-specific Ascend runtime flags
# as arguments after p/d. Model and configuration are always read-only.
set -euo pipefail
usage() {
    echo "Usage: bash deploy/online/container.sh {check|link|up} {p|d} [docker run options...]" >&2
    echo "       bash deploy/online/container.sh {status|accept} d [acceptance options...]" >&2
    echo "       bash deploy/online/container.sh record d [docker run options...] | compare d  (set REPORT_DIR first)" >&2
    exit 2
}
[[ $# -ge 2 ]] || usage
action=$1
node=$2
shift 2
case "$node" in p|d) ;; *) usage ;; esac
name="${CONTAINER_PREFIX:-deepinfer-950}-$node"
file=/opt/deepinfer/pd950.json
cli=(python -m serving.pair)
case "$action" in
    status|accept|compare)
        [[ "$node" == d ]] || usage
        if [[ "$action" == compare ]]; then set -- /evidence/normal.json "$@"; fi
        exec docker exec "$name" /bin/bash deploy/online/entrypoint.sh "${cli[@]}" "$action" -c "$file" "$@"
        ;;
    record) [[ "$node" == d && -n "${REPORT_DIR:-}" ]] || usage ;;
    check|up|link) ;;
    *) usage ;;
esac
: "${IMAGE:?Set IMAGE to a locally verified online image tag or ID}"
config=$(realpath -e "${PD_CONFIG:-pd950.json}")
[[ -f "$config" ]] || { echo 'Missing private deployment file' >&2; exit 2; }
options=(--rm --init --pull=never --network=host --stop-timeout=100 --shm-size "${SHM_SIZE:-32g}"
    --mount "type=bind,src=$config,dst=$file,readonly")
if [[ "$action" != link ]]; then
    : "${MODEL_DIR:?Set MODEL_DIR to the absolute host directory for the complete model}"
    path=$(realpath -e "$MODEL_DIR")
    [[ -f "$path/model.safetensors.index.json" ]] || { echo "Missing model index in $path" >&2; exit 2; }
    options+=(--mount "type=bind,src=$path,dst=/models/v41,readonly")
fi
if [[ "$action" == up ]]; then options+=(--name "$name"); fi
arguments=("$action" "$node")
if [[ "$action" == record ]]; then arguments=(record /evidence/normal.json); fi
if [[ "$node" == d && ( "$action" == record || "$action" == up ) && -n "${REPORT_DIR:-}" ]]; then
    reports=$(realpath -e "$REPORT_DIR")
    [[ -d "$reports" ]] || usage
    options+=(--mount "type=bind,src=$reports,dst=/evidence")
fi
if [[ "$node" == d && -n "${STATE_DIR:-}" && ( "$action" == up || "$action" == check ) ]]; then
    state=$(realpath -e "$STATE_DIR")
    [[ -d "$state" ]] || usage
    options+=(--mount "type=bind,src=$state,dst=/state")
fi
if [[ "$node" == d && -n "${DEEPINFER_API_KEY:-}" ]]; then options+=(-e DEEPINFER_API_KEY); fi
if [[ "$node" == d && -n "${DEEPINFER_RESPONSES_SECRET:-}" ]]; then options+=(-e DEEPINFER_RESPONSES_SECRET); fi
if [[ "$node" == d && -n "${DEEPINFER_RESPONSES_CA:-}" ]]; then options+=(-e DEEPINFER_RESPONSES_CA); fi
for key in HCCL_IF_IP GLOO_SOCKET_IFNAME ASCEND_RT_VISIBLE_DEVICES; do
    if [[ -n "${!key:-}" ]]; then options+=(-e "$key"); fi
done
exec docker run "${options[@]}" "$@" "$IMAGE" "${cli[@]}" "${arguments[@]}" -c "$file"
