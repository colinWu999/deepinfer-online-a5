#!/usr/bin/env bash
# Run inside the active 8-rank NORMAL container. Keep other clients idle.
set -eo pipefail
source /di/mixed
tag=${1:?Specify a new label}
shift
[[ $tag =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
if (( $# == 0 )); then set -- 32 64 128 256 384 512; fi
for c in "$@"; do
    [[ $c =~ ^[1-9][0-9]*$ ]] && (( c <= 1024 )) || exit 2
    f="/di/logs/${tag}_c${c}.json"
    echo "Starting $f at $(date -Is)"
    python -m serving.bench_mixed950 --url "http://127.0.0.1:$API_PORT" --profile "${TEST_PROFILE:-short}" \
      --concurrency "$c" --requests "${REQUESTS:-$((2*c))}" --warmup "${WARMUP:-16}" --repeat "${REPEAT:-1}" \
      --max-tokens "${OUTPUT_TOKENS:-128}" --timeout 900 --output "$f"
done
