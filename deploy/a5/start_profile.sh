#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Host launcher for an already prepared, idle 8 x 950DT 9572 (28-core) installation.
set -euo pipefail
export LC_ALL=C

usage() {
    cat <<'EOF'
Usage: bash DeepInfer/deploy/a5/start_profile.sh [--dry-run] {chat|long|long-eplb|prefill} NEW_LABEL
  chat       N10 short chat, asynchronous scheduling, port 18088
  long       N12 long context, YoCo prefix cache, port 18088
  long-eplb  N13 long context with expert balancing and early delta merging, port 18088
  prefill    P9 standalone prefill, one output token, port 18081

CHAT_TIMING=0 disables detailed timing only for chat. Default: 1.

Requires a prepared DeepInfer container, idle devices and validated 28-core fusion.
N13 and P9 require a successful local eight-rank UDMA test. See docs/a5-comparison.zh-CN.md.
Use a new label containing ASCII letters, digits, underscores or internal hyphens.
--dry-run prints the settings and check command without accessing the container.

Preview the N13 settings, then start on an idle host after the UDMA check:
  bash DeepInfer/deploy/a5/start_profile.sh --dry-run long-eplb n13_01
  bash DeepInfer/deploy/a5/start_profile.sh long-eplb n13_01
EOF
}

dry=0
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if [[ ${1:-} == --dry-run ]]; then
    dry=1
    shift
elif [[ $# == 3 && $3 == --dry-run ]]; then
    dry=1
    set -- "$1" "$2"
fi
if [[ $# != 2 || ! $2 =~ ^[A-Za-z0-9_][A-Za-z0-9_-]*$ ]]; then
    usage >&2
    exit 2
fi
profile=$1
label=$2
timing=1
if [[ $profile == chat ]]; then
    timing=${CHAT_TIMING-1}
    [[ $timing == 0 || $timing == 1 ]] || { echo 'CHAT_TIMING expects 0 or 1' >&2; exit 2; }
fi
settings=(PARSE_WORKERS=4 TIMING="$timing" FUSED=1 NEXTN=5 BATCH_INVARIANT=1)
eplb=0
normal_prefill=0
case "$profile" in
    chat|long|long-eplb)
        action=normal
        port=18088
        early_delta=0
        check="source /di/mixed && python deploy/a5/check_chat.py --port $port --rc /di/logs/$label.rc"
        settings+=(FAST_SSE=1 PACKET_DELTA=1 VARLEN=1 GRAPH=1 GRAPH_STEP=96 DRAFT_STEP=16
                   N_BATCH=24576 DEEPINFER_NORMAL_AFFINITY=1)
        if [[ $profile == chat ]]; then
            preset=N10
            settings+=(ZOS=1 NORMAL_YOCO=0 BLOCK_ALLOCATOR=freelist RANK_INBOX=16
                       ALL_INTERVAL=8 ANY_INTERVAL=16 WARM_SHAPES=148x1-64)
        else
            settings+=(ZOS=0 NORMAL_YOCO=1 BLOCK_ALLOCATOR=buddy RANK_INBOX=32
                       ALL_INTERVAL=1 ANY_INTERVAL=1 WARM_SHAPES=)
            if [[ $profile == long-eplb ]]; then
                preset=N13
                eplb=1
                normal_prefill=1
                early_delta=1
            else
                preset=N12
            fi
        fi
        settings+=(EARLY_DELTA="$early_delta")
        ;;
    prefill)
        preset=P9
        eplb=1
        action=standalone
        port=18081
        check="source /di/profile && python deploy/a5/check_prefill.py --port $port --rc /di/logs/$label.rc"
        settings+=(P_AFFINITY=0 YOCO=1 P_BATCH=24576 P_ACTIVE=8 P_SEQS=64 RANK_INBOX=32
                   BLOCK_ALLOCATOR=buddy WARM_SHAPES=)
        ;;
    *) usage >&2; exit 2 ;;
esac
settings+=(EPLB="$eplb" EPLB_NORMAL_PREFILL="$normal_prefill")
if (( eplb )); then
    settings+=(EPLB_EXTRA=32)
    echo "$preset requires a passed eight-rank UDMA self-test on this host. See docs/a5-comparison.zh-CN.md." >&2
fi

service=DeepInfer/deploy/a5/service.sh
printf '%s (%s) on 127.0.0.1:%s\n' "$profile" "$preset" "$port"
printf '%s ' "${settings[@]}"
printf 'bash %s %s %s\n' "$service" "$action" "$label"
printf "./run '%s'\n" "$check"
if (( dry )); then exit 0; fi

cd -- "$(dirname -- "$0")/../../.."
if [[ ! -x ./run || ! -x ./runjob || ! -d logs || ! -f $service ]]; then
    echo "Missing prepared host files. Follow DeepInfer/docs/a5-9572.zh-CN.md first." >&2
    exit 1
fi
for file in "logs/$label.log" "logs/$label.rc" "logs/$label.json"; do
    if [[ -e $file || -L $file ]]; then
        echo "Existing result $file. Choose a new label." >&2
        exit 2
    fi
done
if [[ $eplb == 1 && -e logs/eptest.log ]]; then
    # The documented torchrun check emits eight PASS lines and four routes per directed peer pair.
    # Confirm unique peers and queues. Repeated log messages cannot fill a missing route.
    if [[ ! -f logs/eptest.log ]] || ! grep -oE \
        'PASS rank=[0-7] device=950DT intra-node EPLB netLayer=0 steps=4 layers=2 tensors=3|UDMA route selected, myRank [0-7], targetRank [0-7], routeIdx [0-3], netType [0-9]+, netLayer [0-9]+' \
        logs/eptest.log | awk '
            $1 == "PASS" { if (!ranks[$2]++) passed++; next }
            $5 == $7 || $13 != 0 { bad = 1 }
            { if (!seen[$5, $7, $9]++) routes++ }
            END { exit (bad || passed != 8 || routes != 224) }
        '; then
        echo "Check logs/eptest.log. $preset requires all eight ranks and 224 directed UDMA routes on netLayer 0." >&2
        exit 1
    fi
fi

# service.sh retains its existing peer, live-engine and fused build checks.
env "${settings[@]}" bash "$service" "$action" "$label"
if ./run "$check"; then
    printf 'Verified %s at http://127.0.0.1:%s/v1/models\n' "$preset" "$port"
else
    rc=$?
    echo "Startup check failed. Inspect logs/$label.log and logs/$label.rc. The service may still be running." >&2
    exit "$rc"
fi
if [[ $profile == long || $profile == long-eplb ]]; then
    echo "Optional 98K cache check: ./run 'source /di/mixed && python deploy/a5/cache_parity.py'"
fi
