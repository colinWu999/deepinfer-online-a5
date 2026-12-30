#!/usr/bin/env bash
# Execute on the host, from the directory containing DeepInfer and runjob.
set -euo pipefail
cd "$(dirname "$0")/../../.."
action=${1:-status}
tag=${2:-run$(date +%m%d%H%M%S)}
[[ $tag =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
port=18088
case $action in
    status)
        for port in 18088 18080 18081; do
            echo "Checking 127.0.0.1:$port"
            curl --noproxy '*' -fsS --max-time 3 "http://127.0.0.1:$port/ready" || true
            echo
        done
        ./run 'ps -C python -o pid,etime,args | grep -- "-m serving " || true'
        exit 0 ;;
    stop-normal|stop-prefill)
        if [[ $action == stop-normal ]]; then
            ./run 'python deploy/a5/stop.py normal'
        else
            ./run 'python deploy/a5/stop.py prefill'
        fi
        exit 0 ;;
    normal|prefill|standalone) ;;
    *) echo "Usage: $0 {status|normal|prefill|standalone|stop-normal|stop-prefill} [fresh-job-name]" >&2; exit 2 ;;
esac
if ctr -n deepinfer tasks ls | awk '$1=="di950vllm" && $3=="RUNNING"{found=1} END{exit !found}'; then
    echo 'Release the vLLM container task before starting DeepInfer' >&2
    exit 1
fi
./run 'python deploy/a5/stop.py check'
case ${TIMING:-0} in 0|1) ;; *) exit 2 ;; esac
parsers=${PARSE_WORKERS:-0}
[[ $parsers =~ ^([0-9]|1[0-6])$ ]] || exit 2
extra="export DEEPINFER_SERVE_TIMING=${TIMING:-0} DEEPINFER_API_PARSE_WORKERS=$parsers;"
inbox=${RANK_INBOX:-0}
bi=${BATCH_INVARIANT:-1}
[[ $inbox =~ ^(0|[1-9][0-9]?)$ && $bi =~ ^[01]$ ]] && (( inbox <= 64 )) || exit 2
extra="$extra export DEEPINFER_RANK_INBOX=$inbox DEEPINFER_BATCH_INVARIANT=$bi;"
case ${BLOCK_ALLOCATOR:-freelist} in
    freelist|buddy) extra="$extra export DEEPINFER_KV_BLOCK_ALLOCATOR=${BLOCK_ALLOCATOR:-freelist};" ;;
    *) exit 2 ;;
esac
case ${EPLB_NORMAL_PREFILL:-0} in
    0) ;;
    1)
        [[ $action == normal && ${EPLB:-0} == 1 ]] || exit 2
        extra="$extra export DEEPINFER_EPLB_NORMAL_INCLUDE_PREFILL=1;"
        ;;
    *) exit 2 ;;
esac
case ${EPLB:-0} in
    0) ;;
    1)
        copies=${EPLB_EXTRA:-32}
        case "$copies" in 32|64|96) ;; *) echo "EPLB_EXTRA expects 32, 64 or 96" >&2; exit 2 ;; esac
        # One setting for every EP rank, in engine steps. Keep the P9/N13 defaults.
        eplb_interval=${EPLB_INTERVAL:-30}
        eplb_window=${EPLB_WINDOW:-10}
        if ! [[ $eplb_interval =~ ^[1-9][0-9]{0,8}$ && $eplb_window =~ ^[1-9][0-9]{0,8}$ ]] ||
           (( eplb_window > eplb_interval )); then
            echo "EPLB expects positive decimal step counts (up to 9 digits), EPLB_WINDOW <= EPLB_INTERVAL" >&2
            exit 2
        fi
        extra="$extra export DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=$copies DEEPINFER_EPLB_LAYER0_ONLY=1;"
        extra="$extra export DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL=$eplb_interval DEEPINFER_EXPERT_COUNT_WINDOW_SIZE=$eplb_window;"
        ;;
    *) exit 2 ;;
esac
if [[ ${TIMING:-0} == 1 ]]; then
    extra="$extra export DEEPINFER_MOE_LB_STAT_INTERVAL=16;"
fi
case ${FUSED:-0} in
    0) ;;
    1) extra="$extra source deploy/a5/fused || exit 19;" ;;
    *) exit 2 ;;
esac
if [[ -n ${WARM_SHAPES:-} ]]; then
    [[ $WARM_SHAPES =~ ^[0-9x,-]+$ ]] || exit 2
    extra="$extra export DEEPINFER_PREFILL_WARMUP_SHAPES=$WARM_SHAPES;"
fi
if [[ $action == normal ]]; then
    case ${FAST_SSE:-0} in 0|1) ;; *) exit 2 ;; esac
    case ${PACKET_DELTA:-0} in 0) ;; 1) [[ ${FAST_SSE:-0} == 1 ]] || exit 2 ;; *) exit 2 ;; esac
    case ${EARLY_DELTA:-0} in 0) ;; 1) [[ ${PACKET_DELTA:-0} == 1 ]] || exit 2 ;; *) exit 2 ;; esac
    extra="$extra export DEEPINFER_FAST_SSE=${FAST_SSE:-0} DEEPINFER_PACKET_DELTA=${PACKET_DELTA:-0};"
    extra="$extra export DEEPINFER_EARLY_DELTA=${EARLY_DELTA:-0};"
    zs=${ZOS:-0}
    varlen=${VARLEN:-0}
    nextn=${NEXTN:-5}
    mainstep=${GRAPH_STEP:-96}
    draftstep=${DRAFT_STEP:-16}
    [[ $zs =~ ^[01]$ && $varlen =~ ^[01]$ && $nextn =~ ^[0-5]$ ]] || exit 2
    [[ $mainstep =~ ^[1-9][0-9]?[0-9]?$ && $draftstep =~ ^[1-9][0-9]?$ ]] || exit 2
    if (( varlen == 1 )); then
        [[ ${GRAPH:-0} == 1 && $nextn != 0 ]] || exit 2
    fi
    ny=${NORMAL_YOCO:-0}
    [[ $ny =~ ^[01]$ ]] && (( ny + zs <= 1 )) || exit 2
    case ${DEEPINFER_NORMAL_AFFINITY:-1} in 0|1) ;; *) exit 2 ;; esac
    extra="$extra export DEEPINFER_NORMAL_AFFINITY=${DEEPINFER_NORMAL_AFFINITY:-1};"
    extra="$extra export DEEPINFER_ZERO_OVERHEAD_SCHEDULING=$zs DEEPINFER_NORMAL_PREFIX_CACHE=$((1-zs)) DEEPINFER_ENABLE_MTP_VARLEN=$varlen DEEPINFER_USE_NEXTN_DECODE=$nextn DEEPINFER_NORMAL_YOCO=$ny;"
    case ${GRAPH:-0} in
        0) ;;
        1) extra="$extra export DEEPINFER_ENFORCE_EAGER=0 DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL=$mainstep DEEPINFER_DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL=$draftstep;" ;;
        *) exit 2 ;;
    esac
    batch=${N_BATCH:-8192}
    interval=${ANY_INTERVAL:-1}
    all_interval=${ALL_INTERVAL:-1}
    [[ $all_interval =~ ^[1-9][0-9]?[0-9]?$ ]] && (( all_interval <= 100 )) || exit 2
    extra="$extra export DEEPINFER_PREFILL_ATTEMPT_INTERVAL=$all_interval;"
    [[ $batch =~ ^[1-9][0-9]*$ && $interval =~ ^[1-9][0-9]*$ ]] && (( batch <= 32768 && interval <= 100 )) || exit 2
    ./runjob "$tag" "source /di/mixed; $extra export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=$interval; bash deploy/online/start.sh normal \"\${nopts[@]}\" --batch-tokens $batch"
else
    port=18080
    case ${YOCO:-0} in 0|1) ;; *) exit 2 ;; esac
    batch=${P_BATCH:-24576}
    active=${P_ACTIVE:-0}
    seqs=${P_SEQS:-40}
    [[ $seqs =~ ^[1-9][0-9]?$ && $active =~ ^(0|[1-9][0-9]?)$ ]] && (( seqs <= 64 && active <= seqs )) || exit 2
    extra="$extra export DEEPINFER_PREFILL_ACTIVE_LIMIT=$active;"
    [[ $batch =~ ^[1-9][0-9]*$ ]] && (( batch <= 32768 )) || exit 2
    flags="--batch-tokens $batch --max-pending 512 --max-num-seqs $seqs"
    if [[ $action == standalone ]]; then
        port=18081
        flags="$flags --prefill-only"
        case ${P_AFFINITY:-1} in 0|1) ;; *) exit 2 ;; esac
        case ${NEXTN:-5} in 0|5) ;; *) exit 2 ;; esac
        extra="$extra export DEEPINFER_PREFILL_AFFINITY=${P_AFFINITY:-1} DEEPINFER_USE_NEXTN_DECODE=${NEXTN:-5};"
    else
        ./runjob "${tag}_api" 'source /di/profile; bash deploy/online/start.sh prefill-only "${opts[@]}" --max-pending 512'
    fi
    ./runjob "$tag" "source /di/profile; $extra export DEEPINFER_PREFILL_ONLY_YOCO=${YOCO:-0}; bash deploy/online/start.sh prefill \"\${opts[@]}\" $flags"
fi
echo "Logs: logs/$tag.log"
echo "Health: http://127.0.0.1:$port/ready"
