#!/usr/bin/env bash
set -eo pipefail
umask 077
[[ ${1:-} != /opt/di-release/entry.sh ]] || shift
cmd=${1:-help}
if (( $# )); then shift; fi
cd /di/DeepInfer
case "$cmd" in
 help|--help|-h)
    echo 'DeepInfer Online 0.2.0-a5 | linux/arm64 | Ascend 950DT | mount /model:ro and /state'
    echo 'version | smoke | check | prepare | test | udma | serve {chat,long,long-eplb,prefill} | pair ... | python3 ... | bash'
    exit 0;;
 version|--version) echo 'DeepInfer Online 0.2.0-a5  linux/arm64  Ascend 950DT  DP8 EP8'; python -V; cat /opt/di-release/source.sha256; exit 0;;
 bash|/bin/bash) exec bash "$@";;
esac
source /di/env
export DEEPINFER_MODEL_DIR=/model
export CPLUS_INCLUDE_PATH=/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11
export TOKENIZERS_PARALLELISM=false
mkdir -p /state/logs /state/home
export HOME=/state/home
if [[ -s /offline/cann_shmem.whl ]]; then
    mkdir -p /state/shmem
    python -m zipfile -e /offline/cann_shmem.whl /state/shmem
    export PYTHONPATH=/state/shmem:$PYTHONPATH
fi
if [[ $cmd == smoke ]]; then exec python -m serving.doctor --backend fixture; fi
if [[ $cmd == pair ]]; then
    unset DEEPINFER_KV_PERIODIC_ONLY DEEPINFER_PREFILL_ONLY_YOCO DEEPINFER_NORMAL_YOCO DEEPINFER_NORMAL_PREFIX_CACHE DI_LOCAL_MASTER_PORT
    case ${1:-} in
      up|check|record) ;;
      *) export PYTHONPATH=/di/gemm28:/di/mla28:$PYTHONPATH; exec python -m serving.pair "$@";;
    esac
fi
if [[ $cmd == python3 || $cmd == python ]]; then
    export PYTHONPATH=/di/gemm28:/di/mla28:$PYTHONPATH
    exec python "$@"
fi
if [[ $cmd == serve || ( $cmd == pair && ${1:-} == up ) ]]; then
    exec > >(tee -a /state/logs/server.log) 2>&1
fi
CORES=$(python /opt/di-release/cores.py | tail -n1)
[[ $CORES == 28 || $CORES == 32 ]] || exit 3
export CORES DEEPINFER_JIT_CACHE_DIR=/state/jit$CORES
if [[ -f /state/cores && $(cat /state/cores) != "$CORES" ]]; then
    echo 'Use a fresh state directory for a different AI core count' >&2; exit 3
fi
echo "$CORES" >/state/cores
mkdir -p "$DEEPINFER_JIT_CACHE_DIR"
if [[ $CORES == 28 ]]; then
    if [[ ! -e /state/jit28/.seeded ]]; then
        cp -an /opt/di-jit/. /state/jit28/
        touch /state/jit28/.seeded
    fi
    export PYTHONPATH=/di/gemm28:/di/mla28:$PYTHONPATH
    source deploy/a5/fused
else
    if [[ $cmd == prepare && ! -f /state/core32/ready ]]; then bash /opt/di-release/build32.sh; fi
    if [[ ! -f /state/core32/ready ]]; then
        if [[ $cmd == check ]]; then
            test -s /model/config.json && test -s /model/tokenizer.json && test -s /model/model.safetensors.index.json || exit 4
            echo '32-core preliminary check only. Run prepare and repeat check for native modules.'
            exit 0
        fi
        echo 'Run prepare on this 32-core node first.' >&2; exit 4
    fi
    export PYTHONPATH=/state/core32/gemm32:/state/core32/mla28:$PYTHONPATH
fi
if [[ $cmd == pair ]]; then exec python -m serving.pair "$@"; fi
source /di/mixed
export DEEPINFER_SERVE_TIMING=1 DEEPINFER_API_PARSE_WORKERS=4 DEEPINFER_MOE_LB_STAT_INTERVAL=16
case $cmd in
 check|prepare) exec bash deploy/online/start.sh normal --check "${nopts[@]}" --batch-tokens 24576;;
 test)
    timeout -k 10s 240s torchrun --nproc-per-node=8 --master-addr 127.0.0.1 --master-port 28934 deploy/a5/a5probe.py
    if [[ $CORES == 28 ]]; then
        ASCEND_RT_VISIBLE_DEVICES=7 DJ_JIT_CACHE_DIR=/state/fusion python deploy/a5/test_fusion.py
    fi
    exit 0;;
 udma)
    export DEEPINFER_EPLB_LAYER0_ONLY=1 SHMEM_LOG_LEVEL=INFO
    timeout -k 10s 200s torchrun --nproc-per-node=8 --master-addr 127.0.0.1 --master-port 28941 -m deploy.a5.check_eplb 2>&1 | tee /state/logs/udma.log
    python - <<'PY'
import re
s=open('/state/logs/udma.log').read()
ok=set(re.findall(r'PASS rank=([0-7]) device=950DT intra-node EPLB netLayer=0 steps=4 layers=2 tensors=3',s))
routes=set(re.findall(r'UDMA route selected, myRank ([0-7]), targetRank ([0-7]), routeIdx ([0-3]), netType \d+, netLayer 0\b',s))
assert len(ok)==8 and len(routes)==224 and all(i!=j for i,j,k in routes),(len(ok),len(routes))
print('UDMA PASS: 8 ranks, 224 distinct routes')
PY
    touch /state/udma.passed
    exit 0;;
 serve) ;;
 *) echo "Unknown command $cmd" >&2; exit 2;;
esac
profile=${1:-chat}
export DEEPINFER_RANK_INBOX=32 DEEPINFER_KV_BLOCK_ALLOCATOR=buddy
if [[ $profile == prefill || $profile == long-eplb ]]; then
    [[ -f /state/udma.passed ]] || { echo "Run udma first"; exit 5; }
    export DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=32 DEEPINFER_EPLB_LAYER0_ONLY=1
    export DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL=30 DEEPINFER_EXPERT_COUNT_WINDOW_SIZE=10
fi
case $profile in
 prefill)
    export DEEPINFER_PREFILL_ACTIVE_LIMIT=8 DEEPINFER_PREFILL_AFFINITY=0 DEEPINFER_PREFILL_ONLY_YOCO=1
    exec bash deploy/online/start.sh prefill "${opts[@]}" --batch-tokens 24576 --max-pending 512 --max-num-seqs 64 --prefill-only;;
 chat)
    export DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1 DEEPINFER_NORMAL_PREFIX_CACHE=0 DEEPINFER_NORMAL_YOCO=0
    export DEEPINFER_KV_BLOCK_ALLOCATOR=freelist DEEPINFER_RANK_INBOX=16
    export DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=16 DEEPINFER_PREFILL_ATTEMPT_INTERVAL=8 DEEPINFER_PREFILL_WARMUP_SHAPES=148x1-64;;
 long|long-eplb)
    export DEEPINFER_ZERO_OVERHEAD_SCHEDULING=0 DEEPINFER_NORMAL_PREFIX_CACHE=1 DEEPINFER_NORMAL_YOCO=1
    if [[ $profile == long-eplb ]]; then export DEEPINFER_EPLB_NORMAL_INCLUDE_PREFILL=1 DEEPINFER_EARLY_DELTA=1; fi;;
 *) echo "Unknown profile $profile" >&2; exit 2;;
esac
export DEEPINFER_FAST_SSE=1 DEEPINFER_PACKET_DELTA=1 DEEPINFER_EARLY_DELTA=${DEEPINFER_EARLY_DELTA:-0} DEEPINFER_NORMAL_AFFINITY=1
export DEEPINFER_ENABLE_MTP_VARLEN=1 DEEPINFER_ENFORCE_EAGER=0 DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL=96 DEEPINFER_DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL=16
exec bash deploy/online/start.sh normal "${nopts[@]}" --batch-tokens 24576
