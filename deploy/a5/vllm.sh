#!/usr/bin/env bash
# Run inside the ARM64 A5 vLLM-Ascend image. DP8 owns all eight NPUs.
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi="${ATB_CXX_ABI:-1}"
export VLLM_USE_V2_MODEL_RUNNER=1 HCCL_OP_EXPANSION_MODE=CCU_SCHED HCCL_BUFFSIZE=1600
export HCCL_CONNECT_TIMEOUT=1200 HCCL_EXEC_TIMEOUT=3600 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3000}"
export OMP_PROC_BIND=false OMP_NUM_THREADS=10 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
if [[ ${1:-} == probe ]]; then
    python - <<'PY'
import importlib.metadata as md
for name in ('vllm','vllm-ascend','torch','torch-npu','transformers','fastokens','deep-gemm-ascend','flash-mla-ascend'):
    try:
        print(name, md.version(name))
    except md.PackageNotFoundError:
        print(name,'no metadata')
PY
    exec vllm serve --help=all
fi
model=${MODEL_PATH:-/models}
args=(--host 127.0.0.1 --port "${VLLM_PORT:-18090}" --served-model-name "${MODEL_NAME:-DeepSeek-V4.1-Flash-1017}"
      --data-parallel-size 8 --tensor-parallel-size 1 --enable-expert-parallel
      --max-model-len 139264 --max-num-batched-tokens "${BATCH_TOKENS:-4096}"
      --max-num-seqs "${MAX_SEQS:-64}" --gpu-memory-utilization "${FRACTION:-0.90}"
      --block-size 128 --quantization deepseek_v4_fp8
      --engram-config '{"cpu_offload":true,"dp_shared_memory":true}'
      --tokenizer-mode deepseek_v41 --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
      --enable-auto-tool-choice --trust-remote-code --no-swa-bounded-replay --enable-prompt-tokens-details
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
      --speculative-config '{"method":"dspark","num_speculative_tokens":5}'
      --additional-config '{"multistream_overlap_shared_expert":true,"combine_quant_mode":4}')
if [[ "$model" == /models && ${VLLM_PORT:-18090} == 18090 ]]; then
    # Some versions replace argv with a process title after startup.
    umask 077
    awk '{print $1, $22}' "/proc/$$/stat" > /tmp/di-vllm-18090.pid
fi
exec vllm serve "$model" "${args[@]}" "$@"

