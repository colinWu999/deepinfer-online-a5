#!/usr/bin/env bash
# One common client. From the host, run sequentially with idle gateways.
set -euo pipefail
cd "$(dirname "$0")/../../.."
engine=${1:?Select deepinfer or vllm}
name=${2:?Choose a unique run name}
test_name=${3:?Select tiny, s64, s128, s256, s384, s512, l64, p98, d98, u16, u128, u256, u512, ux512, us512, usx512 or uL64}
reference=${4:-}
[[ $name =~ ^[a-zA-Z0-9_-]+$ && ! -e logs/$name.json && ! -e logs/$name.log ]] || exit 2
case $engine in
    vllm) task=di950vllm; port=18090 ;;
    deepinfer) task=di950serve; port=18088 ;;
    *) exit 2 ;;
esac
case $test_name in
    u16|u128|u256|u512)
        size=${test_name#u}
        spec="short $size $((4*size)) $size 96 1"
        seed=$((81000+size)) ;;
    uL64) spec="long 64 256 64 96 1"; seed=82064 ;;
    ux512) spec="short 512 2048 512 96 1"; seed=82512 ;;
    us512) spec="short 512 2048 512 96 1"; seed=83512 ;;
    usx512) spec="short 512 2048 512 96 1"; seed=84512 ;;
    tiny) spec="short 16 32 16 64 2" ;;
    s64) spec="short 64 128 64 96 3" ;;
    s128) spec="short 128 256 128 96 3" ;;
    s256) spec="short 256 512 256 128 2" ;;
    s384) spec="short 384 768 384 160 2" ;;
    s512) spec="short 512 1024 512 160 2" ;;
    l64) spec="long 64 128 64 96 2" ;;
    p98) spec="prefill98 256 1280 48 1 1" ;;
    d98) spec="decode98 256 512 64 96 1" ;;
    *) exit 2 ;;
esac
read -r profile c n w k repeats <<<"$spec"
clients=${CLIENT_PROCESSES:-1}
[[ $clients =~ ^([1-9]|[1-5][0-9]|6[0-4])$ ]] && (( c % clients == 0 )) || exit 2
opts=(--engine "$engine" --url "http://127.0.0.1:$port" --profile "$profile"
      --client-processes "$clients"
      --concurrency "$c" --requests "$n" --warmup "$w" --max-tokens "$k"
      --repeat "$repeats" --timeout 900 --output "/di/logs/$name.json")
if [[ $test_name != p98 && $test_name != d98 ]]; then
    opts+=(--thinking-style "${THINKING_STYLE:-effort}")
fi
if [[ $test_name == u* ]]; then
    opts+=(--seed "$seed" --fresh-connections)
elif [[ ${FRESH_CONNECTIONS:-0} == 1 ]]; then
    opts+=(--fresh-connections)
fi
if [[ -n $reference ]]; then
    [[ $reference =~ ^[a-zA-Z0-9_-]+$ && -s logs/$reference.json ]] || exit 2
    opts+=(--reference "/di/logs/$reference.json")
fi
ctr -n deepinfer tasks exec --exec-id "ab-$name-$$" --cwd /di/DeepInfer "$task" /bin/bash -c '
    if [[ "$1" == deepinfer ]]; then source /di/mixed || exit 1; fi
    shift
    exec python -m serving.bench_compare950 "$@"
' benchmark "$engine" "${opts[@]}" </dev/null 2>&1 | tee "logs/$name.log"

