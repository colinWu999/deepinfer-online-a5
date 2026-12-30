#!/usr/bin/env bash
# Host wrapper. Launch either DeepInfer OR vLLM, using a new label each time.
set -euo pipefail
cd "$(dirname "$0")/../../.."
vexec=(ctr -n deepinfer tasks exec --exec-id "vllm-$$-$RANDOM" --cwd /workspace)
case ${1:-status} in
  probe|start)
    label=${2:-vllm$(date +%m%d%H%M%S)}
    [[ $label =~ ^[A-Za-z0-9_-]+$ && ! -e logs/$label.log && ! -e logs/$label.rc ]] || exit 2
    opts=()
    batch=
    if [[ $1 == start ]]; then
        # ctr exec does not inherit host overrides. Keep the value out of shell source.
        if [[ -v BATCH_TOKENS ]]; then
            [[ $BATCH_TOKENS =~ ^[1-9][0-9]*$ ]] || {
                echo 'BATCH_TOKENS must be a positive decimal integer' >&2
                exit 2
            }
            batch=$BATCH_TOKENS
        fi
        if ctr -n deepinfer tasks ls | awk '$1=="di950serve" && $3=="RUNNING"{found=1} END{exit !found}'; then
            echo 'Release the DeepInfer container task before starting vLLM' >&2
            exit 1
        fi
        if curl --noproxy '*' -sS --max-time 3 http://127.0.0.1:18090/health >/dev/null 2>&1; then
            echo 'Port 18090 is busy' >&2
            exit 1
        fi
        "${vexec[@]}" di950vllm python /di/DeepInfer/deploy/a5/vllm_stop.py check </dev/null
        vexec[6]="vllm-service-$$-$RANDOM"
    else
        opts=(probe)
    fi
    "${vexec[@]}" --detach di950vllm /bin/bash -c '
        label=$1
        if [[ -n $2 ]]; then export BATCH_TOKENS="$2"; fi
        shift 2
        bash /di/DeepInfer/deploy/a5/vllm.sh "$@" >"/di/logs/$label.log" 2>&1
        echo $? >"/di/logs/$label.rc"
    ' vllm-launch "$label" "$batch" "${opts[@]}" </dev/null
    echo "See logs/$label.log" ;;
  stop)
    "${vexec[@]}" di950vllm python /di/DeepInfer/deploy/a5/vllm_stop.py stop </dev/null ;;
  status)
    curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:18090/v1/models ;;
  *) echo 'Use baseline.sh {probe|start|status|stop} [unique-label]' >&2; exit 2 ;;
esac
