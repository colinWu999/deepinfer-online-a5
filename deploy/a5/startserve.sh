#!/usr/bin/env bash
set -euo pipefail
umask 077
R=$PWD
model=${A5_MODEL:-/mnt/share/weight/DeepSeek-V4.1-Flash-1017}
case ${1:-deepinfer} in
  deepinfer)
    image=${A5_IMAGE:-swr.cn-southwest-2.myhuaweicloud.com/deepinfer-serve/deepinfer-serve-a5:v0.1.0}
    task=di950serve home=home shm=160g setting=DEEPINFER_ACCELERATOR=ascend ;;
  vllm)
    image=${VLLM_IMAGE:-swr.cn-north-12.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend:nightly-ci-main-a5}
    task=di950vllm home=vhome shm=512g setting=VLLM_NO_USAGE_STATS=1 ;;
  *) echo 'Usage: startserve.sh [deepinfer|vllm]' >&2; exit 2 ;;
esac
test -f "$model/model.safetensors.index.json"
test -f "$R/DeepInfer/serving/normal_cache.py"
test -c /dev/ummu/tid
test -d /var/queue_schedule
if ctr -n deepinfer containers info "$task" >/dev/null 2>&1; then
    echo "$task already exists. Inspect its mounts before reusing the running container." >&2
    exit 1
fi
mkdir -p logs "$home" cache jit/tilelang jit/deep_jit
if [[ ! -e secret ]]; then
    python3 -c 'import secrets; open("secret","x").write(secrets.token_hex(32)+"\n")'
fi
test -s secret
for f in run runjob env profile mixed check_normal.py a5probe.py buildg28; do
    if [[ ! -e "$f" ]]; then install -m 700 "DeepInfer/deploy/a5/$f" "$f"; fi
done
opt=()
for node in /dev/davinci{0..7} /dev/davinci_manager /dev/hisi_hdc /dev/devmm_svm /dev/hisi_soc_cache_mgmt /dev/ubagg /dev/ubcore/* /dev/uburma/* /dev/ummu/tid /dev/migvm_queue_mem /dev/ubmempfd /dev/infiniband/*; do
  if [[ -c "$node" ]]; then opt+=(--device "$node"); fi
done
for p in /usr/local/Ascend/driver /usr/local/dcmi /etc/ascend_install.info /etc/hccn.conf /etc/hccl_rootinfo.json /usr/lib64/urma /usr/lib64/liburma.so.0 /usr/lib64/liburma_common.so.0 /usr/lib64/libhrn5-rdmav34.so /etc/libibverbs.d/hrn5.driver /etc/hosts /etc/resolv.conf; do
  if test -e "$p"; then opt+=(--mount "type=bind,src=$p,dst=$p,options=rbind:ro"); fi
done
ctr -n deepinfer run --detach --net-host --cap-add CAP_IPC_LOCK --cap-add CAP_SYS_NICE \
 --mount type=bind,src="$R",dst=/di,options=rbind:rw --mount type=bind,src="$model",dst=/models,options=rbind:ro \
 --mount type=tmpfs,src=tmpfs,dst=/dev/shm,options=size="$shm":mode=1777 \
 --mount type=bind,src=/var/queue_schedule,dst=/var/queue_schedule,options=rbind:rw --env "$setting" --env OMP_NUM_THREADS=1 --env HOME="/di/$home" \
 "${opt[@]}" "$image" "$task" /bin/bash -c 'exec sleep infinity'
