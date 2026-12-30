#!/usr/bin/env bash
# Run in an isolated DeepInfer Ascend image, after startserve.sh.
set -eo pipefail
umask 077
source /di/env
test -e /usr/include/c++/11/utility
test -e "$ASCEND_HOME_PATH/aarch64-linux/lib64/libascendc_runtime.a"
python -m pip install --target /di/pylib 'jsonschema==4.23.0' 'prometheus-client==0.21.1'
if compgen -G '/di/cache/cann_shmem-*.whl' >/dev/null; then
    python -m pip install --no-deps --no-index /di/cache/cann_shmem-*.whl
else
    bash scripts/build_shmem.sh /di/cache
fi
bash scripts/build.sh build
python deploy/online/fetch_vendor.py DeepGEMM-Ascend FlashMLA
git -C vendor/DeepGEMM-Ascend submodule update --init --recursive --depth 1 -- third-party/deep-jit third-party/magic_enum
# Keep original gitlinks clean and re-runnable. Only patch private build copies.
for pair in DeepGEMM-Ascend:gemm28-src FlashMLA:mla28; do
    src=vendor/${pair%:*}
    dest=/di/${pair#*:}
    test ! -e "$dest" || { echo "Build directory already exists: $dest"; exit 1; }
    mkdir "$dest"
    tar -C "$src" --exclude=.git -cf - . | tar -C "$dest" -xf -
done
python scripts/patch_a5_gemm.py /di/gemm28-src --skip-stubs --cores 28
python scripts/patch_a5_mla.py /di/mla28 --cores 28
bash /di/buildg28
# CANN Bisheng's device compilation needs GCC 11 headers in this image.
source /di/profile
(cd /di/mla28 && MAX_JOBS=32 FLASH_MLA_BUILD_TARGET_PLATFORM=ASCEND python setup.py build_ext --inplace)
for kind in pe ce; do
    cache=/opt/deepinfer/cache/$kind.tar.gz
    if [[ -r "$cache" ]]; then
        tar -C /di/jit/deep_jit --skip-old-files -xzf "$cache" --strip-components=1 --wildcards 'deepjit/*'
        tar -C /di/jit/tilelang --skip-old-files -xzf "$cache" --strip-components=2 --wildcards 'tilelang/cache/*'
    fi
done
python - <<'PY'
import torch, torch_npu, deep_gemm, flash_mla
assert deep_gemm._C.__file__.startswith('/di/gemm28/')
assert flash_mla.__file__.startswith('/di/mla28/')
assert torch.npu.device_count() == 8
torch.npu.set_device(0)
print('AI cores:', deep_gemm.get_num_sms())
assert deep_gemm.get_num_sms() == 28, 'This profile targets 28-core Ascend950DT only'
PY
torchrun --nproc_per_node=8 --master_port=28934 /di/a5probe.py
