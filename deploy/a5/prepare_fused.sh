#!/usr/bin/env bash
# Optional, build separately from the 28-core fallback. Use an idle NPU.
set -eo pipefail
source /di/env
test ! -e /di/gemmf-src && test ! -e /di/gemmf || { echo 'Existing fused build, verify it before reusing'; exit 1; }
mkdir -p /di/gemmf-src
tar -C /di/gemm28-src --exclude=build --exclude='*.so' -cf - . | tar -C /di/gemmf-src -xf -
python scripts/patch_a5_gemm.py /di/gemmf-src --skip-stubs --cores 28 --fused-mhc-28
sed 's/gemm28/gemmf/g' /di/buildg28 > /di/buildgf
bash /di/buildgf
source /di/mixed
export ASCEND_RT_VISIBLE_DEVICES=7 PYTHONPATH=/di/gemmf:$PYTHONPATH DJ_JIT_CACHE_DIR=/di/jit/history_warmup
python deploy/a5/test_fusion.py | tee /di/logs/fused-mhc-check.log
test "$(grep -c 'diff ' /di/logs/fused-mhc-check.log)" = 16
sha256sum /di/gemmf/deep_gemm/_C*.so > /di/gemmf/validated.sha256
