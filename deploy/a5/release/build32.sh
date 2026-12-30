#!/usr/bin/env bash
set -eo pipefail
source /di/env
export DG_USE_LOCAL_VERSION=0 FLASH_MLA_BUILD_TARGET_PLATFORM=ASCEND
export CPLUS_INCLUDE_PATH=/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11
mkdir -p /state/core32/gemm32
cd /state/core32
cp -a /opt/di-src/{gemm28-src,mla28} .
python /di/DeepInfer/scripts/patch_a5_gemm.py gemm28-src --cores 32 --skip-stubs
python /di/DeepInfer/scripts/patch_a5_mla.py mla28 --cores 32
(cd gemm28-src && python setup.py build_ext --inplace)
cp -a /usr/local/python3.12.13/lib/python3.12/site-packages/deep_gemm gemm32/
cp gemm28-src/deep_gemm/_C*.so gemm32/deep_gemm/
cp -a gemm28-src/deep_gemm/include/. gemm32/deep_gemm/include/
(cd mla28 && python setup.py build_ext --inplace)
test -n "$(find mla28/flash_mla -name '*.so' -print -quit)"
touch /state/core32/ready
