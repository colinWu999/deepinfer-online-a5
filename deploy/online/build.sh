#!/usr/bin/env bash
# Run from any directory. The native build uses the active Python environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export DEEPINFER_ACCELERATOR="${DEEPINFER_ACCELERATOR:-ascend}"
case "$DEEPINFER_ACCELERATOR" in
    ascend|nvidia) ;;
    *) echo "Expected DEEPINFER_ACCELERATOR=ascend or nvidia" >&2; exit 2 ;;
esac
case "${1:-}" in
    native)
        exec bash deploy/online/entrypoint.sh bash deploy/online/compile.sh all
        ;;
    image)
        : "${BASE_IMAGE:?Set BASE_IMAGE to a matching Linux development image}"
        : "${IMAGE:?Set IMAGE to the destination image name and tag}"
        export DOCKER_BUILDKIT=1
        export DEEPINFER_DEEPEP_ASCEND="${DEEPINFER_DEEPEP_ASCEND:-upstream}"
        exec docker build -f deploy/online/Dockerfile -t "$IMAGE" \
            --build-arg "BASE_IMAGE=$BASE_IMAGE" \
            --build-arg DEEPINFER_ACCELERATOR \
            --build-arg DEEPINFER_DEEPEP_ASCEND \
            --build-arg "DEEPINFER_BUILD_DEVLIB=${DEEPINFER_BUILD_DEVLIB:-}" \
            --build-arg "DEEPINFER_TOOLKIT_ENV=${DEEPINFER_TOOLKIT_ENV:-}" \
            --build-arg "MAX_JOBS=${MAX_JOBS:-16}" \
            --build-arg "TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-}" .
        ;;
    *) echo "Usage: bash deploy/online/build.sh native|image" >&2; exit 2 ;;
esac
