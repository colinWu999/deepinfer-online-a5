#!/bin/bash
set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR_DIR="${REPO_ROOT}/vendor"

case "${DEEPINFER_ACCELERATOR:-nvidia}" in
  nvidia)
    BUILD_TARGET=CUDA
    PACKAGES=(DeepSelect FlashMLA DeepEP DeepGEMM)
    INSTALL=(deep_select flash_mla deep_ep deep_gemm)
    ;;
  ascend)
    BUILD_TARGET=ASCEND
    PACKAGES=(DeepSelect FlashMLA DeepEP-Ascend DeepGEMM-Ascend)
    INSTALL=(deep_select flash_mla deep_ep deep_gemm)
    ;;
  *)
    echo "Unsupported DEEPINFER_ACCELERATOR: '${DEEPINFER_ACCELERATOR}' (expect nvidia or ascend)" >&2
    exit 1
    ;;
esac

PLATFORM_TAG="${DEEPINFER_ACCELERATOR:-nvidia}-$(uname -m)"
WHEEL_DIR="${WHEEL_DIR:-${REPO_ROOT}/build/${PLATFORM_TAG}/vendor-wheels}"
EP_MODE=${DEEPINFER_DEEPEP_ASCEND:-upstream}
case "$BUILD_TARGET:$EP_MODE" in
  *:upstream|ASCEND:simt) ;;
  *) echo "DEEPINFER_DEEPEP_ASCEND must be upstream, or simt on Ascend" >&2; exit 2 ;;
esac

echo "📥 Initializing submodules ..."
if [ -e "${REPO_ROOT}/.git" ]; then
  git -C "${REPO_ROOT}" submodule update --init
else
  # Source archives lack Git's index and gitlinks. Restore only this target.
  targets=()
  for pkg in "${PACKAGES[@]}"; do
    [[ "$EP_MODE" = simt && "$pkg" = DeepEP-Ascend ]] || targets+=("$pkg")
  done
  python "${REPO_ROOT}/deploy/online/fetch_vendor.py" "${targets[@]}"
fi
if [[ "$EP_MODE" = simt ]]; then
  python "${REPO_ROOT}/deploy/online/fetch_vendor.py" --simt DeepEP-Ascend
fi

target_var() {
  case "$1" in
    DeepSelect) echo DEEP_SELECT_BUILD_TARGET_PLATFORM ;;
    FlashMLA) echo FLASH_MLA_BUILD_TARGET_PLATFORM ;;
    *) echo "" ;;
  esac
}

mkdir -p "${WHEEL_DIR}"
# Preserve earlier builds and prevent pip from selecting a stale wheel.
WHEEL_DIR=$(mktemp -d "$(realpath "$WHEEL_DIR")/run-XXXXXXXX")
if [ "$BUILD_TARGET" = ASCEND ]; then
  bash "$REPO_ROOT/scripts/build_shmem.sh" "$WHEEL_DIR"
fi

for pkg in "${PACKAGES[@]}"; do
  echo "🔧 Building ${pkg} (${BUILD_TARGET}) ..."
  envs=()
  var="$(target_var "${pkg}")"
  [ -n "${var}" ] && envs+=("${var}=${BUILD_TARGET}")
  [ "${pkg}" = DeepGEMM ] && envs+=(DG_FORCE_BUILD=1)
  (
    if [[ "$EP_MODE" = simt && "$pkg" = DeepEP-Ascend ]]; then
      cd "$REPO_ROOT/build/compat-simt/$pkg"
    else
      cd "$VENDOR_DIR/$pkg"
    fi
    git submodule update --init --recursive --depth=1
    status=$(git submodule status --recursive)
    if grep -qE '^[-+U]' <<< "$status"; then
      echo "Submodules for $pkg do not match the pinned revisions" >&2
      exit 1
    fi
    revision=$(git rev-parse HEAD)
    printf '%s %s\n%s\n' "$pkg" "$revision" "$status" >> "$WHEEL_DIR/sources.txt"
    setup=setup.py
    if [[ "$pkg" = DeepSelect && "$BUILD_TARGET" = ASCEND ]]; then
      setup="$REPO_ROOT/deploy/online/build_select.py"
    fi
    env "${envs[@]}" python "$setup" bdist_wheel --dist-dir "${WHEEL_DIR}"
  )
done

echo "📦 Installing wheels from ${WHEEL_DIR} ..."
(cd "$WHEEL_DIR" && sha256sum ./*.whl > SHA256SUMS && sha256sum -c SHA256SUMS)
python -m pip install --force-reinstall --no-deps --no-index --find-links "${WHEEL_DIR}" "${INSTALL[@]}"
report="$REPO_ROOT/build/$PLATFORM_TAG/online-report"
mkdir -p "$report"
cp "$WHEEL_DIR"/{sources.txt,SHA256SUMS} "$report/"
echo "✅ vendor operators installed"
