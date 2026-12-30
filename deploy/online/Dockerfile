# Use the SAME toolchain image and absolute venv paths at build and runtime.
ARG BASE_IMAGE
FROM ${BASE_IMAGE} AS common
ARG DEEPINFER_ACCELERATOR=ascend
ARG DEEPINFER_TOOLKIT_ENV
ENV DEEPINFER_ACCELERATOR=${DEEPINFER_ACCELERATOR} \
    DEEPINFER_TOOLKIT_ENV=${DEEPINFER_TOOLKIT_ENV} \
    VIRTUAL_ENV=/opt/deepinfer-venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
WORKDIR /opt/deepinfer
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
COPY deploy/online/entrypoint.sh deploy/online/environment.sh deploy/online/

FROM common AS dependencies
ARG DEEPINFER_BUILD_DEVLIB
ENV PIP_NO_CACHE_DIR=1
COPY deploy/online/compile.sh deploy/online/
COPY requirements*.txt ./
COPY serving/requirements.txt serving/
RUN test ! -e "$VIRTUAL_ENV" && python3.12 -m venv "$VIRTUAL_ENV" && \
    bash deploy/online/entrypoint.sh bash deploy/online/compile.sh dependencies

FROM dependencies AS operators
ARG DEEPINFER_DEEPEP_ASCEND=upstream
ARG MAX_JOBS=16
ARG TORCH_CUDA_ARCH_LIST
COPY deploy/online/fetch_vendor.py deploy/online/build_select.py deploy/online/
COPY scripts/build_vendor.sh scripts/build_shmem.sh scripts/
RUN bash deploy/online/entrypoint.sh bash deploy/online/compile.sh vendor

FROM operators AS engine
COPY deploy/online/audit.py deploy/online/
COPY serving/vendor/v41-tokenizer/ serving/vendor/v41-tokenizer/
COPY scripts/build.sh scripts/
COPY setup.py pyproject.toml README.md LICENSE ./
COPY csrc/ csrc/
COPY deep_cluster/ deep_cluster/
COPY deepinfer/ deepinfer/
# Upstream _so links point into build/. Dereference only the built extension.
RUN bash deploy/online/entrypoint.sh bash deploy/online/compile.sh engine && \
    tag="${DEEPINFER_ACCELERATOR}-$(uname -m)" && \
    cp -r "build/$tag/online-report" /opt/report && \
    mkdir -p "/opt/native/$tag" && cp -L deepinfer/_so/"$tag"/_C*.so "/opt/native/$tag/"

FROM common AS runtime
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
COPY deploy/online/start.sh deploy/online/hccl_abi.cpp deploy/online/
COPY --from=engine /opt/deepinfer-venv/ /opt/deepinfer-venv/
COPY --from=engine /opt/native/ deepinfer/_so/
COPY --from=engine /opt/report/ build-report/
COPY deep_cluster/ deep_cluster/
COPY deepinfer/ deepinfer/
COPY examples/images/carrots.jpeg examples/images/ribs.jpeg examples/images/
COPY LICENSE README.md ONLINE.zh-CN.md ./
COPY docs/ docs/
COPY scripts/ scripts/
COPY serving/ serving/
RUN sha256sum -c build-report/extension.sha256 && \
    bash deploy/online/entrypoint.sh python -m serving --help >/dev/null
ENTRYPOINT ["/bin/bash", "/opt/deepinfer/deploy/online/entrypoint.sh"]
CMD ["--help"]
