# 在线服务的构建和离线部署

在源码根目录使用 Linux Bash。优先面向昇腾 950 和 aarch64 主机。另一路面向 NVIDIA SM100。两者分别构建，各自使用匹配宿主架构和驱动的开发环境。

| 平台 | DEEPINFER_ACCELERATOR | 开发环境 |
| --- | --- | --- |
| 昇腾 950 | `ascend`（部署脚本默认值） | CANN 9.3，含 `bisheng` |
| NVIDIA SM100 | `nvidia` | CUDA 13.2 或更高，含 `nvcc` 和链接用的 stubs |

两条路径都需要 Python 3.12（含开发头、venv、pip）、GCC/G++ 13 或更高、Git、Bash、常用 Linux 构建工具及所选厂商 SDK。按开发环境要求准备 CMake、系统库和头文件。脚本检查 Python、架构、编译器等基础条件，CANN 版本、驱动、固件、通信库、设备权限和内存容量由部署方按目标机器核对。不要用 Windows 或跨架构模拟的结果代替实机验收。

**构建需要网络或能访问对应依赖的镜像源**。首次构建会拉取 Python 包、TileKernels、厂商算子及其嵌套依赖，昇腾还会编译 SHMEM。无外网的推理节点可直接导入已构建的运行镜像。镜像不含模型权重、设备驱动或密钥。另行准备完整、来源可信的 DeepSeek-V4.1-Flash-1017 本地目录，包含配置、分词器、权重索引及全部分片。若原始目录通过符号链接指向另外的缓存，确保只读挂载后文件仍能访问。

## 1. 选择构建方式

### 950DT 开发包与文章的版本差异

两台服务器使用同一份成品镜像。构建机需要完整的 CANN 开发包、`ASCEND_HOME_PATH`、CMake、Make 和 `aarch64-linux/lib64/libascendc_runtime.a`。文章使用 CANN 9.3.0-beta.1 与 GCC 14.3。脚本按上游要求接受 GCC 13 及以上，实际编译、链接并执行使用 `std::format` 的 C++20 程序。若 BiSheng 仍选中了不兼容的系统头文件，需调整开发镜像中的工具链，脚本不会修改系统头文件。

| 组件 | 当前源码的选择 |
| --- | --- |
| DeepSelect | 固定 `e90f1130`。昇腾构建核验 `setup.py` 的 Git 内容哈希，在内存中跳过先于目标设置执行的测试套件和 PCI 探测。保留算子源文件。运行时原版 Python 分派仍要求可见 `/dev/davinci_manager`。 |
| FlashMLA | 按上游主仓库的 `bfba1fdf` 构建。文章示例用的是 `e5f35c4f`，本包未替换为该旧版。 |
| DeepEP-Ascend | 默认 `upstream` 取 `f5ea3045`。若站点确认开发包缺少 `HcommChannelGetRemoteMems` 且提供 `HcclChannelGetRemoteMems`，构建前执行 `export DEEPINFER_DEEPEP_ASCEND=simt`，改用文章的 `4dfccac4`，单独检出到 `build/compat-simt`。两个版本都需要 HCOMM。 |
| DeepGEMM-Ascend | 固定 `fd5d22d8`，并核验递归子模块提交。 |
| SHMEM | 按上游编译 `5d034efc` 的 950 UDMA 多链路版本，检查头文件、设备源码、枚举和动态库。新旧枚举不匹配会停止构建。 |

无设备构建时，`environment.sh` 把已有驱动目录放在开发占位库之前，并在 SDK 根目录、实际版本目录和常见的 CANN 9.3 安装目录查找 `devlib`。也可在构建前设 `DEEPINFER_BUILD_DEVLIB` 为一个绝对目录，Docker 路径必须在开发镜像中存在。运行入口会从 `LD_LIBRARY_PATH` 移除 `devlib`，优先加载编译器配套的 `libstdc++.so.6` 和虚拟环境内的 Torch、torch_npu、SHMEM 库。部署时仍须按站点要求提供真实驱动和设备。

### 本机原生构建

先按本机 SDK 的文档加载环境变量，在全新的源码副本和虚拟环境内运行。示例中的 `mktemp` 为本次构建创建独立目录，请记录虚拟环境路径，后续继续使用。

```bash
export DEEPINFER_ACCELERATOR=ascend
# NVIDIA 构建时改为 export DEEPINFER_ACCELERATOR=nvidia
export MAX_JOBS=8
VENV="$(mktemp -d "$PWD/.venv-$DEEPINFER_ACCELERATOR.XXXXXXXX")"
python3.12 -m venv "$VENV"
source "$VENV/bin/activate"
printf 'Virtual environment: %s\n' "$VIRTUAL_ENV"
bash deploy/online/build.sh native &&
source deploy/online/environment.sh runtime &&
python -m serving.doctor --backend fixture
```

重新进入环境时需重新加载 SDK、激活同一虚拟环境并导出同一 `DEEPINFER_ACCELERATOR`。上游编译脚本在 `deepinfer/_so/<平台>-<架构>/` 建立指向 `build/` 的相对链接，保留两者。服务使用仓库源码，命令需从根目录运行。验证实机时，以实际单机可见卡数和内存预算设置并行度。以下示例使用 8 卡。

```bash
source deploy/online/environment.sh runtime
read -r -p '模型目录的绝对路径 > ' DEEPINFER_MODEL_DIR
export DEEPINFER_MODEL_DIR HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
params=(--backend native --role normal --dp 8 --ep 8 --cp 1)
python -m serving.doctor "${params[@]}" && python -m serving "${params[@]}"
```

### 多阶段 Docker 构建

在与目标架构一致、可访问依赖源的 Linux 构建机上使用 Docker BuildKit。选择自己验证过的开发镜像，推荐按摘要固定版本。镜像应允许在 `/opt` 下创建虚拟环境和应用目录，并提供上表的开发工具。若工具链依赖原镜像的入口脚本，请将相应环境配置放入可由 Bash 加载的脚本，通过 `DEEPINFER_TOOLKIT_ENV` 指定镜像内的绝对路径。该脚本会在构建和启动时加载。已配置好环境的镜像可直接回车留空。

```bash
export DEEPINFER_ACCELERATOR=ascend
# NVIDIA 改为 nvidia。无卡编译 SM100 时可另设 export TORCH_CUDA_ARCH_LIST=10.0
read -r -p '开发镜像名称及版本或摘要 > ' BASE_IMAGE
read -r -p '镜像内 SDK 环境脚本路径，可留空 > ' DEEPINFER_TOOLKIT_ENV
export BASE_IMAGE DEEPINFER_TOOLKIT_ENV
export IMAGE="deepinfer-online:${DEEPINFER_ACCELERATOR}-v1"
export MAX_JOBS=8
bash deploy/online/build.sh image &&
docker run --rm --pull=never --network none "$IMAGE" python -m serving.doctor --backend fixture &&
docker run --rm --pull=never --network none "$IMAGE" python -m serving.bench --help
```

构建按 Python 依赖、算子、引擎和服务分层。只改服务 Python 代码可复用编译层。最终镜像以同一开发镜像为基础，复制固定路径的虚拟环境、实际扩展文件、运行代码及图文样例，不复制构建工作区或 vendor 检出。保留开发工具供运行时编译内核。镜像入口默认显示帮助，直接传 `--role …` 会运行 `python -m serving`，也可传完整的 `python -m …` 命令。请从干净的源码副本构建，避免将模型目录、凭据和用户数据放在构建上下文。

## 2. 搬运和复用镜像

构建运行 `pip check`，NVIDIA 仅允许上游指定的 NCCL 2.32.3 覆盖 Torch 2.13.0+cu132 要求的 2.29.7。NVIDIA 需提供 `lspci` 供原版 DeepSelect 探测。昇腾构建会加载四个算子的动态库、检查 TopK 和原生 P/D 接口。两条构建路径都会使用随包分词器离线编译严格 JSON 约束。实际算子执行、运行时 JIT 和设备通信仍需实机验证。

本机构建结果记录在 `build/<平台>-<架构>/online-report/`，每次构建的 wheel 分存于 `vendor-wheels/run-*/`。镜像中的 `/opt/deepinfer/build-report/` 包含算子与子模块提交、wheel 摘要、已安装 Python 包版本及引擎扩展 SHA-256。依赖清单未锁定所有间接依赖，部分上游 wheel 还含构建时间。复用时以通过验收的成品镜像为准。可先执行以下核对。

```bash
docker run --rm --pull=never --network none "$IMAGE" sha256sum -c build-report/extension.sha256
docker run --rm --pull=never --network none "$IMAGE" cat build-report/sources.txt build-report/SHA256SUMS
```

在构建机上执行。输出目录必须尚不存在，需留出容纳完整镜像的磁盘空间。

```bash
bash deploy/online/archive.sh save "$IMAGE" "$PWD/online-bundle"
```

将 `online-bundle/` 完整目录、源码 ZIP 或其中的 `deploy/online/archive.sh` 以及另行准备的模型复制到目标主机。只加载可信来源的包，随包 SHA-256 校验用于发现传输损坏。需要可信渠道另行核对镜像 ID 或校验文件。进入目标机的源码根目录后执行。

```bash
bash deploy/online/archive.sh load "$PWD/online-bundle" &&
read -r IMAGE <online-bundle/image.txt &&
docker run --rm --pull=never --network none "$IMAGE" python -m serving.doctor --backend fixture
```

重复导入相同 ID 会直接复用。本地同名标签若已指向不同 ID，加载脚本会停止。升级时用新标签构建并保留旧标签以便回退。离线机器无需执行 pip 或子模块更新。上述 fixture 仅检查服务依赖和分词器。

## 3. 在实际设备上验收

### 950DT 设备直传的 HCCL 接口检查

仅在 P/D 使用 `--kv-transport hccl --kv-zero-bounce` 时需要这项预检。双机部署的对应开关是 `--transport hccl --zero-bounce`。两台机器都应在将要运行服务的相同环境里执行。Docker 运行镜像保留开发工具和[检查源文件](../deploy/online/hccl_abi.cpp)。原生部署先激活 CANN 与 Python 虚拟环境，执行 `source deploy/online/environment.sh runtime`。

```bash
python -m serving.hccl_check
```

检查使用 `ASCEND_HOME_PATH` 或 `ASCEND_TOOLKIT_HOME` 下的头文件，以 `CXX` 指定的编译器或 `g++` 做 C++20 语法检查。它核对 `HcclRootInfo` 大小 4108 字节、`HCCL_DATA_TYPE_UINT8` 值 7、指针和枚举宽度，以及建组、收发、销毁涉及的五个函数签名。再通过 Linux `dladdr` 检查这些符号实际来自同一份 SDK 的运行库。成功输出编译器、头文件和动态库路径。检查不会调用 HCCL 通信函数、创建通信组或加载模型权重。

检查识别两种符号布局。单库布局中，五个函数都由当前 SDK 的 `libhccl.so` 提供。在 CANN 9.3.0-beta.1 的拆分布局中，`HcclSend`、`HcclRecv` 来自 `libhccl.so`，`HcclGetRootInfo`、`HcclCommInitRootInfo`、`HcclCommDestroy` 全部来自它所依赖的同目录 `libhcomm.so`。报告的 `library` 始终是收发入口，`control_library` 是控制函数来源。预检会核对实际加载的入口句柄和两个库的文件身份。

若检查失败，请检查开发头文件和 `LD_LIBRARY_PATH`，排除混装版本及 `devlib` 占位库。直传初始化会在第一次原始 C 调用之前再次检查，进程内缓存成功结果。此项检查不能验证固件、网络、库内部实现和实际通信行为。仍须逐对执行[跨机探针](online-kv.md)，并在加载模型后复测。TCP 和普通辅助进程传输无需通过这项原始接口检查。

### 运行服务

双机 950DT 可直接按[双机手册第 6 节](online-950dt.md)使用 `container.sh`，探测互联、记录单组基线后启动 P、D 和 Proxy。下例用于手工启动单组 NORMAL。

准备厂商容器运行时及目标机器需要的设备、通信网络、共享内存、锁页内存和驱动库映射。将站点批准的 Docker 参数逐项填入 Bash 数组 `DEVICE_ARGS`。脚本不替用户选择宿主设备、猜测驱动路径或申请特权。如果运行时已按站点配置自动分配设备，可设 `DEVICE_ARGS=()`。安装并配置好 NVIDIA Container Toolkit 的 SM100 环境可用 `DEVICE_ARGS=(--gpus all)`。先在运行服务的同一终端设置该数组。

```bash
(
declare -p DEVICE_ARGS >/dev/null || { echo '请先配置设备参数'; exit 1; }
# 使用昇腾设备直传时，在此先单独执行
# docker run --rm --pull=never "${DEVICE_ARGS[@]}" "$IMAGE" python -m serving.hccl_check
read -r -p '模型目录的绝对路径 > ' MODEL_DIR
read -r -s -p 'API 密钥 > ' DEEPINFER_API_KEY
printf '\n'
export DEEPINFER_API_KEY
opts=(--rm --pull=never "${DEVICE_ARGS[@]}" -e DEEPINFER_API_KEY
      --mount "type=bind,src=$MODEL_DIR,dst=/models/v41,readonly")
params=(--backend native --role normal --model-dir /models/v41 --host 0.0.0.0 --dp 8 --ep 8 --cp 1)
docker run "${opts[@]}" "$IMAGE" python -m serving.doctor "${params[@]}" &&
docker run "${opts[@]}" -p 127.0.0.1:8000:8000 "$IMAGE" "${params[@]}"
)
```

另开终端运行 `curl -fsS http://127.0.0.1:8000/ready`，再按[接口示例](online-api.md)使用同一 API 密钥验证真实流式输出。若要验证预填充与解码分离，使用同一镜像和同一版模型按[原生引擎说明](online-native.md)做逐 token 对照，并检查[跨节点 KV 配置](online-kv.md)。正式上线前还需分别验证驱动和算子加载、冷启动、图文请求、长上下文、并发压测及中断回收。当前交付环境没有 Docker、昇腾或 NVIDIA 实机，构建和推理命令仍需在目标环境验证。

## 4. 核对源码快照

含 `.git` 的主仓库沿用上游 `git submodule update --init`。ZIP 解压目录和 Docker 构建使用[固定提交清单](../deploy/online/fetch_vendor.py)，来自上游 `cdd32f0ce5827ccdb817745d961d27c5353ec61e` 的六个 gitlink。按平台仅取 DeepSelect、FlashMLA 和对应的 DeepEP、DeepGEMM，各自的嵌套子模块由上游脚本递归初始化。已有目录版本错误或存在受跟踪的改动时会报错，请另用干净副本。仅验证本地 Git 行为可在源码根目录运行 `python -m unittest deploy.online.test_deploy`，不访问外网。维护者切换上游版本时请重新核对 `git ls-tree HEAD:vendor` 和 `.gitmodules`，同步更新快照清单。
