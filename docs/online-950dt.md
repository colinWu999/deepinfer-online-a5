# 昇腾 950DT 双机部署手册

**目标是两台 Linux aarch64 服务器，每台 8 张 950DT。** P 机负责预填充，D 机负责解码并运行 HTTP 入口。两边各自 DP8 / EP8 / CP1，各自加载完整 DeepSeek-V4.1-Flash-1017。两机用同号 rank 交接请求。无需第三台机器、跨机 torchrun 或额外的 Uvicorn worker。

先用 `safe + tcp` 验证首 token、后续生成、缓存和错误回收。新功能从[直传、Host Engram、D 端异步和共享状态的组合验收](online-advanced.md)开始。当前环境没有 CANN、950DT 或完整权重，尚无真机生成或性能结论。[本机实测](online-validation.md) · [文章逐项对照](online-gap.md) · [部署工具源码](../serving/pair.py)

## 1　两台机器各准备一次

- 在两台机器上使用同一版代码、引擎扩展、Torch、torch_npu 和厂商算子。容器部署直接看第 6 节。原生部署按[构建说明](online-deploy.md)准备 CANN 9.3 **开发包**、BiSheng、GCC/G++ 13 以上和 Python 3.12。先按站点要求加载 SDK。文章使用的 beta 开发包若缺少 HCOMM 新接口，见构建说明的 SIMT 分支。
- 准备本地模型目录，包含 `config.json`、`tokenizer.json`、`model.safetensors.index.json` 和索引中的所有分片。检查文件可读和来源可信。分片使用符号链接时，目标也必须在运行环境内可见。
- 选择私有互联 IPv4 地址。下文以 P 的 `10.0.0.11` 与 D 的 `10.0.0.12` 为例，替换为主机实际地址。每台机器需准备对应的 HCCL 网卡、设备权限、共享内存及 1 GiB HBM 大页。即使选 TCP 交接 KV，组内专家通信仍需要昇腾通信环境。

原生构建在两台机器各自的源码根目录执行。首次构建需要依赖源。后续开新终端只需加载站点 SDK、导出平台、激活已建的虚拟环境、加载 runtime 环境。

```bash
export DEEPINFER_ACCELERATOR=ascend
python3.12 -m venv .venv-online
source .venv-online/bin/activate
bash deploy/online/build.sh native &&
source deploy/online/environment.sh runtime &&
python -m serving.pair --help
```

如需限制设备，请在 **check、link、record、up** 前设好本机的 `ASCEND_RT_VISIBLE_DEVICES`。例如 `export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`。两台机器的物理卡号可以不同，顺序决定 rank 配对。先检查每台机器八卡均空闲且可用。

## 2　生成唯一的双机配置

只在一台机器的源码根目录执行一次。命令不会覆盖现有文件。P、D 模型挂载点不同可将 `--model-dir` 改为 `--p-model /p/path --d-model /d/path`。入口使用 D 机的模型配置与分词器。

```bash
python -m serving.pair init \
  --p-ip 10.0.0.11 --d-ip 10.0.0.12 \
  --model-dir /models/DeepSeek-V4.1-Flash-1017 \
  --profile safe --transport tcp --hash-weights
python -m serving.pair plan
```

把生成的同一份 `pd950.json` 用安全通道复制到另一台机器的源码根目录。两边都执行 `chmod 600 pd950.json`。文件内含自动生成的内部密钥，勿提交、截图或发到日志中。放在其他位置时在**每个子命令后**加 `-c /absolute/path/pd950.json`。`plan` 显示角色参数和端口，不输出密钥。

`--hash-weights` 在启动 P、D 和记录基线时分别读取全部权重，首次部署建议保留。若省略，两侧比较权重索引映射与分片大小，检测不到同长度内容改写。两种模式均比较部署修订、配置、分词器和实际 KV 布局。大模型读盘慢时可将 `--startup-timeout` 从默认 3600 秒调高。`check` 只检查分片头和覆盖关系。

| 位置 | 默认 TCP 端口 | 使用者 |
| --- | --- | --- |
| P 内网 | 8100、19700–19707 | D 机上的 Proxy 访问 P，D 对应 rank 发起 KV 请求 |
| P 内网 | 19800–19807 | 选择 Gloo 或 HCCL 时的进程组初始化 |
| P 内网 | 19900 | `link` 临时协调，验收后可关闭 |
| D 内网 | 8200 | 同机 Proxy 和运维验收 |
| D 回环 | 8000 | 客户端 HTTP / SSE |
| 两端回环 | P 23283、D 23483 | 本机引擎初始化，取 `MASTER_PORT - 50` |

上表未包含站点 HCCL 网络和 Gloo 实际数据连接需要的端口。私有 HTTP、TCP 和进程组应隔离在可信网络，跨信任域另做链路加密。内部认证不提供保密性。若需对外监听，初始化时指定 `--api-host`，并在 D 机启动、状态核查和验收终端注入同一个独立的 `DEEPINFER_API_KEY`，建议由带 TLS 的网关转发到回环入口。不能将 API 密钥设为内部密钥。

## 3　先验机器和互联，再加载权重

下表 P 和 D 两列分别在对应机器执行。每行两端都成功后再进入下一行。`check` 需要服务端口空闲。`link` 先开 P，再及时启动 D，默认 KV 超时为 90 秒。两端均选用同一份配置。

| 顺序 | P 终端 | D 终端 |
| --- | --- | --- |
| 1. 本机预检 | `python -m serving.pair check p` | `python -m serving.pair check d` |
| 2. 首对链路 | `python -m serving.pair link p --pairs 1` | `python -m serving.pair link d --pairs 1` |
| 3. 全部八对 | `python -m serving.pair link p` | `python -m serving.pair link d` |
| 4. 建立单组基线 | 暂不启动 | `python -m serving.pair record normal.json` |
| 5. 常驻服务 | `python -m serving.pair up p` | `python -m serving.pair up d` |

- `check` 检测绑定地址、端口冲突、物理卡映射、可用大页与 HBM、Python 包、原生 P/D 接口和官方模型权重覆盖关系。记录每张卡的结果，预检通过仍要等实际模型初始化。
- `link` 不加载权重，按文章的块宽传输合成数据，检查预热、增量、全命中三种情况。两侧退出码均应为 0，最终 JSON 有 `verified` 且每个 rank 完成。每对传输 108,721,536 字节。选择 HCCL 时还要求 TCP 回退字节和 fabric 失败数为零。详见[传输探针](online-kv.md)。
- `record` 在 D 机独占八卡运行 NORMAL，测试 9 个固定案例后释放设备。它会多加载一次模型，可单独安排在放量验收前。文件仅供后面的 `compare` 使用。切换模型、摘要模式、上下文或修订后需重建基线。基线和报告均要求使用新文件名。
- `up` 在前台运行并自动重做本机预检。可在 P 开始加载后拉起 D。D 等待本机解码与 Proxy 就绪，Proxy 同时要求两组兼容。两端都看到 `READY · native` 后再发请求。手工停止时先停 D 再停 P，使用 Ctrl+C 或 SIGTERM。监督进程会关闭自己启动的角色，子进程退出或持续失去就绪会以异常退出。需要自动重启时可由站点进程管理器接管。

## 4　D 机另开终端做放量前验收

在同一软件环境、同一源码根目录执行。先阻止外部流量，避免并发业务干扰缓存和字节增量。

```bash
python -m serving.pair status --report status.json &&
python -m serving.pair compare normal.json &&
python -m serving.pair accept --advanced --report accept.json
```

未建基线时可分别运行 `status` 和 `accept`。正式验收仍建议补齐 `record / compare`。状态报告包含每对 rank 实际可承诺的 KV 块数、暂存预算、两端摘要和计数。文件不含密钥或原始请求，仍应按内部运维资料保管。

1. `status` 核对服务实际的版本、并行度、地址、端口、缓存、批预算等与计划是否一致。同时比对公共入口和私有 P、D 的实例标识摘要，防止接错另一套服务。仅 HTTP 200 不能证明模型能生成。
2. `compare` 使用 rank 0 对照 NORMAL 的提示词长度、逐 token ID、停止原因、输入与输出 logprobs。包括单 token、127/128/129/257 边界、固定种子采样、评分、正则和视觉请求。要求 129 输入恢复 128 个 token。分数绝对容差为 `1e-4`，具体规则见[原生比对](online-native.md)。
3. `accept` 并发指定八对 rank，先送入 256 token，再扩到 257。要求首 token 只出现一次、D 继续生成并终止、扩展请求实际命中 256、每对完成两次交接。再测四种公共协议。`--advanced` 加测正则、严格工具、评分和视觉。检查命令成功且报告 `passed=true`，逐项查看 `probes[].transport_delta`。验收关心本次增量，服务运行时仍可能因后续异常降级。

默认回环入口可以直接测试。启用 API 密钥时给请求加 `-H "Authorization: Bearer $DEEPINFER_API_KEY"`。

```bash
curl -fsS http://127.0.0.1:8000/ready
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"用一句话说明预填充与解码的区别。"}],"max_tokens":128,"stream":true}'
```

## 5　先测容量，再打开优化

| `--profile` | 上下文总上限 | 每 rank P / D 序列 | 每卡 P / D 外部复用池 | D 执行 | 用途 |
| --- | ---: | ---: | --- | --- | --- |
| `safe` | 32768 | 8 / 16 | 0 / 0 | Eager，固定草稿 | 首次联调 |
| `long` | 139264 | 16 / 32 | 0 / 0 | 图，固定草稿 | 98K、128K 长输入 |
| `article` | 139264 | 64 / 128 | 15 / 18 GiB | 图，可变草稿 | 实验性容量参数，先测 HBM 余量 |

三个档位 P 均为 Eager，P/D 批预算 32768/16384，内存比例 0.80/0.72，最大草稿数量 5。关闭 YoCo 截断、额外预填充状态环和周期性专家迁移。D 的 ZOS 默认关闭，可加 `--decode-zos`。`--host-engram --engram-workers 2` 开启[Host Engram](online-engram.md)，支持 D 图回放前固定地址更新。`article` 对齐表中的配置，实际容量与速度需上机验证。双机启动器以配置文件为准，手工运行 `python -m serving` 时才使用对应环境变量。

- 每个 rank 默认主机缓存 2048 MiB，传输暂存预算 2048 MiB，分别可用 `--host-mb`、`--stage-mb` 调整。每台八卡两项合计预算约 32 GiB，另需为模型、分词、临时副本、图和通信预留空间。HBM 复用池另计。长输入的块数和暂存先于 P 计算进行预留，D 槽位不足时在入口排队，超过单 rank 硬上限会明确拒绝。看到序列上限不代表每条都能同时运行到最大长度。
- 切换配置时用 `init -c pd950-long.json` 另建文件，重新指定 IP、模型、摘要模式和 `--profile long`。两机停掉原服务、分发同一份新配置，所有命令带上对应的 `-c`。一次只改一个变量。回退时重启上一份配置和镜像。
- TCP 通过后可独立改为 `--transport hccl --kv-timeout 180`，先重复 `link`。仅选择 HCCL 时使用含 Host 暂存的辅助通道。加 `--zero-bounce --device-mb 1024` 切到独立通信域的[HCCL 设备直传](online-kv.md)。需核对实际 `transfer_direct_bytes` 和回退计数。出现异常时切回基础 TCP 配置。
- 按[压测说明](../ONLINE.zh-CN.md#bench)逐级放量。分开记录 TTFT、TPOT、失败率、命中、未命中输入和生成速率。`restore_submit_us` 为主机提交耗时，无法直接代表设备执行时间。`draft_tokens`、`accepted_tokens` 和 `decode_rows` 用于观察草稿接受情况。

## 6　使用同一个已构建镜像

按[构建和归档步骤](online-deploy.md)构建一次并在两机加载同一镜像 ID。主机只需能使用 Bash、Docker 和 Python 3.12 标准库来生成配置。`init` 和 `plan` 可在另一台电脑上运行。生成时改成 **`--model-dir /models/v41`**，模型通过挂载进入此路径。每台机器的宿主目录可不同。

```bash
export IMAGE=deepinfer-online:ascend-v1
export MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1017
export PD_CONFIG="$PWD/pd950.json"
export REPORT_DIR="$PWD/acceptance"
mkdir -p "$REPORT_DIR"
# 若站点容器运行时已自动分配全部设备，可以使用空数组。
# 否则在此数组填入本站部署 950DT 所需的驱动、设备和通信参数。
DEVICE_ARGS=()
```

以下分栏按顺序执行，预检和链路探测都使用同一镜像。`record` 和 `up d` 必须挂载同一个报告目录。

```bash
# P
bash deploy/online/container.sh check p "${DEVICE_ARGS[@]}"
bash deploy/online/container.sh link p "${DEVICE_ARGS[@]}"
# 等待 D 端 record 完成
bash deploy/online/container.sh up p "${DEVICE_ARGS[@]}"
```

```bash
# D
bash deploy/online/container.sh check d "${DEVICE_ARGS[@]}"
bash deploy/online/container.sh link d "${DEVICE_ARGS[@]}"
bash deploy/online/container.sh record d "${DEVICE_ARGS[@]}"
bash deploy/online/container.sh up d "${DEVICE_ARGS[@]}"
```

```bash
# D 机另一终端，服务仍在运行时执行
bash deploy/online/container.sh status d --report /evidence/status.json &&
bash deploy/online/container.sh compare d &&
bash deploy/online/container.sh accept d --advanced --report /evidence/accept.json
```

[包装脚本](../deploy/online/container.sh)采用宿主网络、默认 32g 共享内存和只读模型及配置挂载。`REPORT_DIR` 是专用可写目录，容器内为 `/evidence`。容器用户须能读私有配置并写入报告目录。脚本只透传少数已设置的环境变量，如需其他站点变量，在 `DEVICE_ARGS` 里逐项加 `-e 变量名`。容器退出自动移除，提前保存日志。包装脚本不申请特权，也不自动推断驱动路径。

## 7　出现故障时按阶段定位

| 现象 | 首先检查 |
| --- | --- |
| 编译通过，导入失败 | 同一虚拟环境、runtime 环境、`libstdc++`、`torch_npu/lib`、SHMEM、真实驱动是否被 devlib 覆盖，是否加载旧 `_C` |
| `Cannot bind` | 本机实际 IP、占用端口、上一次 `link` 或服务是否还在运行。两机调整时同步配置 |
| 权重检查失败 | 文件是否为完整数据、索引是否指向有效分片、挂载后链接是否失效、两端版本和哈希模式 |
| `link` 通过，加载模型后通信失败 | 组内 HCCL 与跨机 KV 各自的设备和网卡环境、额外设备上下文、模型加载后的 HBM 余量。先切 TCP 排除辅助通道 |
| 两端进程都在，Proxy 一直未就绪 | 检查私有地址、认证、部署指纹、实际 KV 布局和各 rank 进程。找两边最早出现的错误 |
| 短请求成功，长请求被拒绝 | 检查总上下文、`status` 的最小可用块数、暂存上限、图与 HBM 池。不能靠增加 HTTP 并发解决 |
| token 或评分不一致 | 保留基线和两侧日志，切回 `safe + tcp`，关闭实验选项，核对种子、分词器、模型摘要和第一个不同的 token，未通过前暂停放量 |
