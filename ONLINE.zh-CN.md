# DeepInfer 在线推理服务

这是基于 [DeepInfer 离线源码 cdd32f0](https://github.com/deepseek-ai/DeepInfer/tree/cdd32f0ce5827ccdb817745d961d27c5353ec61e) 的非官方实现，目标模型为 DeepSeek-V4.1-Flash-1017。保留离线入口，新增常驻引擎、HTTP 服务、单组混合推理、双组预填充与解码分离（P/D）、跨请求缓存及部署工具。

**当前状态**　服务和传输可在普通电脑上独立验证。原生路径调用本仓库的 `LLMEngine`，需要在目标 Linux 环境重新构建并加载权重。交付时未做 950DT 或 SM100 整机推理、跨机性能及数值验收。完整范围见[验证记录](docs/online-validation.md)。

| 想做的事 | 入口 |
| --- | --- |
| 在两台昇腾 950DT 上启动 1P1D | **[双机部署手册](docs/online-950dt.md)** · [五项进阶功能及验收](docs/online-advanced.md) · [与文章和官方源码对照](docs/online-gap.md) |
| 先跑通 HTTP、SSE、取消和队列 | [普通电脑联调](#quick) |
| 用自己的模型提供服务 | [单组原生服务](#normal) · [双组 P/D](#split) |
| 制作镜像、归档、离线搬运 | [构建和部署](docs/online-deploy.md) |
| 接入 SDK、图片、结构化输出和工具 | [API 文档](docs/online-api.md) |
| 检查首 token、KV 和缓存边界 | [原生逐 token 对照](docs/online-native.md) · [缓存和传输](docs/online-kv.md) |
| 评估主机 Engram 和长上下文 | [实验性 Host Engram](docs/online-engram.md) · [压测口径](#bench) |

<a id="quick"></a>
## 1. 在普通电脑上先跑通服务

在解压后的 `DeepInfer` 根目录使用 Python 3.12 或 3.13 的独立虚拟环境。默认只监听回环地址。下面的 `fixture` 后端使用确定性文本，调用真实的 HTTP、队列和工作进程，不需要权重。模型名会带 `-fixture` 后缀。默认 `native` 缺少权重会直接报错，不会自动切到测试后端。

```bash
python -m pip install -r serving/requirements.txt
python -m serving.doctor --backend fixture --dp 1 --ep 1
python -m serving --backend fixture --dp 1 --ep 1
```

另开终端使用同一 Python 环境执行。第一个命令验证四类生成 API，第二个命令跑流式请求，第三个命令单独验证合成 KV 传输。

```bash
python -m serving.verify --allow-fixture --vision
python -m serving.bench --allow-fixture --requests 12 --concurrency 4 --max-tokens 16
python -m serving.kv_probe
```

`Ctrl+C` 停止服务。要在本机启动分离架构，在三个终端中以相同环境变量 `BACKEND=fixture` 和 `DEEPINFER_PD_SECRET` 运行第 3 节的三个启动命令，保留默认回环地址。也可以直接运行[集成测试](docs/online-validation.md)，测试会自行分配端口并关闭进程。

<a id="normal"></a>
## 2. 用真实模型启动单组服务

以下示例用 Linux Bash。优先按文章的昇腾 950DT、单机 8 卡、DP8/EP8/CP1 设计。NVIDIA 入口面向 SM100，构建和运行都需设置 `DEEPINFER_ACCELERATOR=nvidia`。不要在同一套虚拟环境内混用两个平台的依赖。

先加载站点的 CANN 9.3 开发环境，准备 Python 3.12、GCC/G++ 13 及可信的本地完整模型目录。首次构建需要获取固定版本的算子源码和 Python 依赖，详见[部署步骤](docs/online-deploy.md)。压缩包附带官方分词器和配置文件，**不含模型权重、已编译扩展、驱动和成品镜像**。加载器使用本地模型代码，请校验模型来源和分片摘要。

```bash
export DEEPINFER_ACCELERATOR=ascend
export DEEPINFER_MODEL_DIR=/models/DeepSeek-V4.1-Flash-1017
python3.12 -m venv .venv-online
source .venv-online/bin/activate
bash deploy/online/build.sh native
source deploy/online/environment.sh runtime
bash deploy/online/start.sh normal --check
bash deploy/online/start.sh normal
```

上面的最后两行等价于向 `python -m serving.doctor` 和 `python -m serving` 传入同一组配置。先确认预检成功再执行启动命令。启动脚本支持在角色后追加任意标准选项。原生组自行派生 rank，不要再用 `torchrun` 或多个 Uvicorn worker 重复加载同一组设备。

```bash
curl -fsS http://127.0.0.1:8000/ready
python -m serving.verify --vision
python -m serving.verify --advanced
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"用一句话介绍预填充。"}],"max_tokens":128,"stream":true}'
```

仅在未启用密钥的回环环境使用上面的 curl 示例。绑定非回环地址前给公共入口配置 `DEEPINFER_API_KEY`。客户端用 `Authorization: Bearer …` 或 `x-api-key`。命令行验证与压测工具从环境变量读取密钥。建议接入 TLS 反向代理、关闭 SSE 缓冲、配置限流与访问控制。`/health` 和 `/ready` 免鉴权。`/metrics` 跟随 API 鉴权。单个实例共享一个信任域。

<a id="split"></a>
## 3. 双机 1P1D

**两台 8 卡 950DT 优先用[双机部署工具](docs/online-950dt.md)。** 一份私有 JSON 统一生成 P、D 和 Proxy 参数，包含端口检查、八对链路探测、进程监督、单组基线和逐 rank 验收。下文保留手工部署方法，适用于 Proxy 独立部署、纯 P 或自定义并行度。手工部署前也需加载运行环境。

```text
客户端 ── HTTP / SSE ──► 公共 Proxy ── 请求 ──► P 组 8 个 rank
                            │                   │ 预填充、首 token、快照
                            │                   │
                            └── 交接票据 ──► D 组 8 个 rank
                                                │ 按同号 rank 向 P 拉取缺块和状态
客户端 ◄── HTTP / SSE ─── 公共 Proxy ◄──────────┘ 恢复成功后发首 token、继续解码
```

P、D 各自加载完整检查点，组内采用独立的专家并行通信。Proxy 可放在独立 CPU 机器，安装 `serving/requirements.txt` 即可。P 与 D 端口只对内网开放。示例使用私有 IPv4 地址，请按实际主机替换。三个终端分别设置相同的下列变量，并通过站点密钥系统注入一致的 `DEEPINFER_PD_SECRET`，使用至少 16 个可打印 ASCII 字符。公共 API 密钥应单独生成并仅配置在 Proxy。

```bash
export P_IP=10.0.0.11 D_IP=10.0.0.12
export DP=8 EP=8 CONTEXT=32768
export DEEPINFER_ACCELERATOR=ascend
export DEEPINFER_USE_NEXTN_DECODE=5
export DEEPINFER_BATCH_INVARIANT=1
export DEEPINFER_ENABLE_MTP_VARLEN=0
export KV_TRANSPORT=tcp
```

在 P 机器和 D 机器分别按第 2 节完成构建，设置各自的 `DEEPINFER_MODEL_DIR`。先在对应命令的角色后加 `--check` 运行预检。依次启动，每个命令占用一个终端。

```bash
# P 机器，监听 P_IP:8100 与 P_IP:19700..19707
bash deploy/online/start.sh prefill

# D 机器，监听 D_IP:8200，并向 P_IP 建立 KV 连接
bash deploy/online/start.sh decode

# Proxy 机器，默认监听 127.0.0.1:8000
bash deploy/online/start.sh proxy
```

- 手工启动 Proxy 默认使用随包的 `serving/vendor/v41-tokenizer`。如果检查点中的 `config.json` 或 `tokenizer.json` 有变化，请在 Proxy 上也指定包含**同一份文件**的 `DEEPINFER_MODEL_DIR`。部署指纹包含文件原始字节、`--revision`、并行规模、后端和上下文上限。P/D 另比对权重索引映射、分片大小、通信参数和各 rank 的 KV 布局。两端均加 `--hash-weights` 可以核对完整分片内容。更新时三端一起更新。
- 三端 `P_IP`、`D_IP`、`P_PORT`、`D_PORT` 一致。`KV_PORT` 为 P 的数据端口起点，默认 19700。启用 Gloo 或 HCCL 另需 `KV_FABRIC_PORT` 起始的端口，默认 19800，及平台集体通信网络。控制面使用 Bearer 鉴权，KV 握手及票据使用 HMAC，签名不加密内容。生产流量须走隔离的受信任加密网络。
- 可用 `API_HOST`、`API_PORT` 调整公共地址。启动脚本默认 P 用 eager、批预算 32768、显存比例 0.80，D 用批预算 16384、显存比例 0.72。默认每个 rank 16 条活跃序列、128 条等待。上下文上限包含图片展开和输出。两侧还受实际可用块数限制。昇腾应核查每卡可用的 1 GiB HBM 大页，任一 rank 不足都可能导致整组初始化失败。
- 先用 `python -m serving.verify --vision --advanced` 从公共入口验收，再按[逐 token 对照](docs/online-native.md)比较相同权重、采样种子和输入的 NORMAL 与 P/D 结果。两次启动可分时复用设备。验收时先停掉会占用同一组卡的旧实例。
- 只测 P 时只需 P 节点与 `bash deploy/online/start.sh prefill-only`。此 Proxy 只接受 `max_tokens=1`，不需要 D 节点，首个输出后在 P 留存可复用快照。

## 4. 运行参数与故障定位

```bash
python -m serving --help
python -m serving.bench --help
```

| 配置 | 默认 | 用途 |
| --- | --- | --- |
| `--max-model-len` | 32768 | 全请求上下文上限。稀疏索引需要最小候选容量，本模型建议至少 16384 |
| `--batch-tokens` | 32768 | 每步的 token 预算。长 prompt 分块执行，单张图片必须能放入一个批次 |
| `--kv-host-mb` / `--kv-device-mb` | 2048 / 0 | 每个 P/D rank 的可复用快照池，单位 MiB。设备池另占显存 |
| `--kv-stage-mb` | 2048 | 每 rank 在途交接预算。会受并发长请求及未领取票据影响 |
| `--checkpoint-tokens` | 32768 | 固定检查点间隔，须为 128 的倍数。发现新的共享边界时可补存状态 |
| `--tokenizer-cache-mb` | 64 | 每入口分词缓存预算，0 关闭。只为已校验的分词器开启安全分段 |
| `--queue-bytes-mb` / `--stream-buffer` | 512 / 256 | 本地组的请求大小预算与每路结果包数上限 |
| `--timeout` / `--startup-timeout` | 300 / 3600 | 请求总时限和原生组启动时限，单位秒 |
| `--kv-timeout` / `--drain-timeout` | 30 / 30 | 交接及关停时限，单位秒 |

服务端按 rank 报告队列、运行数、缓存和传输统计。先看就绪状态，再看 `deepinfer_rank`、`deepinfer_requests_total`、`deepinfer_tokens_total`、`deepinfer_first_token_seconds` 和 `deepinfer_duration_seconds`。内部首包和客户端首个可见文本的计时点不同。429 一般表示入口满载。503 应检查设备进程、KV 容量和同组健康。502 应检查 P/D 指纹、票据、超时和内网。任一设备进程异常时整组停止接收请求，需由外部进程管理器重启进程组。流式请求一旦开始，请检查 SSE 错误事件及终止标记。

<a id="bench"></a>
## 5. 长上下文压测

先通过一致性验收。将各端的 `CONTEXT` 一起设为 `139264` 并重启，给 131072 个输入 token 留出输出预算。确认权重、活跃块、暂存池和通信资源足够。以下为起步并发，使用固定长度的合成 token ID，不能替代文章的请求集。输出文件以排他创建方式保存，重跑时请用新文件名。

```bash
# 仅 P 或完整 P/D 均可，首 token 结束，不经过解码
python -m serving.bench --prompt-tokens 100352 --shared-tokens 97280 \
  --max-tokens 1 --warmup 16 --concurrency 8 --requests 64 --output p-98k.json

# 完整 1P1D
python -m serving.bench --prompt-tokens 131072 --shared-tokens 124416 \
  --max-tokens 1024 --warmup 16 --concurrency 8 --requests 64 --output pd-128k.json
```

按并发 8、16、32、64 逐级增加。每轮记录成功数、失败码、实际缓存命中率、客户端可见首字时间（TTFT）、首字之后平均每 token 时间（TPOT）、端到端延迟及 P50/P95/P99。命中率受路由、缓存容量和预热影响。`input_including_cache_per_s` 包含复用的 token，`input_uncached_per_s` 扣除命中量，`output_per_s` 独立统计成功请求的实际生成量。所有吞吐分母均为包含失败请求耗时的实测墙钟时间。首字未产生可见文本的请求计为失败。压测机也可能成为瓶颈。

文章所称 **94.18 万 token/s/卡** 是其报告的 7,534,736 个输入 token/s 除以 8，包含已复用的前缀。这里没有复测该结果，也没有按此推算生成速度。

## 6. 改造位置和边界

- [服务生命周期](serving/service.py)、[工作进程](serving/worker.py)和[多 rank 队列](serving/pool.py)负责常驻模型、持续组批、断连取消、超时和故障隔离。NORMAL 默认启用 ZOS，将单个 rank 也可触发预填充的尝试间隔调为 1，可用 `DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL` 调整。
- [原生交接逻辑](serving/native_pd.py)接管 P 端完成序列，D 在本地预留、恢复并提交。P/D 限 CP1 与同号配对，关闭 YoCo 截断。可开启[HCCL 设备直传](docs/online-kv.md)、同机共享 Host 缓存和[D 端异步调度](docs/online-native.md)。未实现跨机大 EP 和任意 P 对任意 D。
- [网关路由](serving/cluster.py)、[分词](serving/prefix.py)和[KV 判定](serving/kv.py)分别处理亲和性、编码和精确缓存命中。普通 NORMAL 路径使用上游活跃 KV，不启用 P/D 复用池。
- [协议层](serving/api.py)支持四种 API 的常用子集。Responses 默认使用本进程有界内存，可开启[持久化、幂等与任务接管](docs/online-advanced.md)和[独立状态服务](docs/online-response-hub.md)。非零频率和存在惩罚仍不支持。图片仅接受内联数据。服务只返回工具调用，不执行工具。
- [Host Engram](docs/online-engram.md)可选主机大表映射、按层并行查表和图回放前固定地址更新。默认沿用上游设备查表。尚需在目标设备验证端到端精度、稳定性和性能。
