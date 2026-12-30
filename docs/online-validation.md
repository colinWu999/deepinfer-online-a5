# 在线版验证记录

交付基线为 [deepseek-ai/DeepInfer cdd32f0](https://github.com/deepseek-ai/DeepInfer/commit/cdd32f0ce5827ccdb817745d961d27c5353ec61e)，分词器和模板取自 [V4.1-Flash-1017 版本 08c8657](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518)。根据提供的文章独立实现在线层，未取得文章作者的内部代码和现场请求集。

## 本地实测

环境为 Windows x86-64、Python 3.13.17、PyTorch 2.13.0 CPU、tokenizers 0.21.4。使用真实的 V4.1 分词器、参考编码模板、测试图片、合成 KV 和受控采样结果。服务端运行了真实的 ASGI 入口、多进程队列和套接字。测试环境缺少 Ascend、NVIDIA 加速卡和完整权重。

| 检查项 | 结果与范围 |
| --- | --- |
| 服务与构建用例 | **216 通过，3 跳过**。原生 C++ 调度器测试模块和两项 NPU Host Engram 实验未运行。4 条 SDK 及测试客户端弃用警告不影响此次断言 |
| HTTP 与客户端 | 覆盖 Chat、Completions、Responses、Messages、流与非流、多个候选、图片、工具结果、评分、历史、事件重放、幂等、取消和鉴权。测试使用 OpenAI Python 3.71.0 与 Anthropic Python 2.21.0 |
| 生命周期 | 本机 NORMAL 双 rank 及 P、D、Proxy 角色联调。检查断连回收、慢消费者、队列过载、指纹不一致、工作进程退出后拒绝新请求。验证仅 P 时无需 D，拒绝超过一个输出 token 的请求 |
| 分词与缓存 | 中文、分隔符、长前缀、停用字符串跨步、按图像摘要隔离、部分尾块、状态缺失退回、过期、篡改拒绝。核对上游模板和分词器文件的逐字节一致性 |
| 传输 | TCP 和 Gloo 分别传入合成 KV，验证缺块、重复传输、校验及清理。CPU PyTorch 张量验证非连续块表清零、收集与恢复。未运行 HCCL |
| 构建与部署 | Ruff、Python 语法、Bash 语法、依赖一致性、各角色预检。以本地 Git 仓库测试固定提交拉取和拒绝覆盖。用模拟 Docker 命令检查镜像归档控制流程，未构建或加载真实镜像 |

### 950DT 启动工具演练

在单台 Windows 主机回环地址运行 `pair init → link → up → status → accept` 与停止标记退出。TCP 使用 8 对 rank，Gloo 使用 2 对。传输探针使用下文的全宽合成块。常驻模型服务使用 `fixture`、小型合成块和真实 HTTP 客户端。每个 rank 均完成 256 token 冷请求和 257 token 扩展请求，后者实际恢复 256 token。Gloo 检查无 TCP 载荷回退。没有用模拟结果替代 `record / compare` 或 `--advanced` 的真机验收。

独立测试覆盖端口占用、预检中途退出、配置不一致、分片内容同长改写、各 rank 的块数与暂存限制、排队取消、票据主动回收和实际张量布局。对 Docker 包装脚本以模拟命令核对挂载、参数、密钥传递和报告路径。已从空目录按固定版本获取昇腾四个算子及其嵌套子模块，并单独核验可选 SIMT 检出。未在此环境编译相应 wheel 或构建容器镜像。

### 五项进阶功能复测

| 验证对象 | 已执行的检查 | 边界 |
| --- | --- | --- |
| 设备直传协议 | 两个独立 Python 进程，8 对 CPU Gloo，同时接收完整规格的三阶段合成张量。每对直传 108,721,536 字节，总计 869,772,288 字节，未发生 TCP 载荷回退。验证降级、超时隔离、设备持有期、篡改与缓存改写 | Gloo 验证相同的设备打包、掩码和控制协议。CANN 传输函数在本机仅用模拟对象与头文件检查 |
| Host Engram | 小型 safetensors 多线程预取、按层顺序、掩码和缩放、图输入地址稳定性、重复回放及异常回收 | CPU 张量和事件模拟。需在 950DT 运行真实哈希、图与多流测试 |
| D 端 ZOS | 延迟一步的驱动模拟、输出池失效、同批取消、异步额外预算、在途槽位保护及空闲排空。另做下方 AArch64 交叉编译 | 真机需执行九组基线和额外的 `compare --cancel-race` |
| 共享 Host KV | 3 个写进程竞争更新同一前缀，验证不混用末态。额外用独立写读进程发布 760 和 784 行的全宽快照，逐字节核对 1,544 行与两个末态，去重后有效载荷 108,721,536 字节 | 256 MiB 待写预算可容纳这两个请求，128 MiB 并发提交时限流跳过第二次发布，已核对计数。未测现场 tmpfs 带宽 |
| Responses | 用两个独立网关在首个增量发出后强制结束原生成进程。验证接管时无重复事件、工具 ID 稳定、输出差异时中止、旧租约失效、远程取消、重启、幂等和 TLS CA。另以 2 对 rank 启动 P/D/Proxy 和独立状态服务 | 使用本机回环、受控采样和测试证书。独立状态服务无主备自动切换，未测跨机故障下的可用性 |

本轮在共享层和 Responses 持久化开启时复跑双机工具演练。特意让不同 rank 的验收冷请求具有不同前缀，防止共享池使某条链路完全没有传输。检查每一对都有载荷、257 token 用例恢复 256，以及退出后临时目录和端口回收。另可按[进阶手册](online-advanced.md)执行真实设备检查。

### HTTP 长输入与并发复查

在本机启动 P、D、Proxy，DP1/EP1，P 与 D 均使用 `fixture`，上下文上限 139264。每组在正式计数前顺序预热 2 次。通过 HTTP 调用 `serving.bench`，每次校验 SSE 终止、输入计数、输出量与实际命中量。以下记录不提供模型吞吐。

| 输入 token | 共享 token | 输出上限 | 并发 | 成功 / 总数 | 合计命中 token |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100352 | 97280 | 1 | 4 | 12 / 12 | 1167360 |
| 131072 | 124416 | 9 | 4 | 12 / 12 | 1492992 |
| 1024 | 768 | 22 | 64 | 256 / 256 | 196608 |

第一组在 P 直接结束，后两组经过 D。测试后端使用合成小块和固定文本。另以 `kv_probe` 验证文章中的块宽，两个实验的内存和传输负载不同。源码包在独立目录解压后，以上 280 个请求和服务与部署测试均已重跑。测试端口在验收后关闭。

### KV 载荷

按每块 128 token、114048 字节和完整状态 9653952 字节构造输入。TCP 与 Gloo 对下表三步的接收内容和应用层张量字节数均验证通过。Gloo 在这台 Windows 主机上打印了本地地址连接重试告警，最终 `fabric_bytes` 为 108721536，`tcp_bytes` 为 0。

| 场景 | 张量字节 |
| --- | ---: |
| 先传 760 块与状态 | 96330432 |
| 扩至 784 块，只传 24 个缺块和新状态 | 12391104 |
| 完全相同内容再次发送 | 0 |

协议元数据、摘要和确认仍然需要网络通信。回归测试另外验证 P 在最后一帧确认前释放暂存额度，防止单槽连续请求误报容量不足。

### C++ 交叉编译

修改的 `csrc/engine/pybind_scheduler.cpp` 和 `pybind_sequence.cpp` 均包含新增绑定。使用 Zig C++ 0.15.2、C++20 和真实的 Python 3.12、PyTorch 2.13 头文件生成 Linux ELF 可重定位目标文件。

| 目标 | 编译检查 |
| --- | --- |
| x86_64-linux-gnu.2.35 | CUDA 13.2 头文件，`-O0` |
| aarch64-linux-gnu.2.35 | Ubuntu arm64 Python 开发包和 torch-npu 2.13.0 头文件，`-DWITH_NPU`，覆盖 `-O0` 及 `-O2 -fopenmp -fPIC -fvisibility=hidden` |

仅见原有 `pybind_sequence.cpp:64` 标量初始化的花括号警告。上述检查不覆盖链接、二进制加载、设备内核、集合通信或模型前向。交叉编译临时产物未放入交付包。

调度器包含 `PD_SCHEDULER_ABI=3` 版本标识。构建检查、部署预检和 P/D 引擎均检查该标识，阻止混用上一版缺少异步回收逻辑的扩展。另以 torch_npu 2.13 的真实 ARM64 HCCL 头文件交叉编译 [ABI 探针](../deploy/online/hccl_abi.cpp)，错误结构长度和类型值的负例被拒绝。实际 `libhccl.so` 的符号来源及 ABI 仍需在 CANN 环境运行 `python -m serving.hccl_check` 核查。

## 重跑本地测试

使用独立环境从源码根目录执行。普通电脑可另行按平台安装 PyTorch 2.13 CPU 版，以运行张量、Gloo 和 Host Engram 的 CPU 用例。在实际设备环境保留该平台构建使用的 PyTorch。

```bash
python -m pip install -r serving/requirements-test.txt
python -m pip check
python -m pytest -q -ra serving/tests deploy/online/test_deploy.py
python -m ruff check serving deploy/online
python -m ruff format --check serving deploy/online
python -m serving.kv_probe
python -m serving.kv_probe --transport gloo
```

复查长输入表时，三个终端都设置 `BACKEND=fixture`、`CONTEXT=139264` 和同一个测试专用 `DEEPINFER_PD_SECRET`。保留默认 DP1/EP1 和回环地址，在三端分别运行 `bash deploy/online/start.sh prefill`、`bash deploy/online/start.sh decode`、`bash deploy/online/start.sh proxy`。在测试机另开终端执行以下命令。

```bash
python -m serving.verify --allow-fixture --vision
python -m serving.bench --allow-fixture --prompt-tokens 100352 --shared-tokens 97280 --max-tokens 1 --warmup 2 --requests 12 --concurrency 4
python -m serving.bench --allow-fixture --prompt-tokens 131072 --shared-tokens 124416 --max-tokens 9 --warmup 2 --requests 12 --concurrency 4
python -m serving.bench --allow-fixture --prompt-tokens 1024 --shared-tokens 768 --max-tokens 22 --warmup 2 --requests 256 --concurrency 64
```

## 真机验收清单

以下项目在本地环境**尚未完成**，不宜将服务直接用于生产流量。

1. [构建本分支](online-deploy.md)并按[双机手册](online-950dt.md)在对应机器执行 `pair check p`、`pair check d` 和 `pair link`。独立校验权重文件的可信摘要，核查所有 rank 的设备可见性、空闲显存、大页与通信组。
2. 在目标机运行 `python -m pytest -q -rs serving/tests/test_native_pd_extension.py`，确认真正加载了新扩展且没有跳过。按[原生说明](online-native.md)先记录 NORMAL，再比较 1P1D 的 token ID、停止原因、图片和 128 token 块边界。启用 `--require-cache`。
3. 用 `python -m serving.verify --vision --advanced` 测真实端点。另行评判中文回答和图片内容，核对输入评分、工具参数与长文本一致性。开启 Host Engram 时执行[独立 NPU 测试](online-engram.md)和相同输入下的对照。
4. 在完全相同的输入上先测 TCP，再独立启用 HCCL。对照张量字节、辅助通道失败次数、传输耗时、设备显存峰值及退回 TCP 的行为。模拟请求中断和节点退出，确认队列、暂存和序列槽回收。
5. 按[长上下文压测](../ONLINE.zh-CN.md#bench)逐档放量，检查 p99、失败率、缓存实际命中和资源占用。将含缓存输入、未命中输入、生成吞吐分开报告。未取得文章所述 94.18 万输入 token/s/卡的本机复测结果。
