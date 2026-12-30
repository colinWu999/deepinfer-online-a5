# 文章、官方源码与当前实现的对照

对照材料为用户提供的 2026 年 12 月 14 日文章《单卡94.18万TPS，从零构建DeepInfer在线推理服务，复现DeepSeek官方性能》和 [DeepInfer 主线 cdd32f0](https://github.com/deepseek-ai/DeepInfer/tree/cdd32f0ce5827ccdb817745d961d27c5353ec61e)。文章描述了作者的系统，交付包根据公开代码和原理独立实现。本文区分已有源码、执行过的本机验证与待现场验证的功能。部署从[双机手册](online-950dt.md)开始。

## 按文章章节核对

| 文章重点 | 当前代码与核对结果 | 仍需处理或验证 |
| --- | --- | --- |
| 1–2　构建镜像 | [构建入口](../deploy/online/build.sh)分开依赖、算子、引擎和运行层，支持原生构建、镜像归档、离线加载与清单校验。构建时测试 C++20、动态库、符号和 SHMEM 目录，运行时清除开发桩库路径 | 需站点提供 aarch64 开发镜像、驱动和 SDK。遇到不兼容的 BiSheng 系统头或 SHMEM 枚举会停止，未自动改系统头或猜测 ABI |
| 2　算子版本 | 以[固定提交](../deploy/online/fetch_vendor.py)恢复 ZIP 缺少的子模块。DeepSelect 在指定版本规避构建期 PCI 探测。FlashMLA 采用官方 `bfba1fdf`，文章用 `e5f35c4f`。DeepEP-Ascend 默认 `f5ea3045`，为缺失新符号的 CANN 提供 `4dfccac4` 选择 | 站点按[开发包符号](online-deploy.md)选择，需实测 wheel、算子前向、图与通信。没有替用户打包厂商二进制 |
| 3　常驻与分离 | [官方示例配置](../examples/_config.py)和[设备进程](../deepinfer/worker/base.py)作为并行基线。新增[常驻 rank](../serving/worker.py)驱动 `LLMEngine.step()`，在[调度器](../csrc/engine/scheduler.hpp)增加 P 取出、D 预留/提交、异常回收等接口。P 采样，D 恢复确认后发布首 token | 修改过的扩展必须重编。两端各自 EP8，分离时限 CP1。尚无 950DT 原生整机比对结果 |
| 4　前缀复用 | [选路](../serving/cluster.py)、[分词](../serving/prefix.py)和[精确 KV](../serving/kv.py)分开。共享边界补存检查点，活跃块、复用 HBM 和 Host 各有预算。[跨 rank 共享层](../serving/kv_shared.py)按快照异步发布，物理内容去重，校验末态后恢复 | CP1 下按本机进程组隔离。设备直传不强制回写完整主机副本，队列满跳过发布。WAL、主机副本和缓存预算需实测 |
| 5　增量与 HCCL | [设备通信](../serving/kv_direct.py)使用独立 CANN 通信域、设备缺块打包、跨流事件和不可变行 ID，支持链路降级。CPU Gloo 八对张量直传验收通过，另有 [CANN ABI 预检](../serving/hccl_check.py) | HCCL 未作 950DT 实测。设备上仍有打包与恢复复制，主机处理控制及校验。直传通道忙、故障和过大包可能降级 |
| 6.1　Host Engram | [主机查表](../deepinfer/model_executor/models/v4_modules/engram_host.py)共享文件映射，支持按层并行查表、D 图外索引读回、固定地址预取和 ZOS 更新 | 哈希回读会等待设备采样。实际 HBM 节省、pinned 内存、图跨流与生成一致性需要 NPU 验证 |
| 6.2　融合算子 | [MLP](../deepinfer/model_executor/models/v4_modules/mlp.py)已对 NPU 非 Prompt 分支传 `low_latency=True`。使用上游 [MLA](../deepinfer/model_executor/models/v4_modules/mla_attn.py)、[MHC](../deepinfer/model_executor/models/v4_modules/hc.py) 与 Gate 路径，配置阶段检查解码行数上限 | 需在目标软件栈核查真实头数、布局、缩放因子、图像掩码、图回放和数值。未验证所有融合算子组合。启动工具默认关闭周期性 EPLB 权重迁移 |
| 7.1　协议与状态 | [四类接口](online-api.md)、批量、多候选、流式事件、工具、评分、后台任务。增加[同机持久化](../serving/responses_persistent.py)和[跨主机共享](online-response-hub.md)，按租约接管、重算与核对已提交事件 | 仅后台任务可接管，跨进程不迁移活动 KV。状态服务本身仍需备份与故障恢复。非零频率和存在惩罚仍不支持 |
| 7.2　容量和调度 | [双机工具](../serving/pair.py)按真实块数、序列和暂存[计算预算](../serving/placement.py)。P 同步，D 可开 [ZOS](online-native.md)，覆盖预留、取消、邻居输出保护和延迟回收。记录 MTP 与连续调度计数 | D 图、可变草稿、ZOS 和 Host Engram 组合尚需实机逐 token 比对、长时间并发与显存峰值验证 |
| 8　性能 | [压测客户端](../serving/bench.py)区分成功和失败请求、输入、命中、实际生成、TTFT 与 TPOT。合成大块链路和长输入 HTTP 业务分别测试 | 缺作者的请求集、现场环境与原始基线。当前不提供模型吞吐或提速比例 |
| 9　跨机扩展 | 现有实现面向 1P1D，同号 rank 配对，故障时整组停止受理 | 未实现多对多 P/D、跨机大 EP 或专家跨节点迁移。文章也将大 EP 列为后续方向 |

## 可以量化的变化

在 CPU 张量测试里，文章规格的 784 行 KV 每行 114,048 字节。已验证前 760 行仍是可复用的原始数据时，P 从活跃块表读取最后 24 行，少读 86,676,480 字节。新行 2,737,152 字节加末态 9,653,952 字节，合计 12,391,104 字节。测试比较全量与增量快照内容，覆盖逐出、同键改写与非连续物理块。这里量化的是张量读取量，实际耗时取决于设备、缓存和传输。

文章的每卡 941,842 输入 token/s 来自 98K 场景的 7,534,736 除以 8，包含复用前缀。另一组 128K、512 并发的 33,267 是整套双机服务每秒输出 token 数。复测时分别保留总输入、实际命中、新计算输入、总输出、成功数、失败数及测量时间。两组数字分母和工作负载不同。

## 实机优先顺序

1. 统一两个节点的镜像与模型，使用 `safe + tcp` 通过 [check、link、record、compare、accept](online-950dt.md)。先定位首个有差异的 token 再调性能。
2. 保持输入和配置不变，切换 HCCL 验证八对通信。记录每对实际载荷、回退、首次建组、设备占用与峰值显存。再换 `long` 评估缓存和长上下文。
3. 单独比较图模式、可变草稿及复用池。压测时保留同一前缀分布，观察排队、命中、恢复提交耗时、接受率和尾时延。一次改变多个参数得到的差异不能归因到某个算子。
4. 将[五项进阶功能](online-advanced.md)逐项开启。用共享缓存命中、直传字节、TCP 回退、连续调度和取消回收计数解释数据，必要时回退到单项配置。
