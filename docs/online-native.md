# DeepInfer 在线推理的原生 P/D 接口

本分支在上游的 `EngineType.PROMPT` 和 `EngineType.COMPLETION` 调度路径之间传递实际 KV 与状态。P 端运行视觉编码、文本预填充和首个 token 的采样，D 端从第二个 token 开始解码。两个引擎各自加载同一个本地检查点。这里说明的是本分支的实现和验收方法，尚无真机性能或生成一致性结果。

## 必要配置

- 在目标 Linux 主机按仓库的构建说明重新编译本分支的 C++ 扩展。旧版的 `deepinfer._C` 缺少导入和回收接口。P 和 D 各自使用独立的分布式进程组。
- 分离模式要求每个 rank 使用 CP=1。每个组内仍可使用 DP、EP。P 与 D 的对应 rank 必须能够通过内部 KV 端口互通。空闲 rank 也要参加本组的 `has_unfinished_requests()` 归约，并在全组有工作时执行 `step()`。
- 保持相同模型修订、权重、分词器、KV 布局以及 `DEEPINFER_USE_NEXTN_DECODE` 配置。双方核对配置和分词器文件的摘要、部署标识、词表、EOS、草稿长度、层布局和每行字节数。布局指纹还校验每层索引、压缩 KV、SWA 与压缩器状态的实际视图，包括数据类型、行内形状、步幅和相对字节偏移。P 和 D 的本地块数、状态槽数与 `max_num_seqs` 可以不同。默认比较权重索引和分片大小。若需校验完整内容，在 P、D 两端都开启 `--hash-weights`。
- P 保持同步。D 可单独开启上游的异步调度 ZOS。双方都关闭 YoCo 截断和额外的预填充状态环。`stop_preempted_request=True`，`lookahead_tokens` 最大为 1。图像需要以完整的图像片段装入单个预填充批次。预填充阶段完成图像编码，D 端只接收展开后的 token 和缓存。
- 主机内存需容纳正在传输的请求、缓存和临时拷贝，设备也应为导出和恢复保留余量。单个请求的缓存字节数为 `ceil(prompt_len / block_size) * bytes_per_block + bytes_of_state_per_seqs`，其中 `prompt_len` 包含展开的图像 token。

## 传递与回收

1. `NativePD.prefill()` 经由 `LLMEngine.add_request(enqueue=False)` 创建序列，执行输入校验和结构化输出语法编译。仅当存在连续 KV 块和对应位置的完整状态时才恢复前缀，至少保留一个 token 供首轮采样。图像内容摘要参与缓存寻址。调度器已有排队工作时可退回完整预填充，避免后来的请求先占满槽位。
2. `post_schedule()` 清空新分配的物理行，包括尾块与填充区域。采样完成事件同步并且调度器提交该步后，`send_processed_prompts()` 按逻辑顺序收集 KV，保存检查点和完整状态行。该行包含 SWA、索引与压缩器状态，以及启用的草稿模型所需的状态。检查点仅在实际计算恰好抵达目标位置时保存。
3. 完成预填充时，`take_processed_prompts()` 从 P 端调度器移交已完成的序列。完整缓存已在 P 端暂存后才释放物理槽位。单个请求导出失败也执行回收。若首 token 已触发 EOS 或输出长度上限，P 端保存可复用的本地快照并直接结束请求。输入评分需要每个位置的 logits，这类请求在 P 端跳过前缀复用。首个输出的分数由 P 计算，在 D 确认接续后才与首 token 一起返回。
4. `take()` 取得签名交接数据。其中包含一次性票据、首 token、压缩的提示词 ID、图像摘要、采样参数摘要、随机种子和命中长度。内部控制面和 KV 通道都应运行在受信任的加密网络上。签名只提供真实性和完整性，提示词及缓存内容仍需链路加密保护。
5. `fetch_async()` 在后台拉取缺少的缓存行。D 端在引擎线程调用 `resume()`，校验签名与参数，在本地重新计算 Engram 压缩序列。C++ 的 `reserve_completion()` 原子预留块和状态槽，加入已采样的首 token，保留原始 prompt 长度及输出预算。此时缓存恰好覆盖 prompt，首 token 尚未写入 KV。
6. 完整状态写入本地槽位后调用 `commit_completion()`，序列进入 D 端的 `prompted` 队列。若恢复失败则释放新槽位。第一步读取 MTP 保留槽 0 的填充草稿，调度器为后续真实草稿分配私有槽。结构化输出在第一次解码时由新的 matcher 消费首 token 一次。调用者在 D 端恢复成功后才发布首 token。
7. 引擎线程在两个步骤之间处理取消，包括传输中的 future、待取票据、P 端分块等待队列、D 端待接收队列与运行队列。D 确认接续前若请求失败或中断，Proxy 向 P 发送 `/internal/release`，由对应 rank 主动丢弃尚未领取的票据。控制消息未到达时由 KV 服务器超时回收。退出时依次关闭桥接器、传输端点和引擎。

## D 端异步调度

新建双机部署文件时传 `--decode-zos`，或在手工启动 D 进程前设置 `DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1`。D 默认关闭该功能。切换需重启整组 D，所有 rank 使用同一设置。首次使用前请重新编译扩展，旧的回收逻辑无法处理仍有一步在途的完成请求。

| 时点 | D 端行为 |
| --- | --- |
| 第一次解码 | 恢复完成后立即发出 P 的首 token。提交第一个 D 步骤时，尚无上一步结果可发。 |
| 连续解码 | 官方 `Worker.execute_model_step` 先提交本步前向，再等待上步采样并处理其结果。上游按序列 ID 重排跨步数据，按实际接受的草稿数修正长度。空闲 rank 仍参与 CPU 进程组的归约及必要的占位前向。 |
| 接收新请求 | 对草稿长度 `N`，D 端在原有 `prompt + max_tokens + N` 预算上再预留 `N + 1` 个 token，按块向上取整后另留一个备用块。Proxy 和 D rank 使用相同计算。序列的 CPU token 和块表容量在提交前预留。 |
| 到达 EOS 或长度上限 | 已经提交的下一步不会再发送多余的 token。状态和 KV 仍计入该 rank 的预算，直到调度器经过完成队列和 `pre_sampler_sync` 释放物理槽。 |
| 取消 | 仍在拉取 KV 的请求可独立取消。运行中的请求触发本 rank 的 `flush_inflight_reqs()`，先复制同批其他请求的 token 和分数，再归还输出池和元数据池。仅丢弃被取消请求的输出。 |
| 空闲和退出 | 排空最后的占位步骤，释放延迟归还的对象。关闭桥接器时再检查一次，防止无下一轮调度时留下借用对象。 |

在私有 `/internal/status` 的 D 端数据中，`geometry[i].zos` 反映实际开关。`ranks[i].zos_steps` 统计有真实请求的提交次数，`zos_overlap_steps` 统计提交时上一步也含真实请求的次数。它们验证了调度顺序，实际设备时间重叠比例和吞吐仍需真机测量。空闲后检查 `zos_pending`、`retiring` 和 `reserved_blocks` 均归零。

## 验收

在仓库根目录运行以下测试。

```bash
python -m pytest -q -rs serving/tests/test_native_pd*.py
```

普通测试通过本机 TCP 实际传输测试 KV，使用 NumPy 模拟槽位和调度器。`test_native_pd_zos.py` 用延迟一步的驱动和会失效的输出对象检查 NORMAL 与 D 的取消、同批输出保护和收尾。安装 PyTorch 时也用 CPU 张量验证实际的槽位清零、收集、传输与恢复操作。安装 PyTorch 且已构建原生扩展时，`test_native_pd_extension.py` 使用真实 C++ 调度器、CPU 张量和单进程 Gloo，覆盖分块边界、草稿填充、压缩 ID、首 token 计数、连续调度两步后再提交上一步结果、终止及取消路径。跳过该文件意味着原生调度器仍需验证。pytest 不会调用模型前向。

## 分批比对原始 token

采用[双机部署文件](online-950dt.md)时，可直接在 D 上执行 `python -m serving.pair record normal.json` 和 `python -m serving.pair compare normal.json`。两次均由配置文件生成参数，后者自动要求 128 token 命中。基线含权重索引摘要，启用全量哈希时还包含分片内容摘要。下面的独立调用用于手工部署，参数与摘要模式须一致。

先运行下面的命令。它会在本机启动一组 NORMAL 进程，完成九个案例后退出并释放设备。程序只使用固定的合成输入和仓库内的胡萝卜图片。第 2 版基线文件保存模型与输入摘要、实际输出 ID、每步输出数量、提示词长度、停止原因和评分案例的对数概率。旧版基线需重新生成。请指定一个尚不存在的文件。

```bash
export DEEPINFER_BATCH_INVARIANT=1
export DEEPINFER_ENABLE_MTP_VARLEN=0
export DEEPINFER_USE_NEXTN_DECODE=5
python -m serving.tests.test_native_pd_parity record normal.json \
  --accelerator ascend --model-dir /models/V41 --dp 8 --ep 8
```

随后启动匹配的原生 P 和 D 服务，保留上述环境变量。比较进程只需要配置和分词器文件，不加载权重。将内部鉴权密钥放入 `DEEPINFER_PD_SECRET` 环境变量，并指定受信任的 P、D 内网地址。示例假定两个端口都可在本机访问。

```bash
python -m serving.tests.test_native_pd_parity compare normal.json \
  --model-dir /models/V41 --dp 8 --ep 8 \
  --prefill-url http://127.0.0.1:8100 --decode-url http://127.0.0.1:8200 \
  --require-cache
```

P 和 D 的请求都固定发往第 0 个 rank。比较覆盖输出上限为 1、127/128/129/257 个输入 token、固定种子的采样、输入和续写评分、正则约束和图文输入。脚本检查 D 的第一个包是否只包含 P 已采样的首 token，随后经生产代理的 `Remote.stream` 合并分数，逐个对照所有输出 ID。评分案例还要求完整计算输入，逐项校验输入和每个输出 token 的分数，绝对误差上限为 0.0001。任一差异超限会报告对应案例并以非零状态退出。`--require-cache` 额外要求 129 个输入 token 的案例精确命中前一个 128 token 前缀，需要 P 端能容纳相应缓存。

`tokens_per_step` 展示每步实际发出的 token 数，方便观察推测解码。一个解码步骤产生多个 token 说明有草稿被接受。若始终为 1，请结合引擎统计检查实际验证和接受的草稿数量。批次和调度可能改变步骤划分，基线比较只按最终 token 序列和分数判定。

启用 D ZOS 的双机部署执行 `python -m serving.pair compare normal.json --cancel-race`。手工部署可在上述 `compare` 后追加 `--require-zos` 和 `--cancel-race`。前者要求全部 D rank 已开启 ZOS，第 0 个 rank 有实际连续调度记录且最终排空。后者额外要求独占验收窗口，第 0 个 D rank 可并发处理至少两个请求。探针让一条长生成持续解码，等另一个请求收到首 token 后断开长请求，逐项核对幸存请求和后续请求与 NORMAL 的差异。若未观察到 `zos_cancel_flushes` 和 `zos_preserved_packets` 同时增长，探针会报错，即使输出内容一致也不会宣称验证了取消时的批内保护。

真机验收建议使用相同修订、相同随机种子、单请求、`DEEPINFER_BATCH_INVARIANT=1` 和 `DEEPINFER_ENABLE_MTP_VARLEN=0`。先比较 NORMAL 与分离服务的贪心输出，再覆盖有随机采样、语法约束、图片、长上下文以及同一前缀命中的请求。测试块边界前后和 `max_tokens=1`，核对首 token 只发一次、停止原因、输出长度以及取消后空闲槽位数。分别在传输前后断开客户端，验证后续请求可正常完成。
