# 昇腾 Host Engram 查表

默认使用 DeepEP 设备查表。开启 Host Engram 后，两层大表和缩放因子从同机权重映射中读取，设备保留投影和门控参数、每步查表结果及解码图的固定输入。每步增加一次哈希读回、CPU 随机查表和选中行的传输。建议在 HBM 制约可用 KV 块数或并发量、主机有充足内存的情况下做对照。尚未在 950DT 上验证生成一致性、显存收益或速度。

## 启用与回退

在[双机部署](online-950dt.md)的 `python -m serving.pair init` 命令中追加 `--host-engram --engram-workers 2`。两个节点分发同一份配置。用 `python -m serving.pair plan` 检查各角色的 `host_engram`、`workers`、`eager`、`varlen` 和 `zos`。P 使用同步 Eager。D 由档位选择执行方式，`safe` 使用 Eager，`long` 使用解码图，`article` 还启用变长草稿。D 的异步调度单独通过 `--decode-zos` 开启。Host Engram 不要求打开异步调度。

手工运行单机 NORMAL 时，在进程启动前设置环境变量。以下示例先使用解码图和同步调度。每个实例内所有 rank 采用相同设置。

```bash
export DEEPINFER_ACCELERATOR=ascend
export DEEPINFER_ENGRAM_HOST_LOOKUP=1
export DEEPINFER_ENGRAM_HOST_WORKERS=2
export DEEPINFER_ENFORCE_EAGER=0
export DEEPINFER_ZERO_OVERHEAD_SCHEDULING=0
python -m serving --role normal --backend native --accelerator ascend \
  --model-dir "$DEEPINFER_MODEL_DIR" --cp 1 --dp 8 --ep 8
```

启动日志应出现 `Host Engram active`。要求小端主机、真实的昇腾模型权重、CP1 和每 rank 1–8 个后台线程，默认 2。线程数上限还受 Engram 层数约束。当前模型的两层解码图由主线程和一个后台线程完成。Eager 可同时预取两层。若 CPU 核数或内存带宽紧张，先试 1 个后台线程。fixture 不加载模型，不能用于判断此开关效果。

回退时，将双机配置的 `host_engram` 设为 `false`，或者在手工启动前将 `DEEPINFER_ENGRAM_HOST_LOOKUP` 设为 `0`。完整重启持有权重的进程。切换后重新检查可用 KV 块数，HBM 预算可能发生变化。

## 数据路径与生命周期

上游 [environ.py](../deepinfer/environ.py) 在 Ascend 上使 `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE` 为真。[userbuffer.py](../deepinfer/model_executor/parallel_utils/userbuffer.py) 将其取反后传给 DeepEP。当前锁定的 [DeepEP-Ascend f5ea3045](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/buffers/engram.py) 会拒绝 CPU RDMA 存储。昇腾的主机查表使用独立开关。其他算子仍需要 DeepEP。NVIDIA 沿用原路径。

1. [权重加载器](../deepinfer/hugging_face/weights.py) 保留表参数的 meta 形状，使用 safetensors 的 CPU 文件映射读取全局 FP8 权重及 UE8M0 缩放因子。同一台机器的 rank 需要映射同一份不可变文件，才能通过系统页缓存共享干净页面。建议使用本地存储。进程运行时不要覆盖、截短或替换权重。
2. [模型输入准备](../deepinfer/worker/model_runner.py) 采用原有压缩词表和 TileKernels 哈希。图文预填充先补齐图像掩码，图像位置的 `-1` 行号产生零权重和单位缩放，其他非法行号触发错误。全层行号在前向同步检查区外一次读回。原有 FP8 字节直接复制，每两个缩放字节打包成一个 int16。
3. [Eager 预取](../deepinfer/model_executor/models/v4_modules/engram_host.py) 按模型层次序提交有界数量的查表任务。后台线程仅执行 CPU 操作，主线程按顺序调用上游 [copy_streams](../csrc/copy_streams.cpp) 回传，后者跟踪固定页内存和流间依赖。前向异常时取消尚未开始的任务，等待已在运行的任务完成。
4. [图捕获](../deepinfer/worker/cuda_graph_runner.py) 前，按最大图 token 数为各层分配一组固定页暂存和设备缓冲。分配发生在 KV 容量估算之前。不同图大小共用连续前缀，缩放因子的列主序步幅为 `(1, 当前图 token 数)`。预热和捕获绑定同一组视图，直到对应图销毁。
5. 每次回放前从本步 `input_metadata_source` 取完整的 n-gram 窗口。同步路径的常规输入复制在图内，需单独将本步窗口送到设备。ZOS 路径直接读取已完成序列重排和草稿修正的设备窗口。两条路径均包含图填充行。主线程先派发后续层，再查第一层，按模型顺序写回固定地址后才提交图。变长草稿的耗时曲线预热和测量也执行这一步。
6. 回放入队后记录设备事件，下次复用前在当前流等待。随后的阻塞哈希读回也保证主机暂存可以重写。关闭时等待最后一次读完成，再释放暂存。

ZOS 下，本步哈希依赖上一步设备采样和本步序列重排。读回行号时，主线程会等待这部分设备工作完成。本步前向仍可与上一步的 CPU 后处理重叠，实际收益取决于主机查表和传输耗时。设备前向计时不含这些准备开销，请用端到端指标评判。

## 容量预算

随包配置两层共 768,022,850 行，每行 256 字节权重和 8 字节缩放。若两表全部驻留，单机共享的有效数据约 **188.83 GiB**，另需给 CPU KV 缓存、进程、暂存与页表预留空间。主机 RSS 可能重复计入共享页，结合 PSS、主缺页和磁盘读取量观察。低内存或冷页缓存会引入大量随机读。

每层每 token 查 24 行，两层合计回传 12,672 字节。P 每 rank 的 32,768 token 批次两层暂存合计约 396 MiB，未计 CPU 临时张量及分配器缓存。D 每 rank 的固定 HBM 和固定页暂存各约 `12,672 × max_num_seqs × (1 + NextN)` 字节。128 个序列且 NextN 为 5 时各约 9.28 MiB。不同图大小共享分配，不按图数量叠加。

## 验证

在仓库根目录执行 CPU 测试。使用小型真实 safetensors 和 PyTorch CPU 张量检查全局行号、字节布局、重复索引、掩码、并行查表、异常回收、多个图大小的地址复用以及模拟的流间事件顺序。

```bash
python -m pytest -q serving/tests/test_engram_host.py
```

在已构建 Ascend 扩展且可见设备的 Linux 主机执行单卡测试。第一项经过权重加载器和固定页复制。第二项使用实际 TileKernels 哈希，交替传入 CPU 和设备窗口，在两个流上回放 1 和 33 个 token 的图，并用 CPU 哈希参考逐字节核对两层权重与缩放。这项检查不包含完整调度和模型前向。

```bash
DEEPINFER_ACCELERATOR=ascend DEEPINFER_TEST_HOST_ENGRAM_NPU=1 \
  python -m pytest -q serving/tests/test_engram_host.py -k ascend
```

完整验收沿用[原始 token 对照](online-native.md)。建议先以设备查表的 NORMAL 记录基线，再对同一模型、并行度、上下文和采样配置开启 Host Engram，分别验证 P/D 同步 Eager、D 图、D 图加 ZOS。记录基线在 D 启动前执行，比较命令在两端就绪后执行。仅开启 ZOS 且已有独占测试窗口时才加 `--cancel-race`。

```bash
python -m serving.pair record normal.json
# 启动使用同一版检查点的 P/D，等待就绪后执行
python -m serving.pair compare normal.json
```

检查生成 token、评分、图文、跨块前缀复用、不同批次大小和取消后的下一批结果。再比较冷启动与页缓存预热后的峰值 HBM、可用 KV 块数、主机 PSS、主缺页、首字时延、每 token 时延及吞吐。
