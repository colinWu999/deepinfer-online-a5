# 昇腾 950DT 双机进阶验收

本页接续[双机部署手册](online-950dt.md)。两台 Linux aarch64 主机各 8 卡，P、D 各自 DP8 / EP8 / CP1，Proxy 在 D。五项功能均有独立配置。初次部署保留 `safe + tcp`，用已通过验收的配置作回退点。模型服务和链路协议已有更新，**三端使用同一份新代码并重新编译原生扩展**。旧 `_C` 即使有同名接口，也可能缺少这次异步回收的改动。

## 1　实际操作顺序

先按双机手册完成构建、权重检查和基础联调。以下命令在源码根目录、加载 SDK 和虚拟环境后执行。不同阶段请用不同的配置文件和报告名。每次 `init` 只生成一次，随后通过安全通道将文件同步到另一台主机并保留 `0600` 权限。

| 阶段 | 新配置的关键参数 | 验证目标 |
| --- | --- | --- |
| 0 | `--profile safe --transport tcp` | 单组与双组 token 一致，所有 rank 有效 |
| 1 | 阶段 0 加 `--kv-shared-dir /dev/shm --kv-shared-mb 4096` | 同机跨 rank 恢复，在 HBM 热缓存关闭时测效果 |
| 2 | `--profile safe --transport hccl --zero-bounce --device-mb 1024 --kv-timeout 180` | 先测单对再测八对，确认实际直传字节和降级计数 |
| 3 | 在已验证的配置下加 `--decode-zos` | 连续调度、提前取消、相邻请求与槽位回收 |
| 4 | 保持其他设置，依次测 `--profile long` 和 `--host-engram --engram-workers 2` | 图回放、固定地址、主机常驻内存、数值和吞吐 |
| 5 | 资源足够时再用 `--profile article`，移除覆盖 HBM 的 `--device-mb` | 每 rank P64 / D128，15 / 18 GiB 热池，D 图与可变草稿 |
| 可独立启用 | `--responses-db /srv/deepinfer-state/responses.sqlite3` 或 `--responses-url https://state.example.org:8300` | 验证重启恢复、幂等、取消和任务接管 |

下面是一个**组合验收示例**。1024 MiB 是测通直传时的热池预算。改用 `article` 时通常需要更多空闲 HBM。该配置没有打开同机共享池，成功直传的载荷默认只驻留在设备。只在需要复用普通 Host 快照的场景另加共享选项。

```bash
python -m serving.pair init -c pd950-direct.json \
  --p-ip 10.0.0.11 --d-ip 10.0.0.12 \
  --model-dir /models/DeepSeek-V4.1-Flash-1017 \
  --profile long --hash-weights \
  --transport hccl --zero-bounce --device-mb 1024 --kv-timeout 180 \
  --host-engram --engram-workers 2 --decode-zos
python -m serving.pair plan -c pd950-direct.json
```

地址与权重路径需要换成实际值。两台机器各执行一次 `python -m serving.hccl_check`。按下表逐行执行，每行的链路测试两侧需要同时在线，先启动 P。服务或探针运行时不再启动占用同一批端口的另一组进程。

| 顺序 | P 主机 | D 主机 |
| --- | --- | --- |
| 本地检查 | `python -m serving.pair check p -c pd950-direct.json` | `python -m serving.pair check d -c pd950-direct.json` |
| 单对 | `python -m serving.pair link p --pairs 1 -c pd950-direct.json` | `python -m serving.pair link d --pairs 1 -c pd950-direct.json` |
| 八对 | `python -m serving.pair link p -c pd950-direct.json` | `python -m serving.pair link d -c pd950-direct.json` |
| NORMAL 基线 | 暂不启动 | `python -m serving.pair record normal-long.json -c pd950-direct.json` |
| 常驻服务 | `python -m serving.pair up p -c pd950-direct.json` | `python -m serving.pair up d -c pd950-direct.json` |

两端出现 `READY · native` 后，在 D 主机另开同一环境的终端，无其他流量时执行。

```bash
python -m serving.pair status -c pd950-direct.json --report before-direct.json &&
python -m serving.pair compare normal-long.json -c pd950-direct.json --cancel-race &&
python -m serving.pair accept -c pd950-direct.json --advanced --report accept-direct.json &&
python -m serving.pair status -c pd950-direct.json --report after-direct.json
```

若要隔离 Host Engram 带来的数值变化，另用相同模型、哈希模式、修订和上下文、未启用 Host Engram 的配置先生成一份 NORMAL 基线。将该基线交给开启 Host Engram 的组合执行 `compare`。只比较两端同时使用 Host Engram 的结果无法独立验证查表方案。

Docker 用法沿用[双机手册第 6 节](online-950dt.md)，生成配置时使用容器内模型路径 `/models/v41`。设备开关写在同一份 JSON 中。若设置 `--responses-db /state/responses.sqlite3`，D 机在 `check` 与 `up` 前都应导出 `STATE_DIR` 指向一个专用可写的宿主目录。`REPORT_DIR` 仍用于报告和 NORMAL 基线。开启 ZOS 时用 `bash deploy/online/container.sh compare d --cancel-race`。

## 2　看哪些数据才能确认生效

### HCCL 设备直传

[设备传输实现](../serving/kv_direct.py)使用独立通信域和 NPU 流。启动前按已安装的 CANN 头文件核对结构大小、数据类型和函数签名，检查动态库。P 冻结设备快照，D 通过不可变行标识确认实际命中的数据。仅缺失的行和状态进入设备包。接收端在消费流等待事件并持有存储，发生异常时隔离该直传通道。详见[握手、校验与降级](online-kv.md)。

- `link` 的三阶段期望分别为 96,330,432、12,391,104、0 字节。八对合计 869,772,288 字节，发送端和接收端分别统计，不能相加。每一对都要成功，不能出现 TCP 载荷、回退或通信失败。
- `accept` 为每对 rank 生成不同的冷前缀，避免其他 rank 先命中共享缓存。要求 `probes[].transport_delta.direct_bytes` 等于正数的 `fabric_bytes`，并检查 `tcp_bytes`、`direct_failures`、`fabric_failures` 与禁用标志。控制消息仍经 TCP。
- 直传覆盖成功传送的 KV 载荷。主机仍处理票据、行 ID、包头及少量校验结果。显存逐出可能引起 Host 回写，想隔离该开销可以加 `--host-mb 0` 并给足设备池。单通道正忙、超出包上限、设备调用失败或超时都可能走回退或报告错误。压测时对比两次 `status` 中的 `transfer_direct_bytes`、`transfer_direct_fallback_bytes`、`transfer_direct_busy`、`transfer_direct_oversize` 和 `transfer_direct_disabled`。恢复失效通信域需要有序重启相关服务。
- 设备包有额外的 HBM 峰值，外部复用池、活跃块、待传快照与通信缓冲需分别计入。不要在缺少剩余显存和站点网络验证时直接上 512 并发。

### Host Engram 与 D 端异步调度

[Host Engram](online-engram.md)读取文件映射中的大表。解码图回放前更新固定地址，首层由主线程处理，其余层在后台查表。P 使用 Eager。检查启动日志、主机内存压力、页错误、CPU 线程数量和锁页内存。V4.1 两层完整映射约 188.83 GiB，每台机器独立拥有对应页缓存，使用同一组真实文件才能在本机共享文件页。

[异步调度](online-native.md)只在 D 启用。Proxy 和 D 预算额外保留一轮验证位置，取消时先结算在途批次，保护同批其他请求。就绪报告中的 `geometry[].zos` 应为真。运行 `compare --cancel-race` 时检查有真实连续调度和相邻请求未丢失，排空后 `zos_pending`、`retiring`、`reserved_blocks` 应归零。Host 哈希读回依赖上一轮设备结果，可能减少重叠收益，需用实测时延判断。

在已编译扩展的目标机、停服且设备空闲时还可独立执行以下测试。确认没有因为缺少扩展或环境变量而跳过。

```bash
python -m pytest -q -rs serving/tests/test_native_pd_extension.py
DEEPINFER_TEST_HOST_ENGRAM_NPU=1 python -m pytest -q -rs serving/tests/test_engram_host.py
```

### 同机跨 rank 的 Host KV

[共享层](../serving/kv_shared.py)在每个 P 或 D 进程组下创建独立临时目录，按部署指纹、实际布局和块长隔离。`--kv-shared-dir /dev/shm` 选择本地内存文件系统，`--kv-shared-mb` 控制**整台主机该进程组**的有效数据预算。它与每个 rank 各自的 `--host-mb` 和 `--stage-mb` 独立。

- 每个 rank 有一条有界异步发布队列，等待发布中的完整快照合计上限取 256 MiB 与共享预算较小值。满时跳过当次发布，不阻塞模型等待空间。只接收已存在于 CPU 的完整快照。启用直传不会为共享而把整个 HBM 快照搬回主机。
- SQLite WAL 事务将 KV 行和末态一起发布。按物理内容摘要去重并计引用数。相同语义键再次出现时以完整版本替换。P 查询最长可恢复状态，D 普通传输按清单摘要查缺失行。读取前验证宽度和摘要。缓存损坏或繁忙时回到本地路径。
- 关注 `kv_shared_published`、`kv_shared_deduplicated`、`kv_shared_hits`、`kv_shared_hit_rows`、`kv_shared_wire_hits`、`kv_shared_dropped` 和 `kv_shared_failures`。`kv_shared_last_live_bytes` 是该发布者最近一次事务见到的全局值，多个 rank 不得求和。预算不包含页、索引、WAL、队列及读取副本，须为这些另留空间。
- 正常退出清理该组临时缓存。崩溃强杀时可能留下旧目录，下一次启动不会复用它。禁止将这个目录放在跨机网络文件系统。共享缓存是推理优化，无法代替模型权重或 Responses 历史。

### Responses 多实例状态

缺省使用单进程内存。需要同机多进程共享时，在 API 入口加 `--responses-db /绝对路径/文件.sqlite3`。准备服务用户专有目录，数据库在首次检查或启动时按私有权限创建。不同主机通过[独立状态服务](online-response-hub.md)接入 `--responses-url`，不共挂 SQLite 文件。二者不能同时指定。内容包含对话和工具结果，请保护磁盘和备份。

- 请求通过事务创建，幂等键由共享数据库唯一约束。客户端只读取已提交的事件，支持按序号继续订阅、查询、取消及删除。`store=false` 不写入本次请求。
- 只有后台任务可被其他健康实例接管。默认租约 8 秒，最多执行三次。接管从原输入和固定种子重新推理，比较已提交事件的滚动摘要，抑制重复前缀。内容不一致则以 `replay_mismatch` 结束。旧实例丢失租约后不能写入新结果。前台请求失主按中断处理。
- 这里恢复的是请求与输出事件。设备槽位不跨进程迁移，故障后可能重复计算。服务不会替客户端执行工具。多实例共享 Responses 不等于多套 Proxy 自动共享推理并发预算。推荐每组 P/D 对应一个调度入口，多个入口共享 Responses 时分别使用各自的引擎组。
- 默认最多 128 条，保留已完成记录 30 分钟，序列化数据软预算 128 MiB，每条事件窗口 2 MiB。运行中的数据可能暂时超出软预算。超过回放窗口时查询最终对象。单独的状态服务仍需站点做进程托管和备份。
