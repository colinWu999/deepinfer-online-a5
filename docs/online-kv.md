# DeepInfer 在线版的 KV 交接和缓存

本文对应 `serving/kv.py`、`serving/kv_transfer.py`、`serving/kv_direct.py` 及 `serving/native_pd.py`。适用于 P 和 D 两组相同 DP、CP=1 的部署。单引擎 `normal` 模式仍由 DeepInfer 管理活跃序列，不会自动开启这里的跨请求复用。

## 跑一次不需要模型的验证

在仓库根目录激活已安装 NumPy 和 pytest 的 Python 环境。

```bash
python -m pytest -q serving/tests/test_kv.py
python -m serving.kv_probe
```

第二条命令在本机临时端口运行 P 和 D 的真实 TCP 握手。它使用合成的随机字节，按每块 128 个 token、114,048 字节、每份状态 9,653,952 字节模拟一次 98K 请求。实际推理时，块宽和状态宽取自模型与编译后的引擎。

| 步骤 | D 需要的数据 | 应收到的张量字节 |
| --- | --- | ---: |
| prime | 760 块和对应的状态 | 96,330,432 |
| extend | 补足到 784 块，更新末态 | 12,391,104 |
| repeat | 完整命中 | 0 |

每一步都会校验返回数据和接收量。统计不含认证、摘要清单、缺块掩码、TCP 包头及代理控制消息。输出的耗时只描述本机这次合成数据运行，不能换算成模型生成速度。

## 950DT 双机启动前验证

在启动 P、D 模型进程之前运行 `serving.kv_link`。它只生成随机测试字节，不加载权重、用户请求或历史缓存。两端使用服务的 KV 协议和所选传输实现。先在隔离私网上测试一对设备，再并发测试全部设备。探针独占服务的 KV 端口，并额外使用 P 的一个临时控制端口。

1. 两台机器使用同一份代码、Python 和 NumPy 环境，在容器中确认 CANN、PyTorch 与 torch_npu 可用，设备已映射并且空闲。将同一个随机密钥通过安全方式注入两台机器的 `DEEPINFER_PD_SECRET`，长度至少 16 字节。示例中的 `P_IP` 在两端都设置为 P 的同一个可达私网 IPv4 地址。不要将密钥写进命令行或贴进排障日志。
2. 双端按照下方示例设置参数。可以先将 `--transport hccl` 改为 `--transport tcp`，隔离路由、端口和签名问题。探针核对双方参数与随机挑战，除了角色和各自的卡号映射，运行参数必须一致。

```bash
# 两台机器各执行一次，按实际分配的卡号设置可见列表
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_VISIBLE_DEVICES="$ASCEND_RT_VISIBLE_DEVICES"
args=(--host "${P_IP:?set P_IP}" --transport hccl --kv-port 19700 \
      --kv-fabric-port 19800 --control-port 19900 --timeout 90)
# 验证设备直传时两端均追加这一行。测试辅助进程或 TCP 时省略。
args+=(--zero-bounce)
```

3. 先在 P 执行发送命令。等终端出现 `KV probe ready` 后，在 D 执行接收命令。每一轮都需要重启两端探针。

```bash
# P
python -m serving.kv_link --role send --dp 1 "${args[@]}"
# D
python -m serving.kv_link --role recv --dp 1 "${args[@]}"
```

4. 单对通过后，保持两端的卡号顺序与计划上线的服务一致，分别执行下一轮。

```bash
# P
python -m serving.kv_link --role send --dp 8 "${args[@]}"
# D
python -m serving.kv_link --role recv --dp 8 "${args[@]}"
```

卡号优先取 `ASCEND_RT_VISIBLE_DEVICES`，其次取 `CUDA_VISIBLE_DEVICES`，两者均未设置时从 `DEVICE_OFFSET`（默认 0）顺序分配。rank 0 使用可见列表第一张卡。测试指定卡对时，可在 P、D 各自把两个可见性变量设成一张卡的物理编号并使用 `--dp 1`。双端并发的 `--dp 8` 测试还会覆盖多对同时建组、端口冲突和资源竞争。

**验收条件**是两端退出码都为 0，最后输出的 JSON 中 `verified` 为真，且每个 rank 都有结果。默认 `--rows 784 --hot 760 --width 114048 --state-bytes 9653952` 对应上表三步。对 HCCL，每个 rank 必须满足 `fabric_bytes=108721536`、`tcp_bytes=0`、`fabric_failures=0`。设备直传还要求 `zero_bounce=true`，每个 rank 的 `direct_bytes=108721536`、`direct_fallback_bytes=0`。只要有一个 rank 某一步回退，哪怕数据核对正确，探针也会报错并返回非零。这里的 TCP 字节只统计 KV 数据载荷，握手、摘要和控制消息仍经 TCP 发送。D 的 `fetch_ms` 包含建连、校验、首次建组等时间，未包括模型排队或推理。

| 现象 | 检查顺序 |
| --- | --- |
| P 等待超时或 D 连接失败 | P 的私网绑定地址、探针控制端口 19900、数据端口 19700 至 19707 是否可达，模型服务是否仍占用端口。 |
| 签名检查失败 | 双方密钥和参数，特别是探针地址字符串、DP、超时和三组端口。 |
| TCP 正常，HCCL 回退或超时 | 同一环境下的 torch_npu 导入、单卡可见性、容器设备权限、P 的 19800 至 19807 端口、HCCL 使用的网卡和其余通信端口。冷启动较慢时同时调大两端的探针超时和服务的 `--kv-timeout`。 |
| 单对正常，八对失败 | 检查重复卡号、各 rank 的 HCCL 日志、端口范围、容器内存和设备上下文数量。可先换卡逐对测试。 |
| 探针通过，服务中出现回退 | 探针运行时没有模型、EP 通信或推理显存占用。还需验证与模型通信并行运行时的资源、下文的通道统计和显存余量。 |

探针使用 HMAC 为控制帧认证，临时票据密钥与模型服务分开。两端分别生成可复核的合成数据，结果中不包含密钥、票据、KV 内容或摘要。测试完成后关闭临时控制端口的放行规则。只有部署在两台目标主机、选择 `--transport hccl` 并通过全部检查，才能据此判定对应卡对的 HCCL 数据链路已通过启动前检查。

## 进程、端口与信任边界

每个 P rank 创建一个 `KVServer`，监听 `--kv-bind` 上的 `--kv-port + rank`。每个 D rank 由 `KVClient` 主动连接 `--kv-host` 上相同编号的端口。DP8 使用默认基础端口时，需要从 D 到 P 放通 TCP 19700–19707。多机时要在 P 上指定 D 可达的私网绑定地址，在 D 上将 `--kv-host` 指向 P。建议使用固定私网 IP，避免域名解析造成额外等待。

- 将每个部署的 `DEEPINFER_PD_SECRET` 设为独立的随机密钥，例如使用 `python -c "import secrets; print(secrets.token_hex(32))"` 生成。P、D 和代理共享同一个部署密钥。请勿将密钥写入镜像、代码仓库或日志。
- 只允许同一部署的节点访问 P、D 和 KV 端口。**HMAC 提供完整性和身份验证，TCP 载荷未经加密。** 涉及敏感材料时，应让整个内部控制面和数据面通过受保护的加密私网或隧道。
- 显式设置相同的 `--revision`，推荐使用不可变的模型快照标识。P、D 使用相同权重、分词器、配置、压缩布局、推测长度和运行参数。服务只核对配置、分词器及运行时布局等信息，没有重新哈希全部权重分片。需由部署系统校验权重一致性。
- HBM 缓存驻留在各自 rank 进程内。跨用户工作负载若有不同信任域，应隔离部署并分别使用密钥、模型命名空间及端口。缓存命中时间可能泄露相同前缀的使用情况。

## P 怎样选恢复点

每个逻辑块的 SHA-256 输入都包含上一个块的摘要。链头纳入部署命名空间、块大小以及按顺序计算的图片摘要。token 按固定小端 uint32 编码。相同尺寸的不同图像、前一段文本的变化或不同分块布局都会改变后续键。短尾使用独立的键类型。

1. 从开头逐块匹配，在第一个缺口停止。只使用完整块，并至少留下一个输入 token 供 P 产生首个输出。得到 `kv_matched_tokens`。
2. 反向寻找具有完整 SWA 与压缩状态的最远位置。较早的状态无法与后来被替换的行组合。实际可恢复长度记作 `hit_tokens`。
3. 引擎按 `--checkpoint-tokens` 设置稀疏检查点。若连续 KV 超过可恢复位置，就把连续匹配边界加入检查点。原生桥还会排除落在图片内部的位置，并检查调度器能否分配所需槽位。使用率应按实际恢复结果解读。
4. 默认纯 Host 缓存下，引擎以本轮实际恢复的完整行或同一请求已经保存的检查点为起点。P 记录这些行的键和写入代次，准备下一次导出时逐行检查。只要有一行被逐出、同键被改写或重新插入，就从活动块表重新读取。全部通过时，P 在锁内取得不可变字节的强引用，随后释放锁，只把新增行的物理编号传给设备的 `index_select`。导出过程中发生逐出不会改变已保留的字节。
5. 每次都按本轮结果导出尾块和完整末态。预热检查点、`max_tokens=1` 的正常结束和交给 D 的最终快照都走同样的检查。设备复用池开启时保留整表读取路径。P 暂存容量仍按完整逻辑快照计费。

例如共享前缀为 97,280 个 token，而可用状态只保存到 65,536。第一次仍需从 65,536 继续，并在 97,280 处补存状态。下一次若全部数据还在，就能从 97,280 继续。这里还依赖原生调度器实际切到该边界。

以 100,352 个输入 token、命中 97,280 个 token 为例，若最后一段直接导出，P 只需从设备块表读取 24 行。按示例行宽计算，新增 KV 为 2,737,152 字节，比读取全部 784 行少 86,676,480 字节。末态仍占 9,653,952 字节。此处衡量导出量，P 恢复前缀时仍需把对应数据写入活动槽位。D 的网络补传量取决于 D 本地实际持有的数据。

查 P 端每个 rank 的 `kv_gathered_rows`（导出时请求设备读取的行数）、`kv_gather_saved_rows`（因已有 Host 快照跳过的行数）和 `kv_gather_fallbacks`（导出前有效性检查失败而退回整表的次数）。这些数字包含中间检查点和正常结束时的快照，未计入末态。执行 `python -m pytest -q serving/tests/test_native_pd.py` 可验证读取的物理索引、逐出与改写回退，以及完整快照的一致性。

## D 怎样补齐缺块

控制面传递带签名的短期票据及请求元数据。票据绑定了随机 ID、完整前缀摘要、块宽与状态宽。P 校验连接上的随机挑战响应后，原子取走一次性票据。双方随机数参与后续认证，收到过的旧消息不能用于新的会话。

默认 Host 路径中，P 发送经过 HMAC 认证的物理 SHA-256 清单。D 针对每一块、短尾和最终状态独立比较本机缓存中的实际字节摘要，返回认证过的缺失掩码。即使前缀相同，物理内容有变化也会重传。D 收齐所有需要的行、核对每个摘要和最终确认后才写入主机缓存。任一环节超时、截断、认证失败或容量不足，整个交接失败，不能继续生成。票据一旦领取即被消耗，重试须从新的预填充请求开始。

默认路径中 P 的传输线程不调用设备 API。D 的网络线程先查询 Host 缓存，原生引擎还会按带认证的物理摘要查询 Host 缺失的 HBM 行，包括短尾和完整末态。即使 Host 配额为 0，只要热块仍在设备上，也能免去对应的跨机传输。取得的设备行在等待调度时被临时保留，现有行都在使用时，缓存可以放弃新行的驻留。实际张量复制只在引擎线程执行，再写入调度器分配的本地块表和状态槽。传输失败会立即归还保留额度，成功结果在消费或取消并释放引用后归还。P、D 之间不传递设备指针、进程私有地址或 Python 序列化对象。

## 容量和排障

| 参数 | 作用与建议 |
| --- | --- |
| `--kv-host-mb` | 每个 rank 的主机 LRU 有效数据预算。默认 2048 MiB，DP8 每台机器最多约 16 GiB 作为该层有效载荷。设为 0 会关闭 Host 复用，传输中的临时缓冲仍需主机内存。 |
| `--kv-device-mb` | 每个 rank 的额外设备热块预算，默认 0。P 侧热块逐出后可落到 Host，D 侧保留已校验的设备副本并独立查缺。建议先验证默认设置，再为活跃序列、工作区及临时张量留出空间后适当增大。 |
| `--kv-stage-mb` | 每个 rank 的 P 暂存或 D 接收有效载荷预算，按完整逻辑大小保守预留。未领取的票据到期会自动释放。 |
| `--kv-timeout` | 单次已开始的网络交接时限。连接、摘要、掩码和张量共享同一时间预算。排队时间与控制面超时另外计算。 |
| `--kv-transport` | 默认为 `tcp`。可选 `gloo` 在 CPU 上验证独立通信组，`hccl` 在昇腾设备上实验同一传输路径。 |
| `--kv-zero-bounce` | 双侧 native Ascend 开启 HCCL 设备直传。需配合 `--kv-transport hccl` 并为两侧设置正数的 `--kv-device-mb`。 |
| `--kv-fabric-port` | 仅对 Gloo/HCCL 生效，每个 P rank 使用一个额外的独立通信组初始化端口。 |
| `--checkpoint-tokens` | 检查点间隔，默认 32,768，应为块大小的正整数倍。减小可增加可恢复位置，同时会增加快照内存及拷贝开销。 |

LRU 的状态预算默认不超过本层容量的一半，短尾每层最多 64 份。上述限制按有效载荷计算。进程总内存还包括调度器、对象开销、临时拷贝、已完成但尚未消费的请求结果和系统缓冲区。请按真实请求长度分布控制并发。加速卡内存紧张时应先减小 `--kv-device-mb` 和 `--max-num-seqs`，再观察活跃块利用率。

排查首字延迟时应同时比较 P 的 `kv_matched_tokens`、`hit_tokens`，D 的 `missing_blocks`、`missing_states`、`received_bytes`、`skipped_bytes`、`transfer_microseconds`，以及 P 的 `staged_bytes` 和 `expired`。传输计数是进程启动后的累计值，比较相同观测窗口的增量。若 D 已有全部 KV 但末态不同，仍会传输一整份状态。

服务端每个 rank 的 D 侧统计可按下表核对。正在使用的缓存属于设备配额的一部分。

| 字段 | 含义 |
| --- | --- |
| `transfer_wire_host_hit_bytes` | 依靠 Host 副本省去的跨机字节。两个层级都有同一行时计入这里。 |
| `transfer_wire_device_hit_bytes` | 只有 HBM 副本可用时省去的跨机字节。此项与上一项之和等于 `transfer_skipped_bytes`。 |
| `transfer_full_hits` | 块、尾行和末态都无需传输的次数。 |
| `kv_device_hit_bytes` | 引擎实际从已有设备热块恢复的字节，可能与 Host 命中有重叠。 |
| `kv_device_promoted_bytes` | 累计新写入 D 侧设备缓存的字节。 |
| `kv_device_pinned_bytes` | 当前为待消费结果保留的设备字节，多个请求共享同一行时只算一次。 |

## 可选的 HCCL 设备直传

通过 `serving.pair init` 创建配置时，增加 `--transport hccl --zero-bounce --device-mb 512`。512 MiB 是方便验证上述合成样本的每卡热缓存示例，实际部署按模型可用显存调整。直接启动时，P、D 均加 `--kv-transport hccl --kv-zero-bounce --kv-device-mb 512 --kv-fabric-port 19800`。环境变量 `PD_HCCL_ZERO_BOUNCE=1` 也会打开设备直传。先按上文在目标容器跑带 `--zero-bounce` 的单对和多对探针，再加载模型做服务验收。

每对 rank 在模型进程中用 CANN 的 [HcclRootInfo](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/hcclug/docs/en/api_ref/comm_mgr_c/data_type_definition/HcclRootInfo.md) 组成独立双成员通信域，P 为 0，D 为 1。独立线程在专用 NPU 流上调用 [HcclSend](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/hcclug/docs/en/api_ref/comm_op_interface/HcclSend.md) 和 [HcclRecv](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/hcclug/docs/en/api_ref/comm_op_interface/HcclRecv.md)，保留引擎原有的默认通信组和 EP 通信域。初始化时先运行 `serving.hccl_check` 的头文件及动态库 ABI 校验。CANN 开发头文件、对应运行库和 C++ 编译器需要在当前容器可用。

1. P 在引擎流上保存独立的 KV 行和末态快照，记录完成事件。每份不可变设备内容分配随机的 32 字节标识。相同逻辑前缀只有在设备逐字节比较相等时才能沿用标识，主机只读取比较结果。若旧行已被逐出或改写，重新分配标识。短尾和末态同样单独比较。
2. D 按已签名的清单查询本地 HBM，并把命中行保留到消费结束。该路径的标识与默认路径的 Host 摘要独立。只要 D 持有全部匹配行，双方就只交换控制消息。P 等待快照事件，在设备上拼接缺失的连续行段和末态。传输前后会同步专用流，避免裸指针先于设备操作完成而失效。
3. D 校验完成后，将接收包切成设备视图并记录事件。引擎流等待该事件并登记接收包的流所有权，再组合热块与新行，复制到独立的引擎张量和热缓存。待消费包仍占用接收配额。取消、超时及同步失败不能提前把仍在设备使用的存储交给下一次收发。

**零主机中转的范围是成功直传的 KV 数据载荷。** 仍有设备 gather、拼包、解包、缓存写入和活动槽复制。主机处理票据、标识、缺块掩码、48 字节包头和校验结果。P 端启用 Host 后，设备逐出或超出单项预算时仍可能发生缓存回写。若要排除回写，应关闭 P 的 Host 与共享缓存，并给足 HBM 预算。直传快照不会主动发布到跨 rank 主机池，Host 检查点及普通路径详见[同机共享与调优](online-advanced.md)。

**信任边界。** 双方校验会话、序号、长度、根信息和清单的 HMAC。设备按每 2,048 字节分别计算整数和与加权和，主机对归约结果做 SHA-256，再绑定本次会话认证。该校验用于发现传输错误，无法提供逐字节密码学认证。HCCL 数据面、TCPStore 端口和模型控制面都要限制在可信隔离网络内。需要对完整载荷做加密哈希验证时，使用默认路径。

**限制和恢复。** 每对 rank 同时只允许一份直传包，单次缺失载荷上限为 256 MiB。除热缓存和暂存配额外，还需为临时收发包、通信域、校验和活动张量留出显存。通道繁忙、模式不同或载荷过大时，P 只把缺失数据复制到 Host 并通过带 HMAC 和完整 SHA-256 的 TCP 补发。直传建组、收发和校验使用约 65% 的剩余交接时间预算。若驱动超时或校验失败，通道会停用，控制连接与设备仍可用且有剩余时间才可重传。补发也失败时终止请求，不发布未验证数据。

每个 rank 同时至多有一份异常回退拷贝。若驱动长时间卡住，网络线程按时限退出，后台线程继续持有缓冲区。若通信域销毁也失败，保留仍可能被底层访问的存储直到进程退出。直传和引擎共用运行时，发生设备级故障时需要摘除并重启受影响的服务。不要依赖 TCP 回退修复设备驱动故障。

核对每个 rank 的统计增量。成功直传时 `transfer_direct_ready=1`，`transfer_direct_bytes` 应与 `transfer_fabric_bytes` 的新增量一致。检查 `transfer_direct_fallback_bytes`、`transfer_tcp_bytes`、`transfer_direct_host_stages` 是否有新增。排查时再看 `transfer_direct_busy`、`transfer_direct_oversize`、`transfer_direct_mismatch`、`transfer_direct_failures` 和 `transfer_direct_disabled`。出现完全命中时，传输字节可以为零，同时 `transfer_full_hits` 增加。

本机 CPU 测试可用独立的 Gloo 组验证同一套打包、身份校验、增量复用、异常释放和回退顺序。

```bash
python -m pytest -q serving/tests/test_kv_direct.py serving/tests/test_kv_link.py serving/tests/test_native_pd.py
```

## 可选的私有辅助进程通信组

为了隔离模型的 DP/EP 通信，每对 P、D rank 可各自派生一个辅助进程。只有辅助进程使用独立的 `torch.distributed` 两成员默认组。P 辅助进程是组内 rank 0，D 辅助进程是 rank 1。模型进程不参与该组的初始化、收发或清理，模型的默认通信组也不会被修改。每对辅助进程在首次存在缺块的请求到来时初始化，并在后续请求间复用。

先在安全的测试网络上用安装了 CPU PyTorch 和 Gloo 的 Python 验证。若未安装 torch，常规 TCP 测试仍可运行。

```bash
python -m pytest -q serving/tests/test_kv_fabric.py
python -m serving.kv_probe --transport gloo
```

默认输入下两次有载荷的 Gloo 传输合计应为 108,721,536 字节。探针检查 `fabric_bytes`，避免将自动回退到 TCP 后得到的结果误记为 Gloo 成功。首次通信包含派生进程及通信组初始化时间。测试还验证了另一个已初始化的 Gloo 组在传输故障和辅助进程关闭后仍能执行集合通信。

实际部署时，P 与 D 两端均添加同一组参数。下面是两个可选方案。

```text
--kv-transport gloo --kv-fabric-port 19800
--kv-transport hccl --kv-fabric-port 19800
```

- DP8 时，除原有 19700–19707 外，P 主机额外使用 19800–19807 提供通信组初始化。Gloo、HCCL 的点对点链路还可能使用额外端口，按集群网络要求配置。PyTorch 的 TCPStore 可能监听全部网卡，**不具备这里的 HMAC 认证**。请将端口仅开放给同部署的受信任节点，并在宿主机和交换网络进行访问隔离。不要在公网运行。
- P 与 D 在已认证的 TCP 连接中协商传输方式，双端均可用且本次缺失载荷在 1 字节到 256 MiB 之间才会使用辅助通道。每个 rank 对同时只传一份辅助通道包。并发中的其他请求、过大载荷及双方模式不一致的请求继续通过 TCP 处理。零缺失只发生控制通信。
- 每个包携带单调序号、长度和本次认证会话的标识。D 核对每行摘要，并和 P 交换收发确认。若辅助通道超时、退出、序号错误或摘要不同，进程停止使用该通道，在控制连接仍有效且时间足够时由 P 在同一请求内重新通过 TCP 发送缺块。控制面或重传校验再失败就终止请求。当前版本需重启对应服务才会重新启用发生故障的辅助通道。
- 观察状态中的 `transfer_fabric_bytes`、`transfer_tcp_bytes`、`transfer_fabric_failures`，确认链路是否实际生效。辅助进程预留约 40% 的剩余交接时限用于回退。首次加载较慢时，可在测试环境适当增加 `--kv-timeout`。
- `transfer_fabric_ready` 表示已完成私有通道收发且尚未关闭，`transfer_fabric_disabled` 表示通道已停用。首次收发前两者都为 0。出现 TCP 载荷时，分别检查 P、D 的 `transfer_fabric_busy`（通道占用）、`transfer_fabric_oversize`（超过单包限制）、`transfer_fabric_mismatch`（对端模式不同）和 `transfer_fabric_offline`（通道已停用后的尝试次数）。这些计数记录本端放弃使用私有通道的原因，若 D 没有提出使用该通道，P 端不会增加对应计数。
- HCCL 路径使用继承的单卡可见性，在辅助进程内选取逻辑设备 0。仅在允许多个进程共享同一张昇腾卡、设备显存和主机内存均有余量、跨机 HCCL 已完成独立验证时使用。请预留额外设备上下文、通信组缓冲和最多 256 MiB 的临时传输包。此路径经过主机暂存与独立进程复制，未实现设备间零拷贝，也不承诺比 TCP 更快。

辅助进程使用 `torch.distributed.send/recv`，并核对进程组实际后端。可对照 [torch_npu 的 ProcessGroupHCCL 收发实现](https://github.com/Ascend/pytorch/blob/master/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp) 与本项目的 `deepinfer/platform.py` 检查本机运行环境。辅助进程不初始化模型，不改变模型进程已有的通信组。

本地验证范围为 TCP 和 Gloo 的 CPU 传输，包括独立的发送、接收命令与真实 Gloo 通信组。HCCL、原生设备上的内存峰值、流同步、恢复后数字一致性和跨机带宽都需要在目标硬件复验。跨 rank 主机池设置见[同机共享与调优](online-advanced.md)。
