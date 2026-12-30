# 同机、同权重、同请求对照

实测机为单机 8 张 Ascend 950DT 9572，各有 28 个 Cube 核。两个引擎都读同一目录的 DeepSeek-V4.1-Flash-1017 权重。命令从源码解压目录的上一层执行，当前路径中应有 DeepInfer/ 和 logs/。先按 a5-9572.zh-CN.md 构建 DeepInfer。每次测试前确认机器归你独占，两个后端轮流使用卡。

## 驱动独占和切换

在这台机器上，停掉服务后容器如果还在运行，另一个容器的 drvGetDevNum 仍可能返回 87，进而报 Triton get_arch 错误。先停服务、等所有任务退出，再释放空闲的容器任务。task.sh 仅认可当前工程的 /di 挂载、sleep infinity 入口及空闲任务。释放不删除 containerd 容器、镜像、构建文件或权重。

```bash
ctr -n deepinfer tasks ls
npu-smi info
# 二选一，停掉目前在跑的服务
bash DeepInfer/deploy/a5/service.sh stop-normal
# bash DeepInfer/deploy/a5/service.sh stop-prefill
bash DeepInfer/deploy/a5/task.sh release deepinfer
```

如果是刚开始复用已停止的容器，先执行 `ctr -n deepinfer containers ls`，确认同名容器、快照和 /di 挂载存在。用 `bash DeepInfer/deploy/a5/task.sh resume deepinfer` 或 `bash DeepInfer/deploy/a5/task.sh resume vllm` 恢复其中一个。避免重复创建已有容器。脚本只处理当前工程默认的两个隔离容器名。

## vLLM-Ascend 基线

本机镜像在 containerd 的 k8s.io 命名空间，ARM64 本地导入可避免重新下载。先核查镜像，目标命名空间已有同版本时跳过导入。镜像 tag 可能漂移，复现实验要核对 digest 和版本记录。

```bash
set -eo pipefail
export VLLM_IMAGE=swr.cn-north-12.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend:nightly-ci-main-a5
ctr -n k8s.io images ls | grep -F "$VLLM_IMAGE"
if ! ctr -n deepinfer images ls -q | grep -Fx "$VLLM_IMAGE"; then
    ctr -n k8s.io images export --platform linux/arm64 - "$VLLM_IMAGE" |
        ctr -n deepinfer images import --platform linux/arm64 -
fi
export A5_MODEL=/mnt/share/weight/DeepSeek-V4.1-Flash-1017
# 仅首次创建，已有容器时改用 task.sh resume vllm
bash DeepInfer/deploy/a5/startserve.sh vllm
bash DeepInfer/deploy/a5/baseline.sh probe vprobe01
# 确认 logs/vprobe01.rc 为 0，且帮助中包含 --engram-config 与 --speculative-config
bash DeepInfer/deploy/a5/baseline.sh start v01
tail -f logs/v01.log
```

按 Ctrl+C 结束查看，服务继续运行。以 /v1/models 和实际回答为准。环境及参数见 deploy/a5/vllm.sh。基线遵循所用镜像内的 V4.1 Flash 950DT 混部示例，采用 DP8、TP1、EP8、Host Engram、DSpark 5、图模式 FULL_DECODE_ONLY，最大上下文对齐 DeepInfer 的 139264。示例权重为 1214，此次改用同机 1017。客户端直接在运行中的容器内发 HTTP 请求。

```bash
bash DeepInfer/deploy/a5/baseline.sh status
ctr -n deepinfer tasks exec --exec-id "test-$$" --cwd /di/DeepInfer di950vllm python deploy/a5/check_chat.py --port 18090
bash DeepInfer/deploy/a5/compare.sh vllm v01tiny tiny
bash DeepInfer/deploy/a5/compare.sh vllm v01s128 s128
for load in u16 u128 u256 u512 uL64; do
    bash DeepInfer/deploy/a5/compare.sh vllm "v01$load" "$load" || exit 1
done
FRESH_CONNECTIONS=1 bash DeepInfer/deploy/a5/compare.sh vllm v01p98 p98
FRESH_CONNECTIONS=1 bash DeepInfer/deploy/a5/compare.sh vllm v01d98 d98
# 同一批 148 token 短问答要再测一遍。重启基线清空旧前缀，避免命中 128 个 token。
bash DeepInfer/deploy/a5/baseline.sh stop
bash DeepInfer/deploy/a5/baseline.sh start v02
ctr -n deepinfer tasks exec --exec-id "test-$$" --cwd /di/DeepInfer di950vllm python deploy/a5/check_chat.py --port 18090 --rc /di/logs/v02.rc
for load in u128 u256 u512; do
    CLIENT_PROCESSES=8 bash DeepInfer/deploy/a5/compare.sh vllm "v02m$load" "$load" || exit 1
done
CLIENT_PROCESSES=8 bash DeepInfer/deploy/a5/compare.sh vllm v02mxu512 ux512
bash DeepInfer/deploy/a5/baseline.sh stop
bash DeepInfer/deploy/a5/task.sh release vllm
npu-smi info
```

## DeepInfer 复测和审计

```bash
bash DeepInfer/deploy/a5/task.sh resume deepinfer
# FUSED=1 前必须完成 28 核融合算子校验
FUSED=1 GRAPH=1 PARSE_WORKERS=4 TIMING=1 ANY_INTERVAL=4 N_BATCH=24576 \
    bash DeepInfer/deploy/a5/service.sh normal n01
./run 'source /di/mixed; python deploy/a5/check_chat.py --rc /di/logs/n01.rc'
bash DeepInfer/deploy/a5/compare.sh deepinfer n01tiny tiny v01tiny
bash DeepInfer/deploy/a5/compare.sh deepinfer n01s128 s128 v01s128
./run 'source /di/mixed; python -m serving.compare_results950 /di/logs/n01s128.json /di/logs/v01s128.json --vllm-block-size 128 --deepinfer-block-size 128 --output /di/logs/audit01.json'
for load in u16 u128 u256 u512 uL64; do
    for trial in a b; do
        target="n01${trial}${load}"
        bash DeepInfer/deploy/a5/compare.sh deepinfer "$target" "$load" "v01$load" || exit 1
        ./run "source /di/mixed; python -m serving.compare_results950 /di/logs/$target.json /di/logs/v01$load.json --vllm-block-size 128 --deepinfer-block-size 128 --output /di/logs/audit-$target.json"
    done
done
```

每轮更换日志名。tiny、s64、s128、s256、s384、s512 为短对话，l64 为长对话，p98 为 NORMAL 单 token 预填充。数字表示并发，tiny 为 16。请求数、重复次数及输出上限见 compare.sh。两边均关闭思考并记录实际返回的 usage、缓存、负载哈希、首字延迟和生成速度。脚本会拒绝把缺失、错误或不同工作量的样本当作等长度对照。若输出文本不同，应同时披露差异数量。缓存未知或两侧缓存策略不同，应在解释结果时说明。不能从未启动或压测失败的实例推导倍数。

主对照选用 u16、u128、u256、u512。每个并发 C 使用 C 条预热、4C 条正式请求和独立的请求内容，HTTP 每次新建连接。每条配送日报请求固定输入 148 个 token，最多生成 96 个。uL64 为额外长文本检查，输入 2,648 个 token。两端都以服务器报告的实际生成数计算。只要一条提前结束导致长度不一致，就不能把该轮作为等长度倍率。前缀缓存必须逐条核对。先后测试的 JIT 状态可能不同，初测与复测分开保留。汇总多轮时，累计完成 token 数除以累计测量秒数。

可进一步检查配送结果。以下核对首个 160 字内列出的站点编号，第三名并列允许任选，不能据此推断整段回答质量。输入参数按两两配对排列。

```bash
./run 'source /di/mixed; cd /di/logs; PYTHONPATH=/di/DeepInfer:$PYTHONPATH python -m serving.check_delivery950 v01u16.json n01bu16.json v01u128.json n01bu128.json v01u256.json n01bu256.json v01u512.json n01bu512.json --examples 2 --output facts01.json'
```

## 混部的两类优化配置

以下为互斥的单机启动示例。先停掉正在运行的混部服务，每次选择一个。启动后先用 check_chat 等待真正就绪。所有请求经过 HTTP 层，端口仅绑定回环。

### 短问答 N9 与八进程同口径复测

N9 在 N7 上打开 `PACKET_DELTA=1`。仅对同一个结果包内相邻的普通文本增量合并发送，SSE 每帧的分词边界可能改变。需要保持旧分帧时使用下面的 N7。八进程用同一组配送日报，保持总并发固定。两个引擎都要重测。以下命令使用上节 v01 基线产生的文件，其中 u512 使用第二套基线再独立复测一次。

```bash
FAST_SSE=1 PACKET_DELTA=1 ZOS=1 VARLEN=1 RANK_INBOX=16 \
    ALL_INTERVAL=8 ANY_INTERVAL=8 WARM_SHAPES=148x1-64 \
    PARSE_WORKERS=4 TIMING=1 FUSED=1 GRAPH=1 N_BATCH=24576 \
    bash DeepInfer/deploy/a5/service.sh normal nq9
./run 'source /di/mixed; python deploy/a5/check_chat.py --rc /di/logs/nq9.rc'
for slot in u16 u128 u256 u512 mu128 mu256 mu512 mxu512; do
    workers=1
    baseline=v01
    case "$slot" in m*) workers=8; baseline=v02 ;; esac
    load="u${slot#*u}"
    if [[ "$slot" == mxu512 ]]; then load=ux512; fi
    target="nq9$slot"
    CLIENT_PROCESSES=$workers bash DeepInfer/deploy/a5/compare.sh deepinfer "$target" "$load" "$baseline$slot" || exit 1
    ./run "source /di/mixed; python -m serving.compare_results950 /di/logs/$target.json /di/logs/$baseline$slot.json --vllm-block-size 128 --output /di/logs/audit-$target.json" || exit 1
done
bash DeepInfer/deploy/a5/service.sh stop-normal
```

### 调度间隔与流式合包 N10、N11

若复现 N10，替换上节 N9 的启动命令，保留后续就绪检查、测试和关闭步骤。每次重跑请用全新的服务标签、检查退出标记和输出名。下例用 n10，可将上节 `nq9` 全部替换成 `n10`。

```bash
FAST_SSE=1 PACKET_DELTA=1 ZOS=1 VARLEN=1 RANK_INBOX=16 \
    ALL_INTERVAL=8 ANY_INTERVAL=16 WARM_SHAPES=148x1-64 \
    PARSE_WORKERS=4 TIMING=1 FUSED=1 GRAPH=1 N_BATCH=24576 \
    bash DeepInfer/deploy/a5/service.sh normal n10
```

对 N11，额外加 `EARLY_DELTA=1 GRAPH_STEP=32`。图的批尺寸档位更密，可能增加启动时间和图内存。提前合包仅用于通过检查的普通流式单选请求，保留首个可见结果包和终止包的原始处理路径。每个 token 仍通过增量解码器，计数不根据输出字符串估算。启用时必须同时保留 FAST_SSE 和 PACKET_DELTA。

u512 与 ux512 使用种子 81512 和 82512，两者按相同规则生成独立的 2,048 条正式请求。两引擎对同一批次使用相同种子，复测不复用上一批提示。若要完全重现早期 N9 的重复种子诊断，把 ux512 换成 u512，仍须使用新文件名。实测后者会让 vLLM 的一部分请求复用 128 token，需要单列。

### 短问答异步调度 N7

```bash
FAST_SSE=1 ZOS=1 VARLEN=1 RANK_INBOX=16 ALL_INTERVAL=8 ANY_INTERVAL=8 \
    WARM_SHAPES=148x1-64 PARSE_WORKERS=4 TIMING=1 FUSED=1 GRAPH=1 N_BATCH=24576 \
    bash DeepInfer/deploy/a5/service.sh normal nq
./run 'source /di/mixed; python deploy/a5/check_chat.py --port 18088 --rc /di/logs/nq.rc'
grep -E 'Prefill warmup|Decode performance curve profiled' logs/nq.log | tail -10
bash DeepInfer/deploy/a5/compare.sh deepinfer nqu512 u512 v01u512
curl --noproxy '*' -fsS http://127.0.0.1:18088/metrics | grep -E 'decode_graph_|decode_drafts_|decode_base_tokens|output_tokens'
bash DeepInfer/deploy/a5/service.sh stop-normal
```

N7 保持普通文本流原有 SSE 帧，只合并同一个计算结果包内的小块 HTTP 写入。ZOS=1 会关闭 NORMAL 的外部前缀缓存。VARLEN=1 需开启图模式并保留草稿模型。WARM_SHAPES 按每条 148 token 预跑每卡 1 到 64 条请求，使用临时 KV，正式服务启动前释放。其他输入形状可能再次编译。部署时按自身请求长度更改，例如 `WARM_SHAPES=128x1-32,512x1-8`。ALL_INTERVAL 和 ANY_INTERVAL 的单位均为解码步。等待更多请求攒成批量会增加部分首字时延。

用 8 个独立客户端进程复测时，两边 compare.sh 都在命令前加 `CLIENT_PROCESSES=8`，两端换用全新的记录名。先做一端，另一端把对应记录名作为第四个参数。每个进程承担总并发的八分之一，C512 仍然是全机 512 并发。总耗时从进程共用的起点算到最后完成的一条请求。不能把 8 进程成绩与 1 进程成绩直接算倍率。

### 长前缀与长问答 N8

```bash
FAST_SSE=1 NORMAL_YOCO=1 BLOCK_ALLOCATOR=buddy RANK_INBOX=32 PARSE_WORKERS=4 \
    TIMING=1 FUSED=1 GRAPH=1 N_BATCH=24576 ANY_INTERVAL=1 \
    bash DeepInfer/deploy/a5/service.sh normal ny
./run 'source /di/mixed; python deploy/a5/check_chat.py --port 18088 --rc /di/logs/ny.rc'
./run 'source /di/mixed; python deploy/a5/cache_parity.py'
curl --noproxy '*' -fsS http://127.0.0.1:18088/metrics | grep -E 'kv_(replay_tokens|snapshots|restores|hit_tokens|snapshot_errors)'
FRESH_CONNECTIONS=1 bash DeepInfer/deploy/a5/compare.sh deepinfer nyp98 p98 v01p98
FRESH_CONNECTIONS=1 bash DeepInfer/deploy/a5/compare.sh deepinfer nyrp98 p98 v01p98
FRESH_CONNECTIONS=1 bash DeepInfer/deploy/a5/compare.sh deepinfer nyd98 d98 v01d98
./run 'source /di/mixed; python -m serving.compare_results950 /di/logs/nyd98.json /di/logs/v01d98.json --vllm-block-size 128 --output /di/logs/audit-nyd98.json'
bash DeepInfer/deploy/a5/compare.sh deepinfer nyuL64 uL64 v01uL64
bash DeepInfer/deploy/a5/service.sh stop-normal
```

v01p98 需事先在基线容器运行时执行 `FRESH_CONNECTIONS=1 bash DeepInfer/deploy/a5/compare.sh vllm v01p98 p98`。该组两端都为混部服务，输入为 100,352 个 token，输出上限 1。冷启动与热态分开看。cache_parity 必须先冷启动，然后出现 97,280 的真实缓存命中，且生成文本一致。该模型的默认 5 个草稿 token 对应 144 个 token 的安全重放窗口，kv_replay_tokens 应为 144。NORMAL_YOCO=1 要求 ZOS=0，不接受输入 token 打分。新版在同负载时优先选择已计算相同检查点的 rank。若要复现 N8 最初的轮询路由，可在启动前导出 `DEEPINFER_NORMAL_AFFINITY=0`。

### 长上下文优化 N12、N13

N12 在 N8 的启动命令前加 `PACKET_DELTA=1 VARLEN=1 DEEPINFER_NORMAL_AFFINITY=1`。其余检查相同。单个长请求先执行 `cache_parity.py`，首条 cached_tokens 为 0，后续相同请求应出现 97,280，最后显示 PASS。实机在第二次请求命中。并发时路由还会考虑队列长度，因此不能要求每一条请求固定到同一张卡。

N13 需先通过下方单机 UDMA 检查。在 N12 上额外设置 `EARLY_DELTA=1 EPLB=1 EPLB_NORMAL_PREFILL=1`，让预填充和解码都参与专家负载统计。所有 rank 开关保持一致。禁止同时开启 DEEPINFER_REARRANGE_AFTER_PREFILL_IN_NORMAL_ENGINE。检查日志中的 `[EPLB] rearranged` 及 rank_balance。出现 SHMEM 路由或显存错误时停服，退回不启用专家重排的 N12。

#### 如何看 98K 在线生成

`d98` 使用 OpenAI 兼容的流式 completions，输入 100,352 个 token。前 97,280 个由固定片段组成，后 3,072 个包含不同的模拟工单、服务状态和告警，要求模型继续写交班报告。温度为 0，seed 为 42，上限 96 个输出 token，自然停止。先预热 64 条，再以 256 并发测 512 条，使用一个压测进程。计时从正式请求开始到全部流式响应结束，按实际输出计算八卡总 TPS，包含预填充与 HTTP 时间。

两端都要检查每条正式请求的命中量是否为 97,280。若在同一服务重复使用完全相同的后缀，可能发生额外命中。需要复测时重启服务，或通过 bench_compare950 两边同步更换 `--nonce`。正式轮命中不足、额外命中或缺失命中记录时，保留原始观测，禁用该场景的倍率。若输出长度或结束原因不同，不能作为等长度倍率。

## 独立纯 P 复现

### 单机专家重排和 UDMA 检查

本机的 SHMEM 路由表仅提供同域 netLayer 0。原始策略把 4 个队列中的 3 个绑定到 netLayer 1，对应 p8 的预热失败。该适配仅影响本机专家权重交换。跨机 P 到 D 的 KV 传输须另按双机手册验收。以下操作要求 DeepInfer 容器已启动、服务已停止，且八卡空闲。新部署按完整源码构建后已具备开关。旧版原生扩展需在停服后重新编译。

```bash
./run 'python deploy/a5/stop.py check'
# 复用旧版扩展时才需要这步
./run 'source /di/env; MAX_JOBS=16 bash scripts/build.sh build'
./run 'source /di/profile; source deploy/a5/fused || exit 19; export DEEPINFER_EPLB_LAYER0_ONLY=1 SHMEM_LOG_LEVEL=INFO; timeout -k 10s 170s torchrun --nproc-per-node=8 --master-addr 127.0.0.1 --master-port 28941 -m deploy.a5.check_eplb' >logs/eptest.log 2>&1
grep -oE 'PASS rank=[0-7]' logs/eptest.log | sort -u
grep 'UDMA route selected' logs/eptest.log | grep -oE 'routeIdx [0-3], netType [0-9], netLayer [0-9]' | sort | uniq -c
```

检查 torchrun 退出码为 0，8 个 rank 均有 PASS。每个 routeIdx 应有 56 个对端路径，全为 netLayer 0。测试将两层、三种数据类型的专家张量在所有设备间往返交换四轮，与本地期望值逐项比较。单机拓扑不同请先检查路由。未通过时保留 EPLB=0 并按下文的基础配置运行。

### P9 实测配置

确认 28 核融合算子和上面的 UDMA 检查均通过后，使用这组命令。32 个冗余专家在 EP8 上对应每卡 52 个物理专家。使用原始权重和真实模型选路，禁用强制负载均衡。每卡 8 条热请求同时计算，正好填满 24,576 个新增 token 的批次。

```bash
PARSE_WORKERS=4 TIMING=1 P_AFFINITY=0 YOCO=1 FUSED=1 P_BATCH=24576 \
    P_ACTIVE=8 P_SEQS=64 RANK_INBOX=32 BLOCK_ALLOCATOR=buddy BATCH_INVARIANT=1 EPLB=1 \
    bash DeepInfer/deploy/a5/service.sh standalone p09
./run 'source /di/profile; python deploy/a5/check_prefill.py --rc /di/logs/p09.rc'
./run 'source /di/profile; python -m serving.bench950 --url http://127.0.0.1:18081 --requests 256 --concurrency 128 --client-pools 32 --warmup-batch 32 --metrics-timeout 45 --timeout 900 --output /di/logs/p09warm.json'
grep -F '[EPLB] rearranged' logs/p09.log | tail -3
for trial in full rep; do
    ./run "source /di/profile; python -m serving.bench950 --url http://127.0.0.1:18081 --client-pools 32 --warmup-batch 32 --metrics-timeout 45 --timeout 900 --output /di/logs/p09$trial.json" || exit 1
done
./run 'source /di/profile; python -m serving.bench950 --url http://127.0.0.1:18081 --suffix-mode records --client-pools 32 --warmup-batch 32 --metrics-timeout 45 --timeout 900 --output /di/logs/p09records.json'
./run 'source /di/profile; python -m deploy.a5.check_prefill_consistency --output /di/logs/p09eq.json'
curl --noproxy '*' -fsS http://127.0.0.1:18081/metrics | grep -E 'kv_restore_contiguous|kv_hit_tokens|engram_batches|prefill_scheduled_tokens|moe_(mean|max)_tokens'
bash DeepInfer/deploy/a5/service.sh stop-prefill
```

预热触发首轮专家重排，日志应含 experts/gpu=52 和 rank_balance。高命中时 kv_restore_contiguous 与 kv_hit_tokens 应上升。engram_batches 反映 eager 主机查表批次。TIMING=1 会提供额外计数，时间单位为微秒，含排队或并行区间。不能把各字段耗时直接相加。日志与压测 JSON 对应实际测量时间，P9 报告中的 nonce 可用于复放相同输入。

### 纯 P 的可选参数

P9 的 32 个冗余专家是整个 EP8 组的合计。保持 `EPLB=1` 时可以通过 `EPLB_EXTRA=64` 或 `EPLB_EXTRA=96` 测试更多副本。额外副本占用权重和临时工作区，可能压缩 KV 空间。核对启动日志的分配量、rank 负载、正确性检查与两次完整压测之后再选择。

独立纯 P 可加 `WARM_SHAPES=3072x1-8`，在正式分配 KV 前用临时 KV 跑 1 到 8 条的前向，降低临时编译的影响。CP 必须为 1，批量预算至少 24,576。使用每卡 10 条时改为 `P_BATCH=30720 P_ACTIVE=10 WARM_SHAPES=3072x1-10`。该步骤不能代替 98K 的真实缓存预热。仍需执行 warm、full 和 rep，并对照实际命中与后缀模式。

### 不开启重排的基础配置

```bash
bash DeepInfer/deploy/a5/service.sh stop-normal
PARSE_WORKERS=4 TIMING=1 P_AFFINITY=0 P_BATCH=24576 P_ACTIVE=8 RANK_INBOX=32 YOCO=1 FUSED=1 \
    bash DeepInfer/deploy/a5/service.sh standalone p01
./run 'source /di/profile; python deploy/a5/check_prefill.py --rc /di/logs/p01.rc'
for trial in r1 r2; do
    ./run "source /di/profile; python -m serving.bench950 --url http://127.0.0.1:18081 --client-pools 32 --warmup-batch 32 --metrics-timeout 45 --timeout 900 --output /di/logs/p01$trial.json" || break
done
./run 'source /di/profile; python -m deploy.a5.check_prefill_consistency --output /di/logs/p01eq.json'
bash DeepInfer/deploy/a5/service.sh stop-prefill
bash DeepInfer/deploy/a5/task.sh release deepinfer
npu-smi info
```

standalone 将 HTTP 和原生 PROMPT 调度放在同一服务中，只接受 max_tokens=1。P_AFFINITY=0 适用于相同热前缀已分布在所有 rank 的场景，按实时负载均衡，不会修改命中计数。YOCO=1 不接受 prompt_logprobs。原有代理入口仍可通过 service.sh prefill 使用，代理端口为 18080。两个模式独立测试。每次保留全部失败报告，只有 passed 为真的实测才能列入有效结果。

上述压测保持 256 并发，32 个 HTTP 连接池共同使用 256 个连接。要精确重放某轮后缀，在 bench950 命令上添加 `--nonce` 和原报告中的 32 位十六进制值。用 `--suffix-mode records` 测独立合成工单后缀，和默认短语后缀分开归档。每条请求真实命中应为 97,280，新增 3,072，8 个 rank 均须有负载。固定 1,280 条请求的含缓存每卡输入 TPS 等于 16,056,320 除以正式测量秒数。再次检查 64 条热请求时，用另一个输出文件名并追加 `--reference /di/logs/p01eq.json`，该检查比较请求哈希、用量和首个 token 的可见文本。

98K 测试使用 100352 个输入 token，其中共享前缀 97280，独立后缀 3072，目标并发 256，正式请求 1280。对照文章时用有效总输入吞吐除以 8，同时列出扣除缓存后的每卡吞吐。输入为按公开长度和命中率构造的合成数据，没有原作者的请求集。与单机在线聊天的输出 TPS 分开报告。

## 一次核验 98K 纯 P 和双种子短请求

将源码包与报告包分别解压。使用 Python 3.11 或更高版本及 `serving/requirements.txt` 中的依赖，在源码根目录执行下面的命令。将 R 改成解压后报告目录的实际路径。整个过程只读本地记录，无需模型权重、网络或 NPU。默认打印 JSON，指定 `--output` 时只创建新文件。

```bash
R=/path/to/reports/DeepInfer/results
python -m serving.verify_a5_session \
  --prefill "$R/p15cfull.json" "$R/p15crep.json" \
  --parity "$R/p6eq.json" "$R/p15eq.json" \
  --mixed "$R/n10mu512.json" "$R/v4mu512.json" \
  --mixed "$R/n10mxu512.json" "$R/v4mxu512.json" \
  --output session-recheck.json
```

这是 12 月 24 日原始数据的复算示例。对照 `session-1224.json` 中的八个文件摘要可识别源文件变化。纯 P 这里取交付脚本重启后的前两轮，合并约 729,397 输入 TPS/卡。报告首页汇总同配置六轮，包含这两轮，不能重复累计。用今后的新数据时，保留两个纯 P 轮次的不同 nonce 和相同 deployment，另提供基准及被测的 64 条输出抽查文件。两组 `--mixed` 的种子依次为 81512 和 82512，每组左侧是 DeepInfer，右侧是 vLLM-Ascend。异日基线必须单独标明日期。

核验程序从时序重建并发峰值，重新生成纯 P 后缀、64 个抽查请求和混部请求，核对摘要、实际长度、命中、结束方式和速率。各引擎先分别用正式轮次总输出除以总用时，再计算倍率。程序返回 0 表示这组资料满足固定负载和逐请求对照要求。是否超过文章目标看 `pure_p.exceeds_reference`。逐个种子是否都达到两倍看 `short.at_least_2x_each_seed`。若任一配对的输出正文摘要不同，`short.strict_ratio` 为 null。

`short.by_seed[].preview_facts` 额外复核模拟配送日报的前三站点排名和延迟单数。也可执行 `python -m serving.a5_short_facts "$R/n10mu512.json"` 单独查看。排序按原表，平局允许同分替代。只使用正式样本的前 160 字，无法解析的项目单列。建议和归因未评分。即使数字正确，也不意味着全文等价。

## 专家重排周期对照

12 月 25 日在 950DT 上实测了三个周期。P9 在 30 步周期、10 步窗口下，两轮短语合计 744,361 输入 TPS/卡，单轮工单 713,959。8 步和 60 步两组在这两项上都没有超过默认值，继续保留 30/10。N13 沿用 30/10。启用 P9 或 N13 前应先完成前文的八卡 UDMA 自测。`chat` 和 `long` 未启用专家重排。

在同一时刻只运行一套服务。下面三行是备选启动命令，先按前文准备并检查本项目的空闲容器，选一行执行，完成对应测试并停服后才能换组。每次使用新标签。

```bash
# 已测参数
EPLB_INTERVAL=30 EPLB_WINDOW=10 bash DeepInfer/deploy/a5/start_profile.sh prefill p_base_30
# 负载从短语切换到工单，检查更快重排是否有用
EPLB_INTERVAL=8 EPLB_WINDOW=4 bash DeepInfer/deploy/a5/start_profile.sh prefill p_switch_8
# 分布稳定时，检查更长周期能否减少重排开销
EPLB_INTERVAL=60 EPLB_WINDOW=10 bash DeepInfer/deploy/a5/start_profile.sh prefill p_stable_60
```

周期和窗口都是正整数步数，窗口不能超过周期。初次重排在约四分之一周期后执行。对照时保持相同的负载顺序、客户端配置和预热轮数。每个实验从新部署起步，在各部署之间重放同轮 nonce，每个部署内部各轮使用不同 nonce。保留 64 条首 token 对照和所有失败记录。短语与工单分组报告。

`TIMING=1` 时，服务按 EP 组在组内 rank 0 记录累计重排次数和耗时。使用新版 `serving.bench950` 时，查看报告的 `eplb.rearrangements` 和 `eplb.rearrange_us`，逐卡明细为 `rearrangements_by_rank` 和 `rearrange_us_by_rank`。这两项由正式轮次前后的指标差得到。重排时间和采样等区间可能重叠，不能从总耗时中重复扣减。旧服务缺少计数、任一卡指标缺失或回退、部署变化时省略该节，不应按 0 次重排解读。

停服后先核对该服务的退出码、子进程和监听端口，再执行 `bash DeepInfer/deploy/a5/task.sh release deepinfer`。用 `ctr -n deepinfer tasks ls` 和 `npu-smi info` 确认项目任务及对应 NPU 进程已退出。遇到其他用户的负载时停止实验，保留现场。

## 12 月 25 日追加复测

所有组别均在同一台 950DT 9572 八卡分时运行。每次启动前确认无其他用户负载，检查本项目容器的 /di 项目挂载及 /models 只读权重挂载。已有运行中任务时，先确认上一次作业状态，避免覆盖和重复启动。以下约定在宿主机工作目录执行，已完成环境准备和同机 UDMA 自测，且没有其他服务占卡。

### 纯 P 重放

使用上面的 P9 周期、窗口参数。按固定顺序先用 256 条、并发 128 热身，再运行两轮各 1,280 条、并发 256 的短语，接着一轮同等规模的工单。使用以下命令前，在 logs 下准备原始 am1225pwarm、am1225pfull、am1225prep、p15crecords 及 p6eq 的 JSON 文件，均可取自报告包的 results 文件夹。每一组使用新的 tag。切换到另一个周期前应正常排空服务、释放本项目容器并确认八卡空闲。

```bash
set -euo pipefail
tag=myreplay01
bash DeepInfer/deploy/a5/task.sh resume deepinfer
EPLB_INTERVAL=30 EPLB_WINDOW=10 bash DeepInfer/deploy/a5/start_profile.sh prefill "${tag}p"
for trial in warm full rep records; do
    ref=am1225p$trial
    args="--requests 1280 --concurrency 256"
    if [[ $trial == warm ]]; then args="--requests 256 --concurrency 128"; fi
    if [[ $trial == records ]]; then ref=p15crecords; args="$args --suffix-mode records"; fi
    nonce=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["nonce"])' "logs/$ref.json")
    [[ $nonce =~ ^[0-9a-f]{32}$ ]] || exit 2
    ./run "source /di/profile && python -m serving.bench950 --url http://127.0.0.1:18081 --client-pools 32 --warmup-batch 32 --metrics-timeout 45 --timeout 300 --output /di/logs/${tag}p$trial.json --nonce $nonce $args"
done
./run "source /di/profile && python -m deploy.a5.check_prefill_consistency --reference /di/logs/p6eq.json --output /di/logs/${tag}peq.json"
bash DeepInfer/deploy/a5/service.sh stop-prefill
bash DeepInfer/deploy/a5/task.sh release deepinfer
npu-smi info
```

若测量中断，重新核对服务及容器归属，再单独执行末尾的正常停服与检查步骤。子进程未退出时，task.sh 会拒绝释放。部署检查或其他用户正在运行的任务出现异常时，不要强行终止进程。

仅限独立的单 token 试验，可将启动 P9 的命令换为以下两行，排除草稿头的影响。正常生成、独立 D 和 P/D 分离不要照搬。

```bash
PARSE_WORKERS=4 TIMING=1 FUSED=1 NEXTN=0 BATCH_INVARIANT=1 P_AFFINITY=0 YOCO=1 P_BATCH=24576 P_ACTIVE=8 P_SEQS=64 RANK_INBOX=32 BLOCK_ALLOCATOR=buddy EPLB=1 EPLB_EXTRA=32 EPLB_INTERVAL=30 EPLB_WINDOW=10 bash DeepInfer/deploy/a5/service.sh standalone "${tag}p"
./run "source /di/profile && python deploy/a5/check_prefill.py --port 18081 --rc /di/logs/${tag}p.rc"
```

在源码根目录本地复核，不会触发设备。参数是 results 目录和一个或多个已完成的标签。放入自己的数据时保留同名的输入参考记录。

```bash
python -m serving.check_a5_tuning "$R" t25s60 t25a8 t25b30 t25n0 --output tuning-recheck.json
```

### 512 并发的批量预算对照

服务端使用 DP8、EP8、每卡 64 个序列槽、相同权重和 5 个推测 token。12 月 24 日的 vLLM-Ascend 命令使用镜像示例的 4,096 批次 token 预算。新增测试显式将两端调整为 24,576。该选项控制每步预算，不代表一次实际提交 24,576 个 token。单台机器必须先完成一端，退出并释放后再启动另一端。

每次使用新标签，先定义公用压测函数。八进程两轮使用 81512、82512，单进程两轮使用新的 83512、84512，避免同一服务重复请求导致前缀命中。不同客户端进程数的结果不能合并。两端同组随机种子和请求字节须一致。

```bash
bench_short_25() {
    local engine=$1 label=$2 spec count
    for spec in u512 ux512 us512 usx512; do
        count=8
        if [[ $spec == us* ]]; then count=1; fi
        CLIENT_PROCESSES=$count bash DeepInfer/deploy/a5/compare.sh "$engine" "${label}${spec}" "$spec" || return 1
    done
}
```

在空闲主机上，先启动 DeepInfer。CHAT_TIMING 仅影响 chat。禁用后不会启用高频的 MoE 统计与详细计时。默认仍为 1。

```bash
bash DeepInfer/deploy/a5/task.sh resume deepinfer
CHAT_TIMING=0 bash DeepInfer/deploy/a5/start_profile.sh chat di25m
bench_short_25 deepinfer di25m
bash DeepInfer/deploy/a5/service.sh stop-normal
bash DeepInfer/deploy/a5/task.sh release deepinfer
npu-smi info
```

再检查八卡及端口，确认可用后启动 vLLM。等待模型加载、Host Engram 注册和图捕获，确认模型名与权重。若启动失败，先排查各组实际的日志和退出码。

```bash
bash DeepInfer/deploy/a5/task.sh resume vllm
BATCH_TOKENS=24576 bash DeepInfer/deploy/a5/baseline.sh start vl25m
```

在 `bash DeepInfer/deploy/a5/baseline.sh status` 确认模型就绪后，分别测四组。

```bash
bench_short_25 vllm vl25m
bash DeepInfer/deploy/a5/baseline.sh stop
bash DeepInfer/deploy/a5/task.sh release vllm
ctr -n deepinfer tasks ls
npu-smi info
```

用源码包里的工具和两端完整 JSON 复算，以下命令在源码根目录执行。逐个核验配置、长度、finish、输入摘要、缓存命中和文本差异，不以工具退出码替代所有结论。

```bash
for engine in t25r10m t25c14m; do
  for spec in u512 ux512 us512 usx512; do
    python -m serving.compare_results950 "$R/$engine$spec.json" "$R/t25v24m$spec.json" --vllm-block-size 128
  done
done
```

报告包的 `t25r10m` 为默认 N10（CHAT_TIMING=1），`t25c14m` 为 N14（CHAT_TIMING=0），`t25v24m` 为同日的 vLLM-Ascend。前面的示例用 0 启动 N14，复测默认 N10 时换新标签并把 CHAT_TIMING 改为 1。两种配置须分开启动和停止。两组实测都保留相同的八卡权重及 512 并发，生产默认仍为 N10。

12 月 25 日最终默认 N10 实测，八进程为 15,499 对 5,231 输出 TPS，单进程为 12,335 对 5,900 输出 TPS。对应的两轮合计分别为 2.963 倍和 2.091 倍。输出正文摘要并不完全一致，速度比只适用于这里的请求、输出长度和命中条件。下列命令复算默认 P9 及 N10 八进程的数据，单进程另见上面的逐对检查。

```bash
python -m serving.verify_a5_session \
  --prefill "$R/t25b30pfull.json" "$R/t25b30prep.json" \
  --parity "$R/p6eq.json" "$R/t25b30peq.json" \
  --mixed "$R/t25r10mu512.json" "$R/t25v24mu512.json" \
  --mixed "$R/t25r10mux512.json" "$R/t25v24mux512.json" \
  --output session-default-recheck.json
```

