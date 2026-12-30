# Atlas 850E 单机 P/D 链路预检

一台 8 卡主机可以分开验证 HTTP 路由、TCP 协议和本机 HCCL 设备直传。两个测试均不读权重，不运行模型，也不能证明跨机互联、生成精度、Host Engram、异步调度或模型吞吐。第二台机器到位后还需依照 [双机操作卡](PAIR.md) 在两端执行链路检查和真实模型验收。

## 准备和回环验证

在已经按 [单机操作卡](CTL.md) 导入镜像的 Linux arm64 主机，用 Bash 进入 `test_pd_local.py` 所在目录。以下示例使用 Docker，状态目录只供这次检查使用。若已有挂好 `/state` 的验证容器，也可直接在容器内执行下文的 `python3 /state/test_pd_local.py ...` 部分。请使用镜像入口脚本提供的运行环境。

```bash
set -euo pipefail
umask 077
STATE=$(mktemp -d /var/tmp/di-pd.XXXXXXXX)
echo "$STATE"
cp test_pd_local.py "$STATE/"
IMAGE=deepinfer-online:0.2.0-a5
COMMON=(--rm --pull=never --workdir /di/DeepInfer
        --mount "type=bind,src=$STATE,dst=/state"
        --entrypoint /opt/di-release/entry.sh)
docker run "${COMMON[@]}" --network none "$IMAGE" \
  python3 /state/test_pd_local.py --mode fixture --pairs 4 \
  --base-port 27300 --timeout 120 --report /state/fixture.json
```

`fixture` 不需要 NPU。四个独立进程分别启动 P、D、代理和验收客户端，只使用本机回环地址。验收检查内部接口未授权请求返回 401，逐 rank 检查 256 token 冷请求和 257 token 增长请求的 256 token 前缀命中，检查 TCP KV 计数，再通过代理调用真实 HTTP 和 SSE 接口。`--pairs 4` 指 4 条模拟链路，不能用这里的 TCP 字节数推导真实模型的通信量。

## HCCL 严格直传

先确认本机是分配给本次验证的独占节点，目标卡全部空闲，现场驱动、HCCL、CANN 开发头文件、C++20 编译器、`deploy/online/hccl_abi.cpp` 和 `torch_npu` 可用。勿与在线推理服务同时运行。沿用上一步的 Bash 变量。脚本检查进程继承的设备列表，若限制与目标卡冲突就拒绝启动。请勿改动已有业务或绕过设备隔离。

```bash
npu-smi info
NPU=(--network host --shm-size 16g --stop-timeout 40
     --cap-add IPC_LOCK --cap-add SYS_NICE
     --mount type=bind,src=/usr/local/Ascend/driver,dst=/usr/local/Ascend/driver,readonly
     --mount type=bind,src=/var/queue_schedule,dst=/var/queue_schedule)
for d in /dev/davinci{0..7} /dev/ummu/tid; do
  test -c "$d" || { echo "Missing device $d" >&2; exit 1; }
  NPU+=(--device "$d")
done
for d in /dev/{davinci_manager,hisi_hdc,devmm_svm,hisi_soc_cache_mgmt,ubagg,migvm_queue_mem,ubmempfd} \
         /dev/ubcore/* /dev/uburma/* /dev/infiniband/*; do
  if test -c "$d"; then NPU+=(--device "$d"); fi
done
for f in /usr/local/dcmi /etc/{ascend_install.info,hccn.conf,hccl_rootinfo.json} \
         /usr/lib64/{urma,liburma.so.0,liburma_common.so.0,libhrn5-rdmav34.so} /etc/libibverbs.d/hrn5.driver; do
  if test -e "$f"; then NPU+=(--mount "type=bind,src=$f,dst=$f,readonly"); fi
done
for n in 1 4; do
  docker run "${COMMON[@]}" "${NPU[@]}" "$IMAGE" \
    python3 /state/test_pd_local.py --mode hccl --pairs "$n" \
    --base-port 27300 --timeout 300 --link-timeout 90 \
    --report "/state/hccl-$n.json"
done
npu-smi info
```

两个独立角色进程调用镜像内的 `serving.kv_link --transport hccl --zero-bounce`。一对使用物理卡 0→4，四对使用 0→4、1→5、2→6、3→7。角色分别设置 `ASCEND_RT_VISIBLE_DEVICES` 和 `CUDA_VISIBLE_DEVICES`，进程内部按 0 起始的逻辑序号访问。两端按相同随机输入逐段验证设备上收到的 KV 和状态。TCP 仍用于握手和控制，要求 KV 载荷的 `tcp_bytes` 为零。

## 如何读结果

运行成功时退出码为 0，JSON 中 `passed` 和 `cleaned_up` 均为 `true`。`fixture` 还要看 `private_auth` 和 `http_acceptance`。HCCL 要看 `endpoints.send`、`endpoints.recv` 的 `verified` 和 `zero_bounce`，每个 rank 的 `direct_bytes` 和 `fabric_bytes` 相等，`tcp_bytes`、`fabric_failures` 和 `direct_fallback_bytes` 为 0。脚本已逐项检查，任一不符合即失败。

默认 HCCL 合成数据为 `--rows 784 --hot 760 --width 114048 --state-bytes 9653952`。下表按单向、每对统计，不把发送、接收重复相加。

| 阶段 | 成功时的载荷字节数 |
|---|---:|
| prime 前 760 行和首次状态 | 96,330,432 |
| extend 追加 24 行和更新状态 | 12,391,104 |
| repeat 完整重复命中 | 0 |
| 每对合计 | 108,721,536 |
| 四对合计 | 434,886,144 |

失败时查看 `$STATE/*.json` 的 `error` 和同名 `.json.logs/` 目录下的分角色日志。报告与日志目录不会覆盖，请指定新文件名重试。`--base-port B` 需要 B 到 B+2 供 HTTP、B+10 到 B+13 供 KV、B+20 到 B+23 供 HCCL 初始化、B+30 供控制，按模式和对数取用。HCCL 自身还会动态分配端口。超时或接收停止信号后脚本回收本次子进程，再检查端口是否已释放。若 `cleaned_up` 为假，请复查容器、日志、端口和 `npu-smi info`。验收耗时和合成传输耗时均不能换算为 TPS。

开发机可在安装了测试依赖并将 DeepInfer 根目录加入 `PYTHONPATH` 的环境执行 `python -m pytest -q test_pd_local_unit.py`。其中 HCCL 仅用合成日志覆盖判定逻辑，真实设备结果以现场报告为准。
