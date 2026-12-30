# Atlas 850E 双机 1P1D 现场操作卡

**两台 Linux arm64 服务器，每台独占 8 卡。** P 运行预填充，D 同时运行解码和 API 代理。两端各为 DP8、EP8、CP1。D 的 `serving.pair up d` 已经管理代理，不要再单独启动代理。和单机混部共用同一镜像，双机模式要先停掉两台机器上的单机服务。以下命令分别在 P、D 的 Bash 终端执行。

## 1　准备两台机器

先按 [单机操作卡](CTL.md) 在两端完成镜像导入、`version`、`check`、`prepare` 和 `test`。两边使用相同版本、相同权重和分词器，编译与 JIT 缓存保存在各自机器的本地状态目录。不要把两台机器的状态目录放在同一个共享路径。前台测试完成后检查设备已经释放。

| 参数 | P 端示例 | D 端示例 |
|---|---|---|
| 主机控制网地址 | 10.0.0.11 | 10.0.0.12 |
| 主机网卡 | ens2f0 | ens2f0 |
| 设备节点 | davinci0 至 davinci7 | davinci0 至 davinci7 |
| 常驻容器名 | di-p | di-d |
| 内部 HTTP | 10.0.0.11:8100 | 10.0.0.12:8200 |
| 客户端 HTTP | 无 | 127.0.0.1:8000 |

两台机器的地址和网卡名都要用现场值替换。运行 `ip -br addr`、`ip route get 对端IP`，确认主机 IP 绑定和路由正确。`--nic` 传给 `HCCL_SOCKET_IFNAME` 与 `GLOO_SOCKET_IFNAME`。助手根据 JSON 中的节点角色设置 `HCCL_IF_IP`。这些是主机网络设置，不能替代设备网络、交换网络和 HCCL 互联的预配置。

| 位置 | 需要的端口 |
|---|---|
| P 内网 | 8100，19700 至 19707，19900 用于临时链路检查 |
| P 内网，HCCL 或 Gloo | 另加 19800 至 19807，用于进程组初始化 |
| D 内网 | 8200 |
| 回环 | D 8000 供客户端调用。两机分别保留 23283、23483 供本地引擎初始化 |

只在可信网络开放 P/D 内部通信。HCCL 或 Gloo 实际数据连接可能还要开放站点分配的端口。共享密钥用于认证，不提供链路加密。不要把内部 HTTP 或 KV 端口暴露到公网。外部客户端可使用现场已批准的隧道或带 TLS 和鉴权的网关访问 D 的回环地址。

### 两台机器共同设置

从包含 `di-ctl.py` 的发布目录执行，默认使用 Docker。若使用 containerd，请把 `CTL` 改为 `CTL=(python3 di-ctl.py --engine ctr --namespace deepinfer)`。在每台主机上沿用导入镜像时的容器引擎以及编译阶段的模型与状态路径。

```bash
umask 077
CTL=(python3 di-ctl.py --engine docker)
MODEL=/mnt/share/weight/DeepSeek-V4.1-Flash-1017
STATE=/var/lib/di-a5
NIC=ens2f0
P_IP=10.0.0.11
D_IP=10.0.0.12
CONF_DIR=/etc/di-a5
mkdir -p "$CONF_DIR"
CONF="$CONF_DIR/pair-tcp.json"
CORES=auto
```

```bash
# 仅在 P 端
NODE=p
```

```bash
# 仅在 D 端
NODE=d
```

在两端分别定义下面的函数，之后只需运行同一条命令，角色随本机 `NODE` 变化。`pairctl` 每次调用都会读取当前 `CONF`，切换配置时无需重写函数。

```bash
pairctl() {
    "${CTL[@]}" pair "$@" --name "di-$NODE" --config "$CONF" \
      --model-dir "$MODEL" --state "$STATE" --ai-cores "$CORES" --nic "$NIC"
}
```

## 2　先生成 safe + TCP + Host Engram 配置

**只在 P 端生成一次**。文件会以 0600 权限独占创建，拒绝覆盖已有文件。两个宿主机上的模型路径可以不同，在容器内始终映射到只读 `/model`。两台机器都只读挂载自己的配置到 `/run/di/pair.json`。不要把配置放入可写状态目录。

**首次联调也请显式启用 Host Engram。** 双机管理程序以配置文件中的开关为准，单机环境变量不能代替 `--host-engram`。按 1017 的两张表估算，768,022,850 行 × 256 列 × 1 字节约为 183.1 GiB。即便均摊到 8 张卡，设备查表仅数据部分也约需 22.9 GiB/卡，另有缩放因子、通信和工作区。启用文件映射的 Host 查表可降低 HBM 压力，仍需在两台主机预留足够的内存及存储带宽。以下两个配置都保留每个 rank 两个查表工作线程。

```bash
# P 端
"${CTL[@]}" pair init --config "$CONF" --p-ip "$P_IP" --d-ip "$D_IP" \
  --profile safe --transport tcp --host-engram --engram-workers 2 \
  --hash-weights --startup-timeout 3600
```

通过现场批准的安全通道，把这个文件原样复制到 D 端的 `$CONF`。例如已配置 SSH 且同一账号可写目标目录时，在 P 执行 `scp -p "$CONF" "$D_IP:$CONF"`。切勿在 D 端重新生成文件。两端分别运行下列命令，确保摘要完全相同。不要打印、截图或分享 JSON 内容。

```bash
chmod 600 "$CONF"
sha256sum "$CONF"
pairctl plan
pairctl check "$NODE" --dry-run
pairctl check "$NODE"
```

`plan` 打印各角色参数与端口，不打印内部密钥。P 和 D 应分别显示 `host_engram=1 workers=2`，代理只处理请求路由，显示 `host_engram=0` 为正常现象。`check` 要求本机端口和设备空闲。`--hash-weights` 会在服务启动和基线记录时读取完整权重，遇到存储较慢可调大启动超时。TCP 仅指跨机传递 KV 使用的协议，组内专家计算仍需可用的昇腾通信环境。

## 3　先检查链路，再启动模型

下列阶段按顺序执行。每次链路检查先在 P 开始，随即在 D 执行同一行。不要等 P 返回后再启动 D。两边应在本版默认的 180 秒 KV 超时内进入同一阶段。

```bash
# 两端，先 1 对，双方通过后再检查 8 对
pairctl link "$NODE" --pairs 1
pairctl link "$NODE" --pairs 8
```

`link` 使用合成数据，检查预热、增量和全命中传输。核对两端退出码为零、输出 `verified` 及全部 rank。TCP 或 Gloo 的 link 不挂 NPU，HCCL 的 link 映射设备。链路通过只说明合成数据路径可用。要确认真实服务使用直传，还要完成第 5 节验收。

### 可选的真实模型一致性对照

在 D 还没有启动常驻服务时独占 8 卡执行。测试将额外加载一次 NORMAL 模型并记录固定用例。`record` 同样由本轮配置启用 Host Engram，并关闭 ZOS，使其作为单组参考。文件存放在 D 的 `$STATE` 下。若本轮仅检查连通性，可暂时跳过 record 与后面的 compare，后续完整验收再补做。

```bash
# 仅 D 端
pairctl record --baseline normal-tcp01.json
```

### 启动常驻服务

```bash
# 先在 P 执行。P 开始加载后在 D 执行，不需要等 P 完全就绪
pairctl up "$NODE"
"${CTL[@]}" status --name "di-$NODE"
"${CTL[@]}" logs --name "di-$NODE" --state "$STATE" --follow
```

两端都应看到 `READY · native`，D 还需等待自动启动的代理就绪。Ctrl+C 只退出跟踪日志。日志保存在 `$STATE/logs/server.log`。常驻容器为 `di-p` 和 `di-d`，短任务自动追加 `-check`、`-status` 等后缀，避免与常驻容器重名。容器状态 running 不代表 HTTP 已可用。

## 4　D 端验收客户端与全部 8 对 rank

这些命令在 D 执行。`pairctl status` 是 P/D 一致性检查，属于无设备的临时容器，与本机的容器状态命令不同。报告和基线只接受文件名，写入 `$STATE`，每轮换新文件名。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8000/ready
curl --noproxy '*' -fsS http://127.0.0.1:8000/v1/models
pairctl status --report status-tcp01.json
# 如果在 D 执行过 record
pairctl compare --baseline normal-tcp01.json
pairctl accept --report accept-tcp01.json

curl --noproxy '*' -fsS --max-time 900 http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"请列出两个北京的景点。"}],"thinking":{"type":"disabled"},"temperature":0,"max_tokens":64}'
```

`status` 和 `accept` 以代理身份访问两组服务，并核对 P 与 D 真实进程报告的 Host Engram 配置和工作线程数。验收期间不要同时发送其他业务流量。在 D 执行以下检查，并在两端分别检查本轮日志中的 8 条 `Host Engram active` 记录。如果使用已有日志，按本次启动时间区分。可再运行 `pairctl accept --advanced --report accept-advanced01.json`，包含额外的约束、打分、工具与图像检查。

```bash
python3 - "$STATE/accept-tcp01.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
assert r["passed"] and r["transport"] == "tcp" and len(r["probes"]) == 8
for role in ("prefill", "decode"):
    c = r["peers"][role]["contract"]
    assert c["engram_host"] and c["engram_workers"] == 2
for row in r["probes"]:
    assert row["extend"]["cached"] == 256 and row["transport_delta"]["tcp_bytes"] > 0
print("PASS TCP + Host Engram configuration, 8 rank pairs")
PY
```

**确认实际查表。** `pair up` 在 Docker 和 containerd 中都会传入 `DEEPINFER_SERVE_TIMING=1`。服务约每秒更新一次各 rank 的累计计数。上面的 `contract` 验证了配置，下面的函数检查同一次启动、同一组服务接收请求前后的查表增量。请在 D 端定义并运行，切换 HCCL 后继续使用。只对本手册的 `safe` 档位执行此检查，D 端启用计算图的其他档位可能不报告 eager 查表计数。

```bash
verify_host_engram() {
    python3 - "$STATE/$1" "$STATE/$2" <<'PY'
import json, sys
before, after = [json.load(open(path, encoding="utf-8")) for path in sys.argv[1:]]
assert before["passed"] and after["passed"]
assert before["profile"] == after["profile"] == "safe"
assert before["deployment"] == after["deployment"], "P/D restarted"
keys = ("engram_batches", "engram_rows", "engram_layers")
for role in ("prefill", "decode"):
    old, new = [report["peers"][role]["ranks"] for report in (before, after)]
    assert len(old) == len(new) == 8
    for rank, (a, b) in enumerate(zip(old, new)):
        delta = {k: b.get(k, 0) - a.get(k, 0) for k in keys}
        print(role, rank, delta)
        assert min(delta.values()) > 0, (role, rank, "no eager Host Engram activity")
print("PASS Host Engram activity on P and D")
PY
}
verify_host_engram status-tcp01.json accept-tcp01.json
```

正常情况下，16 个 rank 的批次、行数和层次数均增加。若计数还未刷新，等待 2 秒，执行 `pairctl status --report after-tcp01.json`，再用 `verify_host_engram status-tcp01.json after-tcp01.json` 核对。仍无增量时，检查两端是否均通过本版助手启动、日志是否启用了 Host Engram、请求是否到达所有 rank。报告中还可查看 `engram_readback_us`、`engram_submit_us`、`engram_wait_us`、`engram_upload_us`，这些是主机侧累计计时，不能相加当作端到端延迟。

## 5　切换 HCCL 设备直传、Host Engram 和 D 端异步调度

先按照第 6 节停止两端的 TCP 服务。保留原配置作为回退点。只在 P 生成新的配置，下面是组合验证示例。分步排查时，首轮仅删去最后的 `--decode-zos`，保留 `--host-engram --engram-workers 2`。直传验证通过后停掉两端，用新文件再加上 ZOS。`--device-mb 1024` 表示两端每个 rank 各有 1 GiB 缓存预算，先确认 HBM 余量。

```bash
# 两端均修改当前文件名
CONF="$CONF_DIR/pair-hccl.json"
```

```bash
# 只在 P 端执行
"${CTL[@]}" pair init --config "$CONF" --p-ip "$P_IP" --d-ip "$D_IP" \
  --profile safe --transport hccl --zero-bounce --device-mb 1024 \
  --kv-timeout 180 --hash-weights \
  --host-engram --engram-workers 2 --decode-zos
```

再次安全复制新配置到 D，核对权限和摘要。两端按第 2、3 节执行 `plan`、`check`、单对 `link`、八对 `link`，可选在 D 记录新基线 `normal-hccl01.json`，再先 P 后 D 启动。D 就绪后执行以下检查。

```bash
pairctl status --report status-hccl01.json
# 仅在本次记录了基线、且配置打开了 --decode-zos 时运行下一行
pairctl compare --baseline normal-hccl01.json --cancel-race
pairctl accept --report accept-hccl01.json
python3 - "$STATE/accept-hccl01.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
assert r["passed"] and r["transport"] == "hccl" and len(r["probes"]) == 8
for role in ("prefill", "decode"):
    contract = r["peers"][role]["contract"]
    assert contract["engram_host"] and contract["engram_workers"] == 2
    print(role, "Host Engram", contract["engram_host"], "workers", contract["engram_workers"])
for row in r["probes"]:
    d = row["transport_delta"]
    assert d["direct_bytes"] == d["fabric_bytes"] > 0
    assert d["tcp_bytes"] == d["direct_failures"] == d["fabric_failures"] == 0
    assert row["extend"]["cached"] == 256 and row["zos_steps"] > 0
    print("rank", row["rank"], "direct bytes", d["direct_bytes"], "zos steps", row["zos_steps"])
PY
verify_host_engram status-hccl01.json accept-hccl01.json
```

该检查针对上面的组合配置。分步验证时如未启用 ZOS，去掉 `compare` 的 `--cancel-race`，把检查脚本中的 `and row["zos_steps"] > 0` 和 `, "zos steps", row["zos_steps"]` 删去，保留 Host Engram 检查。`transport=hccl` 本身不等同于设备直传，必须同时核对 `direct_bytes` 的增量和回退计数。另在 P、D 各自检查 `grep -c 'Host Engram active' "$STATE/logs/server.log"` 及本轮 8 个进程的 Host 查表日志。开启 ZOS 后确认 D 端的业务请求实际增加了 `zos_steps`。这些结果不能代替吞吐、延迟和精度测试。

`safe` 最大上下文为 32,768。跑通后再改成 `--profile long` 测长文档。`article` 的显存池和批量更大，不建议直接用作首次启动配置。改变上下文、权重、摘要规则或部署修订后重新录制 NORMAL 基线。

## 6　停止与故障排查

先停止流量并等待请求收尾，**先在 D 端执行下列停止命令，确认代理和 D 退出，再到 P 端执行**。命令只管理本助手创建并通过标记检查的容器。

```bash
"${CTL[@]}" stop --name "di-$NODE"
npu-smi info
```

若没有就绪，先核对两机配置文件摘要和权重、绑定地址、时间同步、主机网卡与设备网络、端口、防火墙、首个报错 rank 和 HBM 余量。若要回退到 TCP，确认两边都已停止，再把两端的 `CONF` 改回 `"$CONF_DIR/pair-tcp.json"`，重新检查和启动。保留本轮日志与报告，切勿把含内部密钥的配置文件放入反馈包。
