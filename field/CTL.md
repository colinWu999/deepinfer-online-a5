# Atlas 850E · DeepInfer Online 0.2.0 单机 8 卡现场操作卡

**双机 1P1D 部署**请先在两台机器分别完成本页第 1 至 3 节，然后进入 [双机 1P1D 操作卡](PAIR.md)。双机模式不要启动本页第 4 节的单机服务。

本助手在 Linux arm64 宿主机运行，使用 Python 3.9 及以上版本的标准库。目标是 1 台 Atlas 850E 上的 8 个可用 NPU，模型目录为 DeepSeek-V4.1-Flash-1017。现场请选择 **Docker 或 containerd 其中一种**，两条路径不能同时占用同一组设备。

脚本与本指南默认使用 Docker。现场若使用 containerd，可指定 `--engine ctr`，默认命名空间为 `deepinfer`。以下命令在 `di-ctl.py` 所在目录的同一 Bash 终端执行。可在任意命令末尾追加 `--dry-run` 查看计划，预览不会运行外部命令。离线开发机的预览可能没有显示现场才有的可选设备和驱动文件。

## 1　核对设备和运行时

```bash
uname -m
npu-smi info
npu-smi info -t topo
ls -l /dev/davinci{0..7} /dev/ummu/tid
ls -ld /usr/local/Ascend/driver /var/queue_schedule
python3 di-ctl.py --help
```

确认 8 卡处于本次作业可独占状态，没有旧服务、残留任务或其他用户占用。确认主机固件、驱动、用户态组件与镜像版本兼容。使用有权限的本机管理员账户和可信的本地容器引擎。脚本不会安装驱动、配置通信网或主动关闭其他作业。

```bash
# 默认使用 Docker，先确认当前上下文指向本机
docker context show
docker ps
CTL=(python3 di-ctl.py --engine docker)

# 若使用 containerd，改用以下两行
# ctr -n deepinfer tasks ls
# CTL=(python3 di-ctl.py --engine ctr --namespace deepinfer)
```

镜像归档由用户离线带入，两台机器均可使用同一份。默认任务名 `di-a5`。如需改名，将 `--name di-a5-lab` 追加到 `CTL` 数组并在整个流程保持一致。助手不会覆盖同名的未知容器。旧版的 `di950serve` 和 `di950vllm` 需要由对应的旧版管理程序维护。

## 2　导入并检查版本

将镜像和同名 `.tar.sha256` 文件放在同一目录。命令中的 `../images` 指该目录，请根据解压位置修改。也可以直接指定 `deepinfer-online-0.2.0-a5-linux-arm64.tar`。传入 `--sha256` 可指定从可信渠道核对的 64 位摘要。

```bash
"${CTL[@]}" load --archive ../images --dry-run
"${CTL[@]}" load --archive ../images
"${CTL[@]}" version
```

导入前会检查完整归档的 SHA-256、单镜像标签、Linux arm64 架构和可用的 OCI 索引元数据。Docker 的本地标签为 `deepinfer-online:0.2.0-a5`，containerd 通常显示为 `docker.io/library/deepinfer-online:0.2.0-a5`。导入会更新本地同名镜像标签，先确认这个标签可以更新。`version` 使用短生命周期容器，不挂载权重或 NPU。导入成功不代表设备验证成功。

## 3　挂载模型，检查环境，完成构建

以下示例把状态留在专用本地持久目录，权重仍存放在原位置。预留足够的磁盘、主存以及共享内存，具体需求取决于编译和服务配置。换镜像版本、芯片型号、核数或驱动工具链时，改用新的空状态目录。切勿在 28 核与 32 核环境间混用 JIT 或编译产物。

```bash
umask 077
MODEL=/mnt/share/weight/DeepSeek-V4.1-Flash-1017
STATE=/var/lib/di-a5
ARGS=(--model-dir "$MODEL" --state "$STATE" --ai-cores auto)
test -s "$MODEL/model.safetensors.index.json"
test -s "$MODEL/config.json"
test -s "$MODEL/tokenizer.json"
"${CTL[@]}" check "${ARGS[@]}" --dry-run
"${CTL[@]}" check "${ARGS[@]}"
```

`DI_AI_CORES` 或 `--ai-cores` 可选 `auto`、`28`、`32`。优先使用自动识别。仅在确认实际核数后显式指定，不能单凭机器名称推断。如果本版入口需要现场提供配套的 CANN SHMEM wheel，给 `ARGS` 增加 `--shmem-wheel /data/cann_shmem.whl`。该参数只负责把文件只读挂到 `/offline/cann_shmem.whl`。

下一步逐条执行。任何一步失败，保留首处错误并先排查，避免继续占用设备。每一步的退出码都来自实际执行命令。

```bash
set -o pipefail
"${CTL[@]}" prepare "${ARGS[@]}" 2>&1 | tee "$STATE/prepare.log"
"${CTL[@]}" test "${ARGS[@]}" 2>&1 | tee "$STATE/test.log"
# long-eplb 或 prefill 启动前，还需在当前 8 卡上检查 UDMA
"${CTL[@]}" udma "${ARGS[@]}" 2>&1 | tee "$STATE/udma.log"
```

检查 8 个进程的设备初始化、HCCL 求和结果及 UB 状态。8 卡求和测试预期为 36，关注是否每个进程都准备就绪。UDMA 单独检查，不用一次普通 HCCL 自测代替。每次联调使用相同目录。`check`、`prepare`、`test`、`udma` 都以前台临时容器运行，结束后容器删除，持久化目录保留。

单机或双机的每个 28 核 9572 节点可以在此时按[预热操作](JIT.md)安装选配增量包。部署前和安装时必须保持使用该状态目录的容器已停止。

## 4　启动一个服务

| 模式 | 用途 | 本机端口 | 附加检查 |
|---|---|---:|---|
| `chat` | 短对话混部 | 18088 | 先跑通此模式 |
| `long` | 共享长前缀、YoCo 与前缀亲和 | 18088 | 对照冷、热结果与缓存计数 |
| `long-eplb` | 长输入与专家负载均衡 | 18088 | 先通过 UDMA |
| `prefill` | 独立预填充，输出上限 1 | 18081 | 先通过 UDMA |

```bash
"${CTL[@]}" serve chat "${ARGS[@]}"
"${CTL[@]}" status
"${CTL[@]}" logs --state "$STATE" --tail 100
# 跟踪日志，Ctrl+C 只退出跟踪
# "${CTL[@]}" logs --state "$STATE" --follow
```

`serve` 后台启动。容器 running 只说明任务存在。服务始终通过主机回环地址访问，等待就绪后发送真实请求，检查文本、结束原因和 usage。以下请求适用于 chat 模式。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:18088/ready
curl --noproxy '*' -fsS http://127.0.0.1:18088/v1/models
curl --noproxy '*' -fsS --max-time 900 http://127.0.0.1:18088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"请用中文介绍北京的两个景点。"}],"thinking":{"type":"disabled"},"temperature":0,"max_tokens":128,"stream":false}'
```

首次加载大模型和新形状编译可能耗时较长。现场性能数据应分开记录初次编译、预热和稳定压测。`logs` 从宿主机 `$STATE/logs/server.log` 读取，若容器在入口之前就失败，另查 Docker 日志或 containerd 运行时错误。停止服务后仍可直接在宿主机查看持久日志。

## 5　切换与释放

停止流量并等在途请求完成后执行下列命令。切换模式时先停止已有任务，确认 8 卡释放，再运行一条不同的 `serve` 命令。

```bash
"${CTL[@]}" stop
npu-smi info
# 例如随后切换到长文档模式
# "${CTL[@]}" serve long "${ARGS[@]}"
```

助手核对归属标签。Docker 按容器完整 ID 停止，等待上限 330 秒，再移除容器。containerd 发送 SIGTERM，最多等 330 秒，核对任务状态并清理已经停止的任务和容器。若未退出或身份发生变化，停止自动清理，请检查任务列表和日志。脚本不清空 `/state` 或删除模型。

## 资源映射

| 宿主机 | 容器路径和权限 |
|---|---|
| `--model-dir` | `/model` 只读 |
| `--state` | `/state` 读写，保存构建、JIT 与日志 |
| `/usr/local/Ascend/driver` | 同名路径只读 |
| `/var/queue_schedule` | 同名路径读写 |
| 现场存在的 DCMI、URMA、HCCL 配置和驱动库 | 同名路径只读 |
| `/dev/davinci0` 至 `/dev/davinci7`、`/dev/ummu/tid` | 检查并逐个映射 |
| 现场存在的管理、UB、URMA、InfiniBand 设备节点 | 探测后逐个映射 |

助手不覆盖镜像内的 `/di`。NPU 作业使用主机网络，容器共享内存上限 160 GiB，添加 IPC_LOCK 和 SYS_NICE 两项能力，不启用 `--privileged`。临时构建和服务都应在专用可信节点执行。可在本目录运行 `python3 -B -m unittest -q test_ctl.py` 检查助手的命令构造、归档和退出逻辑。该测试使用模拟容器引擎，不能代替现场验证。
