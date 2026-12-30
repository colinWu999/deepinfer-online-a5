# 性能与精度复现

报告对应 `deepinfer-online:0.2.0-a5`，Linux arm64，DeepSeek-V4.1-Flash-1017。运行前锁定独占时段，用同一份权重和同一版镜像，记录驱动、HCCL 网络、服务配置、实际设备数和是否冷启动。请把原始 JSON 留在现场，分享前先检查是否含内部信息。以下命令在解压后的 `field` 目录执行。所有输出文件使用新名字。

## 1　准备数据

在可联网且有权访问数据的机器执行以下命令，再将校验过的文件带入离线环境。首次准备后无需访问外网。

```bash
mkdir -p data
python3 a5bench/real_bench.py fetch --output data/gsm8k-test.jsonl
echo '3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14  data/gsm8k-test.jsonl' | sha256sum -c -
wc -l data/gsm8k-test.jsonl
```

使用 [OpenAI GSM8K](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data) 的 test.jsonl，共 1,319 题。客户端读取题目，参考答案只在本地参与评分。EP8 代表专家并行度为 8，不能把 DP8 和 EP8 相乘作为卡数。若使用 [GPQA](https://huggingface.co/datasets/Idavidrein/gpqa)，请按数据集授权条件准备文件，参考[真实题库测试说明](a5bench/README.md)。本包不带题目、答案或访问令牌。

## 2　双机 1P1D 主线

1. 按[双机操作卡](PAIR.md)完成 8P+8D 上线，保留 8 对链路检查、status、accept 和按 rank 的计数。确认 D 端能访问 `http://127.0.0.1:8000/v1/models`。压测客户端运行在 D 端。`CONF` 指向两机一致且当前生效的配置。
2. 先运行小样本，核查全部回包、TTFT 和缓存字段，再测全量。两个命令不要并行。真实样本的输出可提前终止，不应把输出上限当成实际长度。
3. 使用同模型、同权重、同题目次序、同并发，依次对照 TCP、HCCL 严格直传、HCCL 严格直传加 D 端异步调度。每一轮均保留两端 Host Engram。每次改配置须先停 D 后停 P，重新启动和验收。需要比较中位数时，每组独立执行至少 3 次，切换新目录记录。

```bash
python3 a5bench/pair_suite.py --file data/gsm8k-test.jsonl --config "$CONF" \
  --mode speed --speed-limit 32 --concurrency 4 --output-dir pair-quick
python3 a5bench/pair_suite.py --file data/gsm8k-test.jsonl --config "$CONF" \
  --output-dir pair-main
```

长输入单独切换到 `long`。使用与纯 P 一致的 100,352 个输入 token，高共享组复用 97,280 个，理论比例为 96.939%。低共享组目标为 0。实际是否命中按响应和引擎计数检查。首轮保持低并发，先验证能续写及 KV 传输，再逐级扩容。完整选项见[双机测试套件](a5bench/SUITE.md)。

```bash
python3 a5bench/pair_suite.py --file data/gsm8k-test.jsonl --config "$CONF" \
  --mode speed --speed-limit 32 --concurrency 4 --include-98k \
  --long-concurrency 1 --output-dir pair-long
```

## 3　单机混部对照

按[单机操作卡](CTL.md)启动 chat。将下列 `NAME` 改为实际 Docker 容器名。先要求非流式中文、英文问答均通过，再运行流式客户端。压测期间不要发送其他业务请求。

```bash
NAME=di-a5  # 若按报告复现时改了任务名，请改为 di-a5-verify
docker exec "$NAME" /opt/di-release/entry.sh python3 deploy/a5/check_chat.py
python3 a5bench/real_bench.py run --dataset gsm8k --file data/gsm8k-test.jsonl \
  --devices 8 --mode speed --limit 256 --concurrency 16 --max-tokens 32 --warmup 4 \
  --output gsm-speed.json
python3 a5bench/real_bench.py run --dataset gsm8k --file data/gsm8k-test.jsonl \
  --devices 8 --mode accuracy --limit 0 --concurrency 8 --max-tokens 1024 --warmup 4 \
  --output gsm-accuracy.json
```

为了区分首次命中编译形状和同进程复测，请在完成评分后，原样重复速度组两次，分别将输出文件名换为 gsm-speed-r2.json、gsm-speed-r3.json。首次试验使用镜像自带的 1,853 组 DeepJIT 缓存，不预装 97 组增量。需要验证增量包时请使用另一个全新状态目录，重做 prepare 和[预热包安装](JIT.md)，重新启动并发送同一组非流式检查和首轮 SSE 速度请求。

速度组关闭思考、温度为零，测 SSE 请求。短输出即使没有可提取的数学答案也参与时延统计，不以此组评分。精度模式用同一数据集独立生成，只有正常结束且成功解析到与标准答案一致的结果才计为正确。分母为计划计时题数。截断、解析失败和网络错误均不计为正确。

## 4　单机纯 P 对照

先停止其他配置，在本机通过 UDMA 自检后以 prefill 启动。默认监听回环 18081。容器名须和启动时一致。测试专用合成 Token ID 序列，每次输出 1 token。先用小负载校准，再选择正式规模。以下使用镜像内置客户端，输出文件保存在宿主机状态目录。

```bash
NAME=di-a5  # 若按报告复现时改了任务名，请改为 di-a5-verify
docker exec "$NAME" /opt/di-release/entry.sh python3 deploy/a5/check_prefill.py
docker exec "$NAME" /opt/di-release/entry.sh python3 -m serving.bench950 \
  --url http://127.0.0.1:18081 --cards 8 --prompt-tokens 100352 --shared-tokens 97280 \
  --requests 128 --concurrency 32 --stream --output /state/p-hot-small.json
docker exec "$NAME" /opt/di-release/entry.sh python3 -m serving.bench950 \
  --url http://127.0.0.1:18081 --cards 8 --prompt-tokens 100352 --shared-tokens 97280 \
  --requests 1280 --concurrency 256 --stream --output /state/p-hot.json
```

使用 `--shared-tokens 0` 可改测零共享。长输入零命中消耗更高，先降低请求总数和并发。`bench950` 先检查 8 个 rank 都在同轮达到设定命中，预热、缓存未就绪和失败样本必须单独列出。无法通过热身时保留 JSON，不能当成已达标的一轮。注意重新使用相同 nonce 可能导致历史尾部也命中。

### 重复测量及连接池对照

在同一进程保留缓存，重复 1,280 请求、256 并发的流式测试两次，换用 p-hot-r2、p-hot-r3 的文件名。再去掉 --stream 执行非流式对照，使用 p-hot-batch。服务返回完整非流式结果时不会提供客户端首字时间。最后按下面的命令将同一单进程内的连接池数从 1 改为 32，保持总并发 256 不变。每轮重新生成后缀，原始报告记录 nonce。需要严格重放时使用报告中的 --nonce 并清理历史命中影响。

```bash
for i in 1 2; do
  docker exec "$NAME" /opt/di-release/entry.sh python3 -m serving.bench950 \
    --url http://127.0.0.1:18081 --cards 8 --prompt-tokens 100352 --shared-tokens 97280 \
    --requests 1280 --concurrency 256 --stream --client-pools 32 \
    --output "/state/p-hot-pool$i.json"
done
python3 prefill-report.py "$STATE"/p-hot*.json
```

镜像内的 bench950 为每个流式请求保留 ttft_s。使用随包 prefill-report.py 从逐请求记录重算 P50、P90，插值位置为 (N−1)×p。脚本也会验证成功数、实际输出和缓存总量。遇到错误应先排查对应轮次。

## 5　读数

| 指标 | 统计方式 |
|---|---|
| 输入、输出长度 | 使用服务返回 usage。真实数据集报告均值和范围，另列输出上限 |
| 缓存率 | 总 cached_tokens ÷ 总 prompt_tokens。缺少计数记为未知。高命中时同时报告未命中吞吐 |
| TTFT P50、P90 | 从发出请求到收到首个可见 SSE 文本的客户端时延，单位 ms。心跳和空角色包不算 |
| 总吞吐 | 成功请求的输入加输出 token 数除以计时窗口墙钟秒数。输入含命中缓存的 token |
| 输出吞吐 | 成功生成的 token 总数除以相同秒数，反映生成速率 |
| 归一化 | 单机除以 8，双机全链路除以 16。单列纯 P 时只计算输入 token/s，按 P 侧 8 卡分摊 |
| 精度 | GSM8K 终答数值正确数 ÷ 计时题数。另列解析率、截断和失败。不能据此宣称通用能力或 GPQA 准确率 |

请将纯 P 输入吞吐与混部或双机的输出吞吐分表。缓存命中、模型、输入输出、客户端所在节点、并发、SSE、请求总数、版本不一致时，不能据此声称超过对手。
