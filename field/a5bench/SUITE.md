# 双机 1P1D 性能测试操作卡

在 D 端宿主机执行。双机已完成链路和基础推理验收，P 端独占 8 张卡，D 端独占 8 张卡。只请求 D 端 127.0.0.1 代理，默认 8000 端口，不直接调用 P 端 8100、D 内部 8200 或单机混部 18088。Python 3.9 及以上，仅使用标准库。可先进入发布包根目录运行下列单测。测试使用自建的模拟 HTTP 服务，不能代替两台真机的结果。

~~~bash
python3 -m unittest discover -s a5bench -p 'test_*.py' -q
~~~

## 1　准备真题

默认只跑公开的 [OpenAI GSM8K main 测试集](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data)。在联网准备机执行以下命令，通过允许的方式把原始文件送到 D 端。已有匹配副本时跳过下载，不要改行尾或截取前几行。

~~~bash
umask 077
python3 a5bench/real_bench.py fetch --output /tmp/gsm8k-test.jsonl
sha256sum /tmp/gsm8k-test.jsonl
~~~

固定 SHA256 为 3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14，共 1,319 题。文件含标准答案，保留在受控目录。发布物不带题库。单项工具、许可说明及本地授权 GPQA 测法见 [README.md](README.md)。

## 2　D 端一键测试

设置正在使用的双机配置文件，避免传到错误的端口。脚本只取必要的拓扑与配置字段，报告不复制内部密钥、地址、模型权重路径、题面、标准答案或模型原文。开启客户端鉴权时按站点规范注入 DEEPINFER_API_KEY，不使用 P/D 内部通信 secret。

~~~bash
umask 077
CONF=/etc/di-a5/pair-tcp.json
DATA=/tmp/gsm8k-test.jsonl
python3 a5bench/pair_suite.py --config "$CONF" --file "$DATA" --output-dir pair-gsm
cat pair-gsm/report.md
~~~

执行前读取 /ready 的部署标识、/v1/models 的服务别名与 /metrics 的 deepinfer_rank。必须同时发现 prefill 和 decode 角色各有 0 至 7 号 rank，并提供 inflight 字段。遇到 NORMAL、纯 P、缺少 rank、暖机失败、请求错误或任一阶段后部署标识变化时停止，已完成的阶段保留报告。拓扑检查无法证明具体机型、物理机器数、HCCL 直传或 Host Engram 已启用，仍需结合两台机器上的链路自检和实机日志。

- 默认顺序是 GSM8K 速度与精度。速度取前 256 题，并发上限 16，输出上限 32。精度跑全部 1,319 题，并发上限 8，输出上限 1,024。每组单独发送 4 个无关问候进行暖机，不计入测试请求数和计时。
- 默认模型 DeepSeek-V4.1-Flash-1017。需要自定义时用 --model。默认按原始文件顺序，也可加 --shuffle --seed 42。每轮使用相同模型版本、客户端并发和样本，输出目录必须是全新目录。无权读取配置时可省略 --config，手动传 --profile safe --port 8000，此时配置与传输协议无法由客户端独立验证。
- 同一服务连续执行两组测试会有重复题目和缓存残留。要做独立对比，用下列单项指令，按部署说明在各轮开始前建立相同状态，记录首次与热缓存结果。不要把连续测试的精度组吞吐当成冷启动吞吐。

~~~bash
# 小规模连通性检查
python3 a5bench/pair_suite.py --config "$CONF" --file "$DATA" \
  --mode speed --speed-limit 32 --concurrency 4 --warmup 2 --output-dir pair-smoke

# 全集短输出速度
python3 a5bench/pair_suite.py --config "$CONF" --file "$DATA" \
  --mode speed --speed-limit 0 --concurrency 16 --speed-tokens 32 --output-dir pair-speed

# 全集严格精度
python3 a5bench/pair_suite.py --config "$CONF" --file "$DATA" \
  --mode accuracy --accuracy-limit 0 --accuracy-concurrency 8 \
  --accuracy-tokens 1024 --output-dir pair-accuracy
~~~

## 3　可选的 98K 合成测试

safe 档最大上下文 32,768，不能承载 98K。两机都切换到经验证的 long 或 article 档，确保上下文允许 100,352 个输入 token 加生成上限，并预留足够 KV 池容量。首次可将 --long-concurrency 设为 1。显存或缓存不足时不要盲目提高并发。配置文件名替换为实际已启动的配置。

~~~bash
CONF=/etc/di-a5/pair-long.json
python3 a5bench/pair_suite.py --config "$CONF" --file "$DATA" \
  --mode speed --speed-limit 32 --concurrency 4 --include-98k \
  --long-requests 32 --long-concurrency 4 --long-warmup 16 --long-tokens 4 \
  --output-dir pair-98k
~~~

这项命令先测 32 道 GSM8K 真题，再经 /v1/completions 的 SSE 入口测两组独立的合成输入。沿用 serving/bench950.py 的 V4.1 短语 ID 和块对齐思路，按 1P1D 链路统计。两组输入均为 98 × 1,024 = 100,352 token，即 784 个 128-token 块。第一组请求首 token 不同，第二组共享 95 × 1,024 = 97,280 token，即 760 块。剩余 3,072 token 的首 token 在暖机和计时请求间不重复。预设共享比例分别为 0 和 95/98 ≈ 96.939%，真实命中率仍取服务响应。预热并不保证每个 P rank 已缓存同一前缀。重复同一 seed 会复现请求，也可能复用上一轮历史，需留意实际统计。

长序列输出上限默认 4，以覆盖 P 到 D 的续写。若将 --long-tokens 设为 1，则可对齐历史纯 P 的输入、共享长度与输出上限，但请求可能只在 P 完成，不能据此核验跨机 KV 传输。1P1D 代理会把 P 返回的缓存数附到 D 的每个续写结果，客户端取最终 usage.prompt_tokens_details.cached_tokens。字段缺失时记录未知，不能当作 0 命中。请同时检查每条实际生成长度，EOS 提前结束时仍可能没有 D 端续写。

## 4　解读报告

每组的 multi_token_requests 表示实际生成至少 2 个 token 的成功请求数。长序列组的 cache_matched_requests 单独统计服务报告的缓存量恰好达到预设前缀长度的次数。只有每个计时请求都返回该目标缓存量时，cache_all_at_target 才为 true。前缀不足、缓存残留、超长上下文被驱逐或缺少字段，都可能使条件不成立。没有任何可用计数时为 null，不推断命中率。

- report.md 给出每组的实测输入输出长度中位数、输出上限、成功数及总请求数、并发、缓存命中率、TTFT P50/P90、输入/输出/总吞吐、单卡总吞吐和准确率。report.json 另含详细设置、计时和暖机请求的逐条长度、命中数、首字时间、结束原因、错误类别、各阶段 rank 快照和部署标识。服务声明的传输协议与开关只反映提供的配置。
- 计时含新建连接、服务排队、计算、SSE 接收与结果处理。并发上限不等于实际同时活跃请求数。客户端取第一个非空正文片段作为 TTFT。首字为空的请求不进入首字分位数。计时中不自动重试。
- 命中率按成功请求的缓存 token 总数除以输入总数，缺少信息则显示未知。输入 TPS 含已缓存输入。E2E 总 TPS 为成功输入与输出之和除以本组墙钟秒数，单卡指标一律除以 16。不能用双机 E2E 总量除以 8 与纯 P 单卡指标比较。
- GSM8K 使用同一个英文提示模板、温度 0、关闭思考。精度只认最后一行有四个井号加纯数字的正常完成输出。截断、错误、格式不符的题均计入准确率分母且不得分。该指标是现场严格抽取分数，与其他模板产生的结果不能直接比较。
- 返回码 0 表示所有计划组已完成并成功返回，1 表示阶段或服务检查失败，2 表示配置、参数、数据集或报告路径错误。无结果时检查配置文件、哈希、代理端口和 /metrics。若服务无响应，优先用双机验收工具排查两端日志、链路与首个失败 rank。
