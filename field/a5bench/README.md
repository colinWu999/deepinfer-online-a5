# A5 现场真题测试

宿主机 Python 3.9+，仅使用标准库。只向本机 127.0.0.1 的聊天服务发送推理请求。客户端不使用代理，不跟随推理重定向。无 Docker 或 NPU 的工作站也能运行单元测试。以下命令从交付物根目录执行。

## 1　测试语料

联网准备机从 [OpenAI 原始 GSM8K 仓库](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data) 取得 main 测试集，完整 1,319 题。发布物不附测试题或标准答案。

~~~bash
umask 077
python3 a5bench/real_bench.py fetch --output /tmp/gsm8k-test.jsonl
sha256sum /tmp/gsm8k-test.jsonl
~~~

固定版本为 3101c7d5072418e28b9008a6636bde82a006892c。原始 test.jsonl 共 749,738 字节，SHA256 为 3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14。下载和执行均校验完整文件。请将原文件通过获准的离线介质带到验证机，保持换行和编码不变。指定 --limit 选取部分题目，无需裁剪文件。

[GPQA 官方数据集](https://huggingface.co/datasets/Idavidrein/gpqa) 需用户在官方入口接受访问条件。本工具不会代为申请，不内置题目，也不会从其他来源下载。已有授权时在本地准备 UTF-8 JSONL，每行一题。支持两种字段组合。

- 原始 Question、Correct Answer、Incorrect Answer 1、Incorrect Answer 2、Incorrect Answer 3。按 seed、文件行号和原选项下标的 SHA256 排序，答案位置可重现。
- 已排好选项的 question、choices、answer。choices 必须为四个不同字符串的数组。answer 用大写 A/B/C/D 或从零开始的整数 0–3。已有顺序会保留。

不同 GPQA 子集分别测试并标明来源，不混用结果或将授权数据带入公开报告。答案只用于本机比对。发往模型的 GPQA 请求含四个正常候选项，不携带正确标记。

## 2　准备服务

使用混部 chat 服务，默认模型名 DeepSeek-V4.1-Flash-1017，端口 18088。用 /v1/models 核对别名，必要时给 run 增加 --model 和 --port。若已开启认证，预先在宿主机环境中设置 DEEPINFER_API_KEY，工具自动读取。客户端不会打印密钥。确保服务上下文至少容纳实际输入和配置的输出上限。测试时不要混入其他服务流量。

~~~bash
python3 -m unittest discover -s a5bench -p 'test_real_bench.py' -v
python3 a5bench/real_bench.py run --dataset gsm8k --file /tmp/gsm8k-test.jsonl \
  --mode speed --limit 8 --concurrency 1 --max-tokens 32 --warmup 1 \
  --devices 8 --output gsm8k-smoke.json
~~~

## 3　速度、长回答与精度

下面两组不是同一种负载。短输出仅检查响应速度；精度须让模型有足够输出空间，不能把 max_tokens 当作每题实际输出长度。每次都用新输出文件，所有操作均拒绝覆盖已有路径。

~~~bash
python3 a5bench/real_bench.py run --dataset gsm8k --file /tmp/gsm8k-test.jsonl \
  --mode speed --limit 256 --concurrency 16 --max-tokens 32 --warmup 4 \
  --token-based --devices 8 --output gsm8k-speed.json

python3 a5bench/real_bench.py run --dataset gsm8k --file /tmp/gsm8k-test.jsonl \
  --mode accuracy --limit 0 --concurrency 8 --max-tokens 1024 --warmup 4 \
  --token-based --devices 8 --output gsm8k-accuracy.json

# 仅在已取得本地授权文件时执行
python3 a5bench/real_bench.py run --dataset gpqa --file /secure/gpqa.jsonl \
  --mode accuracy --limit 0 --concurrency 8 --max-tokens 2048 --warmup 4 \
  --seed 42 --token-based --devices 8 --output gpqa-accuracy.json
~~~

所有请求都是 /v1/chat/completions，temperature=0、thinking.type=disabled、单轮英文指令，启用 SSE 和 stream_options.include_usage。默认按文件行号，--limit 0 使用全部有效行。增加 --shuffle --seed 42 可进行确定性排序，先排序再截取。每个请求独立建连，不重试。计时前发送单独的合成问候用作暖机，不会把计时题目送入暖机。暖机没有清理此前服务中已存在的缓存，速度与精度连续测试可能重复命中，比较前应重建相同缓存状态。建议每组独立运行三轮并报告中位数，同时保留所有原始 JSON。

## 4　报告口径

- settings 记录文件和提示模板 SHA256、顺序规则、模型、请求参数及设备数。warmup 与 requests 分开。index 是从零开始的提交顺序，source_line 是原文件从一开始的行号；并发下网络送达顺序可能变化。记录中无题目正文、原始输出、答案、服务端错误正文或 API 密钥。服务端是否记录请求需独立检查。
- summary.seconds 是计时组从提交到全部结束的总墙钟时间，含错误请求耗时。成功需收到 HTTP 200、正确 SSE、结束原因、有效 usage 和 [DONE]。请求级延迟从发起 HTTP 请求到消费后返回。TTFT 是到第一个非空正文片段的时间，忽略角色和空事件。P50、P90 用线性插值，空输出计入 empty_outputs，不进入首字分位数。
- prompt_tokens、completion_tokens 来自服务端。input_tps 含已缓存输入，output_tps 仅算生成，total_tps 为输入加输出，均用成功请求 token 总量除以总墙钟时间。后缀 _per_device 按 --devices 的实际参测总数归一化。单卡吞吐是平均量，不是逐卡读取值。
- cache_hit_fraction 是成功请求中 cached_tokens 总数除以输入总数。任一成功请求缺少该计数时，缓存命中率和 uncached_input_tps 记为 null。此类真题没有预设的 97% 命中，不能直接和固定 98K 高复用的纯预填充数据比较。
- --token-based 额外给出 estimated_token_weighted_tpot_ms。筛选有 TTFT 且输出至少 2 个 token 的请求，计算其总剩余延迟除以首 token 后的总 token 数。由于流式合并、网络和尾帧开销，该值是近似数，不是逐 token 设备时间线。
- 准确率采用严格本地规则，最后一个非空行须为四个井号加纯数值，GPQA 则为四个井号加唯一选项字母。GSM8K 使用十进制精确比较，支持规范千分位和正负号。遇到 length、错误、格式不符一律不给分。accuracy 与 extraction_rate 的分母为全部计时题，另报 accuracy_given_extracted。该提示模板和抽取规则不是官方排行榜协议，不能直接与其他评测口径混用。
- 退出码 0 表示所有计时请求完成，与答案正确率无关。1 表示暖机失败或存在计时请求错误。暖机失败时不会继续正式计时。2 表示参数、文件、数据完整性或下载异常。失败时先排查端口、授权、模型别名、上下文上限、并发阈值和服务端流式统计配置。
