# DeepInfer 在线接口

本文面向应用开发者。请连接 `normal` 或 `proxy` 公共入口，预填充与解码节点的内部接口不接收客户端请求。示例默认地址为 `http://127.0.0.1:8000`。模型名以 `GET /v1/models` 返回的 `id` 为准。若名称以 `-fixture` 结尾，该进程只运行链路测试，不生成真实模型回答。

## 先验证一条请求

```bash
export BASE=http://127.0.0.1:8000
curl -fsS "$BASE/ready"
curl -fsS "$BASE/v1/models" -H "Authorization: Bearer $DEEPINFER_API_KEY"

curl -N "$BASE/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $DEEPINFER_API_KEY" \
  -d '{
    "model": "DeepSeek-V4.1-Flash-1017",
    "messages": [{"role": "user", "content": "用一句话介绍 KV Cache。"}],
    "temperature": 0,
    "max_tokens": 128,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

首个 Chat 增量携带 `role`，同一帧可能已经包含回答文本。逐帧拼接 `choices[i].delta.content`，按 `index` 区分候选。思考增量为 `reasoning_content`。开启 `include_usage` 后，末尾单独的统计帧含 `choices: []`。遇到 `data: [DONE]` 结束。请关闭反向代理对 SSE 的响应缓冲。

## 入口和限制

| 路径 | 作用 |
| --- | --- |
| `GET /health` | 进程存活，免鉴权 |
| `GET /ready` | 引擎能否接收请求，未就绪返回 503，免鉴权 |
| `GET /metrics` | Prometheus 文本指标 |
| `GET /v1/models`、`GET /v1/models/{model}` | 当前模型列表及详情 |
| `POST /v1/chat/completions` | 多轮对话、图文、工具、结构化输出、多候选 |
| `POST /v1/completions` | 文本或 token ID 续写、批量、多候选 |
| `POST /v1/messages` | Anthropic Messages 文本、图文、工具和事件流 |
| `POST /v1/requests/{id}/cancel` | 扩展接口，取消前述三类生成请求的在途序列，使用响应头 `X-Request-ID` |
| `POST /v1/responses` | Responses 生成、工具、多轮、后台任务 |
| `GET /v1/responses/{id}` | 查询任务，支持 SSE 事件续读 |
| `POST /v1/responses/{id}/cancel` | 取消 Responses 任务 |
| `DELETE /v1/responses/{id}` | 取消仍在进行的任务并删除对应记录 |

服务器配置了 `DEEPINFER_API_KEY` 时，受保护的路径接受 `Authorization: Bearer <key>` 或 `x-api-key: <key>`。未配置时避免对外暴露。单实例使用同一个访问密钥，所有持有密钥的调用方处于同一信任域。跨租户部署应隔离实例、响应状态及接入认证。跨主机访问请通过 TLS 网关。不要把密钥放进 URL。

请求正文采用 UTF-8 JSON，默认上限 16 MiB，包括 Base64 开销，分块上传同样受限。拒绝未知顶层参数。请求中的图像使用内联 PNG、JPEG 或 WebP，最多 16 张，单图最多 16,777,216 像素，所有图合计最多 50,331,648 像素。禁止网络地址、文件路径、动态图。Chat 内容示意如下，将占位内容替换为实际编码。

```json
[
  {"type":"text","text":"这张图里有什么？"},
  {"type":"image_url","image_url":{"url":"data:image/png;base64,<BASE64>"}}
]
```

## OpenAI 风格的生成选项

- `temperature` 范围为 0 至 2，`top_p` 大于 0 且不超过 1，`top_k` 可以设为 -1 或正整数。Chat 与 Completions 接受 `seed`。可复现性还取决于引擎批次不变性及推测解码配置。
- Chat 的 `max_tokens` 与 `max_completion_tokens` 二选一，默认 512。Completions 默认 16。达到上限返回 `finish_reason: length`。即使设置了结构化约束，也应先确认生成未被截断再消费内容。
- `stop` 接受单个字符串或 1 至 16 个字符串，单项最多 1,024 个字符。停止串不会出现在输出中。统计按解码器实际处理的 token 计算，可包含 EOS、停止串或思考 token。
- 每次最多生成 16 个候选。Completions 的 `prompt` 可以是字符串、字符串列表、单条或多条 token ID 序列。批大小乘 `n` 不超过 16。每个候选独立入队，`index = prompt_index * n + candidate_index`。统计中每条输入只计算一次。固定同一 seed 可能得到重复候选。仅文本提示支持 `echo: true`。
- 原生 `normal` 与预填充、解码分离（P/D）两种模式支持普通生成的输出分数。Chat 使用 `logprobs: true` 和 `top_logprobs: 0..20`，Completions 使用整数 `logprobs: 0..20`。评分不可同时启用工具、思考、停止串或输出约束。暂不支持非零 `presence_penalty` 或 `frequency_penalty`、`best_of`、`logit_bias` 和音频。
- Chat 默认关闭思考。传 `"thinking":{"type":"enabled"}` 或 `reasoning_effort` 可启用。支持 `minimal`、`low`、`medium`、`high`、`xhigh`、`max`，`none` 表示关闭。思考内容在响应中可见，避免直接写入业务日志。
- Chat 的 `response_format` 支持 `text`、`json_object`、`json_schema`，以及扩展的 `{"type":"regex","regex":"[A-Z]{2}-[0-9]{3}"}` 与 `{"type":"ebnf","ebnf":"root ::= \"ok\""}`。JSON Schema 使用 `{"type":"json_schema","json_schema":{"name":"example","schema":{"type":"object"}}}`。禁止外部引用。约束能否编译取决于 XGrammar 的支持范围。

### 回显并评分

在 `POST /v1/completions` 同时传入 `echo: true` 与整数 `logprobs: 0`，可取得输入和续写中实际出现的 token 的对数概率。只接受非空字符串或字符串列表，每条输入最多 32,768 个 token，输入与续写之和仍受上下文上限约束。此模式不返回备选 token，传入正数 `logprobs` 会返回 400。仅回显可省略 `logprobs`。暂不支持 `max_tokens: 0`，只需要输入分数时可请求生成 1 个 token。

```bash
curl -fsS "$BASE/v1/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $DEEPINFER_API_KEY" \
  -d '{"model":"DeepSeek-V4.1-Flash-1017","prompt":"杭州的西湖","echo":true,"logprobs":0,"max_tokens":1}'
```

单条输入时，取 `choices[0].logprobs.token_logprobs` 的前 `usage.prompt_tokens` 项即为输入分数。首个 token 无前文，分数为 `null`，计算均值时应跳过。每个位置的 `top_logprobs` 为 `{}`。`text_offset` 按 Unicode 码点从零计数，多个 token 合成一个字符时起始位置可能相同。流式返回中，每个候选先单独发送包含完整输入及其分数的一帧，后续帧只含续写增量。OpenAI Python SDK 3.71.0 默认模式可读取首项的 `null`，其可选严格校验模式会拒绝该值。

此类请求需计算完整输入，P/D 模式会跳过前缀复用，`normal` 模式要求 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=off`。批量或长文本评分会增加预填充开销和响应体积。

### 工具调用

仅支持函数工具。服务生成调用请求，由业务侧检查参数和权限后执行函数。自动模式从模型的 DSML 输出提取调用，`strict: true` 会在返回前校验参数。要求调用或指定函数时使用 JSON 语法约束单个调用。工具调用与非文本 `response_format` 不可同用。流式模式在参数完整后发出工具事件。

```python
import json
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key=os.environ["DEEPINFER_API_KEY"])
model = client.models.list().data[0].id
messages = [{"role": "user", "content": "查一下杭州仓的剩余库存。"}]
tools = [{
    "type": "function",
    "function": {
        "name": "inventory",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "enum": ["杭州"]}},
            "required": ["city"],
            "additionalProperties": False
        }
    }
}]
reply = client.chat.completions.create(model=model, messages=messages, tools=tools, tool_choice="required")
choice = reply.choices[0]
if choice.finish_reason != "tool_calls":
    raise RuntimeError(choice.finish_reason)
calls = [c.model_dump(exclude_none=True) for c in choice.message.tool_calls]
messages.append({"role": "assistant", "content": "", "tool_calls": calls})
for call in calls:
    fn = call["function"]
    if fn["name"] != "inventory" or json.loads(fn["arguments"]) != {"city": "杭州"}:
        raise ValueError("参数不在业务允许范围内")
    result = {"count": 27}  # 示例库存
    messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
print(client.chat.completions.create(model=model, messages=messages).choices[0].message.content)
```

## Responses 的任务和历史

`input` 接受字符串、消息数组、`function_call`、`function_call_output`。消息内容支持 `input_text`、`output_text` 以及 `input_image` 的 `image_url` 字符串。函数工具按 Responses 格式将 `name`、`parameters` 放在工具顶层。使用 `text.format` 约束文本，使用 `reasoning.effort` 控制思考。思考内容通过 reasoning 的 summary 事件透传，未额外生成摘要。当前不提供托管工具、文件服务、跨实例会话或 WebSocket。

```python
# 复用上方的 client 与 model
import time

first = client.responses.create(model=model, input="把项目代号记为蓝鲸。")
task = client.responses.create(
    model=model, previous_response_id=first.id,
    input="项目代号是什么？", background=True, max_output_tokens=128
)
while task.status in ("queued", "in_progress"):
    time.sleep(0.5)
    task = client.responses.retrieve(task.id)
print(task.status, task.output_text)
```

- 默认 `store=true`。使用 `previous_response_id` 会追加先前的输入和回答。上轮 `instructions` 不自动继承。历史占用上下文窗口，超限时显式报错。
- `store=false` 不保留可查询记录。该设置不控制底层引擎 KV 缓存。仅 `store=true` 支持后台执行和 `Idempotency-Key`。同一幂等键和相同请求在记录有效期内复用任务，参数不同返回 409。
- 普通请求断线时停止生成。后台任务在断线后继续。获取事件流使用 `GET /v1/responses/{id}?stream=true&starting_after=8`，仅返回序号大于 8 的事件。每个响应默认保留最近约 2 MiB 序列化事件，过早的游标返回 410。慢读者若落后于保留窗口，应重新查询最终结果。
- 默认使用单进程内存，重启不保留。需要持久化时可配置 `--responses-db`，跨主机可用[独立状态服务](online-response-hub.md)。同一存储共享一个信任域。默认上限 128 条，完成后保留 30 分钟，按 128 MiB 软预算淘汰已结束记录。支持显式 `seed`。只有持久化的后台任务能在实例消失后按租约接管和重算。事件不一致会返回 `replay_mismatch`，详见[接管规则](online-advanced.md)。

## Anthropic Messages

SDK 的 `base_url` 使用不含 `/v1` 的服务根地址。必须提供 `max_tokens`。支持 `system`、文本、Base64 图片、`tool_use`、`tool_result`、`stop_sequences`，以及 `auto`、`any`、`none`、`tool` 选择。原生思考签名和按 token 分配思考预算暂未实现。消息流按 `message_start`、内容块事件、`message_delta`、`message_stop` 顺序输出。

```python
from anthropic import Anthropic

anthropic = Anthropic(base_url="http://127.0.0.1:8000", api_key=os.environ["DEEPINFER_API_KEY"])
with anthropic.messages.stream(
    model=model, messages=[{"role":"user","content":"给出一句产品介绍。"}], max_tokens=128
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
```

## 故障判断和验证

- 400 检查参数、上下文长度和图片输入。401 检查密钥。404 检查模型或已过期的记录。413 检查编码后大小。429 表示容量不足。502/503/504 检查引擎日志、节点就绪状态及超时设置。
- Chat、Completions 和 Messages 在首个生成事件之前仍可返回 HTTP 错误。流开始后必须检查流内错误。Responses 要检查最终状态，不能仅凭初始 HTTP 200 判定成功。不要自动重试已经消费了一部分的输出。
- 在仓库根目录执行 `python -m pytest -q serving/tests/test_api.py serving/tests/test_api_gateway.py serving/tests/test_api_sdk.py`。未安装 SDK 时跳过 SDK 测试，已验证版本为 `openai==3.71.0` 和 `anthropic==2.21.0`。这些用例覆盖 ASGI 协议、SDK 严格校验、对话模板、增量解码、取消及并发。测试使用可控的 token 序列，不衡量真实模型质量或硬件性能。

