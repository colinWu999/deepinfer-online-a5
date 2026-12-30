# 跨主机共享 Responses

当多个 Proxy 运行在不同主机上时，可让一个独立 Hub 独占本地 SQLite WAL。客户端向任意 Proxy 创建、查询、续读或取消同一条 `/v1/responses` 请求。后台任务所在的 Proxy 退出后，其他就绪的 Proxy 可以接管。P、D 引擎和公共 API 均不提供 Hub 的内部接口。

仅需单机持久化时可直接选用 `--responses-db /绝对路径/文件`。跨机使用 `--responses-url`，两项互斥。两个选项都省略时，Responses 保存在当前网关进程的内存中。

## 部署

1. 在 Hub 和每台 Proxy 上用密钥管理器注入同一份 `DEEPINFER_RESPONSES_SECRET`。建议使用 32 个随机字节的十六进制表示。程序要求至少 32 个可打印 ASCII 字符，首尾无空白，且与对外 API 密钥、P/D 密钥不同。不要把它写入 URL、启动参数或公开的配置文件。P、D 引擎无需此密钥。
2. 在 Hub 机器上用服务账户创建私有目录。以下示例假设 `responses.internal` 解析到 `10.10.0.30`，证书包含该 DNS 名，站点已配置证书链和私钥。只允许 Proxy 的内网地址访问端口 8300。

```bash
umask 077
mkdir -p "$HOME/di-responses"
python -m serving.response_hub \
  --db "$HOME/di-responses/jobs.db" --host 10.10.0.30 --port 8300 \
  --ssl-certfile /etc/di/hub-chain.pem --ssl-keyfile /etc/di/hub.key
```

3. 在每台 Proxy 上配置站点根证书。使用已受信任的证书时可省略该变量。先检查进程存活，再启动网关。未认证的 `/health` 只返回进程状态，网关启动时还会认证、打开数据库并校验部署身份。

```bash
export DEEPINFER_RESPONSES_CA=/etc/di/site-ca.pem
curl --fail --cacert "$DEEPINFER_RESPONSES_CA" https://responses.internal:8300/health
```

给已有的网关启动命令加上 `--responses-url https://responses.internal:8300`。使用[双机启动器](online-950dt.md)时，在生成配置时设置该选项。例如在创建新部署时运行以下命令，随后按双机指南分发同一份受保护的配置并启动各角色。

```bash
python -m serving.pair init --p-ip 10.10.0.11 --d-ip 10.10.0.12 \
  --responses-url https://responses.internal:8300
```

Hub 默认监听 `127.0.0.1:8300`。明文 HTTP 只宜用于本机或另有加密保护的通道。客户端不跟随重定向，不使用环境中的 HTTP 代理，不关闭 TLS 校验。地址仅接受 HTTP(S) 源地址，不能包含凭据、路径、查询参数或片段。

## 运行与恢复

- **身份**。首次通过认证的网关将模型名、部署指纹以及容量、保留时间、事件窗口、租约等策略绑定到数据库。可用 Hub 参数 `--deployment` 在首次连接前指定完整的 `模型名/Config.fingerprint()`。后续不匹配会返回 409。更换模型或存储策略时使用新的数据库。同一密钥覆盖整个部署，不能隔离不互信的租户。
- **幂等与续读**。在保留期内，跨网关提交相同的 `Idempotency-Key` 和相同请求可取回原 ID。复用键并改变参数会返回 409。记录最后收到的 `sequence_number`，断线后可向另一台网关请求 `GET /v1/responses/{id}?stream=true&starting_after=N`。事件窗口已淘汰该位置时，改为读取响应快照。详见 [API 参考](online-api.md)。
- **接管**。Hub 使用自己的时钟判断租约，默认 8 秒。租约过期后，就绪网关可用原始输入和种子重新执行后台任务。提交必须同时匹配有效租约、执行者和事件序号。接管者先校验已提交事件的摘要，再追加新事件。重放结果不同会以 `replay_mismatch` 结束。前台任务中断或后台任务累计三次执行仍失去租约，会以 `interrupted` 结束。接管会消耗新的推理算力，不保证推理只执行一次。
- **故障**。Hub 是单点。网关连接及连接池等待超时各为 2 秒，读写超时各为 5 秒。写入超时时事务可能已提交，客户端不会自动重试写操作。Hub 不可达时持久化操作会返回 503 或流内错误，网关不会改写本地副本。恢复同一份数据库后，已有网关会在后续调用中重新校验身份。用幂等键核对不确定的提交。
- **空间和隐私**。默认保留 128 条响应，结束后最长 30 分钟，按 128 MiB 的数据预算淘汰已结束任务，单条事件窗口约 2 MiB。每次内部请求含历史、快照等最多 64 MiB。预算不限制 SQLite 文件、WAL 和备份的实际占用。数据库包含明文输入和输出，使用本地私有磁盘、限制目录权限并保护备份。禁止将同一 WAL 文件放在 NFS 上供多机打开。`store=false` 的新请求不会写入 Hub，引用已存储的上一轮时仍会读取其历史。

## 验证

```bash
python -m pytest -q -rs serving/tests/test_response_hub.py
```

测试在本机启动独立 HTTP 进程，覆盖鉴权、策略冲突、并发幂等、取消、强制终止生成网关后的接管、事件顺序、Hub 重启重连及站点 CA 校验。TLS 用例需要 OpenSSL 命令行。推理由测试桩提供。上线前还需在目标网络上测量每次持久化增加的往返时间和磁盘写入延迟，并演练实际模型重放。
