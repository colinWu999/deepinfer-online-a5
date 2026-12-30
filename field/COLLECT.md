# 双机 1P1D 离线证据收集

`collect-pair.py` 仅用 Python 3 标准库读取显式指定的本机文件。按 [PAIR.md](PAIR.md) 设置两机的 `NODE`、`STATE` 和 `pairctl`。同一轮使用相同的新编号。别上传原始日志、内部配置、请求、权重或整个状态目录。只带回最终生成的 `evidence.json`。

## 1. 两端各自留取本轮证据

完成单对链路检查后，在两端分别执行下面命令，替代本轮原定的八对 `link`。两边都要启动。原始日志留在各自机器。记录启动前字节偏移可以排除历次启动记录。

```bash
set -o pipefail
umask 077
RUN="$STATE/diag-hccl01"
mkdir -m 700 "$RUN"
pairctl link "$NODE" --pairs 8 2>&1 | tee "$RUN/link.log"
LOG="$STATE/logs/server.log"
if test -f "$LOG"; then stat -c %s "$LOG"; else echo 0; fi > "$RUN/log-start"
```

确认两侧链路成功，再按操作卡启动 P、D。本版 `di-ctl.py pair up` 自动向两端容器传入 `DEEPINFER_SERVE_TIMING=1` 用于采集 Host Engram 查表计数。若自行启动，请传入相同环境变量。计时可能影响性能。D 端在同一次服务运行中执行以下命令。

```bash
pairctl accept --report accept-hccl01.json
pairctl status --report before-hccl01.json
# 此处按 pair_suite 操作卡执行压测，结束后等请求排空
pairctl status --report after-hccl01.json
```

两端各自执行以下脱敏步骤。如本轮发生日志轮转，请改用单独保留的本轮日志并省略偏移，或省略全部日志参数。缺失的链路输出也可省略 `--link`。

```bash
python3 collect-pair.py node --role "$NODE" --link "$RUN/link.log" \
  --log "$LOG" --log-offset "$(cat "$RUN/log-start")" --out "$RUN/$NODE.json"
```

## 2. 仅在 D 端合并

将 P 端生成的 `p.json` 经现场批准的方式放到 D 端的 `$RUN/p.json`，设置 `SUITE` 为本轮 `pair_suite.py` 输出的 `report.json` 路径。输入项均可按已有材料选择，至少指定一项。缺失项不会补零。输出文件必须是新文件。

```bash
python3 collect-pair.py report --p "$RUN/p.json" --d "$RUN/d.json" \
  --accept "$STATE/accept-hccl01.json" --status "$STATE/before-hccl01.json" \
  --after "$STATE/after-hccl01.json" --suite "$SUITE" --out "$RUN/evidence.json"
```

**退出码 0 仅表示已收集。** 工具不会给整机签发通过结论。退出码 2 表示输入、结构、文件权限或输出路径有问题。原始 JSON 每份最多 128 MiB。输出仅包含预定义枚举、布尔值、数值和空值，无原文、IP、路径、实例 ID、摘要或错误文本。

| 证据 | 解释 |
|---|---|
| `matching_hccl_link_8` | 两端合成链路结果一致、8 对均为 HCCL 直传、无载荷回退。合成链路无部署 ID，需人工确认来自同轮。 |
| `observations.accept_hccl_direct_all_ranks` | 真实 native 验收中 D 端各 rank 直传增量为正且等于 fabric 增量，P/D 双侧累计无 TCP 载荷、Host 暂存、回退或失败。另看 `all_extend_cached_256`。 |
| `host_engram_contract_both` 与 `host_engram_ranks_with_cumulative_work` | 前者表示配置，后者是每端实际出现正数的批、层、行计数的 rank 数。节点启动记录按每 rank 线程数 1 至 8 分桶，不能由日志行数推出唯一 rank 数。 |
| `accept_decode_zos_steps_all_ranks` 与 `decode_ranks_with_cumulative_overlap` | 前者要求仅 D 开启 ZOS 且各 rank 验收步数增加，后者独立显示累计发生过重叠的 rank 数。 |
| `status_to_after` | 两次状态属于同一部署才计算各 rank 差值。看 `engram_rows`、`zos_steps`、`zos_overlap_steps`、`transfer_direct_bytes` 及失败计数。缺失或倒退时为 `null`。避免并行业务污染窗口。 |
| `suite` | 只保留测试条件和聚合指标。先核对 `matches_accepted_deployment`、`all_stages_recorded`、`reported_ok` 及两份状态的 `matches_accept`。单卡吞吐按 P+D 共 16 卡。 |

`false` 或缺失时需要检查原始材料。尤其是未启用计时、计数尚未上报或图执行缺乏计时时，不能凭启动日志认定查表或异步重叠已生效。
