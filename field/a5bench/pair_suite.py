#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Local D-proxy benchmark. GSM8K only by default, optional separate synthetic long cases."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import http.client
import json
import math
import os
import re
import sys
import time
from pathlib import Path

if __package__:
    from . import real_bench as b
else:
    import real_bench as b

N = 98 * 1024
SHARED = 95 * 1024
CARDS = 16
CONTEXT = {"safe": 32768, "long": 139264, "article": 139264}
# The V4.1 token phrase from serving/bench950.py, never sent to the GSM8K endpoint.
UNIT = [
    24265,
    7155,
    16,
    1417,
    6331,
    1531,
    2446,
    270,
    1499,
    4688,
    14,
    6810,
    3701,
    14,
    305,
    11226,
    18867,
    603,
]


def headers() -> dict:
    key = os.environ.get("DEEPINFER_API_KEY", "")
    if any(not 33 <= ord(c) <= 126 for c in key):
        raise b.Failure("invalid_api_key")
    return {"Authorization": "Bearer " + key} if key else {}


def get(port: int, path: str) -> tuple[bytes, str]:
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        client.request("GET", path, headers=headers())
        with client.getresponse() as res:
            if res.status != 200:
                raise b.Failure(f"{path}_http_{res.status}")
            raw = res.read((4 << 20) + 1)
            if len(raw) > 4 << 20:
                raise b.Failure("metadata_too_large")
            return raw, res.getheader("X-DeepInfer-Deployment", "")
    finally:
        client.close()


def inspect_proxy(port: int, model: str) -> dict:
    data, identity = get(port, "/ready")
    if json.loads(data).get("status") != "ready" or not re.fullmatch(
        "[0-9a-f]{64}", identity
    ):
        raise b.Failure("not_ready_or_missing_pair_deployment")
    if model not in [
        item["id"] for item in json.loads(get(port, "/v1/models")[0])["data"]
    ]:
        raise b.Failure("wrong_model")
    counts = {"prefill": {}, "decode": {}}
    for line in get(port, "/metrics")[0].decode().splitlines():
        if not line.startswith("deepinfer_rank{"):
            continue
        head, number = line.split("}", 1)
        labels = dict(re.findall(r'(\w+)="([^"]*)"', head))
        role = labels.get("role")
        if role == "normal":
            raise b.Failure("normal_service_is_not_paired")
        if role in counts and labels.get("field") == "inflight":
            rank = int(labels["rank"])
            if rank in counts[role]:
                raise b.Failure("duplicate_rank")
            n = float(number.split()[0])
            if not n.is_integer() or n < 0:
                raise b.Failure("bad_rank_load")
            counts[role][rank] = int(n)
    if any(set(ranks) != set(range(8)) for ranks in counts.values()):
        raise b.Failure("expected_prefill_8_decode_8")
    return {
        "deployment_id": identity,
        "inflight": {k: [x[i] for i in range(8)] for k, x in counts.items()},
    }


def setup(a: argparse.Namespace) -> dict:
    cfg = json.loads(a.config.read_bytes()) if a.config else {}
    if (
        cfg.get("fixture", False) is not False
        or cfg.get("dp", 8) != 8
        or a.model.endswith("-fixture")
    ):
        raise b.Failure("requires_native_8_plus_8")
    profile = cfg.get("profile", a.profile or "safe")
    port = cfg.get("api_port", a.port or 8000)
    if (
        profile not in CONTEXT
        or (a.profile and a.profile != profile)
        or (a.port is not None and a.port != port)
    ):
        raise b.Failure("profile_or_port_conflict")
    if (
        type(port) is not int
        or not 1 <= port <= 65535
        or not re.fullmatch(r"[a-zA-Z0-9._/-]{1,180}", a.model)
    ):
        raise b.Failure("invalid_port_or_model_alias")
    if a.include_98k and CONTEXT[profile] < N + a.long_tokens:
        raise b.Failure("need_long_or_article_profile_for_98k")
    if max(a.speed_tokens, a.accuracy_tokens) >= CONTEXT[profile]:
        raise b.Failure("output_limit_exceeds_context")
    transport = cfg.get("transport", "unspecified")
    if transport not in ("tcp", "hccl", "gloo", "unspecified"):
        raise b.Failure("unknown_transport")
    a.port = port
    # Never persist control-plane credentials, host paths or private node addresses.
    return {
        "source": "config" if a.config else "cli",
        "profile": profile,
        "expected_context": CONTEXT[profile],
        "transport": transport,
        "model": a.model,
        "proxy_port": port,
        "devices": CARDS,
        "flags": {
            key: cfg[key]
            for key in ("decode_zos", "host_engram", "zero_bounce", "hash_weights")
            if type(cfg.get(key)) is bool
        },
    }


def condition(a: argparse.Namespace, mode: str) -> argparse.Namespace:
    return argparse.Namespace(
        dataset="gsm8k",
        file=a.file,
        model=a.model,
        port=a.port,
        mode=mode,
        limit=getattr(a, mode + "_limit"),
        max_tokens=getattr(a, mode + "_tokens"),
        warmup=a.warmup,
        concurrency=a.concurrency if mode == "speed" else a.accuracy_concurrency,
        seed=a.seed,
        shuffle=a.shuffle,
        devices=CARDS,
        token_based=True,
        timeout=a.timeout,
    )


def synthetic_body(a: argparse.Namespace, shared: int, index: int) -> bytes:
    # Distinct first suffix token across all warmups and timed requests. Prefix markers
    # scope each seeded experiment. Repeating a seed does not clear the server cache.
    def segment(count: int, marker: int, shift: int) -> bytes:
        if not count:
            return b""
        salt = bytes.fromhex(b.sha(f"pair:{a.seed}:{shared}:{marker}".encode()))[:8]
        lead = [marker] + [5000 + k for k in salt]
        run = UNIT[shift:] + UNIT[:shift]
        copies, tail = divmod(count - len(lead), len(run))
        prefix = b"".join(str(k).encode() + b"," for k in lead)
        repeat = b"".join(str(k).encode() + b"," for k in run)
        return (
            prefix
            + repeat * copies
            + b"".join(str(k).encode() + b"," for k in run[:tail])
        )

    meta = json.dumps(
        {
            "model": a.model,
            "max_tokens": a.long_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        separators=(",", ":"),
    ).encode()
    ids = segment(shared, 4001, 0) + segment(
        N - shared, 6000 + index, index % len(UNIT)
    )
    return meta[:-1] + b',"prompt":[' + ids[:-1] + b"]}"


def completion_frames(response, deadline: float):
    """Feed completion text into the exact usage, finish and TTFT checks used by chat."""
    for payload in b.sse(response, deadline):
        if payload != b"[DONE]":
            obj = json.loads(payload)
            for choice in obj["choices"]:
                if "delta" in choice:
                    raise b.Failure("unexpected_chat_frame")
                choice["delta"] = {"content": choice.pop("text")}
            payload = json.dumps(obj, separators=(",", ":")).encode()
        yield b"data: " + payload + b"\n"
        yield b"\n"


class Frames:
    def __init__(self, response, deadline: float):
        self.events = completion_frames(response, deadline)

    def readline(self, _size: int) -> bytes:
        return next(self.events, b"")


def long_case(a: argparse.Namespace, shared: int) -> dict:
    request_args = argparse.Namespace(
        max_tokens=a.long_tokens,
        model=a.model,
        mode="speed",
        timeout=a.timeout,
        devices=CARDS,
        token_based=True,
    )
    n = a.long_warmup + a.long_requests
    # Only hold bounded metadata. Preparing every large body before the wall timer avoids
    # contaminating server throughput with Python token formatting.
    bodies = [synthetic_body(a, shared, i) for i in range(n)]

    def request(i: int) -> dict:
        row = {"ok": False, "index": i, "request_sha256": b.sha(bodies[i])}
        client = http.client.HTTPConnection("127.0.0.1", a.port, timeout=a.timeout)
        start = time.perf_counter()
        try:
            client.request(
                "POST",
                "/v1/completions",
                body=bodies[i],
                headers={
                    **headers(),
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                },
            )
            with client.getresponse() as res:
                if res.status != 200:
                    raise b.Failure("http_" + str(res.status))
                if res.headers.get_content_type() != "text/event-stream":
                    raise b.Failure("wrong_content_type")
                usage, _ = b.parse(Frames(res, start + a.timeout), request_args, start)
                if usage["prompt_tokens"] != N:
                    raise b.Failure("unexpected_prompt_length")
                row.update(ok=True, **usage)
        except b.Failure as err:
            row["error"] = str(err)
        except (OSError, http.client.HTTPException):
            row["error"] = "transport"
        except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
            row["error"] = "malformed_stream"
        finally:
            client.close()
            row["duration_ms"] = (time.perf_counter() - start) * 1000
        return row

    report = {
        "ok": False,
        "warmup": [],
        "requests": [],
        "summary": {},
        "settings": {
            "dataset": "synthetic_98k",
            "endpoint": "/v1/completions",
            "input_tokens": N,
            "shared_tokens": shared,
            "shared_fraction": shared / N,
            "max_tokens": a.long_tokens,
            "concurrency": a.long_concurrency,
            "measured_rows": a.long_requests,
            "warmup": a.long_warmup,
            "seed": a.seed,
            "temperature": 0,
            "devices": CARDS,
            "model": a.model,
        },
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.long_concurrency) as pool:
        report["warmup"] = list(pool.map(request, range(a.long_warmup)))
        if not all(x["ok"] for x in report["warmup"]):
            report["warmup_failed"] = True
            return report
        start = time.perf_counter()
        report["requests"] = list(pool.map(request, range(a.long_warmup, n)))
        wall = time.perf_counter() - start
    report["summary"] = b.summarize(report["requests"], wall, request_args)
    measured = [
        x["cached_tokens"]
        for x in report["requests"]
        if x["ok"] and x["cached_tokens"] is not None
    ]
    report["summary"]["cache_matched_requests"] = (
        sum(hit == shared for hit in measured) if measured else None
    )
    report["summary"]["cache_all_at_target"] = (
        len(measured) == a.long_requests and all(hit == shared for hit in measured)
        if measured
        else None
    )
    report["ok"] = all(x["ok"] for x in report["requests"])
    return report


def markdown(r: dict) -> str:
    def fmt(v):
        return "—" if v is None else f"{v:,.2f}"

    def pc(v):
        return "未知" if v is None else f"{100 * v:.3f}%"

    cfg = r["deployment"]
    lines = [
        "# 双机 1P1D 测试报告",
        "",
        f"UTC {r['utc']}，模型 {cfg['model']}，P 端 8 卡，D 端 8 卡。",
        f"配置声明为 {cfg['profile']}，KV 传输为 {cfg['transport']}。按 D 端代理的两组 rank 和部署标识检查拓扑，不能验证物理布线或传输协议。",
        f"本轮状态为{'全部请求成功' if r['ok'] else '未全部完成，请排查失败项'}。空白项表示无数据。",
        "",
        "| 负载 | 实际输入 P50 | 实际输出 P50 / 上限 | 成功 / 总数 | 并发上限 | 实测缓存命中 | TTFT P50 ms | TTFT P90 ms | 输入 TPS | 输出 TPS | E2E 总 TPS | 单卡总 TPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    details = []
    for case in r["cases"]:
        name = case["name"]
        opt = case["settings"]
        s = case["summary"]
        if not s:
            details.append(f"- {name} 暖机失败，未开始计时。")
            continue
        values = [
            name,
            fmt(s["prompt_tokens_p50"]),
            f"{fmt(s['completion_tokens_p50'])} / {opt['max_tokens']}",
            f"{s['succeeded']} / {s['requests']}",
            str(opt["concurrency"]),
            pc(s["cache_hit_fraction"]),
            *[
                fmt(s[k])
                for k in (
                    "ttft_p50_ms",
                    "ttft_p90_ms",
                    "input_tps",
                    "output_tps",
                    "total_tps",
                    "total_tps_per_device",
                )
            ],
        ]
        lines.append("| " + " | ".join(values) + " |")
        details.append(
            f"- {name} 单独暖机 {len(case['warmup'])} 次，计时 {s['seconds']:.3f} 秒。首字样本 {s['ttft_samples']}，截断 {s['truncated']}，失败 {s['failed']}。单卡输入 {fmt(s['input_tps_per_device'])} TPS，单卡输出 {fmt(s['output_tps_per_device'])} TPS。"
        )
        if "accuracy" in s:
            details.append(
                f"- {name} 严格匹配 {s['correct']} / {s['requests']}，准确率 {pc(s['accuracy'])}，可提取率 {pc(s['extraction_rate'])}。"
            )
        details.append(
            f"- {name} 实际生成至少 2 个 token 的请求有 {s['multi_token_requests']} 条。"
        )
        if "cache_matched_requests" in s:
            hits = s["cache_matched_requests"]
            target = opt["shared_tokens"]
            matched = "未知" if hits is None else f"{hits} / {s['requests']}"
            details.append(
                f"- {name} 实测命中恰为 {target:,} token 的请求数为 {matched}。"
            )
            if not s["cache_all_at_target"]:
                details.append(
                    "- 部分请求的缓存计数缺失或偏离目标。请按实测命中率比较，检查暖机覆盖和缓存容量。"
                )
    if r.get("error"):
        details.append(f"- 流程停止，错误类别 {r['error']}。")
    lines += [
        "",
        "## 条件与统计",
        *details,
        "",
        "GSM8K main test 使用固定文件，温度 0，关闭思考。速度只记录耗时，精度按最后一行严格匹配打分，截断、无法提取及失败题目均不得分。各组按顺序测试，不会清空缓存，可能有跨组命中。每轮测试前先核对缓存状态。",
        "TTFT 从发出请求到收到首段非空正文，包含网络与排队时间。实际长度与命中均来自成功响应的 usage。命中率按输入 token 加权，任一成功请求缺少缓存字段则记为未知。E2E 总 TPS 为成功输入与输出 token 总数除以本组计时墙钟秒数。单卡按全组 16 张卡归一化。",
        "如有 98K 行，代表另行构造的 token ID 序列，标签为预设共享比例。该数据不属于 GSM8K，不能把预设比例当成实际命中率，也不能将全链路结果与纯预填充单卡数据直接比较。",
        "所有条件、每条请求的统计和部署核验结果见同目录 report.json。",
    ]
    return "\n".join(lines) + "\n"


def save(root: Path, r: dict) -> None:
    for name, text in [
        (
            "report.json",
            json.dumps(r, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        ),
        ("report.md", markdown(r)),
    ]:
        part = root / (name + ".partial")
        part.write_text(text, encoding="utf-8")
        part.replace(root / name)


def execute(a: argparse.Namespace) -> int:
    cfg = setup(a)
    stages = [mode for mode in ("speed", "accuracy") if a.mode in ("both", mode)]
    for mode in stages:
        b.load_samples(condition(a, mode))
    if a.include_98k:
        stages += ["zero", "shared"]
    a.output_dir.mkdir(parents=False, exist_ok=False)
    r = {
        "format": "di-pair-suite-v1",
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "deployment": cfg,
        "ok": False,
        "cases": [],
        "planned": stages,
    }
    try:
        r["begin"] = inspect_proxy(a.port, a.model)
        for stage in stages:
            print(f"Running {stage}", flush=True)
            if stage in ("speed", "accuracy"):
                case = b.run(condition(a, stage))
                name = "GSM8K 速度" if stage == "speed" else "GSM8K 精度"
            else:
                case = long_case(a, 0 if stage == "zero" else SHARED)
                name = (
                    "合成 98K 零共享"
                    if stage == "zero"
                    else f"合成 98K 共享 {100 * SHARED / N:.3f}%"
                )
            if case["summary"]:
                case["summary"]["multi_token_requests"] = sum(
                    x["ok"] and x["completion_tokens"] >= 2 for x in case["requests"]
                )
            r["cases"].append({"name": name, **case})
            save(a.output_dir, r)
            after = inspect_proxy(a.port, a.model)
            r["cases"][-1]["after"] = after
            if after["deployment_id"] != r["begin"]["deployment_id"]:
                raise b.Failure("peer_restarted")
            if not case["ok"]:
                raise b.Failure("requests_failed")
        r["ok"] = True
    except b.Failure as err:
        r["error"] = str(err)
    except (
        OSError,
        http.client.HTTPException,
        KeyError,
        AttributeError,
        TypeError,
        ValueError,
    ):
        r["error"] = "proxy_or_file_error"
    save(a.output_dir, r)
    if not r["ok"]:
        print(r.get("error"), file=sys.stderr)
    return 0 if r["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--file", type=Path, required=True, help="Pinned GSM8K test.jsonl")
    p.add_argument("--output-dir", type=Path, required=True, help="A new directory")
    p.add_argument(
        "--config", type=Path, help="Read safe fields only from the local pair JSON"
    )
    p.add_argument("--profile", choices=list(CONTEXT))
    p.add_argument("--port", type=int)
    p.add_argument("--model", default=b.MODEL)
    p.add_argument("--mode", choices=("speed", "accuracy", "both"), default="both")
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--include-98k", action="store_true")
    p.add_argument("--timeout", type=float, default=600)
    for k, v in [
        ("speed-limit", 256),
        ("accuracy-limit", 0),
        ("speed-tokens", 32),
        ("accuracy-tokens", 1024),
        ("concurrency", 16),
        ("accuracy-concurrency", 8),
        ("warmup", 4),
        ("seed", 42),
        ("long-requests", 32),
        ("long-warmup", 16),
        ("long-tokens", 4),
        ("long-concurrency", 4),
    ]:
        p.add_argument("--" + k, type=int, default=v)
    a = p.parse_args(argv)
    if not (
        min(a.speed_limit, a.accuracy_limit) >= 0
        and 1 <= a.long_requests <= 512
        and 1 <= a.long_concurrency <= a.long_requests
        and 0 <= a.warmup <= 512
        and 8 <= a.long_warmup <= 64
        and 1 <= a.concurrency <= 512
        and 1 <= a.accuracy_concurrency <= 512
        and min(a.speed_tokens, a.accuracy_tokens, a.long_tokens) >= 1
        and 0 < a.timeout < math.inf
    ):
        p.error("Invalid benchmark bounds")
    try:
        return execute(a)
    except b.Failure as err:
        print(str(err), file=sys.stderr)
    except (OSError, TypeError, ValueError, AttributeError):
        print("Invalid config, input or report path", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
