# SPDX-License-Identifier: Apache-2.0
"""One service process owns one local EP group, or routes between two groups."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

MODEL = "DeepSeek-V4.1-Flash-1017"


def validate_responses_url(value: str) -> None:
    if not value.startswith(("http://", "https://")) or any(c.isspace() or not c.isprintable() or c in "\\?#" for c in value):
        raise ValueError("Expected a lowercase HTTP(S) scheme and a plain host")
    url = urlsplit(value)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
        or url.path.strip("/")
        or url.port == 0
    ):
        raise ValueError("Expected a Responses hub HTTP(S) origin without credentials or paths")


def visible_devices(cfg: Config, rank: int | None = None) -> list[str]:
    # The preflight must inspect the exact physical cards that will later form
    # this EP group. Both masks are set before importing torch or deepinfer.
    name = "ASCEND_RT_VISIBLE_DEVICES" if cfg.accelerator == "ascend" else "CUDA_VISIBLE_DEVICES"
    mask = os.getenv(name) or os.getenv("CUDA_VISIBLE_DEVICES")
    offset = int(os.getenv("DEVICE_OFFSET", "0"))
    count = cfg.dp * cfg.cp
    devices = [x.strip() for x in mask.split(",")] if mask else [str(i + offset) for i in range(count)]
    if len(devices) < count or not all(d.isdecimal() for d in devices) or len(set(map(int, devices))) != len(devices):
        raise ValueError(f"Need {count} distinct numeric device IDs for DP{cfg.dp}/CP{cfg.cp}")
    if rank is not None:
        if not 0 <= rank < cfg.dp:
            raise ValueError("Rank outside DP group")
        devices = devices[rank * cfg.cp : (rank + 1) * cfg.cp]
    return [str(int(i)) for i in devices[:count]]


def select_devices(cfg: Config, rank: int | None = None) -> list[str]:
    devices = visible_devices(cfg, rank)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    if cfg.accelerator == "ascend":
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(devices)
    return devices


@dataclass(frozen=True)
class Config:
    role: str = "normal"
    prefill_only: bool = False
    hash_weights: bool = False
    backend: str = "native"
    host: str = "127.0.0.1"
    port: int = 8000
    model: str = MODEL
    model_dir: str = ""
    revision: str = MODEL
    accelerator: str = "ascend"
    dp: int = 8
    ep: int = 8
    cp: int = 1
    max_model_len: int = 32768
    max_num_seqs: int = 16
    batch_tokens: int = 32768
    memory_fraction: float = 0.80
    max_pending: int = 128
    queue_bytes_mb: int = 512
    timeout: float = 300
    startup_timeout: float = 3600
    stream_buffer: int = 256
    kv_bind: str = "127.0.0.1"
    kv_host: str = "127.0.0.1"
    kv_port: int = 19700
    kv_transport: str = "tcp"
    kv_zero_bounce: bool = False
    kv_shared_dir: str = ""
    kv_shared_mb: int = 4096
    responses_db: str = ""
    responses_url: str = ""
    kv_fabric_port: int = 19800
    tokenizer_cache_mb: int = 64
    kv_device_mb: int = 0
    kv_host_mb: int = 2048
    kv_stage_mb: int = 2048
    kv_timeout: float = 30
    checkpoint_tokens: int = 32768
    prefill_url: str = "http://127.0.0.1:8100"
    decode_url: str = "http://127.0.0.1:8200"
    drain_timeout: float = 30
    log_level: str = "info"
    fixture_delay: float = 0.002

    @property
    def split_engine(self) -> bool:
        return self.role in ("prefill", "decode")

    @property
    def standalone(self) -> bool:
        return self.role == "prefill" and self.prefill_only

    @property
    def private(self) -> bool:
        return self.split_engine and not self.standalone

    @property
    def routed(self) -> bool:
        return self.role == "proxy" or self.standalone

    @property
    def public_key(self) -> str | None:
        return os.environ.get("DEEPINFER_API_KEY") or None

    @property
    def secret(self) -> str:
        return os.environ.get("DEEPINFER_PD_SECRET", "")

    def fingerprint(self) -> str:
        # Bind control and cache traffic to deployment, tokenizer and model layout.
        h = hashlib.sha256(f"pd3/{self.backend}/{self.revision}/{self.dp}/{self.ep}/{self.max_model_len}".encode())
        if self.backend == "native":
            for name in ("config.json", "tokenizer.json"):
                h.update((Path(self.model_dir) / name).read_bytes())
        return h.hexdigest()

    def validate(self) -> Config:
        if self.role not in ("proxy", "normal", "prefill", "decode") or self.backend not in ("native", "fixture"):
            raise ValueError("Unknown role or backend")
        if not self.model or not self.revision or self.dp < 1 or self.ep < 1 or self.cp < 1 or self.dp * self.cp % self.ep:
            raise ValueError("Require model, revision and positive parallel sizes with (dp * cp) % ep == 0")
        if self.role != "normal" and self.cp != 1:
            raise ValueError("Split inference requires CP=1")
        if self.prefill_only and not self.routed:
            raise ValueError("--prefill-only requires --role proxy or --role prefill")
        if self.standalone and (self.kv_zero_bounce or self.kv_transport != "tcp"):
            raise ValueError("Standalone prefill has no KV transport. Omit fabric and direct transfer settings")
        if self.cp > 1 and self.batch_tokens < self.cp * 2:
            raise ValueError("Prefill batch budget is below CP alignment")
        if self.accelerator not in ("ascend", "nvidia"):
            raise ValueError("Expected --accelerator ascend or nvidia")
        if (
            self.role != "normal"
            and not self.standalone
            and (
                len(self.secret.encode()) < 16
                or not self.secret.isascii()
                or not self.secret.isprintable()
                or self.secret.strip() != self.secret
            )
        ):
            raise ValueError("Set DEEPINFER_PD_SECRET to at least 16 printable ASCII characters on all three roles")
        if self.host not in ("127.0.0.1", "localhost", "::1") and not self.private and not self.public_key:
            raise ValueError("Set DEEPINFER_API_KEY before binding a public interface")
        if self.public_key and (
            not self.public_key.isascii() or not self.public_key.isprintable() or self.public_key.strip() != self.public_key
        ):
            raise ValueError("DEEPINFER_API_KEY must be printable ASCII without surrounding whitespace")
        if self.public_key and self.public_key == self.secret:
            raise ValueError("Public and private credentials must be different")
        if not (0 < self.port <= 65535 and 0 < self.kv_port <= 65536 - self.dp):
            raise ValueError("Invalid port or rank port range")
        if self.kv_transport not in ("tcp", "gloo", "hccl"):
            raise ValueError("Unsupported KV transport, choose tcp, gloo or hccl")
        if self.kv_transport != "tcp" and (
            not 0 < self.kv_fabric_port <= 65536 - self.dp or abs(self.kv_port - self.kv_fabric_port) < self.dp
        ):
            raise ValueError("KV and fabric ports must form separate valid rank ranges")
        if self.private and (
            self.kv_port <= self.port < self.kv_port + self.dp
            or (self.kv_transport != "tcp" and self.kv_fabric_port <= self.port < self.kv_fabric_port + self.dp)
        ):
            raise ValueError("HTTP and KV ports overlap")
        if self.kv_transport == "hccl" and (self.backend != "native" or self.accelerator != "ascend"):
            raise ValueError("HCCL requires native Ascend")
        if self.kv_zero_bounce and (self.kv_transport != "hccl" or self.role == "normal"):
            raise ValueError("Device-direct service requires native split inference and --kv-transport hccl")
        if self.kv_zero_bounce and self.private and self.kv_device_mb < 1:
            raise ValueError("Enable --kv-device-mb for the device-direct path")
        if self.kv_shared_dir and (not self.split_engine or self.kv_shared_mb < 1 or not Path(self.kv_shared_dir).is_dir()):
            raise ValueError("Use an existing local --kv-shared-dir and a positive --kv-shared-mb on a P or D engine")
        if self.responses_db and (self.private or not Path(self.responses_db).is_absolute() or not Path(self.responses_db).parent.is_dir()):
            raise ValueError("--responses-db requires an absolute local database path on an API role")
        if self.responses_url:
            validate_responses_url(self.responses_url)
            if self.private or self.responses_db:
                raise ValueError("--responses-url is for gateways and cannot be combined with --responses-db")
            token = os.getenv("DEEPINFER_RESPONSES_SECRET", "")
            if (
                len(token) < 32
                or not token.isascii()
                or not token.isprintable()
                or token.strip() != token
                or token in (self.secret, self.public_key)
            ):
                raise ValueError("Use an independent DEEPINFER_RESPONSES_SECRET of at least 32 printable ASCII characters")
        if self.tokenizer_cache_mb < 0:
            raise ValueError("Tokenizer cache must be nonnegative")
        if not 0 < self.memory_fraction <= 1 or not 0 <= self.fixture_delay < 60:
            raise ValueError("Invalid memory fraction or test delay")
        for key in (
            "timeout",
            "startup_timeout",
            "kv_timeout",
            "max_pending",
            "stream_buffer",
            "queue_bytes_mb",
            "max_num_seqs",
            "batch_tokens",
            "max_model_len",
            "kv_stage_mb",
            "drain_timeout",
            "checkpoint_tokens",
        ):
            if not 0 < getattr(self, key) < float("inf"):
                raise ValueError(f"{key} must be positive and finite")
        if min(self.kv_device_mb, self.kv_host_mb) < 0 or self.checkpoint_tokens % 128:
            raise ValueError("Invalid KV cache size or checkpoint interval")
        for url in (self.prefill_url, self.decode_url):
            p = urlsplit(url)
            if p.scheme not in ("http", "https") or not p.hostname or p.username or p.path.strip("/") or p.query or p.fragment:
                raise ValueError("PD URLs must be HTTP(S) origins")
        if self.backend == "native":
            if self.batch_tokens < 128:
                raise ValueError("Native scheduler needs at least one 128-token block per batch")
            root = Path(self.model_dir)
            if not self.model_dir or not all((root / f).is_file() for f in ("config.json", "tokenizer.json")):
                raise ValueError("Provide a local V4.1 model directory with config.json and tokenizer.json")
            if self.role != "proxy" and not any(root.glob("*.safetensors")):
                raise ValueError("Local safetensors weights missing. No automatic downloads.")
            if self.role != "proxy":
                if not (root / "model.safetensors.index.json").is_file():
                    raise ValueError("Missing model.safetensors.index.json required by the native HF loader")
                visible_devices(self)
            meta = json.loads((root / "config.json").read_bytes())
            if not isinstance(meta, dict) or meta.get("model_type") != "deepseek_v41" or not isinstance(meta.get("text_config"), dict):
                raise ValueError("Expected DeepSeek V4.1 model configuration")
            text = meta["text_config"]
            nextn = int(os.getenv("DEEPINFER_USE_NEXTN_DECODE", "5"))
            if not 0 <= nextn <= min(127, text.get("dspark_block_size", 0)):
                raise ValueError("Draft token count exceeds the model's dspark_block_size")
            if self.max_model_len > text.get("max_position_embeddings", 0):
                raise ValueError("Context exceeds max_position_embeddings")
            # Mirror upstream candidate capacity without loading torch into the
            # gateway process. P/D use synchronous scheduling; NORMAL defaults to ZOS.
            source = text.get("candidate_source_layer_id")
            if source is not None and text.get("share_attn") is None:
                zos = self.role in ("normal", "decode") and os.getenv(
                    "DEEPINFER_ZERO_OVERHEAD_SCHEDULING", "1" if self.role == "normal" else "0"
                ).lower() in ("1", "true")
                runtime = self.max_model_len + 2 * nextn + int(zos) * (nextn + 1)
                try:
                    ratio, block = text["compress_ratios"][source], text["candidate_block_size"]
                    if ratio < 1 or block < 1 or (runtime // ratio + block - 1) // block < text["candidate_topk_blocks"]:
                        raise ValueError("Increase --max-model-len to cover the model's sparse candidate blocks")
                except (TypeError, IndexError, KeyError) as exc:
                    raise ValueError("Invalid V4.1 sparse candidate configuration") from exc
            decode_rows = self.max_num_seqs * (1 + nextn)
            if self.batch_tokens < decode_rows:
                raise ValueError("Batch budget cannot cover decode with speculative tokens")
            if self.accelerator == "ascend" and self.role in ("decode", "normal") and decode_rows > 4096:
                raise ValueError("Ascend low latency Mega-MoE requires max_num_seqs * (1 + nextn) <= 4096")
            if self.split_engine and self.kv_device_mb and self.memory_fraction > 0.9:
                raise ValueError("Leave device headroom for the external KV pool")
        return self


def arguments(argv: list[str] | None = None) -> Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    d = Config()
    p.add_argument("--role", choices=["normal", "proxy", "prefill", "decode"], default=d.role)
    p.add_argument(
        "--prefill-only",
        action="store_true",
        help="Serve max_tokens=1 requests through a proxy or directly on a standalone public prefill node",
    )
    p.add_argument("--hash-weights", action="store_true", help="Read all safetensors on P and D for a full cross-node digest")
    p.add_argument(
        "--kv-zero-bounce",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("PD_HCCL_ZERO_BOUNCE") == "1",
        help="Use direct accelerator buffers for HCCL P/D transfer",
    )
    p.add_argument("--backend", choices=["native", "fixture"], default=d.backend, help="fixture is deterministic transport testing only")
    p.add_argument("--accelerator", choices=["ascend", "nvidia"], default=os.getenv("DEEPINFER_ACCELERATOR", d.accelerator))
    p.add_argument("--model-dir", default=os.getenv("DEEPINFER_MODEL_DIR", ""))
    p.add_argument("--log-level", choices=["debug", "info", "warning", "error"], default="info")
    for key in vars(d):
        if key not in ("role", "prefill_only", "hash_weights", "kv_zero_bounce", "backend", "accelerator", "model_dir", "log_level"):
            val = getattr(d, key)
            p.add_argument(
                "--" + key.replace("_", "-"),
                type=type(val) if key not in {"timeout", "startup_timeout", "drain_timeout", "kv_timeout"} else float,
                default=val,
            )
    opts = p.parse_args(argv)
    try:
        return Config(**vars(opts)).validate()
    except ValueError as exc:
        p.error(str(exc))
