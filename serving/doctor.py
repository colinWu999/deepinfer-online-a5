# SPDX-License-Identifier: Apache-2.0
"""Validate the exact launch flags before starting the API. No model weights are loaded."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import shutil
import struct
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from .config import Config, arguments, select_devices


def checkpoint(root: Path) -> tuple[int, int]:
    """Read each safetensors header and validate the shard index and payload length."""
    index = root / "model.safetensors.index.json"
    files = sorted(root.glob("*.safetensors"))
    expected = {}
    if index.exists():
        mapping = json.loads(index.read_text(encoding="utf8"))["weight_map"]
        for key, filename in mapping.items():
            if Path(filename).name != filename or not filename.endswith(".safetensors"):
                raise ValueError("Invalid shard filename")
            expected.setdefault(filename, set()).add(key)
        files = [root / name for name in sorted(expected)]
    if not files:
        raise ValueError("Checkpoint is empty")
    total = 0
    for part in files:
        size = part.stat().st_size
        with part.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if not 2 <= n <= 100_000_000 or 8 + n >= size:
                raise ValueError(f"Invalid safetensors header: {part.name}")
            header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        # resolve_hf_name in the official loader accepts either model.* or
        # unprefixed tensor names in the shard, independently of the index.
        available = {key.removeprefix("model.") for key in header}
        if not header or any(key.removeprefix("model.") not in available for key in expected.get(part.name, set())):
            raise ValueError(f"Missing tensor in {part.name}")
        offsets = sorted(data["data_offsets"] for data in header.values())
        cursor = 0
        for left, right in offsets:
            if left != cursor or right < left:
                raise ValueError(f"Non-contiguous payload in {part.name}")
            cursor = right
        if cursor + 8 + n != size:
            raise ValueError(f"Truncated or oversized shard: {part.name}")
        total += size
    return len(files), total


def inspect(cfg: Config) -> None:
    print("Environment", platform.system(), platform.machine(), platform.python_version())
    for dep in ("fastapi", "pydantic", "uvicorn", "httpx", "tokenizers", "numpy", "jsonschema", "pillow", "prometheus-client"):
        print(dep, version(dep))
    from .codec import Codec

    codec = Codec(cfg)
    probe = codec.encode("DeepInfer 联调")
    if not probe:
        raise ValueError("Tokenizer returned no input")
    print("Role", cfg.role, "backend", cfg.backend, "DP/EP/CP", cfg.dp, cfg.ep, cfg.cp)
    print("Deployment fingerprint", cfg.fingerprint())
    if cfg.responses_db or cfg.responses_url:
        from .responses_persistent import PersistentStore

        store = PersistentStore(cfg.responses_db or cfg.responses_url, cfg.model + "/" + cfg.fingerprint())
        if store.remote:
            store.db.close()
        print("Persistent Responses database and deployment identity verified")
    if cfg.kv_shared_dir:
        from .kv_shared import SharedKV

        room = shutil.disk_usage(cfg.kv_shared_dir).free >> 20
        print(f"Shared KV budget {cfg.kv_shared_mb} MiB · available {room} MiB")
        if room <= cfg.kv_shared_mb:
            raise RuntimeError("Need more space for the shared host cache and its WAL")
        with tempfile.TemporaryDirectory(dir=cfg.kv_shared_dir) as tmp:
            SharedKV(Path(tmp) / "probe.sqlite", cfg.kv_shared_mb << 20).close()
    if cfg.backend == "fixture":
        print("Fixture only. No checkpoint or accelerator has been checked.")
        return
    root = Path(cfg.model_dir)
    meta = json.loads((root / "config.json").read_bytes())
    print("Tokenizer SHA256", hashlib.sha256((root / "tokenizer.json").read_bytes()).hexdigest())
    if meta.get("model_type") != "deepseek_v41" or codec.eos != meta["eos_token_id"]:
        raise ValueError("Expected DeepSeek V4.1 config with matching EOS")
    if cfg.max_model_len > meta["text_config"]["max_position_embeddings"]:
        raise ValueError("Configured context exceeds model size")
    if cfg.role == "proxy":
        print("CPU proxy. Peer compatibility and health are verified when the service starts.")
        return
    if platform.system() != "Linux" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("This build targets Linux Python 3.12")
    if cfg.accelerator == "ascend" and platform.machine() != "aarch64":
        raise RuntimeError("Ascend 950 requires aarch64")
    if cfg.accelerator == "ascend" and not Path("/dev/davinci_manager").exists():
        raise RuntimeError("Expose /dev/davinci_manager to the runtime for Ascend operator selection")
    if cfg.kv_zero_bounce:
        from .hccl_check import check_hccl_abi

        print("Device-direct HCCL ABI", check_hccl_abi())
    parts, size = checkpoint(root)
    print(f"{parts} safetensors files, {size:,} bytes. Header/index/size checked, payloads not hashed.")
    os.environ["DEEPINFER_ACCELERATOR"] = cfg.accelerator
    ids = select_devices(cfg)
    print("Selected physical devices", ids)
    print("Available CPUs", len(os.sched_getaffinity(0)))
    if Path("/dev/shm").is_dir():
        print("Free /dev/shm MiB", shutil.disk_usage("/dev/shm").free >> 20)
    from deepinfer import PLATFORM

    if PLATFORM.is_npu != (cfg.accelerator == "ascend"):
        raise RuntimeError("Selected device does not match the initialized platform")
    import torch

    print("torch", torch.__version__)
    if cfg.accelerator == "ascend":
        import torch_npu

        device = torch.npu
        print("torch-npu", torch_npu.__version__)
    else:
        device = torch.cuda
    n = cfg.dp * cfg.cp
    if device.device_count() < n:
        raise RuntimeError(f"Need {n} visible devices, found {device.device_count()}")
    for i in range(n):
        print(f"Device {i}", device.get_device_name(i))
        if cfg.accelerator == "nvidia" and device.get_device_capability(i) != (10, 0):
            raise RuntimeError("Expected SM100")
        if cfg.accelerator == "ascend":
            device.set_device(i)
            huge = PLATFORM.get_free_1g_bytes()
            free, total = device.mem_get_info()
            print(f"  physical {ids[i]} · HBM free {free >> 20}/{total >> 20} MiB · free 1 GiB pages {huge >> 30}")
            if huge < 1 << 30:
                raise RuntimeError(f"No available 1 GiB KV pages on physical card {ids[i]}")
            if free <= cfg.kv_device_mb << 20:
                raise RuntimeError(f"Device KV reuse pool exceeds free HBM on physical card {ids[i]}")
    device.set_device(0)
    for lib in ("deep_ep", "flash_mla", "deep_select", "deep_gemm", "tile_kernels", "xgrammar"):
        importlib.import_module(lib)
    from deepinfer._C import engine
    from deepinfer.hugging_face.loading import prepare_hf_coverage
    from deepinfer.model_config_loader import load_model_config

    prepare_hf_coverage(load_model_config(str(root)).gpt, hf_dir=root)
    print("Official HF shard and tensor coverage checks passed")

    needed = [
        (engine.Scheduler, "take_processed_prompts"),
        (engine.Scheduler, "reserve_completion"),
        (engine.Scheduler, "commit_completion"),
        (engine.Scheduler, "reap_split_request"),
        (engine.Sequence, "block_table"),
    ]
    if getattr(engine, "PD_SCHEDULER_ABI", None) != 3 or not all(hasattr(owner, name) for owner, name in needed):
        raise RuntimeError("Stale extension: rebuild from this source checkout")
    print("Native scheduler and split bindings found. A real generation test is still required.")


def main() -> int:
    try:
        inspect(arguments())
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print("[PASS] Preflight complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
