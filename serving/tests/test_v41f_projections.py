# SPDX-License-Identifier: Apache-2.0
"""Exercise the real dispatch predicates on CPU without importing the NPU runtime."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def projections(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    source = Path(__file__).resolve().parents[2] / "deepinfer/model_executor/models/v4_modules/v41f_projections.py"
    spec = importlib.util.spec_from_file_location("v41f_dispatch", source)
    assert spec and spec.loader
    leaf = importlib.util.module_from_spec(spec)
    npu = SimpleNamespace(current_device=lambda: 3, get_device_properties=Mock(return_value=SimpleNamespace(cube_core_num=32)))
    backend = SimpleNamespace(
        experimental=SimpleNamespace(v41f_qkv_lora=Mock(), v41f_wv_o_proj=Mock()),
        get_num_sms=Mock(return_value=32),
    )
    platform = SimpleNamespace(is_gpu=False, is_npu=True)
    with monkeypatch.context() as ctx:
        modules = {
            "deep_gemm": backend,
            "tile_kernels": SimpleNamespace(),
            "torch": SimpleNamespace(nn=SimpleNamespace(), npu=npu, float8_e4m3fn=object(), bfloat16=object()),
            "deepinfer": SimpleNamespace(PLATFORM=platform, envs=SimpleNamespace(DEEPINFER_BATCH_INVARIANT=False)),
            "deepinfer.model_executor.layers.linear": SimpleNamespace(
                ReplicatedLinear=object, get_fp8_cast_params=Mock(), get_fp8_casting_granularity=lambda: 32
            ),
        }
        for name, module in modules.items():
            ctx.setitem(sys.modules, name, module)
        spec.loader.exec_module(leaf)
    return leaf


def make_attention(p: ModuleType) -> SimpleNamespace:
    weight = SimpleNamespace(dtype=p.torch.float8_e4m3fn)

    def linear(output: int) -> SimpleNamespace:
        return SimpleNamespace(weight=weight, use_fp32_output=False, bias=None, input_size=5120, output_size=output)

    def norm(scale: float) -> SimpleNamespace:
        return SimpleNamespace(use_fp8=True, weight=SimpleNamespace(dtype=p.torch.bfloat16), variance_epsilon=1e-6, out_scale=scale)

    attn = SimpleNamespace(
        use_fused_norm_rope_attn_rope_cast=True,
        use_fp8_einsum_output=True,
        n_wv_group=8,
        wv_group_dim=4096,
        o_head_dim=1024,
        out_proj=linear(5120),
        wv_weight=weight,
        rotary_emb=SimpleNamespace(is_neox_style=False),
        qk_rope_head_dim=64,
        qk_head_dim=512,
        num_heads=64,
        q_lora_rank=1280,
        swa_cache_num_per_channels=32,
        q_b_proj=linear(36864),
        q_a_norm=norm(2.0),
        qkv_proj=linear(1792),
    )
    p.init_v41f_wv_o_proj(attn)
    p.init_v41f_qkv_lora(attn, attn.qkv_proj, norm(1.0))
    return attn


def check_dispatch(p: ModuleType, attn: SimpleNamespace, expected: bool, *, prompt: bool = False) -> None:
    x = SimpleNamespace(shape=(1, 5120))
    assert p.can_use_v41f_wv_o_proj(attn, x, is_prompt=prompt) is expected
    assert p.can_use_v41f_qkv_lora(attn, x, attn.qkv_proj, object(), is_prompt=prompt) is expected


@pytest.mark.parametrize(
    ("cores", "budget", "allowed"),
    [(28, 28, False), (28, 32, False), (32, 28, False), (32, 32, True), (36, 32, False), (None, 32, False)],
)
def test_cube_count_and_backend_budget(projections: ModuleType, cores: int | None, budget: int, allowed: bool) -> None:
    p = projections
    props = SimpleNamespace(vector_core_num=64, multi_processor_count=32)
    if cores is not None:
        props.cube_core_num = cores
    p.torch.npu.get_device_properties.return_value = props
    p.deep_gemm.get_num_sms.return_value = budget
    attn = make_attention(p)
    p.torch.npu.get_device_properties.assert_called_once_with(3)
    assert attn._v41f_num_sms == (32 if allowed else 0)
    assert attn.use_v41f_wv_o_proj is attn.use_v41f_qkv_lora is allowed
    check_dispatch(p, attn, allowed)
    check_dispatch(p, attn, False, prompt=True)


def test_unsupported_runtime_falls_back(projections: ModuleType) -> None:
    p = projections
    p.deep_gemm.get_num_sms.side_effect = RuntimeError("unavailable core count")
    check_dispatch(p, make_attention(p), False)
    p.torch.npu.get_device_properties.side_effect = RuntimeError("unsupported property")
    check_dispatch(p, make_attention(p), False)
    del p.torch.npu
    check_dispatch(p, make_attention(p), False)


def test_runtime_limit_and_determinism(projections: ModuleType) -> None:
    p = projections
    attn = make_attention(p)
    check_dispatch(p, attn, True)
    p.deep_gemm.get_num_sms.return_value = 28
    check_dispatch(p, attn, False)
    p.deep_gemm.get_num_sms.return_value = 32
    p.envs.DEEPINFER_BATCH_INVARIANT = True
    check_dispatch(p, make_attention(p), False)


def test_nvidia_dispatch_unchanged(projections: ModuleType) -> None:
    p = projections
    p.PLATFORM.is_gpu, p.PLATFORM.is_npu = True, False
    props = SimpleNamespace(major=10, multi_processor_count=148)
    p.torch.cuda = SimpleNamespace(current_device=lambda: 0, get_device_properties=lambda _: props)
    p.deep_gemm.get_num_sms.return_value = 148
    check_dispatch(p, make_attention(p), True)
    props.major = 9
    check_dispatch(p, make_attention(p), False)
    p.torch.npu.get_device_properties.assert_not_called()
