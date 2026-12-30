# SPDX-License-Identifier: Apache-2.0
"""CPU validation of eager Host Engram rank timing. No NPU required."""

import sys
from collections import Counter
from types import SimpleNamespace

import pytest

from serving.tests.test_engram_host import check_reference, host, rows, torch
from serving.worker import _native_times


def test_read_existing_timers(monkeypatch: pytest.MonkeyPatch) -> None:
    cpu = SimpleNamespace(times={"prepare_input": 0.0007})
    device = SimpleNamespace(times={"device_forward": 1.45, "attn-layer-1": 0.03, "attn-layer-14": 0.21})
    monkeypatch.setitem(sys.modules, "deepinfer.timer", SimpleNamespace(cpu_timer=cpu, cuda_timer=device))
    snapshot = _native_times()
    assert snapshot["cpu_prepare_input_us"] == 700
    assert snapshot["cpu_launch_sample_us"] == 0
    assert snapshot["device_forward_us"] == 1450000
    assert snapshot["prefill_attn_estimate_us"] == 240000


def test_timing_observes_exposed_cost_only() -> None:
    layers = [8, 0]
    raw = [rows(64, 256, seed=i) for i in layers]
    tables = [(i, host.HostTable(w, sf, 64, 256)) for i, (w, sf) in zip(layers, raw, strict=True)]
    backend = host.HostEngram(tables, lambda t: t, workers=2, pinned=False)
    timing = Counter()
    try:
        for n in (8, 64, 12, 8):
            backend.rank_timing = None if n == 8 else timing
            hashes = torch.randint(0, 64, (2, n, 24), dtype=torch.int32)
            hooks = backend.fetch(hashes)
            for i in (1, 0):
                check_reference(hooks[i](), hashes[i], *raw[i])
        assert timing["engram_batches"] == 2
        assert timing["engram_layers"] == 4
        assert timing["engram_rows"] == 64 + 12
        for name in ("readback", "submit", "wait", "upload"):
            key = f"engram_{name}_us"
            assert key in timing and timing[key] >= 0
    finally:
        backend.destroy()
