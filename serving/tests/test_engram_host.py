# SPDX-License-Identifier: Apache-2.0
"""Bitwise CPU checks for optional Ascend host lookup; no DeepEP or NPU required."""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
st = pytest.importorskip("safetensors.torch")
if not hasattr(torch, "float8_e8m0fnu"):
    pytest.skip("requires PyTorch with UE8M0 support", allow_module_level=True)

# The package's normal __init__ assumes Linux process affinity. Load the same
# leaf module directly so the CPU-only tests also run on macOS and Windows.
source = Path(__file__).resolve().parents[2] / "deepinfer/model_executor/models/v4_modules/engram_host.py"
spec = importlib.util.spec_from_file_location("host_lookup", source)
host = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host)


def rows(n: int, width: int, seed: int = 1) -> tuple:
    g = torch.Generator().manual_seed(seed)
    bits = torch.randint(0, 256, (n, width), dtype=torch.uint8, generator=g)
    sf = torch.randint(80, 141, (n, width // 32), dtype=torch.uint8, generator=g)
    return bits.view(torch.float8_e4m3fn), sf.view(torch.float8_e8m0fnu)


def check_reference(pair: tuple, indices: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor) -> None:
    tokens, entries = indices.shape
    data, sf = pair
    assert data.shape == (tokens, entries * weight.size(1)) and data.dtype == torch.float8_e4m3fn
    assert sf.shape == (tokens, entries * weight.size(1) // 64) and sf.dtype == torch.int16
    assert sf.stride() == (1, tokens)
    # Reference matches the DeepEP-Ascend tests' concatenated global rows.
    expected = weight.view(torch.uint8)[indices.long()].reshape(tokens, -1)
    assert torch.equal(data.view(torch.uint8), expected)
    # Compare with the original loader's E8M0 -> float32 -> packed exponent route.
    exponents = scales.view(torch.uint8).to(torch.int32) - 127
    expanded = torch.ldexp(torch.ones_like(exponents, dtype=torch.float32), exponents)
    packed = (expanded.view(torch.int32) >> 23).to(torch.uint8).view(torch.int16)
    assert torch.equal(sf, packed[indices.long()].reshape(tokens, -1))


@pytest.mark.parametrize(("tokens", "width"), [(1, 128), (3, 256), (257, 128)])
def test_safetensors_layers_and_global_indices(tmp_path: Path, tokens: int, width: int) -> None:
    layers = [8, 0, 4]
    raw = [rows(256, width, i) for i in layers]
    path = tmp_path / "tables.safetensors"
    st.save_file({f"layer{i}.{k}": t for i, pair in enumerate(raw) for k, t in zip(("weight", "scale"), pair, strict=True)}, path)
    tables = []
    with st.safe_open(str(path), framework="pt", device="cpu") as f:
        for i, layer in enumerate(layers):
            matrix = f.get_tensor(f"layer{i}.weight")
            scales = f.get_tensor(f"layer{i}.scale")
            t = host.HostTable(matrix, scales, 250, width)
            assert t.data.data_ptr() == matrix.data_ptr() and t.scales.data_ptr() == scales.data_ptr()
            tables.append((layer, t))
    hashes = torch.randint(0, 250, (len(layers), tokens, 6), dtype=torch.int32)
    hashes[:, 0, :] = torch.tensor([0, 127, 128, 249, 1, 1])  # shard boundary, last valid and repeated rows
    backend = host.HostEngram(tables, lambda tensors: tensors, pinned=False)
    try:
        with torch.inference_mode():
            hooks = backend.fetch(hashes)
            # Config order differs deliberately from the decoder layer order.
            for i in (1, 2, 0):
                check_reference(hooks[i](), hashes[i], *raw[i])
            with pytest.raises(RuntimeError, match="exactly once"):
                hooks[0]()
    finally:
        backend.destroy()
    with pytest.raises(RuntimeError, match="destroyed"):
        backend.fetch(hashes)


def test_masked_and_bad_indices() -> None:
    w, s = rows(256, 128)
    backend = host.HostEngram([(0, host.HostTable(w, s, 252, 128))], lambda tensors: tensors, pinned=False)
    try:
        idx = torch.tensor([[[-1, -1], [251, 0]]], dtype=torch.int32)
        data, sf = backend.fetch(idx)[0]()
        assert not data.view(torch.uint8)[0].any()
        assert (sf[0].contiguous().view(torch.uint8) == 127).all()
        assert torch.equal(data.view(torch.uint8)[1, :128], w.view(torch.uint8)[251])
        for bad in [-2, 252, 1000000]:
            idx[0, 0, 0] = bad
            with pytest.raises(ValueError, match="row index"):
                backend.fetch(idx)[0]()
        with pytest.raises(ValueError, match="int32"):
            backend.fetch(idx.long())
        with pytest.raises(ValueError, match="scales"):
            host.HostTable(w, s.view(torch.uint8), 252, 128)
        with pytest.raises(ValueError, match="dimensions"):
            host.HostTable(w, s, 257, 128)
        with pytest.raises(ValueError, match="UE8M0"):
            host.HostTable(w, s[:-1], 252, 128)
    finally:
        backend.destroy()


@pytest.mark.parametrize("invalid", [{"cp": 2}, {"accelerator": "nvidia"}, {"workers": 0}, {"workers": 9}, {"skip_load": True}])
def test_fail_closed(invalid: dict) -> None:
    valid = {"accelerator": "ascend", "cp": 1, "workers": 2, "skip_load": False}
    if sys.byteorder == "little":
        host.require_host_mode(**valid)
    with pytest.raises(ValueError):
        host.require_host_mode(**{**valid, **invalid})


def test_eager_bounded_prefetch_order_and_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    tables = [(i, host.HostTable(*rows(16, 128, i), 16, 128)) for i in (15, 0, 9, 4)]
    backend = host.HostEngram(tables, lambda pair: pair, pinned=False, workers=2)
    rank_tid = threading.get_ident()
    started = threading.Barrier(3)
    calls: list[int] = []
    first = True
    for i, table in tables:

        def gather(indices: torch.Tensor, out: tuple, layer: int = i, fn: Callable = table.gather) -> tuple:
            assert threading.get_ident() != rank_tid
            calls.append(layer)
            if first:
                started.wait(timeout=5)
            return fn(indices, out)

        monkeypatch.setattr(table, "gather", gather)
    try:
        ids = torch.arange(4 * 2 * 2, dtype=torch.int32).reshape(4, 2, 2)
        hooks = backend.fetch(ids)
        started.wait(timeout=5)
        first = False
        assert sorted(calls) == [0, 4]
        with pytest.raises(RuntimeError, match="exactly once"):
            hooks[3]()
        with pytest.raises(RuntimeError, match="not finished"):
            backend.fetch(ids)
        hooks[1]()
        backend.cancel_pending()
        with pytest.raises(RuntimeError, match="exactly once"):
            hooks[3]()
        fresh = backend.fetch(ids)
        ids.fill_(-2)  # outstanding workers must use a per-batch snapshot
        for i in (1, 3, 2, 0):
            fresh[i]()
    finally:
        backend.destroy()
    backend.destroy()
    assert not any(t.is_alive() for t in backend.executor._threads)


@pytest.mark.parametrize("workers", [1, 2, 8])
@torch.inference_mode()
def test_graph_capture_and_replay_fixed_addresses(workers: int) -> None:
    layer_ids = [14, 1]
    raw = [rows(97, 256, i) for i in layer_ids]
    tables = [(i, host.HostTable(*pair, 97, 256)) for i, pair in zip(layer_ids, raw, strict=True)]
    backend = host.HostEngram(tables, lambda _: pytest.fail("graph used dynamic upload"), pinned=False, workers=workers)
    backend.reserve_graph(17, 4, torch.device("cpu"))
    source = SimpleNamespace(is_prompt=False)
    windows = torch.arange(68, dtype=torch.int32).view(17, 4)
    captures = {}
    calls = []

    def hash_fn(ids: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        calls.append(ids.size(0))
        assert mask is None
        return torch.stack((ids, (ids + 3) % 97))

    def pointers(hooks: dict) -> list:
        return [tuple(t.data_ptr() for t in hooks[i]()) for i in layer_ids]

    try:
        for count in (17, 3, 1):
            source.ngram_token_ids = windows[:count]
            with backend.graph_inputs(source, hash_fn, bind=True) as hooks:
                captures[count] = hooks
                assert pointers(hooks) == pointers(captures[17])
                assert pointers(hooks)[0] != pointers(hooks)[1]
        for step, count in enumerate((1, 17, 3, 17, 3, 1)):
            # Alternate independent source tensors and in-place updates, like graph H2D and ZOS remap.
            windows.copy_((windows.flip(0) + 11) % 97)
            source.ngram_token_ids = windows[:count].clone() if step % 2 else windows[:count]
            with backend.graph_inputs(source, hash_fn):
                hooks = captures[count]
                assert pointers(hooks) == pointers(captures[17])
                check_reference(hooks[14](), windows[:count], *raw[0])
                check_reference(hooks[1](), (windows[:count] + 3) % 97, *raw[1])
        assert calls == [17, 3, 1, 1, 17, 3, 17, 3, 1]
        with pytest.raises(RuntimeError, match="already reserved"):
            backend.reserve_graph(18, 4, torch.device("cpu"))
        with pytest.raises(ValueError, match="reserved shape"), backend.graph_step(torch.zeros((2, 18, 4), dtype=torch.int32)):
            pytest.fail("oversized bucket accepted")
        source.is_prompt = True
        with pytest.raises(RuntimeError, match="decode token windows"), backend.graph_inputs(source, hash_fn):
            pytest.fail("graph accepted prefill")
    finally:
        backend.destroy()


@torch.inference_mode()
def test_graph_concurrency_copy_order_and_event_lifetime(monkeypatch: pytest.MonkeyPatch) -> None:
    tables = [(i, host.HostTable(*rows(16, 128, i), 16, 128)) for i in (15, 0, 9)]
    backend = host.HostEngram(tables, lambda _: pytest.fail("dynamic upload"), pinned=False, workers=2)
    backend.reserve_graph(3, 2, torch.device("cpu"))
    rank_tid = threading.get_ident()
    started = threading.Barrier(3)
    trace = []
    buffers = backend._graph
    copy = buffers.copy

    def copy_layer(i: int, count: int, pair: tuple) -> None:
        assert threading.get_ident() == rank_tid
        trace.append(tables[i][0])
        copy(i, count, pair)

    monkeypatch.setattr(buffers, "copy", copy_layer)
    buffers.last_read = SimpleNamespace(
        wait=lambda: trace.append("wait"), record=lambda: trace.append("record"), synchronize=lambda: trace.append("sync")
    )
    for layer_id, table in tables:

        def gather(indices: torch.Tensor, out: tuple, layer: int = layer_id, fn: Callable = table.gather) -> tuple:
            assert (layer == 0) == (threading.get_ident() == rank_tid)
            started.wait(timeout=5)  # main and both later layers must overlap
            return fn(indices, out)

        monkeypatch.setattr(table, "gather", gather)
    ids = torch.zeros((3, 3, 2), dtype=torch.int32)
    try:
        with backend.graph_step(ids):
            trace.append("replay")
            with pytest.raises(RuntimeError, match="not finished"), backend.graph_step(ids):
                pytest.fail("reentrant slot reuse")
            with pytest.raises(RuntimeError, match="during graph"):
                backend.destroy()
        ids[2, 0, 0] = 16
        with pytest.raises(ValueError, match="row index"), backend.graph_step(ids):
            pytest.fail("worker failure did not stop replay")
        ids.zero_()
        with pytest.raises(ArithmeticError), backend.graph_step(ids):
            raise ArithmeticError("failed replay")
        with backend.graph_step(ids):
            trace.append("replay")
    finally:
        backend.destroy()
    assert trace[:5] == [0, 9, 15, "replay", "record"]
    assert trace[5:8] == ["wait", 0, "record"]
    assert trace[8:13] == ["wait", 0, 9, 15, "record"]
    assert trace[13:] == ["wait", 0, 9, 15, "replay", "record", "sync"]


@pytest.mark.ci_npu
def test_ascend_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Optional, explicit single-NPU test for real loader, pinned DMA, and FP8 views."""
    if os.getenv("DEEPINFER_TEST_HOST_ENGRAM_NPU") != "1":
        pytest.skip("Set DEEPINFER_TEST_HOST_ENGRAM_NPU=1 on a built Ascend node")
    monkeypatch.setenv("DEEPINFER_ACCELERATOR", "ascend")
    from deepinfer import PLATFORM
    from deepinfer.copy_streams import to_device
    from deepinfer.hugging_face.weights import HFCoverage, _load_engram_tables
    from deepinfer.model_executor.models.v4_modules.engram_host import HostEngram

    assert PLATFORM.is_npu
    torch.cuda.set_device(0)
    weight, scales = rows(257, 128)
    source = "layers.2.engram.embed.weight"
    scale_name = "layers.2.engram.embed.scale"
    path = tmp_path / "sample.safetensors"
    st.save_file({source: weight, scale_name: scales}, path)
    p = torch.nn.Parameter(torch.empty((256, 128), dtype=torch.float8_e4m3fn, device="meta"), requires_grad=False)
    p.is_engram = p.host_lookup = True
    p.row_start = 256
    p.head_vocab_sizes = (120, 137)
    coverage = HFCoverage(weight_map={source: path.name, scale_name: path.name}, engram_tables={"embedding": source})
    stats = _load_engram_tables({"embedding": p}, coverage, tmp_path)
    assert p.is_meta and stats["engram_rows"] == 257
    engine = HostEngram([(2, p.host_table)], to_device)
    try:
        for length in (1, 33, 1024):
            ids = torch.randint(0, 257, (1, length, 8), dtype=torch.int32, device="cpu")
            ids[0, 0, :3] = torch.tensor([0, 256, 0], dtype=torch.int32, device="cpu")
            hooks = engine.fetch(ids.cuda())
            data, sf = hooks[0]()
            assert data.is_contiguous() and sf.stride() == (1, length)
            cpu_pair = (data.view(torch.uint8).cpu().view(torch.float8_e4m3fn), sf.mT.contiguous().cpu().mT)
            check_reference(cpu_pair, ids[0], weight, scales)
    finally:
        engine.destroy()


@pytest.mark.ci_npu
@torch.inference_mode()
def test_ascend_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise real TileKernels hashing, pinned copies, graph replay and cross-stream reuse."""
    if os.getenv("DEEPINFER_TEST_HOST_ENGRAM_NPU") != "1":
        pytest.skip("Set DEEPINFER_TEST_HOST_ENGRAM_NPU=1 on a built Ascend node")
    monkeypatch.setenv("DEEPINFER_ACCELERATOR", "ascend")
    from deepinfer import PLATFORM

    assert PLATFORM.is_npu
    torch.cuda.set_device(0)
    import tile_kernels

    from deepinfer.copy_streams import to_device
    from deepinfer.model_executor.models.v4_modules.engram_host import HostEngram, HostTable

    layers = (14, 1)
    raw = [rows(24 * 17, 256, i) for i in layers]
    backend = HostEngram([(i, HostTable(*w, 24 * 17, 256)) for i, w in zip(layers, raw, strict=True)], to_device)
    multipliers = torch.tensor([[1, 5, 7, 9], [3, 7, 13, 11]], dtype=torch.int64, device="cpu")
    sizes = torch.full((2, 3, 8), 17, dtype=torch.int32, device="cpu")
    cpu_args = (multipliers, sizes, tile_kernels.torch.engram.make_offsets(sizes))
    args = tuple(t.cuda() for t in cpu_args)
    backend.reserve_graph(33, 24, args[0].device)

    def hash_fn(ids: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        return tile_kernels.engram.engram_hash(ids, *args, mask)

    def read_fixed(hooks: dict, outputs: list) -> None:
        for i, layer in enumerate(layers):
            data, sf = hooks[layer]()
            outputs[i][0].copy_(data.view(torch.uint8))
            outputs[i][1].copy_(sf.mT)

    streams = (torch.cuda.Stream(), torch.cuda.Stream())
    capture_stream = streams[0]
    source = SimpleNamespace(is_prompt=False)
    captures = {}
    results = []
    try:
        for count in (33, 1):
            source.ngram_token_ids = torch.zeros((count, 4), dtype=torch.int32, device="cuda")
            capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture_stream), backend.graph_inputs(source, hash_fn, bind=True) as hooks:
                outputs = [(torch.empty_like(hooks[i]()[0], dtype=torch.uint8), torch.empty_like(hooks[i]()[1].mT)) for i in layers]
                read_fixed(hooks, outputs)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream, capture_error_mode="thread_local"):
                read_fixed(hooks, outputs)
            torch.cuda.current_stream().wait_stream(capture_stream)
            captures[count] = (graph, outputs)
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
        for step, count in enumerate((1, 33, 33, 1, 33, 1)):
            ids = (torch.arange(count * 4, dtype=torch.int32, device="cpu").view(count, 4) + step * 7).pin_memory()
            with torch.cuda.stream(streams[step % 2]):
                # Alternate synchronous CPU metadata and ZOS-style on-device metadata.
                source.ngram_token_ids = ids.cuda(non_blocking=True) if step % 2 else ids
                graph, outputs = captures[count]
                with backend.graph_inputs(source, hash_fn):
                    graph.replay()
                    results.append((ids, [(data.clone(), sf.clone()) for data, sf in outputs]))
        torch.cuda.synchronize()
        for ids, outputs in results:
            indices = tile_kernels.torch.engram.engram_hash_ref(ids, *cpu_args)
            for i, (data, sf) in enumerate(outputs):
                check_reference((data.cpu().view(torch.float8_e4m3fn), sf.cpu().mT), indices[i], *raw[i])
    finally:
        captures.clear()
        backend.destroy()
