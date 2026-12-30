"""Check the built wheels, pybind API and strict grammar without allocating a device."""

import argparse
import ctypes
import importlib.util
import json
import os
from importlib.metadata import distribution
from pathlib import Path


def check_shmem(root: Path) -> None:
    lib = next((p for p in (root / "lib", root / "backends/950") if (p / "libshmem.so").is_file()), None)
    if lib is None:
        raise FileNotFoundError(f"No 950 SHMEM backend in {root}")
    for path in (
        lib / "libshmem_utils.so",
        root / "src/device/gm2gm/engine/shmem_device_udma.hpp",
        root / "include/device/gm2gm/engine/shmem_device_udma.h",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    for header, enum in (
        ("host/shmem_host_def.h", "ACLSHMEM_TRANSPORT_UDMA"),
        ("host_device/shmem_common_types.h", "ACLSHMEM_DATA_OP_UDMA"),
    ):
        if enum not in (root / "include" / header).read_text():
            raise ValueError(f"Missing {enum} in {header}. Rebuild the pinned SHMEM.")


def check_operators() -> None:
    import torch
    import torch_npu  # noqa: F401

    if not torch._C._GLIBCXX_USE_CXX11_ABI:
        raise RuntimeError("DeepInfer requires torch built with the CXX11 ABI")
    root = os.environ.get("DEEPINFER_SHMEM_ROOT") or distribution("cann-shmem").locate_file("shmem")
    check_shmem(Path(root))
    for package, module in (
        ("deep_select", "deep_select_npu"),
        ("flash_mla", "npu"),
        ("deep_ep", "_C"),
        ("deep_gemm", "_C"),
    ):
        dist = distribution(package)
        folder = Path(dist.locate_file(package))
        (path,) = folder.glob(f"{module}.*so")
        print(f"Loading {package} {dist.version} from {path}", flush=True)
        try:
            ctypes.CDLL(str(path), mode=os.RTLD_NOW)
        except OSError as error:
            if "HcommChannelGetRemoteMems" in str(error):
                raise RuntimeError(
                    "Check the CANN version. For CANN 9.3.0-beta.1 with HcclChannelGetRemoteMems, "
                    "rebuild with DEEPINFER_DEEPEP_ASCEND=simt."
                ) from error
            raise
        if package == "deep_select":
            # Its Python dispatcher assumes CUDA if the build container has no /dev/davinci_manager.
            spec = importlib.util.spec_from_file_location(module, path)
            if not spec or not spec.loader:
                raise ImportError(str(path))
            extension = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(extension)
            for name in ("topk", "get_alignment_requirement"):
                getattr(extension, name)


def check_engine() -> None:
    import torch  # noqa: F401
    import torch_npu  # noqa: F401

    from deepinfer._C import engine

    if getattr(engine, "PD_SCHEDULER_ABI", None) != 3:
        raise RuntimeError("The P/D extension predates the current decode scheduler. Rebuild from the same release.")
    for name in ("reserve_completion", "commit_completion", "take_processed_prompts", "reap_split_request"):
        getattr(engine.Scheduler, name)
    if not hasattr(engine.Sequence, "block_table"):
        raise RuntimeError("The native engine lacks Sequence.block_table. Rebuild the online extension.")


def check_grammar() -> None:
    import tvm_ffi  # noqa: F401
    import xgrammar

    from deepinfer.hugging_face import get_hf_tokenizer
    from deepinfer.structure_output.compiler import XGrammarCompiler

    tokenizer = get_hf_tokenizer("serving/vendor/v41-tokenizer", local_files_only=True)
    info = xgrammar.TokenizerInfo.from_huggingface(tokenizer, vocab_size=129280)
    compiler = XGrammarCompiler(info, num_threads=1)
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    }
    try:
        compiler.dispatch_and_compile("json", json.dumps(schema))
    finally:
        compiler.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("operators", "engine"))
    phase = parser.parse_args().phase
    # CUDA driver stubs do not provide a usable libcuda.so.1 in a build container.
    if os.environ["DEEPINFER_ACCELERATOR"] == "ascend":
        if phase == "operators":
            check_operators()
        else:
            check_engine()
    if phase == "engine":
        check_grammar()


if __name__ == "__main__":
    main()
