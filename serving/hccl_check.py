# SPDX-License-Identifier: Apache-2.0
"""Verify the CANN ABI used by device-direct P/D before invoking any HCCL function."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
from functools import lru_cache
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[1] / "deploy/online/hccl_abi.cpp"
_TRANSFER = ("HcclSend", "HcclRecv")
_CONTROL = ("HcclGetRootInfo", "HcclCommInitRootInfo", "HcclCommDestroy")
_SYMBOLS = (*_TRANSFER, *_CONTROL)
_LOCK = threading.Lock()


def _compile(sdk: Path, compiler: str, root_bytes: int, uint8: int) -> Path:
    includes = [sdk / "include", sdk / "aarch64-linux/include"]
    header = next((p / name for name in ("hccl/hccl.h", "hccl.h") for p in includes if (p / name).is_file()), None)
    if header is None or not any((p / "acl/acl.h").is_file() for p in includes):
        raise RuntimeError(f"Missing CANN HCCL or ACL development headers under {sdk}")
    if not _SOURCE.is_file():
        raise RuntimeError(f"Missing ABI probe {_SOURCE}. Include deploy/online/hccl_abi.cpp in the runtime.")
    cmd = [
        compiler,
        "-std=c++20",
        "-fsyntax-only",
        f"-DDEEPINFER_HCCL_ROOT_BYTES={root_bytes}",
        f"-DDEEPINFER_HCCL_UINT8={uint8}",
        *(f"-I{p}" for p in includes if p.is_dir()),
    ]
    if header.parent in includes:
        cmd.append("-DDEEPINFER_FLAT_HCCL_HEADER=1")
    # Do not silently mix SDK releases by searching another compiler installation's include paths.
    env = {k: v for k, v in os.environ.items() if k not in ("CPATH", "CPLUS_INCLUDE_PATH")}
    result = subprocess.run([*cmd, str(_SOURCE)], env=env, capture_output=True, text=True, errors="replace", timeout=20)
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()[:1800]
        raise RuntimeError(f"HCCL header/ctypes ABI check failed for {header} ({compiler}): {detail}")
    return header


class _DlInfo(ctypes.Structure):
    _fields_ = [
        ("filename", ctypes.c_char_p),
        ("base", ctypes.c_void_p),
        ("symbol", ctypes.c_char_p),
        ("address", ctypes.c_void_p),
    ]


def _symbol_source(lib: ctypes.CDLL, name: str) -> Path:
    # dladdr resolves the object actually chosen by the loader, including when
    # torch_npu already loaded another copy with the same SONAME.
    dladdr = ctypes.CDLL("libdl.so.2").dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]
    dladdr.restype = ctypes.c_int
    info = _DlInfo()
    if not dladdr(ctypes.cast(getattr(lib, name), ctypes.c_void_p), ctypes.byref(info)) or not info.filename:
        raise RuntimeError(f"Cannot resolve the shared object providing {name}")
    return Path(os.fsdecode(info.filename))


def _library(sdk: Path, *, report: dict[str, str] | None = None) -> Path:
    """Accept the monolithic ABI or CANN's HCCL transfer / HCOMM control split."""
    sdk = sdk.resolve(strict=True)
    lib = ctypes.CDLL("libhccl.so")
    providers: dict[str, Path] = {}
    # Resolve every address through the *same* handle used by the transport.
    # Loading libhcomm.so separately could hide a broken HCCL dependency.
    for name in _SYMBOLS:
        path = _symbol_source(lib, name)
        real = path.resolve(strict=True)
        if {"devlib", "stub", "stubs"}.intersection((*path.parts, *real.parts)):
            raise RuntimeError(f"Build-only HCCL library provided {name}: {path}")
        if not real.is_relative_to(sdk):
            raise RuntimeError(f"Loaded {real} for {name} does not match the CANN SDK at {sdk}. Check LD_LIBRARY_PATH.")
        providers[name] = real
    transfer = providers[_TRANSFER[0]]
    control = providers[_CONTROL[0]]
    for names, expected in ((_TRANSFER, transfer), (_CONTROL, control)):
        if any(providers[name] != expected for name in names):
            detail = ", ".join(f"{name}={providers[name]}" for name in names)
            raise RuntimeError(f"HCCL symbols resolve to different shared objects within one function group: {detail}")
    candidates = [sdk / d / "libhccl.so" for d in ("lib64", "aarch64-linux/lib64", "lib")]
    if not any(p.is_file() and p.samefile(transfer) for p in candidates):
        raise RuntimeError(f"Loaded {transfer} does not match the CANN SDK at {sdk}. Check LD_LIBRARY_PATH.")
    if control != transfer:
        sibling = transfer.with_name("libhcomm.so")
        if control.parent != transfer.parent or not sibling.is_file() or not sibling.samefile(control):
            raise RuntimeError(f"Unexpected HCCL control provider {control}. Expected {transfer} or {sibling}.")
    # A foreign facade can re-export symbols from a valid SDK. Verify the
    # loaded entry point without initializing another copy of the runtime.
    try:
        entry = ctypes.CDLL(str(transfer), mode=os.RTLD_NOLOAD)
    except OSError as exc:
        raise RuntimeError(f"Cannot verify the loaded HCCL entry point {transfer}") from exc
    if entry._handle != lib._handle:
        raise RuntimeError(f"Loaded libhccl.so handle differs from verified entry point {transfer}")
    if report is not None:
        report["control_library"] = str(control)
    return transfer


@lru_cache(maxsize=1)
def _check(pid: int, sdk: Path, compiler: str, root_bytes: int, uint8: int) -> dict[str, str]:
    # Cache successes per process, including when workers are forked.
    header = _compile(sdk, compiler, root_bytes, uint8)
    report = {
        "header": str(header),
        "compiler": compiler,
        "root_bytes": str(root_bytes),
        "uint8": str(uint8),
    }
    report["library"] = str(_library(sdk, report=report))
    return report


def check_hccl_abi() -> dict[str, str]:
    """Fail before raw ctypes calls on absent headers, incompatible declarations or a mixed SDK."""
    # Check the exact constants in use by the transport instead of a duplicate manifest.
    from .kv_direct import _HCCL_UINT8, _ROOT_BYTES

    if sys.platform != "linux" or platform.machine() != "aarch64" or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise RuntimeError("The Ascend 950 direct HCCL transport requires Linux aarch64")
    raw = os.getenv("ASCEND_HOME_PATH") or os.getenv("ASCEND_TOOLKIT_HOME")
    if not raw or not Path(raw).is_absolute():
        raise RuntimeError("Activate the selected CANN SDK and set ASCEND_HOME_PATH to its absolute path")
    compiler = shutil.which(os.getenv("CXX") or "g++")
    if not compiler:
        raise RuntimeError("The HCCL ABI check needs the C++20 compiler from the development image")
    try:
        with _LOCK:
            return dict(_check(os.getpid(), Path(raw), compiler, _ROOT_BYTES, _HCCL_UINT8))
    except (OSError, AttributeError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Could not verify the active CANN HCCL ABI: {exc}") from exc


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        report = check_hccl_abi()
    except RuntimeError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
