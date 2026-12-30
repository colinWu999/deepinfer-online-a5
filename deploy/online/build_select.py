"""Run the pinned DeepSelect setup with an explicit target, without probing PCI devices."""

import hashlib
import os
import sys
from pathlib import Path

# The exact upstream setup imports GPU benchmark dependencies and calls lspci
# before reading its target variable. Do not alter a developer's working tree.
SETUP_BLOB = "848c1e8827a5d1859b9b600f3405663f64b7dc9b"


def explicit_target(data: bytes, target: str) -> str:
    if target not in ("CUDA", "ASCEND"):
        raise ValueError("Missing explicit DeepSelect build target")
    data = data.replace(b"\r\n", b"\n")
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
    if blob != SETUP_BLOB:
        raise ValueError("DeepSelect setup.py has changed. Review its platform selection before building.")
    source = data.decode().replace("build_target_platform = kk.get_current_platform()", f"build_target_platform = kk.Platform.{target}")
    if target == "ASCEND":
        # The only other kk call is the CUDA spill checker. Keep it intact for NVIDIA.
        source = source.replace(
            "import tests.kernelkit as kk", "from runpy import run_path\nPlatform = run_path('tests/kernelkit/platform.py')['Platform']"
        )
        source = source.replace("kk.Platform.", "Platform.")
    return source


def main() -> None:
    setup = Path.cwd() / "setup.py"
    source = explicit_target(setup.read_bytes(), os.environ["DEEP_SELECT_BUILD_TARGET_PLATFORM"])
    sys.path[0] = str(setup.parent)
    sys.argv[0] = str(setup)
    exec(compile(source, str(setup), "exec"), {"__name__": "__main__", "__file__": str(setup)})


if __name__ == "__main__":
    main()
