"""Run a targeted subset of the pinned upstream MegaMHC numerical tests only on request."""
from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    import deep_gemm

    print(deep_gemm._C.__file__, deep_gemm.get_num_sms(), flush=True)
    if not Path(deep_gemm._C.__file__).is_relative_to("/di/gemmf") or deep_gemm.get_num_sms() != 28:
        raise RuntimeError("This test targets the experimental 28-core build only")
    sys.path.insert(0, "/di/gemmf-src/tests")
    import test_mega_mhc as suite

    # Keep all upstream error thresholds, output combinations and repetition checks.
    suite.enumerate_cases = lambda: (
        (layout, n, 5120) for layout in ("col", "row") for n in (1, 33, 96, 97, 225, 1792, 1793, 8192)
    )
    suite.test_mega_mhc(skip_prof=True)


if __name__ == "__main__":
    main()
