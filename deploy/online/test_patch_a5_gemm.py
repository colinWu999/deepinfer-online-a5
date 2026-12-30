"""CPU-only checks using a pristine pinned DeepGEMM-Ascend checkout."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/patch_a5_gemm.py"
SOURCE = Path(os.environ.get("DEEPGEMM_ASCEND_SOURCE", ROOT / "vendor/DeepGEMM-Ascend"))
FILES = ("csrc/backends/hccl.hpp", "csrc/backends/urma.hpp", "setup.py")
CORE_FILES = ("deep_gemm/include/deep_gemm/common.hpp", "deep_gemm/include/deep_gemm/layout/mega_mhc.hpp")
MHC_LAUNCH = "csrc/jit_kernels/mega_mhc.hpp"


class PatchA5GemmTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "csrc/backends").mkdir(parents=True)

    def invoke(self, *options: str, success: bool = True) -> subprocess.CompletedProcess[str]:
        result = subprocess.run([sys.executable, str(SCRIPT), str(self.root), *options], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0 if success else 1, result.stderr)
        return result

    def load_sources(self, newline: bytes = b"\n") -> None:
        if not (SOURCE / FILES[0]).exists() and "DEEPGEMM_ASCEND_SOURCE" not in os.environ:
            self.skipTest("Set DEEPGEMM_ASCEND_SOURCE to a pristine fd5d22d checkout")
        for name in (*FILES, *CORE_FILES, MHC_LAUNCH):
            data = (SOURCE / name).read_bytes().replace(b"\r\n", b"\n")
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_bytes(data.replace(b"\n", newline))

    def snapshot(self) -> list[bytes]:
        return [(self.root / name).read_bytes() for name in FILES]

    def core_headers(self) -> list[bytes]:
        return [(self.root / name).read_bytes() for name in CORE_FILES]

    def test_reject_unrecognized_source(self) -> None:
        path = self.root / FILES[0]
        path.write_bytes(b"unrecognized")
        self.assertIn("Unexpected", self.invoke(success=False).stderr)
        self.assertEqual(path.read_bytes(), b"unrecognized")

    def test_headers_then_optional_stubs(self) -> None:
        for newline in (b"\n", b"\r\n"):
            with self.subTest(newline=newline):
                self.load_sources(newline)
                original = self.snapshot()
                self.invoke()
                hccl, urma, setup = self.snapshot()
                for header in (hccl, urma):
                    self.assertEqual(header.count(b"layers[num_layers == 1 ? 0 : 1]"), 1)
                    self.assertIn(b"num_layers > 0 && layers != nullptr", header)
                    self.assertEqual(header.count(b"\n"), header.count(newline))
                self.assertIn(b"COMM_PROTOCOL_UB_MEM", hccl)
                self.assertEqual(setup, original[-1])
                self.assertIn("already applied", self.invoke().stdout)
                self.invoke("--skip-stubs")
                patched = self.snapshot()
                self.assertEqual(patched[:2], [hccl, urma])
                self.assertNotIn(b"from scripts.generate_pyi", patched[2])
                self.assertNotIn(b"self.generate_pyi_file()", patched[2])
                compile(patched[2], "setup.py", "exec")
                self.assertIn("already applied", self.invoke("--skip-stubs").stdout)
                self.assertEqual(self.snapshot(), patched)

    def test_core_count_is_opt_in_and_reversible(self) -> None:
        for newline in (b"\n", b"\r\n"):
            with self.subTest(newline=newline):
                self.load_sources(newline)
                original = self.core_headers()
                self.invoke()
                self.assertEqual(self.core_headers(), original)
                self.assertIn("non-fused", self.invoke("--cores", "28", "--skip-stubs").stdout)
                patched = [
                    original[0].replace(b"kNumAICores = 32;", b"kNumAICores = 28;"),
                    original[1].replace(b"kNumKSplits = 8;", b"kNumKSplits = 4;"),
                ]
                self.assertEqual(self.core_headers(), patched)
                self.assertIn("already applied", self.invoke("--cores", "28").stdout)
                self.invoke()
                self.assertEqual(self.core_headers(), patched)
                self.invoke("--cores", "32")
                self.assertEqual(self.core_headers(), original)

    def test_fusion_requires_explicit_28_cores(self) -> None:
        for args in ((), ("--cores", "32")):
            self.assertIn("requires --cores 28", self.invoke(*args, "--fused-mhc-28", success=False).stderr)

    def test_fused_patch_round_trip(self) -> None:
        for newline in (b"\n", b"\r\n"):
            with self.subTest(newline=newline):
                self.load_sources(newline)
                launch = self.root / MHC_LAUNCH
                original = self.core_headers()
                original_launcher = launch.read_bytes()
                self.invoke("--cores", "28")
                non_fused = self.core_headers()
                self.assertEqual(launch.read_bytes(), original_launcher)
                self.assertIn("Experimental", self.invoke("--cores", "28", "--fused-mhc-28").stdout)
                fused = self.core_headers()
                self.assertEqual(fused, [non_fused[0], non_fused[1].replace(b"kWorkspaceBlockM = 64;", b"kWorkspaceBlockM = 32;")])
                self.assertIn(b"if constexpr (kNumAICores == 28)" + newline + b"        return BLOCK_M;", launch.read_bytes())
                self.assertIn("already applied", self.invoke("--cores", "28", "--fused-mhc-28").stdout)
                self.invoke()
                self.assertEqual(self.core_headers(), fused)
                self.invoke("--cores", "28")
                self.assertEqual(self.core_headers(), non_fused)
                self.assertEqual(launch.read_bytes(), original_launcher)
                self.invoke("--cores", "32")
                self.invoke("--cores", "28", "--fused-mhc-28", "--skip-stubs")
                self.assertEqual(self.core_headers(), fused)
                self.invoke("--cores", "32")
                self.assertEqual(self.core_headers(), original)
                self.assertEqual(launch.read_bytes(), original_launcher)

    def test_fused_patch_rejects_unknown_launcher(self) -> None:
        self.load_sources()
        launch = self.root / MHC_LAUNCH
        launch.write_bytes(launch.read_bytes() + b"// changed\n")
        original = self.snapshot() + self.core_headers()
        self.assertIn("Unexpected", self.invoke("--cores", "28", "--fused-mhc-28", "--skip-stubs", success=False).stderr)
        self.assertEqual(self.snapshot() + self.core_headers(), original)

    def test_fused_workspace_row_coverage(self) -> None:
        # Mirror the kernel's producer strides and the epilogue's split reads.
        # This checks row ownership and padding only, not NPU arithmetic or synchronization.
        tile, splits, per_split, sub_tile = 32, 4, 7, 16
        chunk = 256 * per_split
        self.assertEqual(chunk % (56 * 8), 0)
        self.assertEqual(chunk % (56 * 16), 0)
        for rows in (1, 8, 16, 17, 31, 32, 33, 96, 97, 223, 224, 225, 1791, 1792, 1793, 3585):
            stride = tile * per_split
            epilogue = 8 if rows <= 96 else 16
            capacity = ((rows + tile - 1) // tile) * tile * splits
            for group in (tile, sub_tile):
                # HC uses the M32 workspace, RMS uses groups of 16.
                seen = set()
                for split in range(splits):
                    for core in range(per_split):
                        for sub in range(2):
                            first = core * tile + sub * sub_tile
                            offset = (first // group * splits + split) * group + first % group
                            for start in range(first, rows, stride):
                                self.assertLessEqual(offset + sub_tile, capacity)
                                for i in range(min(sub_tile, rows - start)):
                                    m = start + i
                                    block = m // epilogue * epilogue
                                    read = (block // group * splits + split) * group + block % group + m % epilogue
                                    self.assertEqual(offset + i, read)
                                    seen.add(read)
                                offset += stride * splits
                self.assertEqual(len(seen), rows * splits)

    def test_validate_before_write(self) -> None:
        for target in FILES[1:] + CORE_FILES:
            with self.subTest(target=target):
                self.load_sources()
                with (self.root / target).open("ab") as stream:
                    stream.write(b"unexpected edit\n")
                before = self.snapshot() + self.core_headers()
                self.assertIn("Unexpected", self.invoke("--skip-stubs", "--cores", "28", success=False).stderr)
                self.assertEqual(self.snapshot() + self.core_headers(), before)


if __name__ == "__main__":
    unittest.main()
