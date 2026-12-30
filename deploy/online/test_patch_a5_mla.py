"""Run with a pristine FlashMLA checkout in vendor or FLASHMLA_SOURCE."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/patch_a5_mla.py"
SOURCE = Path(os.environ.get("FLASHMLA_SOURCE", ROOT / "vendor/FlashMLA"))
GRID = "csrc/ascend_kernels/prefill/sparse/config.h"
COMMON = "csrc/api/common.h"


class PatchA5MLATest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name in (GRID, COMMON):
            (self.root / name).parent.mkdir(parents=True)

    def invoke(self, *args: str, code: int = 0) -> subprocess.CompletedProcess[str]:
        result = subprocess.run([sys.executable, str(SCRIPT), str(self.root), *args], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, code, result.stderr)
        return result

    def load(self, newline: bytes = b"\n") -> None:
        if not (SOURCE / GRID).exists() and "FLASHMLA_SOURCE" not in os.environ:
            self.skipTest("Set FLASHMLA_SOURCE to an unmodified bfba1fd checkout")
        for name in (GRID, COMMON):
            data = (SOURCE / name).read_bytes().replace(b"\r\n", b"\n")
            (self.root / name).write_bytes(data.replace(b"\n", newline))

    def snapshot(self) -> tuple[bytes, bytes]:
        return (self.root / GRID).read_bytes(), (self.root / COMMON).read_bytes()

    def test_requires_explicit_supported_core_count(self) -> None:
        self.invoke(code=2)
        self.invoke("--cores", "24", code=2)

    def test_reject_unrecognized_grid_even_when_keeping_32(self) -> None:
        (self.root / GRID).write_bytes(b"GRID_SHAPE = 32;")
        self.assertIn("Unexpected", self.invoke("--cores", "32", code=1).stderr)

    def test_apply_and_switch_grid_on_verified_sources(self) -> None:
        for newline in (b"\n", b"\r\n"):
            with self.subTest(newline=newline):
                self.load(newline)
                grid, common = self.snapshot()
                common = common.replace(
                    b"static constexpr std::string get_dynamic_enum_name", b"static inline std::string get_dynamic_enum_name"
                )
                for cores in ("32", "28", "32"):
                    self.invoke("--cores", cores)
                    expected = grid.replace(b"GRID_SHAPE = 32;", f"GRID_SHAPE = {cores};".encode())
                    self.assertEqual(self.snapshot(), (expected, common))
                    self.assertIn("already applied", self.invoke("--cores", cores).stdout)
                    self.assertEqual(self.snapshot(), (expected, common))

    def test_reject_changed_common_before_writing_grid(self) -> None:
        self.load()
        with (self.root / COMMON).open("ab") as stream:
            stream.write(b"// unexpected edit\n")
        before = self.snapshot()
        self.assertIn("Unexpected", self.invoke("--cores", "28", code=1).stderr)
        self.assertEqual(self.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
