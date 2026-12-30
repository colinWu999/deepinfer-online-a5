"""Select the FlashMLA sparse prefill grid for A5 and support GCC 11 headers."""

import argparse
import hashlib
import os
import stat
import tempfile
from pathlib import Path

REVISION = "bfba1fdfafc28fd9eb9b8e91319033976339940c"
GRID = "csrc/ascend_kernels/prefill/sparse/config.h"
COMMON = "csrc/api/common.h"
# Only these complete files, normalized to LF, are safe to patch in either
# direction. Validate source archives and git checkouts identically.
VARIANTS = {
    GRID: {
        32: ("3bf9a449a665021838f278831b226c1311005ece6e6ca56e91479d4aa33361a3", b"GRID_SHAPE = 32;"),
        28: ("73488f54d95e48e362cc8d8e2843cf6ba93f213b2c4f531e0d4f9e949c6f87a3", b"GRID_SHAPE = 28;"),
    },
    COMMON: {
        0: ("ffcc6a76dae62280ab480d174894d3a37309d897318c44849749949e561f3cc4", b"static constexpr std::string get_dynamic_enum_name"),
        1: ("78fc0aaa51aea54242373068db1552beb77f58a743065fd5a7471db489be93d9", b"static inline std::string get_dynamic_enum_name"),
    },
}


def plan(root: Path, cores: int) -> dict[Path, bytes]:
    if cores not in VARIANTS[GRID]:
        raise ValueError("Expected 28 or 32 AI cores")
    root = root.resolve(strict=True)
    changes = {}
    for name, target in ((GRID, cores), (COMMON, 1)):
        path = root / name
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"Expected regular file without symlinks at {path}")
        raw = path.read_bytes()
        data = raw.replace(b"\r\n", b"\n")
        if raw != data and raw != data.replace(b"\n", b"\r\n"):
            raise ValueError(f"Mixed line endings in {path}")
        digest = hashlib.sha256(data).hexdigest()
        variants = VARIANTS[name]
        expected, new = variants[target]
        if digest == expected:
            continue
        old = next((pattern for sha, pattern in variants.values() if sha == digest), None)
        if old is None or data.count(old) != 1:
            raise ValueError(f"Unexpected {path} (LF SHA-256 {digest}). Expected FlashMLA {REVISION}")
        patched = data.replace(old, new)
        if hashlib.sha256(patched).hexdigest() != expected:
            raise ValueError(f"Unexpected patch result for {path}")
        changes[path] = patched if raw == data else patched.replace(b"\n", b"\r\n")
    return changes


def apply(root: Path, cores: int) -> None:
    # Check both headers before replacing either one, even when keeping 32 cores.
    changes = plan(root, cores)
    for path, data in changes.items():
        mode = stat.S_IMODE(path.stat().st_mode)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / path.name
            staged.write_bytes(data)
            staged.chmod(mode)
            os.replace(staged, path)
        print(f"Patched {path}")
    if not changes:
        print(f"FlashMLA patches already applied for {cores} AI cores")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help=f"FlashMLA source directory at {REVISION}")
    parser.add_argument("--cores", type=int, required=True, choices=sorted(VARIANTS[GRID]), help="AI cores per accelerator")
    args = parser.parse_args()
    try:
        apply(args.root, args.cores)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Cannot apply A5 FlashMLA patch: {exc}\n")


if __name__ == "__main__":
    main()
