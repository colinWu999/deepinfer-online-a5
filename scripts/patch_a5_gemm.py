"""Patch a build copy of DeepGEMM-Ascend for A5 HCCL and optional 28-core MegaMoE."""

import argparse
import hashlib
import os
import stat
import tempfile
from pathlib import Path

REVISION = "fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7"
# Whole-file SHA-256 before and after patching, with LF line endings. This also
# checks archive builds without .git and prevents a partial match on newer code.
LAYER = (b" = layers[1];", b" = layers[num_layers == 1 ? 0 : 1];")
PATCHES = {
    "csrc/backends/hccl.hpp": (
        "88129f34aa874132da9967a23268f76696da59d44efa3aa3367a7a9a31168d46",
        "96a729e22918d9803d2515fbb58e01c9193efbc322ab225c7ef659ee6546979d",
        (
            (
                b'num_layers > 1, "UBMEM requires network layer 1',
                b'num_layers > 0 && layers != nullptr, "UBMEM requires a network layer',
            ),
            LAYER,
        ),
    ),
    "csrc/backends/urma.hpp": (
        "3944a139210d1a128916943aed24eaaa6a6e7a038ba40551d76e6d585dbc03e7",
        "dc52d5e6e9ae2616a29b8331c7f72e17ee5bc22de26031b423ef756e6cababda",
        ((b"num_layers >= 2);", b"num_layers > 0 && layers != nullptr);"), LAYER),
    ),
    "setup.py": (
        "be074ee12e44887190ae6e7f21d1af004481ea93cb5bbfd6b72e9ec540fba6b8",
        "7bb32a5f5176198d7445e6907ee11e5aee6457cf43c2113b6a1639c34c793b80",
        (
            (b"from scripts.generate_pyi import generate_pyi_file\n", b""),
            (b"        self.generate_pyi_file()\n", b""),
        ),
    ),
}


# The default 28/4 build needs the non-fused HC path. Opting into experimental
# fusion also changes the workspace order and the host's main tile selection.
MHC_LAYOUT = "deep_gemm/include/deep_gemm/layout/mega_mhc.hpp"
MHC_LAUNCH = "csrc/jit_kernels/mega_mhc.hpp"
CORE_PATCHES = {
    "deep_gemm/include/deep_gemm/common.hpp": (
        "efc62f950f8377ac08b204041dd45d30ce16263b4f771013adcc23a0a09a1b98",
        "32585980be64382cbd126c59f95e222360e87d30cc250d511a4e780c086cbe12",
        ((b"kNumAICores = 32;", b"kNumAICores = 28;"),),
    ),
    MHC_LAYOUT: (
        "ef4ff2494c1df373530e25e4019f286342c3922f48b1b45829bc89f28f487ca4",
        "fff50c10c4f51c7ab595fd5b718f2357ecb99243f608f0f10303c4de1f721594",
        ((b"kNumKSplits = 8;", b"kNumKSplits = 4;"),),
    ),
}
FUSED_LAYOUT_HASH = "2c17a24cfc7b4cbf7307b5cda7cbe008c1503eb88fccc1e7da2684caeacbcba5"
WORKSPACE = (b"kWorkspaceBlockM = 64;", b"kWorkspaceBlockM = 32;")
MAIN_TILE = b"    const auto num_epilogue_tasks = "
FUSED_LAUNCH = (
    "abbdd846f471566a78ad35f34b67610186a5b8fb06d405e177866a00da8be4e9",
    "c0c0d32327773de56bee6a168b0b7cd24ef09155f4c9d6610de16d4846f42753",
    (
        (
            MAIN_TILE,
            b"    // Seven AICs per split require M32 for whole workspace blocks.\n"
            b"    if constexpr (kNumAICores == 28)\n"
            b"        return BLOCK_M;\n" + MAIN_TILE,
        ),
    ),
)


def plan(root: Path, skip_stubs: bool, cores: int | None = None, fused_mhc_28: bool = False) -> dict[Path, bytes]:
    changes = {}
    if fused_mhc_28 and cores != 28:
        raise ValueError("--fused-mhc-28 requires --cores 28")
    root = root.resolve(strict=True)
    patches = dict(PATCHES)
    if cores == 28:
        patches.update(CORE_PATCHES)
    elif cores == 32:
        for name, (before, after, edits) in CORE_PATCHES.items():
            patches[name] = (after, before, tuple((new, old) for old, new in edits))
    elif cores is not None:
        raise ValueError("Expected 28 or 32 AI cores")
    if fused_mhc_28:
        patches[MHC_LAUNCH] = FUSED_LAUNCH
    elif cores is not None and (root / MHC_LAUNCH).is_file():
        # Revert only our exact experimental launcher on explicit core selection.
        before, after, edits = FUSED_LAUNCH
        patches[MHC_LAUNCH] = (after, before, tuple((new, old) for old, new in edits))
    for name, (before, after, edits) in patches.items():
        if name == "setup.py" and not skip_stubs:
            continue
        path = root / name
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"Expected regular file without symlinks at {path}")
        raw = path.read_bytes()
        data = raw.replace(b"\r\n", b"\n")
        if raw != data and raw != data.replace(b"\n", b"\r\n"):
            raise ValueError(f"Mixed line endings in {path}")
        digest = hashlib.sha256(data).hexdigest()
        if name == MHC_LAUNCH and not fused_mhc_28 and digest != before:
            continue
        # Normalize the experimental workspace to the stock 28/4 layout before
        # switching split counts. Check the final hash after both edits.
        patched = data
        if name == MHC_LAYOUT and digest == FUSED_LAYOUT_HASH:
            patched = patched.replace(WORKSPACE[1], WORKSPACE[0])
            digest = hashlib.sha256(patched).hexdigest()
        if digest not in (before, after):
            raise ValueError(f"Unexpected {path} (LF SHA-256 {digest}). Expected DeepGEMM-Ascend {REVISION}")
        if digest == after:
            edits = ()
        if name == MHC_LAYOUT and fused_mhc_28:
            edits = (*edits, WORKSPACE)
            after = FUSED_LAYOUT_HASH
        for old, new in edits:
            if patched.count(old) != 1:
                raise ValueError(f"Non-unique patch target in {path}")
            patched = patched.replace(old, new)
        if hashlib.sha256(patched).hexdigest() != after:
            raise ValueError(f"Unexpected patch result for {path}")
        if patched != data:
            changes[path] = patched if raw == data else patched.replace(b"\n", b"\r\n")
    return changes


def apply(root: Path, skip_stubs: bool = False, cores: int | None = None, fused_mhc_28: bool = False) -> None:
    # Validate all targets before writing any file. Interrupted builds can rerun.
    changes = plan(root, skip_stubs, cores, fused_mhc_28)
    for path, data in changes.items():
        mode = stat.S_IMODE(path.stat().st_mode)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / path.name
            staged.write_bytes(data)
            staged.chmod(mode)
            os.replace(staged, path)
        print(f"Patched {path}")
    if not changes:
        print("Requested A5 patches already applied")
    if fused_mhc_28:
        print("Experimental 28-core fused MegaMHC. Rebuild DeepGEMM and validate numerics on the target NPU before enabling fusion.")
    elif cores == 28:
        print("28 AI cores require the non-fused HC path in DeepInfer. Disable fused MegaMHC before running.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help=f"DeepGEMM-Ascend source directory at {REVISION}")
    parser.add_argument("--skip-stubs", action="store_true", help="Skip setup.py stub generation for in-place builds")
    parser.add_argument("--cores", type=int, choices=(28, 32), help="Set the MegaMoE AI core count. Omit to keep the current headers.")
    parser.add_argument("--fused-mhc-28", action="store_true", help="Experimental MegaMHC M32 layout. Requires --cores 28.")
    args = parser.parse_args()
    try:
        apply(args.root, args.skip_stubs, args.cores, args.fused_mhc_28)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Cannot apply A5 patch: {exc}\n")


if __name__ == "__main__":
    main()
