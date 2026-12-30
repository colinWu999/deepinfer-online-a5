"""Restore Git links omitted from a DeepInfer source archive."""

import argparse
import subprocess
import tempfile
from pathlib import Path

# git ls-tree cdd32f0ce5827ccdb817745d961d27c5353ec61e:vendor
# The directory names are also repository names in .gitmodules.
PINS = {
    "DeepEP": "091d508330867de3e77c00c2c1afda14bb6e1219",
    "DeepEP-Ascend": "f5ea3045ba7f5c181b10f804f1eabd572db7b431",
    "DeepGEMM": "09e7d8e7edfb12b84042526bff814844b2c1dbbf",
    "DeepGEMM-Ascend": "fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7",
    "DeepSelect": "e90f113014a2b8ad49082ecc4829c4511b1e9c13",
    "FlashMLA": "bfba1fdfafc28fd9eb9b8e91319033976339940c",
}
# Explicit compatibility option for CANN installations providing HcclChannelGetRemoteMems
# but not HcommChannelGetRemoteMems. Never replace the main checkout or its gitlinks.
SIMT_SHA = "4dfccac4fc345519427e1019557301c9e59e9c76"


def git(path: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def validate(path: Path, sha: str) -> None:
    if not (path / ".git").exists() or git(path, "rev-parse", "HEAD") != sha:
        raise ValueError(f"{path} is not the expected checkout at {sha}. Use a fresh archive.")
    if git(path, "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=untracked"):
        raise ValueError(f"{path} has tracked changes. Use a fresh archive.")


def restore(root: Path, name: str, *, simt: bool = False) -> None:
    if simt and name != "DeepEP-Ascend":
        raise ValueError("SIMT compatibility applies only to DeepEP-Ascend")
    sha = SIMT_SHA if simt else PINS[name]
    dest = root / name
    if root.is_symlink() or dest.is_symlink() or (dest.exists() and not dest.is_dir()):
        raise ValueError(f"Refusing to replace {dest} or follow a symlink")
    if dest.exists() and any(dest.iterdir()):
        validate(dest, sha)
        return
    root.mkdir(parents=True, exist_ok=True)
    # A failed fetch must never leave a partial checkout at the final path.
    with tempfile.TemporaryDirectory(dir=root, prefix=f".{name}-") as staging:
        path = Path(staging) / name
        path.mkdir()
        git(path, "init", "-q")
        git(path, "remote", "add", "origin", f"https://github.com/deepseek-ai/{name}.git")
        git(path, "fetch", "--no-tags", "--depth=1", "origin", sha)
        git(path, "checkout", "-q", "--detach", sha)
        validate(path, sha)
        # On Linux this also handles an empty directory created by unzip.
        path.rename(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simt", action="store_true")
    parser.add_argument("packages", nargs="+", choices=sorted(PINS))
    args = parser.parse_args()
    vendor = Path(__file__).resolve().parents[2] / ("build/compat-simt" if args.simt else "vendor")
    try:
        for name in args.packages:
            print(f"{name} @ {SIMT_SHA if args.simt else PINS[name]}", flush=True)
            restore(vendor, name, simt=args.simt)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Cannot restore vendor dependencies: {exc}\n")


if __name__ == "__main__":
    main()
