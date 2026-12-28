#!/usr/bin/env python3
"""Recover the original Linux arm64 archive from the GitHub release."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

REPO = "colinWu999/deepinfer-online-a5"
TAG = "v0.2.0-a5"
NAME = "deepinfer-online-0.2.0-a5-linux-arm64.tar"
SHA = "96f5bf96999b5b4b86960ff5fa02e507a1f2a89af5fb23b2ae8617b93b476050"
SIZE = 6797967360
SUMS = "SHA256SUMS.parts"
SUMS_SHA = "697251719395148b1864524677e10e3d3563ecc70d25322763b3033363a70fe7"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(path, expected, online):
    if path.is_file() and digest(path) == expected:
        return path
    if not online:
        raise ValueError("Missing or invalid file: " + path.name + ". Use --download to repair.")
    if not shutil.which("gh"):
        raise ValueError("Install GitHub CLI and run gh auth login, or download the assets manually.")
    for attempt in range(5):
        with tempfile.TemporaryDirectory(dir=path.parent) as td:
            tmp = Path(td) / path.name
            cmd = ["gh", "release", "download", TAG, "--repo", REPO,
                   "--pattern", path.name, "--dir", td]
            result = subprocess.run(cmd, stderr=subprocess.PIPE)
            if result.returncode == 0 and tmp.is_file() and digest(tmp) == expected:
                os.replace(tmp, path)
                print("Verified", path.name, flush=True)
                return path
        if attempt < 4:
            print('Retrying', path.name, flush=True)
            time.sleep(2 ** (attempt + 1))
    raise ValueError("Download failed. Check gh auth status, repository access and connectivity, then retry: " + path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("."), help="Directory for parts and output")
    parser.add_argument("--download", action="store_true", help="Use gh to fetch missing or invalid parts")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=2)
    args = parser.parse_args()
    dst = args.dir.resolve()
    dst.mkdir(parents=True, exist_ok=True)
    tar = dst / NAME
    if tar.exists():
        if tar.stat().st_size != SIZE or digest(tar) != SHA:
            raise ValueError("Different output file exists. Move it or choose another --dir.")
        print("Archive already verified", tar)
    else:
        sums = fetch(dst / SUMS, SUMS_SHA, args.download)
        pairs = [line.split() for line in sums.read_text(encoding="ascii").splitlines()]
        if [n for _, n in pairs] != [NAME + ".part%03d" % i for i in range(1, 27)]:
            raise ValueError("Unexpected part list")
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            parts = list(pool.map(lambda pair: fetch(dst / pair[1], pair[0], args.download), pairs))
        print("All 26 parts verified. Restoring archive...", flush=True)
        with tempfile.TemporaryDirectory(dir=dst) as td:
            tmp = Path(td) / NAME
            with tmp.open("xb") as out:
                for part in parts:
                    with part.open("rb") as inp:
                        shutil.copyfileobj(inp, out, length=4 << 20)
            if tmp.stat().st_size != SIZE or digest(tmp) != SHA:
                raise ValueError("Archive verification failed")
            if tar.exists():
                raise ValueError("Output created by another process")
            tmp.rename(tar)
    side = dst / (NAME + ".sha256")
    data = (SHA + "  " + NAME + "\n").encode("ascii")
    if not side.exists():
        with side.open("xb") as out:
            out.write(data)
    elif side.read_bytes() != data:
        raise ValueError("Archive OK but unexpected checksum file exists: " + str(side))
    print(SHA, tar)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as e:
        sys.exit(str(e))
