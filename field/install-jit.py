#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate a trusted A5 9572 incremental DeepJIT archive. Installation is opt-in."""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import zlib
from pathlib import Path

MIB = 1024**2
MAX_TGZ = 256 * MIB
MAX_TAR = 1024 * MIB
MAX_KERNELS = 8192
LIMITS = {"kernel.o": 32 * MIB, "kernel.asc": MIB, "meta.json": MIB, ".committed": 0}
KERNEL = re.compile(r"[A-Za-z0-9_]{1,120}\.[0-9a-f]{32}")


class Invalid(ValueError):
    pass


def checked(path: Path, *, directory=False):
    # lstat every path component, including dangling symlinks and Windows junctions.
    if ".." in path.parts:
        raise Invalid("parent traversal is not allowed")
    path = path.absolute()
    for x in [*reversed(path.parents), path]:
        info = x.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise Invalid("a path uses a symlink or junction")
        if x != path or directory:
            if not stat.S_ISDIR(info.st_mode):
                raise Invalid("directory required")
        elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise Invalid("a regular, unlinked file is required")
    return info


def target(state: Path) -> Path:
    if not state.is_absolute() or state.parent == state:
        raise Invalid("--state must be an absolute non-root host directory")
    cores = state / "cores"
    if checked(cores).st_size > 16 or cores.read_bytes().strip() != b"28":
        raise Invalid("only a prepared 28-core 9572 state is supported")
    jit = state / "jit28"
    checked(jit / ".seeded")
    cache = jit / "deep_jit" / "cache"
    checked(cache, directory=True)
    return cache


def inactive(state: Path) -> None:
    # Detect a Linux container which still has the requested state bind-mounted.
    # Visibility is best effort. The operator must also stop users of the state.
    if not sys.platform.startswith("linux"):
        return
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit():
            try:
                root = proc / "root"
                if not root.samefile("/") and (root / "state").samefile(state):
                    raise Invalid(
                        "the state directory is still mounted in a running container"
                    )
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue


@contextlib.contextmanager
def exclusive(cache: Path):
    if os.name == "nt":  # Windows self-tests only
        marker = cache / ".install.lock"
        marker.mkdir()
        try:
            yield
        finally:
            marker.rmdir()
        return
    import fcntl

    fd = os.open(cache, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def snapshot(archive: Path, expected: str, tmp) -> None:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise Invalid("expected a trusted 64-digit SHA256")
    if checked(archive).st_size > MAX_TGZ:
        raise Invalid("compressed archive exceeds 256 MiB")
    # Verify exactly the bytes subsequently decompressed, without reopening the source.
    with archive.open("rb") as src:
        data = src.read(MAX_TGZ + 1)
    if len(data) > MAX_TGZ or hashlib.sha256(data).hexdigest() != expected.lower():
        raise Invalid("archive size or SHA256 mismatch")
    with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as stream:
        while True:
            buf = stream.read(MIB)
            if not buf:
                break
            if tmp.tell() + len(buf) > MAX_TAR:
                raise Invalid("expanded archive exceeds 1 GiB")
            tmp.write(buf)
    if tmp.tell() % 512:
        raise Invalid("truncated tar")
    tmp.seek(0)


class Bounded:
    """Reject oversized metadata reads before the tar reader can allocate them."""

    def __init__(self, tmp):
        self.seek = tmp.seek
        self.tell = tmp.tell
        self._read = tmp.read

    def read(self, n):
        if n < 0 or n > 32 * MIB:
            raise Invalid("oversized tar metadata")
        return self._read(n)


def inspect_tar(t, tmp):
    groups = {}
    for m in t:
        if (
            m.type not in (tarfile.REGTYPE, tarfile.AREGTYPE)
            or m.linkname
            or m.sparse is not None
        ):
            raise Invalid("only ordinary files are allowed")
        if set(m.pax_headers) - {
            "mtime",
            "atime",
            "ctime",
            "uid",
            "gid",
            "uname",
            "gname",
        }:
            raise Invalid("unsupported pax override")
        parts = m.name.split("/")
        if len(parts) != 2 or not KERNEL.fullmatch(parts[0]) or parts[1] not in LIMITS:
            raise Invalid("invalid kernel or member path")
        name, kind = parts
        if not 0 <= m.size <= LIMITS[kind] or kind != ".committed" and m.size == 0:
            raise Invalid("empty or oversized member")
        row = groups.setdefault(name, {})
        if len(groups) > MAX_KERNELS:
            raise Invalid("kernel count exceeds 8192")
        if kind in row:
            raise Invalid("duplicate member")
        row[kind] = m
        if kind == "meta.json":
            with t.extractfile(m) as stream:
                if not isinstance(json.load(stream), dict):
                    raise Invalid("invalid kernel metadata")
    if not groups or any(set(row) != set(LIMITS) for row in groups.values()):
        raise Invalid("empty archive or incomplete kernel")
    # Reject additional hidden members following the first tar end marker.
    tmp.seek(t.offset)
    if tmp.read(1024) != bytes(1024):
        raise Invalid("missing complete tar terminator")
    while True:
        block = tmp.read(MIB)
        if not block:
            break
        if block.strip(b"\0"):
            raise Invalid("unexpected trailing archive data")
    return groups


def pending(cache: Path, groups) -> list[str]:
    missing = []
    for name in groups:
        dest = cache / name
        try:
            dest.lstat()
        except FileNotFoundError:
            missing.append(name)
            continue
        checked(dest, directory=True)
        if {x.name for x in dest.iterdir()} != set(LIMITS):
            raise Invalid("existing kernel incomplete or has additional members")
        for kind in LIMITS:
            size = checked(dest / kind).st_size
            if kind != ".committed" and not size:
                raise Invalid("existing kernel has an empty file")
    return missing


def publish(src: Path, dst: Path) -> None:
    # Atomic no-clobber directory publish on the same filesystem.
    if os.name == "nt":
        src.rename(dst)
        return
    import ctypes

    fn = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if not fn:
        raise Invalid("Linux renameat2 is required for atomic installation")
    fn.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    fn.restype = ctypes.c_int
    if (
        fn(-100, os.fsencode(src), -100, os.fsencode(dst), 1) != 0
    ):  # AT_FDCWD, RENAME_NOREPLACE
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def install(state: Path, archive: Path, digest: str, apply: bool = False) -> dict:
    cache = target(state)
    if apply:
        inactive(state)
    lock = exclusive(cache) if apply else contextlib.nullcontext()
    with lock, tempfile.TemporaryFile() as tmp:
        snapshot(archive, digest, tmp)
        with tarfile.open(mode="r:", fileobj=Bounded(tmp), errorlevel=2) as t:
            groups = inspect_tar(t, tmp)
            new = pending(cache, groups)
            required = sum(m.size for k in new for m in groups[k].values())
            if apply and new:
                if shutil.disk_usage(cache).free < required + len(new) * 5 * 4096:
                    raise Invalid("insufficient space")
                with tempfile.TemporaryDirectory(
                    prefix=".di-stage-", dir=cache
                ) as folder:
                    root = Path(folder)
                    for name in new:
                        dst = root / name
                        dst.mkdir(mode=0o700)
                        for kind in LIMITS:
                            m = groups[name][kind]
                            handle = dst / kind
                            with t.extractfile(m) as src, handle.open("xb") as out:
                                shutil.copyfileobj(src, out, MIB)
                                if out.tell() != m.size:
                                    raise Invalid("incomplete payload")
                    if target(state) != cache:
                        raise Invalid("state directory changed")
                    inactive(state)
                    for name in new:
                        publish(root / name, cache / name)
            return {
                "ok": True,
                "mode": "install" if apply else "dry-run",
                "cores": 28,
                "sha256": digest.lower(),
                "kernels": len(groups),
                "existing_skipped": len(groups) - len(new),
                "new_kernels": len(new),
                "new_bytes": required,
                "installed": len(new) if apply else 0,
            }


def self_test() -> dict:
    # Tiny invented data. No device calls, image, registry or external state.
    checks = 0

    def verify(ok):
        nonlocal checks
        if not ok:
            raise AssertionError("self-test failed")
        checks += 1

    def rejects(call):
        try:
            call()
        except (OSError, ValueError, tarfile.TarError, EOFError):
            verify(True)
        else:
            verify(False)

    with tempfile.TemporaryDirectory() as folder:
        state = Path(folder).resolve()
        cache = state / "jit28/deep_jit/cache"
        cache.mkdir(parents=True)
        archive = state / "fixture.tar.gz"
        base = "bf16_gemm." + "a" * 32
        entries = [(base + "/" + k, tarfile.REGTYPE) for k in LIMITS]

        def build(items):
            with tarfile.open(archive, "w:gz", format=tarfile.USTAR_FORMAT) as t:
                for path, kind in items:
                    data = b"" if path.endswith("/.committed") else b"{}"
                    m = tarfile.TarInfo(path)
                    m.type = kind
                    m.size = len(data)
                    t.addfile(m, io.BytesIO(data))
            return hashlib.sha256(archive.read_bytes()).hexdigest()

        def run(checksum, apply=True):
            return install(state, archive, checksum, apply)

        good = build(entries)
        (state / "cores").write_bytes(b"32\n")
        rejects(lambda: run(good))
        (state / "cores").write_bytes(b"28\n")
        rejects(lambda: run(good))
        (state / "jit28/.seeded").touch()
        rejects(lambda: run("0" * 64))
        for extra in [
            [("../outside", tarfile.REGTYPE)],
            [(base + "/extra", tarfile.REGTYPE)],
            [("/absolute", tarfile.REGTYPE)],
            [(base + "/kernel.o", tarfile.SYMTYPE)],
            [(base + "/kernel.o", tarfile.LNKTYPE)],
            [(base + "/kernel.o", tarfile.FIFOTYPE)],
            entries[:1],
        ]:
            digest = build(entries + extra)
            rejects(lambda d=digest: run(d))
        rejects(lambda: run(build(entries[:-1])))
        verify(not list(cache.iterdir()))
        digest = build(entries)
        verify(run(digest, False)["new_kernels"] == 1 and not list(cache.iterdir()))
        with exclusive(cache):
            rejects(lambda: run(digest))
        verify(run(digest)["installed"] == 1)
        f = cache / base / "kernel.o"
        f.write_bytes(b"original")
        verify(run(digest)["existing_skipped"] == 1 and f.read_bytes() == b"original")
        f.unlink()
        rejects(lambda: run(digest))
        if os.name != "nt":
            f.symlink_to(state / "cores")
            rejects(lambda: run(digest))
    return {"ok": True, "self_test_checks": checks}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--state", type=Path, default=Path("/var/lib/di-a5"))
    p.add_argument("--archive", type=Path)
    p.add_argument("--sha256")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--install",
        action="store_true",
        help="Only with all users of this state stopped",
    )
    mode.add_argument(
        "--dry-run", action="store_true", help="Validate only, the default"
    )
    mode.add_argument(
        "--self-test", action="store_true", help="Exercise temporary fixtures only"
    )
    a = p.parse_args(argv)
    if not a.self_test and (not a.archive or not a.sha256):
        p.error("--archive and --sha256 are required")
    try:
        result = (
            self_test()
            if a.self_test
            else install(a.state, a.archive, a.sha256, a.install)
        )
    except (
        OSError,
        ValueError,
        tarfile.TarError,
        EOFError,
        RecursionError,
        zlib.error,
    ) as err:
        message = str(err) if isinstance(err, Invalid) else type(err).__name__
        print(json.dumps({"ok": False, "error": message}), file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
