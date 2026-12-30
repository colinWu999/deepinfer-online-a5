"""Offline checks. The Git transport is restricted to a temporary local repository."""

import configparser
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from deploy.online import audit, build_select
from deploy.online import fetch_vendor as vendor
from serving import hccl_check


class VendorTest(unittest.TestCase):
    def test_manifest(self) -> None:
        root = Path(vendor.__file__).resolve().parents[2]
        if (root / ".gitmodules").exists():
            cfg = configparser.ConfigParser()
            cfg.read(root / ".gitmodules")
            self.assertEqual({f'submodule "vendor/{name}"' for name in vendor.PINS}, set(cfg.sections()))
            for name in vendor.PINS:
                self.assertEqual(cfg[f'submodule "vendor/{name}"']["url"], f"https://github.com/deepseek-ai/{name}.git")
        for sha in vendor.PINS.values():
            self.assertRegex(sha, r"^[a-f0-9]{40}$")
        if (root / ".git").exists():
            rows = vendor.git(root, "ls-tree", "HEAD:vendor").splitlines()
            self.assertEqual(vendor.PINS, {row.split()[3]: row.split()[2] for row in rows if row.startswith("160000 ")})

    def test_restore_local(self) -> None:
        name = "DeepEP-Ascend"
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp).resolve()
            mirror = parent / "mirror"
            mirror.mkdir()
            root = parent / "vendor"
            env = {
                "GIT_ALLOW_PROTOCOL": "file",
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": f"url.{mirror.as_uri()}.insteadOf",
                "GIT_CONFIG_VALUE_0": f"https://github.com/deepseek-ai/{name}.git",
            }
            # Pass Git settings only to the child. Restoring os.environ via os.putenv
            # on Windows drops empty GIT_CONFIG_VALUE_* variables in the parent process.
            output = subprocess.check_output
            with patch.object(subprocess, "check_output", side_effect=lambda *a, **kw: output(*a, **kw, env={**os.environ, **env})):
                vendor.git(mirror, "init", "-q")
                vendor.git(mirror, "config", "user.name", "Offline test")
                vendor.git(mirror, "config", "user.email", "example@invalid.test")
                (mirror / "marker").write_text("pinned")
                vendor.git(mirror, "add", ".")
                vendor.git(mirror, "commit", "-qm", "first")
                expected = vendor.git(mirror, "rev-parse", "HEAD")
                (mirror / "marker").write_text("unpinned")
                vendor.git(mirror, "commit", "-qam", "later")
                with patch.object(vendor, "SIMT_SHA", expected):
                    vendor.restore(parent / "compat", name, simt=True)
                    self.assertEqual((parent / "compat" / name / "marker").read_text(), "pinned")
                    self.assertFalse(root.exists())
                    with self.assertRaises(ValueError):
                        vendor.restore(root, "DeepSelect", simt=True)

                dest = root / name
                if os.name == "posix":
                    dest.mkdir(parents=True)  # unzip may create empty Git link directories
                with patch.dict(vendor.PINS, {name: expected}):
                    vendor.restore(root, name)
                    vendor.restore(root, name)
                    self.assertEqual((dest / "marker").read_text(), "pinned")
                    (dest / "marker").write_text("edited")
                    with self.assertRaises(ValueError):
                        vendor.restore(root, name)
                    self.assertEqual((dest / "marker").read_text(), "edited")
                with self.assertRaises(ValueError):
                    vendor.restore(root, name)
                with self.assertRaises(subprocess.CalledProcessError):
                    vendor.restore(parent / "new", name)
                self.assertFalse((parent / "new" / name).exists())

    def test_preserve_unrelated_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "DeepSelect" / "marker"
            path.parent.mkdir()
            path.write_text("preserve")
            with self.assertRaises(ValueError):
                vendor.restore(root, "DeepSelect")
            self.assertEqual(path.read_text(), "preserve")


class BuildTest(unittest.TestCase):
    def test_select_setup(self) -> None:
        data = b"import tests.kernelkit as kk\nbuild_target_platform = kk.get_current_platform()\n"
        with self.assertRaises(ValueError):
            build_select.explicit_target(data, "ASCEND")
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
        with patch.object(build_select, "SETUP_BLOB", digest):
            source = build_select.explicit_target(data.replace(b"\n", b"\r\n"), "ASCEND")
            self.assertNotIn("kk.", source)
            self.assertIn("build_target_platform = Platform.ASCEND", source)
            compile(source, "setup.py", "exec")

    def test_shmem_layout(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for f, content in {
                "backends/950/libshmem.so": "",
                "backends/950/libshmem_utils.so": "",
                "include/host/shmem_host_def.h": "ACLSHMEM_TRANSPORT_UDMA",
                "include/host_device/shmem_common_types.h": "ACLSHMEM_DATA_OP_UDMA",
                "src/device/gm2gm/engine/shmem_device_udma.hpp": "",
                "include/device/gm2gm/engine/shmem_device_udma.h": "",
            }.items():
                (root / f).parent.mkdir(parents=True, exist_ok=True)
                (root / f).write_text(content)
            audit.check_shmem(root)
            (root / "include/host/shmem_host_def.h").write_text("OTHER")
            with self.assertRaises(ValueError):
                audit.check_shmem(root)

    @unittest.skipUnless(shutil.which("bash"), "Bash unavailable")
    def test_build_only_stubs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            shutil.copy(Path(vendor.__file__).with_name("environment.sh"), temp)
            command = """
                set -euo pipefail
                mkdir -p sdk/aarch64-linux/devlib sdk/lib64 driver
                export DEEPINFER_ACCELERATOR=ascend ASCEND_HOME_PATH="$PWD/sdk"
                export LD_LIBRARY_PATH="$PWD/sdk/aarch64-linux/devlib:$PWD/driver"
                unset DEEPINFER_BUILD_DEVLIB
                source environment.sh build
                [[ "$LD_LIBRARY_PATH" == *driver*lib64*devlib* ]]
                source environment.sh runtime
                [[ "$LD_LIBRARY_PATH" != *devlib* && "$LD_LIBRARY_PATH" == *driver* ]]
            """
            subprocess.run(["bash", "-c", command], check=True, cwd=temp)


class HcclAbiTest(unittest.TestCase):
    def test_probe_uses_active_sdk_and_transport_constants(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            sdk = Path(temp)
            with self.assertRaisesRegex(RuntimeError, "development headers"):
                hccl_check._compile(sdk, "g++", 4108, 7)
            for relative in ("acl/acl.h", "hccl/hccl.h"):
                header = sdk / "aarch64-linux/include" / relative
                header.parent.mkdir(parents=True)
                header.touch()
            with patch("subprocess.run") as run:
                run.return_value = subprocess.CompletedProcess([], 0)
                with patch.object(os, "environ", {**os.environ, "CPATH": "stale", "CPLUS_INCLUDE_PATH": "stale"}):
                    self.assertEqual(hccl_check._compile(sdk, "g++", 4108, 7), header)
                args, kwargs = run.call_args
                self.assertIn("-fsyntax-only", args[0])
                self.assertIn("-DDEEPINFER_HCCL_ROOT_BYTES=4108", args[0])
                self.assertIn("-DDEEPINFER_HCCL_UINT8=7", args[0])
                self.assertNotIn("CPATH", kwargs["env"])
                self.assertNotIn("CPLUS_INCLUDE_PATH", kwargs["env"])
                run.return_value = subprocess.CompletedProcess([], 1, stderr="HcclSend signature mismatch")
                with self.assertRaisesRegex(RuntimeError, "HcclSend signature mismatch"):
                    hccl_check._compile(sdk, "g++", 4108, 7)

    @patch.object(os, "RTLD_NOLOAD", 4, create=True)
    def test_mixed_libraries_and_stubs_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            sdk = Path(temp)
            real = sdk / "lib64/libhccl.so"
            other = sdk / "another-release/libhccl.so"
            stub = sdk / "aarch64-linux/devlib/libhccl.so"
            for path in (real, other, stub):
                path.parent.mkdir(parents=True)
                path.touch()
            with patch("ctypes.CDLL"), patch.object(hccl_check, "_symbol_source") as source:
                source.return_value = real
                self.assertTrue(hccl_check._library(sdk).samefile(real))
                self.assertEqual(source.call_count, 5)
                source.return_value = other
                with self.assertRaisesRegex(RuntimeError, "does not match"):
                    hccl_check._library(sdk)
                source.return_value = stub
                with self.assertRaisesRegex(RuntimeError, "Build-only"):
                    hccl_check._library(sdk)
                source.side_effect = [real, real, other, other, real]
                with self.assertRaisesRegex(RuntimeError, "different shared objects"):
                    hccl_check._library(sdk)

    @patch.object(os, "RTLD_NOLOAD", 4, create=True)
    def test_allowed_split_and_unsafe_providers(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            sdk = Path(temp) / "sdk"
            root = sdk / "aarch64-linux/lib64"
            transfer, control = root / "libhccl.so", root / "libhcomm.so"
            other = sdk / "lib64/libhcomm.so"
            outside = sdk.parent / "different-sdk/lib64/libhcomm.so"
            unknown = root / "libother.so"
            stub = sdk / "aarch64-linux/stubs/libhcomm.so"
            for path in (transfer, control, other, outside, unknown, stub):
                path.parent.mkdir(exist_ok=True, parents=True)
                path.touch()
            addresses = {
                "HcclGetRootInfo": control,
                "HcclCommInitRootInfo": control,
                "HcclCommDestroy": control,
                "HcclSend": transfer,
                "HcclRecv": transfer,
            }
            with patch("ctypes.CDLL") as load, patch.object(hccl_check, "_symbol_source", side_effect=lambda lib, name: addresses[name]):
                report = {}
                self.assertEqual(hccl_check._library(sdk, report=report), transfer.resolve())
                self.assertEqual(report["control_library"], str(control.resolve()))
                self.assertEqual(load.call_count, 2)
                load.assert_called_with(str(transfer.resolve()), mode=os.RTLD_NOLOAD)
                for provider in (other, outside, unknown, stub):
                    with (
                        self.subTest(provider=provider),
                        patch.dict(addresses, dict.fromkeys(hccl_check._CONTROL, provider)),
                        self.assertRaises(RuntimeError),
                    ):
                        hccl_check._library(sdk)
                for name in addresses:
                    replacement = control if name in hccl_check._TRANSFER else transfer
                    with (
                        self.subTest(symbol=name),
                        patch.dict(addresses, {name: replacement}),
                        self.assertRaisesRegex(RuntimeError, "different shared objects"),
                    ):
                        hccl_check._library(sdk)
                with (
                    patch.dict(addresses, dict.fromkeys(hccl_check._TRANSFER, control)),
                    self.assertRaisesRegex(RuntimeError, "does not match"),
                ):
                    hccl_check._library(sdk)
                load.side_effect = [load.return_value, OSError("unloaded")]
                with self.assertRaisesRegex(RuntimeError, "Cannot verify"):
                    hccl_check._library(sdk)
                load.side_effect = [load.return_value, SimpleNamespace(_handle=1)]
                with self.assertRaisesRegex(RuntimeError, "handle differs"):
                    hccl_check._library(sdk)

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("cc"), "requires Linux ELF and a C compiler")
    def test_split_elf_dependency_and_symlinks(self) -> None:
        # Real dlopen/dlsym/dladdr and RTLD_NOLOAD, with tiny inert providers.
        # A subprocess isolates the fixture SONAMEs from real CANN libraries.
        with tempfile.TemporaryDirectory() as temp:
            sdk = Path(temp) / "sdk"
            root = sdk / "aarch64-linux/lib64"
            root.mkdir(parents=True)
            (sdk / "lib64").symlink_to(root)
            for name, symbols in (("libhcomm.so", hccl_check._CONTROL), ("libhccl.so", hccl_check._TRANSFER)):
                code = "\n".join(f"void {symbol}(void) {{}}" for symbol in symbols)
                args = ["cc", "-shared", "-fPIC", "-x", "c", "-", f"-Wl,-soname,{name}", "-o", name + ".1"]
                if name == "libhccl.so":
                    args.extend(["-L.", "-Wl,--no-as-needed", "-lhcomm", "-Wl,-rpath,$ORIGIN"])
                subprocess.run(args, cwd=root, input=code, text=True, check=True)
                (root / name).symlink_to(name + ".1")
            command = """from pathlib import Path
import sys
from serving.hccl_check import _library
sdk = Path(sys.argv[1])
report = {}
assert _library(sdk, report=report).samefile(sdk / 'lib64/libhccl.so')
assert Path(report['control_library']).samefile(sdk / 'lib64/libhcomm.so')
"""
            subprocess.run(
                [sys.executable, "-B", "-c", command, str(sdk)],
                cwd=hccl_check._SOURCE.parents[2],
                env={**os.environ, "LD_LIBRARY_PATH": f"{sdk}/lib64:{os.getenv('LD_LIBRARY_PATH', '')}"},
                check=True,
            )

    def test_static_assertions(self) -> None:
        if sys.platform == "linux":
            import ctypes

            self.assertTrue(hccl_check._symbol_source(ctypes.CDLL(None), "printf").is_file())
        # On hosts with no compiler, still verify the runtime build context.
        source = hccl_check._SOURCE
        self.assertIn("deploy/online/hccl_abi.cpp", (source.parent / "Dockerfile").read_text(encoding="utf-8"))
        self.assertIn("!deploy/online/hccl_abi.cpp", (source.parent / "Dockerfile.dockerignore").read_text(encoding="utf-8"))
        if not (compiler := shutil.which("g++") or shutil.which("clang++")):
            return
        with tempfile.TemporaryDirectory() as temp:
            sdk = Path(temp)
            (sdk / "include/acl").mkdir(parents=True)
            (sdk / "include/acl/acl.h").write_text("using aclrtStream = void*;")
            header = sdk / "include/hccl.h"
            valid = """
                #include <stdint.h>
                typedef enum { HCCL_SUCCESS = 0 } HcclResult;
                typedef enum { HCCL_DATA_TYPE_UINT8 = 7 } HcclDataType;
                using HcclComm = void*;
                struct HcclRootInfo { char internal[4108]; };
                HcclResult HcclGetRootInfo(HcclRootInfo*);
                HcclResult HcclCommInitRootInfo(uint32_t, const HcclRootInfo*, uint32_t, HcclComm*);
                HcclResult HcclSend(void*, uint64_t, HcclDataType, uint32_t, HcclComm, aclrtStream);
                HcclResult HcclRecv(void*, uint64_t, HcclDataType, uint32_t, HcclComm, aclrtStream);
                HcclResult HcclCommDestroy(HcclComm);
            """
            header.write_text(valid)
            self.assertEqual(hccl_check._compile(sdk, compiler, 4108, 7), header)
            for bad in (valid.replace("4108", "4109"), valid.replace("uint64_t", "uint32_t"), valid.replace("= 7", "= 8")):
                header.write_text(bad)
                with self.assertRaisesRegex(RuntimeError, "ABI check failed"):
                    hccl_check._compile(sdk, compiler, 4108, 7)


if __name__ == "__main__":
    unittest.main()
