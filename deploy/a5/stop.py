"""Find only this container's native service parents, and ask them to drain."""
from __future__ import annotations

import argparse
import os
import select
import signal
from pathlib import Path

ROLES = {"normal": "18088", "proxy": "18080", "prefill": "18081"}


def identify(proc: Path) -> str | None:
    try:
        args = proc.joinpath("cmdline").read_bytes().decode().split("\x00")
        if proc.joinpath("cwd").resolve(strict=True) != Path("/di/DeepInfer") or args[1:3] != ["-m", "serving"]:
            return None
        role = args[args.index("--role") + 1]
        port = args[args.index("--port") + 1]
        host = args[args.index("--host") + 1]
        if (role != "proxy" or "--prefill-only" in args) and host == "127.0.0.1" and ROLES.get(role) == port:
            return role
    except (OSError, ValueError, IndexError):
        pass
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["normal", "prefill", "check"])
    mode = parser.parse_args().mode
    found = [(proc, role) for proc in Path("/proc").glob("[0-9]*") if (role := identify(proc))]
    if mode == "check":
        if found:
            raise SystemExit(f"Service already running: {found}")
        return
    for name in (["proxy", "prefill"] if mode == "prefill" else ["normal"]):
        for proc, role in found:
            if role != name:
                continue
            fd = os.pidfd_open(int(proc.name))
            try:
                if identify(proc) != name:
                    raise SystemExit("Service identity changed")
                print("Draining", name, proc.name, flush=True)
                signal.pidfd_send_signal(fd, signal.SIGTERM)
                poll = select.poll()
                poll.register(fd, select.POLLIN)
                if not poll.poll(180000):
                    raise SystemExit("Still draining. Check service log before restarting.")
            finally:
                os.close(fd)


if __name__ == "__main__":
    main()
