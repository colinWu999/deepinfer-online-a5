"""Check and drain only the 18090 vLLM server in our isolated container."""
from pathlib import Path
import argparse
import os
import select
import signal


def ours(path: Path) -> bool:
    try:
        args = (path / "cmdline").read_bytes().split(b"\0")
        identity = Path("/tmp/di-vllm-18090.pid")
        if identity.is_file():
            start = (path / "stat").read_text().rsplit(")", 1)[1].split()[19]
            if identity.read_text().split() == [path.name, start] and (path / "exe").resolve().name.startswith("python"):
                return True
        if not any(arg.rsplit(b"/", 1)[-1] == b"vllm" for arg in args[:3]):
            return False
        return (
            args[args.index(b"serve") + 1] == b"/models"
            and args[args.index(b"--host") + 1] == b"127.0.0.1"
            and args[args.index(b"--port") + 1] == b"18090"
        )
    except (ValueError, IndexError, OSError):
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "stop"))
    args = parser.parse_args()
    for path in Path("/proc").glob("[0-9]*"):
        if not ours(path):
            continue
        if args.mode == "check":
            raise SystemExit("vLLM already running")
        fd = os.pidfd_open(int(path.name))
        try:
            if not ours(path):
                raise SystemExit("Process changed, please inspect")
            print("Stopping vLLM API", path.name, flush=True)
            poll = select.poll()
            poll.register(fd, select.POLLIN)
            signal.pidfd_send_signal(fd, signal.SIGTERM)
            if not poll.poll(120_000):
                raise SystemExit("Still shutting down. Inspect logs and npu-smi.")
        finally:
            os.close(fd)

