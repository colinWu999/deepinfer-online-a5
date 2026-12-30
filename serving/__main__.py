# SPDX-License-Identifier: Apache-2.0
"""Run as python -m serving. One HTTP process owns the worker group."""

import os

from .config import arguments


def main() -> None:
    import uvicorn

    from .service import build_app

    cfg = arguments()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    app = build_app(cfg)
    config = uvicorn.Config(
        app,
        host=cfg.host,
        port=cfg.port,
        workers=1,
        log_level=cfg.log_level,
        # The proxy expires its idle pool entries after 5 seconds. Leave room
        # for a burst of large prompt bodies before a private peer closes them.
        timeout_keep_alive=30 if cfg.private else 10,
        timeout_graceful_shutdown=int(cfg.drain_timeout),
        proxy_headers=False,
        server_header=False,
        access_log=False,
        limit_concurrency=cfg.dp * (cfg.max_pending + cfg.max_num_seqs) + 64,
    )
    server = uvicorn.Server(config)
    if os.name == "nt" and os.getenv("DEEPINFER_SUPERVISOR_MARKER"):
        import threading
        import time
        from pathlib import Path

        marker = Path(os.environ.pop("DEEPINFER_SUPERVISOR_MARKER"))

        def watch_parent() -> None:
            while marker.parent.is_dir() and not marker.exists():
                time.sleep(0.2)
            server.should_exit = True

        threading.Thread(target=watch_parent, name="supervisor-marker", daemon=True).start()
    server.run()
    if not server.started:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
