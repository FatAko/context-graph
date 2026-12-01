"""``python -m contextgraph.service``: run the local service until it is told to stop."""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading

from .. import __version__, paths
from .core import Service
from .http import make_server

log = logging.getLogger("contextgraph")


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("CG_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    # The model download of the first start reports through these; keep the log readable.
    for noisy in ("httpx", "httpcore", "huggingface_hub", "fastembed"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.pop("CG_INTERNAL", None)
    stop = threading.Event()
    service = Service(on_idle=stop.set)
    try:
        server = make_server(service)
    except OSError as error:
        # Another instance already serves this port: one service per machine is the rule.
        log.info("port %d is taken (%s); not starting a second service", paths.port(), error)
        service.close()
        return 0

    paths.run_dir().mkdir(parents=True, exist_ok=True)
    paths.pid_file().write_text(str(os.getpid()), encoding="utf-8")
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    serving = threading.Thread(target=server.serve_forever, name="http", daemon=True)
    serving.start()
    log.info("ContextGraph %s serving on 127.0.0.1:%d, home %s", __version__, paths.port(), paths.home())

    try:
        while not stop.wait(0.5):
            if not serving.is_alive():  # stopped through POST /shutdown
                break
    finally:
        server.shutdown()
        server.server_close()
        service.close()
        try:
            if paths.pid_file().read_text(encoding="utf-8").strip() == str(os.getpid()):
                paths.pid_file().unlink()
        except OSError:
            pass
        log.info("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
