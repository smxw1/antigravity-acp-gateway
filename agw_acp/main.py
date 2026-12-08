"""CLI entrypoint for launching agw-acp-gateway."""

from __future__ import annotations

import logging
import uvicorn

from .app import create_app
from .config import GatewayConfig


def main() -> None:
    cfg = GatewayConfig.from_env()
    logging.basicConfig(
        level=getattr(logging, cfg.log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    app = create_app(cfg)
    uvicorn.run(
        app,
        host=cfg.host,
        port=cfg.port,
        log_level=cfg.log_level.lower(),
        backlog=2048,
        timeout_keep_alive=75,
        proxy_headers=bool(cfg.trusted_proxy_ips),
        forwarded_allow_ips=cfg.trusted_proxy_ips or "",
    )


if __name__ == "__main__":
    main()
