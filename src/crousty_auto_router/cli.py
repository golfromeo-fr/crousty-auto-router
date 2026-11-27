"""crousty CLI: serve the gateway."""
from __future__ import annotations

import argparse
import dataclasses
import logging

from .config import Settings


def main() -> None:
    parser = argparse.ArgumentParser(prog="crousty", description="Local gateway for Alibaba's `auto` router model.")
    parser.add_argument("--host", help="bind address (default: CROUSTY_HOST or 127.0.0.1)")
    parser.add_argument("--port", type=int, help="port (default: CROUSTY_PORT or 8813)")
    args = parser.parse_args()
    overrides = {name: value for name, value in (("host", args.host), ("port", args.port)) if value is not None}
    settings = dataclasses.replace(Settings.from_env(), **overrides)

    import uvicorn
    from .proxy import build_app

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request is enough (the gateway's)
    # The URL alone on its own line, so it can be copied into a harness without edits.
    print(f"http://{settings.display_host}:{settings.port}", flush=True)
    print(f"Anthropic Messages (/v1/messages), OpenAI Chat Completions (/v1/chat/completions) and "
          f"OpenAI Responses (/v1/responses) endpoints; models: {', '.join(sorted(settings.router_models))}.",
          flush=True)
    uvicorn.run(build_app(settings), host=settings.host, port=settings.port, access_log=False)


if __name__ == "__main__":
    main()
