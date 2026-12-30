"""crousty CLI: serve the gateway."""
from __future__ import annotations

import argparse
import dataclasses
import logging
import signal

from .config import Settings


def log_stop_signals(server) -> None:
    """Log a signal-driven stop (Ctrl+C, kill, a harness tearing its children down)
    before uvicorn handles it.

    The idle timer logs its own reason ("idle-exit"); without this, every other
    shutdown looks identical in the log and the cause cannot be told apart.
    """
    handle_exit = server.handle_exit

    def _log_signal(sig, frame):
        logging.getLogger("crousty").info(
            "received %s — stopping (external signal, not the idle timer)", signal.Signals(sig).name)
        handle_exit(sig, frame)

    server.handle_exit = _log_signal


def main() -> None:
    parser = argparse.ArgumentParser(prog="crousty", description="Local gateway for Alibaba's `auto` router model.")
    parser.add_argument("--host", help="bind address (default: CROUSTY_HOST or 127.0.0.1)")
    parser.add_argument("--port", type=int, help="port (default: CROUSTY_PORT or 8813)")
    parser.add_argument("--idle-exit", type=float, metavar="MINUTES",
                        help="minutes without any request arriving or still being served before a "
                             "graceful shutdown (0 = never; default: CROUSTY_IDLE_EXIT or 0)")
    args = parser.parse_args()
    overrides = {name: value for name, value in (("host", args.host), ("port", args.port),
                                                 ("idle_exit", args.idle_exit)) if value is not None}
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
    app = build_app(settings)
    server = uvicorn.Server(uvicorn.Config(app, host=settings.host, port=settings.port, access_log=False))
    if settings.idle_exit > 0:
        from .idle import arm_idle_exit

        arm_idle_exit(server, settings.idle_exit * 60.0, app)
    log_stop_signals(server)  # every shutdown in the log names its cause: idle-exit or a signal
    server.run()


if __name__ == "__main__":
    main()
