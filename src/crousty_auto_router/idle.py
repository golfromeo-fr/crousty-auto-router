"""Idle auto-exit: graceful shutdown when nothing has arrived and nothing is running for a while.

Used for harness-spawned gateways (the ZCode wrapper): while the harness runs
it polls /healthz (chip tick), which keeps the gateway alive; when the harness
is closed and the user forgot to stop the gateway, the idle timer elapses and
uvicorn shuts down gracefully (in-flight requests finish first).

Every HTTP request resets the timer, chat turns and /healthz polls alike (and a
request still streaming holds it off until its last byte). The shutdown it
causes is logged as "idle-exit", so a stop in the log always names its cause.
"""
from __future__ import annotations

import logging
import threading
import time

log = logging.getLogger("crousty")


class _Stamp:
    """ASGI middleware noting each request's arrival and its end (the last byte sent).

    A request counts as activity the whole time it is served, so a long stream is
    never mistaken for an idle gateway, and the timer starts over when it ends.
    """

    def __init__(self, app, state: dict):
        self.app = app
        self.state = state

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":  # the lifespan is not a request
            await self.app(scope, receive, send)
            return
        self.state["last"] = time.monotonic()
        self.state["in_flight"] += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.state["in_flight"] -= 1
            self.state["last"] = time.monotonic()


def arm_idle_exit(server, timeout_s: float, app, check_interval_s: float = 15.0) -> dict:
    """Stamp request times via middleware; a daemon thread flips
    server.should_exit (uvicorn graceful shutdown) once no request has arrived
    and none is being served for timeout_s.

    Kept deliberately simple: a thread + monotonic clock, no new deps.
    """
    state = {"last": time.monotonic(), "in_flight": 0}
    app.add_middleware(_Stamp, state=state)

    def watch():
        while not server.should_exit:
            time.sleep(check_interval_s)
            idle = time.monotonic() - state["last"]
            if not state["in_flight"] and idle >= timeout_s:
                log.info("idle-exit: no request for %.0f s (timeout %.0f s) — shutting down",
                         idle, timeout_s)
                server.should_exit = True  # graceful: in-flight requests finish
                return

    threading.Thread(target=watch, name="idle-exit", daemon=True).start()
    return state  # exposed so tests can stamp request activity directly
