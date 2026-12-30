"""The gateway's own surface: /healthz version + counters, and idle auto-exit."""
import asyncio
import logging
import re
import signal
import time
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import httpx
import pytest

import crousty_auto_router
from crousty_auto_router.cli import log_stop_signals
from crousty_auto_router.idle import _Stamp, arm_idle_exit

from conftest import gateway, sse_error, zcode_turn


def test_healthz_reports_version_and_counters(alibaba):
    """A forwarded request is counted with what the gateway changed; health polls are not."""
    alibaba.script = [httpx.Response(200, json={"ok": True})]
    with gateway(alibaba) as client:
        client.post("/v1/messages", json=zcode_turn())
        info = client.get("/healthz").json()
    assert isinstance(info["version"], str) and re.fullmatch(r"v?\d+\.\d+\S*", info["version"])
    assert info["version"] == crousty_auto_router.__version__
    assert info["counters"] == {"requests": 1, "adjusted": 1, "healed": 0}

    with gateway(alibaba) as client:
        client.get("/healthz")  # a health poll is not a forwarded request
        assert client.get("/healthz").json()["counters"] == {"requests": 0, "adjusted": 0, "healed": 0}


def test_counters_track_healed_fields(alibaba):
    """Alibaba names a field the gateway does not know; the retry heals it."""
    message = "auto does not support parameter(s): speed; please remove them from your request"
    alibaba.script = [sse_error(message), httpx.Response(200, json={"ok": True})]
    with gateway(alibaba) as client:
        client.post("/v1/messages", json=zcode_turn() | {"speed": "fast"})
        counters = client.get("/healthz").json()["counters"]
    assert counters == {"requests": 1, "adjusted": 1, "healed": 1}


def test_version_is_the_installed_metadata():
    """One source: pyproject.toml's installed metadata, never a version typed a second time."""
    try:
        installed = version("crousty-auto-router")
    except PackageNotFoundError:
        pytest.skip("crousty-auto-router is not installed")
    assert crousty_auto_router.__version__ == installed


def test_version_matches_pyproject():
    """The single source, and the reminder that a bump needs `pip install -e .` to reach /healthz."""
    try:
        installed = version("crousty-auto-router")
    except PackageNotFoundError:
        pytest.skip("crousty-auto-router is not installed")
    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    assert installed == pyproject["project"]["version"]


class _Server:
    def __init__(self):
        self.should_exit = False


class _App:
    """Just enough app for the middleware registration."""

    def add_middleware(self, *_args, **_kwargs):
        pass


def test_idle_exit_flips_should_exit_after_the_timeout():
    server = _Server()
    arm_idle_exit(server, 0.05, _App(), check_interval_s=0.01)
    assert not server.should_exit
    time.sleep(0.12)
    assert server.should_exit


def test_a_request_postpones_idle_exit():
    server = _Server()
    state = arm_idle_exit(server, 0.25, _App(), check_interval_s=0.01)
    time.sleep(0.12)
    assert not server.should_exit
    state["last"] = time.monotonic()  # a request arrived
    time.sleep(0.12)
    assert not server.should_exit
    time.sleep(0.3)
    assert server.should_exit


def test_a_request_still_being_served_is_not_idle():
    """A long answer is activity: nothing arrived for longer than the timeout, yet the gateway stays up."""
    server = _Server()
    state = arm_idle_exit(server, 0.05, _App(), check_interval_s=0.01)
    state["in_flight"] = 1  # an answer is streaming
    time.sleep(0.12)
    assert not server.should_exit
    state["in_flight"], state["last"] = 0, time.monotonic()  # it finished: the timer starts over
    time.sleep(0.12)
    assert server.should_exit


def test_a_request_counts_from_its_arrival_until_its_last_byte():
    """The middleware stamps both ends: a stream is activity until it has been sent, then the timer restarts."""
    state = {"last": 0.0, "in_flight": 0}
    while_serving = {}

    async def app(scope, receive, send):
        while_serving.update(state)  # what the watcher sees while this request is being served
        await asyncio.sleep(0.01)

    asyncio.run(_Stamp(app, state)({"type": "http"}, None, None))
    assert while_serving["in_flight"] == 1 and while_serving["last"] > 0  # arrival: stamped, counted
    assert state["in_flight"] == 0 and state["last"] > while_serving["last"]  # finished: released, re-stamped


def test_the_lifespan_is_not_a_request():
    state = {"last": 0.0, "in_flight": 0}

    async def app(scope, receive, send):
        pass

    asyncio.run(_Stamp(app, state)({"type": "lifespan"}, None, None))
    assert state == {"last": 0.0, "in_flight": 0}


def test_healthz_reports_the_live_idle_exit_setting(alibaba):
    """The timeout actually in force is visible to a harness: minutes, 0 = never stops on its own."""
    with gateway(alibaba) as client:
        assert client.get("/healthz").json()["idleExitMin"] == 0
    with gateway(alibaba, idle_exit=30.0) as client:
        assert client.get("/healthz").json()["idleExitMin"] == 30.0


def test_idle_exit_logs_why_it_shuts_down(caplog):
    """An idle shutdown says so by name, so it cannot be confused with an external stop."""
    server = _Server()
    with caplog.at_level(logging.INFO, logger="crousty"):
        state = arm_idle_exit(server, 0.05, _App(), check_interval_s=0.01)
        time.sleep(0.12)
    assert server.should_exit
    assert "idle-exit" in caplog.text


def test_an_external_signal_logs_its_name_before_stopping(caplog):
    """Ctrl+C / kill is logged as a signal and still reaches uvicorn's own handler."""
    handled = []

    class _SignalServer(_Server):
        def handle_exit(self, sig, frame):
            handled.append(sig)

    server = _SignalServer()
    log_stop_signals(server)
    with caplog.at_level(logging.INFO, logger="crousty"):
        server.handle_exit(signal.SIGTERM, None)
    assert handled == [signal.SIGTERM]  # uvicorn still gets to stop the server
    assert "SIGTERM" in caplog.text and "external signal" in caplog.text
