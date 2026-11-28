"""The gateway's own surface: /healthz version + counters, and idle auto-exit."""
import re
import time

import httpx

from crousty_auto_router.idle import arm_idle_exit

from conftest import gateway, sse_error, zcode_turn


def test_healthz_reports_version_and_counters(alibaba):
    """A forwarded request is counted with what the gateway changed; health polls are not."""
    alibaba.script = [httpx.Response(200, json={"ok": True})]
    with gateway(alibaba) as client:
        client.post("/v1/messages", json=zcode_turn())
        info = client.get("/healthz").json()
    assert isinstance(info["version"], str) and re.fullmatch(r"v?\d+\.\d+\S*", info["version"])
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


class _Server:
    def __init__(self):
        self.should_exit = False


class _App:
    """Just enough app for the middleware decorator."""

    def middleware(self, _kind):
        def deco(fn):
            return fn

        return deco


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
