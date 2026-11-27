"""Shared fixtures: a scripted stand-in for the Alibaba endpoint."""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from crousty_auto_router.config import Settings
from crousty_auto_router.proxy import build_app


def zcode_turn(model: str = "auto") -> dict:
    """What ZCode 4.0.0 sends on a chat turn with `auto` (shape, not content)."""
    return {
        "model": model, "max_tokens": 128000, "stream": True, "tool_choice": {"type": "auto"},
        "thinking": {"type": "adaptive"}, "output_config": {"effort": "max"},
        "metadata": {"user_id": "user"},
        "system": [{"type": "text", "text": "You are ZCode.", "cache_control": {"type": "ephemeral"}}],
        "tools": [{"name": "Bash", "description": "Run a command", "input_schema": {"type": "object"}}],
        "messages": [{"role": "user", "content": "List the files."}],
    }


class Alibaba:
    """Records every request and answers from a scripted queue, or from `handler`."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.script: list[httpx.Response] = []
        self.handler = None  # set to a function(request) -> Response/raise for failure tests

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.handler is not None:
            return self.handler(request)
        return self.script.pop(0)


def sse(*frames: dict) -> str:
    """An SSE body of Anthropic frames, as Alibaba sends a successful stream."""
    return "".join(f"event: {frame['type']}\ndata: {json.dumps(frame)}\n\n" for frame in frames)


def stream_response(*frames: dict) -> httpx.Response:
    async def body():
        yield sse(*frames).encode()

    # MockTransport pre-consumes bytes under send(stream=True); a generator keeps it readable.
    return httpx.Response(200, content=body(), headers={"content-type": "text/event-stream"})


def sse_error(message: str, status: int = 400) -> httpx.Response:
    """Alibaba's SSE-framed failure: the shape ZCode cannot read."""
    data = {"request_id": "req-1", "code": "InvalidParameter", "message": message}
    return httpx.Response(status, text=f"event:error\ndata:{json.dumps(data)}\n\n",
                          headers={"content-type": "text/event-stream;charset=utf-8"})


@pytest.fixture
def alibaba() -> Alibaba:
    return Alibaba()


def gateway(alibaba: Alibaba, **overrides) -> TestClient:
    """A harness talking to the gateway, which talks to the scripted Alibaba.

    Server exceptions are not re-raised: under uvicorn they are a plain-text 500,
    and a test must see that body, like the harness would.
    """
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(alibaba))
    return TestClient(build_app(Settings(**overrides), upstream), raise_server_exceptions=False)
