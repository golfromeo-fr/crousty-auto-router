"""FastAPI gateway: fixes requests for router models on three API styles (Anthropic Messages,
OpenAI Chat Completions, OpenAI Responses), forwards them to Alibaba, streams back."""
from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator, Callable, NamedTuple

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import __version__, errors, sanitize
from .config import Settings

log = logging.getLogger("crousty")

MAX_HEALS = 3  # extra attempts after Alibaba names a field the gateway did not know about
# Transport failures, plus httpx.InvalidURL (not an HTTPError) from a base URL that does not parse.
_UNREACHABLE = (httpx.HTTPError, httpx.InvalidURL)
_DROPPED_HEADERS = ("host", "content-length", "connection", "keep-alive", "transfer-encoding",
                    "te", "upgrade", "accept-encoding")
_FORWARDED = ("request-id", "retry-after")
_FORWARDED_PREFIXES = ("x-", "anthropic-")


class Wire(NamedTuple):
    """One API style end to end: what to strip up front, and how to heal what Alibaba still rejects."""
    name: str
    sanitize: Callable[[dict], list[str]]
    drop: Callable[[dict, list[str]], list[str]]
    stream_failures: bool = False  # Responses: a bad request fails the 200 stream, not the status


MESSAGES = Wire("messages", sanitize.sanitize_router_request, sanitize.drop_fields)
CHAT = Wire("chat", sanitize.sanitize_chat_request, sanitize.drop_openai_fields)
RESPONSES = Wire("responses", sanitize.sanitize_responses_request, sanitize.drop_openai_fields,
                 stream_failures=True)
# Path suffix -> the wire it speaks and its Alibaba endpoint.
_ROUTES = (("messages", MESSAGES, lambda settings: settings.messages_url),
           ("chat/completions", CHAT, lambda settings: settings.chat_url),
           ("responses", RESPONSES, lambda settings: settings.responses_url))


def new_upstream() -> httpx.AsyncClient:
    """A request can wait minutes on a long answer, so only the connect phase is bounded."""
    return httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=None, write=None, pool=None))


def _client_headers(request: Request, settings: Settings) -> dict[str, str]:
    """What the harness sent (anthropic-version, betas, user agent...), minus transport headers.

    A header sent on several lines is joined into one comma-separated value, as HTTP
    combines field lines, instead of keeping only the last.
    """
    headers: dict[str, str] = {}
    for name, value in request.headers.items():
        name = name.lower()
        if name in _DROPPED_HEADERS:
            continue
        headers[name] = f"{headers[name]}, {value}" if name in headers else value
    if settings.api_key:  # otherwise the harness's own key is forwarded untouched
        headers["x-api-key"] = settings.api_key
        headers["authorization"] = f"Bearer {settings.api_key}"
    return headers


def _response_headers(resp: httpx.Response) -> dict[str, str]:
    # Only safe metadata: never content-length/content-encoding, which describe Alibaba's bytes.
    return {k: v for k, v in resp.headers.items()
            if k.lower() in _FORWARDED or k.lower().startswith(_FORWARDED_PREFIXES)}


def _upstream_url(settings: Settings, path: str, query: str = "") -> str:
    """Gateway path -> Alibaba path.

    Whether the harness mirrored Alibaba's root (/apps/anthropic/...) in its URL
    or not, the upstream sees exactly one base path. Query strings are forwarded.
    """
    base = settings.base_url.rstrip("/")
    base_path = httpx.URL(base).path  # e.g. "/apps/anthropic", "" for bare hosts
    tail = "/" + path.lstrip("/")
    if base_path and tail.startswith(base_path + "/"):
        tail = tail[len(base_path):]
    return base + tail + (f"?{query}" if query else "")


def _json_object(body: bytes) -> dict | None:
    try:
        payload = json.loads(body)
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


async def _finish(resp: httpx.Response, headers: dict[str, str], wire: str = "messages",
                  prefix: bytes = b"", rest: AsyncIterator[bytes] | None = None) -> Response:
    """Hand Alibaba's reply to the harness: byte-identical, or a readable error.

    Transport failures (peer drops mid-request, protocol garbage) come back as
    502 + error objects in the harness's own API style; a raw exception would
    reach the harness as an opaque plain-text 500, the silent failure this
    gateway exists to remove. `prefix`/`rest` forward bytes an inspection step
    already consumed from the stream, so forwarding stays byte-identical.
    """
    if resp.status_code >= 400:
        try:
            content = await resp.aread()
        except httpx.HTTPError as exc:
            return JSONResponse(errors.unreachable_body(exc, wire), status_code=502, headers=headers)
        finally:
            await resp.aclose()
        return JSONResponse(errors.error_body(resp.status_code, content, wire),
                            status_code=resp.status_code, headers=headers)
    media_type = resp.headers.get("content-type")

    if "text/event-stream" in (media_type or ""):
        async def stream():
            try:
                if prefix:
                    yield prefix
                async for chunk in (rest if rest is not None else resp.aiter_bytes()):
                    yield chunk
            except httpx.HTTPError as exc:
                # The stream started (status 200 is gone), so report inside the protocol:
                # the client reads this error frame instead of seeing a silent cut.
                yield errors.stream_error_frame(exc, wire)
            finally:
                await resp.aclose()

        return StreamingResponse(stream(), status_code=resp.status_code, media_type=media_type,
                                 headers=headers)
    try:
        content = await resp.aread()
    except httpx.HTTPError as exc:
        return JSONResponse(errors.unreachable_body(exc, wire), status_code=502, headers=headers)
    finally:
        await resp.aclose()
    return Response(content, status_code=resp.status_code, media_type=media_type, headers=headers)


async def _exchange(upstream: httpx.AsyncClient, wire: Wire, url: str, headers: dict[str, str],
                    body: bytes, settings: Settings) -> Response:
    """POST to an Alibaba API endpoint: sanitize router-model requests, heal what it still rejects."""
    payload = _json_object(body)
    started = time.monotonic()
    adjusted: list[str] = []
    healed: list[str] = []
    attempts = 0
    dirty = False
    prefix, rest = b"", None  # what the first-event inspection consumed from a stream, and its remainder
    if payload is not None and str(payload.get("model", "")) in settings.router_models:
        adjusted = wire.sanitize(payload)
        dirty = bool(adjusted)
    while True:
        content = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode() if dirty else body
        try:
            resp = await upstream.send(upstream.build_request("POST", url, headers=headers,
                                                              content=content), stream=True)
        except _UNREACHABLE as exc:
            log.info("POST %s -> unreachable in %.1fs adjusted=%s healed=%s: %s",
                     wire.name, time.monotonic() - started, adjusted, healed, exc)
            return JSONResponse(errors.unreachable_body(exc, wire.name), status_code=502,
                                headers=_marked({}, adjusted, healed))
        if wire.stream_failures and resp.status_code == 200 and payload is not None \
                and attempts < MAX_HEALS and "text/event-stream" in (resp.headers.get("content-type") or ""):
            # On this wire Alibaba answers a rejected request with a `response.failed`
            # frame inside the 200 stream. Reading the first event costs nothing (it is
            # the frame the upstream sent first) and, unlike a 400 status, it is the only
            # place a rejection can be seen; nothing has reached the client yet, so
            # dropping the named fields and retrying stays safe.
            try:
                first, fields, remainder = await _peek_failed_start(resp)
            except httpx.HTTPError as exc:
                # Nothing has reached the client yet, so this is still a status, like an
                # unreachable upstream: never the plain-text 500 of an unguarded read.
                await resp.aclose()
                return JSONResponse(errors.unreachable_body(exc, wire.name), status_code=502,
                                    headers=_marked({}, adjusted, healed))
            if fields:
                removed = wire.drop(payload, fields)
                if removed:
                    await resp.aclose()
                    healed += removed
                    attempts += 1
                    dirty = True
                    continue
            prefix, rest = first, remainder
            break
        if resp.status_code != 400 or payload is None or attempts >= MAX_HEALS:
            break
        # Nothing was generated, so retrying without the rejected field is safe.
        try:
            rejected = await resp.aread()
        except httpx.HTTPError as exc:
            return JSONResponse(errors.unreachable_body(exc, wire.name), status_code=502,
                                headers=_marked({}, adjusted, healed))
        finally:
            await resp.aclose()
        message, _ = errors.details(errors.parse_failure(rejected))
        removed = wire.drop(payload, errors.offending_fields(message))
        if not removed:
            return JSONResponse(errors.error_body(400, rejected, wire.name), status_code=400,
                                headers=_marked(_response_headers(resp), adjusted, healed))
        healed += removed
        attempts += 1
        dirty = True
    log.info("POST %s -> %s in %.1fs adjusted=%s healed=%s",
             wire.name, resp.status_code, time.monotonic() - started, adjusted, healed)
    return await _finish(resp, _marked(_response_headers(resp), adjusted, healed), wire.name, prefix, rest)


async def _peek_failed_start(resp: httpx.Response) -> tuple[bytes, list[str], AsyncIterator[bytes]]:
    """The first SSE event of a 200 stream: (bytes to forward, rejected fields, rest of the stream).

    An empty `fields` list means the event is not a rejection — the bytes are forwarded
    unchanged. Only the Responses wire takes this path. SSE frames end in `\n\n` or `\r\n\r\n`;
    both framings are detected, so a CRLF-framed stream is never buffered whole.
    """
    buffer = b""
    iterator = resp.aiter_bytes()
    async for chunk in iterator:
        buffer += chunk
        bounds = [(i, sep) for sep in (b"\n\n", b"\r\n\r\n") if (i := buffer.find(sep)) != -1]
        if bounds:
            index, sep = min(bounds)
            head = buffer[:index]
            fields = errors.stream_failure_fields(head + sep)
            return head + sep + buffer[index + len(sep):], fields, iterator
    return buffer, [], iterator  # a body with no complete first event: forward what arrived


def _marked(headers: dict[str, str], adjusted: list[str], healed: list[str]) -> dict[str, str]:
    """Tell a debugging harness what the gateway changed on its behalf."""
    if adjusted:
        headers["x-crousty-adjusted"] = ",".join(adjusted)
    if healed:
        headers["x-crousty-healed"] = ",".join(healed)
    return headers


def _tally(counters: dict, resp: Response) -> None:
    """Count a forwarded request and what the gateway changed, read back from
    the x-crousty-* headers the response already carries."""
    counters["requests"] += 1
    for header, key in (("x-crousty-adjusted", "adjusted"), ("x-crousty-healed", "healed")):
        marked = resp.headers.get(header)
        if marked:
            counters[key] += marked.count(",") + 1


def build_app(settings: Settings | None = None, upstream: httpx.AsyncClient | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    owns_client = upstream is None
    upstream = upstream or new_upstream()
    counters = {"requests": 0, "adjusted": 0, "healed": 0}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        if owns_client:
            await upstream.aclose()

    app = FastAPI(title="crousty-auto-router", lifespan=lifespan)

    def _info() -> dict:
        root = f"http://{settings.display_host}:{settings.port}"
        return {"baseUrl": root,
                "endpoints": [root + path for path in ("/v1/messages", "/v1/chat/completions", "/v1/responses")],
                "models": sorted(settings.router_models),
                "upstream": {"anthropic": settings.base_url, "openai": settings.openai_base_url},
                "apiKey": "set on the gateway" if settings.api_key else "forwarded from the harness",
                "version": __version__,
                "idleExitMin": settings.idle_exit,  # the live timeout: 0 = never stops on its own
                "counters": dict(counters)}

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def relay(request: Request, path: str) -> Response:
        if request.method == "GET" and path.rstrip("/") in ("", "healthz", "v1/healthz"):
            return _info()  # under /v1 too, for a harness whose base URL carries it
        if request.method == "GET" and path.rstrip("/").endswith("/models"):
            # Alibaba has no model list; answer with what this gateway routes.
            return JSONResponse({"object": "list", "data": [
                {"id": model, "object": "model", "owned_by": "alibaba"}
                for model in sorted(settings.router_models)]})
        headers = _client_headers(request, settings)
        query = f"?{request.url.query}" if request.url.query else ""
        tail = request.url.path.rstrip("/")
        if request.method == "POST":
            for suffix, wire, endpoint in _ROUTES:
                if tail.endswith("/" + suffix):
                    resp = await _exchange(upstream, wire, endpoint(settings) + query, headers,
                                           await request.body(), settings)
                    _tally(counters, resp)
                    return resp
        counters["requests"] += 1
        started = time.monotonic()
        try:
            url = _upstream_url(settings, path, request.url.query)
            resp = await upstream.send(upstream.build_request(request.method, url, headers=headers,
                                                              content=await request.body() or None),
                                       stream=True)
        except _UNREACHABLE as exc:
            log.info("%s %s -> unreachable in %.1fs: %s",
                     request.method, path, time.monotonic() - started, exc)
            return JSONResponse(errors.unreachable_body(exc), status_code=502)
        log.info("%s %s -> %s in %.1fs", request.method, path, resp.status_code, time.monotonic() - started)
        return await _finish(resp, _response_headers(resp))

    return app
