"""FastAPI gateway: fixes requests for router models, forwards them to Alibaba, streams back."""
from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import errors, sanitize
from .config import Settings

log = logging.getLogger("crousty")

MAX_HEALS = 3  # extra attempts after Alibaba names a field the gateway did not know about
_DROPPED_HEADERS = ("host", "content-length", "connection", "keep-alive", "transfer-encoding",
                    "te", "upgrade", "accept-encoding")
_FORWARDED = ("request-id", "retry-after")
_FORWARDED_PREFIXES = ("x-", "anthropic-")


def new_upstream() -> httpx.AsyncClient:
    """A request can wait minutes on a long answer, so only the connect phase is bounded."""
    return httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=None, write=None, pool=None))


def _client_headers(request: Request, settings: Settings) -> dict[str, str]:
    """What the harness sent (anthropic-version, betas, user agent...), minus transport headers."""
    headers = {k: v for k, v in request.headers.items() if k.lower() not in _DROPPED_HEADERS}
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


async def _finish(resp: httpx.Response, headers: dict[str, str]) -> Response:
    """Hand Alibaba's reply to the harness: byte-identical, or a readable error.

    Transport failures (peer drops mid-request, protocol garbage) come back as
    502 + Anthropic error objects; a raw exception would reach the harness as an
    opaque plain-text 500, the silent failure this gateway exists to remove.
    """
    if resp.status_code >= 400:
        try:
            content = await resp.aread()
        except httpx.HTTPError as exc:
            return JSONResponse(errors.unreachable_body(exc), status_code=502, headers=headers)
        finally:
            await resp.aclose()
        return JSONResponse(errors.error_body(resp.status_code, content),
                            status_code=resp.status_code, headers=headers)
    media_type = resp.headers.get("content-type")

    if "text/event-stream" in (media_type or ""):
        async def stream():
            try:
                async for chunk in resp.aiter_bytes():
                    yield chunk
            except httpx.HTTPError as exc:
                # The stream started (status 200 is gone), so report inside the protocol:
                # Anthropic clients read this error frame instead of seeing a silent cut.
                frame = json.dumps(errors.unreachable_body(exc), separators=(",", ":"))
                yield f"event: error\ndata: {frame}\n\n".encode()
            finally:
                await resp.aclose()

        return StreamingResponse(stream(), status_code=resp.status_code, media_type=media_type,
                                 headers=headers)
    try:
        content = await resp.aread()
    except httpx.HTTPError as exc:
        return JSONResponse(errors.unreachable_body(exc), status_code=502, headers=headers)
    finally:
        await resp.aclose()
    return Response(content, status_code=resp.status_code, media_type=media_type, headers=headers)


async def _messages(upstream: httpx.AsyncClient, settings: Settings, url: str,
                    headers: dict[str, str], body: bytes) -> Response:
    """POST /v1/messages: sanitize router-model requests, heal what Alibaba still rejects."""
    payload = _json_object(body)
    started = time.monotonic()
    adjusted: list[str] = []
    healed: list[str] = []
    attempts = 0
    dirty = False
    if payload is not None and str(payload.get("model", "")) in settings.router_models:
        adjusted = sanitize.sanitize_router_request(payload)
        dirty = bool(adjusted)
    while True:
        content = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode() if dirty else body
        try:
            resp = await upstream.send(upstream.build_request("POST", url, headers=headers,
                                                              content=content), stream=True)
        except httpx.HTTPError as exc:
            log.info("POST messages -> unreachable in %.1fs adjusted=%s healed=%s: %s",
                     time.monotonic() - started, adjusted, healed, exc)
            return JSONResponse(errors.unreachable_body(exc), status_code=502,
                                headers=_marked({}, adjusted, healed))
        if resp.status_code != 400 or payload is None or attempts >= MAX_HEALS:
            break
        # Nothing was generated, so retrying without the rejected field is safe.
        try:
            rejected = await resp.aread()
        except httpx.HTTPError as exc:
            return JSONResponse(errors.unreachable_body(exc), status_code=502,
                                headers=_marked({}, adjusted, healed))
        finally:
            await resp.aclose()
        message, _ = errors.details(errors.parse_failure(rejected))
        removed = sanitize.drop_fields(payload, errors.offending_fields(message))
        if not removed:
            return JSONResponse(errors.error_body(400, rejected), status_code=400,
                                headers=_marked(_response_headers(resp), adjusted, healed))
        healed += removed
        attempts += 1
        dirty = True
    log.info("POST messages -> %s in %.1fs adjusted=%s healed=%s",
             resp.status_code, time.monotonic() - started, adjusted, healed)
    return await _finish(resp, _marked(_response_headers(resp), adjusted, healed))


def _marked(headers: dict[str, str], adjusted: list[str], healed: list[str]) -> dict[str, str]:
    """Tell a debugging harness what the gateway changed on its behalf."""
    if adjusted:
        headers["x-crousty-adjusted"] = ",".join(adjusted)
    if healed:
        headers["x-crousty-healed"] = ",".join(healed)
    return headers


def build_app(settings: Settings | None = None, upstream: httpx.AsyncClient | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    owns_client = upstream is None
    upstream = upstream or new_upstream()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        if owns_client:
            await upstream.aclose()

    app = FastAPI(title="crousty-auto-router", lifespan=lifespan)

    def _info() -> dict:
        return {"baseUrl": f"http://{settings.display_host}:{settings.port}",
                "apiFormat": "anthropic-messages",
                "models": sorted(settings.router_models), "upstream": settings.base_url,
                "apiKey": "set on the gateway" if settings.api_key else "forwarded from the harness"}

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def relay(request: Request, path: str) -> Response:
        if request.method == "GET" and path in ("", "healthz"):
            return _info()
        if request.method == "GET" and path.rstrip("/").endswith("/models"):
            # Alibaba has no model list; answer with what this gateway routes.
            return JSONResponse({"object": "list", "data": [
                {"id": model, "object": "model", "owned_by": "alibaba"}
                for model in sorted(settings.router_models)]})
        headers = _client_headers(request, settings)
        query = f"?{request.url.query}" if request.url.query else ""
        if request.method == "POST" and request.url.path.rstrip("/").endswith("/messages"):
            return await _messages(upstream, settings, settings.messages_url + query,
                                   headers, await request.body())
        started = time.monotonic()
        url = _upstream_url(settings, path, request.url.query)
        try:
            resp = await upstream.send(upstream.build_request(request.method, url, headers=headers,
                                                              content=await request.body() or None),
                                       stream=True)
        except httpx.HTTPError as exc:
            log.info("%s %s -> unreachable in %.1fs: %s",
                     request.method, path, time.monotonic() - started, exc)
            return JSONResponse(errors.unreachable_body(exc), status_code=502)
        log.info("%s %s -> %s in %.1fs", request.method, path, resp.status_code, time.monotonic() - started)
        return await _finish(resp, _response_headers(resp))

    return app
