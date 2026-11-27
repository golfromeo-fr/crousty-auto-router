"""Turn upstream failures into error objects a harness can read.

Alibaba answers a rejected request with HTTP 400 and an SSE frame
(`event:error` + `data:{...}`), which ZCode cannot parse and shows as an empty
reply. The gateway re-sends every upstream failure as an error body in the
harness's own API style (`wire`): Anthropic Messages, OpenAI Chat Completions
or OpenAI Responses.
"""
from __future__ import annotations

import json
import re

_TYPE_BY_STATUS = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    429: "rate_limit_error",
}

_UNSUPPORTED = re.compile(r"does not support parameter\(s\): (?P<fields>[A-Za-z_][\w.]*(?:\s*,\s*[A-Za-z_][\w.]*)*)")
_INVALID_VALUE = re.compile(r"Invalid value '[^']*' for (?P<field>[\w.]+)\.")
_MESSAGE_CAP = 2000  # characters of a non-JSON body kept as the error message


def parse_failure(content: bytes) -> dict:
    """The JSON object Alibaba sent: the body itself, or the data of an SSE error frame."""
    text = content.decode("utf-8", "replace")
    for candidate in [text] + [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]:
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def offending_fields(message: str) -> list[str]:
    """Fields Alibaba names as rejected: ones to remove, or a dotted path holding a bad value."""
    match = _UNSUPPORTED.search(message)
    if match:
        return [name.strip() for name in match.group("fields").split(",") if name.strip()]
    match = _INVALID_VALUE.search(message)
    return [match.group("field")] if match else []


def error_body(status: int, content: bytes, wire: str = "messages") -> dict:
    """Error object for an upstream failure, whatever shape it arrived in, in the harness's own style."""
    failure = parse_failure(content)
    if _is_native_error(failure, wire):
        return failure
    message, request_id = details(failure)
    if not message:
        message = content.decode("utf-8", "replace").strip()[:_MESSAGE_CAP] or "upstream returned no error message"
    if request_id:
        message += f" (request_id: {request_id})"
    return _error_object(_TYPE_BY_STATUS.get(status, "api_error"), message, wire)


def unreachable_body(exc: Exception, wire: str = "messages") -> dict:
    """Error object for a transport failure, when there is no upstream status."""
    detail = str(exc).strip() or type(exc).__name__
    return _error_object("api_error", f"cannot reach the Alibaba endpoint: {detail}", wire)


def stream_error_frame(exc: Exception, wire: str) -> bytes:
    """A transport failure after the stream started (its status is gone), said inside the stream."""
    if wire == "chat":  # a Chat Completions stream reports an error as a bare data chunk
        frame = unreachable_body(exc, wire)
        return f'data: {json.dumps(frame, separators=(",", ":"))}\n\n'.encode()
    if wire == "responses":  # a Responses stream reports it as a flat `error` event
        error = unreachable_body(exc, wire)["error"]
        frame = {"type": "error", "code": error["type"], "message": error["message"], "param": None}
    else:  # an Anthropic stream, the same way Alibaba frames its own errors
        frame = unreachable_body(exc, wire)
    return f'event: error\ndata: {json.dumps(frame, separators=(",", ":"))}\n\n'.encode()


def _error_object(kind: str, message: str, wire: str) -> dict:
    if wire == "messages":
        return {"type": "error", "error": {"type": kind, "message": message}}
    return {"error": {"message": message, "type": kind, "param": None, "code": kind}}


def _is_native_error(value: dict, wire: str) -> bool:
    """Already in the harness's own style: forwarded as is, with Alibaba's wording and ids.

    Anthropic wraps its error object and types the body ("type": "error"); OpenAI's is the bare object.
    """
    error = value.get("error")
    if not isinstance(error, dict) or not isinstance(error.get("message"), str):
        return False
    anthropic = value.get("type") == "error" and isinstance(error.get("type"), str)
    return anthropic if wire == "messages" else not anthropic


def details(value: dict) -> tuple[str, str]:
    """(message, request_id) from an Alibaba body, flat or nested under "error"."""
    error = value.get("error") if isinstance(value.get("error"), dict) else value
    message = error.get("message")
    return (message if isinstance(message, str) else "",
            str(value.get("request_id") or error.get("request_id") or error.get("id") or ""))


def stream_failure_fields(content: bytes) -> list[str]:
    """Fields Alibaba rejected by failing the stream instead of answering 400.

    On the Responses wire a bad request comes back as HTTP 200 with a
    `response.failed` frame (`response.error.message` carries the usual
    "does not support parameter(s)" sentence), so the heal loop must read it.
    """
    data = parse_failure(content)
    response = data.get("response")
    error = response.get("error") if isinstance(response, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    return offending_fields(message) if isinstance(message, str) else []
