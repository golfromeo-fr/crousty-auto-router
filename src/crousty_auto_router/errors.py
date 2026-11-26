"""Turn upstream failures into error objects a harness can read.

Alibaba answers a rejected request with HTTP 400 and an SSE frame
(`event:error` + `data:{...}`), which ZCode cannot parse and shows as an empty
reply. The gateway re-sends every upstream failure as an Anthropic error body.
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


def error_body(status: int, content: bytes) -> dict:
    """Anthropic error object for an upstream failure, whatever shape it arrived in."""
    failure = parse_failure(content)
    if _is_anthropic_error(failure):
        return failure
    message, request_id = details(failure)
    if not message:
        message = content.decode("utf-8", "replace").strip()[:_MESSAGE_CAP] or "upstream returned no error message"
    if request_id:
        message += f" (request_id: {request_id})"
    return {"type": "error", "error": {"type": _TYPE_BY_STATUS.get(status, "api_error"), "message": message}}


def unreachable_body(exc: Exception) -> dict:
    """Anthropic error object for a transport failure, when there is no upstream status."""
    detail = str(exc).strip() or type(exc).__name__
    return {"type": "error", "error": {"type": "api_error",
                                       "message": f"cannot reach the Alibaba endpoint: {detail}"}}


def _is_anthropic_error(value: dict) -> bool:
    error = value.get("error")
    return value.get("type") == "error" and isinstance(error, dict) and isinstance(
        error.get("message"), str) and isinstance(error.get("type"), str)


def details(value: dict) -> tuple[str, str]:
    """(message, request_id) from an Alibaba body, flat or nested under "error"."""
    error = value.get("error") if isinstance(value.get("error"), dict) else value
    message = error.get("message")
    return (message if isinstance(message, str) else "", str(value.get("request_id") or error.get("request_id") or ""))
