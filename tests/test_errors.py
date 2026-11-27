import json

import httpx

from crousty_auto_router import errors

TOOL_CHOICE = "auto does not support parameter(s): tool_choice; please remove them from your request"
SSE_400 = ('event:error\ndata:{"request_id":"48126e45","code":"InvalidParameter","message":'
           f'"{TOOL_CHOICE}"}}\n\n').encode()


def test_reads_the_sse_framed_400():
    assert errors.error_body(400, SSE_400) == {"type": "error", "error": {
        "type": "invalid_request_error",
        "message": f"{TOOL_CHOICE} (request_id: 48126e45)"}}


def test_reads_plain_json():
    plain = json.dumps({"request_id": "r2", "code": "InvalidParameter", "message": "Invalid value 'adaptive'"}).encode()
    error = errors.error_body(400, plain)["error"]
    assert error == {"type": "invalid_request_error",
                     "message": "Invalid value 'adaptive' (request_id: r2)"}


def test_anthropic_error_is_kept_verbatim():
    anthropic = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    assert errors.error_body(529, json.dumps(anthropic).encode()) == anthropic


def test_status_decides_the_error_type():
    plain = json.dumps({"message": "nope"}).encode()
    kinds = [errors.error_body(status, plain)["error"]["type"] for status in (401, 429, 500)]
    assert kinds == ["authentication_error", "rate_limit_error", "api_error"]


def test_unreadable_body_becomes_the_message():
    assert errors.error_body(502, b"<html>bad gateway</html>")["error"]["message"] == "<html>bad gateway</html>"
    assert errors.error_body(502, b"")["error"]["message"] == "upstream returned no error message"


def test_offending_fields_from_both_message_shapes():
    assert errors.offending_fields(TOOL_CHOICE) == ["tool_choice"]
    assert errors.offending_fields(
        "auto does not support parameter(s): thinking_budget, top_p; please remove them") == ["thinking_budget", "top_p"]
    assert errors.offending_fields(
        "Invalid value 'adaptive' for output_config.effort. Supported values are: low.") == ["output_config.effort"]
    assert errors.offending_fields("Request body format invalid") == []


def test_offending_fields_ignores_a_prose_tail():
    """The field names are what get removed, so the pattern must not swallow the sentence."""
    assert errors.offending_fields(
        "auto does not support parameter(s): tool_choice please remove them") == ["tool_choice"]


# --- OpenAI wires (Chat Completions, Responses) ------------------------------------------

def test_openai_wires_get_an_openai_error_object():
    flat = json.dumps({"request_id": "r4", "message": "nope"}).encode()
    assert errors.error_body(400, flat, "chat") == {"error": {
        "message": "nope (request_id: r4)", "type": "invalid_request_error", "param": None,
        "code": "invalid_request_error"}}
    unreachable = errors.unreachable_body(httpx.ConnectError("refused"), "responses")["error"]
    assert unreachable["type"] == "api_error" and unreachable["message"].endswith("refused")


def test_request_id_is_also_read_from_an_openai_error_object():
    body = json.dumps({"error": {"message": "nope", "id": "req-5"}}).encode()
    assert errors.error_body(500, body, "messages") == {
        "type": "error", "error": {"type": "api_error", "message": "nope (request_id: req-5)"}}


def test_stream_error_frame_in_each_protocol():
    refused = httpx.ConnectError("refused")
    assert errors.stream_error_frame(refused, "chat").startswith(
        b'data: {"error":{"message":"cannot reach the Alibaba endpoint: refused"')
    assert errors.stream_error_frame(refused, "responses").startswith(
        b'event: error\ndata: {"type":"error","code":"api_error","message":')
    assert errors.stream_error_frame(refused, "messages").startswith(
        b'event: error\ndata: {"type":"error","error":{"type":"api_error"')
