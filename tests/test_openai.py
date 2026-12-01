"""The OpenAI-compatible inbounds (Chat Completions, Responses) end to end, against the scripted Alibaba."""
import json
import logging

import httpx
import pytest

from conftest import gateway, stream_response

OPENAI = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
HARNESS_AUTH = {"authorization": "Bearer sk-sp-harness"}

CHAT_TURN = {
    "model": "auto", "stream": True, "tool_choice": "auto", "thinking_budget": 2048,
    "messages": [{"role": "user", "content": "List the files."}],
    "tools": [{"type": "function", "function": {"name": "Bash", "description": "Run a command",
                                                 "parameters": {"type": "object"}}}],
}
# What Codex sends: the Responses wire is the only one it speaks any more.
RESPONSES_TURN = {
    "model": "auto", "stream": True, "store": False, "instructions": "You are a coding agent.",
    "input": [{"type": "message", "role": "user",
               "content": [{"type": "input_text", "text": "List the files."}]}],
    "tools": [{"type": "function", "name": "Bash", "description": "Run a command",
               "parameters": {"type": "object"}, "strict": False}],
    "tool_choice": "auto", "parallel_tool_calls": False,
    "reasoning": {"effort": "medium", "summary": "auto"}, "include": ["reasoning.encrypted_content"],
}
TURN = {"chat": CHAT_TURN, "responses": RESPONSES_TURN}
CHAT_CHUNKS = [
    {"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": "auto",
     "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]},
    {"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": "auto",
     "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
]
RESPONSES_FRAMES = [
    {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}},
    {"type": "response.output_text.delta", "delta": "Hi"},
    {"type": "response.completed", "response": {"id": "resp_1", "status": "completed"}},
]


def chat_stream(*chunks: dict) -> str:
    """A Chat Completions stream, as OpenAI-compatible endpoints send one."""
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"


def openai_error(message: str, kind: str = "invalid_request_error") -> dict:
    return {"error": {"message": message, "type": kind, "param": None, "code": kind}}


def sent(alibaba, index=0) -> dict:
    return json.loads(alibaba.requests[index].content)


def test_chat_turn_reaches_alibaba_without_the_thinking_budget(alibaba):
    alibaba.script.append(httpx.Response(200, text=chat_stream(*CHAT_CHUNKS),
                                         headers={"content-type": "text/event-stream"}))
    with gateway(alibaba) as client:
        resp = client.post("/v1/chat/completions", json=CHAT_TURN, headers=HARNESS_AUTH)

    assert resp.status_code == 200
    assert resp.text == chat_stream(*CHAT_CHUNKS)  # byte-identical
    assert resp.headers["x-crousty-adjusted"] == "thinking_budget,tool_choice"
    expected = dict(CHAT_TURN)
    del expected["thinking_budget"], expected["tool_choice"]
    assert sent(alibaba) == expected
    request = alibaba.requests[0]
    assert str(request.url) == OPENAI + "/chat/completions"
    assert request.headers["authorization"] == "Bearer sk-sp-harness"


def test_responses_turn_is_sanitized_up_front(alibaba):
    alibaba.script.append(stream_response(*RESPONSES_FRAMES))
    with gateway(alibaba) as client:
        resp = client.post("/v1/responses", json=RESPONSES_TURN, headers=HARNESS_AUTH)

    assert resp.status_code == 200
    assert resp.headers["x-crousty-adjusted"] == "tool_choice,parallel_tool_calls"
    assert resp.text == "".join(f"event: {frame['type']}\ndata: {json.dumps(frame)}\n\n"
                                for frame in RESPONSES_FRAMES)  # byte-identical
    expected = dict(RESPONSES_TURN)
    del expected["tool_choice"], expected["parallel_tool_calls"]
    assert sent(alibaba) == expected
    assert str(alibaba.requests[0].url) == OPENAI + "/responses"
    assert alibaba.requests[0].content == json.dumps(expected, ensure_ascii=False,
                                                    separators=(",", ":")).encode()


def test_responses_turn_without_rejections_passes_through_untouched(alibaba):
    turn = {k: v for k, v in RESPONSES_TURN.items() if k not in ("tool_choice", "parallel_tool_calls")}
    alibaba.script.append(stream_response(*RESPONSES_FRAMES))
    with gateway(alibaba) as client:
        resp = client.post("/v1/responses", json=turn)

    assert resp.status_code == 200
    assert "x-crousty-adjusted" not in resp.headers
    assert sent(alibaba) == turn


def test_stream_failed_rejection_is_healed_before_anything_reaches_the_client(alibaba):
    """Alibaba fails a bad Responses request inside the 200 stream; the gateway reads that first
    event, drops the named fields and retries before forwarding anything."""
    failed = {"type": "response.failed", "response": {
        "id": "resp_x", "status": "failed", "output": [],
        "error": {"code": "InvalidParameter",
                  "message": "<400> InternalError.Algo: auto does not support parameter(s): speed; "
                             "please remove them from your request"}}}
    alibaba.script += [stream_response(failed, *RESPONSES_FRAMES), stream_response(*RESPONSES_FRAMES)]
    with gateway(alibaba) as client:
        resp = client.post("/v1/responses", json=RESPONSES_TURN | {"speed": "fast"})

    assert resp.status_code == 200
    assert resp.headers["x-crousty-healed"] == "speed"
    assert resp.text == "".join(f"event: {frame['type']}\ndata: {json.dumps(frame)}\n\n"
                                for frame in RESPONSES_FRAMES)
    assert len(alibaba.requests) == 2
    assert "speed" not in sent(alibaba, 1)


def test_stream_failure_without_a_removable_field_is_forwarded_as_is(alibaba):
    """A failure the heal loop cannot fix reaches the client exactly as Alibaba sent it."""
    failed = {"type": "response.failed", "response": {
        "id": "resp_x", "status": "failed", "output": [],
        "error": {"code": "InvalidParameter", "message": "Request body format invalid"}}}
    original = stream_response(failed, *RESPONSES_FRAMES)
    alibaba.script.append(original)
    with gateway(alibaba) as client:
        resp = client.post("/v1/responses", json=RESPONSES_TURN)

    assert resp.status_code == 200
    expected = "".join(f"event: {frame['type']}\ndata: {json.dumps(frame)}\n\n"
                       for frame in [failed, *RESPONSES_FRAMES])
    assert resp.text == expected  # byte-identical, failure frame included
    assert len(alibaba.requests) == 1


def test_stream_failed_heal_works_with_crlf_framing(alibaba):
    """SSE frames may end in \\r\\n\\r\\n; the peek must find the event boundary either way."""
    failed = {"type": "response.failed", "response": {
        "id": "resp_x", "status": "failed", "output": [],
        "error": {"code": "InvalidParameter",
                  "message": "auto does not support parameter(s): speed; please remove them"}}}
    crlf = "".join(f"event: {frame['type']}\r\ndata: {json.dumps(frame)}\r\n\r\n"
                   for frame in RESPONSES_FRAMES)
    alibaba.script += [httpx.Response(200, text=f"event: response.failed\r\ndata: {json.dumps(failed)}\r\n\r\n"
                                                + crlf,
                                      headers={"content-type": "text/event-stream"}),
                       stream_response(*RESPONSES_FRAMES)]
    with gateway(alibaba) as client:
        resp = client.post("/v1/responses", json=RESPONSES_TURN | {"speed": "fast"})

    assert resp.status_code == 200
    assert resp.headers["x-crousty-healed"] == "speed"
    # The CRLF failure stream is dropped before reaching the client; the retry's own
    # frames arrive byte-identical (the scripted retry here is LF-framed).
    assert resp.text == "".join(f"event: {frame['type']}\ndata: {json.dumps(frame)}\n\n"
                                for frame in RESPONSES_FRAMES)
    assert "speed" not in sent(alibaba, 1)


# --- first-event inspection (2026-12-01 review fixes) ----------------------------------

def test_upstream_cut_during_the_first_event_is_a_readable_502(alibaba):
    """Nothing has reached the client while the first event is read, so the failure is still a
    status with an error object, never the plain-text 500 of an unguarded read."""
    async def cut_body():
        yield b'event: response.failed\ndata: {"type":"response.fai'
        raise httpx.ReadError("peer closed connection")

    alibaba.handler = lambda request: httpx.Response(200, content=cut_body(),
                                                      headers={"content-type": "text/event-stream"})
    with gateway(alibaba) as client:
        resp = client.post("/v1/responses", json=RESPONSES_TURN)

    assert resp.status_code == 502
    assert resp.headers["content-type"].startswith("application/json")
    assert resp.json() == openai_error("cannot reach the Alibaba endpoint: peer closed connection", "api_error")
    assert resp.headers["x-crousty-adjusted"] == "tool_choice,parallel_tool_calls"


def test_stream_healing_stops_after_three_retries_and_forwards_the_last_stream(alibaba):
    """After three heals the next failed stream is forwarded exactly as it came: nothing an earlier
    attempt had read may be prepended to it, or replace it."""
    def failed(field):
        return {"type": "response.failed", "response": {
            "id": "resp_x", "status": "failed", "output": [],
            "error": {"code": "InvalidParameter",
                      "message": f"auto does not support parameter(s): {field}; "
                                 f"please remove them from your request"}}}

    frames = [failed(field) for field in "abcd"]
    alibaba.script += [stream_response(frame, *RESPONSES_FRAMES) for frame in frames]
    with gateway(alibaba) as client:
        resp = client.post("/v1/responses", json=RESPONSES_TURN | dict.fromkeys("abcd", 1))

    assert resp.status_code == 200
    assert len(alibaba.requests) == 4
    assert resp.headers["x-crousty-healed"] == "a,b,c"
    assert resp.text == "".join(f"event: {frame['type']}\ndata: {json.dumps(frame)}\n\n"
                                for frame in [frames[3], *RESPONSES_FRAMES])


def test_a_responses_stream_is_logged_like_the_other_wires(alibaba, caplog):
    """Every forwarded request leaves a line in the gateway log, on this wire too."""
    alibaba.script.append(stream_response(*RESPONSES_FRAMES))
    with caplog.at_level(logging.INFO, logger="crousty"):
        with gateway(alibaba) as client:
            client.post("/v1/responses", json=RESPONSES_TURN)

    assert "POST responses -> 200" in caplog.text


def test_non_stream_replies_are_forwarded_on_the_openai_wires(alibaba):
    """The JSON (non-SSE) branch of _finish, which a streaming-only smoke never sees."""
    chat_reply = {"id": "chatcmpl-1", "object": "chat.completion", "model": "auto",
                  "choices": [{"index": 0, "message": {"role": "assistant", "content": "blue"},
                               "finish_reason": "stop"}]}
    alibaba.script += [httpx.Response(200, json=chat_reply)]
    with gateway(alibaba) as client:
        resp = client.post("/v1/chat/completions", json=CHAT_TURN | {"stream": False})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
    assert resp.json() == chat_reply
    assert resp.headers["x-crousty-adjusted"] == "thinking_budget,tool_choice"

    responses_reply = {"id": "resp_1", "object": "response", "status": "completed",
                       "output": [{"type": "message", "role": "assistant",
                                   "content": [{"type": "output_text", "text": "blue"}]}]}
    alibaba.script.append(httpx.Response(200, json=responses_reply))
    with gateway(alibaba) as client:
        resp = client.post("/v1/responses", json=RESPONSES_TURN | {"stream": False})

    assert resp.status_code == 200
    assert resp.json() == responses_reply


def test_chat_rejection_is_healed_on_the_openai_wire(alibaba):
    """A field the gateway does not know about: Alibaba names it, the retry omits it."""
    rejected = {"error": {"message": "auto does not support parameter(s): speed; please remove them "
                                     "from your request",
                          "id": "req-2", "type": "invalid_request_error"}}
    alibaba.script += [httpx.Response(400, json=rejected),
                       httpx.Response(200, text=chat_stream(*CHAT_CHUNKS),
                                      headers={"content-type": "text/event-stream"})]
    with gateway(alibaba) as client:
        resp = client.post("/v1/chat/completions", json=CHAT_TURN | {"speed": "fast"})

    assert resp.status_code == 200
    assert resp.headers["x-crousty-healed"] == "speed"
    assert "speed" not in sent(alibaba, 1)


@pytest.mark.parametrize("path, wire", [
    ("/v1/chat/completions", "chat"), ("/chat/completions", "chat"),
    ("/compatible-mode/v1/chat/completions", "chat"),
    ("/v1/responses", "responses"), ("/responses", "responses"), ("/v1/responses/", "responses"),
])
def test_every_base_url_shape_lands_on_the_alibaba_endpoint(alibaba, path, wire):
    alibaba.script.append(stream_response(*RESPONSES_FRAMES))
    with gateway(alibaba) as client:
        resp = client.post(path, json=TURN[wire])

    assert resp.status_code == 200
    endpoint = "chat/completions" if wire == "chat" else "responses"
    assert str(alibaba.requests[0].url) == OPENAI + "/" + endpoint


def test_flat_alibaba_failure_is_resaid_in_openai_style(alibaba):
    alibaba.script.append(httpx.Response(
        400, json={"request_id": "req-3", "code": "InvalidParameter", "message": "Request body format invalid"}))
    with gateway(alibaba) as client:
        resp = client.post("/v1/responses", json=RESPONSES_TURN)

    assert resp.status_code == 400
    assert resp.headers["content-type"].startswith("application/json")
    assert resp.json() == openai_error("Request body format invalid (request_id: req-3)")


def test_openai_shaped_failure_is_kept_verbatim(alibaba):
    """Alibaba's own wording and id, exactly as sent (observed on the Token Plan host, 2026-11)."""
    rejected = {"error": {"message": "No API-key provided.", "id": "41f504c0", "type": "invalid_request_error"}}
    alibaba.script.append(httpx.Response(401, json=rejected))
    with gateway(alibaba) as client:
        resp = client.post("/v1/chat/completions", json=CHAT_TURN)

    assert resp.status_code == 401
    assert resp.json() == rejected


def test_anthropic_shaped_failure_is_resaid_in_openai_style(alibaba):
    anthropic = {"type": "error", "error": {"type": "invalid_request_error", "message": "nope"}}
    alibaba.script.append(httpx.Response(400, json=anthropic))
    with gateway(alibaba) as client:
        resp = client.post("/v1/chat/completions", json=CHAT_TURN)

    assert resp.json() == openai_error("nope")


@pytest.mark.parametrize("wire", ["chat", "responses"])
def test_other_models_pass_through_untouched_on_the_openai_wires(alibaba, wire):
    alibaba.script.append(stream_response(*RESPONSES_FRAMES))
    turn = TURN[wire] | {"model": "qwen3.8-max", "thinking_budget": 1024}
    with gateway(alibaba) as client:
        resp = client.post(f"/v1/{'chat/completions' if wire == 'chat' else 'responses'}", json=turn)

    assert resp.status_code == 200
    assert "x-crousty-adjusted" not in resp.headers
    assert sent(alibaba) == turn


@pytest.mark.parametrize("wire", ["chat", "responses"])
def test_query_string_is_forwarded_on_the_openai_wires(alibaba, wire):
    alibaba.script.append(stream_response(*RESPONSES_FRAMES))
    with gateway(alibaba) as client:
        client.post(f"/v1/{'chat/completions' if wire == 'chat' else 'responses'}?beta=true", json=TURN[wire])

    assert str(alibaba.requests[0].url).endswith("?beta=true")


@pytest.mark.parametrize("path, wire", [("/v1/messages", "messages"), ("/v1/chat/completions", "chat"),
                                        ("/v1/responses", "responses")])
def test_unreachable_alibaba_is_a_readable_502_on_every_wire(alibaba, path, wire):
    def boom(request):
        raise httpx.ConnectError("connection refused")

    alibaba.handler = boom
    turn = TURN.get(wire, {"model": "auto", "max_tokens": 16, "messages": []})
    with gateway(alibaba) as client:
        resp = client.post(path, json=turn)

    assert resp.status_code == 502
    assert resp.headers["content-type"].startswith("application/json")
    message = "cannot reach the Alibaba endpoint: connection refused"
    if wire == "messages":
        assert resp.json() == {"type": "error", "error": {"type": "api_error", "message": message}}
    else:
        assert resp.json() == openai_error(message, "api_error")


@pytest.mark.parametrize("wire", ["chat", "responses"])
def test_stream_cut_is_reported_inside_each_protocol(alibaba, wire):
    """The status is already 200: the failure must arrive in the stream, in the shape the client parses."""
    # What Alibaba managed to send, then how each protocol says "the stream broke".
    cut = {"chat": 'data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"content":"Hi"}}]}\n\n',
           "responses": 'event: response.created\ndata: {"type":"response.created"}\n\n'}
    told = {
        "chat": 'data: {"error":{"message":"cannot reach the Alibaba endpoint: peer closed connection",'
                '"type":"api_error","param":null,"code":"api_error"}}\n\n',
        "responses": 'event: error\ndata: {"type":"error","code":"api_error",'
                     '"message":"cannot reach the Alibaba endpoint: peer closed connection","param":null}\n\n',
    }

    async def cut_body():
        yield cut[wire].encode()
        raise httpx.ReadError("peer closed connection")

    alibaba.handler = lambda request: httpx.Response(
        200, content=cut_body(), headers={"content-type": "text/event-stream"})
    with gateway(alibaba) as client:
        resp = client.post(f"/v1/{'chat/completions' if wire == 'chat' else 'responses'}", json=TURN[wire])

    assert resp.status_code == 200
    assert resp.text == cut[wire] + told[wire]
