"""The gateway end to end, against the scripted Alibaba."""
import json

import httpx
import pytest

from conftest import gateway, sse, sse_error, stream_response, zcode_turn

MESSAGES = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/apps/anthropic/v1/messages"
HARNESS_AUTH = {"x-api-key": "sk-sp-harness", "authorization": "Bearer sk-sp-harness",
                "anthropic-version": "2023-06-01"}

ZCODE_TURN = zcode_turn()  # the exact shape ZCode 4.0.0 sent when it failed on 2026-11-24
REPLY = [
    {"type": "message_start", "message": {
        "id": "msg_1", "model": "auto", "usage": {"input_tokens": 85, "output_tokens": 0}}},
    {"type": "content_block_start", "index": 0,
     "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
    {"type": "content_block_delta", "index": 0,
     "delta": {"type": "thinking_delta", "thinking": "Let me look."}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": ""}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "stop_reason": "end_turn", "usage": {"output_tokens": 12}},
    {"type": "message_stop"},
]


def sent(alibaba, index=0) -> dict:
    return json.loads(alibaba.requests[index].content)


def test_zcode_turn_reaches_alibaba_without_tool_choice(alibaba):
    alibaba.script.append(stream_response(*REPLY))
    with gateway(alibaba) as client:
        resp = client.post("/v1/messages", json=ZCODE_TURN, headers=HARNESS_AUTH)

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.text == sse(*REPLY)  # byte-identical
    assert resp.headers["x-crousty-adjusted"] == "tool_choice"

    request = alibaba.requests[0]
    assert str(request.url) == MESSAGES
    expected = ZCODE_TURN.copy()
    del expected["tool_choice"]
    assert sent(alibaba) == expected
    # No key on the gateway: the harness's own key and protocol headers go through.
    assert request.headers["x-api-key"] == "sk-sp-harness"
    assert request.headers["authorization"] == "Bearer sk-sp-harness"
    assert request.headers["anthropic-version"] == "2023-06-01"


def test_key_set_on_the_gateway_replaces_the_harness_key(alibaba):
    alibaba.script.append(stream_response(*REPLY))
    with gateway(alibaba, api_key="sk-sp-gateway") as client:
        client.post("/v1/messages", json=ZCODE_TURN, headers=HARNESS_AUTH)

    headers = alibaba.requests[0].headers
    assert headers["x-api-key"] == "sk-sp-gateway"
    assert headers["authorization"] == "Bearer sk-sp-gateway"


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/", "/messages", "/apps/anthropic/v1/messages"])
def test_every_base_url_shape_lands_on_v1_messages(alibaba, path):
    alibaba.script.append(stream_response(*REPLY))
    with gateway(alibaba) as client:
        resp = client.post(path, json=ZCODE_TURN)

    assert resp.status_code == 200
    assert str(alibaba.requests[0].url) == MESSAGES


def test_other_models_pass_through_untouched(alibaba):
    alibaba.script.append(stream_response(*REPLY))
    turn = ZCODE_TURN | {"model": "qwen3.8-max", "top_p": 0.9}
    with gateway(alibaba) as client:
        resp = client.post("/v1/messages", json=turn)

    assert resp.status_code == 200
    assert "x-crousty-adjusted" not in resp.headers
    assert sent(alibaba) == turn


def test_non_stream_reply_is_forwarded(alibaba):
    reply = {"id": "msg_1", "type": "message", "role": "assistant", "model": "auto",
             "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
             "usage": {"input_tokens": 5, "output_tokens": 2}}
    alibaba.script.append(httpx.Response(200, json=reply, headers={"x-request-id": "req-9"}))
    with gateway(alibaba) as client:
        resp = client.post("/v1/messages", json=ZCODE_TURN | {"stream": False})

    assert resp.status_code == 200
    assert resp.json() == reply
    assert resp.headers["x-request-id"] == "req-9"


def test_sse_framed_400_becomes_a_readable_anthropic_error(alibaba):
    alibaba.script.append(sse_error("Request body format invalid"))
    turn = ZCODE_TURN | {"model": "qwen3.8-max"}
    with gateway(alibaba) as client:
        resp = client.post("/v1/messages", json=turn)

    assert resp.status_code == 400
    assert resp.headers["content-type"].startswith("application/json")
    assert resp.json() == {"type": "error", "error": {
        "type": "invalid_request_error", "message": "Request body format invalid (request_id: req-1)"}}


def test_upstream_outage_keeps_its_status_and_becomes_readable(alibaba):
    alibaba.script.append(httpx.Response(503, text="<html>busy</html>", headers={"retry-after": "3"}))
    with gateway(alibaba) as client:
        resp = client.post("/v1/messages", json=ZCODE_TURN)

    assert resp.status_code == 503
    assert resp.headers["retry-after"] == "3"
    assert resp.json()["error"] == {"type": "api_error", "message": "<html>busy</html>"}


def test_unknown_rejection_is_healed_by_retrying_without_the_field(alibaba):
    """A parameter the gateway does not know about: Alibaba names it, the retry omits it."""
    alibaba.script += [sse_error("auto does not support parameter(s): speed; please remove them from your request"),
                       stream_response(*REPLY)]
    with gateway(alibaba) as client:
        resp = client.post("/v1/messages", json=ZCODE_TURN | {"speed": "fast"})

    assert resp.status_code == 200
    assert resp.headers["x-crousty-healed"] == "speed"
    assert "speed" in sent(alibaba) and "tool_choice" not in sent(alibaba)  # static sanitize came first
    assert "speed" not in sent(alibaba, 1)


@pytest.mark.parametrize("field, value, message, healed_value", [
    ("thinking", {"type": "enabled", "budget_tokens": 2048},
     "qwen3.8-max does not support parameter(s): thinking_budget; please remove them from your request",
     {"type": "adaptive"}),
    ("output_config", {"effort": "adaptive"},
     "Invalid value 'adaptive' for output_config.effort. Supported values are: low, medium, high, xhigh, max.",
     None),
], ids=["thinking-budget", "bad-effort"])
def test_documented_rejections_are_healed_for_other_models_too(alibaba, field, value, message, healed_value):
    """The static rules target router models; the retry covers any model naming the same fields."""
    alibaba.script += [sse_error(message), stream_response(*REPLY)]
    with gateway(alibaba) as client:
        resp = client.post("/v1/messages", json=ZCODE_TURN | {"model": "qwen3.8-max", field: value})

    assert resp.status_code == 200
    healed = sent(alibaba, 1)
    if healed_value is None:
        assert field not in healed
    else:
        assert healed[field] == healed_value


def test_healing_stops_after_three_retries(alibaba):
    for field in "abcd":
        alibaba.script.append(sse_error(
            f"auto does not support parameter(s): {field}; please remove them from your request"))
    with gateway(alibaba) as client:
        resp = client.post("/v1/messages", json=ZCODE_TURN | dict.fromkeys("abcd", 1))

    assert resp.status_code == 400
    assert len(alibaba.requests) == 4
    assert resp.json()["error"]["message"].startswith("auto does not support parameter(s): d")


def test_other_paths_are_forwarded_to_the_same_alibaba_path(alibaba):
    alibaba.script.append(httpx.Response(200, json={"input_tokens": 42}))
    with gateway(alibaba) as client:
        resp = client.post("/v1/messages/count_tokens", json={"model": "auto", "messages": []})

    assert resp.json() == {"input_tokens": 42}
    assert str(alibaba.requests[0].url) == MESSAGES.replace("/messages", "/messages/count_tokens")


def test_healthz_shows_the_setup_without_secrets(alibaba):
    with gateway(alibaba, api_key="sk-sp-secret") as client:
        info = client.get("/healthz").json()
        assert client.get("/").json() == info

    assert info["baseUrl"] == "http://127.0.0.1:8813"
    assert info["models"] == ["auto"]
    assert "sk-sp-secret" not in json.dumps(info)


def test_model_list_names_the_models_this_gateway_routes(alibaba):
    with gateway(alibaba, router_models=frozenset({"auto", "second"})) as client:
        resp = client.get("/v1/models")

    assert resp.json()["data"] == [{"id": "auto", "object": "model", "owned_by": "alibaba"},
                                   {"id": "second", "object": "model", "owned_by": "alibaba"}]
    assert alibaba.requests == []  # answered by the gateway, not Alibaba


# --- transport failures (2026-11-25 review fixes) --------------------------------------

def test_connect_error_becomes_a_readable_502(alibaba):
    """A dead or unreachable Alibaba must not reach the harness as an opaque plain-text 500."""
    def boom(request):
        raise httpx.ConnectError("connection refused")

    alibaba.handler = boom  # the scripted queue is bypassed; MockTransport never touches the net
    with gateway(alibaba) as client:
        resp = client.post("/v1/messages", json=ZCODE_TURN)

    assert resp.status_code == 502
    assert resp.json() == {"type": "error", "error": {
        "type": "api_error",
        "message": "cannot reach the Alibaba endpoint: connection refused"}}


def test_generic_route_connect_error_also_readable(alibaba):
    def boom(request):
        raise httpx.ConnectError("refused")

    alibaba.handler = boom
    with gateway(alibaba) as client:
        resp = client.post("/v1/messages/count_tokens", json=ZCODE_TURN)

    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "api_error"


def test_stream_cut_reports_the_failure_inside_the_protocol(alibaba):
    """Once a stream started (status 200), the failure is delivered as an SSE error frame."""
    async def cut_body():
        yield sse({"type": "message_start",
                   "message": {"id": "m", "model": "auto", "usage": {"input_tokens": 5}}}).encode()
        raise httpx.ReadError("peer closed connection")

    def handler(request):
        return httpx.Response(200, content=cut_body(),
                              headers={"content-type": "text/event-stream"})

    alibaba.handler = handler
    with gateway(alibaba) as client:
        resp = client.post("/v1/messages", json=ZCODE_TURN)

    assert resp.status_code == 200
    assert 'event: error' in resp.text
    frame = json.loads(resp.text.split("event: error\ndata: ")[1].strip())
    assert frame["error"]["type"] == "api_error"
    assert "peer closed connection" in frame["error"]["message"]


# --- routing (2026-11-25 review fixes) ---------------------------------------------------

def test_query_string_is_forwarded(alibaba):
    alibaba.script.append(stream_response(*REPLY))
    with gateway(alibaba) as client:
        client.post("/v1/messages?beta=true&x=1", json=ZCODE_TURN)

    assert str(alibaba.requests[0].url).startswith(MESSAGES + "?beta=true&x=1")


def test_mirrored_root_count_tokens_is_not_duplicated(alibaba):
    """A harness that mirrors Alibaba's own root must not stack it twice on non-messages paths."""
    alibaba.script.append(httpx.Response(200, json={"input_tokens": 3}))
    with gateway(alibaba) as client:
        resp = client.post("/apps/anthropic/v1/messages/count_tokens", json=ZCODE_TURN)

    assert resp.status_code == 200
    url = str(alibaba.requests[0].url)
    assert url == "https://token-plan.ap-southeast-1.maas.aliyuncs.com/apps/anthropic" \
                  "/v1/messages/count_tokens"


def test_heal_budget_counts_attempts_not_fields(alibaba):
    """One 400 naming three fields costs one attempt, leaving budget for what comes after."""
    three = sse_error("auto does not support parameter(s): aa, bb, cc; please remove them")
    one = sse_error("auto does not support parameter(s): dd; please remove them")
    alibaba.script += [three, one, stream_response(*REPLY)]
    with gateway(alibaba) as client:
        resp = client.post("/v1/messages", json=ZCODE_TURN | {"aa": 1, "bb": 2, "cc": 3, "dd": 4})

    assert resp.status_code == 200
    assert len(alibaba.requests) == 3  # fields would have stopped it at 2
    assert resp.headers["x-crousty-healed"] == "aa,bb,cc,dd"
    assert not any(field in sent(alibaba, 2) for field in ("aa", "bb", "cc", "dd"))


# --- repeated headers, unreadable base URL, healthz shapes (2026-12-01 review fixes) ------

def test_a_header_sent_on_several_lines_is_joined(alibaba):
    """HTTP combines repeated field lines; keeping only the last would drop the first betas."""
    alibaba.script.append(stream_response(*REPLY))
    with gateway(alibaba) as client:
        client.post("/v1/messages", json=ZCODE_TURN,
                    headers=[("anthropic-beta", "first-1"), ("anthropic-beta", "second-2")])

    assert alibaba.requests[0].headers.get_list("anthropic-beta") == ["first-1, second-2"]


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
def test_a_base_url_that_does_not_parse_is_a_readable_502(alibaba, path):
    """httpx.InvalidURL is not an HTTPError: ungated, it would reach the harness as a plain-text 500."""
    with gateway(alibaba, base_url="https://example.test:port/apps/anthropic") as client:
        resp = client.post(path, json=ZCODE_TURN)

    assert resp.status_code == 502
    assert resp.headers["content-type"].startswith("application/json")
    assert resp.json()["error"]["type"] == "api_error"


@pytest.mark.parametrize("path", ["/healthz/", "/v1/healthz"])
def test_healthz_is_answered_under_every_shape(alibaba, path):
    """A trailing slash, or a harness whose base URL carries /v1: never forwarded, never counted."""
    with gateway(alibaba) as client:
        info = client.get(path).json()

    assert info["baseUrl"] == "http://127.0.0.1:8813"
    assert info["counters"]["requests"] == 0
    assert alibaba.requests == []
