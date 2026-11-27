import copy

from conftest import zcode_turn
from crousty_auto_router import sanitize


def test_strips_what_auto_rejects_and_keeps_the_rest():
    body = zcode_turn() | {"top_p": 0.9, "stop_sequences": ["END"], "temperature": 0.7}

    assert sanitize.sanitize_router_request(body) == ["tool_choice", "top_p", "stop_sequences"]

    expected = zcode_turn() | {"temperature": 0.7}
    del expected["tool_choice"]
    assert body == expected


def test_thinking_budget_becomes_adaptive():
    body = acceptable_turn() | {"thinking": {"type": "enabled", "budget_tokens": 32000}}
    assert sanitize.sanitize_router_request(body) == ["thinking.budget_tokens"]
    assert body["thinking"] == {"type": "adaptive"}


def test_unknown_thinking_type_becomes_a_supported_one():
    for sent, expected in [("max", "adaptive"), ("none", "disabled")]:
        body = acceptable_turn() | {"thinking": {"type": sent}}
        assert sanitize.sanitize_router_request(body) == ["thinking.type"]
        assert body["thinking"] == {"type": expected}


def test_effort_outside_alibaba_values_is_dropped():
    body = acceptable_turn() | {"output_config": {"effort": "adaptive"}}
    assert sanitize.sanitize_router_request(body) == ["output_config.effort"]
    assert "output_config" not in body  # an emptied object is rejected too

    body = acceptable_turn() | {"output_config": {"effort": "adaptive", "format": {"type": "json_schema"}}}
    sanitize.sanitize_router_request(body)
    assert body["output_config"] == {"format": {"type": "json_schema"}}


def test_acceptable_request_is_left_alone():
    body = acceptable_turn()
    before = copy.deepcopy(body)
    assert sanitize.sanitize_router_request(body) == []
    assert body == before


def test_drop_fields_resolves_the_names_alibaba_uses():
    body = acceptable_turn() | {"stop_sequences": ["END"], "output_config": {"effort": "adaptive"}}
    removed = sanitize.drop_fields(body, ["stop", "thinking_budget", "output_config.effort"])
    assert removed == ["stop_sequences", "output_config.effort"]
    assert "stop_sequences" not in body and "output_config" not in body


def test_drop_fields_turns_a_budgetless_enabled_thinking_adaptive():
    body = acceptable_turn() | {"thinking": {"type": "enabled", "budget_tokens": 2048}}
    assert sanitize.drop_fields(body, ["thinking_budget"]) == ["thinking.budget_tokens"]
    assert body["thinking"] == {"type": "adaptive"}


def test_chat_wire_strips_the_live_probed_rejections():
    body = {"thinking_budget": 2048, "tool_choice": "auto", "reasoning_effort": "high"}

    assert sanitize.sanitize_chat_request(body) == ["thinking_budget", "tool_choice"]
    assert body == {"reasoning_effort": "high"}


def test_openai_fields_are_dropped_under_their_own_names():
    """No Anthropic alias on the OpenAI wires: `stop` and `thinking_budget` are real fields there."""
    body = {"thinking_budget": 2048, "stop": ["END"], "reasoning": {"effort": "high"}}

    assert sanitize.drop_openai_fields(body, ["thinking_budget", "stop", "reasoning.effort"]) == [
        "thinking_budget", "stop", "reasoning.effort"]
    assert body == {}


def test_responses_wire_strips_tool_choice_and_parallel_tool_calls():
    body = {"tool_choice": "auto", "parallel_tool_calls": False, "reasoning": {"effort": "medium"}}

    assert sanitize.sanitize_responses_request(body) == ["tool_choice", "parallel_tool_calls"]
    assert body == {"reasoning": {"effort": "medium"}}


def acceptable_turn() -> dict:
    """A ZCode turn that only differs from the real one by what it already lacks: tool_choice."""
    body = zcode_turn()
    del body["tool_choice"]
    return body
