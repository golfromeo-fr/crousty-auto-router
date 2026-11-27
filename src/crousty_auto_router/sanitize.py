"""Make a harness request acceptable to Alibaba's `auto` router model.

`auto` picks an underlying model for every request, so Alibaba rejects the
parameters that only make sense for one fixed model. On the Anthropic wire it
answers 400 "auto does not support parameter(s): X; please remove them from
your request", and rejects output_config.effort values outside VALID_EFFORTS.
On the OpenAI-compatible wires (Chat Completions, Responses) the documented
rejection is the thinking budget, a plain `thinking_budget` field there.
"""
from __future__ import annotations

VALID_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_REJECTED = ("tool_choice", "top_p", "stop_sequences", "thinking.budget_tokens")
# Live-probed 2026-11-27 through the gateway: on the OpenAI wires `auto` rejects tool_choice
# as well (Alibaba documents only the thinking budget there), and on Responses it also
# rejects parallel_tool_calls — delivered as a `response.failed` frame in a 200 stream.
_CHAT_REJECTED = ("thinking_budget", "tool_choice")
_RESPONSES_REJECTED = ("tool_choice", "parallel_tool_calls")

# Names Alibaba uses in its error message for fields that live elsewhere in the body.
ALIASES = {"thinking_budget": "thinking.budget_tokens", "stop": "stop_sequences"}


def sanitize_router_request(body: dict) -> list[str]:
    """Drop what `auto` rejects, in place. Returns the fields it changed."""
    changed = drop_fields(body, list(_REJECTED))
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") not in ("adaptive", "enabled", "disabled"):
        body["thinking"] = {"type": "disabled" if thinking.get("type") in ("none", "off") else "adaptive"}
        changed.append("thinking.type")
    output_config = body.get("output_config")
    if isinstance(output_config, dict) and output_config.get("effort") not in VALID_EFFORTS:
        changed += drop_fields(body, ["output_config.effort"])
    return changed


def sanitize_chat_request(body: dict) -> list[str]:
    """Chat Completions wire: the fields `auto` rejects there, all top-level."""
    return drop_openai_fields(body, list(_CHAT_REJECTED))


def sanitize_responses_request(body: dict) -> list[str]:
    """Responses wire: same plus parallel_tool_calls; the heal loop covers the rest."""
    return drop_openai_fields(body, list(_RESPONSES_REJECTED))


def drop_fields(body: dict, paths: list[str]) -> list[str]:
    """Anthropic wire: remove dotted paths, resolving Alibaba's aliases.

    A thinking object left without its budget turns adaptive, which `auto`
    accepts. Returns the fields that were actually removed.
    """
    removed = _drop(body, paths, ALIASES)
    thinking = body.get("thinking")
    if "thinking.budget_tokens" in removed and isinstance(thinking, dict) and thinking.get("type") == "enabled":
        thinking["type"] = "adaptive"
    return removed


def drop_openai_fields(body: dict, paths: list[str]) -> list[str]:
    """OpenAI wires: fields are named as sent, and nothing needs rewriting once one is gone."""
    return _drop(body, paths, {})


def _drop(body: dict, paths: list[str], aliases: dict[str, str]) -> list[str]:
    removed = []
    for path in paths:
        keys = aliases.get(path, path).split(".")
        if _remove(body, keys):
            removed.append(".".join(keys))
    return removed


def _remove(container: object, keys: list[str]) -> bool:
    if not isinstance(container, dict) or keys[0] not in container:
        return False
    if len(keys) == 1:
        del container[keys[0]]
        return True
    removed = _remove(container[keys[0]], keys[1:])
    # An object emptied this way (output_config: {}) is itself rejected.
    if removed and container[keys[0]] == {}:
        del container[keys[0]]
    return removed
