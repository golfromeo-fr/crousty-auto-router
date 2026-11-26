"""Make a harness request acceptable to Alibaba's `auto` router model.

`auto` picks an underlying model for every request, so Alibaba rejects the
parameters that only make sense for one fixed model: tool_choice, a thinking
budget, top_p and stop_sequences. It answers 400 "auto does not support
parameter(s): X; please remove them from your request", and rejects
output_config.effort values outside VALID_EFFORTS.
"""
from __future__ import annotations

VALID_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_REJECTED = ("tool_choice", "top_p", "stop_sequences", "thinking.budget_tokens")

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


def drop_fields(body: dict, paths: list[str]) -> list[str]:
    """Remove dotted paths (resolving Alibaba's aliases) from `body`.

    A thinking object left without its budget turns adaptive, which `auto`
    accepts. Returns the fields that were actually removed.
    """
    removed = []
    for path in paths:
        keys = ALIASES.get(path, path).split(".")
        if _remove(body, keys):
            removed.append(".".join(keys))
    thinking = body.get("thinking")
    if "thinking.budget_tokens" in removed and isinstance(thinking, dict) and thinking.get("type") == "enabled":
        thinking["type"] = "adaptive"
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
