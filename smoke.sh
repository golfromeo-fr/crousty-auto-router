#!/usr/bin/env bash
# End-to-end smoke test against a running gateway (./start.sh in another terminal).
#   ./smoke.sh [model]
# Sends a real request on each of the three API styles the gateway speaks, carrying
# what `auto` rejects (tool_choice, a thinking budget), and expects a streamed reply.
# The x-crousty-adjusted / x-crousty-healed lines it prints name what the gateway changed.
# The key only matters when the gateway forwards the harness key (read from /healthz, as .env may
# not hold it); then export it: CROUSTY_API_KEY=sk-sp-... ./smoke.sh
set -euo pipefail
cd "$(dirname "$0")"

BASE=${CROUSTY_SMOKE_BASE:-http://127.0.0.1:8813}
[ -f .env ] && set -a && . ./.env && set +a
MODEL=${1:-auto}

HEADERS=$(mktemp) && REPLY=$(mktemp) && trap 'rm -f "$HEADERS" "$REPLY"' EXIT

echo "== gateway =="
HEALTH=$(curl -s -m 5 "$BASE/healthz") || { echo "no gateway at $BASE (start it with ./start.sh)"; exit 1; }
echo "$HEALTH"
# The key only matters when the gateway forwards the harness's. When it holds its own, /healthz says
# so and whatever is sent here is replaced on the way to Alibaba.
GATEWAY_KEY=$(printf '%s' "$HEALTH" | python3 -c 'import json,sys; print(json.load(sys.stdin)["apiKey"])')
if [ -z "${CROUSTY_API_KEY:-}" ] && [ "$GATEWAY_KEY" != "set on the gateway" ]; then
  echo "set CROUSTY_API_KEY (in .env or the environment): this gateway forwards the harness key"; exit 1
fi
KEY=${CROUSTY_API_KEY:-smoke-placeholder}

# send <style> <path> <body>: shows the status and what the gateway changed; fails unless 200.
send() {
  echo "== POST $2 ($1) =="
  curl -sS -D "$HEADERS" -N -H "x-api-key: $KEY" -H "Authorization: Bearer $KEY" \
    -H "anthropic-version: 2023-06-01" -H "Content-Type: application/json" "$BASE$2" -d "$3" > "$REPLY"
  grep -i -E "^HTTP|x-crousty" "$HEADERS"
  if ! grep -q "^HTTP/[0-9.]* 200" "$HEADERS"; then
    echo "FAIL: upstream rejected the request:"; cat "$REPLY"; exit 1
  fi
}

# Single quotes: an unquoted assignment would lose the JSON's double quotes (bash quote removal).
WEATHER='[{"type":"function","function":{"name":"get_weather","description":"Current weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]'

send "stream, ZCode-shaped" /v1/messages "$(cat <<JSON
{"model":"$MODEL","max_tokens":256,"stream":true,
 "tool_choice":{"type":"auto"},"thinking":{"type":"adaptive"},"output_config":{"effort":"max"},
 "system":[{"type":"text","text":"You are a terse coding agent.","cache_control":{"type":"ephemeral"}}],
 "tools":[{"name":"get_weather","description":"Current weather for a city.",
           "input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}],
 "messages":[{"role":"user","content":"Use get_weather for Paris, then answer in one line."}]}
JSON
)"
python3 - "$REPLY" <<'PY'
import json, sys

events = [json.loads(line[5:]) for line in open(sys.argv[1]) if line.startswith("data:")]
errors = [event for event in events if event.get("type") == "error"]
if errors:
    print("FAIL: stream error:", errors[0]); sys.exit(1)
blocks = {}
for event in events:
    if event["type"] == "content_block_start":
        blocks[event["index"]] = dict(event["content_block"], text="", args="")
    elif event["type"] == "content_block_delta":
        delta = event["delta"]
        if delta["type"] == "text_delta":
            blocks[event["index"]]["text"] += delta["text"]
        elif delta["type"] == "thinking_delta":
            blocks[event["index"]]["thinking"] += delta["thinking"]
        elif delta["type"] == "input_json_delta":
            blocks[event["index"]]["args"] += delta["partial_json"]
if not blocks:
    print("FAIL: empty reply"); sys.exit(1)
for block in blocks.values():
    if block["type"] == "tool_use":
        print(f"tool_use {block['name']} {block['args']}")
    elif block["type"] == "text":
        print("text:", block["text"].strip()[:200])
    else:
        print(f"{block['type']}: {len(block.get('thinking', ''))} chars")
print("SMOKE OK")
PY

send "stream, OpenAI-shaped" /v1/chat/completions "$(cat <<JSON
{"model":"$MODEL","stream":true,"max_tokens":256,"tool_choice":"auto","thinking_budget":1024,
 "messages":[{"role":"system","content":"You are a terse coding agent."},
             {"role":"user","content":"Use get_weather for Paris, then answer in one line."}],
 "tools":$WEATHER}
JSON
)"
python3 - "$REPLY" <<'PY'
import json, sys

chunks = [json.loads(line[5:]) for line in open(sys.argv[1])
          if line.startswith("data:") and "[DONE]" not in line]
errors = [chunk["error"] for chunk in chunks if chunk.get("error")]
if errors:
    print("FAIL: stream error:", errors[0]); sys.exit(1)
text, calls = "", []
for chunk in chunks:
    for choice in chunk.get("choices", []):
        delta = choice.get("delta", {})
        text += delta.get("content") or ""
        calls += [call["function"]["name"] for call in delta.get("tool_calls", []) if call["function"].get("name")]
if not text.strip() and not calls:
    print("FAIL: empty reply"); sys.exit(1)
for call in dict.fromkeys(calls):
    print(f"tool_call {call}")
print("text:", text.strip()[:200])
print("SMOKE OK")
PY

send "non-stream, OpenAI-shaped" /v1/chat/completions "$(cat <<JSON
{"model":"$MODEL","stream":false,"max_tokens":64,"tool_choice":"auto","thinking_budget":1024,
 "messages":[{"role":"user","content":"Answer with one word: the sky on a clear day is what color?"}],
 "tools":$WEATHER}
JSON
)"
python3 - "$REPLY" <<'PY'
import json, sys

reply = json.load(open(sys.argv[1]))
if "error" in reply:
    print("FAIL: error object:", reply["error"]); sys.exit(1)
choices = reply.get("choices") or []
if not choices:
    print("FAIL: no choices in:", json.dumps(reply)[:200]); sys.exit(1)
message = choices[0].get("message", {})
for call in dict.fromkeys(c["function"]["name"] for c in message.get("tool_calls", [])):
    print(f"tool_call {call}")
print("text:", (message.get("content") or "").strip()[:200])
print("SMOKE OK")
PY

send "stream, Codex-shaped" /v1/responses "$(cat <<JSON
{"model":"$MODEL","stream":true,"store":false,"max_output_tokens":256,
 "instructions":"You are a terse coding agent.",
 "input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"Use get_weather for Paris, then answer in one line."}]}],
 "tools":[{"type":"function","name":"get_weather","description":"Current weather for a city.",
           "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]},"strict":false}],
 "tool_choice":"auto","parallel_tool_calls":false,"reasoning":{"effort":"medium","summary":"auto"}}
JSON
)"
python3 - "$REPLY" <<'PY'
import json, sys

events = [json.loads(line[5:]) for line in open(sys.argv[1]) if line.startswith("data:")]
failed = [event for event in events if event.get("type") in ("error", "response.failed")]
if failed:
    print("FAIL: stream error:", json.dumps(failed[0])[:400]); sys.exit(1)
if not any(event.get("type") == "response.completed" for event in events):
    print("FAIL: stream ended without response.completed:", [event.get("type") for event in events]); sys.exit(1)
text = "".join(event.get("delta", "") for event in events if event["type"] == "response.output_text.delta")
calls = [event["item"]["name"] for event in events
         if event["type"] == "response.output_item.done" and event["item"].get("type") == "function_call"]
if not text.strip() and not calls:
    print("FAIL: empty reply"); sys.exit(1)
for call in calls:
    print(f"function_call {call}")
print("text:", text.strip()[:200])
print("SMOKE OK")
PY
