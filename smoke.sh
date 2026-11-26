#!/usr/bin/env bash
# End-to-end smoke test against a running gateway (./start.sh in another terminal).
#   ./smoke.sh [model]
# Sends a real ZCode-shaped request (tool_choice + adaptive thinking, which `auto`
# rejects on its own) and expects a streamed reply.
# The key only matters when the gateway forwards the harness key (no CROUSTY_API_KEY
# in .env); then export it: CROUSTY_API_KEY=sk-sp-... ./smoke.sh
set -euo pipefail
cd "$(dirname "$0")"

BASE=${CROUSTY_SMOKE_BASE:-http://127.0.0.1:8813}
[ -f .env ] && set -a && . ./.env && set +a
MODEL=${1:-auto}
[ -n "${CROUSTY_API_KEY:-}" ] || { echo "set CROUSTY_API_KEY (in .env or the environment) when the gateway forwards the harness key"; exit 1; }
KEY=$CROUSTY_API_KEY

echo "== gateway =="
curl -s "$BASE/healthz"; echo

echo "== POST /v1/messages (stream, ZCode-shaped) =="
BODY=$(cat <<JSON
{"model":"$MODEL","max_tokens":256,"stream":true,
 "tool_choice":{"type":"auto"},"thinking":{"type":"adaptive"},"output_config":{"effort":"max"},
 "system":[{"type":"text","text":"You are a terse coding agent.","cache_control":{"type":"ephemeral"}}],
 "tools":[{"name":"get_weather","description":"Current weather for a city.",
           "input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}],
 "messages":[{"role":"user","content":"Use get_weather for Paris, then answer in one line."}]}
JSON
)
HEADERS=$(mktemp) && REPLY=$(mktemp) && trap 'rm -f "$HEADERS" "$REPLY"' EXIT
curl -sS -D "$HEADERS" -N -H "x-api-key: $KEY" -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" "$BASE/v1/messages" -d "$BODY" > "$REPLY"
grep -i -E "^HTTP|x-crousty" "$HEADERS"

if ! grep -q "^HTTP/[0-9.]* 200" "$HEADERS"; then
  echo "FAIL: upstream rejected the request:"; cat "$REPLY"; exit 1
fi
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
