# crousty-auto-router

Local gateway for Alibaba Cloud Model Studio's `auto` model. Point a harness (ZCode, Claude
Code, Qwen Code, Codex, Cline...) at it and `auto` behaves like any other model. Stack and
layout follow [crispy-copilot-gateway](https://github.com/golfromeo-fr/crispy-copilot-gateway): Python,
FastAPI, httpx.

The gateway speaks the three API styles such tools use. Each request goes to Alibaba's matching
endpoint and the reply comes back in the same style:

| On the gateway | At Alibaba | Spoken by |
| --- | --- | --- |
| `POST /v1/messages` | `/apps/anthropic/v1/messages` | ZCode, Claude Code, Qwen Code |
| `POST /v1/chat/completions` | `/compatible-mode/v1/chat/completions` | Cline, OpenCode, anything built on an OpenAI SDK |
| `POST /v1/responses` | `/compatible-mode/v1/responses` | Codex: Responses is the only wire it speaks |

## Why `auto` fails in ZCode

`auto` picks an underlying model for every request, so Alibaba rejects the parameters that
presume one fixed model. ZCode sends `tool_choice` on every chat turn, Alibaba answers 400,
and because that 400 is an SSE frame instead of JSON, ZCode shows an empty reply.

Probed against `token-plan.ap-southeast-1.maas.aliyuncs.com` (November 2026, through the
gateway; `./smoke.sh` replays all of it):

| Parameter | On `auto` |
| --- | --- |
| `tool_choice` | rejected, in every form, on **all three wires** - the tools themselves work |
| `thinking.budget_tokens` / `thinking_budget` | rejected on their respective wires; `thinking: {"type": "adaptive"}` is accepted |
| `parallel_tool_calls` | rejected on the Responses wire only |
| `output_config.effort` | `low`, `medium`, `high`, `xhigh`, `max` only (`adaptive` and `none` are 400s) |
| `top_p`, `stop_sequences` | rejected |
| `temperature`, `top_k`, `cache_control`, `metadata`, `context_management` | accepted |

Wire quirks the gateway handles: Alibaba answers a rejected request with an SSE-framed 400 on
the Anthropic wire, a JSON 400 on the Chat Completions wire, and — on the Responses wire — a
`response.failed` frame inside a 200 stream, which the gateway reads and heals before any byte
reaches the client.

## What the gateway does

1. **Sanitizes router-model requests** (`auto` by default), on whichever style they arrive:
   the parameters Alibaba rejects there (see the table above). Everything else is kept,
   including `thinking: adaptive` and the effort level. One rewrite instead of a removal:
   a `thinking.type` outside `adaptive`/`enabled`/`disabled` becomes `adaptive` (or
   `disabled` for `none`/`off`), because an emptied `thinking` object is rejected as well.
2. **Heals unknown rejections**: if Alibaba still names a parameter it will not take, that
   field is removed and the request is retried (at most 3 times) — on a 400 on any wire, and
   inside a `response.failed` stream frame on the Responses wire. This covers parameters a
   harness starts sending later.
3. **Makes errors readable**: upstream failures are re-sent as error objects of the client's
   own API style, so the harness shows Alibaba's message and `request_id` instead of an empty
   reply. An unreachable upstream (gateway starting before the network is up, Alibaba outage, DNS) is a
   502 too, never a bare exception. If the stream breaks after it started, the failure is
   delivered inside the stream, in the style the client parses.

Successful replies are forwarded byte-identical, streams included. Other models
(`qwen3.8-max`...) are never sanitized up front, so one provider can serve the whole Alibaba
list; healing still applies to them when Alibaba names a field.
The response carries `x-crousty-adjusted` and `x-crousty-healed` headers naming what the
gateway changed.

## Quickstart

```bash
./start.sh          # first run creates .venv; serves http://127.0.0.1:8813
./smoke.sh          # with the gateway running: sends a real `auto` request on each of the three styles
```

`./smoke.sh` reads `.env`. When the key stays in the harness (option A below), export it first,
`CROUSTY_API_KEY=sk-sp-... ./smoke.sh`; when the gateway holds the key, it needs none.

Configuration is optional. Copy `.env.example` to `.env` to change anything (`.env` is read by
`./start.sh` and `./smoke.sh`; a directly launched `crousty` takes only its environment):

| Variable | Default | |
| --- | --- | --- |
| `CROUSTY_API_KEY` | empty | Alibaba key (`sk-sp-...`). Empty = forward the key the harness sends. |
| `CROUSTY_BASE_URL` | `https://token-plan.ap-southeast-1.maas.aliyuncs.com/apps/anthropic` | Anthropic-compatible endpoint. |
| `CROUSTY_OPENAI_BASE_URL` | `https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1` | OpenAI-compatible endpoint (Chat Completions and Responses). |
| `CROUSTY_ROUTER_MODELS` | `auto` | Comma-separated models to sanitize. |
| `CROUSTY_HOST`, `CROUSTY_PORT` | `127.0.0.1`, `8813` | |
| `CROUSTY_IDLE_EXIT` | `0` | Minutes without any request arriving or still streaming before the gateway shuts down gracefully (`0` = never). `--idle-exit` overrides. |

## Connect ZCode

ZCode needs two things from a provider: an Anthropic-Messages base URL and an API key. The
gateway can supply either.

**Option A - the key stays in ZCode (nothing to configure in the gateway).** In the ZCode
provider settings (desktop: provider settings, CLI: the provider block of the config), point
the Alibaba provider at the gateway instead of Alibaba:

```
base URL: http://127.0.0.1:8813
API key:  unchanged (the gateway forwards it)
```

**Option B - the key stays in the gateway.** Put it in `.env` (`CROUSTY_API_KEY=sk-sp-...`),
then point ZCode at the gateway with any placeholder key.

Either way the base URL may be `http://127.0.0.1:8813` or `http://127.0.0.1:8813/v1`: ZCode
appends `/v1/messages` itself, and the gateway accepts both shapes. `http://127.0.0.1:8813/healthz`
shows what the gateway is set to, its version and request counters (without secrets).

For an extension that spawns the gateway itself, start it with `--idle-exit 15` (or
`CROUSTY_IDLE_EXIT=15`): the harness's `/healthz` polls count as activity and keep it alive,
and so does a request that is still streaming; once the harness is gone the gateway shuts down
gracefully on its own — in-flight requests finish first.

## Connect an OpenAI-compatible tool

Same idea with the base URL `http://127.0.0.1:8813/v1` (tools append `/chat/completions`
themselves), the Alibaba key as the API key, and `auto` as the model. What Alibaba rejects for
`auto` on this wire is removed the same way, and errors come back as OpenAI-style error
objects. `GET /v1/models` lists the router models.

## Connect Codex

Codex CLI speaks only the OpenAI Responses API now (its `wire_api` accepts the single value
`responses`), and Alibaba serves that API natively at `/compatible-mode/v1/responses`, so the
gateway forwards Codex requests the same way. In `~/.codex/config.toml`:

```toml
model_provider = "crousty"
model = "auto"

[model_providers.crousty]
name = "crousty (Alibaba auto)"
base_url = "http://127.0.0.1:8813/v1"
env_key = "CROUSTY_CODEX_KEY"
```

with `export CROUSTY_CODEX_KEY=sk-sp-...` in the shell that launches Codex. `base_url` works with
or without the `/v1` — Codex requests `<base>/responses`, and the gateway routes any path ending
in `/responses`. `tool_choice` and `parallel_tool_calls` are stripped up front (both are
live-probed rejections on this wire); anything else Alibaba names is healed. `./smoke.sh`'s
Codex-shaped request passed live against `auto` (November 2026). Two Codex behaviours worth
knowing (from its current source): it may first probe Responses-over-WebSocket, which the
gateway does not proxy — the failed upgrade makes it fall back to plain HTTP streaming; and some
versions probe the catalog-shaped `GET /models?client_version=...` that this gateway does not
serve (its `/v1/models` answers the public list shape), which is why naming `model = "auto"`
explicitly matters.

## Verified

Live against the user's Alibaba Token Plan, November 2026:

- ZCode 4.0.0's own failing request (replayed from `~/.zcode/cli/rollout/`, 15 messages, 11
  tools, `tool_choice`, `output_config.effort: max`, 18.6k input tokens) went through the
  gateway: HTTP 200 with a real answer, where the same request to Alibaba gives an empty reply.
- A full ZCode turn through the gateway: `tool_use` -> tool result -> final answer, three
  requests, all 200, 41 tools, ~15k tokens per turn, thinking replayed by ZCode and accepted
  by Alibaba.
- Error shapes: wrong key -> 401 `authentication_error`, unknown model -> 400
  `invalid_request_error`, both carrying Alibaba's `request_id`.

The two OpenAI styles (`/v1/chat/completions`, `/v1/responses`), November 2026:

- Live against Alibaba, through the gateway: real `auto` completions on both — `tool_call` on
  Chat Completions (with `thinking_budget` and `tool_choice` stripped up front) and
  `function_call` on Responses (with `tool_choice` and `parallel_tool_calls` stripped up front).
  `./smoke.sh` passes on all three styles. A real Codex client has not been run, and is not
  needed: ZCode speaks the same Responses wire (API format `openai-responses`).
- Unauthenticated round trips land on the right Alibaba endpoints, 401s come back as OpenAI-style
  error objects carrying the request id, and an unreachable upstream is a JSON 502 instead of a
  plain-text 500, on both wires.

The review fixes, December 2026, re-verified live after them: all three streaming styles plus a
non-streaming Chat Completions reply (`./smoke.sh` now sends one), the counters tallying, and
`/healthz` (also `/healthz/`, `/v1/healthz`) answered by the gateway itself.

## Testing

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest tests/
```

The suite covers the sanitizer (what gets removed, what is kept), the error reader (SSE
framed 400, plain JSON, Anthropic-shaped bodies) and the gateway itself against a scripted
Alibaba (request shape, key handling, base URL shapes, healing, byte-identical streaming) on
all three API styles, each answered with its own error objects.

## Good to know

- `auto` thinks by default and returns its thinking unsigned (`signature: ""`). ZCode displays
  it and replays it in tool loops; Alibaba accepts that. Thinking tokens are billed.
- [Alibaba's terms](https://www.alibabacloud.com/help/en/model-studio/token-plan-personal-overview)
  limit the Token Plan to interactive use inside coding and agent tools. This gateway only
  forwards what such a tool sends, with your own key.
- The gateway binds to 127.0.0.1 and writes no secrets to disk; `.env` is git-ignored.

## License

MIT
