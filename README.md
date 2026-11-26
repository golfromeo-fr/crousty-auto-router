# crousty-auto-router

Local gateway for Alibaba Cloud Model Studio's `auto` model. Point a harness (ZCode, Claude
Code, Qwen Code...) at it and `auto` behaves like any other model. Stack and layout follow
[crispy-copilot-gateway](https://github.com/golfromeo-fr/crispy-copilot-gateway): Python,
FastAPI, httpx.

## Why `auto` fails in ZCode

`auto` picks an underlying model for every request, so Alibaba rejects the parameters that
presume one fixed model. ZCode sends `tool_choice` on every chat turn, Alibaba answers 400,
and because that 400 is an SSE frame instead of JSON, ZCode shows an empty reply.

Probed against `token-plan.ap-southeast-1.maas.aliyuncs.com` (November 2026):

| Parameter | On `auto` |
| --- | --- |
| `tool_choice` | rejected, in every form (`auto`, `any`, `tool`, `none`) - the tools themselves work |
| `thinking.budget_tokens` | rejected; `thinking: {"type": "adaptive"}` is accepted |
| `output_config.effort` | `low`, `medium`, `high`, `xhigh`, `max` only (`adaptive` and `none` are 400s) |
| `top_p`, `stop_sequences` | rejected |
| `temperature`, `top_k`, `cache_control`, `metadata`, `context_management` | accepted |

## What the gateway does

1. **Sanitizes router-model requests**: removes the parameters above (`auto` by default).
   Everything else is kept, including `thinking: adaptive` and the effort level.
2. **Heals unknown rejections**: if Alibaba still answers "auto does not support
   parameter(s): X", X is removed and the request is retried (at most 3 times). This covers
   parameters a harness starts sending later.
3. **Makes errors readable**: upstream failures are re-sent as standard Anthropic error
   objects, so the harness shows Alibaba's message and `request_id` instead of an empty reply.
   An unreachable upstream (gateway starting before the network is up, Alibaba outage, DNS) is a
   502 `api_error` too, never a bare exception. If the stream breaks after it started, the
   failure is delivered as an SSE `error` event.

Successful replies are forwarded byte-identical, streams included. Other models
(`qwen3.8-max`...) pass through untouched, so one provider can serve the whole Alibaba list.
The response carries `x-crousty-adjusted` and `x-crousty-healed` headers naming what the
gateway changed.

## Quickstart

```bash
./start.sh          # first run creates .venv; serves http://127.0.0.1:8813
./smoke.sh          # with the gateway running: sends a real `auto` request through it
```

Configuration is optional. Copy `.env.example` to `.env` to change anything:

| Variable | Default | |
| --- | --- | --- |
| `CROUSTY_API_KEY` | empty | Alibaba key (`sk-sp-...`). Empty = forward the key the harness sends. |
| `CROUSTY_BASE_URL` | `https://token-plan.ap-southeast-1.maas.aliyuncs.com/apps/anthropic` | Anthropic-compatible endpoint. |
| `CROUSTY_ROUTER_MODELS` | `auto` | Comma-separated models to sanitize. |
| `CROUSTY_HOST`, `CROUSTY_PORT` | `127.0.0.1`, `8813` | |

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
shows what the gateway is set to (without secrets).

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

## Testing

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest tests/
```

The suite covers the sanitizer (what gets removed, what is kept), the error reader (SSE
framed 400, plain JSON, Anthropic-shaped bodies) and the gateway itself against a scripted
Alibaba (request shape, key handling, base URL shapes, healing, byte-identical streaming).

## Good to know

- `auto` thinks by default and returns its thinking unsigned (`signature: ""`). ZCode displays
  it and replays it in tool loops; Alibaba accepts that. Thinking tokens are billed.
- [Alibaba's terms](https://www.alibabacloud.com/help/en/model-studio/token-plan-personal-overview)
  limit the Token Plan to interactive use inside coding and agent tools. This gateway only
  forwards what such a tool sends, with your own key.
- The gateway binds to 127.0.0.1 and writes no secrets to disk; `.env` is git-ignored.

## License

MIT
