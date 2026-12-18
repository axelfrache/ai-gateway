# AI Gateway

[![CI](https://github.com/axelfrache/ai-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/axelfrache/ai-gateway/actions/workflows/ci.yml)
[![Go](https://img.shields.io/badge/Go-1.26-00ADD8?logo=go&logoColor=white)](https://go.dev/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![GHCR](https://img.shields.io/badge/GHCR-Published-24292F?logo=github&logoColor=white)](https://github.com/axelfrache/ai-gateway/pkgs/container/ai-gateway)
[![Gemini](https://img.shields.io/badge/Gemini-API-4285F4?logo=google&logoColor=white)](https://ai.google.dev/)
[![Groq](https://img.shields.io/badge/Groq-API-F55036)](https://groq.com/)
[![Mistral](https://img.shields.io/badge/Mistral-API-FA520F)](https://mistral.ai/)
[![OpenRouter](https://img.shields.io/badge/OpenRouter-API-111111)](https://openrouter.ai/)

## Description

AI Gateway is a Go service that exposes a single AI API with fallback across multiple providers and models.

It is designed for structured JSON responses, free-tier-friendly routing, and a clean hexagonal architecture.

## Architecture

| Layer | Role |
|-------|------|
| `cmd/api` | HTTP bootstrap |
| `internal/domain` | Domain types, provider port, errors |
| `internal/application` | Generation orchestration and fallback |
| `internal/adapters/inbound/httpapi` | REST API |
| `internal/adapters/outbound/gemini` | Gemini adapter |
| `internal/adapters/outbound/openai` | OpenAI-compatible adapter for Groq, Mistral, and OpenRouter |
| `internal/adapters/outbound/mcp` | MCP Streamable HTTP tool client |
| `internal/adapters/outbound/router` | `provider:model` routing |
| `internal/config` | Environment loading and configuration |

## Providers

| Provider | Validated structured JSON models |
|----------|----------------------------------|
| Gemini | `gemini-3.6-flash`, `gemini-3.5-flash`, `gemma-4-31b-it`, `gemma-4-26b-a4b-it`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite` |
| Groq | `openai/gpt-oss-120b`, `openai/gpt-oss-20b` |
| Mistral | `mistral-small-latest`, `mistral-medium-latest`, `mistral-large-latest`, `ministral-8b-latest`, `ministral-3b-latest` |
| OpenRouter | `openrouter/free` |

## Model Aliases

Clients that pick a model from a dropdown (Open WebUI, n8n's OpenAI Chat Model node, or any tool that discovers models via `GET /v1/models` / `GET /api/tags`) don't send an empty `model` field — they always send a specific ID. AI Gateway's per-request fallback only kicks in for the models/tool-models chain when `model`/`models` is omitted, so a literal `gemini:gemini-3.6-flash` selection bypasses fallback entirely.

To let those clients opt into a fallback chain the same way they'd pick any other model, AI Gateway exposes three virtual model IDs, resolved entirely server-side before reaching any provider:

| Alias | Resolves to | Use case |
|-------|-------------|----------|
| `ai-gateway:auto` | `MODEL_FALLBACKS` | General-purpose text generation with fallback |
| `ai-gateway:json` | `JSON_MODEL_FALLBACKS` | Structured JSON output (`response_format` / `response_schema`) with fallback |
| `ai-gateway:tools` | `TOOL_MODEL_FALLBACKS` | Tool/function calling (including MCP) with fallback |

They appear alongside real models in `GET /v1/models` and `GET /api/tags`, so any OpenAI- or Ollama-compatible client can select `ai-gateway:auto` (or `:json` / `:tools`) directly from its model picker and get the gateway's full fallback behavior instead of a single pinned model. They work as `model` in `/v1/generate`, `/v1/chat/completions`, and `/api/generate`, and `POST /v1/models/check` expands them to their underlying chain so you can probe availability per real model.

### Model Health

Within a fallback chain, AI Gateway remembers (in memory, per process) which models recently failed with a retryable error, and tries those last on the next request instead of always starting from the top of the chain. A model isn't dropped from the chain — it's just deprioritized for a cooldown window, then eligible again:

| Error kind | Cooldown |
|------------|----------|
| Rate limited | 30s |
| Temporary (5xx, timeout) | 15s |
| Model unavailable (404, context exceeded) | 2 minutes |

This state resets on restart and isn't shared across replicas.

## Routing

Everything in this section is optional. An instance that sets none of these variables resolves, lists and falls back exactly as described above.

### Named routes

`ROUTES` declares extra fallback chains, each exposed as the model `ai-gateway:<name>`:

```env
ROUTES=heavy=gemini:gemini-3.6-flash|groq:openai/gpt-oss-120b;light=gemini:gemini-3.1-flash-lite|mistral:ministral-3b-latest
```

Routes are separated by `;` and their models by `|`. A client then sends `"model": "ai-gateway:heavy"` for work a small model cannot do, and `"model": "ai-gateway:light"` for work that should not spend a large model's quota. A route never falls back outside its own chain: when every model of `heavy` fails, the request fails with `no_model_available` rather than landing on a small model.

Routes appear in `GET /v1/models` and `GET /api/tags` after the built-in aliases. The names `auto`, `json` and `tools` are reserved, and a route left with no model from a configured provider stops the gateway at startup.

### Tool routes

`TOOL_ROUTES` picks a route from the tools a request carries, for clients that cannot choose the model per request:

```env
TOOL_ROUTES=emit_flow_draft=heavy,kube__*=heavy
```

A pattern is an exact tool name, or a prefix or suffix glob. Rules are evaluated in order and the first match wins. When `tool_choice` forces one function, only that function is matched; otherwise every offered tool is, including the MCP tools the gateway injects.

A tool route only overrides a choice left to the gateway: a request with no `model`, or with a built-in alias. A pinned `provider:model`, a `models` list and a named route are never overridden.

### Request size

A static chain does not know how big a request is. `MODEL_TOKEN_LIMITS` declares the largest request worth sending to a model, so the gateway skips it instead of spending an attempt on a refusal:

```env
MODEL_TOKEN_LIMITS=groq:openai/gpt-oss-20b=8000,groq:openai/gpt-oss-120b=8000
```

The size is an estimate (request bytes divided by 4, completion tokens not counted), deliberately low: an underestimate costs one failed attempt, as before, while an overestimate would skip a model that could have answered. A skipped model is reported in `attempts` with `"status": "skipped"`. Models without an entry are never skipped.

### Sticky model in the tool loop

With `MCP_STICKY_MODEL=true`, the model that answered one round of the gateway-side MCP tool loop is tried first on the next round, so a conversation does not change model between a tool call and its result. It is still only a preference: if that model fails, the rest of the chain is tried as usual.

## Tool Calling

`/v1/chat/completions` accepts OpenAI-compatible `tools`, `tool_choice`, assistant `tool_calls`, and `tool` result messages. When a request includes tools and no explicit model is set, AI Gateway uses the dedicated tool-capable fallback chain:

```text
gemini:gemini-3.6-flash
gemini:gemini-3.5-flash
groq:openai/gpt-oss-120b
groq:openai/gpt-oss-20b
gemini:gemini-3.5-flash-lite
gemini:gemini-3.1-flash-lite
mistral:mistral-small-latest
mistral:ministral-8b-latest
mistral:ministral-3b-latest
openrouter:openrouter/free
openrouter:z-ai/glm-5.2:free
openrouter:google/gemma-4-31b-it:free
openrouter:google/gemma-4-26b-a4b-it:free
openrouter:openai/gpt-oss-20b:free
```

When `MCP_SERVERS` is configured, AI Gateway lists tools from each MCP server, injects them into chat completion requests, executes selected tool calls, appends tool results, and calls the model again until a final assistant response is produced.

Clients that declare and execute their own tools can send `"mcp_enabled": false` to `/v1/chat/completions`: the gateway then injects no MCP tool and returns the model's tool calls as they are. `GET /v1/capabilities` returns `{"client_managed_tools": true}` so such a client can check support before sending any data.

MCP tools are exposed as `server__tool_name`. For example, a Kubernetes MCP server named `kube` with a `get-pods` tool becomes `kube__get_pods`.

The repository includes a small MCP smoke server for protocol testing. It exposes `smoke__status` and `smoke__echo`, has no side effects, and is enabled by default in Docker Compose.

```env
MCP_SERVERS=kube=http://kube-mcp.ai.svc.cluster.local/mcp
MCP_BEARER_TOKENS=kube=optional-token
MCP_ALLOWED_TOOLS=kube__get*,kube__describe*
MCP_DENIED_TOOLS=kube__get_secret*
MCP_MAX_TOOL_ROUNDS=4
MCP_TOOL_TIMEOUT_SECONDS=20
```

AI Gateway currently supports MCP Streamable HTTP JSON-RPC endpoints.

## Getting Started

### Prerequisites

- Go 1.26
- Docker and Docker Compose
- At least one provider key: `GEMINI_API_KEY`, `GROQ_API_KEY`, `MISTRAL_API_KEY`, or `OPENROUTER_API_KEY`
- At least one gateway key in `GATEWAY_API_KEYS`

## Running

### Local

```bash
cp .env.example .env
go run ./cmd/api
```

### Docker Compose

```bash
docker compose up -d --build
```

Then go to:

- Health check: http://localhost:8080/healthz
- MCP smoke health check: http://localhost:8090/healthz
- Generate API: http://localhost:8080/v1/generate
- Models API: http://localhost:8080/v1/models
- OpenAI-compatible chat API: http://localhost:8080/v1/chat/completions
- Ollama-compatible generate API: http://localhost:8080/api/generate
- Ollama-compatible models API: http://localhost:8080/api/tags

To stop:

```bash
docker compose down
```

Test MCP tool execution with a low token budget:

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer change-me' \
  -d '{
    "model": "gemini:gemini-3.5-flash-lite",
    "messages": [
      { "role": "user", "content": "Call smoke__status and answer in one short sentence." }
    ],
    "tool_choice": "required",
    "max_tokens": 128
  }'
```

## API

```bash
curl -s http://localhost:8080/v1/generate \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer change-me' \
  -d '{
    "prompt": "Explain the repository pattern in Go in 5 lines.",
    "system": "Answer in English.",
    "model": "gemini:gemini-3.6-flash",
    "temperature": 0.4,
    "max_output_tokens": 512,
    "response_schema": {
      "type": "object",
      "properties": {
        "summary": { "type": "string" }
      },
      "required": ["summary"],
      "additionalProperties": false
    }
  }'
```

Use `model` to force a single model, or `models` to provide a request-specific fallback chain:

```json
{
  "models": [
    "gemini:gemini-3.6-flash",
    "groq:openai/gpt-oss-20b"
  ]
}
```

List configured models:

```bash
curl -s http://localhost:8080/v1/models \
  -H 'Authorization: Bearer change-me'
```

Probe model availability:

```bash
curl -s http://localhost:8080/v1/models/check \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer change-me' \
  -d '{"models":["gemini:gemini-3.6-flash"]}'
```

## OpenAI-Compatible API

Use `/v1/chat/completions` with OpenAI-compatible clients and WebUIs:

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer change-me' \
  -d '{
    "model": "gemini:gemini-3.6-flash",
    "messages": [
      { "role": "system", "content": "Answer in English." },
      { "role": "user", "content": "Explain dependency injection in Go in 3 lines." }
    ],
    "temperature": 0.3,
    "max_tokens": 256
  }'
```

For Open WebUI, configure an OpenAI-compatible connection:

```env
OPENAI_API_BASE_URL=http://ai-gateway.ai-gateway.svc.cluster.local:8080/v1
OPENAI_API_KEY=change-me
```

`stream: true` is accepted and returned as a single server-sent event chunk.

### Reasoning effort

`reasoning_effort` takes `none`, `low`, `medium` or `high`, per request. Any other value is a `400`. Without the field, every provider keeps its own default and the request is sent exactly as before.

Each model gets the closest setting it accepts, and models with no known control do not receive one, because a `400` from one provider stops the fallback chain:

| Provider / models | `none` | `low` | `medium` | `high` |
|-------------------|--------|-------|----------|--------|
| Gemini 3.x Flash and Flash-Lite (before 3.8; not `gemini-3.5-flash` or `gemini-3.7-flash`) | `thinkingLevel: minimal` | `low` | `medium` | `high` |
| Gemini 3.8+, Gemini 3 Pro, Gemini 4 (thinking cannot be turned off) | `thinkingLevel: low` | `low` | `medium` (`high` on `gemini-3-pro*`) | `high` |
| Gemini 2.5 Flash / Flash-Lite | `thinkingBudget: 0` | `1024` | `8192` | `24576` |
| Gemini 2.5 Pro (thinking cannot be turned off) | `thinkingBudget: 128` | `1024` | `8192` | `24576` |
| Gemma 4 (thinking is on or off) | `thinkingLevel: minimal` | `high` | `high` | `high` |
| Groq `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `meta-models/muse-spark-open` | `low` | `low` | `medium` | `high` |
| Groq `qwen/qwen3.8-27b` | `none` | `low` | `medium` | `high` |
| Mistral `mistral-small-2603`, `mistral-medium-3-5` | `none` | `high` | `high` | `high` |
| Mistral `mistral-large-4-0` | `low` | `low` | `medium` | `high` |
| OpenRouter (any model) | `none` | `low` | `medium` | `high` |
| Anything else (other Gemini/Gemma versions, `gemini-3.5-flash` and `gemini-3.7-flash` which Google's thinking table leaves out, `*-latest` Mistral aliases, dated Mistral ids not documented for reasoning such as `mistral-medium-2604` and `mistral-large-2512`, other Groq models) | not sent | | | |

Gemini counts thinking tokens against `max_tokens`. When the client sets `max_tokens`, thinking gets at most half of it: a Gemini 2.5 budget is cut to that share (and turned off, or set to the model's minimum, when the share is below it), and a thinking level is lowered until its budget above fits, down to the `none` setting. If a Gemini model still refuses the thinking setting, the request is retried once without it. When Gemini answers with nothing because thinking used the whole output limit, the attempt's error says so.

OpenRouter receives the field unless the request carries a `response_format` schema: that request sets `provider.require_parameters`, under which the field would exclude every provider of a model that does not reason.

## Ollama-Compatible API

AI Gateway also exposes a small Ollama-compatible surface for apps that expect Ollama-style endpoints.

List configured models without probing providers:

```bash
curl -s http://localhost:8080/api/tags \
  -H 'Authorization: Bearer change-me'
```

Generate a non-streaming response:

```bash
curl -s http://localhost:8080/api/generate \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer change-me' \
  -d '{
    "model": "gemini:gemini-3.6-flash",
    "prompt": "Return a JSON object with a short greeting.",
    "stream": false,
    "format": "json",
    "options": {
      "temperature": 0.2,
      "num_predict": 128
    }
  }'
```

`format` accepts `"json"` or a JSON Schema object. `stream: true` is rejected because AI Gateway currently returns one completed response per request.

## Configuration

| Variable | Description |
|----------|-------------|
| `GEMINI_API_KEY` | Google Gemini API key |
| `GROQ_API_KEY` | Groq API key |
| `MISTRAL_API_KEY` | Mistral API key |
| `OPENROUTER_API_KEY` | OpenRouter API key |
| `SERVER_ADDR` | HTTP listen address |
| `REQUEST_TIMEOUT_SECONDS` | Timeout per model attempt |
| `TOTAL_TIMEOUT_SECONDS` | Timeout for the whole request, fallback chain included |
| `GATEWAY_API_KEYS` | Comma-separated API keys allowed to call protected endpoints |
| `MCP_SMOKE_HOST_PORT` | Host port used by the Docker Compose MCP smoke server |
| `MODEL_FALLBACKS` | Ordered fallback chain using `provider:model`, and the chain used by the `ai-gateway:auto` alias |
| `TOOL_MODEL_FALLBACKS` | Ordered fallback chain for chat completion requests that include tools, and for the `ai-gateway:tools` alias |
| `JSON_MODEL_FALLBACKS` | Ordered fallback chain for the `ai-gateway:json` alias; defaults to `MODEL_FALLBACKS` |
| `MCP_SERVERS` | Comma-separated MCP servers using `name=url`; empty disables gateway-side MCP tools |
| `MCP_BEARER_TOKENS` | Optional comma-separated MCP bearer tokens using `name=token` |
| `MCP_ALLOWED_TOOLS` | Optional allow list for exposed MCP tools; supports exact names, prefix `*`, and suffix `*` |
| `MCP_DENIED_TOOLS` | Optional deny list applied before the allow list |
| `MCP_PROTOCOL_VERSION` | MCP protocol version sent during initialization |
| `MCP_MAX_TOOL_ROUNDS` | Maximum assistant-tool loops per chat request |
| `MCP_TOOL_TIMEOUT_SECONDS` | Timeout per MCP HTTP request |

## Code Quality

Formatting, vetting, tests, binary build, Docker build, and GHCR publishing are handled by CI.

### Commands

```bash
test -z "$(gofmt -l .)"
go vet ./...
go test ./...
go build -v -o /tmp/ai-gateway ./cmd/api
docker build -t ai-gateway:local .
```
