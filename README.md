한국어 README: [README.ko.md](./README.ko.md)

# Codex OpenAI/Ollama Proxy

FastAPI-based proxy that exposes OpenAI-compatible and Ollama-compatible endpoints while using Codex/ChatGPT-backed authentication. Vertex AI Gemini is also supported through Google's official OpenAI-compatible API.

This repository is actually working. It is not a mockup or placeholder project.  
It supports tool use and is practical for real agentic coding workflows, with both "OpenAI Compatible" and "Ollama" API Provider configuration briefly tested to work on [Cline](https://cline.bot/).  
Other coding agents have not been tested here, but clients that support standard OpenAI-compatible or Ollama-compatible connections will likely work as well.  
Of course, it also works fine as a normal chat/completions API for general non-agent use.  
It has been tested on Windows and Apple Silicon Mac.

**Codex prerequisite: Codex must be installed and logged in, with a valid `~/.codex/auth.json`. Vertex models use separate Google Application Default Credentials (ADC).**

## Vertex AI → OpenAI compatibility

Add the following to `.env`, install dependencies, and start the proxy:

```env
GOOGLE_GENAI_USE_VERTEXAI=true
GOOGLE_CLOUD_PROJECT=your-project-id
GOOGLE_CLOUD_LOCATION=global
# Optional: models advertised by /v1/models
VERTEX_MODELS=gemini-4-argon,gemini-3.1-pro-preview,gemini-3.8-flash
```

Authentication uses existing Google Application Default Credentials (ADC) or `GOOGLE_APPLICATION_CREDENTIALS`. If needed, run `gcloud auth application-default login`. Access tokens refresh automatically.

Use an **OpenAI Compatible / Chat Completions** provider with base URL `http://localhost:11434/v1` (adjust to `PORT`) and the existing `API_KEY`. Select `gemini-4-argon`, `gemini-3.1-pro-preview`, or `gemini-3.8-flash`; `google/` aliases also work. GPT requests use Codex, while Gemini and `vertex/<upstream-model-id>` requests use Vertex. Model access depends on your Google Cloud project.

Google's official OpenAI-compatible API handles streaming, tool calls, image input, and `reasoning_effort`. OpenCode can expose `low` / `medium` / `high` as model variants, selectable with **Ctrl+T**. The proxy restores original Gemini tool-call thought signatures when clients discard `extra_content`. `/v1/responses` and Ollama routes remain Codex-only.

Tool signatures are cached locally in `logs/vertex-signatures.sqlite3` for up to 7 days / 4,096 calls, including across proxy restarts. Only signatures and hashed model/call/function/argument identities are stored. Existing client signatures are preserved. If a conversation already lost a signature before this proxy captured it, start a new conversation; unknown signatures are never fabricated or replaced with validation-bypass values.

Complete tool calls and their signatures are saved before being relayed, without waiting for the stream to finish. If Vertex stalls or disconnects afterward, the proxy returns an SSE error and retains those signatures for the next request. Calls interrupted before their complete arguments and signature arrive cannot be recovered.

Official references: [OpenAI compatibility](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/start/openai), [thought signatures](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/thought-signatures).

## Run

Fresh setup:

Linux/macOS:

```bash
./install-proxy.sh
```

Windows:

```bat
install-proxy.bat
```

The install script:

- checks whether `uv` is already installed
- installs `uv` first if it is missing
- creates `.venv` then installs everything needed

Start the proxy after installation:

Linux/macOS:

```bash
./run-proxy.sh
```

Windows:

```bat
run-proxy.bat
```

Test page:

```text
http://localhost:8888/chat-test
```

If you changed `PORT`, open the same path on that port instead.

The proxy reads configuration from `.env` file if it exists.
If you do not provide a `.env` file:

- the proxy listens on `http://localhost:8888`
- incoming requests do not require an API key

## Configuration

`.env` is optional. If you do not create one, the proxy uses the built-in defaults above.

Example `.env` with custom settings:

```env
PORT=8888
CODEX_AUTH_PATH=~/.codex/auth.json
API_KEY=ENTER_YOUR_DESIRED_API_KEY_HERE
DEBUG=false
```

**Important: `API_KEY` here is not an OpenAI API key. It is simply a password-like token that you choose yourself to protect access to this proxy's incoming endpoints. You might not need to set `API_KEY` if you only use this locally.**

If you want to mirror Ollama's default port exactly, set:

```env
PORT=11434
```

That is useful when you want clients to talk to the proxy on the same port they normally use for Ollama.

If you set `DEBUG=true`, the proxy writes request/response trace logs for the backend-communicating endpoints to `logs/debug.log`.

Rules:

1. If `API_KEY` is set, `/health` and `/api/tags` stay public and the rest require that key.
2. If `API_KEY` is not set, the proxy allows unauthenticated access. This is the default when you have no `.env` override.

## Endpoint Policy

Public when `API_KEY` is configured:

- `GET /health`
- `GET /api/tags`

Protected when `API_KEY` is configured:

- `GET /models`
- `GET /v1/models`
- `GET /api/version`
- `POST /responses`
- `POST /chat/completions`
- `POST /v1/responses`
- `POST /v1/chat/completions`
- `POST /api/chat`
- `POST /api/generate`

## Implemented Endpoints

OpenAI-compatible:

- `GET /models`
- `GET /v1/models`
- `POST /responses`
- `POST /chat/completions`
- `POST /v1/responses`
- `POST /v1/chat/completions`

Ollama-compatible:

- `GET /health`
- `GET /api/version`
- `GET /api/tags`
- `POST /api/chat`
- `POST /api/generate`

## Model Aliases

Model list is loaded dynamically from the Codex backend. Models other than `gpt-5.4` and `gpt-5.3-codex` may also appear and can often be used as long as you specify the exact model name shown by `/models`, `/v1/models`, or `/api/tags`.

If new Codex models are added later on the OpenAI Codex server, they may become available here without a separate proxy update.

For compatibility, the proxy also generates `-low`, `-medium`, `-high`, and `-xhigh` suffix aliases for every dynamically discovered base model. However, this project is primarily designed and tested around `gpt-5.4` and `gpt-5.3-codex`, so behavior for other models is best-effort only and is not guaranteed, especially for `reasoning_effort`, `think`, `temperature`, and related compatibility details. The suffix aliases should likewise be considered reliable only for `gpt-5.4` and `gpt-5.3-codex`.

If your client supports explicit reasoning controls:

- use `reasoning_effort` on OpenAI-compatible routes
- use `think` on Ollama-compatible routes

If your client does not support those parameters, you can select the reasoning level directly by putting a suffix on the model name.

Examples:

- `gpt-5.4-low`
- `gpt-5.4-high`
- `gpt-5.3-codex-xhigh`

Well-tested model names:

- `gpt-5.4`
- `gpt-5.4-low`
- `gpt-5.4-medium`
- `gpt-5.4-high`
- `gpt-5.4-xhigh`
- `gpt-5.3-codex`
- `gpt-5.3-codex-low`
- `gpt-5.3-codex-medium`
- `gpt-5.3-codex-high`
- `gpt-5.3-codex-xhigh`

Notes:

- the suffix-free names `gpt-5.4` and `gpt-5.3-codex` use the base model without forcing a suffix-based reasoning level
- the suffix variants force `low`, `medium`, `high`, or `xhigh`
- there is no `*-none` suffix alias; if you need explicit `none`, send `reasoning_effort: "none"` on OpenAI-compatible routes or `think: false` / `think: "none"` on Ollama-compatible routes
- the full currently exposed model list is dynamic, so check `/models`, `/v1/models`, or `/api/tags` instead of relying on a hardcoded list in this README
- if the raw JSON from `/models`, `/v1/models`, or `/api/tags` is hard to scan, loading `/chat-test` might be an easier way to inspect the current model list in a simple GUI

## Quick Examples

Health check:

```bash
curl http://localhost:8888/health
```

OpenAI-compatible request:

```bash
curl -X POST http://localhost:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ENTER_YOUR_DESIRED_API_KEY_HERE" \
  -d '{
    "model": "gpt-5.4",
    "reasoning_effort": "medium",
    "messages": [
      {"role": "user", "content": "Hello!"}
    ]
  }'
```

OpenAI-compatible streaming request:

```bash
curl -N -X POST http://localhost:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ENTER_YOUR_DESIRED_API_KEY_HERE" \
  -d '{
    "model": "gpt-5.4",
    "stream": true,
    "messages": [
      {"role": "user", "content": "Stream a short reply"}
    ]
  }'
```

OpenAI Responses passthrough request:

```bash
curl -X POST http://localhost:8888/v1/responses \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ENTER_YOUR_DESIRED_API_KEY_HERE" \
  -d '{
    "model": "gpt-5.4",
    "input": "Hello!",
    "store": false
  }'
```

Ollama-compatible request:

```bash
curl -X POST http://localhost:8888/api/generate \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ENTER_YOUR_DESIRED_API_KEY_HERE" \
  -d '{
    "model": "gpt-5.4",
    "think": "high",
    "prompt": "Hello!"
  }'
```

Ollama-compatible chat request:

```bash
curl -X POST http://localhost:8888/api/chat \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ENTER_YOUR_DESIRED_API_KEY_HERE" \
  -d '{
    "model": "gpt-5.4",
    "think": "high",
    "messages": [
      {"role": "user", "content": "Hello!"}
    ]
  }'
```

## Validation

Current test suite:

```bash
uv run --extra dev pytest
```

## Notes

- ChatGPT-backed chat completions and Ollama requests retry empty responses and transient backend failures up to twice, waiting about 1 and 2 seconds with jitter. Streaming retries stop once text or a tool call has been emitted. Backend failure/incomplete events and streams missing `response.completed` are treated as errors. OpenAI streaming errors use a top-level SSE `error` object without a successful finish chunk or `[DONE]`; Ollama uses an NDJSON `error` without `done: true`.
- ChatGPT-backed Chat Completions preserve upstream usage details in both JSON and streaming responses. Responses `input_tokens_details` / `output_tokens_details` map to `prompt_tokens_details` / `completion_tokens_details`, including cache read/write, reasoning, audio, prediction, nested and future fields. Other usage extensions are preserved. Missing details are omitted rather than reported as zero; input/output totals already include cached/reasoning tokens and are not adjusted.
- `POST /responses` and `POST /v1/responses` forward the incoming OpenAI Responses request body to the Codex backend without converting it to chat completions or Ollama format. The upstream response body is also relayed as-is, including raw JSON and SSE streams.
- On the pass-through Responses routes, if `reasoning.effort` is missing or empty, the proxy fills it with `xhigh` before forwarding the request.
- Ollama-compatible requests accept an optional `think` parameter: `true`, `false`, `none`, `low`, `medium`, `high`, `xhigh`. `true` maps to `medium`, and `false` and `none` are treated the same.
- `temperature` is guaranteed only for `gpt-5.4` base-model requests when effective reasoning is `none`. Other dynamically discovered models currently follow the same general rule on a best-effort basis, but that behavior is not guaranteed.

### Daybreak model aliases

The proxy reads `available_access_programs` from the authenticated Codex model catalog and exposes `-daybreak` aliases only when Daybreak is available to the current account and model. For example, `gpt-6.1-sol-daybreak` selects `gpt-6.1-sol` with the advertised Daybreak program (usually `access_programs.cyber: daybreak_blue`). Reasoning variants such as `gpt-6.1-sol-high-daybreak` also work.

Aliases are listed in `/v1/models` and `/api/tags`, and work with Chat Completions, Responses, and Ollama chat/generate routes, with or without streaming. Explicit `access_programs.cyber` overrides the alias default on OpenAI routes. Plain model names retain their defaults. Unsupported Daybreak aliases fail before generation; model and account permissions remain enforced upstream. Catalog refreshes update alias availability; cold-start fallback models never advertise unverified Daybreak support.
