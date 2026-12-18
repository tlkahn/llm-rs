# External Provider Protocol Specification

LLM-RS discovers and runs external LLM providers as subprocess executables. Any program on `$PATH` whose name starts with `llm-provider-` becomes available as a model provider, adding new models without recompilation.

This document specifies the protocol. For the external tool protocol, see [external-tools.md](external-tools.md).

---

## Overview

An external provider is a standalone executable that implements three operations:

1. **Identity** (`--id` flag) --- return the provider's unique identifier.
2. **Model enumeration** (`--models` flag) --- list available models with capabilities.
3. **Key requirements** (`--needs-key` flag) --- declare whether an API key is needed.
4. **Execution** (stdin/stdout) --- receive a request as JSON on stdin, return response chunks on stdout.

The executable can be written in any language. The only requirement is that it lives on `$PATH`, has executable permissions, and follows the naming convention `llm-provider-<suffix>`.

### Lifecycle

```
Discovery                        Invocation (per prompt)
---------                        ----------------------
llm starts                       User runs llm -m <model>
    |                                 |
    v                                 v
scan $PATH for                   spawn llm-provider-*
llm-provider-* binaries              |
    |                                 v
    v                            write ProviderRequest JSON to stdin
run each with --id,                   |
--models, --needs-key                 v
    |                            read stdout:
    v                              streaming: JSONL ProtocolChunk lines
register provider                  non-streaming: single ProviderResponse JSON
with its models                       |
    |                                 v
    v                            check exit code
available for                    return response to user
model selection
```

Discovery happens once when `llm` starts. Each prompt spawns a fresh process.

---

## Naming Convention

The binary name must match `llm-provider-*`. The suffix is arbitrary --- the provider's logical ID comes from the `--id` flag, not the binary name.

```
Binary name              Provider ID (from --id)    Models available via
-----------              -----------------------    -------------------
llm-provider-mistral     mistral                    llm -m mistral-large
llm-provider-my-local    local-gpu                  llm -m llama-70b
```

### Discovery rules

- All directories in `$PATH` are scanned for files matching the `llm-provider-` prefix.
- Directories named `llm-provider-*` are skipped (only regular files and symlinks).
- On Unix, files without any execute bit are skipped.
- If the same filename appears in multiple `$PATH` directories, the first occurrence wins.

---

## Metadata Flags

### `--id`

Returns the provider's unique identifier as a plain string on stdout.

```bash
$ llm-provider-mistral --id
mistral
```

### `--models`

Returns a JSON array of `ModelInfo` objects on stdout.

```bash
$ llm-provider-mistral --models
```

```json
[
  {"id": "mistral-large", "can_stream": true, "supports_tools": true, "supports_schema": false, "attachment_types": ["image/png"]},
  {"id": "mistral-small", "can_stream": true, "supports_tools": false, "supports_schema": false, "attachment_types": []}
]
```

All fields are required. If one is missing, llm-rs prints a warning and skips the provider:

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Model identifier, used with `-m` on the command line |
| `can_stream` | bool | Whether the model supports streaming |
| `supports_tools` | bool | Whether the model supports tool calling |
| `supports_schema` | bool | Whether the model supports structured output |
| `attachment_types` | array of strings | MIME types of the attachments that the model accepts. Empty if none |

### `--needs-key`

Returns a JSON object indicating whether the provider requires an API key.

```bash
$ llm-provider-mistral --needs-key
{"needed": true, "env_var": "MISTRAL_API_KEY"}
```

| Field | Type | Description |
|-------|------|-------------|
| `needed` | bool | Whether an API key is required |
| `env_var` | string or null | Environment variable name to check for the key |

If `needed` is false, the key resolution chain is skipped for this provider.

---

## Execution

### Request format

When a user prompts a model from this provider, llm-rs runs the binary without arguments and writes one `ProviderRequest` JSON object to stdin:

```json
{
  "model": "mistral-large",
  "prompt": {
    "text": "What is 2+2?",
    "system": "You are helpful.",
    "messages": [
      {"role": "user", "content": "Hello"},
      {"role": "assistant", "content": "Hi there!"},
      {"role": "user", "content": "What is 2+2?"}
    ],
    "attachments": [],
    "tools": [{"name": "calc", "description": "...", "input_schema": {"type": "object"}}],
    "tool_calls": [],
    "tool_results": [],
    "schema": null,
    "options": {"temperature": 0.7}
  },
  "key": "sk-...",
  "stream": true
}
```

| Field | Type | Description |
|-------|------|-------------|
| `model` | string | Which model to use (from the `--models` list) |
| `prompt` | object | See below |
| `key` | string or null | The API key, if one was resolved (via `keys.toml`, env var, or `--key`) |
| `stream` | bool | Which response format to use. `false` with `--no-stream` or `--json` |

Fields of `prompt`:

| Field | Type | Description |
|-------|------|-------------|
| `text` | string | The current user prompt |
| `system` | string or null | The system prompt. It is not part of `messages` |
| `messages` | array | The conversation, including the current prompt. Empty for a single prompt without tools or history: use `text` then |
| `tools` | array | Tool definitions, when `-T` tools are enabled |
| `schema` | object or null | JSON Schema, when `--schema` is used |
| `options` | object | Key-value pairs from `-o` and the config |

A tool call and its result are two entries in `messages`:

```json
{"role": "assistant", "content": "", "tool_calls": [{"name": "calc", "arguments": {"expr": "2+2"}, "tool_call_id": "tc_1"}]}
{"role": "tool", "content": "", "tool_results": [{"name": "calc", "output": "4", "tool_call_id": "tc_1", "error": null}]}
```

If the tool failed, `error` holds the message.

### Streaming response (`"stream": true`)

Stdout is JSONL --- one `ProtocolChunk` JSON object per line, streamed as chunks arrive:

```jsonl
{"type":"text","content":"Let me "}
{"type":"text","content":"check."}
{"type":"tool_call_start","name":"calc","id":"tc_1"}
{"type":"tool_call_delta","content":"{\"expr\":"}
{"type":"tool_call_delta","content":"\"2+2\"}"}
{"type":"usage","input":15,"output":8}
{"type":"stop","reason":"tool_use"}
{"type":"done"}
```

Chunk types:

| Type | Fields | Description |
|------|--------|-------------|
| `text` | `content` | A text chunk of the response |
| `tool_call_start` | `name`, `id` | Starts a tool call. `id` can be null |
| `tool_call_delta` | `content` | A piece of the arguments, as JSON text. It belongs to the latest `tool_call_start` |
| `usage` | `input`, `output` | Token usage counts |
| `stop` | `reason` | Why the reply ended: `end_turn`, `tool_use`, `max_tokens`, `refusal`, or any other text. Optional |
| `done` | (none) | Signals end of response |

The `done` chunk must be the last line. A line of another type is an error. So are arguments that come before any `tool_call_start`, or that are not valid JSON once joined. A call without any `tool_call_delta` gets `{}`.

### Non-streaming response (`"stream": false`)

Stdout is a single `ProviderResponse` JSON object:

```json
{
  "text": "The answer is 4.",
  "tool_calls": [],
  "usage": {"input": 15, "output": 8},
  "stop_reason": "end_turn"
}
```

| Field | Type | Description |
|-------|------|-------------|
| `text` | string | The full response text. Required |
| `tool_calls` | array | Tool calls. Each: `{name, arguments, tool_call_id}`, with `arguments` as a JSON object. Optional |
| `usage` | object or null | Token counts `{input, output}`. Optional |
| `stop_reason` | string or null | Same values as the `stop` chunk. Optional |

### Errors

Exit code non-zero with a human-readable error message on stderr. llm-rs captures stderr and reports it as a provider error. When streaming, only the end of a long stderr (the last 8 KiB) is reported, so print the cause of a failure last.

```
$ echo '{"model":"bad-model",...}' | llm-provider-mistral
(stderr) unknown model: bad-model
(exit 1)
```

### Background processes

A provider that starts a background process must redirect that process's stdout and stderr, for example to `/dev/null`:

```sh
refresh-cache >/dev/null 2>&1 &
```

Otherwise the process inherits both and keeps them open after the provider exits. llm-rs waits for stdout to close in both modes, and for stderr as well when `stream` is `false`. It sets no time limit, so a background process that never ends makes llm-rs hang.

When `stream` is `true`, llm-rs closes its end of stderr once the reply is done. A background process that still writes to the inherited stderr then gets a broken pipe, which can end it.

---

## Complete Example: Shell Script Provider

A minimal provider wrapping a hypothetical API:

```bash
#!/bin/sh
# File: llm-provider-echo
# A toy provider that echoes the prompt (for testing)

case "$1" in
    --id)
        echo "echo"
        exit 0
        ;;
    --models)
        echo '[{"id":"echo-1","can_stream":true,"supports_tools":false,"supports_schema":false,"attachment_types":[]}]'
        exit 0
        ;;
    --needs-key)
        echo '{"needed":false,"env_var":null}'
        exit 0
        ;;
esac

# Read the request from stdin and answer in the requested format
exec python3 -c '
import json, sys

request = json.load(sys.stdin)
reply = "Echo: " + request["prompt"]["text"]
usage = {"input": 1, "output": 1}

if request["stream"]:
    for chunk in (
        {"type": "text", "content": reply},
        {"type": "usage", **usage},
        {"type": "done"},
    ):
        print(json.dumps(chunk), flush=True)
else:
    print(json.dumps({"text": reply, "usage": usage}))
'
```

Usage:

```bash
chmod +x llm-provider-echo
cp llm-provider-echo ~/.local/bin/

llm -m echo-1 "Hello world"
# Echo: Hello world

llm plugins list
# ...
# External providers:
#   echo (1 model: echo-1)
```

---

## Viewing in plugins list

```bash
$ llm plugins list
Compiled providers:
  openai (2 models: gpt-4o, gpt-4o-mini)
  anthropic (3 models: claude-opus-4-6, claude-sonnet-4-6, claude-haiku-4-5)

External providers:
  mistral (2 models: mistral-large, mistral-small) — /usr/local/bin/llm-provider-mistral

External tools:
  upper (/usr/local/bin/llm-tool-upper) — Convert text to uppercase
```
