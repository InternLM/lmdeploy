# Anthropic-Compatible Endpoints

LMDeploy provides a lightweight Anthropic-compatible surface for easier integration with Anthropic-style clients and gateways.

## Supported Endpoints

- `POST /v1/messages`
- `POST /v1/messages/count_tokens`
- `GET /anthropic/v1/models`

## Required Headers

For Anthropic `POST` endpoints, include:

- `content-type: application/json`
- `anthropic-version: 2023-06-01` (or another accepted version string)

## Notes and Current Limits

- `POST /v1/messages` supports text output, reasoning output (`thinking` blocks), and tool-use output (`tool_use` blocks).
- A final assistant text prefill continues in a `text` block. Plain answer continuations are not classified as `thinking` merely because a reasoning parser is configured.
- `tool_result.content` accepts text and image blocks when the model supports images in tool results. These blocks remain in the same tool result, retaining `tool_use_id` and their internal order. Ordinary user content before, between, or after tool results retains its position.
- When you omit `tool_choice`, the default is `auto` with a nonempty `tools` list and `none` otherwise. Without tools, text such as `<tool_call>example</tool_call>` stays in the response.
- To disable tools for one request, set `tool_choice` to `{"type": "none"}`. Generation and token counting then omit the tool definitions. Only enabled tools require a tool parser (`--tool-call-parser ...`).
- Reasoning block extraction depends on parser configuration (same parser stack used by OpenAI-compatible chat endpoint).
- `thinking.type` controls the template and reasoning parser: `disabled` turns thinking off, while `enabled` and `adaptive` turn it on. The model's chat template must support `enable_thinking`; for early GLM-5.3 templates that always open `<think>`, LMDeploy prefills `</think>` when thinking is disabled. `budget_tokens` is accepted for compatibility but does not enforce a separate thinking budget; `max_tokens` limits total output.
- `usage.cache_read_input_tokens` reports engine prefix-cache hits; `usage.input_tokens` excludes those hits. This uses LMDeploy prefix caching, not Anthropic cache breakpoints or TTLs. Cache-write accounting is not exposed.
- `usage.output_tokens_details.thinking_tokens` is an LMDeploy extension containing the parser's reasoning token count (zero when unavailable). Streaming reports the final count in `message_delta.usage`.
- When a configured stop sequence triggers the engine's token-based stop matching, both streaming and non-streaming responses report `stop_reason="stop_sequence"` and the matched `stop_sequence`. Natural EOS still reports `end_turn`.
- `count_tokens` is tokenizer/chat-template based and is intended for practical estimation.

## Example: `/v1/messages`

```bash
curl http://{server_ip}:{server_port}/v1/messages \
  -H "content-type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "intern-s2-preview",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Hello from Anthropic client"}]
  }'
```

## Set the reasoning effort for GLM-5.3-Flash

Set `output_config.effort` in the `/v1/messages` request body to `low`, `high`, or `max`. For GLM-5.3-Flash, Messages and `count_tokens` also map `medium` to `high` and `xhigh` to `max`. To use the deployed chat template's default, omit the field or set it to `null`.

```json
{
  "model": "GLM-5.3-Flash",
  "max_tokens": 128,
  "messages": [{"role": "user", "content": "Compare these two approaches"}],
  "thinking": {"type": "adaptive"},
  "output_config": {"effort": "low"}
}
```

The chat template renders the effort into the prompt. The `max_tokens` field still limits the total output length. Setting `thinking.type` to `disabled` takes precedence over a valid effort. GLM-5.3-Flash has native levels `low`, `high`, and `max`. GPT-OSS supports `low`, `medium`, and `high`. Models with architecture-specific effort limits return HTTP 400 for unsupported levels. Other models use the deployed template's default when they receive `xhigh`. Combining a non-null effort with raw `input_ids` returns HTTP 400. The `/v1/messages/count_tokens` endpoint applies the same effort rules to estimate input tokens.

## Example: `/v1/messages` with tools

```bash
curl http://{server_ip}:{server_port}/v1/messages \
  -H "content-type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "intern-s2-preview",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Find lmdeploy docs"}],
    "tools": [{
      "name": "search",
      "description": "Search docs",
      "input_schema": {
        "type": "object",
        "properties": {
          "query": {"type": "string"}
        },
        "required": ["query"]
      }
    }],
    "tool_choice": {"type": "auto"}
  }'
```

## Streaming Events (SSE)

When `stream=true`, the endpoint returns `text/event-stream` events such as:

- `message_start`
- `content_block_start`
- `content_block_delta` (`text_delta`, `thinking_delta`, `input_json_delta`)
- `content_block_stop`
- `message_delta`
- `message_stop`

## Example: `/v1/messages/count_tokens`

```bash
curl http://{server_ip}:{server_port}/v1/messages/count_tokens \
  -H "content-type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "intern-s2-preview",
    "system": "You are a helpful assistant.",
    "messages": [{"role": "user", "content": "Count these tokens"}]
  }'
```

## Incremental routed experts (LMDeploy extension)

On the PyTorch backend, `/v1/messages` accepts `return_routed_experts: true`
and `routed_experts_start_len` as top-level JSON fields. Enable routed-expert
collection with `--enable-return-routed-experts` on the server. The offset
is a strict non-negative integer, defaults to `0` (full history), and cannot
exceed the processed prompt length. Streaming and non-streaming requests use
the same offset; slicing applies to final routing output.

Set the top-level `routed_experts_format` to `auto` (default), `ray` or
`base64` to [choose the transport](./api_server.md#choosing-the-http-transport).

These are LMDeploy extensions, not standard Anthropic fields. Anthropic SDK
clients can pass `extra_body={"return_routed_experts": True, "routed_experts_start_len": 4}` to `client.messages.create(...)`; the SDK
merges these fields into the top-level HTTP body. A literal nested `extra_body`
object is not supported by this endpoint.

See [incremental routing semantics](./api_server.md#returning-incremental-routed-experts-pytorch)
for returned row ranges, partial-continuation examples, and client length checks.
The offset only crops returned rows; it does not limit prefix-cache matching
or internal routing storage. It is not supported by TurboMind.
