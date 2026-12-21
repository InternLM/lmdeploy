# OpenAI Compatible Server

This article primarily discusses the deployment of a single LLM model across multiple GPUs on a single node, providing a service that is compatible with the OpenAI interface, as well as the usage of the service API.
For the sake of convenience, we refer to this service as `api_server`. Regarding parallel services with multiple models, please refer to the guide about [Request Distribution Server](proxy_server.md).

In the following sections, we will first introduce methods for starting the service, choosing the appropriate one based on your application scenario.

Next, we focus on the definition of the service's RESTful API, explore the various ways to interact with the interface, and demonstrate how to try the service through the Swagger UI or LMDeploy CLI tools.

## Launch Service

Take the [internlm2_5-7b-chat](https://huggingface.co/internlm/internlm2_5-7b-chat) model hosted on huggingface hub as an example, you can choose one the following methods to start the service.

### Option 1: Launching with lmdeploy CLI

```shell
lmdeploy serve api_server internlm/internlm2_5-7b-chat --server-port 23333
```

The arguments of `api_server` can be viewed through the command `lmdeploy serve api_server -h`, for instance, `--tp` to set tensor parallelism, `--session-len` to specify the max length of the context window, `--cache-max-entry-count` to adjust the GPU mem ratio for k/v cache etc.

### Option 2: Deploying with docker

With LMDeploy [official docker image](https://hub.docker.com/r/openmmlab/lmdeploy/tags), you can run OpenAI compatible server as follows:

```shell
docker run --runtime nvidia --gpus all \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    --env "HUGGING_FACE_HUB_TOKEN=<secret>" \
    -p 23333:23333 \
    --ipc=host \
    openmmlab/lmdeploy:latest \
    lmdeploy serve api_server internlm/internlm2_5-7b-chat
```

The parameters of `api_server` are the same with that mentioned in "[option 1](#option-1-launching-with-lmdeploy-cli)" section

### Option 3: Deploying to Kubernetes cluster

Connect to a running Kubernetes cluster and deploy the internlm2_5-7b-chat model service with [kubectl](https://kubernetes.io/docs/reference/kubectl/) command-line tool (replace `<your token>` with your huggingface hub token):

```shell
sed 's/{{HUGGING_FACE_HUB_TOKEN}}/<your token>/' k8s/deployment.yaml | kubectl create -f - \
    && kubectl create -f k8s/service.yaml
```

In the example above the model data is placed on the local disk of the node (hostPath). Consider replacing it with high-availability shared storage if multiple replicas are desired, and the storage can be mounted into container using [PersistentVolume](https://kubernetes.io/docs/concepts/storage/persistent-volumes/).

### Logging

LMDeploy's Python logs, periodic throughput logs, and Uvicorn access/error logs
use background writers. Each output has a queue of at most 8192 records. A full
queue drops new records, including errors; formatting and output failures also
drop records without writing a fallback message to stderr. Shutdown does not
wait for log output, so queued records may be lost on exit. File creation for
`LMDEPLOY_LOG_FILE` also runs in the writer thread, starting when the logger is
initialized. An initial file-open failure is reported once through the asynchronous
console handler; later records retry opening the file without repeating the diagnostic.
Logger initialization does not wait for the file to open or the diagnostic to be printed.

Records are formatted in the calling thread, so the queue holds immutable text
instead of references to mutable arguments, extra fields, or exception objects.
Writers consume queued lines immediately in FIFO order, without a periodic flush
or batching delay. Their 0.1-second idle timeout only checks for shutdown; a new
line wakes the writer immediately. Producers briefly serialize enqueue/startup,
but never hold that lock during formatting or output I/O.

`--log-level` controls LMDeploy logs, including throughput statistics.
`UVICORN_LOG_LEVEL` controls Uvicorn logs. API and dedicated monitoring ports
share the Uvicorn handlers. These guarantees apply to these Python handlers;
third-party and native backend logging have their own output policies.

## Management endpoint security

Besides the public inference endpoints (`/v1/*`, `/generate`, `/health`, ...),
the api_server also exposes **management endpoints**: weight updates
(`/update_weights`, `/init_weights_update_group`, `/update_weights_from_ipc`,
`/update_weights_from_distributed`, `/destroy_weights_update_group`), engine
lifecycle (`/sleep`, `/wakeup`, `/is_sleeping`, `/abort_request`,
`/terminate`) and the PD control plane (`/distserve/*`). These endpoints can
replace model weights, offload the engine or terminate the process, so they
must not be reachable by untrusted clients.

By default the management plane is **gated, not disabled**. Each management
request is checked in order:

1. The source is the **loopback interface** (`127.0.0.1` / `::1`) — allowed.
   Same-host RL loops (XTuner, checkpoint-engine) keep working with zero
   configuration.
2. The request carries a valid `Authorization: Bearer <key>` for
   `--management-key` **or** `--api-keys` — allowed.
3. `--allow-insecure-management` was given — allowed, with a warning logged
   (this restores the exact legacy behavior).
4. Otherwise the request gets `403` with remediation steps in the body:

```json
{
  "error": "management endpoint requires authentication for non-loopback clients",
  "remediation": [
    "add --management-key <key> and send 'Authorization: Bearer <key>'",
    "or start with --allow-insecure-management to restore legacy behavior",
    "or use --management-api-mode=separate-port for hard isolation"
  ]
}
```

Every management request is audited at INFO level
(`management <method> <path> from <client host>`), and startup logs a warning
when management endpoints are remotely reachable without any key.

### Placement modes

| `--management-api-mode` | Behavior                                                                               |
| ----------------------- | -------------------------------------------------------------------------------------- |
| `auto` (default)        | Management endpoints stay on the main port behind the gate above.                      |
| `separate-port`         | Management endpoints move to a dedicated listener; the main port answers 404 for them. |
| `off`                   | Management endpoints are not mounted at all.                                           |

With `separate-port`, choose the listener with `--management-api-port`
(required, must differ from `--server-port` and `--monitoring-port`) and
`--management-api-host` (default `127.0.0.1`: same-host RL clients work out of
the box; cross-node PD control planes should set an intranet IP instead). In
DP mode, each replica gets its own management port (`port`, `port + 1`, ...),
like `--monitoring-port`.

```shell
lmdeploy serve api_server <model> \
    --management-api-mode separate-port \
    --management-api-port 23334 \
    --management-key <key>

curl -s -X POST -H 'Authorization: Bearer <key>' localhost:23334/sleep
```

`/terminate` keeps its own `--allow-terminate-by-client` switch on top of this
gate: both must allow the request.

## RESTful API

LMDeploy's RESTful API is compatible with the following three OpenAI interfaces:

- /v1/chat/completions
- /v1/models
- /v1/completions

For `/v1/chat/completions`, content arrays must contain objects with a supported `type`.
Unknown or missing block types and non-object blocks return HTTP 400 before generation, including when `stream=true`.
The error message identifies the location, for example `messages[0].content[1].type`; unsupported blocks are not silently removed.

You can overview and try out the offered RESTful APIs by the website `http://0.0.0.0:23333` as shown in the below image after launching the service successfully.

![swagger_ui](https://github.com/InternLM/lmdeploy/assets/4560679/b891dd90-3ffa-4333-92b2-fb29dffa1459)

If you need to integrate the service into your own projects or products, we recommend the following approach:

### Sampling defaults

Explicit request sampling parameters override model/server defaults. If neither
provides a temperature, LMDeploy uses `temperature=1.0`. To retain the previous
fallback behavior, explicitly set `temperature=0.8`. Greedy decoding is unchanged.

Set `top_k=0` or `top_k=-1` to disable top-k filtering, including when overriding
a positive model/server default. Both values are normalized to `0` before reaching
the inference backend. Values below `-1` are rejected. This applies to Chat
Completions, Completions, Responses, Anthropic Messages, `/generate`, and Python
`GenerationConfig`. With the OpenAI Python client, pass `extra_body={"top_k": -1}`.

### Inspect the rendered chat prompt

Set `return_prompt_text=true` on `/v1/chat/completions` to include the rendered `prompt_text` in the response. With the Python OpenAI client, pass `extra_body={"return_prompt_text": True}`; raw JSON may use either the top-level field or the same nested object, with the top-level value taking precedence. Streaming includes the prompt in the first chunk of each choice. The value is the actual template output, so reasoning-effort markers depend on the model's template. Raw `input_ids` requests have no rendered prompt and return `null`. The field is omitted unless requested.

### Return chat token IDs

Set `return_token_ids=true` on `/v1/chat/completions` to return `prompt_token_ids`
at the response's top level and generated `output_ids` in each choice. With the
Python OpenAI client, pass `extra_body={"return_token_ids": True}`. Raw JSON
accepts either the top-level field or the same nested object; the top-level value
takes precedence. The new `prompt_token_ids` field is omitted unless requested,
independently of `return_prompt_text` and logprobs.

The prompt IDs are copied from the input prepared for generation, including chat
template tokens; they are not reconstructed by tokenizing `prompt_text`. Raw
`input_ids` requests also return the prepared IDs, even without rendered text.

For example, a non-streaming response includes:

```json
{
  "prompt_token_ids": [101, 102, 103],
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "..."},
      "output_ids": [201, 202],
      "finish_reason": "stop"
    }
  ]
}
```

Streaming includes the complete prompt IDs on each choice's first data chunk,
even if it has no visible text. With `n > 1`, the field may therefore appear in
multiple chunks; merged choices share one top-level copy. Store one complete
prompt list and concatenate only the incremental `output_ids` separately for
each choice. Usage-only chunks do not include prompt IDs.

Token IDs can support fixed-sequence scoring and debugging of control tokens.
They do not themselves request logprobs or change the existing filtering of stop
tokens in `output_ids`. Preserve the model/tokenizer revisions and inference
configuration for replay; multimodal requests also need the original media and
preprocessing configuration.

### Return more chat logprobs with PyTorch

Start with `--backend pytorch --logprobs-mode raw_logprobs`. Chat requests accept
`0 <= top_logprobs <= vocab_size`, using the loaded model's output vocabulary,
including multi-process engines. For a 154880-token model, add
`"logprobs": true, "top_logprobs": 154880, "max_completion_tokens": 1` to a request.
Oversized counts return HTTP 400; TurboMind retains its limit of 20.

Raw logprobs precede temperature, penalties, and sampling filters. For distribution
analysis, include the selected token's outer score when absent from `top_logprobs`.
Low-precision scores have rounding error; a full returned distribution can be renormalized for analysis.
Unmapped vocabulary IDs use `token_id:<id>` with unavailable bytes. Full-vocabulary
responses are large; keep the output-token budget small.

Streaming and non-streaming Chat are supported. Responses ignores `top_logprobs`;
Messages' `return_logprob` returns only generated-token scores.

### Integrate with `OpenAI`

With the default response parser, `json_object`, `json_schema`, and `regex_schema` constrain the entire generated sequence. These modes disable thinking through the chat template and return the constrained output in `content`, including in streams. Protocol-like strings inside the answer remain literal data. Required tool calls use their own tagged grammar and can still include reasoning.

A nonempty final assistant message is treated as a continuation of that message. Plain-text prefills continue in `content`; a prefill ending inside an explicit `<think>` block continues in the reasoning channel.

Raw JSON requests also accept `enable_thinking` and `media_io_kwargs` inside `extra_body`, with top-level values taking precedence. Prefer `chat_template_kwargs={"enable_thinking": false}` for new integrations; the top-level `enable_thinking` option is deprecated.

Here is an example of interaction with the endpoint `v1/chat/completions` service via the openai package.
Before running it, please install the openai package by `pip install openai`

```python
from openai import OpenAI
client = OpenAI(
    api_key='YOUR_API_KEY',
    base_url="http://0.0.0.0:23333/v1"
)
model_name = client.models.list().data[0].id
response = client.chat.completions.create(
  model=model_name,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": " provide three suggestions about time management"},
  ],
    temperature=0.8,
    top_p=0.8
)
print(response)
```

If you want to use async functions, may try the following example:

```python
import asyncio
from openai import AsyncOpenAI

async def main():
    client = AsyncOpenAI(api_key='YOUR_API_KEY',
                         base_url='http://0.0.0.0:23333/v1')
    model_cards = await client.models.list()._get_page()
    response = await client.chat.completions.create(
        model=model_cards.data[0].id,
        messages=[
            {
                'role': 'system',
                'content': 'You are a helpful assistant.'
            },
            {
                'role': 'user',
                'content': ' provide three suggestions about time management'
            },
        ],
        temperature=0.8,
        top_p=0.8)
    print(response)

asyncio.run(main())
```

You can invoke other OpenAI interfaces using similar methods. For more detailed information, please refer to the [OpenAI API guide](https://platform.openai.com/docs/guides/text-generation)

### Tools

May refer to [api_server_tools](./api_server_tools.md).

### Anthropic-Compatible Endpoints

May refer to [api_server_anthropic](./api_server_anthropic.md).

### OpenAI Responses-Compatible Endpoint

May refer to [api_server_responses](./api_server_responses.md).

### Integrate with Java/Golang/Rust

May use [openapi-generator-cli](https://github.com/OpenAPITools/openapi-generator-cli) to convert `http://{server_ip}:{server_port}/openapi.json` to java/rust/golang client.
Here is an example:

```shell
$ docker run -it --rm -v ${PWD}:/local openapitools/openapi-generator-cli generate -i /local/openapi.json -g rust -o /local/rust

$ ls rust/*
rust/Cargo.toml  rust/git_push.sh  rust/README.md

rust/docs:
ChatCompletionRequest.md  EmbeddingsRequest.md  HttpValidationError.md  LocationInner.md  Prompt.md
DefaultApi.md             GenerateRequest.md    Input.md                Messages.md       ValidationError.md

rust/src:
apis  lib.rs  models
```

### Integrate with cURL

cURL is a tool for observing the output of the RESTful APIs.

- list served models `v1/models`

```bash
curl http://{server_ip}:{server_port}/v1/models
```

- chat `v1/chat/completions`

```bash
curl http://{server_ip}:{server_port}/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "intern-s2-preview",
    "messages": [{"role": "user", "content": "Hello! How are you?"}]
  }'
```

- text completions `v1/completions`

```shell
curl http://{server_ip}:{server_port}/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
  "model": "llama",
  "prompt": "two steps to build a house:"
}'
```

- score input tokens with the direct PyTorch `/generate` endpoint

Start the server with `--backend pytorch --logprobs-mode raw_logprobs`, then
set `return_logprob` and `logprob_start_len`:

```bash
curl http://{server_ip}:{server_port}/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "input_ids": [1234, 5678, 9012],
    "return_logprob": true,
    "logprob_start_len": 0,
    "max_tokens": 0
  }'
```

`meta_info.input_token_logprobs` is emitted once. For
`N=logprob_start_len`, rows align with the processed source token ids after
position `N`, and every entry is `[value, token_id]`; the boundary token itself
is not emitted. With direct `input_ids`, this is `input_ids[N + 1:]`; with
`prompt` or image input, the boundary is checked after tokenization and VLM
placeholder expansion. At least one token must follow the boundary; otherwise
the endpoint rejects the request. Both streaming and non-streaming forms return
one terminal payload; streaming then emits `[DONE]`.

For supported MoE models served with `--enable-return-routed-experts`, set
`return_routed_experts: true` to request `meta_info.routed_experts` in the same
response. The expert rows follow the existing `routed_experts_start_len` offset,
independently of the logprob start position.

This direct route requires `max_tokens=0` and speculative decoding disabled.
Input scoring is not available for TurboMind, DistServe, proxy `/generate`, or
the OpenAI/Anthropic/Responses schemas.

## Launch multiple api servers

Following are two steps to launch multiple api servers through torchrun. Just create a python script with the following codes.

1. Install [LMDeploy Router](proxy_server.md#installation), then start it with `lmdeploy-router --host 0.0.0.0 --port 8000 --policy round_robin`. Use its reachable address as the proxy URL.
2. Launch the script through `torchrun --nproc_per_node 2 script.py InternLM/internlm2-chat-1_8b --proxy_url http://{proxy_node_name}:{proxy_node_port}`.**Note**: Please do not use `0.0.0.0:8000` here, instead, we input the real ip name, `11.25.34.55:8000` for example.

```python
import os
import socket
from typing import List, Literal

import fire


def get_host_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
    finally:
        s.close()
    return ip


def main(model_path: str,
         tp: int = 1,
         proxy_url: str = 'http://127.0.0.1:8000',
         port: int = 23333,
         backend: Literal['turbomind', 'pytorch'] = 'turbomind'):
    local_rank = int(os.environ.get('LOCAL_RANK', -1))
    world_size = int(os.environ.get('WORLD_SIZE', -1))
    local_ip = get_host_ip()
    if isinstance(port, List):
        assert len(port) == world_size
        port = port[local_rank]
    else:
        port += local_rank * 10
    if (world_size - local_rank) % tp == 0:
        rank_list = ','.join([str(local_rank + i) for i in range(tp)])
        command = f'CUDA_VISIBLE_DEVICES={rank_list} lmdeploy serve api_server {model_path} '\
                  f'--server-name {local_ip} --server-port {port} --tp {tp} '\
                  f'--proxy-url {proxy_url} --backend {backend}'
        print(f'running command: {command}')
        os.system(command)


if __name__ == '__main__':
    fire.Fire(main)
```

## Returning incremental routed experts (PyTorch)

For MoE router replay, enable `PytorchEngineConfig.enable_return_routed_experts`
(or `--enable-return-routed-experts` when serving) and set
`return_routed_experts=True` on each request. The optional
`routed_experts_start_len` selects the first routing row to return:

- Available in Python `GenerationConfig`, `/generate`, `/v1/chat/completions`,
  and [`/v1/messages`](./api_server_anthropic.md).
  The chat endpoint accepts the field at the top level or inside `extra_body`.
  This is an LMDeploy extension, not a standard OpenAI or Anthropic field.
  It is not supported by the TurboMind backend.
- Defaults to `0`, preserving full-history responses. It must be a non-negative
  integer (not a boolean, float, or string), no greater than the processed input
  length after tokenization/template application and multimodal expansion.
- For processed prompt length `P` and generated length `G`, normal routing rows
  cover `[routed_experts_start_len, P + G - 1)`. The last generated token has not
  been forwarded through the model yet. A slice with no remaining rows is empty;
  missing routing data remains absent. The option does not enable collection.
- Slicing occurs on final finish/cancel output, before the Ray shared-store put
  when enabled; local array output is sliced as well. The response representation
  is unchanged. Prefix-cache matching, cached routing history, GPU collection,
  and target/MTP accepted-route selection are unchanged. Prefix reuse can extend
  beyond this offset; the offset is not a cache boundary.

For example, the following OpenAI client options request only routing rows
starting at position 4 (the processed prompt must contain at least 4 tokens):

```python
extra_body = {
    'return_routed_experts': True,
    'routed_experts_start_len': 4,
}
# Pass extra_body=extra_body to client.chat.completions.create(...).
```

For `/generate`, put both fields directly in the JSON request body. In Python,
use `GenerationConfig(return_routed_experts=True, routed_experts_start_len=4)`.

For partial continuation, suppose input `A B C` generates `D E` before pausing.
The client retains routing rows for `A B C D` (4 rows). Resume with input
`A B C D E` and offset **4**, not 5: if the next output is `F G`, the returned
rows are `E F`. Appending them to the retained rows restores the full 6-row
history. In general, use `len(resumed_prompt_ids) - 1` only when the retained
routing history covers exactly that unchanged token prefix. The client must
verify lengths and concatenate the slices; this PR does not implement client
continuation logic. Edited history or inserted tool tokens need separate
continuity checks. Old servers may ignore the new field, so clients must check
returned lengths rather than silently appending a full-history response.

This reduces repeated returned routing rows, not GPU-to-CPU collection,
internal cache storage, or the final full history required by training.

## FAQ

1. When user got `"finish_reason":"length"`, it means the session is too long to be continued. The session length can be
   modified by passing `--session_len` to api_server.

2. When OOM appeared at the server side, please reduce the `cache_max_entry_count` of `backend_config` when launching the service.

3. How does the API server handle the strings in a request's `stop` field?

   - **Single-token stop strings.** If the model's tokenizer encodes the string on its own as one token, the engine stops when it generates any matching token ID. Several vocabulary entries can contain the same string. If there are more than five candidates, LMDeploy keeps up to five whose decoded text exactly equals the stop string. If no candidates remain, it uses the ID produced by encoding the string itself. Generating the same text over several tokens does not trigger this ID check.
   - **Multi-token stop strings in GLM chat.** On `/v1/chat/completions`, when the GLM token-ID parser is active and `ignore_eos` is false (the default), the server matches these strings in the assistant's `content`, including across output chunks. For example, with `stop=["STOP_HERE"]`, the model can mention `STOP_HERE` in its reasoning or in a tool call and continue. If the assistant's content is `answerSTOP_HEREtail`, the default response contains only `answer`. This works for both streaming and non-streaming requests. Single-token strings in the same request still use the engine's ID check.
   - **Client-side matching.** On `/v1/completions`, or on `/v1/chat/completions` with a parser configuration that does not support GLM content matching, the server skips multi-token stop strings. To stop at one of these strings, use a streaming client, check the accumulated text after each chunk, and exit the loop when it matches. A stop string can start in one chunk and end in the next.

4. To customize a chat template, please refer to [chat_template.md](../advance/chat_template.md).
