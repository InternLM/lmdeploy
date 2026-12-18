# GLM-5.3-Flash

## Introduction

LMDeploy supports the GLM-5.3-Flash vision-language model with the PyTorch engine.
This guide describes deployment on a single server with eight GPUs, using data parallelism (DP8)
and expert parallelism (EP8), with MTP speculative decoding and local prefix caching enabled.
The service provides an OpenAI-compatible API. Mooncake Store can be enabled as needed.

Prefill and decode run on the same set of GPUs. `lmdeploy-router` provides a single entry point
and distributes requests to the DP ranks.

## Environment Setup

This deployment uses one Linux server with eight NVIDIA H200 GPUs and GLM-5.3-Flash weights
in FP8 format. The weight directory should contain the model configuration, tokenizer,
chat template, and MTP weights.
The examples use `/path/to/GLM-5.3-Flash` for the model directory; replace it with the actual path.

Follow the [installation guide](../get_started/installation.md) to install LMDeploy from the latest
source. This guide uses the PyTorch engine, so disable the TurboMind build during installation:

```shell
DISABLE_TURBOMIND=1 pip install 'lmdeploy[serve] @ git+https://github.com/InternLM/lmdeploy.git'
```

Install inference dependencies compatible with your CUDA and PyTorch versions, including DeepGEMM,
FlashMLA, FlashAttention, Flash Linear Attention, and TileLang. Refer to the repository's
[Dockerfile](../../../docker/Dockerfile) and
[third-party dependency build script](../../../docker/prepare_3rdparty_wheel.sh)
for versions and build instructions. If your image already includes these dependencies,
you can reuse its environment.

Deployment and accuracy validation were completed on 2026-12-01 using LMDeploy
[`3d6f0bbf`](https://github.com/InternLM/lmdeploy/commit/3d6f0bbfceda3095d7959c72d534f9bb385f15ae).
The test environment used Python 3.12.3, PyTorch 2.12.1+cu130, Transformers 5.17.0,
and Ray 2.58.0, with approximately 1.7 TiB of host memory.
Use this version combination as a reference when reproducing the results.

Ensure that `HF_HOME` points to a writable directory. Each Ray worker creates its own model code
cache under this directory. If the shared weight cache is read-only, specify its path separately
with `HF_HUB_CACHE`.

Install the Router. The following command is for Linux x86_64:

```shell
pip install https://github.com/DeepLink-org/router/releases/download/v0.1.0/lmdeploy_router-0.1.0-py3-none-linux_x86_64.whl
```

Verify that the following commands are available:

```shell
lmdeploy serve api_server --help
lmdeploy-router --help
```

## Deploy the Service

Local prefix caching is used by default. Start the Router first, then start LMDeploy
in another terminal.

### Start the Router

```shell
lmdeploy-router \
    --host 0.0.0.0 \
    --port 8800 \
    --policy sticky_least_loaded \
    --intra-node-data-parallel-size 1 \
    --request-timeout-secs 18000 \
    --prometheus-host 0.0.0.0 \
    --prometheus-port 6700
```

Only one Router is needed for a single-node deployment. LMDeploy registers each DP rank's API
address separately with the Router, so `--intra-node-data-parallel-size` is set to `1` here.
`sticky_least_loaded` preserves session affinity while assigning new sessions based on the number
of requests currently being processed.

### Start LMDeploy

Run the following command to start the single-node DP8/EP8 service:

```shell
export LMDEPLOY_DP_MASTER_ADDR=127.0.0.1
export LMDEPLOY_DP_MASTER_PORT=9300

lmdeploy serve api_server /path/to/GLM-5.3-Flash \
    --backend pytorch \
    --tp 1 \
    --dp 8 \
    --ep 8 \
    --dtype auto \
    --model-name GLM-5.3-Flash \
    --server-name 0.0.0.0 \
    --server-port 9000 \
    --monitoring-port 29100 \
    --distributed-executor-backend ray \
    --proxy-url http://127.0.0.1:8800 \
    --enable-prefix-caching \
    --max-batch-size 32 \
    --cache-max-entry-count 0.7 \
    --max-prefill-token-num 8192 \
    --session-len 524288 \
    --reasoning-parser default \
    --tool-call-parser glm47 \
    --speculative-algorithm deepseek_mtp \
    --speculative-num-draft-tokens 5 \
    --prefill-save-alignment 64 \
    --prefix-cache-state-budget 32 \
    --prefix-cache-decode-save-first \
    --prefix-cache-decode-state-interval 1024 \
    --prefill-save-last-only \
    --trust-remote-code
```

The default value of `--tp` is `1`. Explicitly setting `--tp 1` has the same deployment behavior
as omitting the option.
`--model-name` is the model name exposed by the service; the `model` field in client requests
must match it.

The main parameters are described below:

| Parameter                                   | Description                                                                                                    |
| ------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `--tp 1 --dp 8 --ep 8`                      | Use eight GPUs. Non-expert components use DP, and experts are distributed across eight EP ranks.               |
| `--distributed-executor-backend ray`        | Use the Ray distributed executor.                                                                              |
| `--max-batch-size 32`                       | Maximum batch size per DP rank. Adjust it for GPU memory and request concurrency.                              |
| `--cache-max-entry-count 0.7`               | Fraction of available GPU memory used to allocate the KV cache.                                                |
| `--max-prefill-token-num 8192`              | Token budget for a single prefill iteration.                                                                   |
| `--session-len 524288`                      | Maximum session length, including input and output. It must match the context length supported by the weights. |
| `--speculative-num-draft-tokens 5`          | Propose five draft tokens per MTP step for the main model to verify and accept.                                |
| `--prefill-save-alignment 64`               | Align prefill state checkpoints to 64-token boundaries.                                                        |
| `--prefix-cache-state-budget 32`            | Reserve additional state slots for prefix caching, increasing GPU memory usage.                                |
| `--prefix-cache-decode-save-first`          | Save a state checkpoint at the first safe aligned boundary after the input ends.                               |
| `--prefix-cache-decode-state-interval 1024` | After the first checkpoint, save subsequent decode states at 1024-token intervals.                             |
| `--prefill-save-last-only`                  | Save only the last safe, aligned, reusable checkpoint in each prefill iteration.                               |

`--dtype auto` is the default. It selects the computation dtype from the model configuration:
on H200, BF16 configurations use BF16, FP16 configurations use FP16, and FP32 or unspecified
configurations fall back to FP16. This option does not change the FP8 quantization format
of the weights. KV cache quantization is configured separately. The command above retains
the default `quant_policy=0`, without enabling FP8 KV cache quantization.

This example uses the default state cache implementation. If you enable
[ReplaySSM](../advance/replayssm.md), remove `--prefix-cache-decode-save-first` and set
`--prefix-cache-decode-state-interval` to `0` when using MTP or Store.

`--session-len` only sets the allowed length limit. It does not guarantee that every concurrent
request can use the full 512K context. Adjust the batch size, session length, and cache budget
based on the KV cache capacity reported in the startup logs.
To disable MTP, remove both `--speculative-*` options.

## Optional: Enable Mooncake Store

Enable Mooncake Store to reuse prefix caches across DP ranks or store prefix caches in host memory.
Its benefits depend on prefix reuse and cache transfer overhead. Skip this section if you only
need local prefix caching.

### Install Mooncake

For CUDA 12, use the following installation command:

```shell
pip install mooncake-transfer-engine==0.3.12.post1
```

For CUDA 13, use `mooncake-transfer-engine-cuda13==0.3.12.post1`.
Follow the [Mooncake installation instructions](https://github.com/kvcache-ai/Mooncake)
to prepare `mooncake_master`, and verify that the following command is available:

```shell
mooncake_master --help
```

The Store configuration below uses RDMA. Configure the RDMA devices, drivers, and memory lock
limits appropriately. When running in a container, also expose the RDMA devices to the container.

### Start Mooncake Master

```shell
mooncake_master \
    -rpc_port=50051 \
    -metrics_port=50052 \
    -rpc_thread_num=4 \
    -default_kv_lease_ttl=30000 \
    -eviction_high_watermark_ratio=0.95 \
    -eviction_ratio=0.1 \
    -logtostderr
```

`-metrics_port=50052` assigns a separate port to the Master's
[HTTP management and metrics service](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/getting_started/observability.md),
avoiding a conflict between the default port `9003` and the LMDeploy API.

Check that the Master is ready:

```shell
curl --noproxy '*' --fail http://127.0.0.1:50052/health
```

Save the following configuration as `mooncake_config.json`:

```json
{
    "mode": "embedded",
    "metadata_server": "P2PHANDSHAKE",
    "master_server_address": "127.0.0.1:50051",
    "global_segment_size": "128GB",
    "local_buffer_size": "4GB",
    "protocol": "rdma",
    "device_name": "mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7",
    "enable_offload": false
}
```

`master_server_address` points to the Master started above. Replace `device_name` with the RDMA
device names available on your server, which you can list with `ibv_devices`.
The loopback addresses in this example require these services to share a network namespace.
For separate containers, use host networking or mutually reachable addresses.

> **Note:** Store memory settings apply to each worker, rather than the entire server.
> With the DP8/EP8 configuration above, `global_segment_size` across eight workers totals
> approximately 1 TiB, and `local_buffer_size` requires approximately another 32 GiB.
> Adjust these values for the available host memory, leaving room for model loading
> and other processes.

### Connect to LMDeploy

Keep Mooncake Master running. In the terminal where you start LMDeploy, set the absolute path
to the configuration file:

```shell
export MOONCAKE_CONFIG_PATH=/path/to/mooncake_config.json
```

Append the following option to the earlier `lmdeploy serve api_server` command:

```text
--kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}'
```

Continue using `--distributed-executor-backend ray`; Mooncake Store does not support the `mp`
executor. If LMDeploy is already running, restart it with the additional configuration.

## Call the Service

After the model has loaded and all DP ranks are ready, access the service through Router port
`8800`. The ports used in this example are listed below. Ensure that no other services use them:

| Service                                           | Port        | Purpose                                           |
| ------------------------------------------------- | ----------- | ------------------------------------------------- |
| Router                                            | 8800        | Single entry point for clients                    |
| Router metrics                                    | 6700        | Router Prometheus metrics                         |
| LMDeploy API                                      | 9000–9007   | Inference APIs for the eight DP ranks             |
| LMDeploy monitoring                               | 29100–29107 | `/health` and `/metrics` for each DP rank         |
| DP communication                                  | 9300        | Initialization communication between DP processes |
| Mooncake Master (optional)                        | 50051       | Used when Store is enabled                        |
| Mooncake Master management and metrics (optional) | 50052       | Master `/health` and `/metrics`                   |

When separate monitoring ports are enabled, use `29100–29107` for health checks and metrics.
In DP mode, each rank starts with an automatically detected local IP address.
Refer to the startup logs for the actual addresses, and replace `SERVER_IP` below
with the IP address from the logs:

```shell
SERVER_IP=192.0.2.10
for port in {29100..29107}; do
    curl --noproxy '*' --fail "http://${SERVER_IP}:${port}/health" || break
done
```

List the available models and send a chat request:

Even after all ranks are ready, access through the Router may require a short additional wait.
The model list request below retries temporary errors. Send the chat request after confirming
that the model list request succeeds. Reasoning content also uses the output token budget.
The example reserves `2048` tokens; adjust this budget to the complexity of the request.

```shell
curl --noproxy '*' --fail --retry 10 --retry-delay 2 --retry-connrefused \
    --max-time 10 http://127.0.0.1:8800/v1/models

curl --noproxy '*' --fail http://127.0.0.1:8800/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "GLM-5.3-Flash",
        "messages": [{"role": "user", "content": "Hello, please introduce yourself."}],
        "max_tokens": 2048,
        "stream": false
    }'
```

You can also use the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(api_key='EMPTY', base_url='http://127.0.0.1:8800/v1')
response = client.chat.completions.create(
    model='GLM-5.3-Flash',
    messages=[{'role': 'user', 'content': 'Hello, please introduce yourself.'}],
    max_tokens=2048,
)
print(response.choices[0].message.content)
```

When accessing the service from another machine, replace `127.0.0.1` with a reachable IP address
of the Router server. For more usage examples, see [API Server](../llm/api_server.md),
[Reasoning Content Parsing](../llm/api_server_reasoning.md), and
[Tool Calling](../llm/api_server_tools.md).

## Accuracy Evaluation

### Single-Node Deployment Validation

The single-node DP8/EP8 commands above were used to compare local prefix caching
with Mooncake Store.
Evaluation used EvalScope 1.12.0 and the default `standard (4 options)` version of MMMU-Pro.
Both configurations used the same data, prompt templates, and generation parameters.

The shared sampling parameters were `temperature=1.0`, `top_p=0.95`, `top_k=0`,
`repetition_penalty=1.0`, and `presence_penalty=0.0`. The data processing seed was `42`.
GPQA used a local adapter with a seed derived from the SHA256 of the question text to fix
the option order. With different distributed scheduling and cache modes, the same seed
does not guarantee identical output text.

The measured accuracy is shown below:

| Dataset      | LMDeploy | LMDeploy + Mooncake |
| ------------ | -------- | ------------------- |
| GPQA Diamond | 88.95%   | 89.14%              |
| AIME 2025    | 95.63%   | 95.52%              |
| GSM8K        | 97.19%   | 97.35%              |
| MMMU-Pro     | 82.66%   | 83.41%              |

Each configuration completed 5593 formal evaluations, with no request errors in the final records.
Scoring used only the final answer text. Samples that reached the output limit or had empty final
text remained in the denominator and were not selectively rerun.
The inputs and generation parameters were verified to match for every paired sample.
