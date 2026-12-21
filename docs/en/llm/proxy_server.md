# Request Distributor Server

The built-in proxy server and the `lmdeploy serve proxy` command have been removed. Use [LMDeploy Router](https://github.com/DeepLink-org/router) to distribute requests across LMDeploy API server instances.

## Installation

Download a wheel matching your platform from [LMDeploy Router releases](https://github.com/DeepLink-org/router/releases) and install it with `python -m pip install /path/to/lmdeploy_router-<version>-<tags>.whl` (replace the path with the downloaded file).

For example, install the v0.1.0 wheel for Linux x86_64 directly:

```shell
python -m pip install https://github.com/DeepLink-org/router/releases/download/v0.1.0/lmdeploy_router-0.1.0-py3-none-linux_x86_64.whl
lmdeploy-router --help
```

## Startup

The deployment modes described in this guide support **one model name per `lmdeploy-router` process**. All API server instances registered with that process must serve the same model and expose the same model name; if `--model-name` is set, use the same value for every instance. Deploy different model names behind separate router processes and ports. The regular routing mode shown below does not filter workers by the request's `model`, so registering different model names can send requests to workers that do not support the requested model.

Start the router first. API servers can register dynamically, so no worker URLs are required at startup:

```shell
lmdeploy-router --host 0.0.0.0 --port 8000 --policy round_robin
```

In another terminal on the same machine, start an API server with `--proxy-url` pointing to the router:

```shell
lmdeploy serve api_server InternLM/internlm2-chat-1_8b \
    --server-name 127.0.0.1 \
    --server-port 23333 \
    --proxy-url http://127.0.0.1:8000
```

Start additional instances of the same model on other GPUs or machines with the same router URL. For multi-machine deployments, set `--proxy-url` to the router's reachable address and `--server-name` to a local IP address of each API server's machine that the router can reach. `--server-name` is used both for listening and for the worker URL registered with the router, so leaving it at the default `0.0.0.0` does not advertise a reachable remote worker address. The router itself can still listen on `--host 0.0.0.0`.

For example, if the router runs on `10.0.0.10` and the API server runs on `10.0.0.20`, run the following command on `10.0.0.20`:

```shell
lmdeploy serve api_server InternLM/internlm2-chat-1_8b \
    --server-name 10.0.0.20 \
    --server-port 23333 \
    --proxy-url http://10.0.0.10:8000
```

Clients can use the router URL to access the OpenAI-compatible endpoints, including `/v1/models`, `/v1/chat/completions`, and `/v1/completions`. For the same-machine example above:

```shell
curl http://127.0.0.1:8000/v1/models
```

## Node Management

API servers register through `--proxy-url`. Query all workers managed by the router with:

```shell
curl http://127.0.0.1:8000/list_workers
curl http://127.0.0.1:8000/workers
```

`/list_workers` returns worker URLs in `urls`; `/workers` returns detailed entries in `workers`, including `url`, `is_healthy`, and `worker_type`. Both include workers configured statically and registered dynamically. Use `/liveness` to check whether the router is running before workers are available.

`/nodes/status` only reports metadata registered through `/nodes/add`, including registrations made by LMDeploy's `--proxy-url`. It can return `{}` while the router has workers added through other paths. Query model names separately through `/v1/models`; worker metadata may report `model_id` as `unknown`.

To remove a node, send its URL in a JSON body:

```shell
curl -X POST http://127.0.0.1:8000/nodes/remove \
    -H 'Content-Type: application/json' \
    -d '{"url": "http://127.0.0.1:23333"}'
```

LMDeploy Router also supports `/nodes/add` and `/nodes/remove`. See its [LMDeploy support guide](https://github.com/DeepLink-org/router/blob/main/docs/lmdeploy_support_guide.md) for request formats and deployment details. The old proxy's Swagger UI and `proxy_config.json` are no longer provided.

The old `/nodes/terminate_all` endpoint is no longer available. To stop API servers, terminate the processes you own or, if they were started with `--allow-terminate-by-client`, send `GET /terminate` directly to each API server. Use `POST /nodes/remove` to unregister their URLs from the router; unregistering a worker does not terminate its process.

:::{note}
`GET /terminate` sits behind the
[management endpoint gate](api_server.md#management-endpoint-security): the router
and api_servers must share a `--management-key` / `--api-keys` token for remote
terminations, run on the same host, or set `--allow-insecure-management`.
The api_server also sends its registered bearer automatically when `--api-keys`
is configured.
:::

## Prefill/Decode Disaggregation

For PD disaggregation, start the router with the LMDeploy-specific mode:

```shell
lmdeploy-router --host 0.0.0.0 --port 8000 \
    --lmdeploy-pd-disaggregation \
    --policy round_robin
```

Then start PyTorch API servers with `--role Prefill` or `--role Decode` and the same `--proxy-url`. All Prefill and Decode instances registered with that router must serve the same model and expose the same model name. See the [PD disaggregation guide](../advance/pd_disaggregation.md) for a complete deployment and supported scope.

The PyTorch Mooncake PD backend defaults to 4 transfer threads per worker. All peers share the thread pool and the same number of submission slots.
Set `LMDEPLOY_PD_TRANSFER_THREADS` to a positive integer before starting the API server to override this count. The setting is also forwarded to Ray workers. For example:

```shell
export LMDEPLOY_PD_TRANSFER_THREADS=8
```

With the Rust lmdeploy-router's full-prefill PD path, Prefill processes images and transfers the complete prompt KV/state cache, first output token, expanded token IDs, media identities, and continuation positions. Decode retains the original multimodal request without downloading or preprocessing images during normal decode. If preemption requires local recomputation, Decode asynchronously loads and preprocesses the media, verifies its content and positions against Prefill, and resumes the original request. The materialized inputs remain available until the request ends, including for subsequent recomputations. Image URLs/paths must remain accessible and unchanged until the first recomputation; base64 images are retained with the request. The handoff does not transfer images or vision embeddings. This uses handoff version 4; update Prefill, Decode, and the router together. No additional deployment flag is required.

## Routing Policies

Select a policy with `--policy`, for example `round_robin`, `random`, `power_of_two`, or `consistent_hash`. The old `--routing-strategy` and `--serving-strategy` options do not apply to LMDeploy Router. Refer to the [Router documentation](https://github.com/DeepLink-org/router) and `lmdeploy-router --help` for supported policies and configuration options.
