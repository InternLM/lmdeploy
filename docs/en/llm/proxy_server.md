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

In another terminal, start an API server with `--proxy-url` pointing to the router:

```shell
lmdeploy serve api_server InternLM/internlm2-chat-1_8b \
    --server-port 23333 \
    --proxy-url http://127.0.0.1:8000
```

Start additional instances of the same model on other GPUs or machines with the same router URL. For multi-machine deployments, replace `127.0.0.1` with the router's reachable IP address or hostname, and ensure the router can reach each API server. `0.0.0.0` is a bind address, not a destination URL.

Clients can use the router URL to access the OpenAI-compatible endpoints, including `/v1/models`, `/v1/chat/completions`, and `/v1/completions`. For example:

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

## Prefill/Decode Disaggregation

For PD disaggregation, start the router with the LMDeploy-specific mode:

```shell
lmdeploy-router --host 0.0.0.0 --port 8000 \
    --lmdeploy-pd-disaggregation \
    --policy round_robin
```

Then start PyTorch API servers with `--role Prefill` or `--role Decode` and the same `--proxy-url`. All Prefill and Decode instances registered with that router must serve the same model and expose the same model name. See the [DistServe deployment guide](../../../lmdeploy/pytorch/disagg/README.md) for an example.

## Routing Policies

Select a policy with `--policy`, for example `round_robin`, `random`, `power_of_two`, or `consistent_hash`. The old `--routing-strategy` and `--serving-strategy` options do not apply to LMDeploy Router. Refer to the [Router documentation](https://github.com/DeepLink-org/router) and `lmdeploy-router --help` for supported policies and configuration options.
