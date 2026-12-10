# LMDeploy-DistServe

## Key Components

1. ​**Router Service**: Coordinates between prefill/decode engines
2. ​**Migration Manager**: Facilitates high-performance memory sharing

## Installation

```
# Inference Engine
pip install lmdeploy[all] >= 0.7.0

# Transfer Engine
pip install dlslime>=0.0.2
```

## Quick Start

PD disaggregation requires a complete prompt block table. Configurations that use
sliding-window KV eviction are rejected at scheduler startup. A failed Decode
admission uses `revoke_unclaimed` to reclaim an unclaimed export without cancelling
another reader. Older Prefill workers reject this action; their normal request
cleanup or lease timeout still reclaims the export. Upgrade both P and D workers
to enable conditional cleanup.

A PD disaggregated deployment of internlm2_5-7b-chat is shown below:

### 1. Launch Router Service

Install [LMDeploy Router](../../../docs/en/llm/proxy_server.md#installation) using a wheel from its [releases](https://github.com/DeepLink-org/router/releases).

```shell
lmdeploy-router --host 0.0.0.0 --port 8000 --lmdeploy-pd-disaggregation --policy round_robin
```

LMDeploy-DistServe support both NVLink and RDMA for kvcache transferring from Prefill Engine to Decode Engine. RDMA is default model. Set `--lmdeploy-migration-protocol nvlink` for NVLink transport.

### 2. Configure Endpoints

First deploy your prefill and decode engines.

```shell
# Prefill Engine
CUDA_VISIBLE_DEVICES=0 lmdeploy serve api_server internlm/internlm2_5-7b-chat --server-port 23333 --role Prefill --proxy-url http://127.0.0.1:8000 --backend pytorch
# Decode Engine
CUDA_VISIBLE_DEVICES=1 lmdeploy serve api_server internlm/internlm2_5-7b-chat --server-port 23334 --role Decode --proxy-url http://127.0.0.1:8000 --backend pytorch
```

By now, only **Pytorch backend** supports PD Disaggregation.

## API Usage

The PD router supports `POST /v1/chat/completions`, `POST /v1/completions`,
`POST /v1/responses`, and `POST /v1/messages`, including each endpoint's native
JSON and streaming responses. PD generation requires one prompt and one choice.
Messages requests must include `anthropic-version`.

`POST /v1/messages/count_tokens`, `POST /v1/encode`, and `GET /anthropic/v1/models`
are forwarded to one available worker without cache migration. `/generate`
remains unsupported by the PD router.

Responses requests must include all required context in `input`. Multi-turn
conversations are supported when the client sends the relevant message history
with each request. The current LMDeploy backend does not implement server-managed
Responses state: `previous_response_id`, `conversation`, response storage and
later retrieval/deletion, or background generation (`background=true`) and its
cancellation by response ID. These backend limitations apply to both PD and
non-PD deployments.

Upgrade the router and both P/D servers together. The router sends `pd_prefill`
requests with the original sampling settings. Prefill returns an internal v4
`pd_handoff` and expanded `prompt_token_ids`; Decode reuses those IDs while
retaining the original input for output parsing and deferred media recomputation.
Only Decode's native response is sent to the client.

```shell
# API Invoke
curl -X POST "http://localhost:8000/v1/completions" \
-H "Content-Type: application/json" \
-d '{"model": "internlm/internlm2_5-7b-chat", "temperature":0, "prompt": "Shanghai is a city that ", "max_tokens": 16, "stream": false}'
# Output
{
  "id":"2",
  "object":"text_completion",
  "created":1743662400,"
  model":"internlm/internlm2_5-7b-chat",
  "choices":[
    {
      "index":0,
      "text":" is very famous for its skyscrapers. It is also a city","logprobs":null,"finish_reason":"length"
    }
  ],
  "usage": {
    "prompt_tokens":7,"total_tokens":23,"completion_tokens":16
  }
}
```

## Trouble Shooting

### RDMA Connection Failed:

Make sure ibverbs is correctly installed:

```
# on Ubuntu
sudo apt install libibverbs-dev
# on CentOS
sudo yum install ibverbs-devel
```

```bash
ibstat        # Verify IB device status
ibv_devinfo   # Check device capabilities
```

### Check GPU Direct RDMA:

By now, lmdeploy-distserve use GPUDirect RDMA to perform KVTransfer. Make sure GPUDirect RDMA Driver is loaded to kernel.

```bash
lsmod | grep nv_peer_mem
# GPUDirect RDMA info will be printed If GPUDirect RDMA is correctly loaded.
```

### Connection Pool

Currently, if the ​​Proxy disconnects​​, the connection pool must be ​​warmed up again​​. A future enhancement could involve:

A ​​dedicated connection pool management server​​ (e.g., using ​​Raft-based tools like ETCD​​, as mentioned in ​​Mooncake​​) to improve ​​connection discovery​​ and avoid repeated warmups.

### Proxy

Do not add an engine nodes to **different proxy** because it is not supported and is not considered as a right usage by now.
