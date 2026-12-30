# Prefill/Decode disaggregation with Mooncake

Prefill/Decode (PD) disaggregation separates prompt processing from token
generation. Prefill workers run the full prompt once; Decode workers import the
resulting caches and continue generation. The PyTorch engine uses
[Mooncake](https://github.com/kvcache-ai/Mooncake)'s transfer engine (TE) for a
zero-copy RDMA handoff of the complete prompt state.

## How it works

1. The router sends a request to a Prefill worker.
2. Prefill processes the complete prompt and exports:
   - target and draft attention KV blocks;
   - recurrent and auxiliary states for hybrid attention models;
   - the complete prompt block table and position information;
   - the first output token, its logprobs, and sampling state;
   - expanded token IDs and multimodal content identities.
3. Decode imports the transfer into its own cache pools and continues decoding
   without recomputing the prompt. The first token is returned from the
   transferred sampling state.
4. Prefill holds the source blocks until Decode releases them or the lease
   expires. Decode keeps its destination buffers quarantined if it cannot
   confirm that native I/O has stopped on every rank.

When Decode replaces a private KV block with a shared prefix block, new
forwards can use the shared block immediately. Decode retains the old block
until all tensor-parallel ranks finish the last forward that used it or the
workers drain. This prevents a new transfer from reusing the block while a
previous forward can still write to it, even after the session ends.

Mooncake TE registers each worker's GPU cache pools once, validates that both
peers expose a compatible execution schema, and then transfers only the selected
block ranges. Prefill and Decode may have different cache capacities and
different DP/EP layouts, but they must agree on the model execution contract.

PD can run together with the [Mooncake Store multi-level cache](./mooncake_store.md).
In that configuration Prefill uses `kv_both` to restore cached prefixes and
publish new ones, while Decode uses `kv_producer` to save decode checkpoints for
later turns. Decode must not use `kv_consumer` or `kv_both` with PD; this is
rejected at startup.

For multimodal requests, Prefill performs media loading and preprocessing and
hands off the media identities and continuation positions. Decode normally does
not download or preprocess the media. If preemption forces a local recomputation,
Decode reloads the media asynchronously and verifies its content and positions
against the Prefill handoff before resuming. Image URLs and paths must remain
accessible and unchanged until the first recomputation; base64 images are kept
with the request.

## Sage2.1-Flash FP8 with DFlash2

Run one Ray instance per role with matching checkpoints, verification mode and parallelism.
For a single eight-GPU node, use `--dp 4 --tp 1 --ep 4` on both instances.
Set `CUDA_VISIBLE_DEVICES=0,1,2,3` for Prefill and `4,5,6,7` for Decode.
Use separate `LMDEPLOY_DP_MASTER_PORT` values and non-overlapping API ports.
For eight GPUs per role, use `--dp 4 --tp 2 --ep 8` or `--dp 8 --tp 1 --ep 8`.
Register each DP rank with the router.

For each worker set `ROLE` to `Prefill` or `Decode`, set `PORT` to that worker's
first API port and set `TARGET` and `DRAFT` to the local checkpoint directories.

```bash
lmdeploy serve api_server "$TARGET" --model-name Sage2.1-Flash --backend pytorch \
  --server-port "$PORT" --role "$ROLE" --migration-backend Mooncake \
  --distributed-executor-backend ray --dp 4 --tp 1 --ep 4 --moe-backend deepgemm_mega_moe \
  --session-len 131072 --max-batch-size 16 --max-prefill-token-num 8192 \
  --enable-prefix-caching --prefix-cache-state-budget 16 --prefill-save-alignment 1024 \
  --speculative-algorithm dflash --speculative-draft-model "$DRAFT" \
  --speculative-num-draft-tokens 7 --enable-adaptive-verification --enable-abort-handling
```

Omit `--enable-adaptive-verification` on both sides for fixed K=7.
To enable target piecewise CUDA graphs, add `--piecewise-cudagraph-max-tokens 8192`
on both sides. Pure decode steps keep full CUDA graphs.
This path uses Mooncake TE and local prefix caching. Omit Store and decode checkpoint
options from the MTP example. Prefill exports the conditional candidate IDs
and probabilities for the first verification in the v4 handoff. With adaptive
verification it also exports the selector features. Decode uses its local
acceptance estimator and the remaining output length to plan verification.

## Supported scope

| Item             | Support                                                                                                                        |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| Backend          | PyTorch only                                                                                                                   |
| Transport        | Mooncake TE over RDMA; the backend requires at least one RDMA device                                                           |
| Device           | NVIDIA GPU with GPUDirect RDMA                                                                                                 |
| DCP              | `--dcp 1`; attention context parallelism is rejected                                                                           |
| Cache allocation | GPU only; `num_cpu_blocks` must be `0`                                                                                         |
| Block size       | Prefill and Decode must match on both `block_size` (logical block) and `kernel_block_size` (physical page)                     |
| KV eviction      | Complete prompt block table required; sliding-window eviction is rejected                                                      |
| Models           | PyTorch models with a compatible cache schema; validated with GLM-5.3-Flash (hybrid attention, MTP) and other supported models |

Prefill and Decode must use:

- the same model revision and weights;
- the same dtype and quantization;
- the same cache layout;
- the same attention TP configuration;
- the same MTP method and draft-token count, if MTP is enabled.

Their DP/EP sizes and cache capacities may differ. All workers registered with
one router must expose the same model name.

The current handoff protocol is version 4. Upgrade Prefill, Decode, and the
router together; a mixed deployment is rejected or can mis-handle requests.

## Deployment

The example below follows the validated GLM-5.3-Flash configuration: eight H200
GPUs, four for Prefill and four for Decode, DP4/EP4 per pool, Ray executor, local
prefix caching, and MTP with five draft tokens.

### 1. Install prerequisites

```shell
# CUDA 12
pip install mooncake-transfer-engine==0.3.14

# CUDA 13
pip install mooncake-transfer-engine-cuda13==0.3.14
```

Install [LMDeploy Router](https://github.com/DeepLink-org/router/releases) v0.1.2
or later. Earlier releases, including v0.1.1, reject
`--policy sticky_least_loaded` in PD mode and do not return `cache_block_ids`, so
they cannot run this walkthrough. Check RDMA devices before starting the workers:

```shell
ibv_devices
```

### 2. Start the Mooncake master and config

```bash
mooncake_master \
  -rpc_port=50051 \
  -rpc_thread_num=4 \
  -default_kv_lease_ttl=30000 \
  -eviction_high_watermark_ratio=0.95 \
  -eviction_ratio=0.1 \
  -logtostderr
```

```json
{
  "mode": "embedded",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "store-master:50051",
  "global_segment_size": "128GB",
  "local_buffer_size": "4GB",
  "protocol": "rdma",
  "device_name": "mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7",
  "enable_offload": false
}
```

Store is optional for PD. This deployment uses both levels of caching, so make
the JSON file available to every Ray worker at the `mooncake_config_path` used
in Steps 3 and 4.

### 3. Start the Prefill worker

```bash
export MC_TE_FILTERS=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7
export LMDEPLOY_DP_MASTER_ADDR=127.0.0.1
export LMDEPLOY_DP_MASTER_PORT=10500
export CUDA_VISIBLE_DEVICES=0,1,2,3

lmdeploy serve api_server /path/to/GLM-5.3-Flash \
  --dp 4 \
  --ep 4 \
  --backend pytorch \
  --model-name GLM-5.3-Flash \
  --server-port 20500 \
  --enable-prefix-caching \
  --max-batch-size 16 \
  --cache-max-entry-count 0.7 \
  --reasoning-parser default \
  --tool-call-parser glm47 \
  --max-prefill-token-num 8192 \
  --session-len 1048576 \
  --log-level INFO \
  --distributed-executor-backend ray \
  --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"mooncake_config_path":"/path/to/mooncake_config.json"}}' \
  --prefill-save-alignment 64 \
  --prefix-cache-state-budget 16 \
  --speculative-algorithm deepseek_mtp \
  --speculative-num-draft-tokens 5 \
  --prefill-save-last-only \
  --enable-abort-handling \
  --role Prefill \
  --migration-backend Mooncake
```

### 4. Start the Decode worker

```bash
export MC_TE_FILTERS=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7
export LMDEPLOY_DP_MASTER_ADDR=127.0.0.1
export LMDEPLOY_DP_MASTER_PORT=10700
export CUDA_VISIBLE_DEVICES=4,5,6,7

lmdeploy serve api_server /path/to/GLM-5.3-Flash \
  --dp 4 \
  --ep 4 \
  --backend pytorch \
  --model-name GLM-5.3-Flash \
  --server-port 20700 \
  --enable-prefix-caching \
  --max-batch-size 16 \
  --cache-max-entry-count 0.7 \
  --reasoning-parser default \
  --tool-call-parser glm47 \
  --max-prefill-token-num 512 \
  --session-len 1048576 \
  --log-level INFO \
  --distributed-executor-backend ray \
  --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"mooncake_config_path":"/path/to/mooncake_config.json"}}' \
  --prefill-save-alignment 64 \
  --prefix-cache-state-budget 16 \
  --speculative-algorithm deepseek_mtp \
  --speculative-num-draft-tokens 5 \
  --prefill-save-last-only \
  --prefix-cache-decode-save-first \
  --prefix-cache-decode-state-interval 1024 \
  --enable-abort-handling \
  --role Decode \
  --migration-backend Mooncake
```

Differences between the two roles:

| Setting                     | Prefill                 | Decode                                                                     |
| --------------------------- | ----------------------- | -------------------------------------------------------------------------- |
| `--role`                    | `Prefill`               | `Decode`                                                                   |
| `--migration-backend`       | `Mooncake`              | `Mooncake`                                                                 |
| `--kv-transfer-config` role | `kv_both`               | `kv_producer`                                                              |
| `--max-prefill-token-num`   | Prompt-sized, e.g. 8192 | Small, e.g. 512                                                            |
| Decode checkpoint options   | Not needed              | `--prefix-cache-decode-save-first`, `--prefix-cache-decode-state-interval` |

With `--dp 4`, the API server binds the given port for the first DP rank and
selects the following ports automatically. In DP mode it also binds
`get_host_ip()` and ignores `--server-name`; use the URL printed in the startup
log. A router endpoint of `127.0.0.1` cannot reach the workers even when they run
on the same machine. Set `PD_WORKER_HOST` below to that printed IP, and register
each DP process through its actual endpoint.

### 5. Start the router

```bash
# Replace YOUR_DP_SERVER_IP with the IP printed in the DP server startup URLs.
export PD_WORKER_HOST=YOUR_DP_SERVER_IP

lmdeploy-router \
  --host 0.0.0.0 \
  --port 9990 \
  --prometheus-host 0.0.0.0 \
  --prometheus-port 6100 \
  --policy sticky_least_loaded \
  --intra-node-data-parallel-size 1 \
  --request-timeout-secs 14400 \
  --lmdeploy-pd-disaggregation \
  --lmdeploy-migration-protocol rdma \
  --lmdeploy-rdma-link-type ib \
  --prefill "http://${PD_WORKER_HOST}:20500" \
  --prefill "http://${PD_WORKER_HOST}:20501" \
  --prefill "http://${PD_WORKER_HOST}:20502" \
  --prefill "http://${PD_WORKER_HOST}:20503" \
  --decode "http://${PD_WORKER_HOST}:20700" \
  --decode "http://${PD_WORKER_HOST}:20701" \
  --decode "http://${PD_WORKER_HOST}:20702" \
  --decode "http://${PD_WORKER_HOST}:20703"
```

`--policy sticky_least_loaded` applies to both pools; `--prefill-policy` and
`--decode-policy` can set them independently. Each pool keeps its own session
assignments, which lets subsequent turns of a conversation reach the worker that
already holds the matching prefix.

Clients use the router address:

```shell
curl http://127.0.0.1:9990/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"GLM-5.3-Flash","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

All workers registered with one router must serve the same model name. Do not
register Prefill and Decode workers with different routers.

### RDMA affinity and transfer threads

The PyTorch Mooncake PD backend lets Mooncake choose RDMA NICs from the
registered buffer's GPU/NUMA topology instead of assigning a NIC by worker rank.
Restrict discovery to the deployment's data fabric before starting the workers:

```shell
export MC_TE_FILTERS=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7
```

The variable is forwarded to Ray workers. Both Prefill and Decode can use the
same allowlist; Mooncake handles CUDA device remapping and selects nearby NICs
within it. Without a non-empty filter, every discoverable NIC is a candidate,
including management interfaces and VFs. Topological proximity does not
establish network reachability or bandwidth isolation.

`MC_TE_FILTERS` also constrains Mooncake Store engines in the same worker. When
the Store config has an explicit `device_name`, discovery uses the intersection
of the two lists. Keep both lists consistent; restarting workers is required to
apply changes. Store and PD may still share NIC bandwidth.

Each worker uses four transfer threads by default. Override it before starting
the API server:

```shell
export LMDEPLOY_PD_TRANSFER_THREADS=8
```

## Operations and limits

- Transfers have a 180-second deadline. While native I/O is pending, Decode
  continues to renew the Prefill lease every 30 seconds, even after a timeout
  or cancellation. Shutdown waits up to 30 seconds for outstanding native I/O.
- Prefill exports the complete prompt; there is no partial-prefix PD handoff.
  Configurations that would evict part of the prompt block table, such as
  sliding-window KV caches, are rejected.
- PD does not support DCP or CPU KV paging.
- GLM-5.3 requires `block_size=64` and `kernel_block_size=64`. On models that
  support multiple pages per logical block, Mooncake transfers all pages.
  `block_size` must be a positive multiple of `kernel_block_size`, and both
  sizes must match across Prefill and Decode.
- Decode with the Store connector must use `kv_producer`. Prefill may use
  `kv_both` to restore earlier prefixes as well as publish new ones.
- Store and PD share RDMA bandwidth. Capacity planning must account for both.

## Troubleshooting

- **No RDMA devices**: Mooncake initialization fails with `No RDMA devices available`. Check `ibv_devices`, the RDMA driver, and container device access.
- **Wrong NICs selected**: set `MC_TE_FILTERS` and restart all workers.
- **Peer rejected at startup**: compare model revision, dtype, `block_size`,
  `kernel_block_size`, attention TP, and MTP settings.
- **Transfers time out**: check fabric reachability and `LMDEPLOY_PD_TRANSFER_THREADS`.
  Decode keeps renewing the lease while native I/O is pending. Prefill can
  reclaim source buffers after 300 seconds without renewal. Lease expiry does
  not release Decode buffers. They remain quarantined until every rank confirms
  that native I/O has stopped.
- **Requests fail over the router**: confirm every endpoint is registered under
  the same model name, and that Prefill and Decode use the same PD-enabled
  router protocol version.
