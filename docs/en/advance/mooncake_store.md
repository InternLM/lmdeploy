# Multi-level KV cache with Mooncake Store

The PyTorch engine can use [Mooncake Store](https://github.com/kvcache-ai/Mooncake)
as a shared KV-cache pool behind the local prefix cache in GPU memory. The local
cache remains the first level (L1) and is private to one engine instance; Mooncake
Store is the second level (L2) and is shared by every worker and instance that
points at the same store. A prefix computed once can therefore be reused after
local eviction, across replicas, and by newly started instances.

This feature is independent of prefill/decode disaggregation. See
[PD disaggregation](./pd_disaggregation.md) for using both together.

## How it works

- **Content-addressed blocks.** Complete cache blocks are hashed with a chained
  SHA-256 over their token IDs. The digest also includes the block size, adapter
  identity, and multimodal content identities, so a prefix with a different image
  or LoRA adapter does not alias another entry. Adapter identity is the adapter
  *name*, not its weights: replicas sharing a namespace must map the same name to
  identical adapter weights, and changing those weights requires a new adapter
  name or a new `cache_prefix`. MTP matches additionally include
  the accepted successor tokens consumed by the draft cache. The last partial
  block of a prompt is never published.
- **Lookup before prefill.** The scheduler hashes the prompt prefix and queries
  the store asynchronously. On a hit, the matched blocks are loaded directly into
  GPU blocks over RDMA without a host copy, and prefill computes only the
  unmatched suffix.
- **Asynchronous writes.** The engine writes complete KV cache blocks to
  Mooncake Store in the background while inference continues. By default,
  it saves only the prefill cache. For hybrid attention models with decode
  checkpoints enabled, you can save the decode cache at each checkpoint or
  once when the turn finishes normally. If the engine reaches its limit on
  concurrent writes, it skips the current save. When saving a later checkpoint,
  it can include complete KV blocks skipped earlier.
- **Hybrid attention.** Models with linear-attention layers need more than
  full-attention KV blocks to resume a prefix. The connector stores the attention
  KV blocks together with the corresponding recurrent and convolution states at a
  checkpoint boundary, so the restored prefix is self-consistent. See
  [prefix caching](./prefix_caching.md#prefill-checkpoints-for-hybrid-attention-models)
  for checkpoint alignment and retention.
- **MTP.** The target and draft caches are saved and matched at the same boundary.
  See [speculative decoding](./spec_decoding.md#deepseek-mtp).
- **Multimodal.** Image and video identities are part of the cache key. A hit
  restores the prompt cache for the same media content.

## Supported scope

| Item             | Support                                                                                                            |
| ---------------- | ------------------------------------------------------------------------------------------------------------------ |
| Backend          | PyTorch only; TurboMind is not supported                                                                           |
| Device           | NVIDIA GPU with GPUDirect RDMA; Ascend NPU with `device_backend` set to `auto` or `ascend`                         |
| Executor         | `ray`; `distributed_executor_backend="mp"` is rejected                                                             |
| Cache allocation | GPU only; `num_cpu_blocks` must be `0`                                                                             |
| Parallelism      | TP, DP, EP and attention replication are supported                                                                 |
| Models           | Full-attention models; hybrid models with state caches (validated with Qwen3.5 and GLM-5.3-Flash); MTP; multimodal |
| Block size       | Default 64 tokens; a hit or save always covers whole blocks                                                        |

On Ascend A3, enable `ASCEND_ENABLE_USE_FABRIC_MEM=1` before starting the
workers and set `"protocol": "ascend"` in the Store JSON instead of the CUDA
example's `"protocol": "rdma"`. Shared-store transfers cross process segments,
and HIXL fabric memory is the supported path on the current CANN stack.

Mooncake Store is not supported with:

- sliding-window KV eviction (`window_size > 1`);
- SSD offload (`enable_ssd_offload` is rejected);
- standalone-store mode (`mode` must be `embedded`);
- CPU KV paging.

For MLA and other models whose KV heads are replicated across TP ranks, the
connector deduplicates storage by keying on the model's replicated KV-head
layout. No extra option is needed.

## Deployment

### 1. Install Mooncake

Install the transfer engine matching the CUDA version used by the container. The
provided images use:

```shell
# CUDA 12
pip install mooncake-transfer-engine==0.3.14

# CUDA 13
pip install mooncake-transfer-engine-cuda13==0.3.14
```

### 2. Start the Mooncake master

The master coordinates store metadata and must be reachable from every LMDeploy
worker:

```bash
mooncake_master \
  -rpc_port=50051 \
  -rpc_thread_num=4 \
  -default_kv_lease_ttl=30000 \
  -eviction_high_watermark_ratio=0.95 \
  -eviction_ratio=0.1 \
  -logtostderr
```

### 3. Prepare the store config

Each worker reads a JSON file whose path is given by `MOONCAKE_CONFIG_PATH` or by
`kv_connector_extra_config.mooncake_config_path`:

```json
{
  "mode": "embedded",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "store-master:50051",
  "global_segment_size": "160GB",
  "local_buffer_size": "4GB",
  "protocol": "rdma",
  "device_name": "mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7",
  "enable_offload": false
}
```

`global_segment_size` and `local_buffer_size` apply **per Store worker**. With
eight workers per node, the values above contribute 8 × 160 GB to the shared
cache and reserve 8 × 4 GB for local transfer buffers. Use a reachable master
address, not `127.0.0.1`. With RDMA auto-discovery, `device_name` may be omitted;
when it is set, use the local RDMA device names.

### 4. Start the API server

Pass the connector through `--kv-transfer-config` and keep the local prefix cache
enabled if you want both levels:

```bash
# The JSON file must exist on every Ray worker; workers may not inherit the
# launch shell's environment when they join an existing cluster.
lmdeploy serve api_server /path/to/GLM-5.3-Flash \
  --backend pytorch \
  --tp 8 \
  --enable-prefix-caching \
  --distributed-executor-backend ray \
  --prefill-save-alignment 1024 \
  --prefix-cache-state-budget 32 \
  --speculative-algorithm deepseek_mtp \
  --speculative-num-draft-tokens 3 \
  --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"model_name":"GLM-5.3-Flash","cache_prefix":"run-42","mooncake_config_path":"/path/to/mooncake_config.json"}}'
```

`mooncake_config_path` is set explicitly because Ray workers can fail to inherit
`MOONCAKE_CONFIG_PATH` from the launch shell when they join an existing cluster.
The environment variable also works when every worker inherits the launch
environment, such as a local Ray cluster started by the API server or raylets
started in the same container.

For a full-attention model, omit `--prefill-save-alignment`,
`--prefix-cache-state-budget`, and the speculative options. The MTP settings are
independent of the store and may be omitted when MTP is not used.

`kv_role` selects the direction of transfer:

| `kv_role`     | Behavior                                     |
| ------------- | -------------------------------------------- |
| `kv_producer` | Publish newly computed blocks; do not load   |
| `kv_consumer` | Load matched blocks; do not publish          |
| `kv_both`     | Publish and load; use this for a shared pool |

**Can the engine reuse state added later by another request?** Yes, by default.
Suppose request A saves the full-attention (FA) KV blocks for the first 2048
tokens. Request B later saves the missing state at token 2048 for the same
prefix. LMDeploy uses a publication ID (`publication_id`) to track the origin
of cached data. In this example, A's KV blocks and B's state have different IDs.

For hybrid attention models, set `LMDEPLOY_MOONCAKE_STORE_STRICT_STATE_PUBLICATION`
on workers that read from the store (`kv_consumer` or `kv_both`) to control this behavior.

- `0` (default) allows the engine to combine A's KV blocks with B's state and
  resume at token 2048.
- `1` (strict) requires the state and the last KV block of the prefix to have
  the same publication ID. Earlier KV blocks can have different IDs. In this
  example, the engine rolls back the load and looks up a shorter prefix once.
  If selective leases are enabled, this lookup renews the lease on the newly
  selected state. If the lookup misses or the
  load fails, the engine checks the local cache and recomputes the missing
  tokens. The scheduler counts publication ID mismatches separately.

LMDeploy stores publication IDs with the KV blocks and state only when using
the compact state cache layout. The legacy layout omits these IDs. For hybrid
readers using the legacy layout, keep the default value of `0`. Setting it to
`1` causes the worker to fail at startup. Pure FA models and write-only workers
(`kv_producer`) do not need this check.

Both modes validate read sizes. When the data carries publication IDs, both
modes also check that TP ranks agree on each object's ID and that R3 routing
data, if enabled, matches the ID of the corresponding KV block.
With the default setting, restoring a state produced with a different prefill
chunk size can change logits, expert routing, and generated tokens. Use
strict mode if you need to reject such cross-publication restores. Even with
matching IDs, changing the prefill chunk size can affect numerical results.
LMDeploy forwards this setting to Ray workers. Switching modes preserves
the store keys and data format.

**Selective state leases** are enabled by default for hybrid attention models
(`LMDEPLOY_MOONCAKE_STORE_SELECTIVE_LEASE=1`). Each lookup renews the lease only
on the complete state checkpoint that can restore the longest prefix. To renew
leases on all matching state candidates, set the variable to `0` on the reader.
LMDeploy forwards this setting to Ray workers.

Selective leases require a Mooncake client and master that support
`batch_probe_key` with `LastHitOnly` (available in Mooncake v0.3.14). If the
client lacks `batch_probe_key`, the reader fails at startup. Upgrade Mooncake
or disable selective leases. If an older client exposes the method but rejects
the policy arguments, the worker warns once and uses `batch_is_exist` to renew
leases on all matching state candidates.

1. One `batch_is_exist` call checks candidate FA blocks and optional expert
   routes. It renews all existing keys in the batch, including GPU hits and
   blocks beyond a gap in the prefix.
2. The worker limits state checkpoints to the contiguous FA prefix after MTP
   rewind and route checks. If any candidates remain, it orders them by
   increasing prefix length and places each checkpoint's shard keys together
   in TP rank order. It passes the entire list to `batch_probe_key` in one
   call with `policy='LastHitOnly'` and `candidate_size=TP`.
3. The master probes all keys for readability, then scans the list backwards
   in groups of TP consecutive keys. For each group with all shards readable,
   it rechecks and leases each shard. It stops when an entire group succeeds
   or it runs out of groups. The worker uses the per-key results to choose
   the resume boundary and determine coverage at earlier checkpoints.

For example, with TP=2, the worker sends checkpoints at 1024, 2048 and 3072
tokens in that order in one batch. If the probe returns `[1, 1, 1, 1, 1, 0]`,
the master skips 3072 because one shard is unreadable. It renews both leases
at 2048, the deepest complete checkpoint. The lookup reports both shards at
1024 as hits without renewing their leases.

By default, each hybrid lookup makes up to two store calls. With selective
leases disabled, a single `batch_is_exist` call renews every candidate hit.
The setting does not affect FA-only models or save-side deduplication.

`kv_connector_extra_config` accepts:

| Key                       | Meaning                                                                    |
| ------------------------- | -------------------------------------------------------------------------- |
| `model_name`              | Namespace component; defaults to the model directory name                  |
| `cache_prefix`            | Extra namespace separator for independent runs                             |
| `mooncake_config_path`    | Store config path; overrides `MOONCAKE_CONFIG_PATH`                        |
| `device_backend`          | `auto` (default), `cuda`, or `ascend`; must match the engine device        |
| `rl_weight_versioning`    | Enable weight-versioned keys for RL; requires a non-empty `weight_version` |
| `rl_share_across_engines` | Share the same version across replicas during RL weight updates            |
| `store_routed_experts`    | Cache routed-expert IDs with KV on models that return them                 |

Instances share a pool only when they use the same `model_name`, the same
weights, the same TP size, and a compatible cache layout. Give independent runs
different `cache_prefix` values. The key does not always encode the full parallel
layout: for full-attention models it includes the KV-head rank, so rank 0 can
retain the same key after a TP change. When changing TP size, quantization,
block size, or any incompatible cache layout, assign a new `cache_prefix` rather
than relying on the key to isolate the old entries.

### 5. Share the pool across instances

Start each replica with the same master address and the same connector settings:

```shell
--kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"model_name":"GLM-5.3-Flash","cache_prefix":"run-42","mooncake_config_path":"/path/to/mooncake_config.json"}}'
```

A new instance immediately benefits from blocks already published by the others,
which removes cold-start prefill for common system prompts and few-shot prefixes.

## Hybrid attention checkpoint policy

For linear-attention models, checkpoints are saved at `prefill_save_alignment`
(default 1024, a positive multiple of the block size). `prefill_save_last_only`
saves only the last safe boundary of each input turn, reducing copies and store
submissions for append-only conversations. Decode checkpoints are disabled by
default. Once you enable them with `prefix_cache_decode_save_first` or
`prefix_cache_decode_state_interval`, the engine attempts to write each
checkpoint to the store by default.

To request at most one extra write per turn, use these options on the decode worker.

```bash
--enable-prefix-caching --prefix-cache-decode-save-first \
  --prefix-cache-decode-state-interval 1024 --prefix-cache-decode-store-last-only
```

Decode state checkpoints currently require the CUDA cache backend.
Only the **compact state layout** supports `--prefix-cache-decode-store-last-only`.
The legacy layout rejects this flag at startup. Omit the flag to let the
engine try to save each decode checkpoint to the Store as it becomes available.

Last-only export also requires local prefix caching and at least one decode
checkpoint policy. The flag alone does not enable decode saves.

The GPU still takes the first safe snapshot and subsequent snapshots at the
configured interval. At normal completion, the engine tries to send the
latest snapshot and the new full-attention (FA) blocks **up to that snapshot**.
For example, with 64-token blocks, a snapshot at 2240 and 2495 computed
tokens, the last block sent ends at 2240. The remaining 255 tokens stay out
of this write. With both prefill last-only and decode save-first enabled,
an aligned prompt's last block can wait for the first decode checkpoint.

This write is best effort. The engine skips it on cancellation, if no new
block is due, if the snapshot was evicted or replaced, or if all write slots
are busy. Requests with an identical prefix can submit the same snapshot
once using its original FA blocks. If the engine cannot verify that the
blocks and state came from the same computation, it skips the write.
A recompute after preemption cannot publish generated tokens early.

`--mooncake-state-save-slots` (default 8) limits how many state snapshots a
hybrid attention model can write to the store concurrently. When all slots
are busy, the engine skips the current state write and continues inference.
Increasing this limit allows more concurrent state writes and uses more GPU memory.

The store-only tail-relative checkpoint grid is configured with:

```bash
export LMDEPLOY_STORE_CHECKPOINT_INTERVAL=4096
export LMDEPLOY_STORE_CHECKPOINT_KEEP=2
```

These variables take effect only when the API server also sets
`--prefill-save-last-only`, acts as a Store producer (`kv_producer` or
`kv_both`), and uses the default non-auxiliary compact state runtime (ReplaySSM
disabled). Without `--prefill-save-last-only`, the checkpoint interval stays zero
and no extra recovery points are created. They do not affect the local HBM cache.
Full-attention models ignore the hybrid checkpoint options. See
[Mooncake Store checkpoint selection](./prefix_caching.md#mooncake-store-checkpoint-selection)
for the exact selection rules.

## Verify and monitor

- `Response.cached_tokens` reports the tokens actually reused for a request.
- The engine log prints `External prefix cache hit rate` even when it is zero.
- Prometheus exposes cumulative external query, hit, loaded-token, and failure
  counters. See [production metrics](./metrics.md).

Lookup statistics are counted at request admission; a later transfer failure or
cancellation does not undo a recorded hit. Local and external hit rates are
separate and must not be added together.

## RL weight updates

For colocated reinforcement learning, add these options to
`kv_connector_extra_config`:

- Set `rl_weight_versioning=True` and give the initial weights a non-empty
  `weight_version`. Never reuse a version for different weights.
- For cross-replica reuse, set `rl_share_across_engines=True` and use the same
  version on all replicas. Commit the weight update before waking the KV cache.
- To cache routed-expert IDs alongside KV, set `store_routed_experts=True` on a
  model that returns them. This uses extra GPU memory on the output rank.

Give independent runs distinct `cache_prefix` values and keep each prefix fixed
across [weight updates](./update_weights.md). With explicit versions,
`rl_share_across_engines=False` does not add an engine ID to Store keys, so two
runs using the same prefix and version can hit each other’s cache. Pass the new
`weight_version` only in the final `/update_weights` request (`finished=True`),
and use the same version on every rank and replica that shares the cache. If all
ranks of an engine omit it, the engine generates a fresh private version.

**A rejected version does not roll back loaded weights.** The engine applies
the final weight bucket before validating `weight_version` across ranks. If
validation fails, resuming inference under the previous version risks reusing
incompatible KV entries. Reload the full set of weights and successfully commit
their version before waking the KV cache.

Sleep drains local I/O before releasing a worker's cache. Changing versions does
not clear the shared store; old objects on live segments remain until eviction.
To keep capacity online while workers sleep, let a separate long-lived process
own the segment and set `global_segment_size` to `0` on inference workers only;
keep `local_buffer_size` positive.

## Limitations

The store is not a capacity guarantee. Mooncake evicts entries according to its
own watermark and lease policy, and LMDeploy does not pin them. A miss simply
falls back to prefill. Because keys include token content, model namespace, TP
rank, and layout, changing weights or parallel topology requires a new namespace
rather than reusing stale entries.

Mooncake Store and PD disaggregation may share RDMA NIC bandwidth. Use
`MC_TE_FILTERS` to restrict device discovery in deployments that also run PD.
