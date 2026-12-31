# Production Metrics

LMDeploy exposes a set of metrics via Prometheus, and provides visualization via Grafana.

For the PyTorch backend, `lmdeploy:gpu_cache_usage_perc` reports logical GPU blocks referenced by live requests. Blocks
shared by multiple requests are counted once, while blocks held only by the prefix cache or stopped sessions are
excluded. This default is useful for comparing request load when routing across replicas. Set
`LMDEPLOY_ENABLE_REQUEST_CACHE_USAGE_METRIC=0` before starting the server to report total logical GPU-block occupancy
instead, including blocks retained for prefix reuse.

## Scheduler progress and PyTorch queue pressure

- `lmdeploy:kv_cache_blocks` excludes GPU blocks reserved for padding. `kind="capacity"` is the number
  available to the allocator. `kind="allocated"` includes blocks retained for reuse. `kind="used"` counts
  unique blocks referenced by active requests, or all allocated blocks when request-only accounting is disabled.
  `lmdeploy:gpu_cache_usage_perc` is used divided by capacity. Across workers divide total used by total capacity.
- `lmdeploy:preemptions_total` counts ready or running sequences returned to the waiting queue.
  Repeated preemptions count separately. Cleanup of finished or already waiting sequences does not
  increment it. `lmdeploy:evicted_blocks_total` counts prefix cache blocks evicted.
- `lmdeploy:oldest_waiting_seconds` measures the current stay of the oldest ordinary waiting sequence. It
  resets on requeue and excludes separate PD, media and remote load queues.
- On PyTorch Decode workers, `lmdeploy:pd_oldest_request_seconds{stage}` reports the longest current stay
  in each receive stage. `queued` waits for admission, `receiving` includes preparation and KV transfer,
  and `ready` waits for scheduling after import. Re-entry restarts the timer. An empty stage reports zero.
  Short stays can fall between scheduler snapshots.
- On PyTorch and TurboMind, `lmdeploy:scheduler_last_progress_timestamp_seconds` is zero before the first
  successful poll. That poll establishes a baseline even at tick zero. Later polls update it on a tick change.
  A tick tracks scheduler dispatch, including connector-only work. Use token throughput to check model output.
  Compare with `lmdeploy:scheduler_last_update_timestamp_seconds` and queued work since idle workers may have old ticks.

## Prefix caching

The PyTorch backend reports local prefix caching and Mooncake Store separately, using cumulative counts per engine:

- `Prefix cache hit rate` / `lmdeploy:prefix_cache_hit_rate` is the ratio of local hit tokens to locally queried tokens.
- With Mooncake Store enabled, logs also show `External prefix cache hit rate`, including when it is `0.0%`.
  External queries count the tokens remaining after the adopted local prefix; external hits count the additional
  tokens matched by the connector. For a 21-token input with 4 locally adopted tokens and a remote prefix ending at
  token 16, the local rate is `4/21 = 19.0%` and the external rate is `(16-4)/(21-4) = 70.6%`.
  A partial local block overwritten by a remote load is attributed to the external hit.

Hits and misses are counted at request admission. Pending asynchronous lookups
and rejected resource allocations do not count, and reuse after recompute eviction is excluded. These are lookup
statistics: subsequent transfer failures or cancellations do not undo admitted queries or hits. External statistics
remain available when local prefix caching is disabled. The local and external percentages cannot be added together.

The following Prometheus metrics carry `model_name` and `engine` labels:

| Metric                                               | Type    | Meaning                                                                |
| ---------------------------------------------------- | ------- | ---------------------------------------------------------------------- |
| `lmdeploy:external_prefix_cache_hit_rate`            | Gauge   | Cumulative external hit rate for this engine, from 0 to 1              |
| `lmdeploy:external_prefix_cache_queries_total`       | Counter | Cumulative externally queried tokens, excluding adopted local prefixes |
| `lmdeploy:external_prefix_cache_hits_total`          | Counter | Cumulative externally matched tokens                                   |
| `lmdeploy:external_prefix_cache_loaded_tokens_total` | Counter | Tokens published after successful KV loads on all workers              |
| `lmdeploy:external_prefix_cache_load_failures_total` | Counter | Failed load operations that triggered local fallback                   |
| `lmdeploy:external_prefix_cache_save_failures_total` | Counter | Completed save operations with a failure on any worker                 |

For a completed PyTorch request with an accepted prefill summary, `lmdeploy:prompt_tokens_by_source_total`
partitions the current prompt into tokens reused locally (`source="local"`), reused after a successful external
load (`source="external"`) and the remainder (`source="uncached"`). The partition uses the first dispatch.
Repeated work after preemption does not count as new input. Imported Decode prompts and missing summaries
are excluded. Compare the sum of these counters with `lmdeploy:request_prompt_tokens_sum` on input workers
to check coverage.

For example, if 600 of 1,000 tokens are local and another 200 are loaded, the total reuse is 80%.
The external contribution is 20% of the prompt. The conditional external lookup rate is 200 / 400 = 50%
if all matches are loaded. Use the existing hits and queries counters for the conditional rate.
A failed external load can still have a lookup hit. After a retry, the first prefill dispatch determines
how much of the current prompt was actually reused, including any longer local match after eviction.
Local and external reuse add up to the cached tokens reported in API usage and the Prefill handoff.
Failed loads contribute no external reuse.

`lmdeploy:prefill_computed_tokens_total` counts all positions executed through the first accepted prefill
output. `lmdeploy:prefill_recomputed_tokens_total` counts the subset repeated after rollback during that
initial prefill. The summary freezes at acceptance and excludes later replay caused by Decode preemption.
Both counters update when a request finishes, so several chunks may appear at once.

The throughput log also reports the three cumulative transfer counters as
`External KV (loaded tokens/load failures/save failures)`. Loaded tokens include
block overlap and retry transfers. Load failures exclude cancelled requests.
Each failed save operation counts once even if multiple workers report failures.

For example, this PromQL expression computes the external token hit rate over five minutes, combining DP engines per model:

```promql
sum by (model_name) (rate(lmdeploy:external_prefix_cache_hits_total[5m]))
/
sum by (model_name) (rate(lmdeploy:external_prefix_cache_queries_total[5m]))
```

For the Turbomind backend, `lmdeploy:gpu_cache_usage_perc` is the number of bytes held by live prefix-cache and
checkpoint objects divided by the configured cache-region size. Prefix-cache hit metrics count prompt tokens that
the engine actually skips when a request is first scheduled. Turbomind currently reports scheduler metrics for DP 1;
per-rank Turbomind metrics with DP greater than 1 are not yet supported.

## Request latency

Use `lmdeploy:request_tpot_seconds` for the distribution of time per output token (TPOT) across completed requests.
Each completed request with at least two generated tokens and valid timing contributes one sample.
Divide the interval between the first and last nonempty outputs by the number of tokens after the first.
An empty terminal response does not extend the interval. An engine stop token can count even if omitted from API usage.
If a text stop discards the tail of a batch, the last accepted token may have no timestamp. Keep the accepted
token count and E2E latency and omit intervals whose end time is unknown.
The first query weights requests equally and the second weights them by the number of tokens after the first.
For split deployments, restrict all TPOT queries to Decode workers using your scrape labels.

```promql
sum by (model_name) (rate(lmdeploy:request_tpot_seconds_sum[5m]))
/
sum by (model_name) (rate(lmdeploy:request_tpot_seconds_count[5m]))
```

```promql
sum by (model_name) (rate(lmdeploy:request_tpot_decode_seconds_total[5m]))
/
sum by (model_name) (rate(lmdeploy:request_tpot_tokens_total[5m]))
```

Requests with zero or one output token have no inter-token interval. They are excluded from TPOT means and
percentiles and counted in `lmdeploy:request_tpot_skipped_total{reason="too_short"}`.

- PyTorch measures Decode from the first to the last token and Inference from the first schedule to the last token.
  A single token has zero Decode time. Scoring uses engine completion for Prefill and falls back to API
  completion when the engine timestamp is unavailable.
- A merged first batch with several tokens needs a valid first-token timestamp for Prefill, Decode and TPOT.
  Inference still uses the last token if its timestamp is available.
- PyTorch uses wall-clock timestamps. TurboMind timestamps outputs when Python reads them, so its intervals can include delivery delays.
- `lmdeploy:request_tpot_skipped_total` counts short requests, missing boundaries and invalid timestamps by reason.
- `lmdeploy:iter_token_latency` measures the interval between consecutive nonempty outputs seen by the API.
  `lmdeploy:time_per_output_token_seconds` divides that interval by the number of new tokens in the output.
  One output can contain several speculative tokens. Merging iterations hides their individual intervals.
- Worker TTFT ends when the API process receives its first nonempty output. Worker E2E ends at the final response.
  Both start at dispatch after handle acquisition. Client measurements also reflect routing and transport.
- On Decode, an imported first token is timestamped locally once KV is ready. The worker skips local queue,
  prefill and inference histograms for imported prompts. Select Prefill workers for these phases.
- `lmdeploy:request_timing_invalid_total` counts omitted phase samples. Queue time now has buckets below 300 ms.
  During a rolling upgrade, calculate quantiles separately for each bucket layout.

## Dedicated monitoring port

Use `--monitoring-port` to serve `/health` and `/metrics` from a separate thread
in each API process. This keeps monitoring requests off the inference API event
loop during synchronous preprocessing:

```bash
lmdeploy serve api_server /path/to/model --server-port 9200 --monitoring-port 9300
```

For PyTorch DP serving, the local API processes use consecutive monitoring ports:
`--dp 8 --monitoring-port 9300` uses `9300` through `9307` on a single host. For
multiple hosts, each host uses its local DP count. Reserve these ports separately
from the API ports. An occupied monitoring port fails
server startup. Without this option, no extra listener is started.

Point Prometheus scrapes and health checks at the monitoring ports. The original
API endpoints remain available, but still share the inference event loop;
routers are not automatically configured to use the new ports. The monitoring
listener uses the same host, API keys, and TLS configuration as the API server.
`/health` remains unauthenticated, while `/metrics` requires a configured API key.
With `--disable-metrics`, only `/health` is exposed on the monitoring port.

Metrics come from the same in-process Prometheus registry. Metric updates remain on
the API loop, so a fast scrape may contain older data while that loop is blocked.
`lmdeploy:scheduler_last_update_timestamp_seconds` reports when scheduler metrics
were last updated (zero before the first update); it does not timestamp every
token-level metric. Scheduler metrics are normally updated every 10 seconds.

The monitoring `/health` reads a cached backend probe without waiting for the API
loop. It includes `snapshot_age_seconds`, the time since the last snapshot update
(`null` before the first completed probe). Healthy and sleeping snapshots
expire after `LMDEPLOY_HEALTH_UNHEALTHY_AFTER` (default 90 seconds), returning HTTP
503 until refreshed. This also covers an API loop that stops making progress.
When the API listener starts draining, monitoring `/health` immediately returns
HTTP 503, even if the backend snapshot is still healthy.
The listener shares the process's Python GIL: it isolates event-loop stalls, not
code that holds the GIL indefinitely, and does not speed up inference or abort
requests.

## Setup Guide

This section describes how to set up the monitoring stack (Prometheus + Grafana) provided in the `lmdeploy/monitoring` directory.

## Prerequisites

- [Docker](https://docs.docker.com/engine/install/) and [Docker Compose](https://docs.docker.com/compose/install/) installed

- LMDeploy server running with metrics system enabled

## Usage (DP = 1)

1. **Start your LMDeploy server with metrics enabled**

```
lmdeploy serve api_server Qwen/Qwen2.5-7B-Instruct
```

Replace the model path according to your needs.
By default, the metrics endpoint will be available at `http://<lmdeploy_server_host>:23333/metrics`.

2. **Navigate to the monitoring directory**

```
cd lmdeploy/monitoring
```

3. **Start the monitoring stack**

```
docker compose up
```

This command will start Prometheus and Grafana in the background.

4. **Access the monitoring interfaces**

- Prometheus: Open your web browser and go to http://localhost:9090.

- Grafana: Open your web browser and go to http://localhost:3000.

5. **Log in to Grafana**

- Default Username: `admin`

- Default Password: `admin` You will be prompted to change the password upon your first login.

6. **View the Dashboard**

The LMDeploy dashboard is pre-configured and should be available automatically.

## Usage (DP > 1)

1. **Start your LMDeploy server with metrics enabled**

First install [LMDeploy Router](../llm/proxy_server.md#installation).

As an example, we use the model `Qwen/Qwen2.5-7B-Instruct` with `DP=2, TP=2`. Start the service as follows:

```bash
# LMDeploy Router
lmdeploy-router --host 0.0.0.0 --port 8000 --policy round_robin

# API server
LMDEPLOY_DP_MASTER_ADDR=127.0.0.1 \
LMDEPLOY_DP_MASTER_PORT=29555 \
lmdeploy serve api_server \
    Qwen/Qwen2.5-7B-Instruct \
    --backend pytorch \
    --tp 2 \
    --dp 2 \
    --proxy-url http://127.0.0.1:8000 \
    --nnodes 1 \
    --node-rank 0
```

Query `http://127.0.0.1:8000/list_workers` to find all API server addresses managed by the router.

For example, you may have the following API servers:

```
http://$host_ip:$api_server_port1

http://$host_ip:$api_server_port2
```

2. **Modify the Prometheus configuration**

Scrape each worker once using its advertised address. Set the same `pd_group` for all workers in one
deployment. Use `pd_role: hybrid` for colocated inference. For split inference assign `prefill` or
`decode` to each endpoint. Use `pd_instance` for the rank within its role. When upgrading an existing
Prometheus job, add these target labels and reload the configuration before importing the dashboard.

```yaml
global:
  scrape_interval: 5s
  evaluation_interval: 30s

scrape_configs:
  - job_name: lmdeploy
    scrape_protocols: [PrometheusText0.0.4]
    static_configs:
      - targets: ['$host_ip:$api_server_port1']
        labels: {pd_group: prod, pd_role: hybrid, pd_instance: dp0}
      - targets: ['$host_ip:$api_server_port2']
        labels: {pd_group: prod, pd_role: hybrid, pd_instance: dp1}
```

3. **Navigate to the monitoring folder and perform the same steps as described above**

### Reading the dashboard

- Choose a deployment and model. **DP Instance** filters every panel by scrape address. Select both roles
  for split inference. TTFT and prompt throughput use input workers. TPOT and output throughput use output workers.
  Worker E2E excludes routing and time on other workers. **Worker RPS** counts engine FINISH events.
- **Ranking Pool** narrows the top and bottom lists. Click a bar to open the selected instance's history.
  Unreachable targets and scheduler snapshots older than 45 seconds are excluded from rankings.
- **KV Cache Usage** uses total used blocks divided by total capacity for each role. During upgrades, if any
  healthy worker lacks a valid pair of block counts, the role shows mean utilization across all healthy workers.
- **Rate Window** controls rolling rates, means and percentiles. Length heatmaps show observed request
  counts per bucket. Empty windows leave gaps. MTP needs speculative decoding.
- **Request Queue Time** includes both old and new workers in the mean. Percentiles use only workers with
  fine buckets starting at 1 ms throughout the window. They can cover fewer workers during a rolling upgrade.
- Expand **PD Decode · KV Receive** for the pending count and maximum age by stage on healthy Decode workers.
  The stage counts are included in **Waiting Requests**. During an upgrade, only workers reporting ages
  contribute to the maximum. The row stays collapsed by default for Hybrid deployments.
- **External KV Tokens · Decode** separates queries and matches. PD admission and completion can occur in
  different windows. These counters may also include Store traffic. Their ratio cannot measure PD success.
- Means, percentiles, heatmaps and token ratios use observed changes between scrapes. A worker needs at
  least two samples with matching coverage across the counters used in a calculation. A reset on either
  side excludes the worker from both sides of that ratio. **Scrape Targets** shows detected process restarts.
  Affected workers rejoin when the restart leaves the window. Per-second rates use Prometheus extrapolation.
- **Prefix Cache Hit Rate · Input** uses the same attributed prompts for Overall and Local. If there are
  no attributed tokens, only Overall falls back to cached tokens divided by prompt tokens. External lookup
  always uses the additional tokens queried after local reuse.
- Edit `lmdeploy/monitoring/grafana/generate_dashboard.py` and run it with Python to regenerate the provisioned JSON.

## Troubleshooting

1. **Port conflicts**

Check if any services are occupying ports `23333` (LMDeploy server port), `9090` (Prometheus port), or `3000` (Grafana port). You can either stop the conflicting running ports or modify the config files as follows:

- Modify LMDeploy server port for Prometheus scrape

In `lmdeploy/monitoring/prometheus.yaml`

```
global:
  scrape_interval: 5s
  evaluation_interval: 30s

scrape_configs:
  - job_name: lmdeploy
    scrape_protocols: [PrometheusText0.0.4]
    static_configs:
      - labels: {pd_group: local, pd_role: hybrid, pd_instance: dp0}
        targets:
          - '127.0.0.1:23333' # <= Modify this LMDeploy server port 23333, need to match the running server port
```

- Modify Prometheus port

In `lmdeploy/monitoring/grafana/datasources/datasource.yaml`

```
apiVersion: 1
datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    url: http://localhost:9090 # <= Modify this Prometheus interface port 9090
    isDefault: true
    editable: false
```

- Modify Grafana port:

In `lmdeploy/monitoring/docker-compose.yaml`, for example, change the port to `3090`

Option 1: Add `GF_SERVER_HTTP_PORT` to the environment section.

```
  environment:
- GF_AUTH_ANONYMOUS_ENABLED=true
- GF_SERVER_HTTP_PORT=3090  # <= Add this line
```

Option 2: Use port mapping.

```
grafana:
  image: grafana/grafana:latest
  container_name: grafana
  ports:
  - "3090:3000"  # <= Host:Container port mapping
```

2. **No data on the dashboard**

- Create traffic

Try to send some requests to the LMDeploy server to create certain traffic

```
python3 benchmark/profile_restful_api.py --backend lmdeploy --num-prompts 5000 --dataset-path ShareGPT_V3_unfiltered_cleaned_split.json
```

After refreshing, you should be able to see data on the dashboard.

## Request outcomes and API queueing

`lmdeploy:requests_started_total` counts generation attempts, including preprocessing failures.
`lmdeploy:requests_finished_total` has one terminal `outcome` per attempt. The values are `success`,
`error`, `abort` (engine cancellation or a stale session) and `cancel` (caller cancellation).
An engine FINISH settles generation even if the caller disconnects before the final API response.
Streaming parser or tool validation failures before FINISH count as errors. Later parsing and HTTP or SSE
delivery failures do not change an already completed generation. In split deployments,
count completions on Decode for output throughput and inspect Prefill failures separately.

- `lmdeploy:num_api_requests_routed` counts checked-out handles until return, including scoring, pooling and PD receives.
  `lmdeploy:num_api_requests_waiting` and `lmdeploy:api_handle_waiters` count requests waiting for an ordinary handle.
  `lmdeploy:api_handle_oldest_wait_seconds` measures the age of the oldest waiter.
  `lmdeploy:api_handle_wait_seconds` measures successful acquisitions before engine queueing.
  PD receive handles bypass this queue. Their admission limit is tracked by `lmdeploy:pd_handle_rejections_total`.
- `lmdeploy:serving` is zero during sleep or drain. An awake worker can still stall.
  Check `lmdeploy:scheduler_last_update_timestamp_seconds` alongside the scrape target's `up` value.
- `lmdeploy:metrics_update_failures_total` separates scheduler polling failures from output processing failures.
  `lmdeploy:metrics_queue_depth` counts pending output batches. Queue depth, handle waits and serving state
  are available at scrape time even when scheduler polling stalls.
