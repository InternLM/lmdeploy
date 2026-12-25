# Production Metrics

LMDeploy exposes a set of metrics via Prometheus, and provides visualization via Grafana.

For the PyTorch backend, `lmdeploy:gpu_cache_usage_perc` reports logical GPU blocks referenced by live requests. Blocks
shared by multiple requests are counted once, while blocks held only by the prefix cache or stopped sessions are
excluded. This default is useful for comparing request load when routing across replicas. Set
`LMDEPLOY_ENABLE_REQUEST_CACHE_USAGE_METRIC=0` before starting the server to report total logical GPU-block occupancy
instead, including blocks retained for prefix reuse.

In a Hybrid deployment with Mooncake Store, the PyTorch backend reports cumulative local and external hits per engine.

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

The throughput log also reports the three cumulative transfer counters as
`External KV (loaded tokens/load failures/save failures)`. Loaded tokens include
block overlap and retry transfers. Load failures exclude cancelled requests.
Each failed save operation counts once even if multiple workers report failures.

The legacy `external_prefix_cache_queries_total` and `external_prefix_cache_hits_total` counters also include PD imports. The following query isolates Store matches and omits zero denominators.

```promql
sum by (pd_group, pd_role, model_name) (
  rate(lmdeploy:mooncake_store_matched_tokens_total{pd_role=~"prefill|hybrid"}[5m])
)
/
(sum by (pd_group, pd_role, model_name) (
  rate(lmdeploy:mooncake_store_query_tokens_total{pd_role=~"prefill|hybrid"}[5m])
) > 0)
```

For the Turbomind backend, `lmdeploy:gpu_cache_usage_perc` is the number of bytes held by live prefix-cache and
checkpoint objects divided by the configured cache-region size. Prefix-cache hit metrics count prompt tokens that
the engine actually skips when a request is first scheduled. Turbomind currently reports scheduler metrics for DP 1;
per-rank Turbomind metrics with DP greater than 1 are not yet supported.

## Dashboards and troubleshooting

Both dashboards use a rolling five-minute window by default. Use **Rate Window** to select one or fifteen minutes. Hover over a panel’s information icon to see what it measures.

**DP Instance** defaults to all replicas. Select one or more by role, rank and scrape address. Every panel and dashboard link respects this selection. A rank such as dp0 can occur in both roles. Selecting only Decode leaves input panels empty. Select replicas from both roles to compare them. **Ranking Pool** limits the rankings to one pool. **Rank By** selects the load metric. **Store Role** filters Store metrics within the selected replicas.

- **LMDeploy** (`lmdeploy-dashboard.json`) shows service health and latency first, followed by KV usage, throughput and load. Both dashboards open with all rows expanded. You can collapse individual rows.
- **LMDeploy / Mooncake Store** (`mooncake_store.json`) separates logical operations from worker calls. Follow a bandwidth, error or P95 series from the overview to retain the deployment, model, time range, role and operation. **Operation** only affects section 04.

### Label the scrape targets

Scrape each DP process once. Use either its dedicated monitoring port or its API port. The sample `lmdeploy/monitoring/prometheus.yaml` labels a single Hybrid process. Add the following target labels to existing static configurations or service discovery.

| Label                  | Purpose                                                                                                                                                              |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pd_group`             | One name per deployment. Use the same name for the Prefill and Decode pools of a service. Use a separate name for another deployment of that model, including Hybrid |
| `pd_role`              | Set to `prefill`, `decode` or `hybrid`. The dashboards only aggregate explicitly labeled roles                                                                       |
| `pd_instance`          | A short pool-local name such as `dp0`. Keep the host and port in `instance`                                                                                          |
| `model_name`, `engine` | Supplied by LMDeploy. Use the same model name on both sides of PD                                                                                                    |

A split deployment can use the following targets in the existing scrape job.

```yaml
static_configs:
  - targets: ['prefill-01:9300']
    labels: {pd_group: chat-prod, pd_role: prefill, pd_instance: dp0}
  - targets: ['decode-01:9300']
    labels: {pd_group: chat-prod, pd_role: decode, pd_instance: dp0}
```

If existing targets have labels such as `service=lmdeploy-prefill-dp0`, set `pd_group` on the deployment's targets and extract the role and short name as follows. Explicitly label an older standalone job or target with `pd_role: hybrid`.

```yaml
relabel_configs:
  - source_labels: [service]
    regex: 'lmdeploy-(prefill|decode|hybrid)-(dp[0-9]+)'
    target_label: pd_role
    replacement: '$1'
  - source_labels: [service]
    regex: 'lmdeploy-(prefill|decode|hybrid)-(dp[0-9]+)'
    target_label: pd_instance
    replacement: '$2'
```

Dashboard queries use the `lmdeploy:` prefix. Some Python clients replace the colon with an underscore when OpenMetrics negotiation omits UTF-8 support. The sample scrape job sets `scrape_protocols: [PrometheusText0.0.4]` to preserve the prefix. If an older Prometheus rejects this setting, check the ingested metric names and the protocols supported by the client.

### Reading the panels

- **PD and Hybrid**. Prefill supplies input throughput, TTFT, engine queue time and reuse. Decode supplies output throughput, completion rate, request TPOT and worker E2E. Hybrid uses one pool for both stages. PD handoff panels have no samples in Hybrid mode. Measure retries, routing and network latency at the router or client. Adding percentiles across workers gives a misleading result.
- **Waiting**. `api_handle_wait_seconds` measures successful ordinary handle acquisition. `request_queue_time_seconds` covers the first engine enqueue to first local scheduling. PD imports skip local queue and prefill timing. Inspect the queue, receive and ready_wait stages of `pd_receive_stage_seconds`. All three receive states are already included in Waiting. Worker E2E starts after handle acquisition.
- **TPOT**. Each measurable completion contributes one `request_tpot_seconds` observation, computed as the interval between the first and last generated tokens divided by the generated count minus one. The token-weighted mean divides the rates of `request_tpot_decode_seconds_total` and `request_tpot_tokens_total` for the same requests. Inspect `request_tpot_skipped_total` for short requests and missing boundaries. MTP acceptance uses accepted tokens divided by draft tokens in the selected window. Gaps indicate missing samples.
- **KV and rankings**. Keep block sizes and accounting modes consistent in each pool. The pool ratio is capacity weighted and uses allocated blocks when active tracking is disabled. Move the end of the time range to a historical peak, select the pool and follow an instance link to see its history. Each ranking shows up to five online replicas with snapshots less than 45 seconds old. Load rankings use a fixed five-minute window. The lists can overlap for small pools.
- **Cache attribution**. `prompt_tokens_by_source_total` partitions attributed inputs into local, store and uncached tokens. Total reuse divides local plus Store tokens by all three sources. The conditional Store hit rate divides Store matches by tokens queried after local reuse. With 1,000 input tokens, 600 reused locally and 200 matched and reused from Store, total reuse is 80%, local reuse is 60%, and the Store hit rate is 50%. The two hit rates have different denominators. When summaries are unavailable the dashboard falls back to the overall cached fraction of completed prompts. Check coverage before interpreting individual contributions. The Decode panel splits successfully received prefix tokens (`pd_receive_tokens_total`) into local cache hits and tokens fetched from Prefill. The separate receive success rate counts terminal requests (`pd_receives_total`). All requests can succeed even when many tokens need a transfer.
- **Mooncake Store**. Query counts submitted lookup futures. Load ends on publication or rollback. Save counts each save ID once across ranks. A miss is a normal query result. Check `lookup_exists` and `lookup_probe` for backend failures that the client may receive as zero matches. With selective leases, `lookup_probe` counts separate state probes. The remaining operations are load_get, save_exists and save_put. Write-only pools omit read operations. Get and Put count successful payload bytes. A partially failed batch counts once, while error codes count identifiable failed keys. Some SDK versions only expose a generic negative result or an exception.
- **Time ranges**. Rates and percentiles use sliding windows. Totals use increases over the entire selection. Prometheus extrapolates at interval boundaries. Short windows may lack samples. Check scrape status and scheduler snapshot age before interpreting a gap.

### Rollout, alerts and large deployments

Back up the existing dashboard. New target labels apply to future scrapes only. Queue histograms now include millisecond buckets. Use a separate deployment group for the new version or wait for a full window after cutover. Avoid merging histograms with different bucket boundaries.

Compose loads `lmdeploy.rules.yml` for unreachable targets, stale snapshots, stalled schedulers, role configuration, PD releases and quarantine, and Store errors. The sample Store alert requires at least 100 calls per pool and operation in five minutes with an error fraction above 1% for five minutes. Tune thresholds and drain budgets to your deployment. Configure Alertmanager separately for notifications. Set TTFT and TPOT targets from your service SLOs.

The default dashboard reads raw metrics. For large DP pools, generate a fixed five-minute variant from the repository root. Its recorded rates retain the instance address, so series count scales with the number of replicas. Upgrade the dashboard and rules together because older pool-level rules omit the instance label.

```bash
python lmdeploy/monitoring/grafana/generate_recorded.py /tmp/lmdeploy-monitor
promtool check rules /tmp/lmdeploy-monitor/lmdeploy.pool.yml
```

Mount `lmdeploy.pool.yml` in Prometheus and add it to `rule_files`. Once the rules produce samples, replace the default overview with the generated `lmdeploy-dashboard.json`. The two variants share a UID, so provision only one. Interval totals, replica details and the Store dashboard still read raw metrics. Restore the default JSON before disabling the rules.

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
docker compose up -d
```

This command will start Prometheus and Grafana in the background.

4. **Access the monitoring interfaces**

- Prometheus: Open your web browser and go to http://localhost:9090.

- Grafana: Open your web browser and go to http://localhost:3000.

5. **View the dashboards**

The sample Compose setup enables anonymous viewer access. Both dashboards appear in the LMDeploy Monitoring folder. Use this configuration on a trusted network only.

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

Configure one target per DP process in `lmdeploy/monitoring/prometheus.yaml`. The following example uses two Hybrid instances.

> Note that you should use the actual host machine IP instead of `127.0.0.1` here, since LMDeploy starts the API server using the actual host IP when `DP > 1`

```yaml
global:
  scrape_interval: 5s
  evaluation_interval: 30s

rule_files: [lmdeploy.rules.yml]

scrape_configs:
  - job_name: lmdeploy
    scrape_protocols: [PrometheusText0.0.4]
    static_configs:
      - targets: ['$host_ip:$api_server_port1']
        labels: {pd_group: chat, pd_role: hybrid, pd_instance: dp0}
      - targets: ['$host_ip:$api_server_port2']
        labels: {pd_group: chat, pd_role: hybrid, pd_instance: dp1}
```

3. **Navigate to the monitoring folder and perform the same steps as described above**

## Troubleshooting

1. **Port conflicts**

Check if any services are occupying ports `23333` (LMDeploy server port), `9090` (Prometheus port), or `3000` (Grafana port). You can either stop the conflicting running ports or modify the config files as follows:

- Modify LMDeploy server port for Prometheus scrape

In `lmdeploy/monitoring/prometheus.yaml`

```yaml
global:
  scrape_interval: 5s
  evaluation_interval: 30s

rule_files: [lmdeploy.rules.yml]

scrape_configs:
  - job_name: lmdeploy
    scrape_protocols: [PrometheusText0.0.4]
    static_configs:
      - targets:
          - '127.0.0.1:23333' # <= Modify this LMDeploy server port 23333, need to match the running server port
        labels: {pd_group: local, pd_role: hybrid, pd_instance: dp0}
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
