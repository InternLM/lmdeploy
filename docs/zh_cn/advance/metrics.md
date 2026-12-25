# 生产环境指标监控

LMDeploy 通过 Prometheus 暴露监控指标，并通过 Grafana 提供可视化界面。

对于 PyTorch 后端，`lmdeploy:gpu_cache_usage_perc` 默认仅统计仍被活跃请求引用的 GPU 逻辑块。
同一逻辑块被多个请求共享时只计算一次，仅由前缀缓存或已停止会话持有的逻辑块不会被计算，适合跨副本路由时比较请求负载。
启动服务前设置 `LMDEPLOY_ENABLE_REQUEST_CACHE_USAGE_METRIC=0` 后，同一指标将改为 GPU 逻辑块总占用率，
其中包括为前缀复用保留的逻辑块。

在启用 Mooncake Store 的 Hybrid 部署中，PyTorch 后端按引擎累计本地和外部命中情况。

- `Prefix cache hit rate` / `lmdeploy:prefix_cache_hit_rate` 统计本地命中 token 数与本地查询 token 数之比。
- 开启 Mooncake Store 后，日志额外打印 `External prefix cache hit rate`，包括命中率为 `0.0%` 的情况。
  外部查询 token 数为扣除本地已采用前缀后的剩余 token 数，外部命中 token 数为 connector 新增的命中 token 数。
  例如输入 21 个 token，本地采用 4 个，远端前缀到第 16 个，则本地命中率为 `4/21 = 19.0%`，
  外部命中率为 `(16-4)/(21-4) = 70.6%`。远端加载覆盖的本地不完整块归入外部命中。

外部查询在请求获准调度时计数，包括命中和未命中；等待异步查询或资源分配被拒绝时不计数，
重计算驱逐也不重复计数。它衡量查询命中率：后续加载失败或取消不会撤销已计入的查询和命中。
关闭本地前缀缓存时仍统计外部缓存。日志中的两项命中率不能直接相加。

新增 Prometheus 指标均带有 `model_name` 和 `engine` 标签：

| 指标                                                 | 类型    | 含义                                          |
| ---------------------------------------------------- | ------- | --------------------------------------------- |
| `lmdeploy:external_prefix_cache_hit_rate`            | Gauge   | 当前引擎累计外部命中率，范围为 0–1            |
| `lmdeploy:external_prefix_cache_queries_total`       | Counter | 累计外部查询 token 数，排除本地采用的前缀     |
| `lmdeploy:external_prefix_cache_hits_total`          | Counter | 累计外部命中 token 数                         |
| `lmdeploy:external_prefix_cache_loaded_tokens_total` | Counter | 所有 worker 完成 KV 加载后发布的累计 token 数 |
| `lmdeploy:external_prefix_cache_load_failures_total` | Counter | 加载失败并回退至本地计算的累计次数            |
| `lmdeploy:external_prefix_cache_save_failures_total` | Counter | 至少一个 worker 写入失败的已完成写入操作数    |

吞吐日志中的 `External KV (loaded tokens/load failures/save failures)` 同时打印以上三个累计传输指标。
加载 token 数包含块重叠和重试产生的传输。加载失败次数排除已取消的请求。多个 worker
同时报告失败时，同一写入操作只计一次。

兼容指标 `external_prefix_cache_queries_total` 和 `external_prefix_cache_hits_total` 也包含 PD 导入。以下 PromQL 只汇总 Store 查询的条件命中率，分母为零时留空。

```promql
sum by (pd_group, pd_role, model_name) (
  rate(lmdeploy:mooncake_store_matched_tokens_total{pd_role=~"prefill|hybrid"}[5m])
)
/
(sum by (pd_group, pd_role, model_name) (
  rate(lmdeploy:mooncake_store_query_tokens_total{pd_role=~"prefill|hybrid"}[5m])
) > 0)
```

对于 Turbomind 后端，`lmdeploy:gpu_cache_usage_perc` 表示存活的前缀缓存和检查点对象所占字节数与已配置缓存区域大小的比值。
前缀缓存命中指标统计请求首次被调度时实际跳过的 prompt token。Turbomind 目前仅在 DP 1 时报告调度指标，
尚不支持 DP 大于 1 时的逐 rank Turbomind 指标。

## 线上看板与排障

两张看板的标题、图例和说明均使用英文。**Rate Window** 默认使用 5 分钟滚动窗口，可切换到 1 或 15 分钟。将鼠标悬停在面板的信息图标上可查看统计口径。

- **LMDeploy**（`lmdeploy-dashboard.json`）先看服务状态和时延，再对照 KV、吞吐与负载。两张看板的分区默认全部展开，可按需折叠。
- **LMDeploy / Mooncake Store**（`mooncake_store.json`）区分逻辑操作和 Worker 实际调用。从总览的带宽、异常或 P95 曲线进入对应角色和操作，保留部署组、模型和时间范围。**Operation** 只影响第 04 区。

### 先配置抓取标签

每个 DP 端口只抓取一次。使用独立监控端口时不要同时抓取同一进程的 API 端口。示例 `lmdeploy/monitoring/prometheus.yaml` 默认标记单机 Hybrid。已有服务需要在 Prometheus 静态配置或服务发现中补齐标签。

| 标签                   | 用途                                                                                   |
| ---------------------- | -------------------------------------------------------------------------------------- |
| `pd_group`             | 部署组名。同一服务的 P、D 共用组名。不同服务、同模型的另一套部署或 Hybrid 使用独立组名 |
| `pd_role`              | `prefill`、`decode` 或 `hybrid`。看板只汇总有明确角色的目标                            |
| `pd_instance`          | 池内短名，例如 `dp0`。保留原始 `instance` 的主机和端口                                 |
| `model_name`、`engine` | 应用提供。保持同一 PD 部署的模型名一致                                                 |

例如，将分离部署的目标写入现有抓取任务的 `static_configs`。

```yaml
static_configs:
  - targets: ['prefill-01:9300']
    labels: {pd_group: chat-prod, pd_role: prefill, pd_instance: dp0}
  - targets: ['decode-01:9300']
    labels: {pd_group: chat-prod, pd_role: decode, pd_instance: dp0}
```

如果现有目标带有 `service=lmdeploy-prefill-dp0` 等标签，可在该部署的抓取任务中统一设置 `pd_group`，再用以下规则提取角色和短名。无角色的旧单体服务可以在对应的 job 或单个 target 上明确指定 `pd_role: hybrid`。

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

模板沿用 `lmdeploy:` 指标前缀。部分 Python 客户端在 OpenMetrics 没有协商 UTF-8 时将冒号替换为下划线。示例抓取任务固定 `scrape_protocols: [PrometheusText0.0.4]`。若旧版 Prometheus 无法识别此选项，先核对实际入库的指标名以及客户端的协议支持。

### 读图口径

两张看板的 **DP Instance** 默认选择全部，按角色、池内编号与抓取地址列出实例。可单选一个 DP 或多选一组 DP，所有面板按所选地址过滤，跨看板跳转也保留选择。相同的 dp0 可能分别属于 Prefill 和 Decode，请按地址区分。仅选 Decode 时输入侧无数据，同时选中两侧可并排观察。**Ranking Pool** 只限制榜单的实例池，**Rank By** 选择负载排序指标。**Store Role** 在已选实例内筛选 Store 角色。

- **PD 与 Hybrid**。PD 输入量、TTFT、引擎排队和缓存复用取 Prefill。输出量、完成速率、请求 TPOT 和 Worker E2E 取 Decode。Hybrid 在同一池完成两阶段，仅 PD 使用的交接面板没有样本。入口重试、网络和路由耗时需从 Router 或客户端观测，不能相加 P、D 的分位数。
- **时延与调度**。`api_handle_wait_seconds` 统计成功获取普通 handle 前的等待，`request_queue_time_seconds` 统计引擎首次入队至首次本地调度。PD 导入跳过本地排队和 Prefill 时延，另看 `pd_receive_stage_seconds` 的 queue、receive、ready_wait。三种接收状态已包含在 Waiting 中。Worker E2E 从获取 handle 后开始计时。
- **TPOT**。`request_tpot_seconds` 每个可测的完成请求记录一次首尾生成间隔除以生成数减一。Token 加权均值使用同批请求的 `request_tpot_decode_seconds_total` 与 `request_tpot_tokens_total` 的速率之比。无有效边界或不足两个 token 时查看 `request_tpot_skipped_total`。MTP 接受率按窗口累计接受量除以草稿量，无样本保留空缺。
- **KV 与榜单**。同池应使用相同块规格和统计模式。池级 KV 占用按块容量加权，关闭活跃块统计时使用已分配块。峰值看历史曲线，把时间范围右端移到峰值，切换 **Ranking Pool**，点击实例查看历史。双榜各保留最多 5 个在线且快照小于 45 秒的实例，负载榜固定使用最近 5 分钟。少于 10 个实例时两榜可能重叠。
- **缓存来源**。`prompt_tokens_by_source_total` 按 local、store、uncached 拆分已归因的输入。总复用率按本地与 Store 复用量之和除以三项总量计算。命中率面板的 Store 条件命中率按 Store 匹配量除以本地处理后实际查询的 token 数计算。输入 1000 个 token，本地命中 600，Store 匹配并复用 200 时，总命中为 80%，本地为 60%，Store 为 50%。分母不同，两项命中率不能相加。没有来源摘要时只显示完成请求中缓存 token 的总体占比。检查归因覆盖率后再解读分项。Decode 前缀缓存面板按成功接收的 `pd_receive_tokens_total` 计算本地缓存命中和 Prefill 补齐各自的 token 占比。接收成功率按 `pd_receives_total` 终态请求计算，100% 表示全部接收成功，仍可能需要从 Prefill 传输大量 KV。
- **Store**。Query 按一次提交的 future，Load 按一次发布或回滚，Save 按一个跨 rank 的 save_id 统计。查询未命中属于正常完成。客户端收到零匹配时可能已丢失后台异常，需对照 `lookup_exists` 和 `lookup_probe`。启用选择性租约时，状态边界探测单列为 `lookup_probe`。其他操作包括 load_get、save_exists、save_put。只写池没有读取操作。Get/Put 带宽只含成功载荷。部分失败按调用计一次，错误码按可归因的失败 key 计数。SDK 只返回通用负码或抛异常时，保留实际可见粒度。
- **样本与时间**。曲线上的速率和分位数使用滚动窗口，区间合计直接对所选范围求增量。Prometheus 会对窗口边界外推，短区间可能无样本。指标更新依赖调度轮询，先检查抓取状态和快照年龄。

### 升级、告警与大规模部署

升级前备份旧看板。新标签只作用于后续抓取，旧数据不会自动补齐。Queue 新增毫秒桶，建议新版本使用独立部署组或在版本切换后等待一个完整统计窗口再比较。避免跨版本合并不同桶边界的数据。

Compose 自动加载 `lmdeploy.rules.yml`，覆盖失联、快照陈旧、调度停滞、角色配置、PD 回收与隔离、Store 异常。Store 示例阈值为每个池每种操作近 5 分钟至少 100 次调用、异常超过 1% 且持续 5 分钟。阈值与隔离预算需按线上基线调整。通知需自行接入 Alertmanager，TTFT 和 TPOT 的 SLO 由服务方设定。

主看板默认直接查询原始指标。大规模 DP 可在仓库根目录执行以下命令生成固定 5 分钟版本。预计算的速率保留实例地址以支持 DP 筛选，序列数随实例数增加。升级时须同时更新规则与模板，旧版池级规则不保留实例维度。

```bash
python lmdeploy/monitoring/grafana/generate_recorded.py /tmp/lmdeploy-monitor
promtool check rules /tmp/lmdeploy-monitor/lmdeploy.pool.yml
```

将 `lmdeploy.pool.yml` 挂载到 Prometheus 并加入 `rule_files`。确认规则已产生样本后，用同目录生成的 `lmdeploy-dashboard.json` 替换默认主板。两个版本使用同一 UID，不能同时加载。区间合计、实例明细和 Store 详板仍读取原始数据。回退时先恢复默认 JSON，再停用预聚合规则。

## 独立监控端口

使用 `--monitoring-port`，可在每个 API 进程内通过独立线程提供 `/health` 和
`/metrics`，减少同步预处理阻塞推理 API 事件循环时对监控请求的影响：

```bash
lmdeploy serve api_server /path/to/model --server-port 9200 --monitoring-port 9300
```

PyTorch DP 部署会为本机各 API 进程分配连续监控端口。例如
`--dp 8 --monitoring-port 9300` 在单机上使用 `9300～9307`；多机时按每台机器的本地
DP 数量分配。请预留与 API 端口不重叠的监控端口；监控端口被占用时，服务启动失败。
不传此参数时，不启动额外监听器。

需要将 Prometheus 抓取地址和健康检查地址改为监控端口。原 API 端口上的接口仍然保留，
也仍然受推理事件循环阻塞影响；router 不会自动切换到新的健康检查地址。
监控服务沿用 API 服务的监听主机、API key 和 TLS 配置。`/health` 无需认证，
配置 API key 后，访问 `/metrics` 需要携带该 key。设置 `--disable-metrics` 后，
监控端口仅提供 `/health`。

指标读取同一进程内的 Prometheus Registry。指标更新仍在 API 事件循环执行，
因此抓取响应快不代表数据立即更新。`lmdeploy:scheduler_last_update_timestamp_seconds`
表示最近一次调度指标更新的 Unix 时间戳，首次更新前为 0；它不表示所有 token 级指标的更新时间。
调度指标正常情况下约每 10 秒更新一次。

监控端口的 `/health` 直接读取后台探测快照，不等待 API 事件循环。
响应中的 `snapshot_age_seconds` 表示距最近一次快照更新经过的秒数，
首次探测完成前为 `null`。健康和休眠快照超过 `LMDEPLOY_HEALTH_UNHEALTHY_AFTER`
（默认 90 秒）后返回 HTTP 503，直到后台探测刷新，避免 API 事件循环停止推进时一直报告健康。
API 监听器开始停止接收新请求时，监控端口的 `/health` 立即返回 HTTP 503，
即使后台快照仍然健康。
监控线程仍共享进程的 Python GIL，因此无法隔离长时间持有 GIL 的代码；
该选项也不会加速推理或 abort 请求。

## 配置指南

本节介绍如何设置 `lmdeploy/monitoring` 目录中提供的监控套件（Prometheus + Grafana）

## 前提条件

- 已安装 [Docker](https://docs.docker.com/engine/install/) 和 [Docker Compose](https://docs.docker.com/compose/install/)

- 已启用指标系统的 LMDeploy 服务正在运行

## 使用说明 (DP = 1)

1. **启动已启用指标的 LMDeploy 服务**

```
lmdeploy serve api_server Qwen/Qwen2.5-7B-Instruct
```

请根据需求替换模型路径。默认 metrics endpoint 位于 `http://<lmdeploy_server_host>:23333/metrics`。

2. **进入监控目录**

```
cd lmdeploy/monitoring
```

3. **启动监控套件**

```
docker compose up -d
```

此命令将在后台启动 Prometheus 和 Grafana。

4. **访问监控界面**

- Prometheus：浏览器访问 http://localhost:9090.

- Grafana：浏览器访问 http://localhost:3000.

5. **查看仪表盘**

示例 Compose 开启了匿名只读访问。进入 LMDeploy Monitoring 文件夹可查看两张看板。仅在受控网络使用此配置。

## 使用说明 (DP > 1)

1. **启动已启用指标的 LMDeploy 服务**

以模型 `Qwen/Qwen2.5-7B-Instruct` 为例，使用 `DP=2，TP=2` 启动服务：

请先按照[安装说明](../llm/proxy_server.md#安装)安装 LMDeploy Router。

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

访问 `http://127.0.0.1:8000/list_workers` 可以查询 Router 管理的所有 API 服务实例地址。

例如，您可能会看到如下 API 服务地址：

```
http://$host_ip:$api_server_port1

http://$host_ip:$api_server_port2
```

2. **修改 Prometheus 配置**

在 `lmdeploy/monitoring/prometheus.yaml` 中为每个 DP 进程分别设置目标和标签。以下示例为两个 Hybrid 实例。

> 注意：这里应使用实际主机的 IP 地址而非 127.0.0.1，因为当 DP > 1 时，LMDeploy 是通过实际主机 IP 启动 API 服务的。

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

3. **进入监控目录并执行上述相同步骤**

## 故障排除

1. **端口冲突**

检查端口 `23333` (LMDeploy 服务端口)、`9090` (Prometheus 端口) 或 `3000` (Grafana 端口) 是否被占用。解决方案，关闭冲突的端口或如下修改配置文件：

- 修改 Prometheus 抓取的 LMDeploy 服务端口

在 `lmdeploy/monitoring/prometheus.yaml` 中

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
          - '127.0.0.1:23333' # <= 修改此处的 LMDeploy 服务端口 23333，需与实际运行端口一致
        labels: {pd_group: local, pd_role: hybrid, pd_instance: dp0}
```

- 修改 Prometheus 端口

在 `lmdeploy/monitoring/grafana/datasources/datasource.yaml` 中

```
apiVersion: 1
datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    url: http://localhost:9090 # <= 修改此处的 Prometheus 接口端口 9090
    isDefault: true
    editable: false
```

- 修改 Grafana 端口

在 `lmdeploy/monitoring/docker-compose.yaml` 中操作（例如改为 3090 端口）:

方案一：在环境变量中添加 `GF_SERVER_HTTP_PORT`

```
  environment:
- GF_AUTH_ANONYMOUS_ENABLED=true
- GF_SERVER_HTTP_PORT=3090  # <= 添加此行
```

方案二：使用端口映射

```
grafana:
  image: grafana/grafana:latest
  container_name: grafana
  ports:
  - "3090:3000"  # <= 主机端口:容器端口映射
```

- **仪表盘无数据**

尝试向 LMDeploy 服务发送请求生成流量：

```
python3 benchmark/profile_restful_api.py --backend lmdeploy --num-prompts 5000 --dataset-path ShareGPT_V3_unfiltered_cleaned_split.json
```

刷新后仪表盘应显示数据。
