# 生产环境指标监控

LMDeploy 通过 Prometheus 暴露监控指标，并通过 Grafana 提供可视化界面。

对于 PyTorch 后端，`lmdeploy:gpu_cache_usage_perc` 默认仅统计仍被活跃请求引用的 GPU 逻辑块。
同一逻辑块被多个请求共享时只计算一次，仅由前缀缓存或已停止会话持有的逻辑块不会被计算，适合跨副本路由时比较请求负载。
启动服务前设置 `LMDEPLOY_ENABLE_REQUEST_CACHE_USAGE_METRIC=0` 后，同一指标将改为 GPU 逻辑块总占用率，
其中包括为前缀复用保留的逻辑块。

## 调度进度与 PyTorch 队列压力

- `lmdeploy:kv_cache_blocks` 排除为填充预留的 GPU 块。`kind="capacity"` 表示可分配的总容量。
  `kind="allocated"` 包含为复用保留的块，`kind="used"` 统计活跃请求引用的去重块数，关闭仅统计请求的配置时等于已分配块数。
  `lmdeploy:gpu_cache_usage_perc` 为已使用块数除以可分配总容量。跨实例汇总时，使用已使用块总和除以容量总和。
- `lmdeploy:preemptions_total` 统计就绪或运行中的序列被抢占后退回等待队列的次数。同一序列多次抢占分别计数。
  清理已结束或已在等待队列中的序列不计入该指标。
  `lmdeploy:evicted_blocks_total` 统计淘汰的前缀缓存块数。
- `lmdeploy:oldest_waiting_seconds` 统计普通等待队列中最早入队序列本次等待的时间。重新排队重新计时，
  独立的 PD、媒体和远程加载队列不计入该指标。
- PyTorch Decode 实例的 `lmdeploy:pd_oldest_request_seconds{stage}` 展示每个接收阶段中当前停留最久的请求已停留的秒数。
  `queued` 表示等待准入，`receiving` 包含准备和传输 KV 的时间，`ready` 表示导入后等待调度。
  重新进入阶段时重新计时，阶段为空时归零。两次调度采样之间完成的短请求可能不会出现在快照中。
- PyTorch 和 TurboMind 的 `lmdeploy:scheduler_last_progress_timestamp_seconds` 在首次成功采集前为零。
  首次采集即使 tick 为零也会记录基准时间，之后在 tick 变化时更新。仅处理连接器任务也会推进调度 tick，模型输出请查看 Token 吞吐。
  结合 `lmdeploy:scheduler_last_update_timestamp_seconds` 和积压请求判断，空闲实例可能长时间没有调度。

## 前缀缓存

PyTorch 后端分别统计本地前缀缓存和 Mooncake Store，均沿用当前引擎的累计统计方式：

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

对于完成且有有效预填充摘要的 PyTorch 请求，`lmdeploy:prompt_tokens_by_source_total` 按首次执行时的来源，
将本轮输入拆分为本地复用（`source="local"`）、外部加载后复用（`source="external"`）和其余输入（`source="uncached"`）。
抢占后的重复计算不增加输入。跳过 Decode 导入的请求和缺失摘要的请求。可在输入侧将三项之和与
`lmdeploy:request_prompt_tokens_sum` 对比，检查统计覆盖率。

例如，输入 1,000 个 token，本地命中 600 个，外部额外加载并复用 200 个，总复用率为 80%，外部贡献为 20%。
若命中的 token 均加载成功，则外部查询命中率为 200 / 400 = 50%。计算该命中率应使用已有的外部命中和查询计数器。
加载失败时，查询仍可能命中。重试后，以首次实际执行预填充时跳过的本轮输入为准，包括回收后重新命中的更长本地前缀。
本地与外部复用之和等于 API 用量和 Prefill 交接中报告的缓存 token 数。加载失败的部分不计入外部复用。

`lmdeploy:prefill_computed_tokens_total` 统计首次预填充结果被接受前实际执行的全部位置数，包含重复计算。
`lmdeploy:prefill_recomputed_tokens_total` 统计其中因回退而重复执行的位置数。首次预填充结果被接受时，摘要即固定，
后续 Decode 抢占引发的重算不计入这两个指标。两个计数器在请求完成时更新，一次可能计入多个预填充分块。

吞吐日志中的 `External KV (loaded tokens/load failures/save failures)` 同时打印以上三个累计传输指标。
加载 token 数包含块重叠和重试产生的传输。加载失败次数排除已取消的请求。多个 worker
同时报告失败时，同一写入操作只计一次。

例如，下列 PromQL 按模型汇总各 DP 引擎最近 5 分钟的外部 token 命中率：

```promql
sum by (model_name) (rate(lmdeploy:external_prefix_cache_hits_total[5m]))
/
sum by (model_name) (rate(lmdeploy:external_prefix_cache_queries_total[5m]))
```

对于 Turbomind 后端，`lmdeploy:gpu_cache_usage_perc` 表示存活的前缀缓存和检查点对象所占字节数与已配置缓存区域大小的比值。
前缀缓存命中指标统计请求首次被调度时实际跳过的 prompt token。Turbomind 目前仅在 DP 1 时报告调度指标，
尚不支持 DP 大于 1 时的逐 rank Turbomind 指标。

## 请求时延

使用 `lmdeploy:request_tpot_seconds` 查看已完成请求的平均每个输出 Token 耗时（TPOT）分布。
每个生成至少两个 Token 且计时有效的已完成请求贡献一个样本，取首末非空输出的时间差，除以输出 Token 数减一。
空的结束消息不延长计时。引擎统计可能包含 API 用量中省略的停止 Token。
如果文本停止串截断了批次，最后一个被接受的 Token 可能没有独立的时间戳。保留已接受的 Token 数和 E2E 时延，跳过无法确定终点的区间。
以下两个表达式分别按请求等权和按首个 Token 之后的 Token 数加权。PD 分离部署时，所有 TPOT 查询都应通过采集标签限定到 Decode 实例。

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

输出零个或一个 Token 的请求没有可计算的 Token 间隔，因此不参与 TPOT 均值和分位数统计。
这类请求计入 `lmdeploy:request_tpot_skipped_total{reason="too_short"}`。

- PyTorch 的 Decode 从首个 Token 计到末个 Token，Inference 从首次调度计到末个 Token。单 Token 请求的 Decode 耗时为零。仅评分时，Prefill 计到引擎完成时间，缺失时使用 API 完成时间。
- 首批合并了多个 Token 且缺少有效的首 Token 时间时，跳过 Prefill、Decode 和 TPOT。若末 Token 和首次调度时间有效，仍可统计 Inference。
- PyTorch 使用墙钟时间。TurboMind 在 Python 读取输出时打点，测得的间隔可能包含交付延迟。
- `lmdeploy:request_tpot_skipped_total` 按原因统计输出过短、时间边界缺失或时间戳异常的请求。
- `lmdeploy:iter_token_latency` 统计 API 观察到的相邻非空输出的时间间隔。`lmdeploy:time_per_output_token_seconds` 将该间隔除以本次输出的新增 Token 数。一次输出可能包含多个投机解码 Token，也可能合并了多次迭代。
- Worker TTFT 从获取请求句柄并下发任务开始，到 API 进程收到首个非空输出结束。Worker E2E 从同一起点计时到最终响应。客户端观测值还受到路由和网络传输影响。
- Decode 在 KV 就绪后用本地时钟记录导入的首个 Token。导入请求跳过本地排队、预填充和推理时延直方图，这些阶段请查看 Prefill 实例。
- `lmdeploy:request_timing_invalid_total` 记录各阶段剔除的异常样本。排队时延新增了 300 毫秒以下的分桶，滚动升级期间请分开计算不同分桶版本的分位数。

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
docker compose up
```

此命令将在后台启动 Prometheus 和 Grafana。

4. **访问监控界面**

- Prometheus：浏览器访问 http://localhost:9090.

- Grafana：浏览器访问 http://localhost:3000.

5. **登录 Grafana**

- 默认用户名：`admin`

- 默认密码：`admin` （首次登录后会提示修改密码）

6. **查看仪表盘**

预配置的 LMDeploy 仪表盘将自动加载。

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

用实际对外提供服务的地址抓取每个 worker，每个地址只抓取一次。同一部署的所有 worker 使用相同的 `pd_group`。
混合部署设置 `pd_role: hybrid`，分离部署根据角色设置为 `prefill` 或 `decode`。`pd_instance` 表示角色内的 DP 编号。
升级已有环境时，请先补充这些目标标签并重新加载 Prometheus 配置，再导入看板。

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

3. **进入监控目录并执行上述相同步骤**

### 看板使用方法

- 先选择部署和模型。`DP Instance` 按抓取地址过滤所有面板，分离部署可同时选择两种角色。
  TTFT 和输入吞吐统计输入侧，TPOT 和输出吞吐统计输出侧。Worker E2E 不包含路由和其他 worker 耗时。
- `Ranking Pool` 只影响排行榜。点击条形图查看单实例历史。榜单排除抓取失败或调度数据超过 45 秒未更新的实例。
- `KV Cache Usage` 按角色用已使用块总数除以总容量。只要一个健康实例缺少有效的块数或容量，该角色就展示全体健康实例的平均使用率。
- `Rate Window` 控制速率、均值和分位数的滚动窗口。长度热力图展示每个桶的实测请求数。缺少样本时曲线留空。
  MTP 需要开启投机解码。`Worker RPS` 统计引擎 FINISH 事件速率。
- `Request Queue Time` 的均值同时覆盖新旧实例。分位数仅合并窗口内持续提供从 1 毫秒起分桶的实例，滚动升级期间覆盖范围可能更小。
- 展开 `PD Decode · KV Receive` 可查看健康 Decode 实例按阶段汇总的请求数和最长停留时间。
  各阶段请求数已计入 `Waiting Requests`。滚动升级期间，最长时间仅覆盖已上报时长的实例。该区域默认折叠，方便混合部署使用。
- `External KV Tokens · Decode` 分别展示外部查询与命中速率。PD 接收的准入与完成可能落在不同窗口，
  计数也可能包含 Store 流量，因此两者相除无法得到 PD 接收成功率。
- 均值、分位数、热力图和 Token 比例使用采样间的实测增量。同一实例参与计算的计数器至少要有两个采样且采样数一致。
  一侧重置时，分子和分母同时排除该实例。`Scrape Targets` 展示检测到重启的实例数。重启点移出窗口后，实例恢复参与计算。
  每秒速率仍由 Prometheus 外推。
- `Prefix Cache Hit Rate · Input` 的 Overall 和 Local 使用同一批已归因输入。没有可用来源时，仅 Overall 回退到缓存
  Token 数除以输入 Token 数。External lookup 始终以本地命中后额外查询的 Token 数为分母。
- 修改 `lmdeploy/monitoring/grafana/generate_dashboard.py` 后，用 Python 执行该脚本重新生成看板 JSON。

## 故障排除

1. **端口冲突**

检查端口 `23333` (LMDeploy 服务端口)、`9090` (Prometheus 端口) 或 `3000` (Grafana 端口) 是否被占用。解决方案，关闭冲突的端口或如下修改配置文件：

- 修改 Prometheus 抓取的 LMDeploy 服务端口

在 `lmdeploy/monitoring/prometheus.yaml` 中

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
          - '127.0.0.1:23333' # <= 修改此处的 LMDeploy 服务端口 23333，需与实际运行端口一致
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

## 请求结果与 API 排队

`lmdeploy:requests_started_total` 统计生成请求，包含预处理失败的请求。
`lmdeploy:requests_finished_total` 按 `outcome` 统计终态，每个请求只结算一次。取值为 `success`（成功）、
`error`（报错）、`abort`（引擎中止或会话过期）和 `cancel`（调用方取消）。
引擎返回 FINISH 后即完成生成，即使调用方在收到最终 API 响应前断开连接。FINISH 前的流式解析或工具校验失败计为错误。
生成完成后发生的解析和 HTTP 或 SSE 交付失败不改变生成结果。PD 分离部署时，使用 Decode 的完成数计算输出请求吞吐，单独观察 Prefill 失败数。

- `lmdeploy:num_api_requests_routed` 统计已借出且尚未归还的句柄，包括评分、池化和 PD 接收使用的句柄。
  `lmdeploy:num_api_requests_waiting` 和 `lmdeploy:api_handle_waiters` 统计等待普通句柄的请求数。
  `lmdeploy:api_handle_oldest_wait_seconds` 记录其中最长的等待时间。
  `lmdeploy:api_handle_wait_seconds` 统计成功获取句柄的耗时，发生在引擎排队之前。PD 接收句柄跳过此队列，使用
  `lmdeploy:pd_handle_rejections_total` 观察触发接收上限的请求。
- 休眠或排空时 `lmdeploy:serving` 为 0。判断服务是否仍在工作，请结合调度快照时间
  `lmdeploy:scheduler_last_update_timestamp_seconds` 和抓取状态 `up`。
- `lmdeploy:metrics_update_failures_total` 分开统计调度采集和输出处理失败。`lmdeploy:metrics_queue_depth` 记录待处理的输出批次数。
  调度采集阻塞时，仍可在抓取时读取队列深度、句柄等待情况和服务状态。
