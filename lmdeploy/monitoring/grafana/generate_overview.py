# Copyright (c) OpenMMLab. All rights reserved.
"""Regenerate lmdeploy-dashboard.json with python generate_overview.py."""

from dashboard import (
    ALL,
    INPUT,
    INSTANCE,
    MAIN_UID,
    OUTPUT,
    POOL,
    RANGE_COUNT_HELP,
    SCOPE,
    STORE_UID,
    Dashboard,
    aggregate,
    choices,
    dashboard_url,
    healthy,
    link,
    mean,
    quantile,
    query_var,
    rate,
    ratio,
    selector,
)

PCT = "percentunit"
TOK = "suffix:tok/s"
REQ = "reqps"
COUNT = "short"
S = "s"
STORE_LINK = link("Mooncake Store 详情", STORE_UID)
TTFT = "time_to_first_token_seconds"
TPOT = "request_tpot_seconds"
QUEUE = "request_queue_time_seconds"
E2E = "e2e_request_latency_seconds"
GEN = "generation_tokens_total"
PROMPT = "prompt_tokens_total"
TPOT_WEIGHTED = ratio(rate("request_tpot_decode_seconds_total", OUTPUT), rate("request_tpot_tokens_total", OUTPUT))
MATCHED = ratio(rate("mooncake_store_matched_tokens_total", INPUT), rate("mooncake_store_query_tokens_total", INPUT))
MTP_ACCEPT = rate("spec_decode_num_accepted_tokens_total", OUTPUT)
MTP_DRAFT = rate("spec_decode_num_draft_tokens_total", OUTPUT)
MTP_ROUNDS = rate("spec_decode_num_drafts_total", OUTPUT)
ACCEPT_RATE = ratio(MTP_ACCEPT, MTP_DRAFT)
COMPLETE = rate("requests_finished_total", OUTPUT, 'outcome="success"')
FINISHED = rate("requests_finished_total", OUTPUT)
UP = "up{" + SCOPE + ',pd_role=~"' + ALL + '"}'
STAMP = selector("scheduler_last_update_timestamp_seconds")
GAP = f"time() - {STAMP}"
SOURCE = "prompt_tokens_by_source_total"
LOCAL = rate(SOURCE, INPUT, 'source="local"')
EXTERNAL = rate(SOURCE, INPUT, 'source="store"')
TOTAL = rate(SOURCE, INPUT)
# Engines without a prefill summary can still report total reuse on completed requests.
FALLBACK_HIT = ratio(rate("request_cached_tokens_sum", INPUT), rate("request_prompt_tokens_sum", INPUT))
HIT = f"({ratio(LOCAL + ' + ' + EXTERNAL, TOTAL)}) or ({FALLBACK_HIT})"
PER_POOL = "{{pd_role}}"


def grouped(name, op="sum", role=ALL):
    return aggregate(selector(name, role), "pd_role", op)


def kv(role=ALL, by="pd_role"):
    # Same healthy population and same instant for both sides. Fall back to
    # allocated only when active block tracking is explicitly disabled.
    active = selector("kv_cache_blocks", role, 'kind="active"')
    allocated = selector("kv_cache_blocks", role, 'kind="allocated"')
    capacity = selector("kv_cache_blocks", role, 'kind="capacity"')
    used = healthy(f"{active} or ignoring(kind) {allocated}", role)
    size = healthy(capacity, role)
    return ratio(aggregate(used, by), aggregate(size, by))


def rank_panels(d, ids, title, metric, unit, desc, detail):
    url = dashboard_url(MAIN_UID, keep_instance=False)
    url += "&var-pool=${pool}&var-instance=${__field.labels.instance:percentencode}"
    data_links = [dict(title="查看实例趋势", url=url + f"&viewPanel={detail}", targetBlank=True)]
    for pid, op, label in zip(ids, ["topk", "bottomk"], ["最高", "最低"], strict=True):
        d.panel(
            pid,
            f"$pool · {title} {label} 5",
            [(INSTANCE, f"{op}(5, {healthy(metric, POOL)})")],
            unit,
            kind="bargauge",
            h=7,
            data_links=data_links,
            desc=desc + " 取时间范围终点。只保留在线且调度快照不超过 45 秒的实例。",
        )


def overview(d):
    d.row(1, "01   服务总览   /   Worker 口径")
    d.stat(
        100,
        "采集在线 / 已发现",
        [("在线", f"sum({UP})"), ("发现", f"count({UP})")],
        desc="在线表示 Prometheus 最近抓取成功。推理进程退出后 API 仍可能响应，请同时查看成功完成和中止率。",
    )
    d.stat(101, "调度快照陈旧", f"sum(({GAP}) >= bool 45)", desc="最近 45 秒未更新。失联目标同时查看在线数。")
    d.stat(2, "成功完成", COMPLETE, REQ, desc="PD 只计 Decode。入口重试和 Prefill 失败请在入口单独统计。")
    d.stat(
        102,
        "错误率 / 中止率",
        [
            ("错误", ratio(rate("requests_finished_total", OUTPUT, 'outcome="error"'), FINISHED)),
            ("中止", ratio(rate("requests_finished_total", OUTPUT, 'outcome="abort"'), FINISHED)),
        ],
        PCT,
        decimals=2,
        desc="输出侧 error、abort 分别占全部终态的比例。引擎退出可能表现为中止。主动取消见各池异常终态。",
    )
    d.stat(7, "TTFT · P99", quantile(TTFT, INPUT, 99), S)
    d.stat(103, "请求 TPOT · P99", quantile(TPOT, OUTPUT, 99), S)
    d.stat(104, "逻辑输入", rate(PROMPT, INPUT), TOK)
    d.stat(3, "输出吞吐", rate(GEN, OUTPUT), TOK)
    d.stat(105, "等待调度", [(PER_POOL, grouped("num_requests_waiting"))])
    d.stat(4, "最高 KV 占用", aggregate(healthy(selector("gpu_cache_usage_perc"), ALL), op="max"), PCT)
    d.stat(
        5,
        "总复用率",
        HIT,
        PCT,
        desc="输入侧本地与 Store 贡献之和。无来源归因时按完成请求的缓存 token / 输入 token 计算。",
    )
    d.stat(6, "MTP 接受率", ACCEPT_RATE, PCT)


def timing(d):
    d.row(32, "02   性能与等待   /   输入侧取 Prefill 或 Hybrid，输出侧取 Decode 或 Hybrid")
    d.latency(33, "输入侧 · TTFT", TTFT, INPUT, desc="获取 handle 后到首个非空响应。客户端网络和前置排队另计。")
    d.latency(
        61,
        "输出侧 · 请求级 TPOT",
        TPOT,
        OUTPUT,
        desc="每个完成请求只观察一次。至少需要两个生成 token 和可靠的首尾时间。",
    )
    d.latency(30, "输入侧 · 引擎排队 Queue", QUEUE, INPUT, desc="首次入队至首次本地调度。PD 接收排队在调度详情中单列。")
    d.latency(34, "输出侧 · 请求 E2E（Worker）", E2E, OUTPUT, desc="不含获取 API handle 的等待与前置路由。")
    d.latency(106, "输入侧 · API handle 等待", "api_handle_wait_seconds", INPUT)
    d.latency(37, "输入侧 · Prefill 计算阶段", "request_prefill_time_seconds", INPUT)
    d.row(107, "更多阶段与区间统计   /   TPOT、样本量与 Decode 接管")
    d.panel(62, "输出侧 · TPOT 均值", [("请求等权", mean(TPOT, OUTPUT)), ("Token 加权", TPOT_WEIGHTED)], S)
    d.latency(38, "输出侧 · Decode 阶段耗时", "request_decode_time_seconds", OUTPUT)
    d.latency(39, "输入侧 · Worker 推理耗时", "request_inference_time_seconds", INPUT)
    d.latency(108, "仅 PD · Decode 接管至首输出", TTFT, "decode")
    d.panel(
        109,
        "区间均值 · 整段时间",
        [
            (title, mean(name, role, window="$__range"))
            for title, name, role in [("TTFT", TTFT, INPUT), ("TPOT", TPOT, OUTPUT), ("E2E", E2E, OUTPUT)]
        ],
        S,
        kind="stat",
        h=5,
    )
    d.panel(
        110,
        "区间样本量 · 整段时间",
        [
            (title, rate(name + "_count", role, count=True, window="$__range"))
            for title, name, role in [("TTFT", TTFT, INPUT), ("TPOT", TPOT, OUTPUT), ("E2E", E2E, OUTPUT)]
        ],
        kind="stat",
        h=5,
        unit="none",
        desc=RANGE_COUNT_HELP,
        decimals=0,
    )


def cache(d):
    d.row(8, "03   KV Cache   /   当前占用、历史峰值与实例分布")
    hit_lines = [("总命中", HIT), ("本地", ratio(LOCAL, TOTAL)), ("Store 条件命中", MATCHED)]
    hit_help = (
        "总命中和本地以已归因输入为分母。Store 条件命中 = Store 匹配 token / 扣除本地前缀后查询的 token，"
        "不含 PD 导入，无查询时留空。输入 1000，本地复用 600，Store 匹配并复用 200，分别为 80%、60%、50%。"
        "匹配后加载失败仍计入 Store 匹配，但不计入实际复用。无来源归因时总命中回退到完成请求的缓存占比。"
    )
    peak = aggregate(healthy(selector("gpu_cache_usage_perc"), ALL), "pd_role", "max")
    usage = [("{{pd_role}} · 整体", kv()), ("{{pd_role}} · 最高", peak)]
    d.panel(9, "当前占用 · 容量加权与池内最高", usage, PCT, kind="bargauge", h=6)
    d.panel(12, "当前命中率 · 输入侧", hit_lines, PCT, kind="bargauge", h=6, desc=hit_help)
    d.panel(
        10,
        "KV 占用率 · 按池",
        usage,
        PCT,
        w=24,
        desc="整体按块容量加权，最高取每个时刻的单实例峰值。关闭活跃块采集时使用已分配块。同池应统一块规格与统计模式。",
    )
    d.panel(
        56,
        "前缀缓存命中率 · 输入侧",
        hit_lines,
        PCT,
        desc=hit_help,
    )
    received = rate("pd_receive_tokens_total", "decode")
    d.panel(
        170,
        "前缀缓存命中率 · Decode",
        [
            ("本地命中", ratio(rate("pd_receive_tokens_total", "decode", 'source="local"'), received)),
            ("Prefill 补齐", ratio(rate("pd_receive_tokens_total", "decode", 'source="remote"'), received)),
            (
                "接收成功率（请求）",
                ratio(rate("pd_receives_total", "decode", 'outcome="success"'), rate("pd_receives_total", "decode")),
            ),
        ],
        PCT,
        desc="仅 PD。成功接收的前缀 token 中，已在 Decode 本地缓存的占比与从 Prefill 补齐的占比之和为 100%。"
        "接收成功率按终态请求数计算。没有接收样本时留空。",
    )
    rank_panels(
        d, [11, 111], "KV 占用", selector("gpu_cache_usage_perc", POOL), PCT, "有效实例少于 10 时两榜可能重叠。", 168
    )


def throughput(d):
    d.row(41, "04   吞吐与负载   /   请求量、并发与排队")
    d.panel(
        42,
        "输入侧 · 逻辑输入与实际计算",
        [("逻辑输入", rate(PROMPT, INPUT)), ("实际计算", rate("prefill_computed_tokens_total", INPUT))],
        TOK,
    )
    d.panel(112, "输出侧 · 生成吞吐", [("输出", rate(GEN, OUTPUT))], TOK)
    d.panel(
        43,
        "输出侧 · 请求到达与完成",
        [
            ("到达", rate("requests_started_total", OUTPUT)),
            ("成功完成", COMPLETE),
            ("全部终态", FINISHED),
        ],
        REQ,
    )
    d.panel(
        113,
        "各池 · 异常终态 / $window",
        [
            (
                "{{pd_role}} · {{outcome}}",
                rate("requests_finished_total", ALL, 'outcome!="success"', "pd_role, outcome", count=True),
            )
        ],
        desc="按 Worker 角色分别统计 error、abort 和 cancel。同一个 PD 请求可能在两侧留下记录。",
    )
    d.panel(29, "Running · 正在执行", [(PER_POOL, grouped("num_requests_running"))])
    d.panel(
        114,
        "Waiting · 等待调度",
        [(PER_POOL, grouped("num_requests_waiting"))],
        desc="Decode 等待包含 PD 排队、接收中及已就绪请求。",
    )
    candidates = [
        f"avg_over_time({selector(name, POOL)}[5m])" for name in ("num_requests_waiting", "num_requests_running")
    ]
    candidates.append("rate(" + selector("requests_finished_total", POOL, 'outcome="success"') + "[5m])")
    metric = " or ".join(f"({expr} and on() (vector($load) == {i}))" for i, expr in enumerate(candidates))
    rank_panels(d, [115, 116], "${load:text}", metric, COUNT, "按最近 5 min 的平均请求数或成功完成速率排名。", 169)


def scheduling(d):
    d.row(27, "05   调度细节   /   等待层级与资源压力")
    for pid, title, name in (
        (28, "API 已派发", "num_api_requests_routed"),
        (117, "API 尚未派发", "num_api_requests_waiting"),
        (118, "API 正在等 handle", "api_handle_waiters"),
    ):
        d.panel(pid, title, [(PER_POOL, grouped(name))])
    d.panel(
        119,
        "最老等待年龄",
        [("{{pd_role}} · {{stage}}", aggregate(selector("oldest_waiting_seconds"), "pd_role,stage", "max"))],
        S,
    )
    d.panel(
        120,
        "抢占与块驱逐",
        [
            ("{{pd_role}} · 抢占", rate("preemptions_total", by="pd_role")),
            ("{{pd_role}} · 驱逐", rate("evicted_blocks_total", by="pd_role")),
        ],
        "ops",
    )
    d.panel(
        121,
        "预填充计算与重算",
        [
            ("计算", rate("prefill_computed_tokens_total", INPUT)),
            ("其中重算", rate("prefill_recomputed_tokens_total", INPUT)),
        ],
        TOK,
    )
    d.panel(
        15,
        "输入复用与缺口",
        [("本地", LOCAL), ("Store", EXTERNAL), ("未复用", rate(SOURCE, INPUT, 'source="uncached"'))],
        TOK,
    )
    d.panel(
        60,
        "命中与归因覆盖",
        [
            ("本地条件命中", ratio(rate("prefix_cache_hits_total", INPUT), rate("prefix_cache_queries_total", INPUT))),
            ("归因覆盖", ratio(TOTAL, rate("request_prompt_tokens_sum", INPUT))),
        ],
        PCT,
    )
    d.latency(122, "仅 PD · 接收准入排队", "pd_receive_stage_seconds", "decode", 'stage="queue"')
    d.latency(123, "仅 PD · KV 就绪至首次调度", "pd_receive_stage_seconds", "decode", 'stage="ready_wait"')


def store_summary(d):
    d.row(124, "06   Mooncake Store   /   命中、有效带宽与异常")
    d.panel(58, "输入侧 · Store 条件命中率", [("匹配 / 查询", MATCHED)], PCT, links=[STORE_LINK])
    d.panel(
        125,
        "加载回退 / $window",
        [("{{reason}}", rate("mooncake_store_fallback_total", INPUT, by="reason", count=True))],
        links=[STORE_LINK],
    )
    operation_url = dashboard_url(STORE_UID) + (
        "&var-store_role=${__field.labels.pd_role}&var-operation=${__field.labels.operation}"
    )
    operation_links = [dict(title="查看该池与操作的错误和时延", url=operation_url, targetBlank=True)]
    bandwidth = rate("mooncake_store_operation_bytes_total", by="pd_role,operation")
    d.panel(
        126,
        "有效读写带宽",
        [("{{pd_role}} · {{operation}}", bandwidth + " / 1048576")],
        "suffix:MiB/s",
        links=[STORE_LINK],
        data_links=operation_links,
    )
    d.panel(
        127,
        "异常调用 / $window",
        [
            (
                "{{pd_role}} · {{operation}}",
                rate("mooncake_store_operation_total", extra='status!="ok"', by="pd_role,operation", count=True),
            )
        ],
        links=[STORE_LINK],
        data_links=operation_links,
    )
    d.panel(
        128,
        "Store RPC · P95",
        [
            (
                "{{pd_role}} · {{operation}}",
                quantile("mooncake_store_operation_time_seconds", ALL, 95, by="pd_role,operation"),
            )
        ],
        S,
        links=[STORE_LINK],
        data_links=operation_links,
    )
    d.panel(129, "待完成保存", [(PER_POOL, grouped("mooncake_store_pending_saves"))], links=[STORE_LINK])


def handoff(d):
    d.row(130, "07   Mooncake PD   /   仅适用于 Prefill、Decode 分离部署")

    def gauges(pid, title, role, names, unit=COUNT, op="sum"):
        d.panel(pid, title, [(label, aggregate(selector(name, role), op=op)) for label, name in names], unit)

    gauges(131, "P · 源端持有", "prefill", [("未释放", "pd_exports"), ("已领取", "pd_grants")])
    gauges(
        132,
        "D · 接收三态",
        "decode",
        [
            ("排队", "num_pd_requests_queued"),
            ("传输中", "num_pd_requests_receiving"),
            ("就绪", "num_pd_requests_ready"),
        ],
    )
    d.latency(133, "P · 发布至首次领取", "pd_export_claim_seconds", "prefill")
    d.latency(134, "D · 接收至可用", "pd_receive_stage_seconds", "decode", 'stage="receive"')
    d.latency(135, "P · 持有至释放", "pd_export_hold_seconds", "prefill")
    d.latency(136, "D · 跨 rank 传输耗时", "mooncake_pd_transfer_seconds", "decode")
    d.panel(
        137,
        "P · 发布与释放",
        [
            ("发布", rate("pd_exports_published_total", "prefill")),
            ("释放 · {{reason}}", rate("pd_exports_released_total", "prefill", by="reason")),
        ],
        "ops",
    )
    d.panel(
        138, "D · 接收终态 / $window", [("{{outcome}}", rate("pd_receives_total", "decode", by="outcome", count=True))]
    )
    d.panel(139, "D · 接收来源", [("{{source}}", rate("pd_receive_tokens_total", "decode", by="source"))], TOK)
    d.panel(
        140,
        "D · 成功传输带宽",
        [("有效载荷", rate("mooncake_pd_transfer_bytes_sum", "decode") + " / 1048576")],
        "suffix:MiB/s",
    )
    d.panel(
        141, "D · 接收失败 / $window", [("{{reason}}", rate("pd_failures_total", "decode", by="reason", count=True))]
    )
    d.panel(
        142,
        "D · 原生传输终态 / $window",
        [("{{status}}", rate("mooncake_pd_transfers_total", "decode", by="status", count=True))],
    )
    gauges(
        143,
        "D · 未结束请求年龄",
        "decode",
        [
            ("排队", "pd_oldest_queued_seconds"),
            ("传输", "pd_oldest_receiving_seconds"),
            ("隔离", "pd_oldest_quarantine_seconds"),
        ],
        S,
        "max",
    )
    gauges(144, "P · 最老未释放年龄", "prefill", [("持有", "pd_oldest_export_seconds")], S, "max")
    gauges(
        145,
        "D · 隔离与在途 ticket",
        "decode",
        [("隔离请求", "pd_quarantined"), ("在途 ticket", "mooncake_pd_pending_tickets")],
    )
    d.panel(146, "P · 强制回收 / $window", [("强制回收", rate("pd_forced_releases_total", "prefill", count=True))])
    d.panel(
        147,
        "控制消息",
        [
            (
                "{{pd_role}} · {{action}} · {{result}}",
                rate("pd_control_total", "prefill|decode", by="pd_role,action,result"),
            )
        ],
        "ops",
    )
    d.panel(148, "D · 控制耗时 P95", [("{{action}}", quantile("pd_control_seconds", "decode", 95, by="action"))], S)
    d.latency(149, "D · 传输分段数", "mooncake_pd_transfer_segments", "decode", unit=COUNT)
    d.latency(150, "D · 最慢 rank 计划耗时", "mooncake_pd_plan_seconds", "decode")
    gauges(158, "P · 持有的块引用", "prefill", [("引用", "pd_pinned_block_refs")])
    gauges(159, "D · 接收中的请求总数", "decode", [("在途", "pd_receives_inflight")])
    d.latency(160, "D · 单次成功传输量", "mooncake_pd_transfer_bytes", "decode", unit="bytes")
    other = " - ".join(
        aggregate(selector("num_" + name, "decode"))
        for name in ("requests_waiting", "pd_requests_queued", "pd_requests_receiving", "pd_requests_ready")
    )
    d.panel(161, "D · 其他等待", [("扣除 PD 三态", other)], desc="接收三态均计入 Waiting，不可重复相加。")


def profile(d):
    d.row(17, "08   请求画像与 MTP   /   长度分布、接受率与输出间隔")
    for i, (role, label, name) in enumerate(
        ((INPUT, "输入", "request_prompt_tokens"), (OUTPUT, "输出", "request_generation_tokens"))
    ):
        d.latency(44 + i, label + "长度", name, role, unit=COUNT)
    d.heatmap(46, "输入长度分布", "request_prompt_tokens", INPUT, unit=COUNT, scheme="Spectral")
    d.heatmap(47, "输出长度分布", "request_generation_tokens", OUTPUT, unit=COUNT, scheme="Spectral")
    d.panel(
        14,
        "零复用请求占比",
        [
            (
                "零复用",
                ratio(
                    rate("request_cache_hit_ratio_bucket", INPUT, 'le=~"0([.]0)?"'),
                    rate("request_cache_hit_ratio_count", INPUT),
                ),
            )
        ],
        PCT,
    )
    d.latency(16, "每请求复用 token", "request_cached_tokens", INPUT, unit=COUNT)
    d.panel(18, "MTP · 接受率", [("接受率", ACCEPT_RATE)], PCT)
    d.panel(19, "MTP · 平均接受长度", [("含额外 token", "1 + " + ratio(MTP_ACCEPT, MTP_ROUNDS))], "suffix:tok/轮")
    by_position = rate("spec_decode_num_accepted_tokens_per_pos_total", OUTPUT, by="position")
    d.panel(
        20,
        "MTP · 按草稿位置接受率",
        [("位置 {{position}}", f"{by_position} / on() group_left() ({MTP_ROUNDS} > 0)")],
        PCT,
        desc="位置从 0 开始。各位置接受数除以总验证轮数。",
    )
    d.panel(
        21, "MTP · 草稿吞吐", [("提出", MTP_DRAFT), ("接受", MTP_ACCEPT), ("拒绝", MTP_DRAFT + " - " + MTP_ACCEPT)], TOK
    )
    d.latency(36, "输出迭代间隔", "iter_token_latency", OUTPUT)
    d.latency(35, "迭代等权 TPOT", "time_per_output_token_seconds", OUTPUT)


def health(d):
    d.row(48, "09   健康与排障   /   采集、调度推进与实例诊断")
    d.panel(51, "在线目标", [(PER_POOL, aggregate(UP, "pd_role"))])
    d.panel(151, "最老调度快照", [(PER_POOL, aggregate(GAP, "pd_role", "max"))], S)
    busy = selector("num_requests_waiting") + " + " + selector("num_requests_running")
    gap = "time() - " + selector("scheduler_last_progress_timestamp_seconds")
    d.panel(
        152, "有请求时距上次调度推进的时间", [(PER_POOL, aggregate(f"({gap}) and ({busy} > 0)", "pd_role", "max"))], S
    )
    d.panel(153, "指标队列深度", [(PER_POOL, grouped("metrics_queue_depth", "max"))])
    d.panel(
        154,
        "异常样本 / $window",
        [
            ("{{phase}} · {{reason}}", rate("request_timing_invalid_total", by="phase,reason", count=True)),
            (
                "TPOT · {{reason}}",
                rate("request_tpot_skipped_total", OUTPUT, 'reason!="too_short"', "reason", count=True),
            ),
        ],
    )
    d.panel(
        155,
        "指标采集失败 / $window",
        [
            ("{{stage}}", rate("metrics_update_failures_total", by="stage", count=True)),
            ("传输快照", rate("transfer_metrics_poll_failures_total", count=True)),
        ],
    )
    for pid, title, metric, unit, op in (
        (52, "最短运行时间", "process_start_time_seconds", S, "min"),
        (53, "CPU 使用量", "process_cpu_seconds_total", "cores", "sum"),
        (54, "常驻内存", "process_resident_memory_bytes", "bytes", "sum"),
        (55, "最大打开文件数", "process_open_fds", COUNT, "max"),
    ):
        expr = metric + "{" + SCOPE + ',pd_role=~"' + ALL + '"}'
        if pid == 52:
            expr = "time() - " + expr
        if pid == 53:
            expr = f"rate({expr}[$window])"
        d.panel(pid, title, [(PER_POOL, aggregate(expr, "pd_role", op))], unit)
    d.panel(
        156,
        "Worker 传输快照年龄",
        [
            (
                PER_POOL,
                aggregate("time() - " + selector("transfer_metrics_last_update_timestamp_seconds"), "pd_role", "max"),
            )
        ],
        S,
    )
    info = aggregate(selector("engine_info"), "pd_role,role,store,cache")
    d.panel(
        162,
        "引擎配置 · 实例数",
        [("{{pd_role}} → {{role}} · {{store}} · {{cache}}", info)],
        desc="依次为抓取角色、实际引擎角色、Store 能力和 KV 使用量口径。角色不一致时检查抓取标签。",
    )
    d.panel(
        163,
        "进程重启 / $window",
        [
            (
                PER_POOL,
                aggregate(
                    "changes(process_start_time_seconds{" + SCOPE + ',pd_role=~"' + ALL + '"}[$window])', "pd_role"
                ),
            )
        ],
    )
    d.panel(157, "PD handle 拒绝 / $window", [("拒绝", rate("pd_handle_rejections_total", "decode", count=True))])
    d.panel(
        168,
        "各 DP 实例 · KV 占用",
        [(INSTANCE, selector("gpu_cache_usage_perc"))],
        PCT,
    )
    d.panel(
        169,
        "各 DP 实例 · 请求数",
        [(INSTANCE + " · " + name, selector("num_requests_" + name)) for name in ("running", "waiting")],
    )


def build():
    d = Dashboard(
        MAIN_UID,
        "LMDeploy",
        "按部署组和模型查看 Worker 趋势。PD 输入和输出分开统计，Hybrid 使用单池。"
        "DP 实例筛选所有面板，榜单池仅控制双榜。必须配置 pd_group 与 pd_role。",
    )
    d.variables.extend(
        [
            query_var("pool", "榜单池", f"label_values({selector('num_requests_running')},pd_role)"),
            choices("load", "负载排序", {"Waiting": "0", "Running": "1", "完成速率 req/s": "2"}),
        ]
    )
    d.links.append(STORE_LINK)
    for section in (overview, timing, cache, throughput, scheduling, store_summary, handoff, profile, health):
        section(d)
    return d


if __name__ == "__main__":
    build().save("lmdeploy-dashboard.json")
