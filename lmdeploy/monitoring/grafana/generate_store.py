# Copyright (c) OpenMMLab. All rights reserved.
"""Regenerate mooncake_store.json with python generate_store.py."""

from dashboard import (
    ALL,
    MAIN_UID,
    RANGE_COUNT_HELP,
    STORE,
    STORE_UID,
    Dashboard,
    aggregate,
    link,
    mean,
    quantile,
    query_var,
    rate,
    ratio,
    selector,
)

RPC = "mooncake_store_operation_total"
KEYS = "mooncake_store_operation_keys_total"
BAD_KEYS = "mooncake_store_operation_failed_keys_total"
BYTES = "mooncake_store_operation_bytes_total"
CODES = "mooncake_store_key_errors_total"
OP = 'operation="$operation"'
HIST = "mooncake_store_operation_time_seconds"
ACTIONS = ("query", "load", "save")
MB = "suffix:MiB/s"


def summary(d):
    d.row(1, "01   Store 总览   /   调用数按所选时间段累计，积压和带宽取区间末端")
    for i, (title, status) in enumerate(
        (("RPC 总数", ""), ("成功", "ok"), ("部分失败", "partial_failure"), ("全失败及超时", "error|timeout"))
    ):
        expr = rate(RPC, STORE, f'status=~"{status}"' if status else "", count=True, window="$__range")
        d.stat(2 + i, title, expr, unit="none", decimals=0, desc=RANGE_COUNT_HELP)
    d.stat(6, "未完成逻辑操作", aggregate(selector("mooncake_store_inflight", STORE)))
    d.stat(7, "有效载荷 · $window", [("{{operation}}", rate(BYTES, STORE, by="operation") + " / 1048576")], MB)


def terminal(action, outcome="", *, count=False, window="$window"):
    if action == "query":
        name, extra = "mooncake_store_queries_total", ""
    else:
        name, extra = "mooncake_store_transfers_total", f'direction="{action}"'
    if outcome:
        extra = ",".join(x for x in (extra, f'outcome="{outcome}"') if x)
    return rate(name, STORE, extra, count=count, window=window)


def logical(d):
    d.row(8, "02   逻辑操作   /   每个查询、加载或保存操作计一次")
    d.panel(9, "提交量", [("{{action}}", rate("mooncake_store_submitted_total", STORE, by="action"))], "ops")
    d.panel(10, "完成量 · 全部终态", [(a.title(), terminal(a)) for a in ACTIONS], "ops")
    for i, (name, label) in enumerate(
        (("success", "成功"), ("error", "失败"), ("timeout", "超时"), ("cancel", "取消"))
    ):
        d.panel(
            11 + i,
            label + "数 / $window",
            [(a.title(), terminal(a, name, count=True)) for a in ACTIONS],
            desc="四种终态互斥。Query 以客户端完成为准，正常未命中也属于成功。后台查询异常请对照 lookup_exists。",
        )
    for i, p in enumerate((0, 50, 90, 95, 99)):
        curves = []
        for action in ACTIONS:
            hist = "mooncake_store_query_seconds" if action == "query" else "mooncake_store_transfer_seconds"
            extra = "" if action == "query" else f'direction="{action}"'
            expr = quantile(hist, STORE, p, extra) if p else mean(hist, STORE, extra)
            curves.append((action.title(), expr))
        d.panel(
            15 + i,
            "逻辑耗时 · " + (f"P{p}" if p else "Avg"),
            curves,
            "s",
            desc="Query 从提交到客户端完成。Load / Save 等到跨 rank 终态，取消和超时也记录实际等待。",
        )
    d.panel(20, "未完成操作", [("{{action}}", aggregate(selector("mooncake_store_inflight", STORE), "action"))])
    d.panel(
        21,
        "区间完成量 · 包含失败、取消和超时",
        [(a.title(), terminal(a, count=True, window="$__range")) for a in ACTIONS],
        unit="none",
        desc=RANGE_COUNT_HELP,
        kind="stat",
        h=5,
        decimals=0,
    )
    d.panel(
        22,
        "区间成功量",
        [(a.title(), terminal(a, "success", count=True, window="$__range")) for a in ACTIONS],
        unit="none",
        desc=RANGE_COUNT_HELP,
        kind="stat",
        h=5,
        decimals=0,
    )


def physical(d):
    d.row(23, "03   实际调用   /   查找、读取、保存查重与写入")
    by_op = "{{operation}}"
    qps = rate(RPC, STORE, by="operation")
    keys = rate(KEYS, STORE, by="operation")
    d.panel(24, "RPC 完成速率", [(by_op, qps)], "ops")
    d.panel(
        25,
        "有效读写带宽 · Get 读 / Put 写",
        [(by_op, rate(BYTES, STORE, by="operation") + " / 1048576")],
        MB,
        desc="只统计完整读出或确认写入的载荷。排除短读、失败对象和 exists 操作。网卡流量另计。",
    )
    d.panel(26, "提交的 key", [(by_op, keys)], "suffix:keys/s")
    d.panel(27, "平均批量", [(by_op, ratio(keys, qps))], "suffix:keys/批")
    d.panel(28, "RPC 耗时 · P95", [(by_op, quantile(HIST, STORE, 95, by="operation"))], "s")
    d.panel(29, "异常调用占比", [(by_op, ratio(rate(RPC, STORE, 'status!="ok"', "operation"), qps))], "percentunit")
    d.panel(
        30,
        "实际失败 key / 提交 key",
        [(by_op, ratio(rate(BAD_KEYS, STORE, by="operation"), keys))],
        "percentunit",
        desc="仅含明确可归因的失败 key。整批抛异常不虚构逐 key 结果。",
    )
    d.panel(
        31,
        "查询命中与保存查重 · key 口径",
        [(by_op, ratio(rate("mooncake_store_existing_keys_total", STORE, by="operation"), keys))],
        "percentunit",
    )

    successful = rate("mooncake_store_operation_successful_keys_total", STORE, by="operation")
    d.panel(
        50,
        "成功处理的 key",
        [(by_op, successful)],
        "suffix:keys/s",
        desc="查找未命中属于正常回复。整批失败或回复长度不符时不推算成功数。",
    )
    d.panel(
        51,
        "部分失败调用占比",
        [(by_op, ratio(rate(RPC, STORE, 'status="partial_failure"', by="operation"), qps))],
        "percentunit",
    )


def operation(d):
    d.row(32, "04   单操作诊断   /   $operation")
    d.latency(33, "$operation · RPC 分位数", HIST, STORE, OP)
    d.heatmap(34, "$operation · 时间 × 耗时分布", HIST, STORE, OP)
    d.panel(35, "$operation · 成功数 / $window", [("成功", rate(RPC, STORE, OP + ',status="ok"', count=True))])
    d.panel(
        36,
        "$operation · 异常数 / $window",
        [("{{status}}", rate(RPC, STORE, OP + ',status!="ok"', "status", count=True))],
    )
    codes = rate(CODES, STORE, OP, "code", count=True)
    total = rate(CODES, STORE, OP, "code", count=True, window="$__range")
    error_help = (
        "仅统计有明确结果的失败 key。-704 对象不存在，-800 传输失败，-901 RPC 超时。"
        "short_read 为短读，other_negative 为未识别负码。0 在 exists 中表示正常未命中。"
    )
    # Filter inactive codes over the whole selection while preserving zeroes between spikes.
    active = rate(CODES, STORE, OP, "code", count=True, window="$__range", at_end=True)
    d.panel(
        37,
        "$operation · 失败 key 错误码 / $window",
        [("{{code}}", f"{codes} and on(code) ({active} > 0)")],
        desc=error_help,
    )
    d.panel(
        38,
        "$operation · 区间错误码分布",
        [("{{code}}", f"sort_desc({total} > 0)")],
        kind="bargauge",
        unit="none",
        desc=error_help + RANGE_COUNT_HELP,
        decimals=0,
    )
    d.panel(
        39,
        "$operation · 异常批次主因 / $window",
        [("{{reason}}", rate("mooncake_store_call_errors_total", STORE, OP, "reason", count=True))],
        desc="一次调用只记一个原因。整批超时、SDK 异常、非法回复和混合错误分列。",
    )
    d.panel(
        40,
        "$operation · 区间错误码占比",
        [("{{code}}", f"({total} > 0) / on() group_left() (sum({total}) > 0)")],
        "percentunit",
        kind="bargauge",
        desc="分母为该操作的可归因失败 key 总数。无失败样本显示 N/A。",
    )


def queues(d):
    d.row(41, "05   等待、回退与保存压力   /   所有操作", True)
    d.panel(
        42,
        "客户端、队列与 GPU ready 等待 P95",
        [
            ("lookup_client", quantile("mooncake_store_query_seconds", STORE, 95)),
            ("{{stage}}", quantile("mooncake_store_wait_seconds", STORE, 95, by="stage")),
        ],
        "s",
        desc="lookup_client 从提交至查询完成，已包含后台调用耗时。队列和 GPU 等待只统计已有等待点。",
    )
    d.panel(
        43,
        "在途查询与 Worker 排队任务",
        [
            ("lookup_client", aggregate(selector("mooncake_store_inflight", STORE, 'action="query"'))),
            ("{{stage}}", aggregate(selector("mooncake_store_pending", STORE), "stage")),
        ],
    )
    d.panel(
        44,
        "加载回退 / $window",
        [("{{reason}}", rate("mooncake_store_fallback_total", STORE, by="reason", count=True))],
    )
    d.panel(
        45,
        "跳过保存 / $window",
        [("{{reason}}", rate("mooncake_store_save_skipped_total", STORE, by="reason", count=True))],
    )
    consumer = selector("mooncake_store_submitted_total", STORE, 'action="load"')
    published = rate("external_prefix_cache_loaded_tokens_total", STORE)
    d.panel(46, "成功发布的加载量", [("加载", f"{published} and on() {consumer}")], "suffix:tok/s")
    d.panel(47, "保存持有的块引用", [("块引用", aggregate(selector("mooncake_store_pinned_block_refs", STORE)))])
    d.panel(
        48,
        "最后一次 Worker 快照距今",
        [
            (
                "最长",
                aggregate("time() - " + selector("transfer_metrics_last_update_timestamp_seconds", STORE), op="max"),
            )
        ],
        "s",
    )
    d.panel(
        49, "Worker 采集失败 / $window", [("失败", rate("transfer_metrics_poll_failures_total", STORE, count=True))]
    )


def distributions(d):
    d.row(52, "06   逻辑耗时分布   /   只读或只写池仅查看已启用的操作", True)
    d.latency(53, "Query · 客户端", "mooncake_store_query_seconds", STORE)
    d.latency(54, "Load · 提交至终态", "mooncake_store_transfer_seconds", STORE, 'direction="load"')
    d.latency(55, "Save · 提交至终态", "mooncake_store_transfer_seconds", STORE, 'direction="save"')
    d.panel(56, "调度器待完成保存", [("操作数", aggregate(selector("mooncake_store_pending_saves", STORE)))])


def build():
    d = Dashboard(
        STORE_UID,
        "LMDeploy / Mooncake Store",
        "按实际能力筛选 Store 角色与操作。操作选择器仅影响第 04 区，其他区域同屏对照所有操作。",
    )
    d.variables.extend(
        [
            query_var(
                "store_role",
                "Store 角色",
                f"label_values({selector('mooncake_store_submitted_total', ALL)},pd_role)",
                sort=2,
            ),
            query_var("operation", "单操作诊断", f"label_values({selector(RPC, STORE)},operation)"),
        ]
    )
    d.links.append(link("返回服务总览", MAIN_UID))
    for section in (summary, logical, physical, operation, queues, distributions):
        section(d)
    return d


if __name__ == "__main__":
    build().save("mooncake_store.json")
