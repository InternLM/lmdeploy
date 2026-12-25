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

RPC = 'mooncake_store_operation_total'
KEYS = 'mooncake_store_operation_keys_total'
BAD_KEYS = 'mooncake_store_operation_failed_keys_total'
BYTES = 'mooncake_store_operation_bytes_total'
CODES = 'mooncake_store_key_errors_total'
OP = 'operation="$operation"'
HIST = 'mooncake_store_operation_time_seconds'
ACTIONS = ('query', 'load', 'save')
MB = 'suffix:MiB/s'


def summary(d):
    """Show RPC totals for the selected range alongside current activity."""
    d.row(1, '01   Store Overview   /   RPC Counts over the Selected Range and Current Activity')
    for i, (title, status, description) in enumerate(
        (
            ('Total RPCs', '', 'All completed Store RPCs, including timeouts and failures.'),
            ('Successful', 'ok', 'RPCs that completed successfully, including normal lookup misses.'),
            ('Partial', 'partial_failure', 'RPC batches where only some keys failed.'),
            ('Failed RPCs', 'error|timeout', 'RPC errors and timeouts. Partial failures are counted separately.'),
        )
    ):
        expr = rate(RPC, STORE, f'status=~"{status}"' if status else '', count=True, window='$__range')
        d.stat(2 + i, title, expr, unit='none', decimals=0, desc=description + ' ' + RANGE_COUNT_HELP)
    d.stat(
        6,
        'In Flight',
        aggregate(selector('mooncake_store_inflight', STORE)),
        desc='Logical queries, loads and saves still in progress at the end of the selected range.',
    )
    d.stat(
        7,
        'Bandwidth',
        [('{{operation}}', rate(BYTES, STORE, by='operation') + ' / 1048576')],
        MB,
        desc='Successful payload bytes per second by operation over the last rolling window.',
    )


def terminal(action, outcome='', *, count=False, window='$window'):
    """Select completed logical queries or transfers by outcome."""
    if action == 'query':
        name, extra = 'mooncake_store_queries_total', ''
    else:
        name, extra = 'mooncake_store_transfers_total', f'direction="{action}"'
    if outcome:
        extra = ','.join(x for x in (extra, f'outcome="{outcome}"') if x)
    return rate(name, STORE, extra, count=count, window=window)


def logical(d):
    """Count each scheduler operation once across tensor parallel ranks."""
    d.row(8, '02   Logical Operations   /   Queries, Loads and Saves')
    d.panel(
        9,
        'Operation Submission Rate',
        [('{{action}}', rate('mooncake_store_submitted_total', STORE, by='action'))],
        'ops',
        desc='Operations submitted per second. Each query, load or save counts once across ranks.',
    )
    d.panel(
        10,
        'Operation Completion Rate',
        [(a.title(), terminal(a)) for a in ACTIONS],
        'ops',
        desc='Logical operations reaching any terminal state per second, including errors, timeouts and cancellations.',
    )
    for i, (name, label) in enumerate(
        (
            ('success', 'Successful Operations'),
            ('error', 'Failed Operations'),
            ('timeout', 'Timeouts'),
            ('cancel', 'Cancellations'),
        )
    ):
        d.panel(
            11 + i,
            label + ' / $window',
            [(a.title(), terminal(a, name, count=True)) for a in ACTIONS],
            desc="Each operation has one outcome. A cache miss is a successful query from the client's perspective. "
            'Check lookup_exists and lookup_probe for backend failures.',
        )
    for i, p in enumerate((0, 50, 90, 95, 99)):
        curves = []
        for action in ACTIONS:
            hist = 'mooncake_store_query_seconds' if action == 'query' else 'mooncake_store_transfer_seconds'
            extra = '' if action == 'query' else f'direction="{action}"'
            expr = quantile(hist, STORE, p, extra) if p else mean(hist, STORE, extra)
            curves.append((action.title(), expr))
        d.panel(
            15 + i,
            'Operation Latency ' + (f'(P{p})' if p else '(Avg)'),
            curves,
            's',
            desc='Query latency runs from submission to client completion. Load and save latency ends when the '
            'operation finishes across ranks. Timeouts and cancellations include the time spent waiting.',
        )
    d.panel(
        20,
        'In-Flight Operations Over Time',
        [('{{action}}', aggregate(selector('mooncake_store_inflight', STORE), 'action'))],
        desc='Number of logical operations still in progress by action.',
    )
    d.panel(
        21,
        'Completed Operations over the Selected Range',
        [(a.title(), terminal(a, count=True, window='$__range')) for a in ACTIONS],
        unit='none',
        desc='Includes successes, errors, cancellations and timeouts. ' + RANGE_COUNT_HELP,
        kind='stat',
        h=5,
        decimals=0,
    )
    d.panel(
        22,
        'Successful Operations over the Selected Range',
        [(a.title(), terminal(a, 'success', count=True, window='$__range')) for a in ACTIONS],
        unit='none',
        desc=RANGE_COUNT_HELP,
        kind='stat',
        h=5,
        decimals=0,
    )


def physical(d):
    """Compare RPC batches, per-key outcomes and payload rates by operation."""
    d.row(23, '03   Worker RPCs   /   Lookups, Reads, Duplicate Checks and Writes')
    by_op = '{{operation}}'
    qps = rate(RPC, STORE, by='operation')
    keys = rate(KEYS, STORE, by='operation')
    d.panel(
        24,
        'RPC Completion Rate',
        [(by_op, qps)],
        'ops',
        desc='Worker RPCs completed per second by operation. One logical operation can issue multiple RPCs.',
    )
    d.panel(
        25,
        'Read and Write Bandwidth',
        [(by_op, rate(BYTES, STORE, by='operation') + ' / 1048576')],
        MB,
        desc='Payload bytes per second from complete reads and confirmed writes. Excludes short reads, failed '
        'objects, existence checks and network overhead.',
    )
    d.panel(
        26,
        'Key Submission Rate',
        [(by_op, keys)],
        'suffix:keys/s',
        desc='Keys submitted to worker RPCs per second, grouped by operation.',
    )
    d.panel(
        27,
        'Average Batch Size',
        [(by_op, ratio(keys, qps))],
        'suffix:keys/batch',
        desc='Submitted keys divided by completed RPC batches in the rolling window.',
    )
    d.panel(
        28,
        'RPC Latency (P95)',
        [(by_op, quantile(HIST, STORE, 95, by='operation'))],
        's',
        desc='95th percentile of worker RPC duration by operation.',
    )
    d.panel(
        29,
        'RPC Failure Rate',
        [(by_op, ratio(rate(RPC, STORE, 'status!="ok"', 'operation'), qps))],
        'percentunit',
        desc='Share of completed RPCs with a partial failure, error or timeout.',
    )
    d.panel(
        30,
        'Key Failure Rate',
        [(by_op, ratio(rate(BAD_KEYS, STORE, by='operation'), keys))],
        'percentunit',
        desc='Keys with a confirmed failure divided by all submitted keys. Batch exceptions without individual '
        'results contribute no per-key failures.',
    )
    d.panel(
        31,
        'Lookup Hits and Duplicate Keys on Save',
        [(by_op, ratio(rate('mooncake_store_existing_keys_total', STORE, by='operation'), keys))],
        'percentunit',
        desc='Share of submitted keys already present in Store during lookups or duplicate checks before a save.',
    )

    successful = rate('mooncake_store_operation_successful_keys_total', STORE, by='operation')
    d.panel(
        50,
        'Keys Processed Successfully',
        [(by_op, successful)],
        'suffix:keys/s',
        desc='Successful key results per second. Lookup misses are valid replies. Batch exceptions and '
        'replies with the wrong number of results provide no per-key success count.',
    )
    d.panel(
        51,
        'Partial RPC Failure Rate',
        [(by_op, ratio(rate(RPC, STORE, 'status="partial_failure"', by='operation'), qps))],
        'percentunit',
        desc='Share of completed RPC batches with both successful and failed keys.',
    )


def operation(d):
    """Break down latency, RPC failures and key errors for one operation."""
    d.row(32, '04   Operation Details   /   $operation')
    d.latency(
        33,
        '$operation · RPC Latency',
        HIST,
        STORE,
        OP,
        desc='Mean latency and percentiles for the selected Store RPC over time.',
    )
    d.heatmap(34, '$operation · RPC Latency Distribution', HIST, STORE, OP)
    d.panel(
        35,
        '$operation · Successful RPCs / $window',
        [('Successful', rate(RPC, STORE, OP + ',status="ok"', count=True))],
        desc='RPC batches that completed successfully for the selected operation.',
    )
    d.panel(
        36,
        '$operation · RPC Failures / $window',
        [('{{status}}', rate(RPC, STORE, OP + ',status!="ok"', 'status', count=True))],
        desc='RPC batches grouped by failure status, including partial failures and timeouts.',
    )
    codes = rate(CODES, STORE, OP, 'code', count=True)
    total = rate(CODES, STORE, OP, 'code', count=True, window='$__range')
    error_help = (
        'Counts only keys with an explicit failure result. Codes -704, -800 and -901 indicate a missing object, '
        'transfer failure and RPC timeout, respectively. short_read indicates an incomplete read. '
        'other_negative groups unknown negative codes. An existence check returning 0 is a normal miss.'
    )
    # Filter inactive codes over the whole selection while preserving zeroes between spikes.
    active = rate(CODES, STORE, OP, 'code', count=True, window='$__range', at_end=True)
    d.panel(
        37,
        '$operation · Failed Keys by Error Code / $window',
        [('{{code}}', f'{codes} and on(code) ({active} > 0)')],
        desc=error_help,
    )
    d.panel(
        38,
        '$operation · Error Code Counts over the Selected Range',
        [('{{code}}', f'sort_desc({total} > 0)')],
        kind='bargauge',
        unit='none',
        desc=error_help + ' ' + RANGE_COUNT_HELP,
        decimals=0,
    )
    d.panel(
        39,
        '$operation · RPC Failures by Cause / $window',
        [('{{reason}}', rate('mooncake_store_call_errors_total', STORE, OP, 'reason', count=True))],
        desc='Each failed batch has one primary cause. Timeouts, SDK exceptions, invalid replies and mixed '
        'errors appear separately.',
    )
    d.panel(
        40,
        '$operation · Error Code Shares over the Selected Range',
        [('{{code}}', f'({total} > 0) / on() group_left() (sum({total}) > 0)')],
        'percentunit',
        kind='bargauge',
        desc="Each code's share of all keys with an explicit failure result for this operation. "
        'Displays N/A when there are no failed keys.',
    )


def queues(d):
    """Show wait times, load fallbacks, save pressure and snapshot age."""
    d.row(41, '05   Wait Times, Fallbacks and Save Backlog   /   All Operations')
    d.panel(
        42,
        'Client, Queue and GPU Wait Times (P95)',
        [
            ('lookup_client', quantile('mooncake_store_query_seconds', STORE, 95)),
            ('{{stage}}', quantile('mooncake_store_wait_seconds', STORE, 95, by='stage')),
        ],
        's',
        desc='lookup_client measures submission to query completion, including backend calls. Queue and GPU '
        'wait times cover the stages where the worker records a wait.',
    )
    d.panel(
        43,
        'In-Flight Queries and Queued Worker Tasks',
        [
            ('lookup_client', aggregate(selector('mooncake_store_inflight', STORE, 'action="query"'))),
            ('{{stage}}', aggregate(selector('mooncake_store_pending', STORE), 'stage')),
        ],
        desc='Outstanding client lookups and tasks waiting in each worker queue.',
    )
    d.panel(
        44,
        'Load Fallbacks / $window',
        [('{{reason}}', rate('mooncake_store_fallback_total', STORE, by='reason', count=True))],
        desc='Loads that fell back to local processing, grouped by reason.',
    )
    d.panel(
        45,
        'Skipped Saves / $window',
        [('{{reason}}', rate('mooncake_store_save_skipped_total', STORE, by='reason', count=True))],
        desc='Save operations skipped by the scheduler, grouped by reason.',
    )
    consumer = selector('mooncake_store_submitted_total', STORE, 'action="load"')
    published = rate('external_prefix_cache_loaded_tokens_total', STORE)
    d.panel(
        46,
        'Loaded Token Throughput',
        [('Loaded', f'{published} and on() {consumer}')],
        'suffix:tok/s',
        desc='Tokens successfully loaded and published per second in pools that support loads.',
    )
    d.panel(
        47,
        'Block References Pinned for Saves',
        [('Block references', aggregate(selector('mooncake_store_pinned_block_refs', STORE)))],
        desc='KV block references retained while save operations are pending.',
    )
    d.panel(
        48,
        'Oldest Worker Snapshot',
        [
            (
                'Max age',
                aggregate('time() - ' + selector('transfer_metrics_last_update_timestamp_seconds', STORE), op='max'),
            )
        ],
        's',
        desc='Age of the oldest transfer metrics snapshot among selected workers.',
    )
    d.panel(
        49,
        'Worker Metrics Collection Failures / $window',
        [('Failures', rate('transfer_metrics_poll_failures_total', STORE, count=True))],
        desc='Failed attempts to collect transfer metrics from the selected workers.',
    )


def distributions(d):
    """Compare latency distributions across the selected pool's operations."""
    d.row(52, '06   Latency by Operation   /   Available Operations in the Selected Pool')
    d.latency(
        53,
        'Query Latency',
        'mooncake_store_query_seconds',
        STORE,
        desc='Time from submission to client completion, including queries that miss.',
    )
    d.latency(
        54,
        'Load Latency',
        'mooncake_store_transfer_seconds',
        STORE,
        'direction="load"',
        desc='Time from load submission to a terminal outcome across ranks, including publication or rollback.',
    )
    d.latency(
        55,
        'Save Latency',
        'mooncake_store_transfer_seconds',
        STORE,
        'direction="save"',
        desc='Time from save submission to a terminal outcome across ranks. Each save ID contributes one sample.',
    )
    d.panel(
        56,
        'Pending Saves in the Scheduler',
        [('Saves', aggregate(selector('mooncake_store_pending_saves', STORE)))],
        desc='Save operations that the scheduler is still tracking across the selected workers.',
    )


def build():
    """Assemble the Store dashboard with role and operation selectors."""
    d = Dashboard(
        STORE_UID,
        'LMDeploy / Mooncake Store',
        'Choose a Store role and an operation supported by the selected instances. The Operation selector '
        'applies only to section 04. Other sections compare all available operations.',
    )
    d.variables.extend(
        [
            query_var(
                'store_role',
                'Store Role',
                f"label_values({selector('mooncake_store_submitted_total', ALL)},pd_role)",
                sort=2,
            ),
            query_var('operation', 'Operation', f'label_values({selector(RPC, STORE)},operation)'),
        ]
    )
    d.links.append(link('LMDeploy Overview', MAIN_UID))
    for section in (summary, logical, physical, operation, queues, distributions):
        section(d)
    return d


if __name__ == '__main__':
    build().save('mooncake_store.json')
