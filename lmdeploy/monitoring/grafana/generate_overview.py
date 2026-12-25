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

PCT = 'percentunit'
TOK = 'suffix:tok/s'
REQ = 'reqps'
COUNT = 'short'
S = 's'
STORE_LINK = link('Mooncake Store Details', STORE_UID)
TTFT = 'time_to_first_token_seconds'
TPOT = 'request_tpot_seconds'
QUEUE = 'request_queue_time_seconds'
E2E = 'e2e_request_latency_seconds'
GEN = 'generation_tokens_total'
PROMPT = 'prompt_tokens_total'
TPOT_WEIGHTED = ratio(rate('request_tpot_decode_seconds_total', OUTPUT), rate('request_tpot_tokens_total', OUTPUT))
MATCHED = ratio(rate('mooncake_store_matched_tokens_total', INPUT), rate('mooncake_store_query_tokens_total', INPUT))
MTP_ACCEPT = rate('spec_decode_num_accepted_tokens_total', OUTPUT)
MTP_DRAFT = rate('spec_decode_num_draft_tokens_total', OUTPUT)
MTP_ROUNDS = rate('spec_decode_num_drafts_total', OUTPUT)
ACCEPT_RATE = ratio(MTP_ACCEPT, MTP_DRAFT)
COMPLETE = rate('requests_finished_total', OUTPUT, 'outcome="success"')
FINISHED = rate('requests_finished_total', OUTPUT)
UP = 'up{' + SCOPE + ',pd_role=~"' + ALL + '"}'
STAMP = selector('scheduler_last_update_timestamp_seconds')
GAP = f'time() - {STAMP}'
SOURCE = 'prompt_tokens_by_source_total'
LOCAL = rate(SOURCE, INPUT, 'source="local"')
EXTERNAL = rate(SOURCE, INPUT, 'source="store"')
TOTAL = rate(SOURCE, INPUT)
# Engines without a prefill summary can still report total reuse on completed requests.
FALLBACK_HIT = ratio(rate('request_cached_tokens_sum', INPUT), rate('request_prompt_tokens_sum', INPUT))
HIT = f"({ratio(LOCAL + ' + ' + EXTERNAL, TOTAL)}) or ({FALLBACK_HIT})"
PER_POOL = '{{pd_role}}'


def grouped(name, op='sum', role=ALL):
    """Aggregate the selected instances into one series per worker role."""
    return aggregate(selector(name, role), 'pd_role', op)


def kv(role=ALL, by='pd_role'):
    """Compute KV usage weighted by the capacity of healthy workers."""
    # Same healthy population and same instant for both sides. Fall back to
    # allocated only when active block tracking is explicitly disabled.
    active = selector('kv_cache_blocks', role, 'kind="active"')
    allocated = selector('kv_cache_blocks', role, 'kind="allocated"')
    capacity = selector('kv_cache_blocks', role, 'kind="capacity"')
    used = healthy(f'{active} or ignoring(kind) {allocated}', role)
    size = healthy(capacity, role)
    return ratio(aggregate(used, by), aggregate(size, by))


def rank_panels(d, ids, title, metric, unit, desc, detail):
    """Link the top and bottom five workers to their individual trends."""
    url = dashboard_url(MAIN_UID, keep_instance=False)
    url += '&var-pool=${pool}&var-instance=${__field.labels.instance:percentencode}'
    data_links = [dict(title='View Instance Trends', url=url + f'&viewPanel={detail}', targetBlank=True)]
    for pid, op, label in zip(ids, ['topk', 'bottomk'], ['Top', 'Bottom'], strict=True):
        d.panel(
            pid,
            f'$pool · {label} 5 by {title}',
            [(INSTANCE, f'{op}(5, {healthy(metric, POOL)})')],
            unit,
            kind='bargauge',
            h=7,
            data_links=data_links,
            desc=desc + ' Rankings use the end of the selected range. '
            'Only reachable instances with scheduler snapshots less than 45 seconds old qualify.',
        )


def overview(d):
    """Summarize worker health, throughput, tail latency and cache usage."""
    d.row(1, '01   Service Overview   /   Worker Metrics')
    d.stat(
        100,
        'Scrape Stats',
        [('Up', f'sum({UP})'), ('Total', f'count({UP})')],
        desc='Up counts targets that responded to the latest Prometheus scrape. An API can still respond after '
        'its inference engine exits. Check successful requests and aborts as well.',
    )
    d.stat(
        101,
        'Stale Workers',
        f'sum(({GAP}) >= bool 45)',
        desc='Workers whose scheduler snapshot is at least 45 seconds old. Check scrape targets for outages.',
    )
    d.stat(
        2,
        'Success RPS',
        COMPLETE,
        REQ,
        desc='Successful requests per second on Decode or Hybrid. Check the router for retries and Prefill failures.',
    )
    d.stat(
        102,
        'Error / Abort',
        [
            ('Error', ratio(rate('requests_finished_total', OUTPUT, 'outcome="error"'), FINISHED)),
            ('Abort', ratio(rate('requests_finished_total', OUTPUT, 'outcome="abort"'), FINISHED)),
        ],
        PCT,
        decimals=2,
        desc='Errors and aborts as separate shares of all terminal outcomes on Decode or Hybrid workers. '
        'An engine exit can cause aborts. See the outcome breakdown by pool for cancellations.',
    )
    d.stat(
        7,
        'TTFT (P99)',
        quantile(TTFT, INPUT, 99),
        S,
        desc='99th percentile of worker time to first token on Prefill or Hybrid workers.',
    )
    d.stat(
        103,
        'TPOT (P99)',
        quantile(TPOT, OUTPUT, 99),
        S,
        desc='99th percentile of time per output token across completed requests on Decode or Hybrid workers.',
    )
    d.stat(
        104,
        'Input TPS',
        rate(PROMPT, INPUT),
        TOK,
        desc='Prompt tokens processed per second, including cached tokens.',
    )
    d.stat(
        3,
        'Output TPS',
        rate(GEN, OUTPUT),
        TOK,
        desc='Tokens generated per second, including work on requests that are later canceled.',
    )
    d.stat(
        105,
        'Waiting',
        [(PER_POOL, grouped('num_requests_waiting'))],
        desc='Requests waiting for scheduling in each pool. Decode includes requests waiting for KV transfer.',
    )
    d.stat(
        4,
        'Max KV Use',
        aggregate(healthy(selector('gpu_cache_usage_perc'), ALL), op='max'),
        PCT,
        desc='Highest current KV cache utilization among reachable workers with fresh scheduler snapshots.',
    )
    d.stat(
        5,
        'Prefix Hit %',
        HIT,
        PCT,
        desc='Share of input tokens reused locally or from Store. Without source data, this uses the cached '
        'share of prompt tokens in completed requests.',
    )
    d.stat(
        6,
        'MTP Accept',
        ACCEPT_RATE,
        PCT,
        desc='Fraction of draft tokens accepted during multi-token prediction (MTP).',
    )


def timing(d):
    """Plot latency by stage using the workers that measure each interval."""
    d.row(32, '02   Request Latency   /   Input on Prefill or Hybrid, Output on Decode or Hybrid')
    d.latency(
        33,
        'Time to First Token (TTFT) Over Time',
        TTFT,
        INPUT,
        desc='Time from dispatch after API handle acquisition to the first nonempty worker response. '
        'Excludes client network time, routing and earlier queueing.',
    )
    d.latency(
        61,
        'Time per Output Token (TPOT) by Request',
        TPOT,
        OUTPUT,
        desc='For each completed request, divide the time between the first and last generated tokens by the '
        'output length minus one. Requires at least two tokens and valid timestamps.',
    )
    d.latency(
        30,
        'Request Queue Time',
        QUEUE,
        INPUT,
        desc='Time from the first engine enqueue to the first local scheduling decision. '
        'See the scheduling section for the separate PD receive queue.',
    )
    d.latency(
        34,
        'Worker E2E Latency Over Time',
        E2E,
        OUTPUT,
        desc='End-to-end time on the Decode or Hybrid worker after handle acquisition. '
        'Excludes routing and any work on a separate Prefill worker.',
    )
    d.latency(
        106,
        'API Handle Wait Time',
        'api_handle_wait_seconds',
        INPUT,
        desc='Time spent acquiring an ordinary API request handle. Includes successful acquisitions only.',
    )
    d.latency(
        37,
        'Prefill Latency',
        'request_prefill_time_seconds',
        INPUT,
        desc='Time from first local scheduling to the first generated token on Prefill or Hybrid workers.',
    )
    d.row(107, 'Latency by Stage and Time Range')
    d.panel(
        62,
        'Average TPOT',
        [('Request-weighted', mean(TPOT, OUTPUT)), ('Token-weighted', TPOT_WEIGHTED)],
        S,
        desc='The request average gives each eligible request equal weight. The token average divides total '
        'decode time by the number of output tokens after the first token of each request.',
    )
    d.latency(
        38,
        'Decode Latency',
        'request_decode_time_seconds',
        OUTPUT,
        desc='Time from the first generated token to request completion on the output worker.',
    )
    d.latency(
        39,
        'Inference Latency on Input Workers',
        'request_inference_time_seconds',
        INPUT,
        desc='Time from first local scheduling to request completion on Prefill or Hybrid workers.',
    )
    d.latency(
        108,
        'Decode Handoff to First Output (PD)',
        TTFT,
        'decode',
        desc='Time from dispatch on the Decode worker to its first output in a split deployment.',
    )
    d.panel(
        109,
        'Average Latency over the Selected Range',
        [
            (title, mean(name, role, window='$__range'))
            for title, name, role in [('TTFT', TTFT, INPUT), ('TPOT', TPOT, OUTPUT), ('E2E', E2E, OUTPUT)]
        ],
        S,
        kind='stat',
        h=5,
        desc='Mean worker latency across the entire selected range. TTFT uses input workers. '
        'Request TPOT and worker E2E use output workers.',
    )
    d.panel(
        110,
        'Latency Samples over the Selected Range',
        [
            (title, rate(name + '_count', role, count=True, window='$__range'))
            for title, name, role in [('TTFT', TTFT, INPUT), ('TPOT', TPOT, OUTPUT), ('E2E', E2E, OUTPUT)]
        ],
        kind='stat',
        h=5,
        unit='none',
        desc=RANGE_COUNT_HELP,
        decimals=0,
    )


def cache(d):
    """Separate input prefix reuse from Decode hits and rank KV usage."""
    d.row(8, '03   KV Cache   /   Usage, Hit Rates and Instance Rankings')
    hit_lines = [('Overall', HIT), ('Local', ratio(LOCAL, TOTAL)), ('Store (conditional)', MATCHED)]
    hit_help = (
        'Overall and local rates use all input tokens with a known source. The Store rate divides matched tokens '
        'by tokens queried after local reuse, excluding PD imports. For 1,000 input tokens with 600 local hits '
        'and 200 more tokens matched and loaded from Store, the rates are 80% overall, 60% local and 50% for Store. '
        'A failed load still counts as a match. The Store rate is blank without queries. If source data is missing, '
        'the overall rate uses the cached share of completed prompts.'
    )
    peak = aggregate(healthy(selector('gpu_cache_usage_perc'), ALL), 'pd_role', 'max')
    usage = [('{{pd_role}} · Pool', kv()), ('{{pd_role}} · Max', peak)]
    usage_help = (
        'Pool usage is weighted by block capacity. Max is the highest individual utilization at each point in time. '
        'If active block tracking is disabled, usage counts allocated blocks. Use consistent block sizes and '
        'accounting modes within a pool.'
    )
    d.panel(9, 'Current KV Cache Usage', usage, PCT, kind='bargauge', h=6, desc=usage_help)
    d.panel(
        12, 'Current Prefix Cache Hit Rates · Prefill and Hybrid', hit_lines, PCT, kind='bargauge', h=6, desc=hit_help
    )
    d.panel(10, 'KV Cache Usage by Pool Over Time', usage, PCT, w=24, desc=usage_help)
    d.panel(56, 'Prefix Cache Hit Rates · Prefill and Hybrid', hit_lines, PCT, desc=hit_help)
    received = rate('pd_receive_tokens_total', 'decode')
    d.panel(
        170,
        'Prefix Cache Hit Rate · Decode',
        [
            ('Local hits', ratio(rate('pd_receive_tokens_total', 'decode', 'source="local"'), received)),
            ('From Prefill', ratio(rate('pd_receive_tokens_total', 'decode', 'source="remote"'), received)),
            (
                'Receive success (requests)',
                ratio(rate('pd_receives_total', 'decode', 'outcome="success"'), rate('pd_receives_total', 'decode')),
            ),
        ],
        PCT,
        desc='Split deployments only. Among successfully received prefix tokens, the shares already cached on '
        'Decode and fetched from Prefill add up to 100%. Receive success is the share of receive requests '
        'that succeeded across all terminal outcomes. The panel is blank without receive samples.',
    )
    rank_panels(
        d,
        [11, 111],
        'KV Cache Usage',
        selector('gpu_cache_usage_perc', POOL),
        PCT,
        'The two lists can overlap when fewer than ten instances qualify.',
        168,
    )


def throughput(d):
    """Compare token rates, request outcomes and concurrency across pools."""
    d.row(41, '04   Throughput and Load   /   Request Rates, Concurrency and Queues')
    d.panel(
        42,
        'Input Token Throughput',
        [('Prompt tokens', rate(PROMPT, INPUT)), ('Computed tokens', rate('prefill_computed_tokens_total', INPUT))],
        TOK,
        desc='Prompt tokens include cache hits. Computed tokens count actual prefill work, including recomputation.',
    )
    d.panel(
        112,
        'Output Token Throughput',
        [('Generated tokens', rate(GEN, OUTPUT))],
        TOK,
        desc='Tokens generated per second on Decode or Hybrid workers.',
    )
    d.panel(
        43,
        'Request Rates on Output Workers',
        [
            ('Started', rate('requests_started_total', OUTPUT)),
            ('Successful', COMPLETE),
            ('All outcomes', FINISHED),
        ],
        REQ,
        desc='Starts and completions per second. Outcomes include successes, errors, aborts and cancellations.',
    )
    d.panel(
        113,
        'Errors, Aborts and Cancellations by Pool / $window',
        [
            (
                '{{pd_role}} · {{outcome}}',
                rate('requests_finished_total', ALL, 'outcome!="success"', 'pd_role, outcome', count=True),
            )
        ],
        desc='Counts each outcome by worker role. The same request can appear in both Prefill and Decode.',
    )
    d.panel(
        29,
        'Running Requests',
        [(PER_POOL, grouped('num_requests_running'))],
        desc='Requests currently running on the selected workers in each pool.',
    )
    d.panel(
        114,
        'Waiting Requests',
        [(PER_POOL, grouped('num_requests_waiting'))],
        desc='Decode includes requests queued for KV transfer, receiving KV or ready to resume.',
    )
    candidates = [
        f'avg_over_time({selector(name, POOL)}[5m])' for name in ('num_requests_waiting', 'num_requests_running')
    ]
    candidates.append('rate(' + selector('requests_finished_total', POOL, 'outcome="success"') + '[5m])')
    metric = ' or '.join(f'({expr} and on() (vector($load) == {i}))' for i, expr in enumerate(candidates))
    rank_panels(
        d,
        [115, 116],
        '${load:text}',
        metric,
        COUNT,
        'Rank by average request count or successful requests per second over the last five minutes.',
        169,
    )


def scheduling(d):
    """Show queue age, preemptions, recomputation and KV receive delays."""
    d.row(27, '05   Scheduling   /   Queueing and Resource Pressure')
    for pid, title, name, desc in (
        (28, 'Dispatched API Requests', 'num_api_requests_routed', 'Active API requests already sent to the engine.'),
        (
            117,
            'API Requests Awaiting Dispatch',
            'num_api_requests_waiting',
            'Active API requests awaiting dispatch to the engine.',
        ),
        (
            118,
            'Requests Waiting for API Handles',
            'api_handle_waiters',
            'Pending acquisitions of ordinary API request handles.',
        ),
    ):
        d.panel(pid, title, [(PER_POOL, grouped(name))], desc=desc)
    d.panel(
        119,
        'Oldest Waiting Request by Stage',
        [('{{pd_role}} · {{stage}}', aggregate(selector('oldest_waiting_seconds'), 'pd_role,stage', 'max'))],
        S,
        desc='Longest current wait across instances in each pool and stage.',
    )
    d.panel(
        120,
        'Preemptions and Block Evictions',
        [
            ('{{pd_role}} · Preemptions', rate('preemptions_total', by='pd_role')),
            ('{{pd_role}} · Evicted blocks', rate('evicted_blocks_total', by='pd_role')),
        ],
        'ops',
        desc='Request preemptions and KV cache blocks evicted per second in each pool.',
    )
    d.panel(
        121,
        'Prefill Computation and Recomputation',
        [
            ('Computed', rate('prefill_computed_tokens_total', INPUT)),
            ('Recomputed', rate('prefill_recomputed_tokens_total', INPUT)),
        ],
        TOK,
        desc='Total prefill tokens computed per second and the subset computed again.',
    )
    d.panel(
        15,
        'Input Tokens by Cache Source',
        [('Local', LOCAL), ('Store', EXTERNAL), ('Uncached', rate(SOURCE, INPUT, 'source="uncached"'))],
        TOK,
        desc='Input tokens per second grouped by actual reuse on completed requests with a known cache source.',
    )
    d.panel(
        60,
        'Local Cache Hit Rate and Attribution Coverage',
        [
            (
                'Local hit rate',
                ratio(rate('prefix_cache_hits_total', INPUT), rate('prefix_cache_queries_total', INPUT)),
            ),
            ('Attribution coverage', ratio(TOTAL, rate('request_prompt_tokens_sum', INPUT))),
        ],
        PCT,
        desc='Local hit rate uses tokens checked in the local cache. Coverage is the share of completed prompt '
        'tokens attributed to local cache, Store or uncached input.',
    )
    d.latency(
        122,
        'KV Receive Queue Time (PD)',
        'pd_receive_stage_seconds',
        'decode',
        'stage="queue"',
        desc='Time a Decode request waits for admission to receive KV blocks.',
    )
    d.latency(
        123,
        'KV Ready to First Scheduling (PD)',
        'pd_receive_stage_seconds',
        'decode',
        'stage="ready_wait"',
        desc='Time from KV readiness to the first scheduling decision on Decode.',
    )


def store_summary(d):
    """Link Store hit rates, bandwidth and failures to the detail dashboard."""
    d.row(124, '06   Mooncake Store   /   Hit Rate, Payload Bandwidth and Errors')
    d.panel(
        58,
        'Store Hit Rate After Local Reuse',
        [('Matched / queried', MATCHED)],
        PCT,
        links=[STORE_LINK],
        desc='Matched tokens divided by tokens queried in Store after local reuse on Prefill or Hybrid workers.',
    )
    d.panel(
        125,
        'Load Fallbacks / $window',
        [('{{reason}}', rate('mooncake_store_fallback_total', INPUT, by='reason', count=True))],
        links=[STORE_LINK],
        desc='Store loads that fell back to local processing, grouped by reason.',
    )
    operation_url = dashboard_url(STORE_UID) + (
        '&var-store_role=${__field.labels.pd_role}&var-operation=${__field.labels.operation}'
    )
    operation_links = [
        dict(title='View Errors and Latency for This Pool and Operation', url=operation_url, targetBlank=True)
    ]
    bandwidth = rate('mooncake_store_operation_bytes_total', by='pd_role,operation')
    d.panel(
        126,
        'Read and Write Bandwidth',
        [('{{pd_role}} · {{operation}}', bandwidth + ' / 1048576')],
        'suffix:MiB/s',
        links=[STORE_LINK],
        data_links=operation_links,
        desc='Payload bytes successfully read or written per second by worker role and Store operation.',
    )
    d.panel(
        127,
        'Failed and Partially Failed RPCs / $window',
        [
            (
                '{{pd_role}} · {{operation}}',
                rate('mooncake_store_operation_total', extra='status!="ok"', by='pd_role,operation', count=True),
            )
        ],
        links=[STORE_LINK],
        data_links=operation_links,
        desc='RPCs with a partial failure, error or timeout. Each batch counts once.',
    )
    d.panel(
        128,
        'Store RPC Latency (P95)',
        [
            (
                '{{pd_role}} · {{operation}}',
                quantile('mooncake_store_operation_time_seconds', ALL, 95, by='pd_role,operation'),
            )
        ],
        S,
        links=[STORE_LINK],
        data_links=operation_links,
        desc='95th percentile of worker RPC duration by pool and Store operation.',
    )
    d.panel(
        129,
        'Pending Saves',
        [(PER_POOL, grouped('mooncake_store_pending_saves'))],
        links=[STORE_LINK],
        desc='Save operations that the scheduler is still tracking in each pool.',
    )


def handoff(d):
    """Track KV exports on Prefill and receive progress on Decode."""
    d.row(130, '07   Mooncake KV Transfer   /   Disaggregated Prefill and Decode Only')

    def gauges(pid, title, role, names, desc, unit=COUNT, op='sum'):
        d.panel(pid, title, [(label, aggregate(selector(name, role), op=op)) for label, name in names], unit, desc=desc)

    gauges(
        131,
        'Prefill · Outstanding KV Exports',
        'prefill',
        [('Outstanding', 'pd_exports'), ('Claimed', 'pd_grants')],
        'KV exports still held by Prefill and the subset claimed by Decode.',
    )
    gauges(
        132,
        'Decode · Requests by Receive Stage',
        'decode',
        [
            ('Queued', 'num_pd_requests_queued'),
            ('Receiving', 'num_pd_requests_receiving'),
            ('Ready', 'num_pd_requests_ready'),
        ],
        'Requests waiting for admission, receiving KV blocks or ready to resume. All three count as waiting requests.',
    )
    d.latency(
        133,
        'Prefill · Time to First Claim',
        'pd_export_claim_seconds',
        'prefill',
        desc='Time from publication of a KV export until a Decode worker first claims it.',
    )
    d.latency(
        134,
        'Decode · Time to KV Readiness',
        'pd_receive_stage_seconds',
        'decode',
        'stage="receive"',
        desc='Time from receive admission until the imported KV blocks are ready for scheduling.',
    )
    d.latency(
        135,
        'Prefill · KV Export Hold Time',
        'pd_export_hold_seconds',
        'prefill',
        desc='Time from export publication until Prefill releases the held KV blocks.',
    )
    d.latency(
        136,
        'Decode · Cross-Rank Transfer Latency',
        'mooncake_pd_transfer_seconds',
        'decode',
        desc='Elapsed time for completed transfers with at least one data segment.',
    )
    d.panel(
        137,
        'Prefill · KV Exports and Releases',
        [
            ('Published', rate('pd_exports_published_total', 'prefill')),
            ('Released · {{reason}}', rate('pd_exports_released_total', 'prefill', by='reason')),
        ],
        'ops',
        desc='KV exports published and released per second. Releases are grouped by reason.',
    )
    d.panel(
        138,
        'Decode · Receive Outcomes / $window',
        [('{{outcome}}', rate('pd_receives_total', 'decode', by='outcome', count=True))],
        desc='Receive requests that reached a terminal state, grouped by outcome.',
    )
    d.panel(
        139,
        'Decode · Prefix Tokens by Source',
        [('{{source}}', rate('pd_receive_tokens_total', 'decode', by='source'))],
        TOK,
        desc='Prefix tokens per second served from the local cache or transferred from Prefill on successful receives.',
    )
    d.panel(
        140,
        'Decode · Transfer Bandwidth',
        [('Payload', rate('mooncake_pd_transfer_bytes_sum', 'decode') + ' / 1048576')],
        'suffix:MiB/s',
        desc='Payload bytes per second from successful KV transfers.',
    )
    d.panel(
        141,
        'Decode · Receive Failures / $window',
        [('{{reason}}', rate('pd_failures_total', 'decode', by='reason', count=True))],
        desc='KV handoff failures grouped by the reason reported by Decode.',
    )
    d.panel(
        142,
        'Decode · Native Transfer Outcomes / $window',
        [('{{status}}', rate('mooncake_pd_transfers_total', 'decode', by='status', count=True))],
        desc='Transfer results reported by the native Mooncake backend, grouped by status.',
    )
    gauges(
        143,
        'Decode · Oldest Pending Receive by Stage',
        'decode',
        [
            ('Queued', 'pd_oldest_queued_seconds'),
            ('Receiving', 'pd_oldest_receiving_seconds'),
            ('Quarantined', 'pd_oldest_quarantine_seconds'),
        ],
        'Longest time a pending request has spent in each receive stage across the selected Decode workers.',
        S,
        'max',
    )
    gauges(
        144,
        'Prefill · Oldest Outstanding Export',
        'prefill',
        [('Age', 'pd_oldest_export_seconds')],
        'Age of the oldest unreleased KV export across the selected Prefill workers.',
        S,
        'max',
    )
    gauges(
        145,
        'Decode · Quarantined Requests and Pending Tickets',
        'decode',
        [('Quarantined requests', 'pd_quarantined'), ('Pending tickets', 'mooncake_pd_pending_tickets')],
        'Requests held in quarantine and transfer tickets still awaiting completion.',
    )
    d.panel(
        146,
        'Prefill · Forced Releases / $window',
        [('Forced releases', rate('pd_forced_releases_total', 'prefill', count=True))],
        desc='Claimed exports that Prefill forcibly released after the receiver lease expired.',
    )
    d.panel(
        147,
        'PD Control Message Rate',
        [
            (
                '{{pd_role}} · {{action}} · {{result}}',
                rate('pd_control_total', 'prefill|decode', by='pd_role,action,result'),
            )
        ],
        'ops',
        desc='Control messages per second by worker role, action and result.',
    )
    d.panel(
        148,
        'Decode · Control Latency (P95)',
        [('{{action}}', quantile('pd_control_seconds', 'decode', 95, by='action'))],
        S,
        desc='95th percentile of control message latency by action.',
    )
    d.latency(
        149,
        'Decode · Segments per Transfer',
        'mooncake_pd_transfer_segments',
        'decode',
        unit=COUNT,
        desc='Number of data segments per successful, nonempty KV transfer.',
    )
    d.latency(
        150,
        'Decode · Transfer Planning Time',
        'mooncake_pd_plan_seconds',
        'decode',
        desc='Time taken by the slowest rank to plan each successful, nonempty transfer.',
    )
    gauges(
        158,
        'Prefill · Pinned Block References',
        'prefill',
        [('References', 'pd_pinned_block_refs')],
        'KV block references that Prefill must retain for outstanding exports.',
    )
    gauges(
        159,
        'Decode · In-Flight Receives',
        'decode',
        [('In flight', 'pd_receives_inflight')],
        'Total receive requests still tracked by the Decode coordinator, including quarantined requests.',
    )
    d.latency(
        160,
        'Decode · Payload per Transfer',
        'mooncake_pd_transfer_bytes',
        'decode',
        unit='bytes',
        desc='Payload size in bytes per successful, nonempty KV transfer.',
    )
    other = ' - '.join(
        aggregate(selector('num_' + name, 'decode'))
        for name in ('requests_waiting', 'pd_requests_queued', 'pd_requests_receiving', 'pd_requests_ready')
    )
    d.panel(
        161,
        'Decode · Other Waiting Requests',
        [('Outside receive stages', other)],
        desc='Waiting requests after subtracting the queued, receiving and ready counts already included in the total.',
    )


def profile(d):
    """Plot request length distributions, MTP acceptance and output timing."""
    d.row(17, '08   Request Statistics and MTP   /   Token Counts, Acceptance and Output Timing')
    for i, (role, label, name) in enumerate(
        ((INPUT, 'Input', 'request_prompt_tokens'), (OUTPUT, 'Output', 'request_generation_tokens'))
    ):
        d.latency(
            44 + i,
            label + ' Tokens per Request',
            name,
            role,
            unit=COUNT,
            desc=f'Average and percentiles of {label.lower()} token counts per completed request.',
        )
    d.heatmap(46, 'Input Token Length Distribution', 'request_prompt_tokens', INPUT, unit=COUNT, scheme='Spectral')
    d.heatmap(
        47, 'Output Token Length Distribution', 'request_generation_tokens', OUTPUT, unit=COUNT, scheme='Spectral'
    )
    d.panel(
        14,
        'Requests Without Prefix Reuse',
        [
            (
                'No reuse',
                ratio(
                    rate('request_cache_hit_ratio_bucket', INPUT, 'le=~"0([.]0)?"'),
                    rate('request_cache_hit_ratio_count', INPUT),
                ),
            )
        ],
        PCT,
        desc='Share of completed requests with a nonempty prompt and no cached input tokens.',
    )
    d.latency(
        16,
        'Cached Tokens per Request',
        'request_cached_tokens',
        INPUT,
        unit=COUNT,
        desc='Input tokens reused per completed request, including local and Store hits.',
    )
    d.panel(
        18,
        'MTP Acceptance Rate',
        [('Accepted', ACCEPT_RATE)],
        PCT,
        desc='Accepted draft tokens divided by all proposed draft tokens in the rolling window.',
    )
    d.panel(
        19,
        'MTP Average Acceptance Length',
        [('Including bonus token', '1 + ' + ratio(MTP_ACCEPT, MTP_ROUNDS))],
        'suffix:tok/round',
        desc='Average number of accepted draft tokens per verification round plus one bonus token.',
    )
    by_position = rate('spec_decode_num_accepted_tokens_per_pos_total', OUTPUT, by='position')
    d.panel(
        20,
        'MTP Acceptance Rate by Draft Position',
        [('Position {{position}}', f'{by_position} / on() group_left() ({MTP_ROUNDS} > 0)')],
        PCT,
        desc='Accepted tokens at each zero-based draft position divided by the total number of verification rounds.',
    )
    d.panel(
        21,
        'MTP Draft Token Throughput',
        [('Proposed', MTP_DRAFT), ('Accepted', MTP_ACCEPT), ('Rejected', MTP_DRAFT + ' - ' + MTP_ACCEPT)],
        TOK,
        desc='Draft tokens proposed, accepted and rejected per second.',
    )
    d.latency(
        36,
        'Time Between Output Iterations',
        'iter_token_latency',
        OUTPUT,
        desc='Time between output iterations for a request. Each iteration can emit multiple tokens.',
    )
    d.latency(
        35,
        'TPOT by Output Iteration',
        'time_per_output_token_seconds',
        OUTPUT,
        desc='Time since the last output divided by tokens emitted this iteration. Each iteration has equal weight.',
    )


def health(d):
    """Compare scrape availability with scheduler progress by instance."""
    d.row(48, '09   Health and Diagnostics   /   Scrapes, Scheduler Progress and Instances')
    d.panel(
        51,
        'Reachable Scrape Targets',
        [(PER_POOL, aggregate(UP, 'pd_role'))],
        desc='Number of targets in each pool that responded to the last Prometheus scrape.',
    )
    d.panel(
        151,
        'Oldest Scheduler Snapshot',
        [(PER_POOL, aggregate(GAP, 'pd_role', 'max'))],
        S,
        desc='Time since the oldest scheduler update among selected workers in each pool.',
    )
    busy = selector('num_requests_waiting') + ' + ' + selector('num_requests_running')
    gap = 'time() - ' + selector('scheduler_last_progress_timestamp_seconds')
    d.panel(
        152,
        'Time Since Last Scheduler Progress',
        [(PER_POOL, aggregate(f'({gap}) and ({busy} > 0)', 'pd_role', 'max'))],
        S,
        desc='Longest time without scheduler progress among workers with running or waiting requests.',
    )
    d.panel(
        153,
        'Metrics Queue Depth',
        [(PER_POOL, grouped('metrics_queue_depth', 'max'))],
        desc='Largest number of pending metrics updates on any worker in each pool.',
    )
    d.panel(
        154,
        'Invalid Timing Samples / $window',
        [
            ('{{phase}} · {{reason}}', rate('request_timing_invalid_total', by='phase,reason', count=True)),
            (
                'TPOT · {{reason}}',
                rate('request_tpot_skipped_total', OUTPUT, 'reason!="too_short"', 'reason', count=True),
            ),
        ],
        desc='Invalid timings and skipped TPOT samples by reason. Excludes requests too short to measure TPOT.',
    )
    d.panel(
        155,
        'Metrics Collection Failures / $window',
        [
            ('{{stage}}', rate('metrics_update_failures_total', by='stage', count=True)),
            ('Transfer snapshot', rate('transfer_metrics_poll_failures_total', count=True)),
        ],
        desc='Failed metrics updates by stage and failed attempts to fetch worker transfer metrics.',
    )
    for pid, title, metric, unit, op, desc in (
        (
            52,
            'Minimum Process Uptime',
            'process_start_time_seconds',
            S,
            'min',
            'Uptime of the most recently started process in each pool.',
        ),
        (
            53,
            'CPU Usage',
            'process_cpu_seconds_total',
            'cores',
            'sum',
            'CPU cores used by all selected processes in each pool.',
        ),
        (
            54,
            'Resident Memory',
            'process_resident_memory_bytes',
            'bytes',
            'sum',
            'Total resident memory of the selected processes in each pool.',
        ),
        (
            55,
            'Max Open File Descriptors',
            'process_open_fds',
            COUNT,
            'max',
            'Highest number of open file descriptors on a single process in each pool.',
        ),
    ):
        expr = metric + '{' + SCOPE + ',pd_role=~"' + ALL + '"}'
        if pid == 52:
            expr = 'time() - ' + expr
        if pid == 53:
            expr = f'rate({expr}[$window])'
        d.panel(pid, title, [(PER_POOL, aggregate(expr, 'pd_role', op))], unit, desc=desc)
    d.panel(
        156,
        'Oldest Transfer Metrics Snapshot',
        [
            (
                PER_POOL,
                aggregate('time() - ' + selector('transfer_metrics_last_update_timestamp_seconds'), 'pd_role', 'max'),
            )
        ],
        S,
        desc='Age of the oldest worker transfer metrics snapshot in each pool.',
    )
    info = aggregate(selector('engine_info'), 'pd_role,role,store,cache')
    d.panel(
        162,
        'Instances by Engine Configuration',
        [('{{pd_role}} → {{role}} · {{store}} · {{cache}}', info)],
        desc='Groups instances by scrape role, engine role, Store capability and KV accounting mode, in that order. '
        'Check target labels if the scrape and engine roles differ.',
    )
    d.panel(
        163,
        'Process Restarts / $window',
        [
            (
                PER_POOL,
                aggregate(
                    'changes(process_start_time_seconds{' + SCOPE + ',pd_role=~"' + ALL + '"}[$window])', 'pd_role'
                ),
            )
        ],
        desc='Changes in process start time observed by Prometheus, summed across each pool.',
    )
    d.panel(
        157,
        'PD Handle Rejections / $window',
        [('Rejected', rate('pd_handle_rejections_total', 'decode', count=True))],
        desc='Requests rejected before Decode admission because the handle limit was reached.',
    )
    d.panel(
        168,
        'KV Cache Usage by DP Instance',
        [(INSTANCE, selector('gpu_cache_usage_perc'))],
        PCT,
        desc='KV cache utilization over time for each selected instance.',
    )
    d.panel(
        169,
        'Running and Waiting Requests by DP Instance',
        [(INSTANCE + ' · ' + name, selector('num_requests_' + name)) for name in ('running', 'waiting')],
        desc='Running and waiting request counts over time for each selected instance.',
    )


def build():
    """Assemble the overview for both Hybrid and split deployments."""
    d = Dashboard(
        MAIN_UID,
        'LMDeploy',
        'Worker metrics by deployment and model. Split deployments use Prefill for input and Decode for output. '
        'Hybrid workers handle both stages. DP Instance filters every panel. Ranking Pool affects only rankings. '
        'Scrape targets require pd_group and pd_role labels.',
    )
    d.variables.extend(
        [
            query_var('pool', 'Ranking Pool', f"label_values({selector('num_requests_running')},pd_role)"),
            choices('load', 'Rank By', {'Waiting': '0', 'Running': '1', 'Successful req/s': '2'}),
        ]
    )
    d.links.append(STORE_LINK)
    for section in (overview, timing, cache, throughput, scheduling, store_summary, handoff, profile, health):
        section(d)
    return d


if __name__ == '__main__':
    build().save('lmdeploy-dashboard.json')
