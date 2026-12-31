# Copyright (c) OpenMMLab. All rights reserved.
"""Regenerate lmdeploy-dashboard.json with python generate_dashboard.py."""

import json
from pathlib import Path
from string import ascii_uppercase

DS = {'type': 'prometheus', 'uid': '${DS_PROMETHEUS}'}
GROUP = 'pd_group="$pd_group"'
MODEL = GROUP + ',model_name="$model_name"'
SCOPE = GROUP + ',instance=~"$instance"'
SCOPED_MODEL = SCOPE + ',model_name="$model_name"'
INPUT = 'prefill|hybrid'
OUTPUT = 'decode|hybrid'
ALL = 'prefill|decode|hybrid'
POOL = '$pool'
UID = 'b281712d-8bff-41ef-9f3f-71ad43c05e9b'
INSTANCE = '{{pd_role}} · {{pd_instance}} · {{instance}}'
GROUP_KEYS = 'pd_group,pd_role,job,instance,model_name,engine'
TARGET = 'pd_group,pd_role,job,instance'
COLOR = {
    'Avg': 'gray',
    'P50': 'blue',
    'P90': 'purple',
    'P95': 'orange',
    'P99': 'red',
    'Local': 'blue',
    'External lookup': 'purple',
    'Overall': 'green',
}


def selector(name, role=ALL, extra=''):
    """Scope a metric to the selected deployment, model, instances and
    roles."""
    match = SCOPED_MODEL + f',pd_role=~"{role}"'
    if extra:
        match += ',' + extra
    return 'lmdeploy:' + name + '{' + match + '}'


def aggregate(expr, by='', op='sum'):
    """Apply a PromQL aggregation and retain only the requested labels."""
    return (f'{op} by ({by})' if by else op) + f'({expr})'


def rate(name, role=ALL, extra='', by=''):
    """Apply rate before aggregation for per-second throughput."""
    return aggregate(f'rate({selector(name, role, extra)}[$window])', by)


def ratio(numerator, denominator):
    """Leave gaps where the denominator is zero or missing."""
    return f'({numerator}) / (({denominator}) > 0)'


def delta(samples):
    """Observed last minus first on a monotonic window, without
    extrapolation."""
    return f'(max_over_time({samples}) - min_over_time({samples}))'


def restarts(role):
    """Detect a process change even when new counter totals exceed the old
    values."""
    return 'changes(process_start_time_seconds{' + SCOPE + f',pd_role=~"{role}"}}[$window])'


def counter_ratio(numerator, denominator, role, by='', *, buckets=None):
    """Include both sides of a worker's ratio or neither."""
    left = selector(numerator, role) + '[$window]'
    right = selector(denominator, role) + '[$window]'
    # Match all labels, including speculative position when present. An
    # unmatched series, a single scrape or a reset invalidates the pair.
    valid = (f'(resets({left}) + resets({right}) == 0) and '
             f'((count_over_time({left}) >= 2) == count_over_time({right}))')
    if buckets:
        valid += f' unless on ({GROUP_KEYS}) (resets({selector(buckets, role)}[$window]) > 0)'
    valid += f' unless on ({TARGET}) ({restarts(role)} > 0)'

    def pooled(samples):
        return aggregate(f'{delta(samples)} and ({valid})', by)

    return ratio(pooled(left), pooled(right))


def complete_group(samples, role):
    """Require at least two scrapes and equal coverage across a worker's
    series."""
    counts = f'count_over_time({samples})'
    low = aggregate(counts, GROUP_KEYS, 'min')
    high = aggregate(counts, GROUP_KEYS, 'max')
    return (f'(({low} >= 2) == {high}) unless on ({GROUP_KEYS}) (resets({samples}) > 0) '
            f'unless on ({TARGET}) ({restarts(role)} > 0)')


def bucket_counts(name, role):
    """Accumulate measured bucket changes on compatible workers."""
    samples = selector(name + '_bucket', role) + '[$window]'
    valid = complete_group(samples, role)
    for suffix in ('_sum', '_count'):
        valid += f' unless on ({GROUP_KEYS}) (resets({selector(name + suffix, role)}[$window]) > 0)'
    if name == 'request_queue_time_seconds':
        # Legacy workers have no buckets below 300 ms. An upgrade midway
        # through a window is excluded by the equal-coverage check above.
        fine = selector(name + '_bucket', role, 'le="0.001"')
        valid = f'({valid}) and on ({GROUP_KEYS}) count_over_time({fine}[$window])'
    return aggregate(f'{delta(samples)} and on ({GROUP_KEYS}) ({valid})', 'le')


def quantile(name, role, p):
    """Estimate a percentile from pooled observed bucket counts."""
    return f'histogram_quantile({p / 100}, {bucket_counts(name, role)})'


def mean(name, role):
    """Compute the histogram mean across workers weighted by sample count."""
    return counter_ratio(name + '_sum', name + '_count', role, buckets=name + '_bucket')


def healthy(expr, role):
    """Keep reachable targets with scheduler updates less than 45 seconds
    old."""
    live = 'up{' + SCOPE + f',pd_role=~"{role}"}}'
    stamp = selector('scheduler_last_update_timestamp_seconds', role)
    return f'({expr}) and on ({TARGET}) ({live} == 1) and on ({GROUP_KEYS}) ((time() - ({stamp} > 0)) < 45)'


def query_var(name, label, expr, *, all_values=False, sort=1):
    """Build a Prometheus dropdown that refreshes on time range changes."""
    return dict(
        name=name,
        label=label,
        type='query',
        datasource=DS,
        refresh=2,
        sort=sort,
        definition=expr,
        query=dict(query=expr, refId='StandardVariableQuery'),
        options=[],
        includeAll=all_values,
        multi=False,
        **(dict(allValue='.*', current={'text': 'All', 'value': '$__all'}) if all_values else {'current': {}}),
    )


def instance_variable():
    """Display role and rank but filter by the unique scrape address."""
    targets = f'lmdeploy:num_requests_running{{{MODEL},pd_role=~"{ALL}"}}'
    query = (
        f'query_result(label_join(max by (pd_role, pd_instance, instance) (max_over_time({targets}[$__range])), '
        '"dp_choice", " · ", "pd_role", "pd_instance", "instance"))'
    )
    var = query_var('instance', 'DP Instance', query, all_values=True)
    var.update(
        multi=True,
        regex='/dp_choice="(?<text>[^"]* · (?<value>[^"]+))"/',
        description=(
            'Filter all panels by role, data parallel rank and scrape address. All instances are selected by default. '
            'Select both Prefill and Decode instances to see both stages.'
        ),
    )
    return var


def choices(name, label, values):
    """Build a fixed dropdown with the first option selected by default."""
    options = [dict(text=k, value=v, selected=i == 0) for i, (k, v) in enumerate(values.items())]
    return dict(
        name=name,
        label=label,
        type='custom',
        options=options,
        current=options[0],
        query=', '.join(k if k == v else f'{k} : {v}' for k, v in values.items()),
    )


class Dashboard:
    """Classic Grafana JSON with deterministic panel IDs."""

    def __init__(self):
        self.panels = []
        self._section = self.panels
        self.variables = [
            dict(
                name='DS_PROMETHEUS',
                label='Prometheus',
                type='datasource',
                query='prometheus',
                refresh=1,
                current={},
                options=[],
            ),
            query_var(
                'pd_group', 'Deployment', f'label_values(lmdeploy:num_requests_running{{pd_role=~"{ALL}"}}, pd_group)'
            ),
            query_var('model_name', 'Model', f'label_values(lmdeploy:num_requests_running{{{GROUP}}}, model_name)'),
            instance_variable(),
            choices('pool', 'Ranking Pool', {'All': ALL, 'Hybrid': 'hybrid', 'Prefill': 'prefill', 'Decode': 'decode'}),
            choices('window', 'Rate Window', {v: v for v in ('5m', '1m', '15m')}),
        ]
        self.data = dict(
            uid=UID,
            title='LMDeploy',
            description='Worker metrics for Hybrid and split deployments. DP Instance applies to every section. '
                        'Ranking Pool affects only the top and bottom five lists.',
            editable=True,
            graphTooltip=1,
            schemaVersion=39,
            version=0,
            tags=['LMDeploy', 'inference'],
            timezone='browser',
            refresh='15s',
            time={'from': 'now-1h', 'to': 'now'},
            timepicker=dict(refresh_intervals=['15s', '30s', '1m', '5m']),
            templating=dict(list=self.variables),
            panels=self.panels,
        )
        self.x = self.y = self.height = 0
        self.ids = set()

    def _position(self, pid, w, h):
        assert pid not in self.ids, pid
        self.ids.add(pid)
        if self.x + w > 24:
            self.x = 0
            self.y += self.height
            self.height = 0
        pos = dict(x=self.x, y=self.y, w=w, h=h)
        self.x += w
        self.height = max(self.height, h)
        return pos

    def row(self, pid, title, *, collapsed=False):
        """Grafana stores collapsed panels inside their row and expanded panels
        at the top level."""
        row = dict(id=pid, type='row', title=title, collapsed=collapsed, panels=[], gridPos=self._position(pid, 24, 1))
        self.panels.append(row)
        self._section = row['panels'] if collapsed else self.panels

    def panel(
        self,
        pid,
        title,
        queries,
        unit='short',
        *,
        kind='timeseries',
        w=12,
        h=8,
        desc='',
        data_links=None,
    ):
        """Add a panel from a PromQL expression or legend and query pairs.

        Stat and bar gauge panels always use instant queries. Heatmaps take cumulative histogram buckets.
        """
        if isinstance(queries, str):
            queries = [('', queries)]
        instant = kind in ('stat', 'bargauge')
        targets = [
            dict(
                refId=key,
                expr=expr,
                legendFormat=legend,
                editorMode='code',
                instant=instant,
                range=not instant,
                datasource=DS,
                format='heatmap' if kind == 'heatmap' else 'time_series',
            )
            for key, (legend, expr) in zip(ascii_uppercase, queries)
        ]
        defaults = dict(
            # Heatmap cells contain sample counts. Only the bucket axis carries the measured unit.
            unit='none' if kind == 'heatmap' else unit,
            min=0,
            noValue='N/A',
            color=dict(mode='palette-classic'),
            thresholds=dict(mode='absolute', steps=[dict(value=None, color='green')]),
        )
        if unit == 'percentunit':
            defaults['max'] = 1
        if data_links:
            defaults['links'] = data_links
        overrides = []
        if kind == 'timeseries':
            defaults['custom'] = dict(
                lineWidth=2,
                fillOpacity=4,
                showPoints='never',
                spanNulls=False,
                lineInterpolation='linear',
                drawStyle='line',
                axisCenteredZero=False,
            )
            for legend, _ in queries:
                if legend in COLOR:
                    properties = [dict(id='color', value=dict(mode='fixed', fixedColor=COLOR[legend]))]
                    if legend in ('Avg', 'P50', 'P90'):
                        properties.append(dict(id='custom.lineWidth', value=1))
                    if legend == 'P90':
                        properties.append(dict(id='custom.lineStyle', value=dict(fill='dash', dash=[6, 4])))
                    overrides.append(dict(matcher=dict(id='byName', options=legend), properties=properties))
            options = dict(
                legend=dict(calcs=['lastNotNull'], displayMode='list', placement='bottom', showLegend=True),
                tooltip=dict(mode='multi', sort='desc'),
            )
        elif kind == 'heatmap':
            options = dict(
                calculate=False,
                cellGap=1,
                color=dict(mode='scheme', scheme='Spectral', scale='exponential', exponent=0.5, steps=64, min=0),
                yAxis=dict(unit=unit, axisPlacement='left'),
                legend=dict(show=True),
                tooltip=dict(mode='single', yHistogram=True, showColorScale=True),
            )
        else:
            options = dict(
                reduceOptions=dict(values=False, calcs=['lastNotNull'], fields=''),
                orientation='horizontal',
                textMode='auto',
                colorMode='none',
                graphMode='none',
                justifyMode='auto',
            )
            if kind == 'bargauge':
                options.update(displayMode='basic', showUnfilled=True, valueMode='text', namePlacement='top')
        self._section.append(
            dict(
                id=pid,
                type=kind,
                title=title,
                description=desc,
                datasource=DS,
                targets=targets,
                gridPos=self._position(pid, w, h),
                options=options,
                fieldConfig=dict(defaults=defaults, overrides=overrides),
            )
        )

    def stat(self, pid, title, expr, unit='short', **kwargs):
        """Add an instant value tile that occupies a sixth of the row."""
        self.panel(pid, title, expr, unit, kind='stat', w=4, h=4, **kwargs)

    def latency(self, pid, title, name, role, unit='s', **kwargs):
        """Plot the histogram mean alongside P50, P90, P95 and P99."""
        curves = [('Avg', mean(name, role))]
        suffix = ' · fine buckets' if name == 'request_queue_time_seconds' else ''
        curves.extend((f'P{p}{suffix}', quantile(name, role, p)) for p in (50, 90, 95, 99))
        self.panel(pid, title, curves, unit, **kwargs)

    def heatmap(self, pid, title, name, role, unit='s'):
        """Show rolling sample counts by bucket with units on the y-axis."""
        expr = bucket_counts(name, role)
        self.panel(
            pid,
            title,
            [('{{le}}', expr)],
            unit,
            kind='heatmap',
            desc='Observed requests per bucket over the rolling window. Grafana subtracts adjacent cumulative '
            'buckets. Workers with resets or incomplete bucket coverage are excluded.',
        )

    def save(self):
        """Write the dashboard JSON to the Grafana provisioning directory."""
        path = Path(__file__).parent / 'dashboards' / 'json' / 'lmdeploy-dashboard.json'
        path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


TTFT = 'time_to_first_token_seconds'
TPOT = 'request_tpot_seconds'
KV = 'gpu_cache_usage_perc'
PERCENT = 'percentunit'
TOKENS = 'suffix:tok/s'
ROLE = '{{pd_role}}'


def overview(d):
    """Show service totals once per stage in split deployments."""
    d.row(1, '01   Service Overview')
    # Both versions expose FINISH, even during a rolling upgrade.
    completed = rate('request_success_total', OUTPUT, 'finished_reason="ResponseType.FINISH"')
    d.stat(2, 'Worker RPS', completed, 'reqps',
           desc='Engine FINISH events per second on Decode or Hybrid. API delivery can still fail afterwards.')
    d.stat(3, 'TTFT (P99)', quantile(TTFT, INPUT, 99), 's', desc='Worker time to first token on input workers.')
    d.stat(4, 'TPOT (P99)', quantile(TPOT, OUTPUT, 99), 's',
           desc='P99 across completed requests with at least two generated tokens and valid timing.')
    d.stat(5, 'Input TPS', rate('prompt_tokens_total', INPUT), TOKENS, desc='Prompt tokens including cached tokens.')
    d.stat(6, 'Output TPS', rate('generation_tokens_total', OUTPUT), TOKENS, desc='Generated tokens per second.')
    d.stat(7, 'Max KV Use', aggregate(healthy(selector(KV), ALL), op='max'), PERCENT,
           desc='Highest reported cache utilization among reachable workers with fresh scheduler data.')


def latency(d):
    """Use input workers for admission and output workers for generation."""
    d.row(10, '02   Request Latency')
    d.latency(11, 'Time to First Token', TTFT, INPUT,
              desc='Dispatch to the first nonempty output received by the API process. Excludes API handle wait.')
    d.latency(12, 'Time per Output Token (TPOT)', TPOT, OUTPUT,
              desc='One sample per completed request with at least two generated tokens and valid timing. '
              'Divide the time from the first to the last token by the output length minus one.')
    d.latency(13, 'Worker E2E Latency', 'e2e_request_latency_seconds', OUTPUT,
              desc='Dispatch to final response on this worker. Separate Prefill work and router time are excluded.')
    d.latency(14, 'Request Queue Time', 'request_queue_time_seconds', INPUT,
              desc='Admission to first scheduling on input workers. Avg includes all versions. '
              'Percentiles require fine buckets starting at 1 ms throughout the window.')
    d.latency(15, 'Prefill Time', 'request_prefill_time_seconds', INPUT,
              desc='First scheduling to the first generated token. Includes any preemptions during prefill.')
    d.latency(16, 'Decode Time', 'request_decode_time_seconds', OUTPUT,
              desc='First to last generated token on the output worker. Older workers include terminal delivery.')
    d.latency(17, 'API Handle Wait', 'api_handle_wait_seconds', INPUT,
              desc='Time spent acquiring an API handle before engine dispatch. PD receives use separate handles.')
    weighted = counter_ratio('request_tpot_decode_seconds_total', 'request_tpot_tokens_total', OUTPUT)
    d.panel(18, 'Mean TPOT by Weighting', [('Per request', mean(TPOT, OUTPUT)), ('Per token', weighted)], 's',
            desc='The token mean weights each request by the number of tokens after its first. '
            'Long generations contribute more to this mean.')


def rankings(d, pid, title, expr, unit, detail):
    """Link the most and least loaded instances to their individual trends."""
    url = ('/d/' + UID + '/lmdeploy?from=${__from}&to=${__to}&${DS_PROMETHEUS:queryparam}'
           '&${pd_group:queryparam}&${model_name:queryparam}&${window:queryparam}'
           '&var-instance=${__field.labels.instance:percentencode}&viewPanel=' + str(detail))
    links = [dict(title='View Instance Trend', url=url, targetBlank=True)]
    for i, (label, op) in enumerate((('Top', 'topk'), ('Bottom', 'bottomk'))):
        d.panel(pid + i, f'{title} · {label} 5', [(INSTANCE, f'{op}(5, {healthy(expr, POOL)})')], unit,
                kind='bargauge', h=7, data_links=links,
                desc='Current values in the ranking pool. Targets must be up with a scheduler update in the last 45s. '
                'Click a bar to inspect its history. Lists can overlap in small pools.')


def kv_usage():
    """Weight a role only when every healthy worker has a valid used/capacity
    pair."""
    workers = healthy(selector(KV), ALL)
    used = selector('kv_cache_blocks', ALL, 'kind="used"')
    capacity = selector('kv_cache_blocks', ALL, 'kind="capacity"')
    match = f'on ({GROUP_KEYS})'
    valid = f'({used} >= 0) <= {match} ({capacity} > 0)'
    missing = f'({workers}) unless {match} ({valid})'

    def total(metric):
        return aggregate(f'{metric} and {match} ({workers})', 'pd_role')

    weighted = ratio(total(used), total(capacity))
    average = aggregate(workers, 'pd_role', 'avg')
    return f'({weighted} unless on (pd_role) ({missing})) or {average}'


def cache(d):
    """Show historical cache use and token reuse on input workers."""
    d.row(20, '03   KV Cache')
    d.panel(21, 'KV Cache Usage', [(ROLE, kv_usage())], PERCENT,
            desc='Total used divided by total capacity across healthy workers in each role. '
            'If any worker lacks valid block counts, the entire role uses mean worker utilization.')
    legacy = counter_ratio('request_cached_tokens_sum', 'request_prompt_tokens_sum', INPUT)
    lookup = counter_ratio('external_prefix_cache_hits_total', 'external_prefix_cache_queries_total', INPUT)
    sources = 'prompt_tokens_by_source_total'
    samples = selector(sources, INPUT) + '[$window]'
    valid = complete_group(samples, INPUT)
    families = aggregate(f'count_over_time({samples})', GROUP_KEYS, 'count')
    valid = f'({valid}) and ({families} == 3)'

    def tokens(source=''):
        subset = selector(sources, INPUT, source) + '[$window]'
        return aggregate(f'{delta(subset)} and on ({GROUP_KEYS}) ({valid})')

    prompt = tokens()
    overall = ratio(tokens('source=~"local|external"'), prompt) + ' or ' + legacy
    local = ratio(tokens('source="local"'), prompt)
    d.panel(22, 'Prefix Cache Hit Rate · Input',
            [('Overall', overall), ('Local', local), ('External lookup', lookup)], PERCENT,
            desc='Overall and Local use the same attributed input tokens. Overall includes external reuse. '
            'When no attributed tokens are available, Overall falls back to cached over prompt tokens. '
            'External lookup divides additional matches by tokens queried after local reuse.')
    d.panel(25, 'External KV Tokens · Decode',
            [('Queried', rate('external_prefix_cache_queries_total', 'decode')),
             ('Matched', rate('external_prefix_cache_hits_total', 'decode'))], TOKENS,
            desc='Decode counters can include Store traffic. PD queries count at admission and hits at completion. '
            'They can fall in different windows, so dividing these rates cannot measure receive success.')
    d.panel(26, 'External KV Tokens · Input',
            [('Queried', rate('external_prefix_cache_queries_total', INPUT)),
             ('Matched', rate('external_prefix_cache_hits_total', INPUT)),
             ('Loaded', rate('external_prefix_cache_loaded_tokens_total', INPUT))], TOKENS,
            desc='Additional tokens looked up, matched at admission and loaded successfully. '
            'Loads can include overlapping blocks or retries.')
    rankings(d, 23, 'KV Usage', selector(KV, POOL), PERCENT, 21)


def load(d):
    """Separate throughput, concurrency and resource pressure by role."""
    d.row(30, '04   Throughput and Scheduling')
    d.panel(31, 'Token Throughput', [('Input', rate('prompt_tokens_total', INPUT)),
                                     ('Output', rate('generation_tokens_total', OUTPUT)),
                                     ('Initial prefill', rate('prefill_computed_tokens_total', INPUT)),
                                     ('Initial prefill replay', rate('prefill_recomputed_tokens_total', INPUT))],
            TOKENS,
            desc='Prompt tokens on input workers and generated tokens on output workers. '
            'Initial prefill includes repeated work up to the first accepted prefill output. '
            'Replay is a subset and excludes later Decode preemptions.')
    d.panel(32, 'Completed Requests', [(ROLE, rate('request_generation_tokens_count', by='pd_role'))], 'reqps',
            desc='Worker completions per second. One split request can complete on both Prefill and Decode.')
    for pid, title, name in ((33, 'Running', 'num_requests_running'), (34, 'Waiting', 'num_requests_waiting')):
        d.panel(pid, title + ' Requests', [(ROLE, aggregate(selector(name), 'pd_role'))],
                desc='Scheduler totals by worker role. Waiting includes pending PD receives.')
    running = selector('num_requests_running', POOL)
    waiting = selector('num_requests_waiting', POOL)
    rankings(d, 35, 'Running + Waiting', running + ' + ' + waiting, 'short', 37)
    d.panel(37, 'Total Scheduler Load', [(ROLE, aggregate(
        selector('num_requests_running') + ' + ' + selector('num_requests_waiting'), 'pd_role'))],
        desc='Running plus waiting requests. Select a DP instance for its trend.')
    d.panel(38, 'Cache Pressure',
            [('Blocks evicted', rate('evicted_blocks_total')), ('Requests preempted', rate('preemptions_total'))],
            'ops', desc='Prefix cache blocks evicted and request preemptions per second. '
            'One request may be preempted more than once.')


def profile(d):
    """Compare length distributions and speculative decoding efficiency."""
    d.row(40, '05   Request Profile and MTP')
    for i, (title, name, role) in enumerate((('Input', 'request_prompt_tokens', INPUT),
                                             ('Output', 'request_generation_tokens', OUTPUT))):
        d.latency(41 + i, title + ' Tokens per Request', name, role, unit='short',
                  desc='Token count distribution for completed requests over the rolling window.')
        d.heatmap(43 + i, title + ' Length Distribution', name, role, unit='short')
    accepted = 'spec_decode_num_accepted_tokens_total'
    acceptance = counter_ratio(accepted, 'spec_decode_num_draft_tokens_total', OUTPUT)
    d.panel(45, 'MTP Acceptance Rate', [('Overall', acceptance)],
            PERCENT, desc='Accepted draft tokens divided by all proposed draft tokens.')
    length = counter_ratio(accepted, 'spec_decode_num_drafts_total', OUTPUT)
    d.panel(46, 'MTP Acceptance Length', [('Tokens per round', '1 + ' + length)], 'short',
            desc='Average accepted tokens per speculative decoding round, including one bonus token.')
    by_pos = counter_ratio('spec_decode_num_accepted_tokens_per_pos_total',
                           'spec_decode_num_draft_tokens_per_pos_total', OUTPUT, by='position')
    d.panel(47, 'MTP Acceptance by Position', [('Position {{position}}', by_pos)], PERCENT,
            desc='Each position uses its own verified draft count. Unverified positions have no samples.')
    d.latency(48, 'Inter-Token Latency (ITL)', 'iter_token_latency', OUTPUT,
              desc='Time between successive nonempty outputs seen by the API. '
              'An output can contain multiple tokens or merged iterations.')


def health(d):
    """Expose failing workers even when the scrape endpoint still responds."""
    d.row(50, '06   Health and Diagnostics')
    up = 'up{' + SCOPE + f',pd_role=~"{ALL}"}}'
    d.panel(51, 'Scrape Targets', [('Up · ' + ROLE, aggregate(up, 'pd_role')),
                                   ('Total · ' + ROLE, aggregate(up, 'pd_role', 'count')),
                                   ('Serving · ' + ROLE, aggregate(selector('serving'), 'pd_role')),
                                   ('Restarted · ' + ROLE, aggregate(restarts(ALL) + ' > bool 0', 'pd_role'))],
            desc='Reachable and configured scrape targets in the deployment. '
            'Serving counts workers accepting requests for the model. Restarted counts targets whose process '
            'start changed in the window. Their distributions and token ratios are omitted for this window.')
    age = 'time() - (' + selector('scheduler_last_update_timestamp_seconds') + ' > 0)'
    progress = 'time() - (' + selector('scheduler_last_progress_timestamp_seconds') + ' > 0)'
    d.panel(52, 'Scheduler Freshness', [('Poll · ' + ROLE, aggregate(age, 'pd_role', 'max')),
                                        ('Dispatch · ' + ROLE, aggregate(progress, 'pd_role', 'max'))], 's',
            desc='Oldest recorded scheduler poll and dispatch tick per role. Workers without a first sample '
            'are omitted. Idle workers can stop ticking. Connector-only work can advance a tick without model output.')
    failures = rate('requests_finished_total', extra='outcome!="success"', by='pd_role,outcome')
    d.panel(53, 'Unsuccessful Requests', [(ROLE + ' · {{outcome}}', failures)], 'reqps',
            desc='Errors, engine aborts and caller cancellations per second at each worker stage.')
    d.panel(54, 'Metrics Collection Failures', [('{{stage}}', rate('metrics_update_failures_total', by='stage'))],
            'ops', desc='Failed output processing or scheduler polling attempts per second.')


def pd_receive(d):
    """Keep split-only diagnostics out of the default Hybrid view."""
    d.row(60, '07   PD Decode · KV Receive', collapsed=True)
    counts, ages = [], []
    for stage in ('queued', 'receiving', 'ready'):
        count = selector('num_pd_requests_' + stage, 'decode')
        age = selector('pd_oldest_request_seconds', 'decode', f'stage="{stage}"')
        counts.append((stage.title(), aggregate(healthy(count, 'decode'))))
        ages.append((stage.title(), aggregate(healthy(age, 'decode'), op='max')))
    d.panel(61, 'Pending KV Receives', counts,
            desc='Requests on healthy Decode workers awaiting admission, preparing or transferring KV, '
            'or ready for scheduling. All three stages are included in Waiting Requests.')
    d.panel(62, 'Oldest Request by Receive Stage', ages, 's',
            desc='Longest current stay in each stage across healthy Decode workers reporting ages. '
            'Receiving includes preparation and transfer. Empty stages report zero. '
            'Short stays between scheduler snapshots may be missed.')


def build():
    """Assemble the provisioned dashboard without writing to disk."""
    d = Dashboard()
    for section in (overview, latency, cache, load, profile, health, pd_receive):
        section(d)
    return d


if __name__ == '__main__':
    build().save()
