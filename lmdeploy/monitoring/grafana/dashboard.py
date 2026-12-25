# Copyright (c) OpenMMLab. All rights reserved.
"""Common PromQL, layout and variable builders for the provisioned
dashboards."""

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
STORE = '$store_role'
MAIN_UID = 'lmdeploy-dashboard'
STORE_UID = 'lmdeploy-mooncake-store'
RANGE_COUNT_HELP = (
    'Prometheus estimates the count over the selected time range with increase(). Grafana rounds the result. '
    'Scrape timing can affect the estimate. For exact counts, compare counter values at both boundaries.'
)
WINDOW = '$window'
INSTANCE = '{{pd_role}} · {{pd_instance}} · {{instance}}'
GROUP_KEYS = 'pd_group,pd_role,job,instance,model_name,engine'
TARGET = 'pd_group,pd_role,job,instance'
COLOR = {
    'Avg': 'gray',
    'P50': 'blue',
    'P90': 'purple',
    'P95': 'orange',
    'P99': 'red',
    'Query': 'purple',
    'Load': 'blue',
    'Save': 'green',
    'Local': 'blue',
    'Store': 'purple',
    'Store (conditional)': 'purple',
    'Overall': 'green',
    'prefill': 'blue',
    'decode': 'green',
    'hybrid': 'purple',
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


def rate(name, role=ALL, extra='', by='', *, count=False, window=WINDOW, at_end=False):
    """Compute rates or increases per series before summing across workers.

    Set at_end to anchor the window at the end of the dashboard time range.
    """
    fn = 'increase' if count else 'rate'
    anchor = ' @ end()' if at_end else ''
    return aggregate(f'{fn}({selector(name, role, extra)}[{window}]{anchor})', by)


def ratio(numerator, denominator):
    """Leave gaps where the denominator is zero or missing."""
    return f'({numerator}) / (({denominator}) > 0)'


def quantile(name, role, p, extra='', by='', window=WINDOW):
    """Estimate percentile p on a 0–100 scale from pooled bucket rates."""
    buckets = rate(name + '_bucket', role, extra, 'le,' + by if by else 'le', window=window)
    return f'histogram_quantile({p / 100}, {buckets})'


def mean(name, role, extra='', window=WINDOW):
    """Compute the histogram mean across workers weighted by sample count."""
    return ratio(rate(name + '_sum', role, extra, window=window), rate(name + '_count', role, extra, window=window))


def healthy(expr, role):
    """Keep reachable targets with scheduler updates less than 45 seconds
    old."""
    live = 'up{' + SCOPE + f',pd_role=~"{role}"}}'
    stamp = selector('scheduler_last_update_timestamp_seconds', role)
    return f'({expr}) and on ({TARGET}) ({live} == 1) and on ({GROUP_KEYS}) ((time() - {stamp}) < 45)'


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


def dashboard_url(uid, *, keep_instance=True):
    """Preserve the time range and shared filters across dashboards.

    Instance rankings can omit the current selection and supply the clicked worker's address instead.
    """
    variables = ['DS_PROMETHEUS', 'pd_group', 'model_name', 'window']
    if keep_instance:
        variables.append('instance')
    return (
        '/d/'
        + uid
        + '/lmdeploy?from=${__from}&to=${__to}&'
        + '&'.join('${' + var + ':queryparam}' for var in variables)
    )


def link(title, uid, extra=''):
    """Build a same-tab dashboard link with optional query parameters."""
    return dict(title=title, type='link', url=dashboard_url(uid) + extra, targetBlank=False, icon='external link')


class Dashboard:
    """Classic Grafana JSON, with expanded rows and deterministic panel IDs."""

    def __init__(self, uid, title, description):
        self.panels = []
        self.links = []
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
            choices('window', 'Rate Window', {v: v for v in ('5m', '1m', '15m')}),
        ]
        self.data = dict(
            uid=uid,
            title=title,
            description=description,
            editable=True,
            graphTooltip=1,
            schemaVersion=39,
            version=0,
            tags=['LMDeploy', 'inference'],
            timezone='browser',
            refresh='15s',
            time={'from': 'now-1h', 'to': 'now'},
            links=self.links,
            timepicker=dict(refresh_intervals=['15s', '30s', '1m', '5m']),
            templating=dict(list=self.variables),
            panels=self.panels,
            annotations=dict(
                list=[
                    dict(
                        builtIn=1,
                        datasource=dict(type='grafana', uid='-- Grafana --'),
                        enable=True,
                        hide=True,
                        iconColor='rgba(0,211,255,1)',
                        name='Annotations & Alerts',
                        type='dashboard',
                    )
                ]
            ),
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

    def row(self, pid, title):
        """Start an expanded section spanning the full Grafana grid."""
        self.panels.append(
            dict(id=pid, type='row', title=title, collapsed=False, panels=[], gridPos=self._position(pid, 24, 1))
        )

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
        links=None,
        instant=False,
        maximum=None,
        decimals=None,
        data_links=None,
        heatmap_scheme='Blues',
    ):
        """Add a panel from a PromQL expression or legend and query pairs.

        Stat and bar gauge panels always use instant queries. Heatmaps take cumulative histogram buckets.
        """
        if isinstance(queries, str):
            queries = [('', queries)]
        instant = instant or kind in ('stat', 'bargauge')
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
        if decimals is not None:
            defaults['decimals'] = decimals
        if maximum is not None or unit == 'percentunit':
            defaults['max'] = maximum if maximum is not None else 1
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
                color=dict(mode='scheme', scheme=heatmap_scheme, scale='exponential', exponent=0.5, steps=64, min=0),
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
                options.update(displayMode='basic', showUnfilled=True, valueMode='text', namePlacement='left')
        self.panels.append(
            dict(
                id=pid,
                type=kind,
                title=title,
                description=desc,
                datasource=DS,
                targets=targets,
                gridPos=self._position(pid, w, h),
                links=links or [],
                options=options,
                fieldConfig=dict(defaults=defaults, overrides=overrides),
            )
        )

    def stat(self, pid, title, expr, unit='short', **kwargs):
        """Add an instant value tile that occupies a sixth of the row."""
        self.panel(pid, title, expr, unit, kind='stat', w=4, h=4, **kwargs)

    def latency(self, pid, title, name, role, extra='', unit='s', **kwargs):
        """Plot the histogram mean alongside P50, P90, P95 and P99."""
        curves = [('Avg', mean(name, role, extra))]
        curves.extend((f'P{p}', quantile(name, role, p, extra)) for p in (50, 90, 95, 99))
        self.panel(pid, title, curves, unit, **kwargs)

    def heatmap(self, pid, title, name, role, extra='', unit='s', scheme='Blues'):
        """Show rolling sample counts by bucket with units on the y-axis."""
        expr = rate(name + '_bucket', role, extra, 'le', count=True)
        self.panel(
            pid,
            title,
            [('{{le}}', expr)],
            unit,
            kind='heatmap',
            heatmap_scheme=scheme,
            desc='Each cell shows the estimated sample count in a bucket over the rolling window. '
            'Grafana subtracts adjacent cumulative buckets. Empty cells have no samples.',
        )

    def save(self, filename):
        """Write the dashboard JSON to the Grafana provisioning directory."""
        path = Path(__file__).parent / 'dashboards' / 'json' / filename
        path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
