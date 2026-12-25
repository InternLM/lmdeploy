# Copyright (c) OpenMMLab. All rights reserved.
"""Dashboard contract tests.

Install promtool on PATH for PromQL replay.
"""
import importlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

GRAFANA = Path(__file__).resolve().parents[2] / 'lmdeploy/monitoring/grafana'
PROMTOOL = shutil.which('promtool')
DASHBOARDS = [
    ('generate_overview', 'lmdeploy-dashboard.json', 'lmdeploy-dashboard'),
    ('generate_store', 'mooncake_store.json', 'lmdeploy-mooncake-store'),
]


def panels(data):
    for panel in data['panels']:
        yield panel
        yield from panels(panel) if panel['type'] == 'row' else ()


def read_board(filename):
    return json.loads((GRAFANA / 'dashboards/json' / filename).read_text(encoding='utf-8'))


def assert_english_dashboard(data):
    # Include generated legends, custom units, link titles and dropdown options.
    text = json.dumps(data, ensure_ascii=False)
    assert not re.search(r'[\u3400-\u9fff]', text), data['uid']
    assert data['description'].strip()
    for panel in panels(data):
        assert panel['title'].strip(), panel['id']
        if panel['type'] != 'row':
            assert panel['description'].strip(), panel['title']


def render(expr, **overrides):
    values = dict(pd_group='split', model_name='model', window='5m', __range='1h', pool='decode',
                  instance='.*', load='0', store_role='prefill', operation='load_get')
    values.update(overrides)
    for key, value in values.items():
        expr = expr.replace('$' + key, value)
    assert '$' not in expr
    return expr


@pytest.mark.parametrize('module,filename,uid', DASHBOARDS)
def test_provisioned_dashboard(monkeypatch, module, filename, uid):
    monkeypatch.syspath_prepend(str(GRAFANA))
    data = read_board(filename)
    assert importlib.import_module(module).build().data == data
    assert_english_dashboard(data)
    assert data['uid'] == uid
    url = data['links'][0]['url']
    assert '${__from}' in url and '${__to}' in url
    for var in ('DS_PROMETHEUS', 'pd_group', 'model_name', 'window', 'instance'):
        assert '${' + var + ':queryparam}' in url
    variables = {v['name']: v for v in data['templating']['list']}
    dp = variables['instance']
    assert dp['multi'] and dp['includeAll'] and dp['allValue'] == '.*'
    assert '$instance' not in dp['definition'] and '$pool' not in dp['definition']
    assert 'pd_instance' in dp['definition'] and 'instance' in dp['definition']
    assert '$instance' in variables['pool' if module == 'generate_overview' else 'store_role']['definition']

    used, ids = set(), set()
    for p in panels(data):
        assert p['id'] not in ids
        ids.add(p['id'])
        box = p['gridPos']
        assert 0 < box['w'] <= 24 - box['x']
        cells = {(box['x'] + x, box['y'] + y) for x in range(box['w']) for y in range(box['h'])}
        assert not (used & cells)
        used.update(cells)
        if p['type'] == 'row':
            assert not p['collapsed'] and not p['panels']
            continue
        assert p['targets']
        # With zero decimals, Grafana's short unit turns 1,319 and 1,001 into the same "1 K".
        defaults = p['fieldConfig']['defaults']
        if defaults.get('decimals') == 0:
            assert defaults['unit'] != 'short'
        if p['type'] == 'heatmap':
            assert defaults['unit'] == 'none'
            assert p['options']['yAxis']['unit'] in ('s', 'short')
        for t in p['targets']:
            assert t['instant'] == (p['type'] in ('stat', 'bargauge'))
            assert t['range'] != t['instant']
            assert 'pd_group="$pd_group"' in t['expr']
            assert 'instance=~"$instance"' in t['expr']
            if 'lmdeploy:' in t['expr']:
                assert 'model_name="$model_name"' in t['expr']
            render(t['expr'])


def test_role_separation_and_trends():
    data = read_board('lmdeploy-dashboard.json')
    board = {p['id']: p for p in panels(data)}
    for pid in (10, 56, 42, 112, 43, 29, 114, 30, 34, 106, 44, 45, 18, 19, 20):
        assert board[pid]['type'] == 'timeseries'
    for pid, role in [(33, 'prefill'), (30, 'prefill'), (42, 'prefill'), (61, 'decode'), (34, 'decode'),
                      (112, 'decode'), (2, 'decode'), (18, 'decode')]:
        for t in board[pid]['targets']:
            assert f'pd_role=~"{role}|hybrid"' in t['expr']
            assert '$pool' not in t['expr']
    for pid in (33, 61, 30, 34, 106, 44, 45):
        assert [t['legendFormat'] for t in board[pid]['targets']] == ['Avg', 'P50', 'P90', 'P95', 'P99']
    for pid, op in ((11, 'topk'), (111, 'bottomk'), (115, 'topk'), (116, 'bottomk')):
        target, = board[pid]['targets']
        assert target['instant'] and target['expr'].startswith(op + '(5,')
        assert 'scheduler_last_update_timestamp_seconds' in target['expr'] and 'up{' in target['expr']
        link = board[pid]['fieldConfig']['defaults']['links'][0]['url']
        assert 'var-instance=' in link and '${instance:queryparam}' not in link
    assert all('pd_role=~"decode"' in t['expr'] for t in board[170]['targets'])
    for pid in (46, 47):
        color = board[pid]['options']['color']
        assert color['scheme'] == 'Spectral' and not color.get('reverse')
    ids = list(board)
    handoff = ids[ids.index(130) + 1:ids.index(17)]
    assert handoff and all('hybrid' not in t['expr'] for pid in handoff for t in board[pid]['targets'])


@pytest.mark.skipif(not PROMTOOL, reason='promtool is optional')
def test_promql_syntax(tmp_path):
    rules = []
    for _, filename, _ in DASHBOARDS:
        for p in panels(read_board(filename)):
            for t in p.get('targets', []):
                rules.append(dict(record=f'panel_{len(rules)}', expr=render(t['expr'])))
    path = tmp_path / 'rules.yml'
    path.write_text(yaml.safe_dump(dict(groups=[dict(name='dashboards', rules=rules)])))
    subprocess.run([PROMTOOL, 'check', 'rules', path], check=True)


@pytest.mark.skipif(not PROMTOOL, reason='promtool is optional')
@pytest.mark.parametrize('size', [1, 4, 64, 128])
def test_promql_replay(tmp_path, size):
    board = {p['id']: p for p in panels(read_board('lmdeploy-dashboard.json'))}
    inputs, checks = [], []

    def add(metric, labels, value):
        inputs.append(dict(series=metric + '{' + labels + '}', values=str(value)))

    def check(expr, expected):
        checks.append(dict(expr=expr, eval_time='5m', exp_samples=[dict(labels='{}', value=expected)]))

    # Keep the same model name across pools/deployments. One extra replica
    # is unreachable, one has a stale snapshot. Neither can enter the ranking.
    for i in range(size + 2):
        target = f'pd_group="split",pd_role="decode",job="worker",instance="host:{i}"'
        tags = target + ',model_name="model",engine="pytorch"'
        add('up', target, ('0' if i == size else '1') + 'x5')
        add('lmdeploy:scheduler_last_update_timestamp_seconds', tags, '0x5' if i > size else '0+60x5')
        add('lmdeploy:gpu_cache_usage_perc', tags, f'{i / size}x5')
        add('lmdeploy:kv_cache_blocks', tags + ',kind="active"', '10x5')
        add('lmdeploy:kv_cache_blocks', tags + ',kind="allocated"', '90x5')
        add('lmdeploy:kv_cache_blocks', tags + ',kind="capacity"', '100x5')
        add('lmdeploy:num_requests_waiting', tags, '3x5')
        add('lmdeploy:num_requests_running', tags, '4x5')
        add('lmdeploy:requests_finished_total', tags + ',outcome="success"', '0+60x5' if i < size else '0x5')
        if i == 0:
            for outcome, count in [('error', 1), ('abort', 2), ('cancel', 4)]:
                add('lmdeploy:requests_finished_total', tags + f',outcome="{outcome}"', f'0+{60 * count}x5')
    for role, group in [('prefill', 'split'), ('hybrid', 'single')]:
        tags = f'pd_group="{group}",pd_role="{role}",job="worker",instance="other",model_name="model"'
        add('lmdeploy:requests_finished_total', tags + ',outcome="success"', '0+600x5')

    for pid in (11, 111, 115, 116):
        for load in ('0', '1', '2') if pid >= 115 else ('0',):
            expr = render(board[pid]['targets'][0]['expr'], load=load)
            check(f'count({expr})', min(size, 5))
    peak = render(board[11]['targets'][0]['expr'])
    check(f'max({peak})', (size - 1) / size)
    occupancy = render(board[10]['targets'][0]['expr'])
    check(f'count({occupancy})', 1)
    check(f'sum({occupancy})', .1)
    completed = board[2]['targets'][0]['expr']
    check(render(completed), size)
    check(render(completed, instance='host:0'), 1)
    check(render(completed, instance='host:(0|1)'), min(size, 2))
    for target, count in zip(board[102]['targets'], (1, 2), strict=True):
        check(render(target['expr']), count / (size + 7))
        check(render(target['expr'], instance='host:0'), count / 8)
    check(f'count({render(board[11]["targets"][0]["expr"], instance="host:0")})', 1)
    check(render(completed, pd_group='single'), 10)
    path = tmp_path / 'replay.yml'
    path.write_text(yaml.safe_dump(dict(tests=[dict(interval='1m', input_series=inputs, promql_expr_test=checks)])))
    subprocess.run([PROMTOOL, 'test', 'rules', path], check=True)


@pytest.mark.skipif(not PROMTOOL, reason='promtool is optional')
def test_store_conditional_hit_rate(tmp_path):
    board = {p['id']: p for p in panels(read_board('lmdeploy-dashboard.json'))}
    inputs, checks = [], []
    for role, group in [('hybrid', 'single'), ('prefill', 'split')]:
        tags = f'pd_group="{group}",pd_role="{role}",model_name="model",instance="worker"'
        for source, amount in [('local', 600), ('store', 200), ('uncached', 200)]:
            series = f'lmdeploy:prompt_tokens_by_source_total{{{tags},source="{source}"}}'
            inputs.append(dict(series=series, values=f'0+{60 * amount}x5'))
        for metric, amount in [('matched', 200), ('query', 400)]:
            series = f'lmdeploy:mooncake_store_{metric}_tokens_total{{{tags}}}'
            inputs.append(dict(series=series, values=f'0+{60 * amount}x5'))
        for pid in (12, 56):
            for target, expected in zip(board[pid]['targets'], (.8, .6, .5), strict=True):
                expr = render(target['expr'], pd_group=group)
                checks.append(dict(expr=expr, eval_time='5m', exp_samples=[dict(labels='{}', value=expected)]))
    tags = 'pd_group="split",pd_role="decode",model_name="model",instance="decoder"'
    for metric, label, amount in [('tokens', 'source="local"', 900), ('tokens', 'source="remote"', 100),
                                  ('receives', 'outcome="success"', 3), ('receives', 'outcome="error"', 1)]:
        name = 'pd_receive_tokens_total' if metric == 'tokens' else 'pd_receives_total'
        inputs.append(dict(series=f'lmdeploy:{name}{{{tags},{label}}}', values=f'0+{60 * amount}x5'))
    for target, expected in zip(board[170]['targets'], (.9, .1, .75), strict=True):
        samples = [dict(labels='{}', value=expected)]
        checks.append(dict(expr=render(target['expr']), eval_time='5m', exp_samples=samples))
        checks.append(dict(expr=render(target['expr'], pd_group='single'), eval_time='5m', exp_samples=[]))
    path = tmp_path / 'store-hit.yml'
    path.write_text(yaml.safe_dump(dict(tests=[dict(interval='1m', input_series=inputs, promql_expr_test=checks)])))
    subprocess.run([PROMTOOL, 'test', 'rules', path], check=True)


@pytest.mark.skipif(not PROMTOOL, reason='promtool is optional')
def test_store_error_panels(tmp_path):
    """Exercise failures that a healthy deployment will rarely produce."""
    board = {p['id']: p for p in panels(read_board('mooncake_store.json'))}
    inputs, checks = [], []

    def add(metric, label, increment, operation='load_get'):
        tags = f'pd_group="split",pd_role="prefill",model_name="model",operation="{operation}",{label}'
        inputs.append(dict(series=f'lmdeploy:mooncake_store_{metric}_total{{{tags}}}', values=f'0+{increment}x10'))

    def check(pid, label, expected, operation='load_get'):
        expr = render(board[pid]['targets'][0]['expr'], __range='10m', operation=operation)
        samples = [dict(labels=f'{{{label}="{key}"}}', value=value) for key, value in expected.items()]
        checks.append(dict(expr=expr, eval_time='10m', exp_samples=samples))

    # A mixed batch counts once as an RPC, with the key errors grouped separately.
    add('operation', 'status="partial_failure"', 1)
    add('call_errors', 'reason="mixed"', 1)
    add('key_errors', 'code="-704"', 1)
    add('key_errors', 'code="-800"', 3)
    add('key_errors', 'code="short_read"', 0)
    add('key_errors', 'code="-800"', 10, 'save_put')
    add('key_errors', 'code="-901"', 0, 'lookup_probe')
    check(36, 'status', {'partial_failure': 5})
    check(37, 'code', {'-704': 5, '-800': 15})
    check(38, 'code', {'-704': 10, '-800': 30})
    check(39, 'reason', {'mixed': 5})
    check(40, 'code', {'-704': .25, '-800': .75})
    for pid in (37, 38, 40):
        check(pid, 'code', {}, 'lookup_probe')
    path = tmp_path / 'store.yml'
    path.write_text(yaml.safe_dump(dict(tests=[dict(interval='1m', input_series=inputs, promql_expr_test=checks)])))
    subprocess.run([PROMTOOL, 'test', 'rules', path], check=True)


def test_store_capabilities_and_diagnostics():
    overview, store = (read_board(filename) for _, filename, _ in DASHBOARDS)
    assert store['uid'] in overview['links'][0]['url']
    assert overview['uid'] in store['links'][0]['url']
    for p in panels(overview):
        if p['id'] in (126, 127, 128):
            url = p['fieldConfig']['defaults']['links'][0]['url']
            assert 'var-store_role=${__field.labels.pd_role}' in url
            assert 'var-operation=${__field.labels.operation}' in url
    variables = {v['name']: v for v in store['templating']['list']}
    assert 'mooncake_store_submitted_total' in variables['store_role']['definition']
    assert '$store_role' in variables['operation']['definition']
    board = {p['id']: p for p in panels(store)}
    for pid, panel in board.items():
        for t in panel.get('targets', []):
            assert '$store_role' in t['expr']
            assert ('$operation' in t['expr']) == (33 <= pid <= 40)
            assert 'pd_role=~"$store_role"' in t['expr']
    assert 'operation_bytes_total' in board[25]['targets'][0]['expr']
    assert board[34]['type'] == 'heatmap'
    assert board[34]['targets'][0]['format'] == 'heatmap'
    assert 'key_errors_total' in board[37]['targets'][0]['expr']
    assert 'call_errors_total' in board[39]['targets'][0]['expr']
    assert 'action="load"' in board[46]['targets'][0]['expr']
    for pid in (33, 53, 54, 55):
        assert [t['legendFormat'] for t in board[pid]['targets']] == ['Avg', 'P50', 'P90', 'P95', 'P99']


def test_recorded_dashboard(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(GRAFANA))
    data, groups = importlib.import_module('generate_recorded').generate()
    assert_english_dashboard(data)
    window = next(v for v in data['templating']['list'] if v['name'] == 'window')
    assert window['query'] == '5m'
    board = {p['id']: p for p in panels(data)}
    rules = groups['groups'][0]['rules']
    for rule in rules:
        assert rule['record'] in str(data)
        assert 'pd_group,pd_role,model_name,instance' in rule['expr']
        assert '[5m]' in rule['expr']
    for pid in (33, 61, 30, 34, 106, 44, 45):
        for target in board[pid]['targets']:
            assert ':rate5m{' in target['expr']
            assert 'rate(' not in target['expr']
    for pid in (11, 109, 110, 115, 168):
        assert ':rate5m' not in str(board[pid])
    if PROMTOOL:
        path = tmp_path / 'recorded.yml'
        path.write_text(yaml.safe_dump(groups))
        subprocess.run([PROMTOOL, 'check', 'rules', path], check=True)
        samples = []
        for i in range(2):
            tags = f'pd_group="split",pd_role="prefill",model_name="model",instance="p{i}"'
            for suffix, extra, step in [('sum', '', 30), ('count', '', 60),
                                        ('bucket', ',le="1"', 60), ('bucket', ',le="+Inf"', 60)]:
                series = f'lmdeploy:time_to_first_token_seconds_{suffix}{{{tags}{extra}}}'
                samples.append(dict(series=series, values=f'0+{step}x5'))

        raw = next(p for p in panels(read_board('lmdeploy-dashboard.json')) if p['id'] == 33)
        checks = []
        for target, recorded in zip(raw['targets'], board[33]['targets'], strict=True):
            for instance in ('.*', 'p1'):
                expr = render(target['expr'], instance=instance) + ' - ' + render(recorded['expr'], instance=instance)
                checks.append(dict(expr=expr, eval_time='5m', exp_samples=[dict(labels='{}', value=0)]))
        replay = tmp_path / 'compare.yml'
        inputs = dict(interval='1m', input_series=samples, promql_expr_test=checks)
        replay.write_text(yaml.safe_dump(dict(rule_files=[str(path)], evaluation_interval='15s', tests=[inputs])))
        subprocess.run([PROMTOOL, 'test', 'rules', replay], check=True)
