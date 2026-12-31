# Copyright (c) OpenMMLab. All rights reserved.
"""Check the provisioned dashboard and its PromQL with optional promtool."""

import json
import re
import runpy
import shutil
import subprocess
from pathlib import Path
from string import Template

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2] / 'lmdeploy' / 'monitoring'
GRAFANA = ROOT / 'grafana'
BOARD = json.loads((GRAFANA / 'dashboards/json/lmdeploy-dashboard.json').read_text())
PANELS = {p['id']: p for p in BOARD['panels'] if p['type'] != 'row'}
PROMTOOL = shutil.which('promtool')


def render(expr, **overrides):
    variables = dict(pd_group='split', model_name='model', instance='.*', window='5m', pool='prefill|decode|hybrid')
    return Template(expr).substitute(variables | overrides)


def panel_expr(pid, index=0):
    return render(PANELS[pid]['targets'][index]['expr'], window='1m')


def series(name, values, *, role='hybrid', worker=0, **labels):
    tags = dict(pd_group='split', pd_role=role, instance=f'host:{worker}', job='worker')
    if name not in ('up', 'process_start_time_seconds'):
        name = 'lmdeploy:' + name
        tags.update(model_name='model', engine='0')
    tags.update(labels)
    return dict(series=name + '{' + ','.join(f'{k}="{v}"' for k, v in tags.items()) + '}', values=values)


def replay(tmp_path, inputs, checks):
    tests = []
    for expr, value in checks:
        if isinstance(value, dict):
            samples = [dict(labels=k, value=v) for k, v in value.items()]
        else:
            samples = [] if value is None else [dict(labels='{}', value=value)]
        tests.append(dict(expr=expr, eval_time='1m', exp_samples=samples))
    test = dict(interval='5s', input_series=inputs, promql_expr_test=tests)
    path = tmp_path / 'window.yml'
    path.write_text(yaml.safe_dump(dict(fuzzy_compare=True, tests=[test])))
    subprocess.run([PROMTOOL, 'test', 'rules', path], check=True)


@pytest.mark.skipif(not PROMTOOL, reason='promtool is optional')
def test_worker_boundaries_across_a_rolling_upgrade(tmp_path):
    inputs = [
        series('request_success_total', '0+5x9 0x2', finished_reason='ResponseType.FINISH'),
        series('requests_finished_total', '_ _ _ _ _ _ _ _ _ _ 0 0 0', outcome='success'),
        series('scheduler_last_update_timestamp_seconds', '0x12'),
        series('scheduler_last_progress_timestamp_seconds', '0x12'),
        series('external_prefix_cache_queries_total', '128x6 256x5', role='decode'),
        series('external_prefix_cache_hits_total', '128x2 256x6 384x2', role='decode'),
    ]
    # One receive started before this window. Its completion still counts in the hit rate in tokens/s.
    assert PANELS[25]['fieldConfig']['defaults']['unit'] == 'suffix:tok/s'
    replay(tmp_path, inputs, [(panel_expr(2), 8 / 11), (f'max({panel_expr(52)})', None),
                              (f'max({panel_expr(52, 1)})', None), (panel_expr(25), 128 / 55),
                              (panel_expr(25, 1), 256 / 55)])


@pytest.mark.skipif(not PROMTOOL, reason='promtool is optional')
@pytest.mark.parametrize('used, capacity, status, expected', [
    (180, 200, 'up', 190 / 300),
    (None, None, 'up', .5),
    (None, 100, 'up', .5),
    (90, None, 'up', .5),
    (90, 0, 'up', .5),
    (90, 180, 'mismatched', .5),
    (None, None, 'down', .1),
    (None, None, 'stale', .1),
])
def test_kv_uses_all_healthy_workers_during_upgrade(tmp_path, used, capacity, status, expected):
    inputs = []
    for worker, (blocks, size) in enumerate([(10, 100), (used, capacity)]):
        inputs += [
            series('up', '0x12' if worker and status == 'down' else '1x12', worker=worker),
            series('scheduler_last_update_timestamp_seconds', '5x12' if worker and status == 'stale' else '0+5x12',
                   worker=worker),
            series('gpu_cache_usage_perc', '0.9x12' if worker else '0.1x12', worker=worker),
        ]
        if blocks is not None:
            inputs.append(series('kv_cache_blocks', f'{blocks}x12', worker=worker, kind='used'))
        if size is not None:
            engine = '1' if worker and status == 'mismatched' else '0'
            inputs.append(series('kv_cache_blocks', f'{size}x12', worker=worker, kind='capacity', engine=engine))
    replay(tmp_path, inputs, [(f'sum({panel_expr(21)})', expected)])


@pytest.mark.skipif(not PROMTOOL, reason='promtool is optional')
def test_cold_length_buckets_do_not_fabricate_long_requests(tmp_path):
    # 1,000 old requests of length 200. Only 100 requests of length 10 arrived in this window.
    inputs = [series('request_generation_tokens_sum', '200000x5 201000x6'),
              series('request_generation_tokens_count', '1000x5 1100x6')]
    counts = {}
    for le in ['5', '10', '100', '200', '+Inf']:
        base = 1000 if float(le) >= 200 else 0
        added = 100 if float(le) >= 10 else 0
        inputs.append(series('request_generation_tokens_bucket', f'{base}x5 {base + added}x6', le=le))
        counts['{le="' + le + '"}'] = added
    replay(tmp_path, inputs, [(panel_expr(42), 10), (panel_expr(42, 3), 9.75), (panel_expr(42, 4), 9.95),
                              (panel_expr(44), counts)])


@pytest.mark.skipif(not PROMTOOL, reason='promtool is optional')
@pytest.mark.parametrize('pid, role', [(41, 'hybrid'), (42, 'hybrid'), (41, 'prefill'), (42, 'decode')])
@pytest.mark.parametrize('other', ['shorter', 'different', 'same', 'restarted'])
def test_length_buckets_must_match_across_eligible_workers(tmp_path, pid, role, other):
    # With 4096 and 8192 session limits, only the second worker has le=5000.
    # Pooling would yield 100 at le=2000 and 10 at le=5000, a negative heatmap bin.
    name = 'request_prompt_tokens' if pid == 41 else 'request_generation_tokens'
    inputs = []
    for worker, (n, length) in enumerate([(100, 256), (10, 3000)]):
        inputs += [series(name + '_sum', f'0x5 {n * length}x6', role=role, worker=worker),
                   series(name + '_count', f'0x5 {n}x6', role=role, worker=worker)]
        bounds = ['200', '500', '2000', '+Inf']
        if worker or other == 'same':
            bounds.append('5000')
        elif other == 'different':
            bounds.append('4000')  # Same number of buckets but different boundaries.
        for le in bounds:
            value = n if length <= float(le) else 0
            inputs.append(series(name + '_bucket', f'0x5 {value}x6', role=role, worker=worker, le=le))
    if other == 'restarted':
        inputs.append(series('process_start_time_seconds', '1x5 2x6', role=role))
    checks = [(panel_expr(pid), 3000 if other == 'restarted' else 55600 / 110)]
    if other in ('shorter', 'different'):
        checks.extend((panel_expr(pid, i), None) for i in range(1, 5))
        checks.append((panel_expr(pid + 2), None))
        # Selecting a compatible subset restores the distribution.
        checks.append((render(PANELS[pid]['targets'][3]['expr'], instance='host:1', window='1m'), 4850))
    else:
        base = 100 if other == 'same' else 0
        counts = {'200': 0, '500': base, '2000': base, '5000': base + 10, '+Inf': base + 10}
        checks += [(panel_expr(pid, 3), 3350 if base else 4850),
                   (panel_expr(pid + 2), {'{le="' + le + '"}': v for le, v in counts.items()})]
    replay(tmp_path, inputs, checks)


@pytest.mark.skipif(not PROMTOOL, reason='promtool is optional')
@pytest.mark.parametrize('fine', ['absent', 'new', 'partial'])
def test_queue_percentiles_exclude_incompatible_buckets(tmp_path, fine):
    inputs = []
    for worker in (0, 1):
        inputs += [series('request_queue_time_seconds_sum', '2x5 2.5x6', worker=worker),
                   series('request_queue_time_seconds_count', '100x5 200x6', worker=worker)]
        for le in ['0.3', '0.5', '1', '+Inf']:
            inputs.append(series('request_queue_time_seconds_bucket', '100x5 200x6', worker=worker, le=le))
    if fine != 'absent':
        for le in ['0.001', '0.002', '0.005', '0.01', '0.02', '0.05', '0.1', '0.2']:
            start = '_ _ _ _ 100x1' if fine == 'partial' else '100x5'
            end = 200 if float(le) >= .005 else 100
            inputs.append(series('request_queue_time_seconds_bucket', f'{start} {end}x6', worker=1, le=le))
    replay(tmp_path, inputs, [(panel_expr(14), .005), (panel_expr(14, 4), .00497 if fine == 'new' else None)])


@pytest.mark.skipif(not PROMTOOL, reason='promtool is optional')
@pytest.mark.parametrize('restart', ['process', 'bucket', 'sum'])
def test_distribution_and_mean_skip_restarted_workers(tmp_path, restart):
    inputs = [
        series('process_start_time_seconds', '1x5 30x6' if restart == 'process' else '1x12'),
        series('request_generation_tokens_sum', '500x5 100x6' if restart == 'sum' else '0x5 100x6'),
        series('request_generation_tokens_count', '100x5 110x6'),
        series('request_generation_tokens_bucket', '50x5 0x6' if restart == 'bucket' else '0x12', le='5'),
        series('request_generation_tokens_bucket', '100x5 110x6', le='10'),
        series('request_generation_tokens_bucket', '100x5 110x6', le='+Inf'),
    ]
    replay(tmp_path, inputs, [(panel_expr(42), None), (panel_expr(42, 4), None), (panel_expr(44), None),
                              (f'sum({panel_expr(51, 3)})', int(restart == 'process'))])


def test_provisioned_dashboard():
    module = runpy.run_path(str(GRAFANA / 'generate_dashboard.py'))
    assert module['build']().data == BOARD
    assert not re.search(r'[\u4e00-\u9fff]', str(BOARD))
    variables = {v['name']: v for v in BOARD['templating']['list']}
    assert variables['instance']['multi'] and variables['instance']['allValue'] == '.*'
    config = yaml.safe_load((ROOT / 'prometheus.yaml').read_text())
    job = config['scrape_configs'][0]
    assert job['static_configs'][0]['labels'] == dict(pd_group='local', pd_instance='dp0', pd_role='hybrid')
    for panel in PANELS.values():
        assert panel['description'] and panel['title']
        for target in panel['targets']:
            assert 'pd_group="$pd_group"' in target['expr']
            assert 'instance=~"$instance"' in target['expr']
            assert ('model_name="$model_name"' in target['expr'] or 'lmdeploy:' not in target['expr'])
            assert target['instant'] == (panel['type'] in ('bargauge', 'stat'))
        if panel['type'] == 'bargauge':
            assert 'var-instance=' in panel['fieldConfig']['defaults']['links'][0]['url']
        if panel['type'] == 'heatmap':
            assert panel['options']['color']['scheme'] == 'Spectral'
            assert panel['targets'][0]['format'] == 'heatmap'


def test_request_tpot_is_separate_from_inter_output_latency():
    for pid in (4, 12):
        for target in PANELS[pid]['targets']:
            assert 'lmdeploy:request_tpot_seconds_' in target['expr']
    mean, weighted = PANELS[18]['targets']
    assert 'lmdeploy:request_tpot_seconds_count' in mean['expr']
    assert 'lmdeploy:request_tpot_decode_seconds_total' in weighted['expr']
    assert 'lmdeploy:request_tpot_tokens_total' in weighted['expr']
    assert all('lmdeploy:iter_token_latency_' in t['expr'] for t in PANELS[48]['targets'])


def test_role_separation_and_trends():
    for ids, role in [([3, 5, 11, 14, 15, 22, 26, 41, 43], 'prefill|hybrid'),
                      ([2, 4, 6, 12, 13, 16, 18, 42, 44, 45, 46, 47], 'decode|hybrid'), ([25], 'decode')]:
        for pid in ids:
            for target in PANELS[pid]['targets']:
                assert f'pd_role=~"{role}"' in target['expr']
    assert 'spec_decode_num_draft_tokens_per_pos_total' in PANELS[47]['targets'][0]['expr']
    for pid in (21, 22, 31, 32, 33, 34, 41, 42, 45, 46):
        assert PANELS[pid]['type'] == 'timeseries'


@pytest.mark.skipif(not PROMTOOL, reason='promtool is optional')
def test_promql_syntax(tmp_path):
    rules = []
    for panel in PANELS.values():
        for target in panel['targets']:
            rules.append(dict(record=f'panel_{len(rules)}', expr=render(target['expr'])))
    path = tmp_path / 'rules.yml'
    path.write_text(yaml.safe_dump(dict(groups=[dict(name='dashboard', rules=rules)])))
    subprocess.run([PROMTOOL, 'check', 'config', ROOT / 'prometheus.yaml'], check=True)
    subprocess.run([PROMTOOL, 'check', 'rules', path], check=True)


@pytest.mark.skipif(not PROMTOOL, reason='promtool is optional')
@pytest.mark.parametrize('size', [1, 4, 64, 128])
def test_promql_replay(tmp_path, size):
    inputs, checks = [], []

    def add(metric, labels, value):
        inputs.append(dict(series=metric + '{' + labels + '}', values=value))

    def check(expr, expected):
        checks.append(dict(expr=expr, eval_time='5m', exp_samples=[dict(labels='{}', value=expected)]))

    # Unreachable and stale replicas have the largest usage. Rankings must exclude both.
    for i in range(size + 2):
        target = f'pd_group="split",pd_role="decode",job="worker",instance="host:{i}"'
        tags = target + ',model_name="model",engine="pytorch"'
        add('up', target, '0x5' if i == size else '1x5')
        add('lmdeploy:scheduler_last_update_timestamp_seconds', tags, '0x5' if i > size else '0+60x5')
        add('lmdeploy:gpu_cache_usage_perc', tags, f'{i / size}x5')
        add('lmdeploy:kv_cache_blocks', tags + ',kind="used"', '10x5')
        add('lmdeploy:kv_cache_blocks', tags + ',kind="capacity"', '100x5')
        add('lmdeploy:num_requests_waiting', tags, '3x5')
        add('lmdeploy:num_requests_running', tags, '4x5')
        add('lmdeploy:requests_finished_total', tags + ',outcome="success"', '0+60x5' if i < size else '0x5')
        add('lmdeploy:request_success_total', tags + ',finished_reason="ResponseType.FINISH"',
            '0+60x5' if i < size else '0x5')
    for role, group in [('prefill', 'split'), ('hybrid', 'single')]:
        tags = f'pd_group="{group}",pd_role="{role}",job="worker",instance="other",model_name="model"'
        add('lmdeploy:request_success_total', tags + ',finished_reason="ResponseType.FINISH"', '0+600x5')
        add('lmdeploy:external_prefix_cache_queries_total', tags, '0+400x5')
        add('lmdeploy:external_prefix_cache_hits_total', tags, '0+200x5')
        add('lmdeploy:request_prompt_tokens_sum', tags, '0+1000x5')
        add('lmdeploy:request_cached_tokens_sum', tags, '0+800x5')

    for pid in (23, 24, 35, 36):
        expr = render(PANELS[pid]['targets'][0]['expr'])
        check(f'count({expr})', min(size, 5))
    peak = render(PANELS[23]['targets'][0]['expr'])
    check(f'max({peak})', (size - 1) / size)
    check('sum(' + render(PANELS[21]['targets'][0]['expr']) + ')', .1)
    completed = PANELS[2]['targets'][0]['expr']
    check(render(completed), size)
    check(render(completed, instance='host:0'), 1)
    check(render(completed, instance='host:(0|1)'), min(size, 2))
    check(render(completed, pd_group='single'), 10)
    check(render(PANELS[22]['targets'][0]['expr']), .8)
    check(render(PANELS[22]['targets'][2]['expr']), .5)
    path = tmp_path / 'replay.yml'
    test = dict(interval='1m', input_series=inputs, promql_expr_test=checks)
    path.write_text(yaml.safe_dump(dict(fuzzy_compare=True, tests=[test])))
    subprocess.run([PROMTOOL, 'test', 'rules', path], check=True)


@pytest.mark.skipif(not PROMTOOL, reason='promtool is optional')
@pytest.mark.parametrize('queries, hits, expected', [
    ('1024x8 1280x3', '0x8 128x3', .5),
    ('1024x5 0x2 256x3', '0x8 128x3', None),
    ('1024x5 0x2 256x3', '512x5 0x2 128x3', None),
    ('1024x8 1280x3', '_ _ _ _ _ _ _ _ _ _ _ _ 128', None),
    ('1024x8 1280x3', '_ _ _ _ _ _ 0x2 128x3', None),
    ('1024x12', '512x12', None),
])
def test_conditional_hit_rate_after_cold_start_and_reset(tmp_path, queries, hits, expected):
    inputs = [series('external_prefix_cache_queries_total', queries), series('external_prefix_cache_hits_total', hits)]
    replay(tmp_path, inputs, [(panel_expr(22, 2), expected)])


@pytest.mark.skipif(not PROMTOOL, reason='promtool is optional')
def test_reset_excludes_only_the_affected_worker(tmp_path):
    inputs = [
        series('external_prefix_cache_queries_total', '1024x5 0x2 256x3'),
        series('external_prefix_cache_hits_total', '0x8 128x3'),
        series('external_prefix_cache_queries_total', '0x5 100x6', worker=1),
        series('external_prefix_cache_hits_total', '0x5 20x6', worker=1),
        series('spec_decode_num_accepted_tokens_per_pos_total', '0x8 90x3', position='0'),
        series('spec_decode_num_draft_tokens_per_pos_total', '1000x5 0x2 100x3', position='0'),
        series('spec_decode_num_accepted_tokens_per_pos_total', '0x8 50x3', position='1'),
        series('spec_decode_num_draft_tokens_per_pos_total', '0x8 100x3', position='1'),
    ]
    replay(tmp_path, inputs, [(panel_expr(22, 2), .2), (panel_expr(47), {'{position="1"}': .5})])


@pytest.mark.skipif(not PROMTOOL, reason='promtool is optional')
@pytest.mark.parametrize('sources, overall, local', [
    ([], .4, None),
    ([80, 0], .4, None),
    ([80, 0, 20], .8, .8),
    ([60, 20, 20], .8, .6),
])
def test_prefix_curves_share_the_same_attributed_prompts(tmp_path, sources, overall, local):
    inputs = [series('request_prompt_tokens_sum', '0x5 100x6', worker=i) for i in (0, 1)]
    inputs += [series('request_cached_tokens_sum', '0x5 80x6'), series('request_cached_tokens_sum', '0x12', worker=1)]
    for source, value in zip(('local', 'external', 'uncached'), sources, strict=False):
        inputs.append(series('prompt_tokens_by_source_total', f'0x5 {value}x6', source=source))
    replay(tmp_path, inputs, [(panel_expr(22), overall), (panel_expr(22, 1), local)])
