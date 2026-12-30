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
        # A worker exposing both contracts must be counted once.
        if i == 0:
            add('lmdeploy:request_success_total', tags + ',finished_reason="ResponseType.FINISH"', '0+60x5')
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
def test_conditional_hit_rate_after_cold_start_and_reset(tmp_path):
    labels = '{pd_group="split",pd_role="prefill",instance="host:0",model_name="model"}'
    expr = render(PANELS[22]['targets'][2]['expr'])
    cases = []
    # A cold numerator and a warm denominator have different rate() extrapolation factors.
    # After a restart, both counters must include the work performed before the reset.
    for queries, hits, expected in [('1000 1100 1200 1300 1400', '0 50 100 150 200', .5),
                                    ('1000 1100 1200 100 200', '400 450 500 50 100', .5)]:
        inputs = [dict(series='lmdeploy:external_prefix_cache_queries_total' + labels, values=queries),
                  dict(series='lmdeploy:external_prefix_cache_hits_total' + labels, values=hits)]
        check = dict(expr=expr, eval_time='4m30s', exp_samples=[dict(labels='{}', value=expected)])
        cases.append(dict(interval='1m', input_series=inputs, promql_expr_test=[check]))
    path = tmp_path / 'cache.yml'
    path.write_text(yaml.safe_dump(dict(tests=cases)))
    subprocess.run([PROMTOOL, 'test', 'rules', path], check=True)
