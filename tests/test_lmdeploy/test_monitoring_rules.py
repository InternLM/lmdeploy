# Copyright (c) OpenMMLab. All rights reserved.
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

MONITORING = Path(__file__).resolve().parents[2] / 'lmdeploy/monitoring'
PROMTOOL = shutil.which('promtool')
pytestmark = pytest.mark.skipif(not PROMTOOL, reason='promtool is optional')


def test_config():
    config = MONITORING / 'prometheus.yaml'
    subprocess.run([PROMTOOL, 'check', 'config', config], check=True)
    scrape = yaml.safe_load(config.read_text())['scrape_configs'][0]
    assert scrape['scrape_protocols'] == ['PrometheusText0.0.4']
    assert scrape['static_configs'][0]['labels']['pd_role'] == 'hybrid'


def test_alerts(tmp_path):
    inputs = []
    checks = []

    def add(metric, tags, values):
        labels = ','.join(f'{k}="{v}"' for k, v in tags.items())
        inputs.append(dict(series=metric + '{' + labels + '}', values=values))

    def expect(alert, labels, summary, link, at='10m'):
        annotations = dict(summary=summary, dashboard=link)
        result = dict(exp_labels=dict(severity='warning', **labels), exp_annotations=annotations)
        checks.append(dict(eval_time=at, alertname=alert, exp_alerts=[result]))

    def quiet(alert, at='10m'):
        checks.append(dict(eval_time=at, alertname=alert, exp_alerts=[]))

    group = dict(pd_group='single', pd_role='hybrid', job='lmdeploy')
    link = '/d/lmdeploy-dashboard/lmdeploy?var-pd_group=single'
    for worker in ('down', 'sleeping', 'stale', 'idle', 'busy', 'stalled'):
        target = dict(instance=worker, **group)
        labels = dict(model_name='qwen', engine='0', **target)
        add('up', target, '0x40' if worker == 'down' else '1x40')
        add('lmdeploy:serving', labels, '0x40' if worker == 'sleeping' else '1x40')
        add('lmdeploy:num_requests_running', labels, '0x40' if worker == 'idle' else '1x40')
        add('lmdeploy:num_requests_waiting', labels, '0x40')
        stamp = '0x40' if worker in ('stale', 'down', 'sleeping') else '0+15x40'
        add('lmdeploy:scheduler_last_update_timestamp_seconds', labels, stamp)
        add('lmdeploy:scheduler_last_progress_timestamp_seconds', labels, '0+15x40' if worker == 'busy' else '0x40')
        if worker == 'down':
            expect('LMDeployTargetDown', target, 'Cannot scrape hybrid down', link)
        if worker == 'stale':
            expect('LMDeploySnapshotStale', labels, 'Scheduler snapshot stale on stale', link + '&var-model_name=qwen')
        if worker == 'stalled':
            expect('LMDeploySchedulerStalled', labels, 'Busy scheduler has stopped advancing on stalled',
                   link + '&var-model_name=qwen')
    quiet('LMDeployTargetDown', '30s')
    quiet('LMDeploySchedulerStalled', '1m')
    quiet('LMDeployMissingPool')
    quiet('LMDeployMixedDeployment')

    # Only the high-volume producer operation has enough samples to alert.
    store = dict(pd_role='decode', pd_group='split', model_name='qwen')
    metric = 'lmdeploy:mooncake_store_operation_total'
    for op, ok in [('save_put', '0+19x40'), ('save_exists', '0+1x40')]:
        add(metric, dict(**store, operation=op, status='ok'), ok)
        add(metric, dict(**store, operation=op, status='partial_failure'), '0+1x40')
    quiet('LMDeployStoreErrors', '4m')
    expect('LMDeployStoreErrors', dict(**store, operation='save_put'),
           'Elevated Mooncake save_put error rate for qwen',
           '/d/lmdeploy-mooncake-store/lmdeploy?var-pd_group=split&var-model_name=qwen'
           '&var-store_role=decode&var-operation=save_put')
    test = dict(interval='15s', input_series=inputs, alert_rule_test=checks)
    path = tmp_path / 'alerts.yml'
    path.write_text(yaml.safe_dump(dict(rule_files=[str(MONITORING / 'lmdeploy.rules.yml')],
                                        evaluation_interval='15s', tests=[test])))
    subprocess.run([PROMTOOL, 'test', 'rules', path], check=True)
