# Copyright (c) OpenMMLab. All rights reserved.
"""Generate a fixed-window overview and its matching Prometheus recording
rules."""

import argparse
import json
from pathlib import Path

import yaml
from dashboard import ALL, INPUT, OUTPUT, aggregate, choices, rate, selector
from generate_overview import E2E, GEN, PROMPT, QUEUE, TPOT, TTFT, build

HISTOGRAMS = {
    TTFT: INPUT,
    TPOT: OUTPUT,
    QUEUE: INPUT,
    E2E: OUTPUT,
    'api_handle_wait_seconds': INPUT,
    'request_prefill_time_seconds': INPUT,
    'request_prompt_tokens': INPUT,
    'request_generation_tokens': OUTPUT,
}


def generate():
    """Replace only exact pool aggregates built by the shared rate helper.

    Filtered operations, rank diagnostics and whole-interval increases still use the raw series. A 5m pool rate must
    never be fed back into rate().
    """
    board = build().data
    variables = board['templating']['list']
    variables[:] = [
        choices('window', 'Recording Rule Window', {'5m': '5m'}) if v['name'] == 'window' else v for v in variables
    ]
    rules, replacements = [], {}
    metrics = {PROMPT: INPUT, GEN: OUTPUT}
    for name, role in HISTOGRAMS.items():
        for suffix in ('_bucket', '_sum', '_count'):
            metrics[name + suffix] = role
    for metric, role in metrics.items():
        by = 'le' if metric.endswith('_bucket') else ''
        # Precompute each DP rate before applying the dashboard's instance selection.
        labels = 'pd_group,pd_role,model_name,instance' + (',le' if by else '')
        record = f'lmdeploy:dp_{metric}:rate5m'
        raw = f'lmdeploy:{metric}{{pd_group!="",pd_role=~"{ALL}"}}'
        rules.append(dict(record=record, expr=aggregate(f'rate({raw}[5m])', labels)))
        replacements[rate(metric, role, by=by)] = aggregate(selector(record.removeprefix('lmdeploy:'), role), by)

    for panel in board['panels']:
        for target in panel.get('targets', []):
            if target.get('format') == 'heatmap':
                continue
            expr = target['expr']
            for raw, recorded in replacements.items():
                expr = expr.replace(raw, recorded)
            target['expr'] = expr
    return board, dict(groups=[dict(name='lmdeploy.pool', interval='15s', rules=rules)])


def main():
    """Write the fixed-window dashboard and its matching recording rules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Output directory outside Grafana provisioning')
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
    board, groups = generate()
    (directory / 'lmdeploy-dashboard.json').write_text(
        json.dumps(board, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    (directory / 'lmdeploy.pool.yml').write_text(yaml.safe_dump(groups, sort_keys=False), encoding='utf-8')


if __name__ == '__main__':
    main()
