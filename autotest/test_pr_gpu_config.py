import importlib.util
import json
from pathlib import Path

import pytest
from utils.config_utils import get_pr_workerid, get_workerid
from utils.pytest_layout_utils import layout_mark

pytestmark = [pytest.mark.pr_test, layout_mark({'tp': 1})]


@pytest.fixture(scope='module')
def docker_guard():
    script = Path(__file__).resolve().parents[1] / '.github/scripts/a100_gpu_docker.py'
    spec = importlib.util.spec_from_file_location('a100_gpu_docker', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def runner_config():
    return {'role': 'unit', 'devices': ['GPU-0', 'GPU-1']}


@pytest.mark.parametrize('flags', [
    ('--gpus=all', '--gpus', 'all'),
    ('--gpus', 'all', '--gpus=device=GPU-0'),
    ('--gpus=device=GPU-0', ),
])
def test_rejects_ambiguous_gpu_requests(docker_guard, runner_config, flags):
    with pytest.raises(ValueError, match='exactly one --gpus all'):
        docker_guard.configure_create(['create', *flags, 'image'], runner_config)


@pytest.mark.parametrize('devices', [
    None,
    [],
    ['GPU-0'],
    ['GPU-0', 'GPU-0'],
    ['GPU-0', ''],
    ['GPU-0', 'GPU-1', 'GPU-2', 'GPU-3'],
])
def test_rejects_invalid_device_count(docker_guard, runner_config, devices):
    with pytest.raises(ValueError, match='2 distinct GPU UUIDs'):
        docker_guard.configure_create(['create', '--gpus=all', 'image'], dict(runner_config, devices=devices))


def test_only_reads_options_before_image(docker_guard, runner_config):
    command = ['image', '--gpus=all']
    args = ['create', '--gpus=all', '-l', f'{docker_guard.SCOPE_LABEL}=pr-e2e', '--', *command]
    docker_guard.configure_create(args, runner_config)
    assert args[1] == '--gpus="device=GPU-0,GPU-1"'
    assert 'CUDA_VISIBLE_DEVICES=0,1' not in args
    assert args[args.index('--') + 1:] == command


def test_rejects_gpu_label_files(docker_guard, runner_config):
    with pytest.raises(ValueError, match='must set labels with --label'):
        docker_guard.configure_create(['create', '--gpus=all', '--label-file=labels', 'image'], runner_config)


@pytest.mark.parametrize('env_flags,expected', [
    (('-e', 'CUDA_VISIBLE_DEVICES=2,3'), ['-e', 'CUDA_VISIBLE_DEVICES=0,1']),
    (('--env', 'CUDA_VISIBLE_DEVICES=2,3'), ['--env', 'CUDA_VISIBLE_DEVICES=0,1']),
    (('--env=CUDA_VISIBLE_DEVICES=2,3', ), ['--env=CUDA_VISIBLE_DEVICES=0,1']),
    (('-eCUDA_VISIBLE_DEVICES=3,2', ), ['-eCUDA_VISIBLE_DEVICES=0,1']),
    ((), ['-e', 'CUDA_VISIBLE_DEVICES=0,1']),
    (('--env-file=devices', ), ['--env-file=devices', '-e', 'CUDA_VISIBLE_DEVICES=0,1']),
])
def test_unit_runner_remaps_visible_devices(docker_guard, runner_config, env_flags, expected):
    args = ['create', '--gpus', 'all', *env_flags, 'image']
    docker_guard.configure_create(args, runner_config)
    assert args[1:3] == ['--gpus', '"device=GPU-0,GPU-1"']
    assert args[3:-1] == expected


def test_legacy_pr_gpu_visibility_requires_opt_in(docker_guard, runner_config):
    config = dict(runner_config, role='pr')
    args = ['create', '--gpus=all', 'image']
    with pytest.raises(ValueError, match='require the'):
        docker_guard.configure_create(args, config)
    docker_guard.configure_create(args, dict(config, allow_legacy_pr_all=True))
    assert args[1] == '--gpus=all'


def test_validate_runners_accepts_disjoint_pairs_and_ignores_legacy_keys(docker_guard):
    runners = {
        'r1': {'role': 'pr', 'devices': ['GPU-0', 'GPU-1'], 'pool': 'gpu-0-to-1', 'legacy_workdirs': ['/old']},
        'r2': {'role': 'unit', 'devices': ['GPU-2', 'GPU-3']},
    }
    docker_guard.validate_runners(runners)


def test_validate_runners_rejects_overlapping_gpus(docker_guard):
    runners = {
        'r1': {'role': 'pr', 'devices': ['GPU-0', 'GPU-1']},
        'r2': {'role': 'unit', 'devices': ['GPU-1', 'GPU-2']},
    }
    with pytest.raises(ValueError, match='assigned to both r1 and r2'):
        docker_guard.validate_runners(runners)


@pytest.mark.parametrize('role', [None, '', 'other'])
def test_validate_runners_rejects_invalid_role(docker_guard, role):
    runners = {'r1': {'role': role, 'devices': ['GPU-0', 'GPU-1']}}
    with pytest.raises(ValueError, match='role must be one of'):
        docker_guard.validate_runners(runners)


def test_main_passes_through_start(docker_guard, monkeypatch):
    calls = []

    def fake_execv(path, argv):
        calls.append((path, argv))
        raise SystemExit(0)

    monkeypatch.setattr(docker_guard.sys, 'argv', ['/opt/bin/r1/docker', 'start', 'cid'])
    monkeypatch.setattr(docker_guard.os, 'execv', fake_execv)
    with pytest.raises(SystemExit) as exc:
        docker_guard.main()
    assert exc.value.code == 0
    assert calls == [(docker_guard.DOCKER, [docker_guard.DOCKER, 'start', 'cid'])]


def test_main_rejects_unknown_runner(docker_guard, tmp_path, monkeypatch, capsys):
    (tmp_path / 'runners.json').write_text(json.dumps({'r1': {'role': 'pr', 'devices': ['GPU-0', 'GPU-1']}}))
    monkeypatch.setattr(docker_guard, 'ROOT', tmp_path)
    monkeypatch.setattr(docker_guard.sys, 'argv', ['/opt/bin/missing/docker', 'create', '--gpus=all', 'image'])
    assert docker_guard.main() == 1
    assert 'not configured' in capsys.readouterr().err


def test_main_rejects_invalid_runners_config(docker_guard, tmp_path, monkeypatch, capsys):
    runners = {
        'r1': {'role': 'pr', 'devices': ['GPU-0', 'GPU-1']},
        'r2': {'role': 'pr', 'devices': ['GPU-1', 'GPU-2']},
    }
    (tmp_path / 'runners.json').write_text(json.dumps(runners))
    monkeypatch.setattr(docker_guard, 'ROOT', tmp_path)
    monkeypatch.setattr(docker_guard.sys, 'argv', ['/opt/bin/r1/docker', 'create', '--gpus=all', 'image'])
    assert docker_guard.main() == 1
    assert 'assigned to both r1 and r2' in capsys.readouterr().err


@pytest.mark.parametrize('first_gpu,tp', [('1', 2), ('6', 4), ('-1', 1), ('0', 0), ('0', -1)])
def test_rejects_invalid_pr_worker_layout(monkeypatch, first_gpu, tp):
    monkeypatch.setenv('PR_E2E_FIRST_GPU', first_gpu)
    with pytest.raises(ValueError, match='non-negative multiple'):
        get_pr_workerid('gw0', tp)


def test_uses_container_local_pr_worker_slots(monkeypatch):
    monkeypatch.setenv('PR_E2E_FIRST_GPU', '0')
    assert get_pr_workerid('gw0', 1) == 'gw0'
    assert get_pr_workerid('gw1', 1) == 'gw1'
    assert get_pr_workerid('gw0', 2) == 'gw0'
    assert get_workerid(get_pr_workerid('gw0', 2)) * 2 == 0
    assert get_workerid(get_pr_workerid('gw1', 2)) * 2 == 2
