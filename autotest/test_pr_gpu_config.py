import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from utils.config_utils import get_pr_workerid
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
    return {'role': 'unit', 'pool': 'lower', 'devices': [f'GPU-{index}' for index in range(4)]}


@pytest.mark.parametrize('flags', [
    ('--label', 'io.lmdeploy.ci.gpu-pool=upper'),
    ('--label=io.lmdeploy.ci.gpu-pool=upper', ),
    ('-l', 'io.lmdeploy.ci.gpu-pool=upper'),
    ('-lio.lmdeploy.ci.gpu-pool=upper', ),
    ('-l=io.lmdeploy.ci.gpu-pool=upper', ),
])
def test_rejects_pool_label_override(docker_guard, runner_config, flags):
    with pytest.raises(ValueError, match='reserved'):
        docker_guard.configure_create(['create', '--gpus', 'all', *flags, 'image'], runner_config)


@pytest.mark.parametrize('flags', [
    ('--gpus=all', '--gpus', 'all'),
    ('--gpus', 'all', '--gpus=device=GPU-0'),
    ('--gpus=device=GPU-0', ),
])
def test_rejects_ambiguous_gpu_requests(docker_guard, runner_config, flags):
    with pytest.raises(ValueError, match='exactly one --gpus all'):
        docker_guard.configure_create(['create', *flags, 'image'], runner_config)


def test_only_reads_options_before_image(docker_guard, runner_config):
    command = ['image', '-l', f'{docker_guard.POOL_LABEL}=command-label', '--gpus=all']
    args = ['create', '--gpus=all', '-l', f'{docker_guard.SCOPE_LABEL}=pr-e2e', '--', *command]
    docker_guard.configure_create(args, runner_config)
    assert args[1] == '--gpus="device=GPU-0,GPU-1,GPU-2,GPU-3"'
    boundary = args.index('--')
    assert args[boundary - 2:boundary] == ['--label', f'{docker_guard.POOL_LABEL}=lower']
    assert args[boundary + 1:] == command


def test_rejects_gpu_label_files(docker_guard, runner_config):
    with pytest.raises(ValueError, match='must set labels with --label'):
        docker_guard.configure_create(['create', '--gpus=all', '--label-file=labels', 'image'], runner_config)


@pytest.mark.parametrize('env_flags', [(), ('-e', 'CUDA_VISIBLE_DEVICES=3,2'), ('--env-file=devices', )])
def test_unit_gpu_pool_independent_of_device_env(docker_guard, runner_config, env_flags):
    args = ['create', '--gpus', 'all', *env_flags, 'image']
    docker_guard.configure_create(args, runner_config)
    assert args[2] == '"device=GPU-0,GPU-1,GPU-2,GPU-3"'
    assert args[-3:-1] == ['--label', f'{docker_guard.POOL_LABEL}=lower']


def test_legacy_pr_gpu_visibility_requires_opt_in(docker_guard, runner_config):
    config = dict(runner_config, role='pr')
    args = ['create', '--gpus=all', 'image']
    with pytest.raises(ValueError, match='require the'):
        docker_guard.configure_create(args, config)
    docker_guard.configure_create(args, dict(config, allow_legacy_pr_all=True))
    assert args[1] == '--gpus=all'
    assert args[-3:-1] == ['--label', f'{docker_guard.POOL_LABEL}=lower']


def test_legacy_workdir_trailing_slash(docker_guard, monkeypatch):
    results = iter(['selected\nprevious\n', '/path/to/_work\n'])
    monkeypatch.setattr(docker_guard, 'docker_snapshot', lambda _: next(results))
    assert docker_guard.legacy_job_running(['/path/to/_work/'], 'selected')


def test_pool_start_retries_an_unavailable_listing(docker_guard, tmp_path, monkeypatch):
    locks = tmp_path / 'locks'
    locks.mkdir()
    (locks / 'lower').touch()
    monkeypatch.setattr(docker_guard, 'ROOT', tmp_path)
    snapshots = iter([None, ''])
    ticks = iter([0, 0, 0, 1, 1])
    monkeypatch.setattr(docker_guard, 'time', SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _: None))
    monkeypatch.setattr(docker_guard, 'docker_snapshot', lambda _: next(snapshots))
    monkeypatch.setattr(docker_guard, 'docker_start', lambda args, lock: 0)
    assert docker_guard.start_with_pool(['start', 'fixture'], 'fixture', 'lower', [], wait_seconds=10) == 0


def test_pool_start_has_a_wait_deadline(docker_guard, tmp_path, monkeypatch, capsys):
    locks = tmp_path / 'locks'
    locks.mkdir()
    (locks / 'lower').touch()
    monkeypatch.setattr(docker_guard, 'ROOT', tmp_path)
    ticks = iter([0, 0, 0, 4])
    monkeypatch.setattr(docker_guard, 'time', SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _: None))
    monkeypatch.setattr(docker_guard, 'pool_is_busy', lambda *_: True)
    assert docker_guard.start_with_pool(['start', 'fixture'], 'fixture', 'lower', [], wait_seconds=3) == 1
    assert 'Timed out waiting' in capsys.readouterr().err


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
