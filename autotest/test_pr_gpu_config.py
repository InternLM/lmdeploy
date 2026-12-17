import importlib.util
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from utils.config_utils import get_pr_workerid, get_workerid
from utils.pytest_layout_utils import layout_mark

pytestmark = [pytest.mark.pr_test, layout_mark({'tp': 1})]


class _FakeClock:

    def __init__(self, start=0.0):
        self.now = float(start)

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture(scope='module')
def docker_guard():
    script = Path(__file__).resolve().parents[1] / '.github/scripts/a100_gpu_docker.py'
    spec = importlib.util.spec_from_file_location('a100_gpu_docker', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def runner_config():
    return {'role': 'unit', 'pool': 'pair-0', 'devices': ['GPU-0', 'GPU-1']}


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


@pytest.mark.parametrize('devices', [
    [],
    ['GPU-0'],
    ['GPU-0', 'GPU-0'],
    ['GPU-0', 'GPU-1', 'GPU-2', 'GPU-3'],
])
def test_rejects_invalid_device_count(docker_guard, runner_config, devices):
    with pytest.raises(ValueError, match='2 distinct GPU UUIDs'):
        docker_guard.configure_create(['create', '--gpus=all', 'image'], dict(runner_config, devices=devices))


@pytest.mark.parametrize('pool', ['', None, '.', '..', 'nested/pool'])
def test_rejects_invalid_pool_name(docker_guard, runner_config, pool):
    with pytest.raises(ValueError, match='non-empty filename'):
        docker_guard.configure_create(['create', '--gpus=all', 'image'], dict(runner_config, pool=pool))


def test_only_reads_options_before_image(docker_guard, runner_config):
    command = ['image', '-l', f'{docker_guard.POOL_LABEL}=command-label', '--gpus=all']
    args = ['create', '--gpus=all', '-l', f'{docker_guard.SCOPE_LABEL}=pr-e2e', '--', *command]
    docker_guard.configure_create(args, runner_config)
    assert args[1] == '--gpus="device=GPU-0,GPU-1"'
    boundary = args.index('--')
    assert args[boundary - 2:boundary] == ['--label', f'{docker_guard.POOL_LABEL}=pair-0']
    assert 'CUDA_VISIBLE_DEVICES=0,1' not in args
    assert args[boundary + 1:] == command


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
def test_unit_gpu_pool_remaps_visible_devices(docker_guard, runner_config, env_flags, expected):
    args = ['create', '--gpus', 'all', *env_flags, 'image']
    docker_guard.configure_create(args, runner_config)
    assert args[1:3] == ['--gpus', '"device=GPU-0,GPU-1"']
    assert args[3:-3] == expected
    assert args[-3:-1] == ['--label', f'{docker_guard.POOL_LABEL}=pair-0']


def test_legacy_pr_gpu_visibility_requires_opt_in(docker_guard, runner_config):
    config = dict(runner_config, role='pr')
    args = ['create', '--gpus=all', 'image']
    with pytest.raises(ValueError, match='require the'):
        docker_guard.configure_create(args, config)
    docker_guard.configure_create(args, dict(config, allow_legacy_pr_all=True))
    assert args[1] == '--gpus=all'
    assert args[-3:-1] == ['--label', f'{docker_guard.POOL_LABEL}=pair-0']


def test_main_rejects_empty_pool_label_on_start(docker_guard, tmp_path, monkeypatch, capsys):
    (tmp_path / 'runners.json').write_text('{"r1": {"role": "unit", "pool": "pair-0", "devices": ["G0", "G1"]}}')
    monkeypatch.setattr(docker_guard, 'ROOT', tmp_path)
    monkeypatch.setattr(docker_guard.sys, 'argv', ['/opt/bin/r1/docker', 'start', 'cid'])
    monkeypatch.setattr(
        subprocess, 'run', lambda *a, **kw: SimpleNamespace(returncode=0, stdout='cid {"io.lmdeploy.ci.gpu-pool": ""}')
    )
    assert docker_guard.main() == 1
    assert 'does not match' in capsys.readouterr().err


def test_legacy_workdir_trailing_slash(docker_guard, monkeypatch):
    results = iter(['selected\nprevious\n', '/path/to/_work\n'])
    monkeypatch.setattr(docker_guard, 'docker_snapshot', lambda _: next(results))
    assert docker_guard.legacy_job_running(['/path/to/_work/'], 'selected')


def test_pool_start_retries_an_unavailable_listing(docker_guard, tmp_path, monkeypatch):
    locks = tmp_path / 'locks'
    locks.mkdir()
    lock_file = locks / 'pair-0'
    lock_file.touch()
    monkeypatch.setattr(docker_guard, 'ROOT', tmp_path)
    snapshots = iter([None, ''])
    clock = _FakeClock()
    monkeypatch.setattr(docker_guard, 'time', clock)
    monkeypatch.setattr(docker_guard, 'docker_snapshot', lambda _: next(snapshots))
    monkeypatch.setattr(docker_guard, 'docker_start', lambda args, lock: 0)
    assert docker_guard.start_with_pool(['start', 'fixture'], 'fixture', 'pair-0', [], wait_seconds=10) == 0
    assert lock_file.read_text() == ''


def test_pool_start_has_a_wait_deadline_and_cleans_queue(docker_guard, tmp_path, monkeypatch, capsys):
    locks = tmp_path / 'locks'
    locks.mkdir()
    lock_file = locks / 'pair-0'
    lock_file.touch()
    monkeypatch.setattr(docker_guard, 'ROOT', tmp_path)
    monkeypatch.setattr(docker_guard, 'time', _FakeClock())
    monkeypatch.setattr(docker_guard, 'pool_is_busy', lambda *_: True)
    assert docker_guard.start_with_pool(['start', 'fixture'], 'fixture', 'pair-0', [], wait_seconds=3) == 1
    assert 'Timed out waiting' in capsys.readouterr().err
    assert lock_file.read_text() == ''


def test_pool_start_waits_for_earlier_waiter_fifo(docker_guard, tmp_path, monkeypatch):
    locks = tmp_path / 'locks'
    locks.mkdir()
    lock_file = locks / 'pair-0'
    lock_file.write_text('earlier 100.000\n')
    monkeypatch.setattr(docker_guard, 'ROOT', tmp_path)
    clock = _FakeClock(start=101.0)
    monkeypatch.setattr(docker_guard, 'time', clock)
    monkeypatch.setattr(docker_guard, 'pool_is_busy', lambda *_: False)
    started = []
    monkeypatch.setattr(docker_guard, 'docker_start', lambda args, lock: started.append(args[1]) or 0)
    assert docker_guard.start_with_pool(['start', 'later'], 'later', 'pair-0', [], wait_seconds=2) == 1
    assert started == []
    assert lock_file.read_text() == 'earlier 100.000\n'

    # Once the earlier waiter expires, the later waiter starts.
    clock.now = 100.0 + docker_guard.QUEUE_STALE_SECONDS + 1.0
    assert docker_guard.start_with_pool(['start', 'later'], 'later', 'pair-0', [], wait_seconds=5) == 0
    assert started == ['later']
    assert lock_file.read_text() == ''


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
