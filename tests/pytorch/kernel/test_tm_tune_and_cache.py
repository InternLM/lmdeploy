# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Unit tests for TurboMind tuning, ExecPlan cache, and CPU weight release."""

from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends.cuda import tm_gemm_modules as tm_mod
from lmdeploy.pytorch.backends.cuda.tm_gemm_modules import TurbomindGemmW4A16Impl
from lmdeploy.pytorch.nn.linear.tm_gemm import TmGemmLinearMixin


def _make_fake_tm_runtime(monkeypatch, *, scale_dtype=torch.float16):
    state = {'stream_id': 1, 'plan_calls': 0, 'fwd_plans': [], 'syncs': 0}

    class _FakeStream:

        def __init__(self, stream_id):
            self.cuda_stream = stream_id

        def synchronize(self):
            state['syncs'] += 1

    class _FakeEvent:

        def record(self, stream):
            pass

        def query(self):
            return True

        def wait(self, stream):
            pass

    class _FakeWeight:

        def close(self):
            pass

    class _FakeLinear:

        def __init__(self):
            self.device = torch.device('cpu')

        def get_weight_plan(self, *, weight_format, dtype, fusion_type=None):
            return SimpleNamespace(_dtype=dtype)

        def prepare_weight(self, qweight, *, plan, scales, zeros):
            return _FakeWeight()

        def get_exec_plan(self, x, weight):
            state['plan_calls'] += 1
            return ('plan', state['plan_calls'], x.shape[0], x.dtype)

        def __call__(self, x, weight, *, exec_plan):
            state['fwd_plans'].append(exec_plan)
            return torch.zeros(x.shape[0], scales.shape[1], dtype=x.dtype), None

    scales = torch.ones(1, 16, dtype=scale_dtype)
    qw = torch.zeros(16, 2, dtype=torch.int32)
    qz = torch.zeros(1, 2, dtype=torch.int32)
    linear = _FakeLinear()
    monkeypatch.setattr(tm_mod, '_load_turbomind_channel', lambda: ((lambda: linear, lambda **kw: kw), None))
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *a, **kw: _FakeStream(state['stream_id']))
    monkeypatch.setattr(torch.cuda, 'Event', _FakeEvent)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: state.__setitem__('syncs', state['syncs'] + 1))
    return state, linear, qw, scales, qz


# ---------------------------------------------------------------------------
# envs.py helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'val,expected',
    [
        (None, True),
        ('', True),
        ('  ', True),
        ('auto', True),
        ('AUTO', True),
        ('1', True),
        ('on', True),
        ('true', True),
        ('0', False),
        ('off', False),
        ('false', False),
        ('OFF', False),
    ],
)
def test_tm_tune_enabled(monkeypatch, val, expected):
    if val is None:
        monkeypatch.delenv('LMDEPLOY_TM_TUNE', raising=False)
    else:
        monkeypatch.setenv('LMDEPLOY_TM_TUNE', val)
    assert envs.tm_tune_enabled() is expected


@pytest.mark.parametrize(
    'val,expected',
    [
        (None, None),
        ('', None),
        ('   ', None),
        ('/tmp/tm_cache.bin', '/tmp/tm_cache.bin'),
        ('  /tmp/tm_cache.bin  ', '/tmp/tm_cache.bin'),
    ],
)
def test_tm_tune_cache_path(monkeypatch, val, expected):
    if val is None:
        monkeypatch.delenv('TM_GEMM_TUNE_CACHE', raising=False)
    else:
        monkeypatch.setenv('TM_GEMM_TUNE_CACHE', val)
    assert envs.tm_tune_cache_path() == expected


@pytest.mark.parametrize(
    'val,expected',
    [
        (None, False),
        ('', False),
        ('0', False),
        ('off', False),
        ('false', False),
        ('1', True),
        ('on', True),
        ('true', True),
        ('TRUE', True),
    ],
)
def test_tm_keep_cpu_weights(monkeypatch, val, expected):
    if val is None:
        monkeypatch.delenv('LMDEPLOY_TM_KEEP_CPU_WEIGHTS', raising=False)
    else:
        monkeypatch.setenv('LMDEPLOY_TM_KEEP_CPU_WEIGHTS', val)
    assert envs.tm_keep_cpu_weights() is expected


# ---------------------------------------------------------------------------
# TurbomindGemmW4A16Impl ExecPlan cache & tm_tune_targets
# ---------------------------------------------------------------------------


def test_impl_exec_plan_cache_and_tune_targets(monkeypatch):
    state, linear, qw, scales, qz = _make_fake_tm_runtime(monkeypatch, scale_dtype=torch.bfloat16)
    impl = TurbomindGemmW4A16Impl(16, 16, 16)
    assert impl.tm_tune_targets() == []
    assert impl._weight_version == 0

    impl.update_weights(qw, scales, qz)
    assert impl._weight_version == 1

    targets = impl.tm_tune_targets()
    assert len(targets) == 1
    assert targets[0] == {
        'kind': 'dense',
        'linear': linear,
        'weight': impl._weight,
        'k': 16,
        'n': 16,
        'dtype': torch.bfloat16,
        'key': ('dense', 'w4a16', 16, 16, 16, None, 'torch.bfloat16'),
    }

    # Same (m, compute_dtype, weight_version) hits cache.
    x2 = torch.randn(2, 16, dtype=torch.bfloat16)
    impl.forward(x2, qw, scales, qz)
    impl.forward(x2, qw, scales, qz)
    # fp16 caller input converts to bf16 before caching -> still a hit.
    impl.forward(torch.randn(2, 16, dtype=torch.float16), qw, scales, qz)
    assert state['plan_calls'] == 1
    assert state['fwd_plans'][0] == state['fwd_plans'][1] == state['fwd_plans'][2]

    # Different m misses cache.
    impl.forward(torch.randn(4, 16, dtype=torch.bfloat16), qw, scales, qz)
    assert state['plan_calls'] == 2

    # Explicit clear forces re-query.
    impl.clear_exec_plan_cache()
    impl.forward(x2, qw, scales, qz)
    assert state['plan_calls'] == 3

    # Bound at 2048 entries: next miss clears before inserting.
    impl._exec_plan_cache.clear()
    for i in range(2048):
        impl._exec_plan_cache[(10000 + i, torch.bfloat16, impl._weight_version)] = ('dummy', i)
    impl.forward(x2, qw, scales, qz)
    assert len(impl._exec_plan_cache) == 1
    assert (2, torch.bfloat16, impl._weight_version) in impl._exec_plan_cache

    # update_weights increments version and clears cache.
    impl.update_weights(qw, scales, qz)
    assert impl._weight_version == 2
    assert impl._exec_plan_cache == {}
    impl.forward(x2, qw, scales, qz)
    assert state['plan_calls'] == 5

    # _release clears cache and tm_tune_targets becomes empty.
    impl._release(retire_sync=False)
    assert impl._exec_plan_cache == {}
    assert impl.tm_tune_targets() == []


# ---------------------------------------------------------------------------
# TmGemmLinearMixin.release_cpu_weights & sleep_wakeup
# ---------------------------------------------------------------------------


class _DummyTmLinear(TmGemmLinearMixin, torch.nn.Module):

    def __init__(self, *, cpu_resident: bool = True, with_bias: bool = True, meta: bool = False):
        super().__init__()
        self.cpu_resident_requested = cpu_resident
        self.impl = TurbomindGemmW4A16Impl(16, 16, 16)
        dev = 'meta' if meta else 'cpu'
        loader = lambda param, loaded: None  # noqa: E731
        for name, shape, dtype in (
            ('qweight', (16, 2), torch.int32),
            ('scales', (1, 16), torch.float16),
            ('qzeros', (1, 2), torch.int32),
        ):
            p = torch.nn.Parameter(torch.empty(shape, dtype=dtype, device=dev), requires_grad=False)
            p.weight_loader = loader
            p._weight_type = name
            self.register_parameter(name, p)
        if with_bias:
            b = torch.nn.Parameter(torch.ones(16, dtype=torch.float16, device='cpu'), requires_grad=False)
            b.weight_loader = loader
            self.register_parameter('bias', b)
        else:
            self.register_parameter('bias', None)


def test_release_cpu_weights_replaces_with_meta_and_preserves_loader():
    mod = _DummyTmLinear(cpu_resident=True, with_bias=True)
    orig_loader = mod.qweight.weight_loader
    orig_bias = mod.bias

    assert mod.cpu_resident is True
    assert mod.release_cpu_weights() is True
    assert mod.cpu_resident is False

    for name in ('qweight', 'scales', 'qzeros'):
        p = getattr(mod, name)
        assert p.is_meta
        assert p.requires_grad is False
        assert p.weight_loader is orig_loader
        assert p._weight_type == name

    # Bias stays untouched.
    assert mod.bias is orig_bias
    assert not mod.bias.is_meta

    # Idempotent on second call.
    assert mod.release_cpu_weights() is False

    # sleep_wakeup points users to LMDEPLOY_TM_KEEP_CPU_WEIGHTS=1.
    with pytest.raises(RuntimeError, match='LMDEPLOY_TM_KEEP_CPU_WEIGHTS=1'):
        mod.sleep_wakeup()


def test_release_cpu_weights_noop_when_not_cpu_resident_or_meta():
    non_resident = _DummyTmLinear(cpu_resident=False)
    orig_qw = non_resident.qweight
    assert non_resident.release_cpu_weights() is False
    assert non_resident.qweight is orig_qw

    already_meta = _DummyTmLinear(cpu_resident=True, meta=True)
    assert already_meta.release_cpu_weights() is False


# ---------------------------------------------------------------------------
# BaseModelAgent._tune_tm_kernels & _release_tm_cpu_weights
# ---------------------------------------------------------------------------


def _make_agent(main_mods, spec_mods=None, *, max_prefill=16, max_batches=8, rank=0, is_sleeping=False):
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank = rank
    agent.device = 'cpu'
    agent.state = SimpleNamespace(is_sleeping=is_sleeping)
    agent.cache_config = SimpleNamespace(max_prefill_token_num=max_prefill, max_batches=max_batches)
    agent.patched_model = SimpleNamespace(get_model=lambda: SimpleNamespace(modules=lambda: iter(main_mods)))
    agent.spec_agent = SimpleNamespace(
        get_model=lambda: None if spec_mods is None else SimpleNamespace(modules=lambda: iter(spec_mods)))
    syncs = {'stream': 0}
    agent.stream = SimpleNamespace(synchronize=lambda: syncs.__setitem__('stream', syncs['stream'] + 1))
    return agent, syncs


def test_tune_tm_kernels_noop_for_non_tm_and_when_disabled(monkeypatch):
    monkeypatch.delenv('LMDEPLOY_TM_TUNE', raising=False)
    monkeypatch.delenv('TM_GEMM_IMPORT', raising=False)
    monkeypatch.delenv('TM_GEMM_EXPORT', raising=False)
    monkeypatch.delenv('TM_GEMM_TUNE_CACHE', raising=False)

    # Non-TM model returns immediately without reading env or syncing.
    called = {'env': 0, 'cuda_sync': 0}
    monkeypatch.setattr(envs, 'tm_tune_enabled', lambda: called.__setitem__('env', called['env'] + 1) or True)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: called.__setitem__('cuda_sync', called['cuda_sync'] + 1))
    agent, syncs = _make_agent([torch.nn.Linear(4, 4)])
    agent._tune_tm_kernels()
    assert called == {'env': 0, 'cuda_sync': 0}
    assert syncs['stream'] == 0

    # Disabled via LMDEPLOY_TM_TUNE=0 skips tm_tune_targets completely.
    monkeypatch.undo()
    monkeypatch.setenv('LMDEPLOY_TM_TUNE', '0')
    tm_mod_obj = SimpleNamespace(
        sleep_release=lambda *a, **kw: None,
        impl=SimpleNamespace(tm_tune_targets=lambda: (_ for _ in ()).throw(AssertionError('should not tune'))),
    )
    agent, syncs = _make_agent([tm_mod_obj])
    agent._tune_tm_kernels()
    assert syncs['stream'] == 0


def test_tune_tm_kernels_dedup_moe_and_export(monkeypatch, tmp_path):
    monkeypatch.delenv('LMDEPLOY_TM_TUNE', raising=False)
    monkeypatch.delenv('TM_GEMM_IMPORT', raising=False)
    monkeypatch.delenv('TM_GEMM_EXPORT', raising=False)
    cache_file = tmp_path / 'sub' / 'tune.cache'
    monkeypatch.setenv('TM_GEMM_TUNE_CACHE', str(cache_file))

    calls = []
    measure_flags = []
    exported = []

    class _FakeLinear:
        device = torch.device('cpu')

        def tune(self, x, weight, *, offsets=None, indices=None):
            assert x.is_contiguous()
            calls.append((weight, tuple(x.shape), x.dtype, None if offsets is None else offsets.tolist(),
                          None if indices is None else (tuple(indices.shape), int(indices.max()))))
            return 'plan', None, None

        def set_measure(self, measure):
            measure_flags.append(measure)

        def export_records(self, path):
            with open(path, 'wb') as f:
                f.write(b'records')
            exported.append(path)
            return len(calls)

        def import_records(self, path):
            raise AssertionError('cache does not exist yet')

    linear = _FakeLinear()
    cleared = []

    def _make_mod(name, target):
        impl = SimpleNamespace(
            tm_tune_targets=lambda t=target: [t],
            clear_exec_plan_cache=lambda n=name: cleared.append(n),
        )
        return SimpleNamespace(sleep_release=lambda *a, **kw: None, impl=impl)

    dense_t1 = {
        'kind': 'dense', 'linear': linear, 'weight': 'w_dense', 'k': 8, 'n': 16,
        'dtype': torch.float16, 'key': ('dense', 'w4a16', 8, 16, 128, None, 'torch.float16'),
    }
    dense_t2 = dict(dense_t1, weight='w_dense_dup')
    moe_idx = {
        'kind': 'moe', 'linear': linear, 'weight': 'w_moe_idx', 'k': 8, 'n': 16,
        'num_experts': 4, 'top_k': 2, 'ep': 2, 'indexed': True,
        'dtype': torch.float16, 'key': ('moe', 'w13', 8, 16, 4, 2, 2, True),
    }
    moe_plain = {
        'kind': 'moe', 'linear': linear, 'weight': 'w_moe_plain', 'k': 8, 'n': 16,
        'num_experts': 4, 'top_k': 2, 'ep': 1, 'indexed': False,
        'dtype': torch.float16, 'key': ('moe', 'w2', 8, 16, 4, 2, 1, False),
    }

    # max_m floors at 64 -> buckets [1, 2, 4, 8, 16, 32, 64] (7 buckets).
    agent, syncs = _make_agent([
        _make_mod('d1', dense_t1),
        _make_mod('d2', dense_t2),
        _make_mod('m1', moe_idx),
        _make_mod('m2', moe_plain),
    ], max_prefill=4, max_batches=4)
    agent._tune_tm_kernels()

    assert [c[0] for c in calls if c[0] == 'w_dense'] == ['w_dense'] * 7
    assert not any(c[0] == 'w_dense_dup' for c in calls)
    # Check indexed MoE with ep=2 at m=8: slots=16, eff_slots=8, offsets=[0, 2, 4, 6, 8].
    m8_idx = [c for c in calls if c[0] == 'w_moe_idx' and c[1] == (8, 8)]
    assert len(m8_idx) == 1
    assert m8_idx[0][3] == [0, 2, 4, 6, 8]
    assert m8_idx[0][4] == ((16, ), 7)
    # Check non-indexed MoE at m=8: slots=16, x shape (16, 8), offsets=[0, 4, 8, 12, 16].
    m8_plain = [c for c in calls if c[0] == 'w_moe_plain' and c[1] == (16, 8)]
    assert len(m8_plain) == 1
    assert m8_plain[0][3] == [0, 4, 8, 12, 16]
    assert m8_plain[0][4] is None

    assert measure_flags == [False]
    # All impls (including deduplicated d2) had their exec plan cache cleared.
    assert set(cleared) == {'d1', 'd2', 'm1', 'm2'}
    assert syncs['stream'] == 1
    assert cache_file.read_bytes() == b'records'
    assert exported[0].startswith(f'{cache_file}.tmp.')


def test_tune_tm_kernels_imports_cache_and_skips_measure(monkeypatch, tmp_path):
    monkeypatch.delenv('LMDEPLOY_TM_TUNE', raising=False)
    monkeypatch.delenv('TM_GEMM_IMPORT', raising=False)
    monkeypatch.delenv('TM_GEMM_EXPORT', raising=False)
    cache_file = tmp_path / 'existing.cache'
    cache_file.write_bytes(b'cached')
    monkeypatch.setenv('TM_GEMM_TUNE_CACHE', str(cache_file))

    events = []

    class _FakeLinear:
        device = torch.device('cpu')

        def import_records(self, path):
            events.append(('import', path))
            return 12

        def set_measure(self, measure):
            events.append(('set_measure', measure))

        def tune(self, *a, **kw):
            raise AssertionError('should not measure when cache imported')

        def export_records(self, path):
            raise AssertionError('should not overwrite imported cache')

    target = {
        'kind': 'dense', 'linear': _FakeLinear(), 'weight': 'w', 'k': 8, 'n': 16,
        'dtype': torch.float16, 'key': ('dense', 8, 16),
    }
    impl = SimpleNamespace(tm_tune_targets=lambda: [target], clear_exec_plan_cache=lambda: events.append('clear'))
    mod = SimpleNamespace(sleep_release=lambda *a, **kw: None, impl=impl)
    agent, syncs = _make_agent([mod])
    agent._tune_tm_kernels()

    assert events == [('import', str(cache_file)), ('set_measure', False), 'clear']
    assert syncs['stream'] == 0


def test_release_tm_cpu_weights_behavior(monkeypatch):
    monkeypatch.delenv('LMDEPLOY_TM_KEEP_CPU_WEIGHTS', raising=False)
    events = []
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: events.append('sync'))

    def _make_mod(name, resident=True):
        m = SimpleNamespace(cpu_resident=resident)

        def _release():
            events.append(('release', name))
            if not m.cpu_resident:
                return False
            m.cpu_resident = False
            return True

        m.release_cpu_weights = _release
        return m

    # Non-TM model: zero syncs.
    agent, _ = _make_agent([torch.nn.Linear(4, 4)])
    assert agent._release_tm_cpu_weights() == 0
    assert events == []

    # Multiple CPU-resident modules (main + spec): sync once before releasing all.
    m1, m2, m3 = _make_mod('m1', True), _make_mod('m2', False), _make_mod('m3', True)
    agent, _ = _make_agent([m1, m2], [m3])
    assert agent._release_tm_cpu_weights() == 2
    assert events == ['sync', ('release', 'm1'), ('release', 'm3')]

    # Second call: all released -> zero syncs.
    events.clear()
    assert agent._release_tm_cpu_weights() == 0
    assert events == []

    # LMDEPLOY_TM_KEEP_CPU_WEIGHTS=1 -> no-op, zero syncs.
    monkeypatch.setenv('LMDEPLOY_TM_KEEP_CPU_WEIGHTS', '1')
    m4 = _make_mod('m4', True)
    agent, _ = _make_agent([m4])
    assert agent._release_tm_cpu_weights() == 0
    assert events == []
    assert m4.cpu_resident is True

    # Sleeping -> no-op, zero syncs.
    monkeypatch.delenv('LMDEPLOY_TM_KEEP_CPU_WEIGHTS', raising=False)
    m5 = _make_mod('m5', True)
    agent, _ = _make_agent([m5], is_sleeping=True)
    assert agent._release_tm_cpu_weights() == 0
    assert events == []
    assert m5.cpu_resident is True
