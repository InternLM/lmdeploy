# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Unit tests for merged TmQuantLinear GEMM, ExecPlan cache, and CPU release."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import lmdeploy.pytorch.backends.cuda.tm_quant_modules as tqm
import lmdeploy.pytorch.nn.linear.base as linear_base
import lmdeploy.pytorch.nn.linear.tm_quant as tm_quant_module
import lmdeploy.pytorch.nn.linear.utils as linear_utils
from lmdeploy.pytorch.config import TPMode
from lmdeploy.pytorch.nn.linear.tm_quant import MergedTmQuantLinear, QKVTmQuantLinear, TmQuantLinear


class _FakeWeight:

    def __init__(self, weight, scales, global_scale, plan):
        self.weight = weight.clone()
        self.scales = scales.clone() if scales is not None else None
        self.global_scale = global_scale.clone() if global_scale is not None else None
        self.plan = plan
        self.closed = False

    def close(self):
        self.closed = True


class _FakeStream:

    def __init__(self, stream_id: int = 1):
        self.cuda_stream = stream_id
        self.sync_count = 0

    def synchronize(self):
        self.sync_count += 1


class _FakeEvent:

    def __init__(self):
        self.recorded_on = None
        self.waited_on: list[int] = []
        self.done = False

    def record(self, stream):
        self.recorded_on = stream.cuda_stream

    def query(self):
        return self.done

    def wait(self, stream):
        self.waited_on.append(stream.cuda_stream)


class _FakeLinear:
    """CPU stand-in for ``lmdeploy.turbomind.linear.Linear``."""

    device = torch.device('cpu')

    def __init__(self, lane: str, fp8_block_out: int | None = None, compute_dtype: torch.dtype | None = None,
                 constraints: tuple[tuple[int, int], tuple[int, int]] | None = None,
                 return_none_plan: bool = False):
        self.lane = lane
        self.fp8_block_out = fp8_block_out
        self.compute_dtype = compute_dtype or (torch.float16 if lane == 'nvfp4' else torch.bfloat16)
        self.constraints = constraints if constraints is not None else ((1, 1), (16, 8))
        self.return_none_plan = return_none_plan
        self.prepare_calls: list[dict] = []
        self.exec_plan_calls: list[tuple[int, torch.dtype, int]] = []
        self.forward_calls: list[tuple[int, int, object]] = []
        self._plan_seq = 0

    def _activate(self):
        return nullcontext()

    def get_weight_plan(self, *, weight_format, dtype, input_dtype=None):
        if dtype != self.compute_dtype:
            raise NotImplementedError(f'unsupported dtype {dtype}')
        return SimpleNamespace(shape_constraints=self.constraints, _dtype=dtype, weight_format=weight_format)

    def prepare_weight(self, weight, *, plan, scales=None, global_scale=None):
        handle = _FakeWeight(weight, scales, global_scale, plan)
        self.prepare_calls.append({
            'weight_shape': tuple(weight.shape),
            'scales_shape': None if scales is None else tuple(scales.shape),
            'global_scale': None if global_scale is None else global_scale.clone(),
            'handle': handle,
        })
        return handle

    def get_exec_plan(self, x, weight):
        self.exec_plan_calls.append((x.shape[0], x.dtype, id(weight)))
        if self.return_none_plan:
            return None
        self._plan_seq += 1
        return ('plan', self._plan_seq, x.shape[0], x.dtype, id(weight))

    def _dequant(self, weight: _FakeWeight) -> torch.Tensor:
        if self.lane == 'ct_fp8':
            wf = weight.weight.float()
            sf = weight.scales.float()
            block_out = self.fp8_block_out if self.fp8_block_out is not None else 1
            if block_out > 1:
                expanded = sf.repeat_interleave(block_out, dim=0).repeat_interleave(128, dim=1)
                expanded = expanded[:wf.shape[0], :wf.shape[1]]
                return wf * expanded
            if sf.ndim == 1:
                sf = sf.unsqueeze(1)
            return wf * sf
        # nvfp4: unpack two 4-bit unsigned codes per byte, scale per 16 input values, divide by global_scale.
        lo = (weight.weight & 0xF).float()
        hi = ((weight.weight >> 4) & 0xF).float()
        codes = torch.stack((lo, hi), dim=-1).flatten(start_dim=-2)
        sf = weight.scales.float().repeat_interleave(16, dim=1)
        gs = weight.global_scale.float().reshape(1) if weight.global_scale is not None else torch.ones(1)
        return (codes * sf) / gs

    def __call__(self, x, weight, *, exec_plan=None):
        self.forward_calls.append((x.shape[0], id(weight), exec_plan))
        w_dense = self._dequant(weight)
        out = (x.float() @ w_dense.T).to(x.dtype)
        return out, None


def _patch_cuda_and_channel(monkeypatch, fake_linear: _FakeLinear):
    stream = _FakeStream(42)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: stream)
    monkeypatch.setattr(torch.cuda, 'Event', _FakeEvent)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    monkeypatch.setattr(torch.cuda, 'device', lambda dev: nullcontext())
    monkeypatch.setattr(
        tqm,
        '_load_turbomind_channel',
        lambda lane: ((lambda: fake_linear, lambda **kw: kw), None),
    )
    return stream


def _make_fp8_per_channel(shard_ns: list[int], k: int, *, scale_1d: bool = False):
    weights = []
    scales = []
    for n in shard_ns:
        w = (torch.randn(n, k) * 0.25).to(torch.float8_e4m3fn)
        s = (torch.rand(n) * 0.1 + 0.05).bfloat16()
        if not scale_1d:
            s = s.unsqueeze(1)
        weights.append(w)
        scales.append(s)
    return weights, scales


def _make_fp8_blocked(shard_ns: list[int], k: int, block_out: int = 128):
    weights = []
    scales = []
    k_blocks = (k + 127) // 128
    for n in shard_ns:
        w = (torch.randn(n, k) * 0.25).to(torch.float8_e4m3fn)
        n_blocks = (n + block_out - 1) // block_out
        s = (torch.rand(n_blocks, k_blocks) * 0.1 + 0.05).bfloat16()
        weights.append(w)
        scales.append(s)
    return weights, scales


def _make_nvfp4(shard_ns: list[int], k: int, gs_values: list[float | None]):
    weights = []
    scales = []
    global_scales = []
    for n, gs in zip(shard_ns, gs_values, strict=True):
        w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
        s = (torch.rand(n, k // 16) * 0.5 + 0.1).to(torch.float8_e4m3fn)
        weights.append(w)
        scales.append(s)
        global_scales.append(None if gs is None else torch.tensor([gs], dtype=torch.float32))
    return weights, scales, global_scales


def _run_unmerged(monkeypatch, impl_kwargs: dict, fake_kwargs: dict, weights, scales, global_scales, x, biases):
    fake = _FakeLinear(**fake_kwargs)
    _patch_cuda_and_channel(monkeypatch, fake)
    impl = tqm.TurbomindQuantLinearImpl(**impl_kwargs)
    monkeypatch.setattr(impl, '_can_merge_shards', lambda *args: False)
    impl.update_weights(weights, scales, global_scales)
    assert impl._merged_shards is False
    assert len(impl._weights) == len(weights)
    return impl.forward(x, biases=biases), impl


@pytest.mark.parametrize('shard_ns', [[64, 64], [128, 64, 64]])
@pytest.mark.parametrize('scale_1d', [False, True])
def test_ct_fp8_per_channel_merges_and_matches_unmerged(monkeypatch, shard_ns, scale_1d):
    torch.manual_seed(0)
    k = 128
    total_n = sum(shard_ns)
    weights, scales = _make_fp8_per_channel(shard_ns, k, scale_1d=scale_1d)
    x = torch.randn(4, k, dtype=torch.bfloat16)

    bias_cases = [
        None,
        [None] * len(shard_ns),
        [torch.randn(n, dtype=torch.bfloat16) for n in shard_ns],
        [torch.randn(shard_ns[0], dtype=torch.bfloat16), None] + (
            [torch.randn(shard_ns[2], dtype=torch.float32)] if len(shard_ns) == 3 else []
        ),
        [torch.randn(n, dtype=torch.float32 if i % 2 == 0 else torch.float16) for i, n in enumerate(shard_ns)],
    ]
    impl_kwargs = dict(in_features=k, out_features=total_n, lane='ct_fp8', fp8_block_out=1)
    fake_kwargs = dict(lane='ct_fp8', fp8_block_out=1)

    for biases in bias_cases:
        ref, _ = _run_unmerged(monkeypatch, impl_kwargs, fake_kwargs, weights, scales, None, x, biases)
        fake = _FakeLinear(**fake_kwargs)
        _patch_cuda_and_channel(monkeypatch, fake)
        impl = tqm.TurbomindQuantLinearImpl(**impl_kwargs)
        impl.update_weights(weights, scales)

        assert impl._merged_shards is True
        assert impl._merged_out_features == total_n
        assert len(impl._weights) == 1
        assert len(fake.prepare_calls) == 1
        assert fake.prepare_calls[0]['weight_shape'] == (total_n, k)

        out = impl.forward(x, biases=biases)
        assert len(fake.forward_calls) == 1
        assert torch.equal(out, ref)


def test_ct_fp8_per_channel_merged_3d_input_and_bad_bias_count(monkeypatch):
    torch.manual_seed(1)
    k, shard_ns = 128, [32, 64, 32]
    weights, scales = _make_fp8_per_channel(shard_ns, k)
    x = torch.randn(2, 3, k, dtype=torch.bfloat16)
    biases = [torch.randn(32, dtype=torch.bfloat16), None, torch.randn(32, dtype=torch.bfloat16)]

    impl_kwargs = dict(in_features=k, out_features=sum(shard_ns), lane='ct_fp8', fp8_block_out=1)
    fake_kwargs = dict(lane='ct_fp8', fp8_block_out=1)
    ref, _ = _run_unmerged(monkeypatch, impl_kwargs, fake_kwargs, weights, scales, None, x, biases)

    fake = _FakeLinear(**fake_kwargs)
    _patch_cuda_and_channel(monkeypatch, fake)
    impl = tqm.TurbomindQuantLinearImpl(**impl_kwargs)
    impl.update_weights(weights, scales)
    out = impl.forward(x, biases=biases)
    assert out.shape == (2, 3, sum(shard_ns))
    assert torch.equal(out, ref)

    with pytest.raises(ValueError):
        impl.forward(x, biases=[torch.randn(sum(shard_ns), dtype=torch.bfloat16)])


@pytest.mark.parametrize('shard_ns', [[128, 128], [256, 128, 128]])
def test_ct_fp8_blocked_aligned_merges(monkeypatch, shard_ns):
    torch.manual_seed(2)
    k = 256
    total_n = sum(shard_ns)
    weights, scales = _make_fp8_blocked(shard_ns, k)
    x = torch.randn(3, k, dtype=torch.bfloat16)
    biases = [torch.randn(n, dtype=torch.bfloat16) for n in shard_ns]

    impl_kwargs = dict(in_features=k, out_features=total_n, lane='ct_fp8', fp8_block_out=128)
    fake_kwargs = dict(lane='ct_fp8', fp8_block_out=128)
    ref, _ = _run_unmerged(monkeypatch, impl_kwargs, fake_kwargs, weights, scales, None, x, biases)

    fake = _FakeLinear(**fake_kwargs)
    _patch_cuda_and_channel(monkeypatch, fake)
    impl = tqm.TurbomindQuantLinearImpl(**impl_kwargs)
    impl.update_weights(weights, scales)

    assert impl._merged_shards is True
    assert len(impl._weights) == 1
    assert len(fake.prepare_calls) == 1
    assert fake.prepare_calls[0]['weight_shape'] == (total_n, k)
    assert fake.prepare_calls[0]['scales_shape'] == (total_n // 128, k // 128)

    out = impl.forward(x, biases=biases)
    assert len(fake.forward_calls) == 1
    assert torch.equal(out, ref)


@pytest.mark.parametrize('shard_ns', [[192, 64], [128, 192], [200, 128]])
def test_ct_fp8_blocked_unaligned_stays_unmerged(monkeypatch, shard_ns):
    torch.manual_seed(3)
    k = 256
    total_n = sum(shard_ns)
    weights, scales = _make_fp8_blocked(shard_ns, k)
    x = torch.randn(2, k, dtype=torch.bfloat16)

    fake = _FakeLinear(lane='ct_fp8', fp8_block_out=128)
    _patch_cuda_and_channel(monkeypatch, fake)
    impl = tqm.TurbomindQuantLinearImpl(k, total_n, 'ct_fp8', fp8_block_out=128)
    impl.update_weights(weights, scales)

    assert impl._merged_shards is False
    assert impl._merged_out_features == 0
    assert len(impl._weights) == len(shard_ns)
    assert len(fake.prepare_calls) == len(shard_ns)

    out = impl.forward(x)
    assert len(fake.forward_calls) == len(shard_ns)
    assert out.shape == (1, 2, total_n)


@pytest.mark.parametrize('gs_values', [[4.0, 4.0, 4.0], [1.0, 1.0 + 1e-6, 1.0]])
def test_nvfp4_equal_global_scales_merge_and_respect_logical_k_constraints(monkeypatch, gs_values):
    torch.manual_seed(4)
    k = 128  # packed width is 64; SM90-like min_k=128 must compare logical K, not packed width.
    shard_ns = [128, 64, 64]
    total_n = sum(shard_ns)
    weights, scales, global_scales = _make_nvfp4(shard_ns, k, gs_values)
    x = torch.randn(3, k, dtype=torch.float16)
    biases = [torch.randn(128, dtype=torch.float16), None, torch.randn(64, dtype=torch.float16)]

    constraints = ((128, 64), (64, 64))
    impl_kwargs = dict(in_features=k, out_features=total_n, lane='nvfp4')
    fake_kwargs = dict(lane='nvfp4', compute_dtype=torch.float16, constraints=constraints)
    ref, _ = _run_unmerged(monkeypatch, impl_kwargs, fake_kwargs, weights, scales, global_scales, x, biases)

    fake = _FakeLinear(**fake_kwargs)
    _patch_cuda_and_channel(monkeypatch, fake)
    impl = tqm.TurbomindQuantLinearImpl(**impl_kwargs)
    impl.update_weights(weights, scales, global_scales)

    assert impl._merged_shards is True
    assert len(impl._weights) == 1
    assert len(fake.prepare_calls) == 1
    assert fake.prepare_calls[0]['weight_shape'] == (total_n, k // 2)
    assert fake.prepare_calls[0]['scales_shape'] == (total_n, k // 16)
    assert torch.equal(fake.prepare_calls[0]['global_scale'], global_scales[0])

    out = impl.forward(x, biases=biases)
    assert len(fake.forward_calls) == 1
    assert torch.equal(out, ref)


@pytest.mark.parametrize('gs_values', [
    [4.5, 8.0],
    [1.0, 1.0 + 1e-4],
    [3.0, None],
    [None, 3.0],
    [float('nan'), float('nan')],
])
def test_nvfp4_mismatched_or_mixed_global_scales_stay_unmerged(monkeypatch, gs_values):
    torch.manual_seed(5)
    k = 128
    shard_ns = [64, 64]
    weights, scales, global_scales = _make_nvfp4(shard_ns, k, gs_values)

    fake = _FakeLinear(lane='nvfp4')
    _patch_cuda_and_channel(monkeypatch, fake)
    impl = tqm.TurbomindQuantLinearImpl(k, sum(shard_ns), 'nvfp4')
    impl.update_weights(weights, scales, global_scales)

    assert impl._merged_shards is False
    assert len(impl._weights) == 2
    assert len(fake.prepare_calls) == 2


def test_single_shard_and_incompatible_shapes_or_dtypes_stay_unmerged(monkeypatch):
    k = 128
    w, s = _make_fp8_per_channel([64], k)
    fake = _FakeLinear(lane='ct_fp8', fp8_block_out=1)
    _patch_cuda_and_channel(monkeypatch, fake)
    impl = tqm.TurbomindQuantLinearImpl(k, 64, 'ct_fp8', fp8_block_out=1)
    impl.update_weights(w, s)
    assert impl._merged_shards is False
    assert len(impl._weights) == 1

    # Mismatched scale dtype prevents merging.
    w2, s2 = _make_fp8_per_channel([64, 64], k)
    s2[1] = s2[1].float()
    impl2 = tqm.TurbomindQuantLinearImpl(k, 128, 'ct_fp8', fp8_block_out=1)
    impl2.update_weights(w2, s2)
    assert impl2._merged_shards is False
    assert len(impl2._weights) == 2

    # Mismatched scale shape[1] in blocked FP8 prevents merging.
    wb, sb = _make_fp8_blocked([128, 128], 256)
    sb[1] = torch.ones(1, 3, dtype=torch.bfloat16)
    fake_b = _FakeLinear(lane='ct_fp8', fp8_block_out=128)
    _patch_cuda_and_channel(monkeypatch, fake_b)
    impl_b = tqm.TurbomindQuantLinearImpl(256, 256, 'ct_fp8', fp8_block_out=128)
    impl_b.update_weights(wb, sb)
    assert impl_b._merged_shards is False
    assert len(impl_b._weights) == 2

    # Mismatched weight in_dim prevents merging.
    wm = [torch.zeros(64, 128, dtype=torch.float8_e4m3fn), torch.zeros(64, 256, dtype=torch.float8_e4m3fn)]
    sm = [torch.ones(64, 1, dtype=torch.bfloat16), torch.ones(64, 1, dtype=torch.bfloat16)]
    _patch_cuda_and_channel(monkeypatch, _FakeLinear(lane='ct_fp8', fp8_block_out=1))
    impl_m = tqm.TurbomindQuantLinearImpl(128, 128, 'ct_fp8', fp8_block_out=1)
    impl_m.update_weights(wm, sm)
    assert impl_m._merged_shards is False
    assert len(impl_m._weights) == 2

    # Plan shape constraint rejection on merged N prevents merging.
    wc, sc = _make_fp8_per_channel([64, 64], 128)
    fake_c = _FakeLinear(lane='ct_fp8', fp8_block_out=1, constraints=((1, 256), (16, 8)))
    _patch_cuda_and_channel(monkeypatch, fake_c)
    impl_c = tqm.TurbomindQuantLinearImpl(128, 128, 'ct_fp8', fp8_block_out=1)
    impl_c.update_weights(wc, sc)
    assert impl_c._merged_shards is False


def test_exec_plan_cache_hit_miss_clear_version_and_bound(monkeypatch):
    k = 128
    shard_ns = [64, 64]
    weights, scales = _make_fp8_per_channel(shard_ns, k)
    fake = _FakeLinear(lane='ct_fp8', fp8_block_out=1)
    _patch_cuda_and_channel(monkeypatch, fake)
    impl = tqm.TurbomindQuantLinearImpl(k, sum(shard_ns), 'ct_fp8', fp8_block_out=1)
    impl.update_weights(weights, scales)
    v1 = impl._weight_version
    assert v1 == 1

    x4 = torch.randn(4, k, dtype=torch.bfloat16)
    x8 = torch.randn(8, k, dtype=torch.bfloat16)
    impl.forward(x4)
    impl.forward(x4)
    assert len(fake.exec_plan_calls) == 1
    assert (0, 4, torch.bfloat16, v1) in impl._exec_plan_cache

    impl.forward(x8)
    assert len(fake.exec_plan_calls) == 2
    impl.forward(x8)
    assert len(fake.exec_plan_calls) == 2

    impl.clear_exec_plan_cache()
    assert impl._exec_plan_cache == {}
    impl.forward(x4)
    assert len(fake.exec_plan_calls) == 3

    # update_weights clears cache and bumps _weight_version.
    impl.update_weights(weights, scales)
    assert impl._weight_version == v1 + 1
    assert impl._exec_plan_cache == {}
    impl.forward(x4)
    assert len(fake.exec_plan_calls) == 4

    # Bounded to _EXEC_PLAN_CACHE_MAX_SIZE (2048).
    assert tqm._EXEC_PLAN_CACHE_MAX_SIZE == 2048
    impl.clear_exec_plan_cache()
    monkeypatch.setattr(tqm, '_EXEC_PLAN_CACHE_MAX_SIZE', 4)
    for m in range(1, 8):
        impl.forward(torch.zeros(m, k, dtype=torch.bfloat16))
    assert len(impl._exec_plan_cache) == 4
    assert (0, 1, torch.bfloat16, impl._weight_version) not in impl._exec_plan_cache
    assert (0, 7, torch.bfloat16, impl._weight_version) in impl._exec_plan_cache

    # sleep_release clears cache and resets merged state.
    impl.sleep_release(retire_sync=False)
    assert impl._exec_plan_cache == {}
    assert impl._merged_shards is False


def test_exec_plan_cache_handles_none_plan(monkeypatch):
    k = 128
    weights, scales = _make_fp8_per_channel([64], k)
    fake = _FakeLinear(lane='ct_fp8', fp8_block_out=1, return_none_plan=True)
    _patch_cuda_and_channel(monkeypatch, fake)
    impl = tqm.TurbomindQuantLinearImpl(k, 64, 'ct_fp8', fp8_block_out=1)
    impl.update_weights(weights, scales)

    x = torch.zeros(2, k, dtype=torch.bfloat16)
    impl.forward(x)
    impl.forward(x)
    assert len(fake.exec_plan_calls) == 1
    assert impl._exec_plan_cache[(0, 2, torch.bfloat16, impl._weight_version)] is None


def test_tm_tune_targets_merged_unmerged_and_released(monkeypatch):
    k = 128
    shard_ns = [128, 64, 64]
    total_n = sum(shard_ns)

    # Merged NVFP4 -> 1 target.
    fake = _FakeLinear(lane='nvfp4', compute_dtype=torch.float16)
    _patch_cuda_and_channel(monkeypatch, fake)
    impl = tqm.TurbomindQuantLinearImpl(k, total_n, 'nvfp4')
    assert impl.tm_tune_targets() == []

    w, s, gs = _make_nvfp4(shard_ns, k, [2.0, 2.0, 2.0])
    impl.update_weights(w, s, gs)
    targets = impl.tm_tune_targets()
    assert len(targets) == 1
    assert targets[0] == {
        'kind': 'dense',
        'linear': fake,
        'weight': impl._weights[0],
        'k': k,
        'n': total_n,
        'dtype': torch.float16,
        'key': ('dense', 'nvfp4', None, False, k, total_n, 'torch.float16'),
    }

    # Unmerged NVFP4 -> 3 targets with per-shard n.
    w2, s2, gs2 = _make_nvfp4(shard_ns, k, [2.0, 4.0, 8.0])
    impl.update_weights(w2, s2, gs2)
    targets = impl.tm_tune_targets()
    assert len(targets) == 3
    for idx, (target, n) in enumerate(zip(targets, shard_ns, strict=True)):
        assert target == {
            'kind': 'dense',
            'linear': fake,
            'weight': impl._weights[idx],
            'k': k,
            'n': n,
            'dtype': torch.float16,
            'key': ('dense', 'nvfp4', None, False, k, n, 'torch.float16'),
        }

    # Missing linear -> empty.
    saved_linear = impl._linear
    impl._linear = None
    assert impl.tm_tune_targets() == []
    impl._linear = saved_linear

    # Released -> empty.
    impl.sleep_release(retire_sync=False)
    assert impl.tm_tune_targets() == []

    # CT-FP8 dynamic_input and fp8_block_out reflected in key.
    fake_fp8 = _FakeLinear(lane='ct_fp8', fp8_block_out=128)
    _patch_cuda_and_channel(monkeypatch, fake_fp8)
    impl_fp8 = tqm.TurbomindQuantLinearImpl(256, 256, 'ct_fp8', fp8_block_out=128, dynamic_input=True)
    wf, sf = _make_fp8_blocked([128, 128], 256)
    impl_fp8.update_weights(wf, sf)
    fp8_targets = impl_fp8.tm_tune_targets()
    assert len(fp8_targets) == 1
    assert fp8_targets[0]['key'] == ('dense', 'ct_fp8', 128, True, 256, 256, 'torch.bfloat16')


def _patch_single_rank_module_ctx(monkeypatch):
    class _StubImpl:

        def __init__(self):
            self.update_calls = 0
            self.sleep_calls = 0

        def update_weights(self, *args, **kwargs):
            self.update_calls += 1

        def sleep_release(self, retire_sync: bool = True):
            self.sleep_calls += 1

    class _FakeDistManager:

        def current_config(self):
            return SimpleNamespace(get_tp_by_layer=lambda layer_type: (1, TPMode.DEFAULT))

        def current_context(self):
            return SimpleNamespace(dist_config=SimpleNamespace(mlp_tp=1, attn_tp=1))

    for mod in (linear_base, linear_utils):
        monkeypatch.setattr(mod, 'get_tp_world_rank', lambda layer_type=None: (1, 0))
    monkeypatch.setattr(linear_base, 'get_dist_manager', _FakeDistManager)
    monkeypatch.setattr(linear_base, 'get_dist_group',
                        lambda layer_type='attn': SimpleNamespace(gpu_group=None, gpu_gather_group=None))
    monkeypatch.setattr(tm_quant_module.TmQuantLinear, '_build_impl', lambda self, device: _StubImpl())


@pytest.mark.parametrize('lane', ['nvfp4', 'ct_fp8'])
@pytest.mark.parametrize('cls_kind', ['plain', 'merged', 'qkv'])
def test_release_cpu_weights_and_sleep_wakeup_guards(monkeypatch, lane, cls_kind):
    _patch_single_rank_module_ctx(monkeypatch)
    if cls_kind == 'plain':
        mod = TmQuantLinear(256, 64, lane=lane, bias=True, device=torch.device('cpu'))
    elif cls_kind == 'merged':
        mod = MergedTmQuantLinear(256, [64, 64], lane=lane, bias=True, device=torch.device('cpu'))
    else:
        mod = QKVTmQuantLinear(256, 4, 2, 32, 32, lane=lane, bias=True, device=torch.device('cpu'))

    if lane == 'nvfp4':
        mod.weight_global_scale.data.fill_(2.0)
    mod.bias.data.fill_(1.25)

    # update_weights must NOT release CPU weights; level-1 sleep/wakeup still works.
    mod.update_weights()
    assert mod.cpu_resident is True
    mod.sleep_release(level=1, retire_sync=False)
    mod.sleep_wakeup()
    assert mod.impl.update_calls == 2

    orig_bias = mod.bias
    orig_bias_data = mod.bias.detach().clone()
    orig_meta = {}
    for name, param in mod.named_parameters(recurse=False):
        if name == 'bias':
            continue
        assert param.device.type == 'cpu'
        orig_meta[name] = (
            param.shape,
            param.dtype,
            getattr(param, 'weight_loader', None),
            getattr(param, 'weight_spliter', None),
            getattr(param, '_weight_type', None),
            getattr(param, '_tm_scale_block_out', None),
        )

    assert mod.release_cpu_weights() is True
    assert mod.cpu_resident is False
    assert mod.bias is orig_bias
    assert mod.bias.device.type == 'cpu'
    assert torch.equal(mod.bias, orig_bias_data)

    for name, (shape, dtype, loader, spliter, wtype, block_out) in orig_meta.items():
        param = getattr(mod, name)
        assert param.is_meta
        assert param.shape == shape
        assert param.dtype == dtype
        assert param.requires_grad is False
        assert getattr(param, 'weight_loader', None) is loader
        assert getattr(param, 'weight_spliter', None) is spliter
        assert getattr(param, '_weight_type', None) == wtype
        assert getattr(param, '_tm_scale_block_out', None) == block_out

    # Idempotent.
    assert mod.release_cpu_weights() is False

    # Wakeup after releasing CPU weights raises and names LMDEPLOY_TM_KEEP_CPU_WEIGHTS=1.
    with pytest.raises(RuntimeError, match='LMDEPLOY_TM_KEEP_CPU_WEIGHTS=1'):
        mod.sleep_wakeup()


def test_release_cpu_weights_skips_non_resident_and_meta_modules(monkeypatch):
    _patch_single_rank_module_ctx(monkeypatch)

    non_resident = TmQuantLinear(256, 64, lane='ct_fp8', bias=True, device=torch.device('cpu'), cpu_resident=False)
    assert non_resident.release_cpu_weights() is False
    assert non_resident.weight.device.type == 'cpu'
    assert non_resident.weight_scale.device.type == 'cpu'
    assert non_resident.cpu_resident is False

    meta_mod = TmQuantLinear(256, 64, lane='nvfp4', bias=False, device=torch.device('meta'), cpu_resident=True)
    assert meta_mod.weight_packed.is_meta
    assert meta_mod.release_cpu_weights() is False
    assert meta_mod.cpu_resident is True
    with pytest.raises(RuntimeError, match='LMDEPLOY_TM_KEEP_CPU_WEIGHTS=1'):
        meta_mod.sleep_wakeup()
