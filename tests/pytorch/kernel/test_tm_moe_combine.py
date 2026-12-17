# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Unit and CUDA-graph tests for ``tm_moe_combine`` and Wave-2 MoE helpers."""

import importlib.util
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

_HAS_CUDA_TRITON = torch.cuda.is_available() and importlib.util.find_spec('triton') is not None
cuda_triton_required = pytest.mark.skipif(not _HAS_CUDA_TRITON, reason='requires CUDA and triton')

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))


# ---------------------------------------------------------------------------
# CPU-only unit tests (import safety, contract, cache, release_cpu_weights)
# ---------------------------------------------------------------------------


def test_tm_moe_modules_cpu_import_safe_without_triton():
    """Importing ``tm_moe_modules`` must not eagerly import ``triton`` or the
    Triton MoE kernel modules."""
    code = (
        'import sys\n'
        'sys.modules["triton"] = None\n'
        'sys.modules["triton.language"] = None\n'
        'import lmdeploy.pytorch.backends.cuda.tm_moe_modules as m\n'
        'assert "lmdeploy.pytorch.kernels.cuda.moe.tm_moe_combine" not in sys.modules\n'
        'assert "lmdeploy.pytorch.kernels.cuda.moe.fused_moe" not in sys.modules\n'
        'assert hasattr(m, "blocked_route")\n'
        'assert hasattr(m, "TurbomindMoeW4A16Impl")\n'
        'assert hasattr(m, "TurbomindMoeMXFP4Impl")\n'
        'assert m._MOE_KERNELS is None\n'
    )
    env = dict(os.environ)
    env['PYTHONPATH'] = _REPO_ROOT + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    proc = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, timeout=60)
    assert proc.returncode == 0, f'stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}'


def test_release_cpu_weights_w4a16_and_mxfp4():
    """``release_cpu_weights`` replaces CPU-resident params with meta, preserves
    ``weight_loader``, clears ``_loaded_parts``, is idempotent, and
    ``sleep_wakeup`` hints ``LMDEPLOY_TM_KEEP_CPU_WEIGHTS=1``."""
    from torch import nn

    from lmdeploy.pytorch.nn.moe.tm_mxfp4 import FusedMoETmMXFP4, TmMoeMXFP4Weights
    from lmdeploy.pytorch.nn.moe.tm_w4a16 import FusedMoETmW4A16, TmMoeWeights

    # W4A16
    w4 = FusedMoETmW4A16.__new__(FusedMoETmW4A16)
    nn.Module.__init__(w4)
    w4.gate_up = TmMoeWeights(2, 8, 16, 8, 'gate_up', torch.device('cpu'))
    w4.down = TmMoeWeights(2, 16, 8, 8, 'down', torch.device('cpu'))
    w4.gate_up._loaded_parts = w4.gate_up._expected_keys()
    w4.down._loaded_parts = w4.down._expected_keys()
    assert w4.cpu_resident is True
    assert w4.release_cpu_weights() is True
    assert w4.cpu_resident is False
    for holder in (w4.gate_up, w4.down):
        assert holder.cpu_resident is False
        assert holder._loaded_parts == set()
        assert all(p.is_meta for p in holder.parameters())
        assert all(getattr(p, 'weight_loader', None) == holder.weight_loader for p in holder.parameters())
    # Idempotent no-op.
    assert w4.release_cpu_weights() is False
    with pytest.raises(RuntimeError, match='empty or meta.*LMDEPLOY_TM_KEEP_CPU_WEIGHTS=1'):
        w4.sleep_wakeup()

    # Meta-initialized W4A16 is a no-op.
    w4_meta = FusedMoETmW4A16.__new__(FusedMoETmW4A16)
    nn.Module.__init__(w4_meta)
    w4_meta.gate_up = TmMoeWeights(2, 8, 16, 8, 'gate_up', torch.device('meta'))
    w4_meta.down = TmMoeWeights(2, 16, 8, 8, 'down', torch.device('meta'))
    assert w4_meta.cpu_resident is False
    assert w4_meta.release_cpu_weights() is False

    # MXFP4 (with bias=True and bias=False).
    for with_bias in (True, False):
        mx = FusedMoETmMXFP4.__new__(FusedMoETmMXFP4)
        nn.Module.__init__(mx)
        mx.gate_up = TmMoeMXFP4Weights(2, 32, 64, with_bias, 'gate_up', torch.bfloat16, torch.device('cpu'))
        mx.down = TmMoeMXFP4Weights(2, 32, 32, with_bias, 'down', torch.bfloat16, torch.device('cpu'))
        mx.gate_up._loaded_parts = mx.gate_up._expected_keys()
        mx.down._loaded_parts = mx.down._expected_keys()
        assert mx.cpu_resident is True
        assert mx.release_cpu_weights() is True
        assert mx.cpu_resident is False
        for holder in (mx.gate_up, mx.down):
            assert holder.cpu_resident is False
            assert holder._loaded_parts == set()
            assert all(p.is_meta for p in holder.parameters())
            assert all(getattr(p, 'weight_loader', None) == holder.weight_loader for p in holder.parameters())
            if not with_bias:
                assert holder.bias is None
        assert mx.release_cpu_weights() is False
        with pytest.raises(RuntimeError, match='empty or meta.*LMDEPLOY_TM_KEEP_CPU_WEIGHTS=1'):
            mx.sleep_wakeup()


def test_impl_ep_tune_targets_and_exec_plan_cache(monkeypatch):
    """Verify ``ep`` wiring, ``tm_tune_targets`` schema, single-packed gate_up
    with split fallback, and bounded ExecPlan caching/invalidation."""
    import lmdeploy.pytorch.backends.cuda.tm_moe_modules as tm_mod

    with pytest.raises(ValueError, match='ep >= 1'):
        tm_mod.TurbomindMoeW4A16Impl(top_k=2, num_experts=4, hidden_dim=16, ffn_dim=16, group_size=16, ep=0)
    with pytest.raises(ValueError, match='ep >= 1'):
        tm_mod.TurbomindMoeMXFP4Impl(top_k=2, num_experts=4, hidden_dim=32, ffn_dim=32, group_size=32, ep=0)

    class FakeEvent:

        def record(self, stream=None):
            pass

        def query(self):
            return True

    class FakeHandle:

        def __init__(self, tag):
            self.tag = tag
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(torch.cuda, 'Event', FakeEvent)
    fake_stream = SimpleNamespace(cuda_stream=1, synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *a, **k: fake_stream)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a, **k: None)

    def _dummy_w4():
        return (
            torch.zeros(2, 16, 4, dtype=torch.int32),
            torch.zeros(2, 1, 32, dtype=torch.float16),
            torch.zeros(2, 1, 4, dtype=torch.int32),
            torch.zeros(2, 16, 2, dtype=torch.int32),
            torch.zeros(2, 1, 16, dtype=torch.float16),
            torch.zeros(2, 1, 2, dtype=torch.int32),
        )

    class FakeLinear:
        device = torch.device('cuda', 0)

        def __init__(self, *, allow_fused=False, fail_single_pack=False):
            self.allow_fused = allow_fused
            self.fail_single_pack = fail_single_pack
            self.prepared = []
            self.plan_calls = 0

        def get_weight_plan(self, **kwargs):
            return SimpleNamespace(shape_constraints=((1, 1), (1, 1)))

        def fuse_weight(self, *args, **kwargs):
            if not self.allow_fused:
                raise NotImplementedError
            h = FakeHandle('fused')
            self.prepared.append(('fused', h))
            return h

        def prepare_weight(self, weights, **kwargs):
            width = weights[0].shape[-1]
            if self.fail_single_pack and width == 4:
                raise NotImplementedError('no wide n')
            h = FakeHandle(f'w{width}')
            self.prepared.append((width, h))
            return h

        def get_exec_plan(self, x, weight, *, offsets, indices=None):
            self.plan_calls += 1
            return SimpleNamespace(id=self.plan_calls, weight=weight)

    required_keys = {'kind', 'linear', 'weight', 'k', 'n', 'num_experts', 'top_k', 'ep', 'indexed', 'dtype', 'key'}

    # 1. Single packed gate_up when fused SiLU is unsupported.
    lin_single = FakeLinear(allow_fused=False)
    monkeypatch.setattr(
        tm_mod,
        '_load_turbomind_channel',
        lambda: ((lambda: lin_single, lambda **kw: None, lambda **kw: None, FakeHandle), None),
    )
    impl = tm_mod.TurbomindMoeW4A16Impl(top_k=2, num_experts=4, hidden_dim=16, ffn_dim=16, group_size=16, ep=4)
    assert impl.tm_tune_targets() == []
    impl.update_weights(*_dummy_w4())
    assert impl._fused_silu is False
    assert impl._w13 is not None and impl._w_gate is None and impl._w_up is None and impl._w_down is not None
    assert [w for w, _ in lin_single.prepared] == [4, 2]
    targets_single = impl.tm_tune_targets()
    assert len(targets_single) == 2
    for t in targets_single:
        assert set(t.keys()) == required_keys
        assert t['kind'] == 'moe' and t['ep'] == 4 and t['num_experts'] == 4 and t['top_k'] == 2
        assert isinstance(t['key'], tuple)
        hash(t['key'])
    assert targets_single[0]['indexed'] is True and targets_single[0]['k'] == 16 and targets_single[0]['n'] == 32
    assert targets_single[0]['weight'] is impl._w13
    assert targets_single[1]['indexed'] is False and targets_single[1]['k'] == 16 and targets_single[1]['n'] == 16
    assert targets_single[1]['weight'] is impl._w_down

    # ExecPlan cache hit, clear, release invalidation, and bound eviction.
    x = torch.zeros(2, 16, dtype=torch.float16)
    offsets = torch.zeros(5, dtype=torch.int32)
    indices = torch.zeros(4, dtype=torch.int32)
    k0 = ('g13', 4, x.dtype, impl._weight_version)
    p1 = tm_mod._get_exec_plan(impl._exec_plan_cache, k0, lin_single, x, impl._w13, offsets=offsets, indices=indices)
    p2 = tm_mod._get_exec_plan(impl._exec_plan_cache, k0, lin_single, x, impl._w13, offsets=offsets, indices=indices)
    assert p1 is p2 and lin_single.plan_calls == 1
    impl.clear_exec_plan_cache()
    assert impl._exec_plan_cache == {}
    p3 = tm_mod._get_exec_plan(impl._exec_plan_cache, k0, lin_single, x, impl._w13, offsets=offsets, indices=indices)
    assert p3 is not p1 and lin_single.plan_calls == 2

    # Bounded to _EXEC_PLAN_CACHE_MAX_SIZE.
    for i in range(tm_mod._EXEC_PLAN_CACHE_MAX_SIZE + 5):
        tm_mod._get_exec_plan(impl._exec_plan_cache, ('k', i), lin_single, x, impl._w13, offsets=offsets)
    assert len(impl._exec_plan_cache) <= tm_mod._EXEC_PLAN_CACHE_MAX_SIZE

    v_before = impl._weight_version
    impl._release(retire_sync=False)
    assert impl._exec_plan_cache == {}
    assert impl._weight_version == v_before + 1
    assert impl.tm_tune_targets() == []

    # 2. Fallback to split gate/up when single-pack prepare_weight fails.
    lin_split = FakeLinear(allow_fused=False, fail_single_pack=True)
    monkeypatch.setattr(
        tm_mod,
        '_load_turbomind_channel',
        lambda: ((lambda: lin_split, lambda **kw: None, lambda **kw: None, FakeHandle), None),
    )
    impl_split = tm_mod.TurbomindMoeW4A16Impl(top_k=2, num_experts=4, hidden_dim=16, ffn_dim=16, group_size=16, ep=4)
    impl_split.update_weights(*_dummy_w4())
    assert impl_split._w13 is None and impl_split._w_gate is not None and impl_split._w_up is not None
    assert [w for w, _ in lin_split.prepared] == [2, 2, 2]
    targets_split = impl_split.tm_tune_targets()
    assert targets_split[0]['weight'] is impl_split._w_gate and targets_split[0]['n'] == 16
    assert targets_split[0]['key'] != targets_single[0]['key']

    # 3. Fused SiLU w13 key differs from plain single-packed w13 key.
    lin_fused = FakeLinear(allow_fused=True)
    monkeypatch.setattr(
        tm_mod,
        '_load_turbomind_channel',
        lambda: ((lambda: lin_fused, lambda **kw: None, lambda **kw: None, FakeHandle), None),
    )
    impl_fused = tm_mod.TurbomindMoeW4A16Impl(top_k=2, num_experts=4, hidden_dim=16, ffn_dim=16, group_size=16, ep=4)
    impl_fused.update_weights(*_dummy_w4())
    assert impl_fused._fused_silu is True and impl_fused._w13 is not None
    targets_fused = impl_fused.tm_tune_targets()
    assert targets_fused[0]['key'] != targets_single[0]['key']


def test_mxfp4_single_pack_and_need_slot_experts(monkeypatch):
    """MXFP4 packs gate_up as one handle when ``act_func`` is set, and only
    requests ``slot_experts`` when ``gate_up_bias`` is present (not for
    ``down_bias`` alone)."""
    import lmdeploy.pytorch.backends.cuda.tm_moe_modules as tm_mod

    class FakeEvent:

        def record(self, stream=None):
            pass

        def query(self):
            return True

    class FakeHandle:

        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class FakeLinear:
        device = torch.device('cuda', 0)

        def __init__(self):
            self.prepared_shapes = []

        def get_weight_plan(self, **kwargs):
            return SimpleNamespace(shape_constraints=((32, 32), (32, 32)))

        def prepare_weight(self, weights, **kwargs):
            self.prepared_shapes.append(tuple(weights[0].shape))
            return FakeHandle()

        def get_exec_plan(self, x, weight, *, offsets, indices=None):
            return SimpleNamespace()

        def forward_moe(self, x, weight, *, exec_plan, offsets, indices=None, out=None):
            slots = indices.shape[0] if indices is not None else x.shape[0]
            cols = 128 if indices is not None else 64
            res = torch.zeros(slots, cols, dtype=x.dtype, device=x.device)
            if out is not None:
                out.copy_(res[:, :out.shape[1]])
                return out, None
            return res, None

    monkeypatch.setattr(torch.cuda, 'Event', FakeEvent)
    fake_stream = SimpleNamespace(cuda_stream=1, synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *a, **k: fake_stream)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a, **k: None)

    lin = FakeLinear()
    monkeypatch.setattr(
        tm_mod,
        '_load_turbomind_channel',
        lambda: ((lambda: lin, lambda **kw: None, lambda **kw: None, FakeHandle), None),
    )

    impl = tm_mod.TurbomindMoeMXFP4Impl(
        top_k=2,
        num_experts=2,
        hidden_dim=64,
        ffn_dim=64,
        group_size=32,
        output_dtype=torch.bfloat16,
        act_func=lambda t: t[..., :64],
        ep=2,
    )
    impl.update_weights(
        torch.zeros(2, 128, 32, dtype=torch.uint8),
        torch.zeros(2, 128, 2, dtype=torch.uint8),
        None,
        torch.zeros(2, 64, 32, dtype=torch.uint8),
        torch.zeros(2, 64, 2, dtype=torch.uint8),
        None,
    )
    assert impl._fused_silu is False
    assert impl._w13 is not None and impl._w_gate is None and impl._w_up is None
    assert lin.prepared_shapes == [(128, 2, 16), (64, 2, 16)]

    # Distinct tune target keys from W4A16.
    targets = impl.tm_tune_targets()
    assert len(targets) == 2 and targets[0]['key'][1] == 'mxfp4' and targets[0]['ep'] == 2

    recorded_flags = []
    bias_calls = []

    def fake_route(topk_ids, num_experts, *, need_slot_experts=False):
        recorded_flags.append(need_slot_experts)
        m, k = topk_ids.shape
        return (
            torch.zeros(m * k, dtype=torch.int32),
            torch.zeros(num_experts + 1, dtype=torch.int32),
            torch.full((m, k), -1, dtype=torch.int32),
            torch.full((m * k, ), -1, dtype=torch.int32) if need_slot_experts else None,
        )

    def fake_combine(slot_out, inv_slots, topk_weights, **kwargs):
        return torch.zeros(inv_slots.shape[0], slot_out.shape[1], dtype=slot_out.dtype)

    def fake_add_bias(x, slot_experts, bias):
        bias_calls.append(slot_experts)

    monkeypatch.setattr(tm_mod, '_get_moe_kernels',
                        lambda: (lambda t: t[..., :64], None, fake_route, fake_combine, fake_add_bias))
    monkeypatch.setattr(impl, '_slot_experts', lambda *a, **k: (_ for _ in ()).throw(AssertionError('unused')))

    x = torch.zeros(3, 64, dtype=torch.bfloat16)
    w = torch.ones(3, 2)
    ids = torch.zeros(3, 2, dtype=torch.int64)

    impl.forward(x, w, ids)
    assert recorded_flags == [False] and bias_calls == []

    # Only down_bias set -> still does not request slot_experts.
    impl._down_bias = torch.zeros(2, 64, dtype=torch.bfloat16)
    impl.forward(x, w, ids)
    assert recorded_flags == [False, False] and bias_calls == []

    # gate_up_bias set -> requests slot_experts and calls in-place bias kernel.
    impl._gate_up_bias = torch.zeros(2, 128, dtype=torch.bfloat16)
    impl.forward(x, w, ids)
    assert recorded_flags == [False, False, True] and len(bias_calls) == 1 and bias_calls[0] is not None


# ---------------------------------------------------------------------------
# CUDA correctness and CUDA-graph tests
# ---------------------------------------------------------------------------


def _ref_combine(slot_out, inv_slots, topk_weights, *, bias=None, expert_ids=None, renormalize=False):
    """Pure-PyTorch FP32 reference for ``tm_moe_combine``."""
    num_tokens, top_k = inv_slots.shape
    hidden_dim = slot_out.shape[1]
    out = torch.zeros((num_tokens, hidden_dim), dtype=torch.float32, device=slot_out.device)
    weights = topk_weights.float()
    if renormalize:
        denom = weights.sum(dim=-1, keepdim=True)
        weights = torch.where(denom != 0.0, weights / denom, torch.zeros_like(weights))
    for t in range(num_tokens):
        for k in range(top_k):
            slot = int(inv_slots[t, k].item())
            if slot < 0:
                continue
            val = slot_out[slot].float()
            if bias is not None:
                eid = int(expert_ids[t, k].item())
                val = val + bias[eid].float()
            out[t] += val * weights[t, k]
    return out.to(slot_out.dtype)


@cuda_triton_required
@pytest.mark.parametrize('id_dtype', [torch.int32, torch.int64])
@pytest.mark.parametrize('num_experts,top_k,num_tokens', [
    (8, 2, 16),
    (1, 3, 7),
    (4, 6, 12),
    (32, 8, 64),
    (16, 4, 0),
])
@pytest.mark.parametrize('non_contiguous', [False, True])
@pytest.mark.parametrize('need_slot_experts', [False, True])
@torch.inference_mode()
def test_tm_blocked_route_matches_blocked_route(id_dtype, num_experts, top_k, num_tokens, non_contiguous,
                                                need_slot_experts):
    from lmdeploy.pytorch.backends.cuda.tm_moe_modules import blocked_route
    from lmdeploy.pytorch.kernels.cuda.moe.tm_moe_combine import tm_blocked_route

    gen = torch.Generator().manual_seed(101 + num_experts * 7 + top_k)
    raw = torch.randint(-3, num_experts + 4, (num_tokens, top_k), generator=gen, dtype=id_dtype)
    if num_tokens > 0 and id_dtype == torch.int64:
        # Large int64 values that would wrap to 0 if truncated before compare.
        raw[0, 0] = 1 << 40
        if top_k > 1:
            raw[0, 1] = -(1 << 40)
    topk_ids = raw.cuda()
    if non_contiguous and num_tokens > 0:
        topk_ids = topk_ids.t().contiguous().t()

    indices, offsets, inv_slots, slot_experts = tm_blocked_route(
        topk_ids, num_experts, need_slot_experts=need_slot_experts)

    assert indices.dtype == torch.int32 and indices.shape == (num_tokens * top_k, )
    assert offsets.dtype == torch.int32 and offsets.shape == (num_experts + 1, )
    assert inv_slots.dtype == torch.int32 and inv_slots.shape == (num_tokens, top_k) and inv_slots.is_contiguous()
    if need_slot_experts:
        assert slot_experts is not None and slot_experts.dtype == torch.int32
        assert slot_experts.shape == (num_tokens * top_k, )
    else:
        assert slot_experts is None

    if num_tokens == 0:
        assert torch.equal(offsets.cpu(), torch.zeros(num_experts + 1, dtype=torch.int32))
        return

    _, ref_offsets, _, ref_valid = blocked_route(topk_ids.contiguous(), num_experts)
    assert torch.equal(offsets, ref_offsets)

    total_valid = int(offsets[num_experts].item())
    inv_cpu = inv_slots.cpu()
    idx_cpu = indices.cpu()
    ids_cpu = topk_ids.cpu()
    valid_cpu = ref_valid.cpu()
    se_cpu = slot_experts.cpu() if need_slot_experts else None
    seen_slots = set()
    for t in range(num_tokens):
        for k in range(top_k):
            s = int(inv_cpu[t, k].item())
            if not valid_cpu[t, k]:
                assert s == -1
            else:
                assert 0 <= s < total_valid
                assert s not in seen_slots
                seen_slots.add(s)
                assert int(idx_cpu[s].item()) == t
                eid = int(ids_cpu[t, k].item())
                assert int(offsets[eid].item()) <= s < int(offsets[eid + 1].item())
                if se_cpu is not None:
                    assert int(se_cpu[s].item()) == eid
    assert len(seen_slots) == total_valid
    if se_cpu is not None:
        assert bool((se_cpu[total_valid:] == -1).all())


@cuda_triton_required
@pytest.mark.parametrize('top_k', [1, 2, 3, 4, 6, 8, 10, 20])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('renormalize', [False, True])
@pytest.mark.parametrize('with_bias', [False, True])
@torch.inference_mode()
def test_tm_moe_combine_matches_reference(top_k, dtype, renormalize, with_bias):
    from lmdeploy.pytorch.kernels.cuda.moe.tm_moe_combine import tm_blocked_route, tm_moe_combine

    num_tokens = 11
    num_experts = 8
    hidden_dim = 300  # non-multiple of BLOCK_N=256
    gen = torch.Generator().manual_seed(17 + top_k)

    # Mix of valid local, negative sentinel, and foreign (>= num_experts) ids.
    topk_ids = torch.randint(-2, num_experts + 3, (num_tokens, top_k), generator=gen, dtype=torch.int64).cuda()
    topk_weights = (torch.rand((num_tokens, top_k), generator=gen) + 0.05).cuda()
    if top_k >= 2:
        topk_ids[0, :] = -1  # all-sentinel token

    _, offsets, inv_slots, _ = tm_blocked_route(topk_ids, num_experts)
    slots = num_tokens * top_k
    slot_out = (torch.randn((slots, hidden_dim), generator=gen) * 0.5).to(dtype).cuda()
    # Poison the skip block with NaN/Inf to verify it is never read.
    total_valid = int(offsets[num_experts].item())
    slot_out[total_valid:] = float('nan')

    bias = (torch.randn((num_experts, hidden_dim), generator=gen) * 0.1).to(dtype).cuda() if with_bias else None

    out = tm_moe_combine(
        slot_out,
        inv_slots,
        topk_weights,
        fp32_acc=True,
        bias=bias,
        expert_ids=topk_ids if with_bias else None,
        renormalize=renormalize,
    )
    ref = _ref_combine(
        slot_out,
        inv_slots,
        topk_weights,
        bias=bias,
        expert_ids=topk_ids if with_bias else None,
        renormalize=renormalize,
    )
    assert out.dtype == dtype and out.shape == (num_tokens, hidden_dim)
    assert torch.isfinite(out).all()
    if top_k >= 2:
        assert bool((out[0] == 0).all())
    atol = 2e-3 if dtype == torch.float16 else 2e-2
    rtol = 2e-3 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


@cuda_triton_required
@pytest.mark.parametrize('w_dtype', [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_tm_moe_combine_edge_cases(w_dtype):
    """Non-contiguous inputs, all-sentinel, zero weights with renormalize,
    empty batch, fp32_acc=False, and poisoned NaN/Inf skip rows."""
    from lmdeploy.pytorch.kernels.cuda.moe.tm_moe_combine import tm_moe_combine

    # Empty batch.
    empty_out = tm_moe_combine(
        torch.empty((0, 128), dtype=torch.float16, device='cuda'),
        torch.empty((0, 4), dtype=torch.int32, device='cuda'),
        torch.empty((0, 4), dtype=w_dtype, device='cuda'),
    )
    assert empty_out.shape == (0, 128) and empty_out.dtype == torch.float16

    # Non-contiguous topk_weights / inv_slots / expert_ids and row-strided slot_out.
    m, k, h, e = 6, 4, 512, 4
    gen = torch.Generator().manual_seed(42)
    slot_buf = torch.randn((m * k, h + 32), generator=gen, dtype=torch.float16).cuda()
    slot_buf[0] = float('nan')
    slot_buf[1] = float('inf')
    slot_out = slot_buf[:, :h]  # non-contiguous dim-0 stride, contiguous dim-1
    inv_slots = torch.tensor(
        [
            [-1, -1, -1, -1],
            [2, -1, 3, -1],
            [4, 5, 6, 7],
            [-1, 8, -1, -1],
            [9, 10, -1, 11],
            [12, 13, 14, 15],
        ],
        dtype=torch.int32,
        device='cuda',
    ).t().contiguous().t()
    assert not inv_slots.is_contiguous()
    expert_ids = torch.randint(0, e, (m, k), generator=gen, dtype=torch.int32).cuda()
    expert_ids[inv_slots < 0] = -999
    expert_ids = expert_ids.t().contiguous().t()
    w = (torch.rand((m, k), generator=gen) + 0.1).to(w_dtype).cuda()
    w[5] = 0.0  # all-zero weights row with valid slots + renormalize=True -> 0, not NaN
    w = w.t().contiguous().t()
    assert not w.is_contiguous()
    bias = torch.randn((e, h), generator=gen, dtype=torch.float16).cuda()

    out = tm_moe_combine(slot_out, inv_slots, w, fp32_acc=True, bias=bias, expert_ids=expert_ids, renormalize=True)
    ref = _ref_combine(slot_out, inv_slots, w, bias=bias, expert_ids=expert_ids, renormalize=True)
    assert torch.isfinite(out).all()
    assert bool((out[0] == 0).all())
    assert bool((out[5] == 0).all())
    torch.testing.assert_close(out, ref, atol=2e-3, rtol=2e-3)


@cuda_triton_required
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_tm_moe_add_expert_bias_inplace(dtype):
    from lmdeploy.pytorch.kernels.cuda.moe.tm_moe_combine import tm_moe_add_expert_bias_inplace

    slots, cols, num_experts = 10, 300, 4
    gen = torch.Generator().manual_seed(9)
    x = torch.randn((slots, cols), generator=gen, dtype=dtype).cuda()
    x[7:] = float('nan')
    slot_experts = torch.tensor([0, 2, 1, 3, 0, 1, 2, -1, -1, -1], dtype=torch.int32, device='cuda')
    bias = torch.randn((num_experts, cols), generator=gen, dtype=dtype).cuda()

    ref = x[:7].clone() + bias[slot_experts[:7]]
    tm_moe_add_expert_bias_inplace(x, slot_experts, bias)
    torch.testing.assert_close(x[:7], ref, atol=0, rtol=0)
    assert bool(torch.isnan(x[7:]).all())

    # Empty no-op.
    empty_x = torch.empty((0, cols), dtype=dtype, device='cuda')
    tm_moe_add_expert_bias_inplace(empty_x, torch.empty((0, ), dtype=torch.int32, device='cuda'), bias)


@cuda_triton_required
@pytest.mark.parametrize('renormalize', [False, True])
@pytest.mark.parametrize('with_bias', [False, True])
@torch.inference_mode()
def test_tm_moe_combine_cudagraph_capture_replay(renormalize, with_bias):
    """Capture route + bias + combine inside a CUDA graph (including capture on
    all-sentinel routing and replay on real routing)."""
    from lmdeploy.pytorch.kernels.cuda.moe.tm_moe_combine import (
        tm_blocked_route,
        tm_moe_add_expert_bias_inplace,
        tm_moe_combine,
    )

    m, k, h, e = 8, 4, 512, 6
    slots = m * k
    gen = torch.Generator().manual_seed(123)
    bias_up = torch.randn((e, h), generator=gen, dtype=torch.bfloat16).cuda() if with_bias else None
    bias_dn = torch.randn((e, h), generator=gen, dtype=torch.bfloat16).cuda() if with_bias else None

    slot_pos = torch.arange(slots, dtype=torch.int32, device='cuda')

    def _run(token_in, ids, weights):
        # _get_sorted_idx uses parallel atomics so intra-expert slot ordering is
        # nondeterministic across runs; gather by `indices` (as real MoE GEMMs do)
        # and poison every skip-bin slot behind offsets[e] with NaN.
        indices, offsets, inv_slots, slot_experts = tm_blocked_route(ids, e, need_slot_experts=with_bias)
        valid = slot_pos < offsets[e]
        buf = torch.where(valid[:, None], token_in[indices], float('nan'))
        if with_bias:
            tm_moe_add_expert_bias_inplace(buf, slot_experts, bias_up)
        return tm_moe_combine(
            buf,
            inv_slots,
            weights,
            fp32_acc=True,
            bias=bias_dn,
            expert_ids=ids if with_bias else None,
            renormalize=renormalize,
        )

    real_ids = torch.randint(-1, e + 2, (m, k), generator=gen, dtype=torch.int64).cuda()
    real_w = (torch.rand((m, k), generator=gen) + 0.1).cuda()
    real_in = torch.randn((m, h), generator=gen, dtype=torch.bfloat16).cuda()
    sentinel_ids = torch.full_like(real_ids, -1)
    sentinel_w = torch.ones_like(real_w)
    poison_in = torch.full_like(real_in, float('nan'))

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            _run(real_in, real_ids, real_w)
    stream.synchronize()

    static_in = poison_in.clone()
    static_ids = sentinel_ids.clone()
    static_w = sentinel_w.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=torch.cuda.graph_pool_handle(), stream=stream):
        captured = _run(static_in, static_ids, static_w)
    torch.cuda.synchronize()

    # Replay all-sentinel with NaN inputs -> exact zeros.
    graph.replay()
    torch.cuda.synchronize()
    assert bool((captured == 0).all())

    # Replay real routing -> bitwise identical to eager.
    eager = _run(real_in, real_ids, real_w)
    static_in.copy_(real_in)
    static_ids.copy_(real_ids)
    static_w.copy_(real_w)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager)
