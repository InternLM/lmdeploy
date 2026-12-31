# Copyright (c) OpenMMLab. All rights reserved.
"""Exercise the CUDA boundary protocol without loading DeepEP."""
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.backends.cuda.graph_runner import piecewise as pcg
from lmdeploy.pytorch.backends.cuda.moe import blocked_fp8, ep_utils


def _trace(monkeypatch, forward, **frame_inputs):
    builder = pcg._CaptureBuilder(graph_pool=(0, 0), stream=None, bridge_pool=pcg.ReusableBridgePool(),
                                  frame_inputs=frame_inputs)
    monkeypatch.setattr(builder, '_begin_piece', lambda: None)
    monkeypatch.setattr(builder, '_finish_piece_and_replay', lambda: None)
    monkeypatch.setattr(pcg, 'PiecewiseGraphPlan', SimpleNamespace)
    return builder.build(forward, ())


@pytest.mark.parametrize('activation', ['none', 'glm', 'opaque', 'frame'])
@pytest.mark.parametrize('tp,rows,bucket,direct', [
    (2, 112, 112, True), (2, 512, 512, True), (2, 8192, 8192, True),
    (2, 8, 8, True), (2, 7, 7, False), (2, 6, 8, False), (2, 1, 1, False), (1, 64, 64, False),
])
def test_fp8_moe_gathers_into_exact_bridge(monkeypatch, tp, rows, bucket, direct, activation):
    from functools import partial

    from lmdeploy.pytorch.models.glm5_next import Glm5NextMoE

    act_func = None
    if activation in ('glm', 'frame'):
        act_func = Glm5NextMoE.fused_moe_act_func
    elif activation == 'opaque':
        act_func = partial(torch.add, other=torch.ones(1))
        direct = False

    frame = {}
    if activation == 'frame':
        frame['activation'] = act_func
        direct = False

    def expert(x, *args, **kwargs):
        assert kwargs['act_func'] is act_func
        return x + 1

    ctx = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=tp), attn_tp_group=SimpleNamespace(rank=0, gpu_group=1),
                          global_is_decoding=lambda: False)
    manager = SimpleNamespace(current_context=lambda: ctx)
    monkeypatch.setattr(ep_utils, 'get_dist_manager', lambda: manager)
    monkeypatch.setattr(blocked_fp8, 'get_step_ctx_manager', lambda: manager)
    impl = object.__new__(blocked_fp8.FusedDeepEpMoEBlockedF8Impl)
    impl._piecewise_forward = None
    impl.renormalize = False
    impl.fusedmoe_build = lambda mode: SimpleNamespace(forward=expert)
    impl.enable_piecewise_cuda_graph()
    x = torch.arange(bucket * 4).view(bucket, 4).float()
    routes = torch.zeros((bucket, 2), dtype=torch.long)
    weights = torch.ones_like(routes, dtype=torch.float32)
    calls = []

    def gather(outputs, local, group):
        assert group == 1
        calls.append('list')
        outputs[0].copy_(local)
        outputs[1].copy_(x[len(local):rows] + 1)

    def gather_into(out, local, group):
        assert group == 1
        calls.append(out.data_ptr())
        out[:len(local)].copy_(local)
        out[len(local):].copy_(x[len(local):rows] + 1)

    monkeypatch.setattr(ep_utils.dist, 'all_gather', gather)
    monkeypatch.setattr(ep_utils.dist, 'all_gather_into_tensor', gather_into)
    with pcg.piecewise_graph_execution(rows, bucket):
        param = torch.nn.Parameter(torch.ones(2))
        plan = _trace(monkeypatch, lambda: impl.forward(
            x, weights, routes, param, param, param, param, expert_list=[0, 1], act_func=act_func), **frame)
        if frame:
            act_func = frame['activation'] = partial(torch.add, other=plan.output)
        fallback = ['list'] if tp > 1 and rows > 1 else []
        assert calls == fallback
        for _ in range(2):
            calls.clear()
            plan.output.fill_(-1)
            x.add_(10)
            plan.steps[0].run(frame)
            assert calls == ([plan.output.data_ptr()] if direct else fallback)
            torch.testing.assert_close(plan.output[:rows], x[:rows] + 1)
            assert not plan.output[rows:].count_nonzero()


def test_reused_input_bridge_cannot_be_a_direct_output(monkeypatch):
    seen = []

    @pcg.eager_boundary(adapter_factory=pcg.ViewTolerantPaddedAdapter, reuse_bridge_after_next_step=True,
                        replay_out_kwarg='out')
    def add(x, out=None):
        seen.append(out)
        return torch.add(x, 1, out=out)

    x = torch.arange(8)
    with pcg.piecewise_graph_execution(8, 8):
        plan = _trace(monkeypatch, lambda: add(add(x)))
        seen.clear()
        x.add_(10)
        for step in plan.steps:
            step.run()
        assert seen[0].data_ptr() == plan.output.data_ptr() and seen[1] is None
        torch.testing.assert_close(plan.output, x + 2)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA graph replay requires CUDA'))])
@pytest.mark.parametrize('via_slot', [False, True])
def test_rebound_input_cannot_be_a_direct_output(monkeypatch, device, via_slot):
    """A live input may alias the bridge only after capture."""
    live = torch.arange(8, device=device)
    seen = []

    @pcg.eager_boundary(eager_only_output=True)
    def identity(x):
        return x

    @pcg.eager_boundary(replay_out_kwarg='out')
    def add(x, out=None):
        seen.append(out)
        result = torch.empty_like(x) if out is None else out
        return result.fill_(7).add_(x)

    def forward(x):
        bias = x + 0
        result = add(x=identity(live)) if via_slot else add(live)
        return result + bias

    zeros = torch.zeros_like(live)
    if device == 'cuda':
        plan = pcg.trace_piecewise_cuda_graph(forward, (zeros,), frame_inputs={'live': live})
    else:
        plan = _trace(monkeypatch, lambda: forward(zeros), live=live)
    steps = [step for step in plan.steps if isinstance(step, pcg.EagerStep)]
    bridge = steps[-1].output.bridge
    seen.clear()
    with torch.inference_mode():
        bridge.copy_(live)
        frame = {'live': bridge}
        if device == 'cuda':
            actual = plan.replay_with_input_binder(lambda _: None, frame)
        else:
            for step in steps:
                step.run(frame)
            actual = bridge
        torch.testing.assert_close(actual, live + 7)
        assert seen == [None]


def test_opaque_input_cannot_be_a_direct_output(monkeypatch):
    """A fixed object may hide an alias of the previous reusable bridge."""
    @dataclass(frozen=True)
    class Box:
        value: torch.Tensor

    seen = []

    @pcg.eager_boundary(adapter_factory=pcg.ViewTolerantPaddedAdapter,
                        reuse_bridge_after_next_step=True, replay_out_kwarg='out')
    def add(x, out=None):
        seen.append(out is not None)
        if isinstance(x, Box):
            x = x.value
        result = torch.empty_like(x) if out is None else out
        return result.fill_(7).add_(x)

    x = torch.arange(8)
    with pcg.piecewise_graph_execution(8, 8):
        plan = _trace(monkeypatch, lambda: add(Box(add(x))))
        for _ in range(2):
            seen.clear()
            for step in plan.steps:
                step.run()
            torch.testing.assert_close(plan.output, x + 14)
            assert seen == [True, False]
            x.add_(10)


@pytest.mark.parametrize('active', [False, True])
def test_step_profiling_is_selected_at_replay(monkeypatch, active):
    plan = object.__new__(pcg.PiecewiseGraphPlan)
    plan._device = plan._stream = plan.output = None
    plan._static_inputs = plan._eager_slots = ()
    seen = []
    plan.steps = (pcg.GraphStep(0, SimpleNamespace(replay=lambda: seen.append('run'))),)
    monkeypatch.setattr(torch.cuda, 'stream', lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda _: None)
    monkeypatch.setattr(torch.autograd, '_profiler_enabled', lambda: active)
    monkeypatch.setattr(pcg, 'record_function', lambda name: seen.append(name) or nullcontext())
    plan.replay()
    assert seen == (['piecewise::graph:0', 'run'] if active else ['run'])


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA tensors'))])
def test_direct_bridge_rejects_offset_dlpack_storage(monkeypatch, device):
    """Two distinct storage objects can cover overlapping bytes."""
    seen = []

    @pcg.eager_boundary(adapter_factory=pcg.ViewTolerantPaddedAdapter,
                        reuse_bridge_after_next_step=True, replay_out_kwarg='out')
    def fill(x, out=None):
        seen.append(out is not None)
        result = x.new_empty(8) if out is None else out
        result.zero_()
        result[:x.numel()].copy_(x + 1)
        return result

    x = torch.arange(8, device=device)

    def forward():
        tmp = fill(x)
        view = torch.from_dlpack(tmp[1:])
        assert view.untyped_storage().data_ptr() != tmp.untyped_storage().data_ptr()
        return fill(view)

    with pcg.piecewise_graph_execution(8, 8):
        plan = _trace(monkeypatch, forward)
        for _ in range(2):
            seen.clear()
            x.add_(10)
            for step in plan.steps:
                step.run()
            assert seen == [True, False]
            torch.testing.assert_close(plan.output, torch.cat([x[1:] + 2, x.new_zeros(1)]))


@pytest.mark.parametrize('rows,bucket,direct', [(8, 8, True), (5, 8, False), (0, 8, False)])
def test_mega_moe_exact_replay_writes_to_bridge(monkeypatch, rows, bucket, direct):
    from lmdeploy.pytorch.backends.cuda.moe.mega_moe import Sm90MegaMoE
    from lmdeploy.pytorch.models import glm5_next

    ctx = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=1), attn_tp_group=SimpleNamespace(rank=0),
                          global_is_decoding=lambda: False, dp_meta=SimpleNamespace(dp_token_counts=[rows] * 8),
                          cache_config=SimpleNamespace(max_prefill_token_num=bucket))
    manager = SimpleNamespace(current_context=lambda: ctx)
    monkeypatch.setattr(ep_utils, 'get_dist_manager', lambda: manager)
    monkeypatch.setattr(glm5_next, 'get_step_ctx_manager', lambda: manager)
    layer = glm5_next.Glm5NextMoE.__new__(glm5_next.Glm5NextMoE)
    torch.nn.Module.__init__(layer)
    layer._piecewise_mega_forward = None
    monkeypatch.setattr(type(layer), 'mega_moe_weights', property(lambda self: (None, None)))
    monkeypatch.setattr(type(layer), 'mega_moe_shared_weights', property(lambda self: (None, None)))
    runner = layer.mega_moe = object.__new__(Sm90MegaMoE)
    runner.capacity, runner.hidden_size = bucket, 4
    runner.adaptive_block_m, runner.shared_block_m = False, 1
    runner.workspace = runner.swiglu_limit = None
    layer.enable_piecewise_cuda_graph()
    hidden = torch.arange(bucket * 4).reshape(bucket, 4).float()
    weights = torch.ones((bucket, 2))
    ids = torch.zeros((bucket, 2), dtype=torch.long)
    outputs = []

    def stage(x, w, i, block):
        assert x.size(0) == w.size(0) == i.size(0) == rows

    def launch(out, *args, **kwargs):
        outputs.append(out)
        out[:rows].copy_(hidden[:rows] + 1)

    runner.stage_inputs = stage
    runner._launch = launch
    with pcg.piecewise_graph_execution(rows, bucket):
        plan = _trace(monkeypatch, lambda: layer._forward_experts(hidden, weights, ids))
        assert outputs[-1] is not plan.output
        for _ in range(2):
            hidden.add_(10)
            plan.output.fill_(-1)
            plan.steps[0].run()
            assert (outputs[-1] is plan.output) == direct
            torch.testing.assert_close(plan.output[:rows], hidden[:rows] + 1)
            assert not torch.count_nonzero(plan.output[rows:])


@pytest.mark.parametrize('via_slot', [False, True])
@pytest.mark.parametrize('rows,bucket', [(4096, 4096), (4095, 4096), (1024, 1024)])
def test_kda_replay_rechecks_live_metadata_and_storage(monkeypatch, via_slot, rows, bucket):
    """Frame metadata can become an alias only on a later graph invocation."""
    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import CudaCompactGatedDeltaMeta
    from lmdeploy.pytorch.backends.cuda.kda import CudaKdaImpl
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata

    def meta(alias=None):
        inputs = torch.zeros(1, dtype=torch.int64) if alias is None else torch.from_dlpack(
            alias.view(torch.int64).flatten()[1:2])
        state = SSMStateMetadata(torch.tensor([[1]]), inputs, torch.tensor([[1]]))
        prefill = SSMPrefillMetadata.from_lengths([rows], [0]).to_device('cpu')
        return CudaCompactGatedDeltaMeta(rows, False, state, prefill)

    op = object.__new__(CudaKdaImpl)
    op._piecewise_forward = None
    op.indexed_state = op.flashkda_supports_checkpoints = True
    calls = []

    def run(x, gate, beta, metadata, pcg_out=None):
        calls.append(pcg_out)
        assert x.size(1) == gate.size(1) == beta.size(1) == rows
        output = torch.empty_like(x) if pcg_out is None else pcg_out
        return torch.add(x, 7, out=output)

    op.forward = op.forward_indexed = run
    op.enable_piecewise_cuda_graph()

    @pcg.eager_boundary(eager_only_output=True)
    def identity(value):
        return value

    x = torch.arange(bucket * 4).float().reshape(1, bucket, 4)
    seed = meta()

    def forward():
        return op.forward(x, x, x, metadata=identity(seed) if via_slot else seed)

    with pcg.piecewise_graph_execution(rows, bucket):
        plan = _trace(monkeypatch, forward, live=seed)
        assert calls == [None]
        for live, direct in [(meta(), True), (meta(plan.output), False), (meta(), True)]:
            plan.output.fill_(-1)
            x.add_(3)
            for step in plan.steps:
                step.run({'live': live})
            assert (calls[-1] is plan.output) == (direct and rows == bucket and rows >= 4096)
            torch.testing.assert_close(plan.output[:, :rows], x[:, :rows] + 7)
            assert not plan.output[:, rows:].count_nonzero()


def test_kda_bridge_declines_unknown_layouts_and_decode():
    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import CudaCompactGatedDeltaMeta
    from lmdeploy.pytorch.backends.cuda.kda import _can_write_kda_bridge
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata

    state = SSMStateMetadata(torch.tensor([[1]]), torch.tensor([0]), torch.tensor([[1]]))
    prefill = SSMPrefillMetadata.from_lengths([1], [0]).to_device('cpu')
    meta = CudaCompactGatedDeltaMeta(1, False, state, prefill)
    bridge = torch.zeros(1, 1, 4, 128)
    assert _can_write_kda_bridge(bridge, meta)
    assert not _can_write_kda_bridge(bridge, SimpleNamespace(is_decoding=False))
    decode = CudaCompactGatedDeltaMeta(1, True, state, None)
    assert not _can_write_kda_bridge(bridge, decode)
    meta.extra_state = bridge
    assert not _can_write_kda_bridge(bridge, meta)
    meta.extra_state = object()
    assert not _can_write_kda_bridge(bridge, meta)
    meta.extra_state = torch.nn.Parameter(bridge.clone())
    assert not _can_write_kda_bridge(bridge, meta)


@pytest.mark.parametrize('dynamic', [True, False])
def test_kda_bridge_requires_fixed_non_metadata_arguments(monkeypatch, dynamic):
    from lmdeploy.pytorch.backends.cuda.kda import CudaKdaImpl

    op = object.__new__(CudaKdaImpl)
    op._piecewise_forward = None
    op.indexed_state = op.flashkda_supports_checkpoints = True
    x = torch.ones(1, 4096, 4)
    other = x.clone() if dynamic else object()
    calls = []

    def run(x, gate, beta, metadata, other, pcg_out=None):
        calls.append(pcg_out)
        return x + 2

    op.forward = op.forward_indexed = run
    op.enable_piecewise_cuda_graph()
    with pcg.piecewise_graph_execution(4096, 4096):
        frame = {'other': other} if dynamic else {}
        plan = _trace(monkeypatch, lambda: op.forward(x, x, x, metadata=None, other=other), **frame)
        step = plan.steps[0]
        assert step.validate_replay_output is None
        step.run({'other': plan.output})
        assert calls == [None, None]
        torch.testing.assert_close(plan.output, x + 2)


@pytest.mark.parametrize('provider', ['direct', 'fla'])
@pytest.mark.parametrize('rows', [4096, 8192])
def test_indexed_kda_replay_keeps_state_export(monkeypatch, provider, rows):
    """Only the direct kernel has an out parameter.

    Export still uses live IDs.
    """
    from functools import partial

    from lmdeploy.pytorch.backends.cuda import flashkda
    from lmdeploy.pytorch.backends.cuda.causal_conv1d import CausalConv1dTilelangImpl
    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import CudaCompactGatedDeltaMeta
    from lmdeploy.pytorch.backends.cuda.kda import CudaKdaImpl
    from lmdeploy.pytorch.backends.graph_runner import prefill_preparation_scope
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata

    calls = []
    exports = []
    conv_modes = []

    def direct(q, k, v, gate, beta, initial, meta, a_log, dt_bias, lower_bound, *, out=None):
        calls.append(out)
        y = torch.add(q, initial[0, 0, 0, 0], out=out)
        return y, initial + 7, None

    def fla(q, k, v, gate, beta, initial, meta, a_log, dt_bias, lower_bound):
        return direct(q, k, v, gate, beta, initial, meta, a_log, dt_bias, lower_bound)

    def export(pool, final, snapshot, src, dst, *args, **kwargs):
        exports.append((src.tolist(), dst.tolist()))
        pool.index_copy_(0, dst, final)

    class FakeExport:
        def __getitem__(self, grid):
            return export

    def conv(x, *args, pcg_prefill=False):
        conv_modes.append(pcg_prefill)
        return x

    monkeypatch.setattr(CausalConv1dTilelangImpl, 'forward_indexed', conv)
    monkeypatch.setattr(flashkda, '_state_select', lambda pool, src, _: pool[:, 0].index_select(0, src))
    monkeypatch.setattr(flashkda, '_export_states', FakeExport())
    op = object.__new__(CudaKdaImpl)
    op._piecewise_forward = None
    op.indexed_state = True
    op.flashkda_supports_checkpoints = provider == 'direct'
    op.flashkda_prefill = partial(flashkda._indexed_prefill, direct if provider == 'direct' else fla)
    op.enable_piecewise_cuda_graph()
    qkv = torch.ones(1, rows, 384, dtype=torch.bfloat16)
    gate = torch.zeros(1, rows, 128, dtype=torch.bfloat16)
    beta = torch.zeros(1, rows, 1)
    states = torch.zeros(4, 1, 128, 128)
    states[1].fill_(2)

    def meta(src, dst):
        ids = SSMStateMetadata(torch.tensor([[src]]), torch.tensor([src]), torch.tensor([[dst]]))
        prefill = SSMPrefillMetadata.from_lengths([rows], [0]).to_device('cpu')
        return CudaCompactGatedDeltaMeta(rows, False, ids, prefill)

    seed = meta(1, 2)

    def forward():
        return op.forward(qkv, gate, beta, conv_weight=torch.ones(1), conv_bias=None, a_log=torch.zeros(1),
                          dt_bias=torch.zeros(128), conv_state=torch.zeros(1), recurrent_state=states,
                          metadata=seed, num_heads=1, head_dim=128, lower_bound=-5.)

    forward()
    assert conv_modes == [False]
    with pcg.piecewise_graph_execution(rows, rows):
        with prefill_preparation_scope():
            forward()
            plan = _trace(monkeypatch, forward, live=seed)
        # Neither warmup nor capture can supply an output bridge.
        assert calls == [None] * 3
        assert conv_modes[1:] == [provider == 'direct'] * 2
        for src, dst in [(2, 3), (3, 1)]:
            value = states[src, 0, 0, 0].item()
            plan.output.fill_(-1)
            plan.steps[0].run({'live': meta(src, dst)})
            assert (calls[-1] is plan.output) == (provider == 'direct')
            assert conv_modes[-1] == (provider == 'direct')
            assert torch.all(plan.output == value + 1)
            assert torch.all(states[dst] == value + 7)
    assert exports == [([1], [2])] * 3 + [([2], [3]), ([3], [1])]


def test_eager_step_rebinds_arguments_after_failed_guard():
    """Cache positions only.

    Do not carry outputs or resolved inputs across calls.
    """
    from weakref import ref

    class Request:
        pass

    def forward(arg, slot, *, data, state, out=None):
        assert data is arg and state is slot and arg is not slot
        calls.append(out)

    calls = []
    bridge = object()
    declaration = SimpleNamespace(func=forward, replay_out_kwarg='out')
    output = SimpleNamespace(bind=lambda _: None, bridge=bridge)
    live = pcg._FrameValueRef('live')
    slot = pcg._EagerValueSlot(None, None)
    guard = iter([True, False, True])
    step = pcg.EagerStep(declaration, (live, slot), dict(data=live, state=slot),
                         output, lambda *_: next(guard))
    for _ in range(3):
        slot.bind(Request())
        req = Request()
        refs = ref(req), ref(slot.current)
        step.run({'live': req})
        slot.bind(None)
        del req
        assert all(r() is None for r in refs)
        assert 'out' not in step.kwargs
    assert calls == [bridge, None, bridge]


def test_guard_cannot_mutate_fixed_arguments():
    calls = []
    guard = iter([True, False])
    output = SimpleNamespace(bind=lambda _: None, bridge=object())
    declaration = SimpleNamespace(func=lambda out=None: calls.append(out), replay_out_kwarg='out')
    step = pcg.EagerStep(declaration, (), {}, output, lambda *_: next(guard))
    step.run()
    step.run()
    assert calls == [output.bridge, None]
    assert step.kwargs == {}
