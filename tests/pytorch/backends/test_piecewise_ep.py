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
