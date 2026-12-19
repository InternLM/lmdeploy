# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""CPU lifecycle/cache regression tests for TurbomindMoeW4A16Impl (T-C4-1)."""

import pytest
import torch


def test_w4a16_update_weights_closes_partial_handles_on_failure(monkeypatch):
    """T-C4-1: mid-pack failures close already-created handles in both split
    and fused paths without publishing partial state."""
    from types import SimpleNamespace

    import lmdeploy.pytorch.backends.cuda.tm_moe_modules as tm_mod

    class FakeHandle:

        def __init__(self, name):
            self.name = name
            self.closed = False

        def close(self):
            self.closed = True

    def _dummy_tensors():
        return (
            torch.zeros(2, 16, 4, dtype=torch.int32),
            torch.zeros(2, 1, 32, dtype=torch.float16),
            torch.zeros(2, 1, 4, dtype=torch.int32),
            torch.zeros(2, 16, 2, dtype=torch.int32),
            torch.zeros(2, 1, 16, dtype=torch.float16),
            torch.zeros(2, 1, 2, dtype=torch.int32),
        )

    # Split path: gate and up succeed, down fails.
    split_handles = []

    class SplitLinear:

        def get_weight_plan(self, **kwargs):
            return SimpleNamespace(shape_constraints=((1, 1), (1, 1)))

        def fuse_weight(self, *args, **kwargs):
            raise NotImplementedError

        def prepare_weight(self, *args, **kwargs):
            if len(split_handles) == 2:
                raise RuntimeError('down pack oom')
            handle = FakeHandle(f'split-{len(split_handles)}')
            split_handles.append(handle)
            return handle

    def _fake_channel(linear_cls):
        if hasattr(tm_mod, 'TurbomindMoeMXFP4Impl'):
            return ((lambda: linear_cls(), lambda **kw: None, lambda **kw: None, FakeHandle), None)
        return ((lambda: linear_cls(), lambda **kw: None, FakeHandle), None)

    monkeypatch.setattr(tm_mod, '_load_turbomind_channel', lambda: _fake_channel(SplitLinear))
    impl = tm_mod.TurbomindMoeW4A16Impl(top_k=1, num_experts=2, hidden_dim=16, ffn_dim=16, group_size=16)
    with pytest.raises(RuntimeError, match='down pack oom'):
        impl.update_weights(*_dummy_tensors())
    assert len(split_handles) == 2 and all(h.closed for h in split_handles)
    assert impl._w_gate is None and impl._w_up is None and impl._w_down is None and impl._published is False

    # Fused path: w13 succeeds, down fails.
    fused_handle = FakeHandle('fused')

    class FusedLinear:

        def get_weight_plan(self, **kwargs):
            return SimpleNamespace(shape_constraints=((1, 1), (1, 1)))

        def fuse_weight(self, *args, **kwargs):
            return fused_handle

        def prepare_weight(self, *args, **kwargs):
            raise RuntimeError('down pack oom')

    monkeypatch.setattr(tm_mod, '_load_turbomind_channel', lambda: _fake_channel(FusedLinear))
    impl_fused = tm_mod.TurbomindMoeW4A16Impl(top_k=1, num_experts=2, hidden_dim=16, ffn_dim=16, group_size=16)
    with pytest.raises(RuntimeError, match='down pack oom'):
        impl_fused.update_weights(*_dummy_tensors())
    assert fused_handle.closed is True
    assert impl_fused._w13 is None and impl_fused._w_down is None and impl_fused._published is False


def test_w4a16_ready_event_per_stream_query_and_capture(monkeypatch):
    """T-C4-1: _ready_event waits once per stream, skips during capture, drops
    when query() is True, and sleep_release respects retire_sync and resets
    _published."""
    from types import SimpleNamespace

    from lmdeploy.pytorch.backends.cuda.tm_moe_modules import TurbomindMoeW4A16Impl

    class FakeEvent:

        def __init__(self):
            self.ready = False
            self.waited = []

        def query(self):
            return self.ready

        def wait(self, stream):
            self.waited.append(stream.cuda_stream)

    class FakeHandle:

        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    impl = TurbomindMoeW4A16Impl(top_k=1, num_experts=2, hidden_dim=16, ffn_dim=16, group_size=16)
    impl._w13 = FakeHandle()
    impl._w_down = FakeHandle()
    impl._linear = SimpleNamespace()
    impl._published = True
    event = FakeEvent()
    impl._ready_event = event

    state = {'stream': SimpleNamespace(cuda_stream=101), 'capturing': False}
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *a, **k: state['stream'])
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: state['capturing'])

    x = torch.zeros(0, 16, dtype=torch.float16)
    w = torch.zeros(0, 1, dtype=torch.float32)
    ids = torch.zeros(0, 1, dtype=torch.long)

    assert impl.forward(x, w, ids).shape == (0, 16)
    assert impl.forward(x, w, ids).shape == (0, 16)
    assert event.waited == [101]

    state['stream'] = SimpleNamespace(cuda_stream=202)
    impl.forward(x, w, ids)
    assert event.waited == [101, 202]

    state['stream'] = SimpleNamespace(cuda_stream=303)
    state['capturing'] = True
    with pytest.raises(RuntimeError, match='CUDA graph capture'):
        impl.forward(x, w, ids)
    assert event.waited == [101, 202]

    state['capturing'] = False
    event.ready = True
    impl.forward(x, w, ids)
    assert impl._ready_event is None and impl._ready_waited_streams == set()
    assert event.waited == [101, 202]

    # 3D empty input returns 2D (0, hidden_dim).
    assert impl.forward(torch.zeros(2, 0, 16, dtype=torch.float16), w, ids).shape == (0, 16)

    # retire_sync=False skips device-wide synchronize and resets _published.
    sync_calls = []
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a, **k: sync_calls.append(True))
    impl._ready_event = FakeEvent()
    impl._ready_waited_streams.add(101)
    h13, hdown = impl._w13, impl._w_down
    impl.sleep_release(retire_sync=False)
    assert sync_calls == []
    assert h13.closed and hdown.closed
    assert impl._published is False and impl._ready_event is None and impl._ready_waited_streams == set()


def test_w4a16_support_reason_cached_per_device(monkeypatch):
    """T-C4-1: turbomind_moe_support_reason caches registry constraints by
    (group_size, probe_dtype, device) while checking each shape."""
    from types import SimpleNamespace

    import lmdeploy.pytorch.backends.cuda.tm_moe_modules as tm_mod
    import lmdeploy.turbomind.linear as tm_linear
    from lmdeploy import turbomind

    monkeypatch.setattr(tm_mod, '_MOE_PLAN_CONSTRAINTS_CACHE', {})
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    dev = {'idx': 0}
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: dev['idx'])
    monkeypatch.setattr(turbomind, 'is_available', lambda: True)

    calls = []

    class FakeLinear:

        def get_weight_plan(self, **kwargs):
            calls.append((kwargs['dtype'], dev['idx']))
            return SimpleNamespace(shape_constraints=((16, 16), (16, 16)))

    monkeypatch.setattr(tm_linear, 'get_linear', lambda: FakeLinear())

    assert tm_mod.turbomind_moe_support_reason(128, 64, 4, 32, torch.float16) is None
    assert tm_mod.turbomind_moe_support_reason(128, 50, 4, 32, torch.float16) is not None
    assert len(calls) == 1

    dev['idx'] = 1
    assert tm_mod.turbomind_moe_support_reason(128, 64, 4, 32, torch.float16) is None
    assert len(calls) == 2

    assert tm_mod.turbomind_moe_support_reason(128, 64, 4, 32, torch.bfloat16) is None
    assert len(calls) == 3

    assert tm_mod.turbomind_moe_support_reason(128, 64, 4, 64, torch.bfloat16) is None
    assert len(calls) == 4
