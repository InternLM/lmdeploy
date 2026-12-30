import pytest


def test_packed_reservation_lifetime(monkeypatch):
    pytest.importorskip('deep_ep')
    from lmdeploy.pytorch.backends.cuda.token_dispatcher import DeepEPBuffer
    monkeypatch.setattr(DeepEPBuffer, '_buffer_common', None)
    monkeypatch.setattr(DeepEPBuffer, '_normal_hidden_bytes', 0)
    monkeypatch.setattr(DeepEPBuffer, '_explicitly_destroy', True)
    DeepEPBuffer.reserve_normal_buffer(65536)
    assert DeepEPBuffer._normal_hidden_bytes == 65536

    class Buffer:
        destroyed = False

        def destroy(self):
            self.destroyed = True

    buffer = Buffer()
    DeepEPBuffer._buffer_common = buffer
    DeepEPBuffer.reserve_normal_buffer(131072)
    assert DeepEPBuffer._normal_hidden_bytes == 65536
    assert DeepEPBuffer.destroy()
    assert buffer.destroyed and DeepEPBuffer._normal_hidden_bytes == 0
    DeepEPBuffer.reserve_normal_buffer(16384)
    assert DeepEPBuffer._normal_hidden_bytes == 16384


@pytest.mark.parametrize('alias', [False, True])
def test_destroy_all_buffers_once(monkeypatch, alias):
    from unittest.mock import Mock

    from lmdeploy.pytorch.backends.cuda.token_dispatcher import DeepEPBuffer
    common, normal, low_latency = Mock(), Mock(), Mock()
    if alias:
        low_latency = common
    for name, value in [('_buffer_common', common), ('_buffer_normal', normal),
                        ('_buffer_low_latency', low_latency), ('_explicitly_destroy', True),
                        ('_normal_hidden_bytes', 65536)]:
        monkeypatch.setattr(DeepEPBuffer, name, value)
    assert DeepEPBuffer.destroy()
    assert not DeepEPBuffer.destroy()
    for value in {id(x): x for x in (common, normal, low_latency)}.values():
        value.destroy.assert_called_once_with()
    assert DeepEPBuffer._buffer_common is None and DeepEPBuffer._buffer_normal is None
    assert DeepEPBuffer._buffer_low_latency is None and DeepEPBuffer._normal_hidden_bytes == 0


def test_non_explicit_destroy_keeps_owners(monkeypatch):
    from unittest.mock import Mock

    from lmdeploy.pytorch.backends.cuda.token_dispatcher import DeepEPBuffer
    normal = Mock()
    monkeypatch.setattr(DeepEPBuffer, '_buffer_normal', normal)
    monkeypatch.setattr(DeepEPBuffer, '_explicitly_destroy', False)
    assert not DeepEPBuffer.destroy()
    assert DeepEPBuffer._buffer_normal is normal
    normal.destroy.assert_not_called()


@pytest.mark.parametrize('oversized', [False, True])
def test_return_buffer_config_and_reuse(monkeypatch, oversized):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from lmdeploy.pytorch.backends.cuda.token_dispatcher import DeepEPBuffer
    group = SimpleNamespace(size=lambda: 8)
    nvl = 2**31 if oversized else 1259283840
    config = SimpleNamespace(get_nvl_buffer_size_hint=Mock(return_value=nvl),
                             get_rdma_buffer_size_hint=Mock(return_value=0))
    buffer = SimpleNamespace(group=group, num_nvl_bytes=nvl, num_rdma_bytes=0)
    build = Mock(return_value=buffer)
    monkeypatch.setattr(DeepEPBuffer, '_buffer_normal', None)
    monkeypatch.setattr(DeepEPBuffer, '_build_buffer', build)
    for _ in range(4):
        assert DeepEPBuffer.get_buffer_normal(group, 8192, config=config) is (None if oversized else buffer)
    assert build.call_count == (0 if oversized else 1)
    if not oversized:
        assert build.call_args.args[:3] == (group, nvl, 0)
    config.get_nvl_buffer_size_hint.assert_called_with(8192, 8)


@pytest.mark.parametrize('world', [2, 4, 8, 16])
@pytest.mark.parametrize('enabled,abi', [(False, True), (True, False), (True, True)])
@pytest.mark.parametrize('dtype_name', ['bfloat16', 'float32'])
def test_dispatcher_return_owner_scope(monkeypatch, world, enabled, abi, dtype_name):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    from lmdeploy.pytorch.backends.cuda import token_dispatcher as mod
    from lmdeploy.pytorch.kernels.cuda.moe import ep_invariant
    common, dedicated, config = object(), object(), object()
    getter = Mock(return_value=dedicated)
    monkeypatch.setattr(mod, 'use_deepep', True)
    monkeypatch.setattr(mod.DeepEPBuffer, 'get_buffer_common', Mock(return_value=common))
    monkeypatch.setattr(mod.DeepEPBuffer, 'get_buffer_normal', getter)
    monkeypatch.setattr(ep_invariant, '_expert_return_config', lambda cls: config if abi else None)
    dtype = getattr(torch, dtype_name)
    group = SimpleNamespace(size=lambda: world)
    dispatcher = mod.DeepEPTokenDispatcherNormal(group, 288, 288 // world, 4096, dtype,
                                                batch_invariant=enabled)
    selected = enabled and abi and world in (4, 8) and dtype == torch.bfloat16
    assert dispatcher.buffer_normal is common
    assert dispatcher.buffer_expert_return is (dedicated if selected else None)
    assert getter.call_count == int(selected)
    if selected:
        getter.assert_called_once_with(group, 8192, config=config)


@pytest.mark.parametrize('fp8', [False, True])
@pytest.mark.parametrize('enabled', [False, True])
def test_moe_constructors_forward_bi_policy(monkeypatch, fp8, enabled):
    from unittest.mock import Mock

    from lmdeploy.pytorch.backends.cuda import token_dispatcher
    from lmdeploy.pytorch.backends.cuda.moe import blocked_fp8, default
    factory = Mock()
    monkeypatch.setattr(token_dispatcher, 'DeepEPTokenDispatcherNormal', factory)
    monkeypatch.setattr(blocked_fp8, 'DeepEPTokenDispatcherNormal', factory)
    module = blocked_fp8 if fp8 else default
    module.FusedMoENormal(8, object(), 288, 4096, batch_invariant=enabled)
    assert factory.call_args.kwargs['batch_invariant'] is enabled
