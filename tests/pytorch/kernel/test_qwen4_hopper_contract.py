# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason='Requires CUDA SM90')


@torch.inference_mode()
def test_short_prefill_gated_norm_uses_request_lengths_under_batch_reordering():
    from lmdeploy.pytorch.kernels.cuda.qwen4_gated_norm import prefill_sigmoid_rms_norm, sigmoid_rms_norm

    heads = 32
    cutoff = 2 * torch.cuda.get_device_properties('cuda').multi_processor_count
    lengths = [cutoff // heads, cutoff // heads + 1, (2 * cutoff) // heads + 1]
    options = dict(device='cuda', dtype=torch.bfloat16, generator=torch.Generator(device='cuda').manual_seed(553))
    inputs = [(torch.randn(length * heads, 128, **options), torch.randn(length * heads, 128, **options))
              for length in lengths]
    weight = torch.randn(128, **options)

    def run(order, sources):
        lengths_in_order = [lengths[i] for i in order]
        x, gate = (torch.cat([inputs[i][j] for i in order]) for j in (0, 1))
        lengths_tensor = torch.tensor(lengths_in_order, device='cuda')
        cu = torch.cat((lengths_tensor.new_zeros(1), lengths_tensor.cumsum(0)))
        seq = torch.arange(len(order), device='cuda', dtype=torch.int32).repeat_interleave(lengths_tensor)
        result = prefill_sigmoid_rms_norm(x, weight, gate, 1e-6, seq, cu, torch.tensor(sources, device='cuda'), heads)
        return result.split([n * heads for n in lengths_in_order])

    independent = [run([i], [0])[0] for i in range(len(lengths))]
    for order in ([0, 1, 2], [2, 1, 0]):
        packed = run(order, [0, 0, 0])
        for result, index in zip(packed, order, strict=True):
            assert torch.equal(result.view(torch.int16), independent[index].view(torch.int16))

    continued = run([1], [1])[0]
    x, gate = inputs[1]
    assert torch.equal(continued.view(torch.int16), sigmoid_rms_norm(x, weight, gate, 1e-6).view(torch.int16))


@pytest.mark.parametrize('rows', [49, 192])
@torch.inference_mode()
def test_interleaved_bf16_experts_keep_the_triton_fallback_after_two_loads(rows):
    from lmdeploy.pytorch.backends.cuda.moe.qwen4_bf16 import Qwen4Bf16MoEImpl
    from lmdeploy.pytorch.kernels.cuda.moe.fused_moe import fused_moe

    experts, top_k, hidden, intermediate = 8, 2, 128, 64
    gen = torch.Generator(device='cuda').manual_seed(542)

    def rand(*shape):
        return torch.randint(-8, 9, shape, generator=gen, device='cuda').to(torch.bfloat16) * 0.125

    w1 = rand(experts, 2 * intermediate, hidden)
    packed = torch.empty_like(w1)
    impl = Qwen4Bf16MoEImpl(top_k, experts)
    impl.load_gate_up(packed, w1)
    w1 = rand(*w1.shape)
    impl.load_gate_up(packed, w1)
    # The in-place load commits all the interleaved rows in checkpoint order.
    up, gate = packed.view(experts, intermediate // 32, 2, 32, hidden).unbind(2)
    assert torch.equal(up.flatten(1, 2), w1[:, intermediate:])
    assert torch.equal(gate.flatten(1, 2), w1[:, :intermediate])

    w2 = rand(experts, hidden, intermediate)
    x = rand(rows, hidden)
    route_weights, ids = rand(rows, experts).float().softmax(-1).topk(top_k)
    native = fused_moe(x, w1.transpose(1, 2).contiguous().transpose(1, 2),
                       w2.transpose(1, 2).contiguous().transpose(1, 2), route_weights, ids, top_k)
    actual = impl.forward(x, route_weights, ids, packed, w2)
    assert torch.equal(actual.view(torch.int16), native.view(torch.int16))


@torch.inference_mode()
def test_hc_weight_reload_updates_both_linear_views_and_fused_storage():
    from types import SimpleNamespace

    from lmdeploy.pytorch.kernels.cuda.qwen4_hc import has_sm90_hc_cute
    from lmdeploy.pytorch.models.qwen4_hc import Qwen4GatedResidual

    device = torch.device('cuda:0')
    if not has_sm90_hc_cute(device):
        pytest.skip('Requires the optional CuTe DSL runtime')
    config = SimpleNamespace(hidden_size=2048, hc_count=4, hc_lowrank=256, rms_norm_eps=1e-6)
    hc = Qwen4GatedResidual(config, torch.bfloat16, device=device, tiled_norm=False)
    down = hc.input_mix_weight_down.weight
    inject = hc.block_inject_weight.weight
    down.fill_(1)
    inject.fill_(2)
    hc.process_weights_after_loading()
    packed = hc._packed_weights()
    assert packed is not None
    assert packed.data_ptr() == down.data_ptr()
    assert inject.storage_offset() == 256 * 8192
    assert torch.all(packed[:256] == 1) and torch.all(packed[256:] == 2)

    down.fill_(3)
    inject.fill_(4)
    hc.process_weights_after_loading()
    assert hc._packed_weights() is packed
    assert hc.input_mix_weight_down.weight is down and hc.block_inject_weight.weight is inject
    assert torch.all(packed[:256] == 3) and torch.all(packed[256:] == 4)
    assert '_down_inject_weight' not in hc.state_dict()


@torch.inference_mode()
def test_gdn_decode_graph_owns_only_valid_destinations_with_strided_pools():
    from lmdeploy.pytorch.kernels.cuda.qwen4_gated_delta import decode_conv, decode_recurrent

    gen = torch.Generator(device='cuda').manual_seed(286)
    units, key_heads, value_heads = 7, 2, 4
    channels = (2 * key_heads + value_heads) * 128

    def rand(shape, dtype):
        return torch.randn(shape, generator=gen, device='cuda', dtype=dtype) * 0.125

    # The layer view has both a nonzero storage offset and a per-unit gap.
    conv_backing = rand((units, 2, channels, 3), torch.bfloat16)
    recurrent_backing = rand((units, 2, value_heads, 128, 128), torch.float32)
    conv, recurrent = conv_backing[:, 1], recurrent_backing[:, 1]
    source = torch.tensor([1, 2, -1, units, 3, 4], device='cuda')
    dest = torch.tensor([5, 2, 6, 6, 0, units], device='cuda')
    x = rand((6, channels), torch.bfloat16)
    weight = rand((channels, 4), torch.bfloat16)
    a = rand((6, value_heads), torch.bfloat16)
    b = rand((6, value_heads), torch.bfloat16)
    a_log = rand((value_heads,), torch.float32)
    dt_bias = rand((value_heads,), torch.float32)

    def run():
        filtered = decode_conv(x, weight, conv, source, dest)
        return decode_recurrent(filtered, a, b, a_log, dt_bias, recurrent, source, dest, key_heads, value_heads)

    before_conv, before_state = conv_backing.clone(), recurrent_backing.clone()
    eager = run()
    after_conv, after_state = conv_backing.clone(), recurrent_backing.clone()
    untouched = [0, 1, 3, 4, 6]
    assert torch.equal(after_conv[untouched], before_conv[untouched])
    assert torch.equal(after_state[untouched], before_state[untouched])
    assert torch.equal(after_conv[:, 0], before_conv[:, 0])
    assert torch.equal(after_state[:, 0], before_state[:, 0])
    assert torch.equal(after_conv[5, 1, :, :-1], before_conv[1, 1, :, 1:])
    assert torch.equal(after_conv[5, 1, :, -1], x[0])
    assert torch.equal(after_conv[2, 1, :, -1], x[1])
    assert not torch.equal(after_state[5, 1], before_state[5, 1])
    assert not torch.equal(after_state[2, 1], before_state[2, 1])
    assert torch.count_nonzero(eager[2:4]) == 0

    conv_backing.copy_(before_conv)
    recurrent_backing.copy_(before_state)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    assert torch.equal(eager.view(torch.int16), captured.view(torch.int16))
    assert torch.equal(after_conv.view(torch.int16), conv_backing.view(torch.int16))
    assert torch.equal(after_state.view(torch.int32), recurrent_backing.view(torch.int32))
