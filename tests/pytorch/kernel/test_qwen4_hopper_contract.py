# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason='Requires CUDA SM90')


@torch.inference_mode()
@pytest.mark.parametrize('include_long_request', [False, True])
def test_prefill_gated_norm_uses_request_lengths_under_batch_reordering(include_long_request):
    from lmdeploy.pytorch.kernels.cuda.qwen4_gated_norm import sigmoid_rms_norm
    from lmdeploy.pytorch.qwen4_prefill import LONG_PREFILL_TOKENS

    heads = 32
    cutoff = 2 * torch.cuda.get_device_properties('cuda').multi_processor_count
    lengths = [cutoff // heads, cutoff // heads + 1, (2 * cutoff) // heads + 1]
    if include_long_request:
        lengths.append(LONG_PREFILL_TOKENS.start)
    options = dict(device='cuda', dtype=torch.bfloat16, generator=torch.Generator(device='cuda').manual_seed(553))
    inputs = [(torch.randn(length * heads, 128, **options), torch.randn(length * heads, 128, **options))
              for length in lengths]
    weight = torch.randn(128, **options)

    def run(order):
        lengths_in_order = [lengths[i] for i in order]
        x, gate = (torch.cat([inputs[i][j] for i in order]) for j in (0, 1))
        result = sigmoid_rms_norm(x, weight, gate, 1e-6)
        return result.split([n * heads for n in lengths_in_order])

    independent = [run([i])[0] for i in range(len(lengths))]
    order = list(range(len(lengths)))
    for order in (order, order[::-1]):
        packed = run(order)
        for result, index in zip(packed, order, strict=True):
            assert torch.equal(result.view(torch.int16), independent[index].view(torch.int16))


@pytest.mark.parametrize('rows', [49, 192])
@torch.inference_mode()
def test_interleaved_bf16_experts_keep_the_triton_fallback_after_two_loads(monkeypatch, rows):
    from lmdeploy.pytorch.backends.cuda.moe import qwen4_bf16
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

    # Verify FlashInfer SM90 path covers the former 49..511 dead zone
    # (outputs reach ~100 in BF16 where 1 ULP is 0.5).
    if qwen4_bf16.has_flashinfer_moe():
        fi_out = impl.forward(x, route_weights, ids, packed, w2)
        torch.testing.assert_close(fi_out, native, atol=0.5, rtol=2e-2)

    # Verify Triton fallback remains bit-exact after two in-place loads.
    monkeypatch.setattr(qwen4_bf16, 'has_flashinfer_moe', lambda: False)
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
    packed = hc.impl._packed_down_inject
    assert packed is not None
    # Non-aliasing backend buffer: parameters retain independent storage.
    assert packed.data_ptr() != down.data_ptr()
    assert packed.data_ptr() != inject.data_ptr()
    assert packed.shape == (272, 8192)
    assert torch.all(packed[:256] == 1) and torch.all(packed[256:260] == 2)
    assert torch.count_nonzero(packed[260:]) == 0

    down.fill_(3)
    inject.fill_(4)
    hc.process_weights_after_loading()
    assert hc.impl._packed_down_inject is packed
    assert hc.input_mix_weight_down.weight is down and hc.block_inject_weight.weight is inject
    assert torch.all(packed[:256] == 3) and torch.all(packed[256:260] == 4)
    assert torch.count_nonzero(packed[260:]) == 0
    assert '_down_inject_weight' not in hc.state_dict()


@torch.inference_mode()
def test_gdn_decode_graph_owns_only_valid_destinations_with_strided_pools():
    from lmdeploy.pytorch.kernels.cuda.qwen4_gated_delta import decode_conv, decode_recurrent

    gen = torch.Generator(device='cuda').manual_seed(286)
    units, key_heads, value_heads = 12, 2, 4
    channels = (2 * key_heads + value_heads) * 128

    def rand(shape, dtype):
        return torch.randn(shape, generator=gen, device='cuda', dtype=dtype) * 0.125

    # Both pools have a nonzero storage offset, a per-unit gap, and an
    # allocated neighbor past the last legal unit to detect boundary writes.
    conv_backing = rand((units + 1, 2, channels, 3), torch.bfloat16)
    recurrent_backing = rand((units + 1, 2, value_heads, 128, 128), torch.float32)
    conv, recurrent = conv_backing[:units, 1], recurrent_backing[:units, 1]
    conv[0].zero_()
    recurrent[0].zero_()
    source_ids = [1, 2, -1, units, 3, 4, 1, 0, 3, units - 2]
    dest_ids = [5, 2, 6, 8, 0, units, -1, 7, -2, units - 1]
    source = torch.tensor(source_ids, device='cuda')
    dest = torch.tensor(dest_ids, device='cuda')
    rows = len(source_ids)
    x = rand((rows, channels), torch.bfloat16)
    weight = rand((channels, 4), torch.bfloat16)
    a = rand((rows, value_heads), torch.bfloat16)
    b = rand((rows, value_heads), torch.bfloat16)
    a_log = rand((value_heads,), torch.float32)
    dt_bias = rand((value_heads,), torch.float32)

    def run(x_row, a_row, b_row, conv_pool, state_pool, src, dst):
        filtered = decode_conv(x_row, weight, conv_pool, src, dst)
        out = decode_recurrent(filtered, a_row, b_row, a_log, dt_bias, state_pool, src, dst, key_heads, value_heads)
        return filtered, out

    before_conv, before_state = conv_backing.clone(), recurrent_backing.clone()
    eager = run(x, a, b, conv, recurrent, source, dest)
    after_conv, after_state = conv_backing.clone(), recurrent_backing.clone()
    expected_conv, expected_state = before_conv.clone(), before_state.clone()
    for i, (src, dst) in enumerate(zip(source_ids, dest_ids, strict=True)):
        if not 0 <= src < units:
            assert all(torch.count_nonzero(value[i]) == 0 for value in eager)
            continue
        # A private scratch destination observes the same read even when
        # the submitted destination is zero, negative or out of range.
        isolated_conv = before_conv.clone()
        isolated_state = before_state.clone()
        reference_dst = torch.tensor([6], device='cuda')
        isolated = run(x[i:i+1], a[i:i+1], b[i:i+1], isolated_conv[:units, 1], isolated_state[:units, 1],
                       source[i:i+1], reference_dst)
        for actual, expected in zip(eager, isolated, strict=True):
            assert torch.equal(actual[i:i+1].view(torch.int16), expected.view(torch.int16))
        if 0 < dst < units:
            expected_conv[dst, 1] = isolated_conv[6, 1]
            expected_state[dst, 1] = isolated_state[6, 1]
            assert torch.equal(expected_conv[dst, 1, :, :2], before_conv[src, 1, :, 1:])
            assert torch.equal(expected_conv[dst, 1, :, 2], x[i])
            assert not torch.equal(expected_state[dst, 1], before_state[dst, 1])
    assert torch.equal(after_conv.view(torch.int16), expected_conv.view(torch.int16))
    assert torch.equal(after_state.view(torch.int32), expected_state.view(torch.int32))

    conv_backing.copy_(before_conv)
    recurrent_backing.copy_(before_state)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(x, a, b, conv, recurrent, source, dest)
    graph.replay()
    for actual, expected in zip(captured, eager, strict=True):
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(conv_backing.view(torch.int16), expected_conv.view(torch.int16))
    assert torch.equal(recurrent_backing.view(torch.int32), expected_state.view(torch.int32))

    # Change the device buffers at the same addresses after capture.
    conv_backing.copy_(before_conv)
    recurrent_backing.copy_(before_state)
    source.fill_(-1)
    dest.fill_(units - 1)
    graph.replay()
    assert all(torch.count_nonzero(value) == 0 for value in captured)
    assert torch.equal(conv_backing.view(torch.int16), before_conv.view(torch.int16))
    assert torch.equal(recurrent_backing.view(torch.int32), before_state.view(torch.int32))


@torch.inference_mode()
def test_gdn_native_prefill_exports_only_owned_nonempty_rows(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import CudaCompactGatedDeltaMeta
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata
    from lmdeploy.pytorch.devices import DeviceContext, get_device_manager
    from lmdeploy.pytorch.model_inputs import BuildModelContext
    from lmdeploy.pytorch.models.patch import build_model_context
    from lmdeploy.pytorch.models.qwen4 import Qwen4GatedDeltaNet

    config = SimpleNamespace(hidden_size=128, hidden_act='silu', rms_norm_eps=1e-6, linear_conv_kernel_dim=4,
                             linear_key_head_dim=128, linear_value_head_dim=128, linear_num_key_heads=2,
                             linear_num_value_heads=4)
    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import hopper_chunk_gdn

    device = torch.device('cuda')
    chunk_gdn = hopper_chunk_gdn()
    if chunk_gdn is None:
        pytest.skip('Requires the FlashInfer Hopper GDN API')
    build_ctx = BuildModelContext(state_cache_is_indexed=True)
    with get_device_manager().context(DeviceContext('cuda')), build_model_context(build_ctx):
        layer = Qwen4GatedDeltaNet(config, 0, torch.bfloat16, device, output_gate_activation='sigmoid')
    gen = torch.Generator(device=device).manual_seed(854)
    for param in layer.parameters():
        param.uniform_(-0.12, 0.12, generator=gen)

    units = 10
    lengths = [0, 1, 2, 3, 1, 2, 2, 1, 4]
    source_ids = [2, 1, 0, 3, 4, 2, -1, units, 5]
    dest_ids = [8, 1, 7, 0, -1, units, 6, 9, 9]
    source = torch.tensor(source_ids, device=device)
    dest = torch.tensor(dest_ids, device=device)[:, None]
    prefill = SSMPrefillMetadata.from_lengths(lengths, [0 if i == 0 else 8 for i in source_ids]).to_device(device)
    ids = SSMStateMetadata(dest, source, dest)
    meta = CudaCompactGatedDeltaMeta(sum(lengths), False, ids, prefill)

    conv_backing = torch.randn((units + 1, 2, layer.conv_dim, 3), device=device, dtype=torch.bfloat16, generator=gen)
    ssm_backing = torch.randn((units + 1, 2, layer.num_v_heads, 128, 128), device=device, generator=gen) * 0.125
    conv, ssm = conv_backing[:units, 1], ssm_backing[:units, 1]
    conv[0].zero_()
    ssm[0].zero_()
    hidden = torch.randn((1, sum(lengths), config.hidden_size), device=device, dtype=torch.bfloat16, generator=gen)
    projected = layer.in_proj_qkv(hidden)[0]
    expected_conv, expected_ssm = conv_backing.clone(), ssm_backing.clone()
    events = []

    def scan(*args, **kwargs):
        initial = kwargs['initial_state'].clone()
        core, final = chunk_gdn(*args, **kwargs)
        events.append((initial, final))
        return core, final

    monkeypatch.setattr(layer.gated_delta.impl, 'hopper_chunk_gdn', lambda: scan)
    out = layer(hidden, (conv, ssm), meta)
    assert out.shape == hidden.shape and torch.isfinite(out).all()
    ((initial, final),) = events
    start = 0
    for i, (length, src, dst) in enumerate(zip(lengths, source_ids, dest_ids, strict=True)):
        valid_source = 0 <= src < units
        if valid_source:
            assert torch.equal(initial[i], expected_ssm[src, 1])
        else:
            assert torch.count_nonzero(initial[i]) == 0
        if valid_source and 0 < dst < units and length:
            qkv = projected[start:start+length].T
            expected_conv[dst, 1] = torch.cat((expected_conv[src, 1], qkv), dim=-1)[:, -3:]
            expected_ssm[dst, 1] = final[i]
        start += length
    assert torch.equal(conv_backing.view(torch.int16), expected_conv.view(torch.int16))
    assert torch.equal(ssm_backing.view(torch.int32), expected_ssm.view(torch.int32))


@torch.inference_mode()
@pytest.mark.parametrize(('lengths', 'steps'), [([547, 65], (512, 64)), ([115] * 5, (64,) * 5)])
def test_native_gdn_checkpoint_observes_the_same_packed_prefill(monkeypatch, lengths, steps):
    from dataclasses import replace
    from types import SimpleNamespace

    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import CudaCompactGatedDeltaMeta
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata
    from lmdeploy.pytorch.devices import DeviceContext, get_device_manager
    from lmdeploy.pytorch.model_inputs import BuildModelContext
    from lmdeploy.pytorch.models.patch import build_model_context
    from lmdeploy.pytorch.models.qwen4 import Qwen4GatedDeltaNet
    from lmdeploy.pytorch.qwen4_prefill import _supports_periodic_checkpoints, plan_qwen4_prefill_checkpoints

    if not _supports_periodic_checkpoints():
        pytest.skip('Requires the FlashInfer periodic checkpoint API')
    device = torch.device('cuda')
    config = SimpleNamespace(hidden_size=128, hidden_act='silu', rms_norm_eps=1e-6, linear_conv_kernel_dim=4,
                             linear_key_head_dim=128, linear_value_head_dim=128, linear_num_key_heads=16,
                             linear_num_value_heads=32)
    with get_device_manager().context(DeviceContext('cuda')), build_model_context(
            BuildModelContext(state_cache_is_indexed=True)):
        layer = Qwen4GatedDeltaNet(config, 0, torch.bfloat16, device, output_gate_activation='sigmoid')
    gen = torch.Generator(device=device).manual_seed(716)
    for param in layer.parameters():
        param.uniform_(-0.1, 0.1, generator=gen)

    batch = len(lengths)
    histories = [64] * batch
    steps, layout = plan_qwen4_prefill_checkpoints(lengths, histories, tuple(64 + n for n in steps), is_chunk=False)
    checkpoint_ids = [2 * batch + row + 1 if step else -1 for row, step in enumerate(steps)]
    base = SSMPrefillMetadata.from_lengths(lengths, histories)
    observed = SSMPrefillMetadata.from_lengths(
        lengths, histories, checkpoint_ids=checkpoint_ids,
        checkpoint_offsets=[step - history if step else 0 for step, history in zip(steps, histories, strict=True)])
    observed = replace(observed, **layout)
    sources = torch.arange(1, batch + 1, device=device)
    targets = (sources + batch)[:, None].contiguous()
    ids = SSMStateMetadata(targets, sources, targets)
    units = 3 * batch + 2
    conv = torch.randn(units, layer.conv_dim, 3, device=device, dtype=torch.bfloat16, generator=gen)
    state = torch.randn(units, 32, 128, 128, device=device, generator=gen) * 0.01
    hidden = torch.randn(1, sum(lengths), 128, device=device, dtype=torch.bfloat16, generator=gen)
    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import hopper_chunk_gdn

    scan = hopper_chunk_gdn()
    scratch = []

    def observe(*args, **kwargs):
        result = scan(*args, **kwargs)
        scratch.append(kwargs.get('state_checkpoints'))
        return result

    monkeypatch.setattr(layer.gated_delta.impl, 'hopper_chunk_gdn', lambda: observe)

    def run(prefill):
        pool = conv.clone(), state.clone()
        meta = CudaCompactGatedDeltaMeta(sum(lengths), False, ids, prefill.to_device(device))
        return layer(hidden, pool, meta), pool

    baseline, expected = run(base)
    output, pools = run(observed)
    assert torch.equal(output, baseline)
    assert scratch[0] is None and scratch[1].size(0) <= batch
    qkv = layer.in_proj_qkv(hidden)[0]
    for index, row in enumerate(observed.checkpoint_requests.tolist()):
        if row >= 0:
            boundary = base.cu_seqlens[row].item() + steps[row] - histories[row]
            slot = checkpoint_ids[row]
            expected[0][slot] = qkv[boundary - 3:boundary].T
            expected[1][slot] = scratch[1][index]
    assert torch.equal(pools[0].view(torch.int16), expected[0].view(torch.int16))
    assert torch.equal(pools[1].view(torch.int32), expected[1].view(torch.int32))
