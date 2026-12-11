# Copyright (c) OpenMMLab. All rights reserved.
from functools import partial

import numpy as np
import pytest
import torch
from test_ncp import make_config, make_model
from test_ncp_cache import make_inputs

from lmdeploy.pytorch.backends.gated_delta_chunk import GatedDeltaChunkMetadata
from lmdeploy.pytorch.config import CacheConfig
from lmdeploy.pytorch.configurations import AutoModelConfigBuilder
from lmdeploy.pytorch.engine.cache_engine import CacheEngine, StateCacheEngine
from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.plan import build_block_cache_plan
from lmdeploy.pytorch.engine.model_agent.agent import model_forward
from lmdeploy.pytorch.model_inputs import BuildModelContext, SequenceInfo
from lmdeploy.pytorch.models.ncp.cache import GDN_STATE_NAMES
from lmdeploy.pytorch.models.ncp.metadata import iter_ncp_phases
from lmdeploy.pytorch.nn.gated_delta import GatedDeltaChunkWorkspace
from lmdeploy.pytorch.strategies.ar.model_inputs import get_model_inputs_next_decoding, index_select_model_inputs


@pytest.mark.parametrize('history', [63, 64, 66, 127])
def test_decode_advances_one_row_from_request_state(history):
    plan = GatedDeltaChunkMetadata.build([history], [0, 1], [3], 'cpu')
    assert plan.num_tokens == 1 and plan.decode_only
    assert plan.state_ids.tolist() == [3]
    assert not plan.convolutions


@pytest.mark.parametrize('ids', [[0], [1, 1], [-1]])
def test_metadata_rejects_invalid_slot_identity(ids):
    with pytest.raises(ValueError, match='distinct positive'):
        GatedDeltaChunkMetadata.build([0] * len(ids), list(range(len(ids) + 1)), ids, 'cpu')


def test_metadata_grouping_and_empty_concept():
    plan = GatedDeltaChunkMetadata.build([0, 66, 127], [0, 65, 68, 69], [4, 2, 1], 'cpu')
    assert [g.kind for g in plan.convolutions] == ['initial', 'append', 'decode']
    assert plan.cu_seqlens_cpu.tolist() == [0, 65, 68, 69]
    assert plan.state_ids.tolist() == [4, 2, 1]
    assert sum(g.rows.numel() for g in plan.convolutions) == 69
    assert plan.input_slots.tolist() == [0, 2, 1]
    assert [g.slots.tolist() for g in plan.convolutions] == [[4], [2], [1]]
    assert plan._chunk_indices is None
    assert plan._chunk_offsets is None
    assert plan.convolutions[1]._conv_chunks is None
    assert plan.chunk_indices.tolist() == [[0, 0], [0, 1], [1, 0], [2, 0]]
    assert plan.chunk_offsets.tolist() == [0, 2, 3, 4]
    assert plan.convolutions[1].conv_chunks.tolist() == [[0, 0]]
    eager = GatedDeltaChunkMetadata.build([0, 66, 127], [0, 65, 68, 69], [4, 2, 1], 'cpu', include_chunk_indices=True)
    assert eager._chunk_indices is not None
    assert torch.equal(eager.chunk_indices, plan.chunk_indices)
    assert torch.equal(eager.chunk_offsets, plan.chunk_offsets)
    assert torch.equal(eager.convolutions[1].conv_chunks, plan.convolutions[1].conv_chunks)
    conv_only = GatedDeltaChunkMetadata.build([0, 66, 127], [0, 65, 68, 69], [4, 2, 1], 'cpu',
                                              include_chunk_indices=False, include_conv_chunks=True)
    assert conv_only._chunk_indices is conv_only._chunk_offsets is None
    assert conv_only.convolutions[1]._conv_chunks is not None
    assert torch.equal(conv_only.convolutions[1].conv_chunks, plan.convolutions[1].conv_chunks)
    cold = GatedDeltaChunkMetadata.build([0, 0], [0, 65, 68], [4, 2], 'cpu')
    assert cold.input_slots is None
    assert cold.convolutions[0].rows is None
    empty = GatedDeltaChunkMetadata.build([], [0], [], 'cpu')
    assert empty.num_tokens == 0
    assert not empty.convolutions


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason='Hopper append dispatch')
@pytest.mark.parametrize(('starts', 'offsets', 'recurrent'), [
    ([4096], [0, 256], True),
    ([4096], [0, 257], False),
    ([4096, 1024], [0, 256, 512], True),
    ([4096, 1024, 24], [0, 256, 512, 513], False),
    ([0, 4096], [0, 8, 136], False),
    ([0], [0, 512], False),
    ([4096], [0, 1], False),
])
def test_gdn_operator_packs_indices_for_selected_path(starts, offsets, recurrent):
    from lmdeploy.pytorch.backends.gated_delta_chunk import GatedDeltaChunkBuildSpec
    from lmdeploy.pytorch.kernels.cuda.ncp.dispatch import use_gdn_recurrent_append
    from lmdeploy.pytorch.nn.gated_delta import GatedDeltaChunk

    op = GatedDeltaChunk(GatedDeltaChunkBuildSpec(1, 2, 128, 128, 4, 1e-6))
    slots = tuple(range(1, len(starts) + 1))
    ref = GatedDeltaChunkMetadata.build(starts, offsets, slots, 'cpu')
    plan = op.build_metadata(starts, offsets, slots, 'cuda')
    assert use_gdn_recurrent_append(plan.max_warm_append, plan.num_tokens, plan.state_ids.device) is recurrent
    base = plan.cu_seqlens.untyped_storage().data_ptr()

    def check_index(actual, expected):
        assert actual.untyped_storage().data_ptr() == base
        assert torch.equal(actual.cpu(), expected)

    if recurrent or plan.decode_only:
        assert plan._chunk_indices is plan._chunk_offsets is None
    else:
        check_index(plan.chunk_indices, ref.chunk_indices)
        check_index(plan.chunk_offsets, ref.chunk_offsets)
    for group, expected in zip(plan.convolutions, ref.convolutions):
        if group.kind == 'append':
            check_index(group.conv_chunks, expected.conv_chunks)
        else:
            assert group.conv_chunks is None


def make_gdn_model(rows=256, requests=3):
    config = make_config(linear_key_head_dim=128, linear_value_head_dim=128)
    context = BuildModelContext(max_batch_size=requests, max_prefill_token_num=rows)
    # This fixture tests the GDN operator with a small input width, not an
    # executable NCP model. Build its parameter tree on CPU, then move it.
    model = make_model(config, device='cpu', build_model_ctx=context).cuda()
    model.model.gdn_workspace = GatedDeltaChunkWorkspace(
        model.model.encoder.layers[0].attention.gdn.spec, requests, rows, torch.bfloat16, 'cuda')
    model_config = AutoModelConfigBuilder.build(config)
    model_config.dtype = torch.bfloat16
    cache = CacheConfig(requests, 64, 0, 8, kernel_block_size=64,
                        num_state_caches=requests + 2, states_shapes=model_config.states_shapes)
    state = StateCacheEngine(cache, model_config)
    # One nonzero product per projection row removes GEMM-shape rounding from
    # the full-prefix/streaming comparison, isolating temporal state arithmetic.
    with torch.no_grad():
        for stage in (model.model.encoder, model.model.predictor, model.model.decoder):
            for layer in stage.layers:
                if not hasattr(layer.attention, 'gdn'):
                    continue
                gdn = layer.attention
                gdn.in_proj.weight.zero_()
                indices = torch.arange(gdn.in_proj.weight.shape[0], device='cuda')
                gdn.in_proj.weight[indices, indices % config.hidden_size] = 0.25
                gdn.out_proj.weight.zero_()
                indices = torch.arange(config.hidden_size, device='cuda')
                gdn.out_proj.weight[indices, indices] = 0.5
                gdn.conv1d.weight.fill_(0.25)
                gdn.out_norm.weight.zero_()
                gdn.A_log.zero_()
                gdn.dt_bias.fill_(-2)
    return model, model_config, cache, state


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA GDN slot addressing')
@torch.inference_mode()
def test_mixed_prefill_skips_cold_and_padding_state():
    model, cfg, cache, clean = make_gdn_model()
    poisoned = StateCacheEngine(cache, cfg)
    layer = model.model.encoder.layers[0].attention
    generator = torch.Generator().manual_seed(81)
    inputs = torch.randn(13, 16, generator=generator).to(device='cuda', dtype=torch.bfloat16)
    plan = GatedDeltaChunkMetadata.build([0, 66, 130], [0, 5, 12, 13], [3, 1, 2], 'cuda')
    clean_state = layer.get_state_caches(clean.named_state_caches)
    other_state = layer.get_state_caches(poisoned.named_state_caches)
    for name, values in clean_state.items():
        values.fill_(0.125)
        other_state[name].copy_(values)
        other_state[name][0].fill_(float('nan'))
        other_state[name][3].fill_(float('nan'))
    def run(state):
        return layer(inputs, inputs * 2, inputs * 0.5, plan, state.named_state_caches, model.model.gdn_workspace)
    reference, actual = run(clean), run(poisoned)
    assert torch.isfinite(reference).all() and torch.equal(actual, reference)
    for name, values in other_state.items():
        assert torch.equal(values[1:4], clean_state[name][1:4])
        assert values[0].isnan().all()
        assert (values[4:] == 0.125).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA GDN arithmetic')
@torch.inference_mode()
def test_full_prefill_matches_chunked_prefill_and_decode(monkeypatch):
    model, cfg, cache, full_state = make_gdn_model()
    incremental = StateCacheEngine(cache, cfg)
    layer = model.model.encoder.layers[0].attention
    workspace = model.model.gdn_workspace
    x = torch.randn(129, 16, generator=torch.Generator().manual_seed(87)).to(device='cuda', dtype=torch.bfloat16)
    full = layer(x, x * 2, x * 0.5, GatedDeltaChunkMetadata.build([0], [0, 129], [1], 'cuda'),
                 full_state.named_state_caches, workspace)
    from lmdeploy.pytorch.kernels.cuda import packed_linear as kernel

    projected_rows = {}
    projection_weights = (*layer.in_proj.weight.split(layer.split_sizes), layer.out_proj.weight)
    linear = kernel.packed_linear

    def track_rows(input, weight, *args, **kwargs):
        projected_rows[weight.data_ptr()] = input.shape[0]
        return linear(input, weight, *args, **kwargs)

    monkeypatch.setattr(kernel, 'packed_linear', track_rows)
    native_linear = torch.nn.functional.linear

    def track_linear(input, weight, *args, **kwargs):
        projected_rows[weight.data_ptr()] = input.shape[0]
        return native_linear(input, weight, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, 'linear', track_linear)

    from lmdeploy.pytorch.kernels.cuda import gated_delta_rule
    recurrent = gated_delta_rule.fused_recurrent_gated_delta_rule
    checked_steps = []

    from lmdeploy.pytorch import envs as _envs
    expected_state_dtype = torch.float32 if _envs.fp32_mamba_ssm_dtype else torch.bfloat16

    def check_step(q, k, v, g, beta, **kwargs):
        slots = kwargs['state_indices']
        state = kwargs['initial_state']
        assert (state.dtype == expected_state_dtype
                and kwargs['transpose_state_layout'] and kwargs['use_qk_l2norm_in_kernel'])
        prior = state.index_select(0, slots).transpose(-1, -2).float() * g[:, 0, :, None, None].float().exp()
        key = k[:, 0].float()
        query = q[:, 0].float()
        key = (key * torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-6)).unsqueeze(-1)
        query = query * torch.rsqrt(query.square().sum(-1, keepdim=True) + 1e-6)
        delta = (v[:, 0].float() - (prior * key).sum(-2)) * beta[:, 0, :, None].float()
        expected = prior + key * delta.unsqueeze(-2)
        expected_output = (expected * query.unsqueeze(-1)).sum(-2) * (q.shape[-1] ** -0.5)
        result = recurrent(q, k, v, g, beta, **kwargs)
        torch.testing.assert_close(state.index_select(0, slots), expected.transpose(-1, -2).to(state.dtype),
                                   atol=2e-6, rtol=0.008)
        torch.testing.assert_close(result[0][:, 0].float(), expected_output, atol=1e-4, rtol=0.005)
        checked_steps.append(len(slots))
        return result

    monkeypatch.setattr(gated_delta_rule, 'fused_recurrent_gated_delta_rule', check_step)
    outputs, start = [], 0
    for count in [63, 1, 1, 1, 1, 60, 1, 1]:
        part = x[start:start + count]
        meta = GatedDeltaChunkMetadata.build([start], [0, count], [1], 'cuda')
        outputs.append(layer(part, part * 2, part * 0.5, meta, incremental.named_state_caches, workspace))
        active = (*projection_weights[:4], projection_weights[-1]) if meta.decode_only else projection_weights
        assert projected_rows == {weight.data_ptr(): count for weight in active}
        projected_rows.clear()
        start += count
    assert checked_steps == [1] * 6
    # Chunk prefill and recurrent decode round different intermediates in BF16.
    torch.testing.assert_close(torch.cat(outputs), full, rtol=0.01, atol=0.002)
    a, b = layer.get_state_caches(full_state.named_state_caches), layer.get_state_caches(incremental.named_state_caches)
    assert a.keys() == b.keys() == {'gdn_conv', 'gdn_recurrent'}
    torch.testing.assert_close(a['gdn_conv'][1], b['gdn_conv'][1], rtol=0, atol=0)
    torch.testing.assert_close(a['gdn_recurrent'][1], b['gdn_recurrent'][1], rtol=0.01, atol=1e-4)
    assert not incremental.allocation.pools[0].tensor[0].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA GDN framework integration')
@torch.inference_mode()
def test_model_forward_two_clocks_reorder_and_inactive_predictor(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda import gated_delta_rule

    calls = []
    recurrent = gated_delta_rule.fused_recurrent_gated_delta_rule

    def capture(q, k, v, *args, **kwargs):
        calls.append((q.shape[0], tuple(x.stride() for x in (q, k, v))))
        return recurrent(q, k, v, *args, **kwargs)

    monkeypatch.setattr(gated_delta_rule, 'fused_recurrent_gated_delta_rule', capture)
    model, cfg, cache, state = make_gdn_model()
    plan = build_block_cache_plan(cfg, cache, 1, partial(collect_block_cache_requests, model))
    blocks = CacheEngine(cache, block_cache_plan=plan)

    class GDNConsumer(type(model)):
        def prepare_inputs_for_generation(self, *args, **kwargs):
            inputs = super().prepare_inputs_for_generation(*args, **kwargs)
            meta = inputs['ncp_metadata']
            inputs['gdn_metadata'] = tuple(GatedDeltaChunkMetadata.build(
                stage.history_lengths, stage.query_offsets, stage.state_ids, 'cuda')
                for stage in (meta.text, meta.concept))
            inputs['gdn_workspace'] = self.model.gdn_workspace
            return inputs

        def forward(self, input_ids, ncp_metadata, gdn_metadata, gdn_workspace, state_caches, **kwargs):
            rows = ncp_metadata.text.num_tokens
            x = torch.nn.functional.one_hot(input_ids.flatten()[:rows] % 16, 16).to(torch.bfloat16)
            output = self.model.encoder.layers[0].attention(x, x, x, gdn_metadata[0], state_caches, gdn_workspace)
            saved = output.clone()
            indices = torch.tensor(ncp_metadata.concept_text_indices, device=x.device, dtype=torch.long)
            concepts = x.index_select(0, indices)
            self.model.predictor.layers[0].attention(concepts, concepts, concepts, gdn_metadata[1],
                                                    state_caches, gdn_workspace)
            assert torch.equal(output, saved)  # Output must not alias the reused workspace.
            return output

    consumer = GDNConsumer(model.config, model.ctx_mgr, dtype=torch.bfloat16, device='cpu').cuda()
    consumer.load_state_dict(model.state_dict())
    consumer.model.gdn_workspace = model.model.gdn_workspace
    inputs = make_inputs([0, 0, 0], [63, 64, 65], [1, 2, 3], device='cuda')
    result = model_forward(consumer, inputs, cfg, blocks, state)
    assert result['hidden_states'].shape == (192, 16)
    pred = consumer.model.predictor.layers[0].attention.get_state_caches(state.named_state_caches)
    assert set(pred) == {'gdn_conv', 'gdn_recurrent'}
    previous = pred['gdn_recurrent'].clone()
    inactive = pred['gdn_conv'][[2, 3]].clone()
    decode = get_model_inputs_next_decoding(inputs, torch.tensor([2, 3, 4], device='cuda'), 1, None)
    decode = index_select_model_inputs(decode, torch.tensor([2, 0, 1], device='cuda'), np.array([2, 0, 1]))
    result = model_forward(consumer, decode, cfg, blocks, state)
    assert result['hidden_states'].shape == (3, 16)
    assert torch.equal(pred['gdn_conv'][[2, 3]], inactive)
    assert torch.equal(pred['gdn_recurrent'][[0, 2, 3]], previous[[0, 2, 3]])
    assert not torch.equal(pred['gdn_recurrent'][1], previous[1])
    assert calls[-1][0] == 1
    first_strides = calls[-1][1]
    # Process three independent requests at their next concept position.
    layer = consumer.model.predictor.layers[0].attention
    rows = torch.ones(3, 16, device='cuda', dtype=torch.bfloat16)
    layer(rows, rows, rows, GatedDeltaChunkMetadata.build([16, 16, 16], [0, 1, 2, 3], [1, 2, 3], 'cuda'),
          state.named_state_caches, model.model.gdn_workspace)
    batch, three_strides = calls[-1]
    assert batch == 3 and [s[1] for s in three_strides] == [s[1] for s in first_strides]
    # V is a slice of the convolution output. Its leading stride matters only for multiple rows.
    layer(rows[:2], rows[:2], rows[:2], GatedDeltaChunkMetadata.build([17, 17], [0, 1, 2], [1, 2], 'cuda'),
          state.named_state_caches, model.model.gdn_workspace)
    assert calls[-1] == (2, three_strides)
    snapshot = state.allocation.pools[0].tensor.clone()
    result = model_forward(consumer, decode.clone(is_dummy=True), cfg, blocks, state)
    assert result['hidden_states'].shape == (0, 16)
    assert torch.equal(state.allocation.pools[0].tensor, snapshot)
    assert not state.allocation.pools[0].tensor[0].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA workspace bound')
@torch.inference_mode()
def test_workspace_overflow_and_invalid_slot_do_not_mutate_state():
    model, _, _, state = make_gdn_model()
    layer = model.model.encoder.layers[0].attention
    small = GatedDeltaChunkWorkspace(layer.gdn.spec, 1, 32, torch.bfloat16, 'cuda')
    pointers = [buffer.data_ptr() for buffer in small.buffers()]
    x = torch.zeros(33, 16, dtype=torch.bfloat16, device='cuda')
    before = state.allocation.pools[0].tensor.clone()
    with pytest.raises(ValueError, match='workspace'):
        layer(x, x, x, GatedDeltaChunkMetadata.build([0], [0, 33], [1], 'cuda'), state.named_state_caches, small)
    with pytest.raises(ValueError, match='slot allocation'):
        layer(x[:1], x[:1], x[:1], GatedDeltaChunkMetadata.build([0], [0, 1], [99], 'cuda'),
              state.named_state_caches, small)
    assert torch.equal(before, state.allocation.pools[0].tensor)
    assert [buffer.data_ptr() for buffer in small.buffers()] == pointers
    assert small.nbytes == sum(t.numel() * t.element_size() for t in small.buffers())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA decode graph state')
@pytest.mark.parametrize('padding', [0, 2])
@torch.inference_mode()
def test_decode_graph_refreshes_recurrent_slots(padding):
    from lmdeploy.pytorch.backends.gated_delta_chunk import GatedDeltaDecodeMetadata

    model, cfg, cache, reference = make_gdn_model()
    replay = StateCacheEngine(cache, cfg)
    layer = model.model.encoder.layers[0].attention
    workspace = model.model.gdn_workspace
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(125, 16, generator=rng).to('cuda', torch.bfloat16)
    pre = GatedDeltaChunkMetadata.build([0, 0], [0, 62, 125], [1, 2], 'cuda')
    for state in (reference, replay):
        layer(x, x, x, pre, state.named_state_caches, workspace)
    q = x[:2 + padding].clone()
    dummies = [0] * padding
    plan = GatedDeltaDecodeMetadata(torch.tensor([1, 2] + dummies, device='cuda'))

    def run(state, metadata, rows=q):
        return layer(rows, rows, rows, metadata, state.named_state_caches, workspace)

    run(replay, plan)
    ref = layer.get_state_caches(reference.named_state_caches)
    dst = layer.get_state_caches(replay.named_state_caches)
    for name in ref:
        ref[name][0].fill_(1)
        dst[name].copy_(ref[name])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run(replay, plan)
    history = {1: 62, 2: 63}
    for order in ([1, 2], [2, 1], [2, 1], [1, 2], [1, 2], [2, 1]):
        starts = [history[i] for i in order]
        q[:2].copy_(x[starts])
        plan.slots.copy_(torch.tensor(order + dummies, device='cuda'))
        expected = run(reference, GatedDeltaChunkMetadata.build(starts, [0, 1, 2], order, 'cuda'), q[:2])
        graph.replay()
        torch.testing.assert_close(out[:2], expected, atol=0, rtol=0)
        for name in ref:
            torch.testing.assert_close(dst[name], ref[name], atol=0, rtol=0)
        for i in order:
            history[i] += 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA convolution with request state')
def test_indexed_conv_rolls_three_history_rows_and_skips_padding():
    from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import conv_update

    generator = torch.Generator(device='cuda').manual_seed(31)
    options = dict(generator=generator, device='cuda', dtype=torch.bfloat16)
    # Slicing a larger cache pool leaves padding between state slots.
    state = torch.randn(7, 23, 3, **options)[:, :17]
    reference = state.clone()
    weight = torch.randn(17, 4, **options)
    for order in ([3, 1, 0, 0], [1, 5, 0, 0], [5, 3, 0, 0]):
        slots = torch.tensor(order, device='cuda')
        x = torch.randn(4, 1, 17, **options)
        window = torch.cat((reference.index_select(0, slots), x.transpose(1, 2)), dim=-1)
        total = (window.float() * weight.float()).sum(-1)
        want = (total * total.sigmoid()).bfloat16().unsqueeze(1)
        reference.index_copy_(0, slots[:2], window[:2, :, 1:])
        got, _ = conv_update(x, state, weight, slots)
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        torch.testing.assert_close(state, reference, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA packed convolution')
def test_warm_conv_append_matches_four_tap_reference_with_reordered_strided_slots():
    from fla.modules.conv.triton.ops import causal_conv1d_fwd

    from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import conv_append

    gen = torch.Generator(device='cuda').manual_seed(226)
    options = dict(generator=gen, device='cuda', dtype=torch.bfloat16)
    lengths = [2, 3, 15, 16, 17, 65]
    slots = [6, 2, 4, 1, 7, 3]
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    group, = GatedDeltaChunkMetadata.build([9] * len(slots), offsets, slots, 'cuda').convolutions
    channels = 257
    bank = torch.randn(9, channels + 5, 3, **options)
    state = bank[:, :channels]
    weight = torch.randn(channels, 4, **options)
    for _ in range(2):
        x = torch.randn(offsets[-1], channels, **options)
        expected = bank.clone()
        previous = torch.nn.functional.pad(state.index_select(0, group.slots), (1, 0))
        ref, final = causal_conv1d_fwd(x.unsqueeze(0), weight, None, None, initial_state=previous,
                                       activation='silu', output_final_state=True, cu_seqlens=group.cu_seqlens,
                                       cu_seqlens_cpu=group.cu_seqlens_cpu)
        expected[:, :channels].index_copy_(0, group.slots, final[..., 1:])
        assert torch.equal(conv_append(x, state, weight, group), ref[0])
        assert torch.equal(bank, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA GDN output gate')
def test_gated_rms_norm_reads_strided_gate_and_rounds_before_silu():
    from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import gated_rms_norm, zero_centered_rms_norm

    generator = torch.Generator(device='cuda').manual_seed(17)
    options = dict(generator=generator, device='cuda', dtype=torch.bfloat16)
    x = torch.randn(7, 3, 128, **options)
    x[0].zero_()
    gate = torch.randn(7, 3 * 128 + 6, **options)[:, :3 * 128]
    weight = torch.randn(128, **options)
    norm = zero_centered_rms_norm(x, weight, 1e-6)
    expected = (norm.float() * torch.nn.functional.silu(gate.reshape_as(x).float())).to(x.dtype)
    out = gated_rms_norm(x, gate, weight, 1e-6)
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=0.008)
    # Skipping the intermediate rounding changes many outputs by one BF16 ULP.
    assert (out == expected).float().mean().item() > 0.995


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA separated GDN projections')
def test_separate_qkv_convolution_matches_packed_input_and_cache():
    from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import conv_update

    generator = torch.Generator(device='cuda').manual_seed(11)
    options = dict(generator=generator, device='cuda', dtype=torch.bfloat16)
    q, k, v = (torch.randn(4, width, **options) for width in (128, 128, 256))
    w = torch.randn(512, 4, **options)
    expected_state = torch.randn(6, 512, 3, **options)
    actual_state = expected_state.clone()
    for order in ([2, 5, 0, 0], [5, 1, 0, 0], [1, 2, 0, 0]):
        slots = torch.tensor(order, device='cuda')
        packed = torch.cat((q, k, v), dim=-1).unsqueeze(1)
        expected, _ = conv_update(packed, expected_state, w, slots)
        out, _ = conv_update(q.unsqueeze(1), actual_state, w, slots, key=k, value=v)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        torch.testing.assert_close(actual_state, expected_state, atol=0, rtol=0)

def test_gdn_checkpoint_addresses_both_clocks_and_expires_after_prefill():
    info = SequenceInfo((127, 153), (513, 2), (640, 155), (1, 2), ((383, 3), (155, 4)))
    assert info.advance(1).state_checkpoints == ()
    assert info.select([1]).merge(info.select([0])).state_checkpoints == ((155, 4), (383, 3))
    phases = tuple(iter_ncp_phases(info, 1024))
    targets = dict(zip(info.state_ids, info.state_checkpoints))
    text, concept, unchanged = phases[0].gdn_checkpoints(targets)
    assert text == {1: (256, 3), 2: (2, 4)} and concept == {1: (64, 3)} and unchanged == [(2, 4)]
    text, concept, _ = phases[0].gdn_checkpoints({1: (191, 3)})
    assert text == {1: (64, 3)} and concept == {1: (16, 3)}
    with pytest.raises(ValueError, match='exclusive'):
        SequenceInfo((0, 0), (256, 256), (256, 256), (1, 2), ((256, 2), None))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA checkpoint export')
@pytest.mark.parametrize('end', [1, 2, 3, 48, 63, 64, 65, 127, 129])
@torch.inference_mode()
def test_gdn_internal_checkpoint_and_live_final_match_independent_prefixes(end):
    model, _, _, state = make_gdn_model()
    layer = model.model.encoder.layers[0].attention
    cache = layer.get_state_caches(state.named_state_caches)
    rows = torch.randn(137, 16, dtype=torch.bfloat16, device='cuda')
    plan = GatedDeltaChunkMetadata.build([0, 19], [0, 130, 137], [1, 2], 'cuda', {1: (end, 3), 2: (7, 4)})
    for tensor in cache.values():
        tensor.fill_(0.125)

    def run(x, metadata):
        return layer(x, x, x, metadata, state.named_state_caches, model.model.gdn_workspace)

    output = run(rows, plan).clone()
    for tensor in cache.values():
        assert torch.equal(tensor[2], tensor[4])
        tensor[2].fill_(0.125)
    control = GatedDeltaChunkMetadata.build([0, 19], [0, 130, 137], [1, 2], 'cuda')
    assert torch.equal(run(rows, control), output)
    run(rows[:end], GatedDeltaChunkMetadata.build([0], [0, end], [1], 'cuda'))
    for tensor in cache.values():
        assert torch.equal(tensor[1], tensor[3])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA GDN short append')
@torch.inference_mode()
def test_packed_short_append_recurrence_and_internal_state():
    from lmdeploy.pytorch.backends.gated_delta_chunk import GatedDeltaChunkBuildSpec
    from lmdeploy.pytorch.kernels.cuda.gated_delta_append import recurrent_append

    spec = GatedDeltaChunkBuildSpec(1, 2, 128, 128, 4, 1e-6)
    gen = torch.Generator(device='cuda').manual_seed(167)
    options = dict(device='cuda', dtype=torch.bfloat16, generator=gen)
    raw = torch.randn(71, 512, **options)
    alpha, beta = torch.randn(2, 71, 2, **options).unbind()
    a_log = torch.tensor([-1.5, -2.0], device='cuda')
    bias = torch.tensor([-2.0, -2.5], device='cuda')
    state = torch.randn(5, 2, 128, 128, **options)
    initial = state.clone()
    plan = GatedDeltaChunkMetadata.build([127, 130], [0, 67, 71], [2, 1], 'cuda', {2: (64, 3)})
    actual = recurrent_append(raw, alpha, beta, a_log, bias, state, plan, spec)
    for start, end, slot in ((0, 67, 2), (67, 71, 1)):
        current = initial[slot].float()
        expected = []
        for row in range(start, end):
            q, k, v = raw[row].float().split([128, 128, 256])
            q, k = ((x * torch.rsqrt(x.square().sum() + 1e-6)).bfloat16().float() for x in (q, k))
            decay = torch.exp(-a_log.exp() * torch.nn.functional.softplus(alpha[row].float() + bias))
            current = current * decay[:, None, None]
            delta = (v.reshape(2, 128) - (current * k).sum(-1)) * beta[row].sigmoid().float()[:, None]
            current = current + delta[:, :, None] * k
            expected.append((current * q).sum(-1) * 128**-0.5)
        torch.testing.assert_close(actual[start:end].float(), torch.stack(expected), atol=0.001, rtol=0.01)
        torch.testing.assert_close(state[slot].float(), current, atol=0.002, rtol=0.01)

    prefix = GatedDeltaChunkMetadata.build([127], [0, 64], [2], 'cuda')
    isolated = initial.clone()
    recurrent_append(raw[:64], alpha[:64], beta[:64], a_log, bias, isolated, prefix, spec)
    assert torch.equal(state[3], isolated[2])
    assert torch.equal(state[0], initial[0]) and torch.equal(state[4], initial[4])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA checkpoint export')
@torch.inference_mode()
def test_partial_conv_checkpoint_preserves_history_before_live_update():
    model, _, _, state = make_gdn_model()
    layer = model.model.encoder.layers[0].attention
    cache = layer.get_state_caches(state.named_state_caches)
    generator = torch.Generator(device='cuda').manual_seed(611)
    rows = torch.randn(14, 16, dtype=torch.bfloat16, device='cuda', generator=generator)
    for value in cache.values():
        value.normal_(generator=generator)
    original = {name: value.clone() for name, value in cache.items()}

    def run(x, meta):
        layer(x, x, x, meta, state.named_state_caches, model.model.gdn_workspace)

    run(rows, GatedDeltaChunkMetadata.build([0, 20], [0, 7, 14], [1, 2], 'cuda', {2: (2, 3)}))
    expected = {name: value[3].clone() for name, value in cache.items()}
    for name, value in cache.items():
        value.copy_(original[name])
    # Include the cold peer so both calls use the chunk kernel on this clock.
    run(rows[:9], GatedDeltaChunkMetadata.build([0, 20], [0, 7, 9], [1, 2], 'cuda'))
    for name, value in cache.items():
        torch.testing.assert_close(expected[name], value[2], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@torch.inference_mode()
def test_cold_prefill_graph_rebinds_lengths_slots_and_final_checkpoint():
    from lmdeploy.pytorch.backends.cuda.graph_runner.gated_delta import ColdGatedDeltaGraphs
    from lmdeploy.pytorch.backends.cuda.graph_runner.piecewise import piecewise_graph_execution
    from lmdeploy.pytorch.backends.graph_runner import prefill_preparation_scope

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('cold GDN graphs are enabled on Hopper')
    model, config, cache, state = make_gdn_model()
    reference = StateCacheEngine(cache, config)
    layer = model.model.encoder.layers[0].attention
    workspace = model.model.gdn_workspace
    graphs = ColdGatedDeltaGraphs(128, torch.cuda.graph_pool_handle())
    layer.cold_prefill_graphs = graphs
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        q, k, v = torch.randn(3, 128, 16, device='cuda', dtype=torch.bfloat16).unbind()
        initial = GatedDeltaChunkMetadata.build([0, 0], [0, 40, 128], [1, 2], 'cuda')
        with piecewise_graph_execution(128, 128):
            with prefill_preparation_scope():
                graphs.bind(initial, q)
                layer(q, k, v, initial, state.named_state_caches, workspace)
            assert len(graphs.graphs) == 2
            q.neg_()
            # Different boundaries, same three chunks. Publish request 2's final state in slot 3.
            plan = GatedDeltaChunkMetadata.build([0, 0], [0, 1, 128], [2, 1], 'cuda', {2: (1, 3)})
            graphs.bind(plan, q)
            actual = layer(q, k, v, plan, state.named_state_caches, workspace)
            assert actual is graphs.active[1].output
            graphs.bind(None, q)
            expected = layer(q, k, v, plan, reference.named_state_caches, workspace)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for name, tensor in state.named_state_caches.items():
                if name in ('gdn_conv', 'gdn_recurrent'):
                    torch.testing.assert_close(tensor[:, 1:4], reference.named_state_caches[name][:, 1:4],
                                               rtol=0, atol=0)
            mixed = GatedDeltaChunkMetadata.build([0, 1], [0, 1, 128], [2, 1], 'cuda')
            graphs.bind(mixed, q)
            assert graphs.active is None
        graphs.reset()
        graphs.bind(initial, q)
        assert graphs.active is None and not graphs.graphs
    stream.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('warm_lengths, partitions', [
    ((16,) * 8, ((19, 9, 15, 20, 27), (2, 8, 12, 24, 31, 35, 11), (16,) * 8)),
    ((128,), ((63,), (65,), (127,))),
    ((51, 77), ((1, 64), (71, 2), (40, 82))),
])
def test_padded_cold_graph_publishes_only_live_states(warm_lengths, partitions):
    from itertools import accumulate

    from lmdeploy.pytorch.backends.cuda.graph_runner.gated_delta import ColdGatedDeltaGraphs
    from lmdeploy.pytorch.backends.cuda.graph_runner.piecewise import piecewise_graph_execution
    from lmdeploy.pytorch.backends.graph_runner import prefill_preparation_scope

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('Hopper prefill graph')
    count = len(warm_lengths)
    model, config, cache, state = make_gdn_model(requests=max(3, count))
    reference = StateCacheEngine(cache, config)
    layer = model.model.encoder.layers[0].attention
    graphs = ColdGatedDeltaGraphs(128, torch.cuda.graph_pool_handle(), max_packed_rows=128)
    layer.cold_prefill_graphs = graphs
    workspace = model.model.gdn_workspace
    slots = list(range(1, count + 1))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        data = torch.empty(3, 128, 16, dtype=torch.bfloat16, device='cuda')
        streams = data.unbind()
        warm = GatedDeltaChunkMetadata.build([0] * count, tuple(accumulate(warm_lengths, initial=0)), slots, 'cuda')
        data.normal_()
        with piecewise_graph_execution(128, 128), prefill_preparation_scope():
            graphs.bind(warm, streams[0], 128)
            layer(*streams, warm, state.named_state_caches, workspace)
        for lengths in partitions:
            slots.reverse()
            active = slots[:len(lengths)]
            n = sum(lengths)
            data.normal_()
            data[:, n:].fill_(float('nan'))
            for store in (state, reference):
                for name in GDN_STATE_NAMES:
                    store.named_state_caches[name].fill_(0.125)
            offsets = tuple(accumulate(lengths, initial=0))
            checkpoint = {active[0]: (lengths[0], count + 1)}
            plan = GatedDeltaChunkMetadata.build([0] * len(active), offsets, active, 'cuda', checkpoint)
            with piecewise_graph_execution(n, 128):
                graphs.bind(plan, streams[0][:n], 128)
                actual = layer(*streams, plan, state.named_state_caches, workspace)
                assert actual.data_ptr() == graphs.active[1].output.data_ptr()
            expected = layer(*(x[:n] for x in streams), plan, reference.named_state_caches, workspace)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            decode = GatedDeltaChunkMetadata.build(lengths, list(range(len(active) + 1)), active, 'cuda')
            for step in range(2):
                for name in GDN_STATE_NAMES:
                    torch.testing.assert_close(state.named_state_caches[name], reference.named_state_caches[name],
                                               atol=0, rtol=0)
                if step == 0:
                    rows = [x[:len(active)] for x in streams]
                    outputs = [layer(*rows, decode, cache_.named_state_caches, workspace)
                               for cache_ in (state, reference)]
                    torch.testing.assert_close(*outputs, atol=0, rtol=0)
        if count > 4:
            assert len(graphs.graphs) == 1
            missing = GatedDeltaChunkMetadata.build([0] * 5, (0, 124, 125, 126, 127, 128), slots[:5], 'cuda')
            # This layout requires six chunks. The two additional chunk launches
            # cannot be assigned even one valid padding row at full capacity.
            graphs.bind(missing, streams[0], 128)
            assert graphs.active is None
        else:
            assert len(graphs.graphs) == 2
    stream.synchronize()


@pytest.mark.parametrize('rows', [40, 48, 56, 64])
@pytest.mark.parametrize('strided', [False, True])
@torch.inference_mode()
def test_grouped_gdn_projection_tma_extended_rows(rows, strided):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('TMA grouped GDN projection requires Hopper')
    from torch.nn import functional as F

    from lmdeploy.pytorch.kernels.cuda.gdn_projection import grouped_gdn_projection

    gen = torch.Generator(device='cuda').manual_seed(311 + rows + int(strided))
    if strided:
        base = torch.randn(rows, 3, 4096, generator=gen, device='cuda', dtype=torch.bfloat16) * 0.25
        q, k, v = base[:, 0], base[:, 1], base[:, 2]
    else:
        q = torch.randn(rows, 4096, generator=gen, device='cuda', dtype=torch.bfloat16) * 0.25
        k = torch.randn(rows, 4096, generator=gen, device='cuda', dtype=torch.bfloat16) * 0.25
        v = torch.randn(rows, 4096, generator=gen, device='cuda', dtype=torch.bfloat16) * 0.25
    weight = torch.randn(12352, 4096, generator=gen, device='cuda', dtype=torch.bfloat16) * 0.05
    widths = (2048, 2048, 4096, 4160)
    expected = tuple(F.linear(x, w) for x, w in zip((q, k, v, q), weight.split(widths, dim=0), strict=True))
    # Capture triggers the TMA HGMMA kernel for 32 <= rows <= 64.
    grouped_gdn_projection(q, k, v, weight)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = grouped_gdn_projection(q, k, v, weight)
    graph.replay()
    for obs, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(obs, ref, atol=6.5e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_gated_rms_norm_handles_variable_prefill_lengths_without_recompile():
    from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import (
        _gated_rms_norm_kernel,
        gated_rms_norm,
        zero_centered_rms_norm,
    )

    gen = torch.Generator(device='cuda').manual_seed(521)
    weight = torch.randn(128, device='cuda', dtype=torch.bfloat16, generator=gen)
    warm_x = torch.randn(3, 4, 128, device='cuda', dtype=torch.bfloat16, generator=gen)
    warm_g = torch.randn(3, 512, device='cuda', dtype=torch.bfloat16, generator=gen)
    gated_rms_norm(warm_x, warm_g, weight, 1e-6)
    cache_before = len(_gated_rms_norm_kernel.device_caches[torch.cuda.current_device()][0])
    for tokens in (1, 17, 64, 513):
        x = torch.randn(tokens, 4, 128, device='cuda', dtype=torch.bfloat16, generator=gen)
        gate = torch.randn(tokens, 512 + (tokens % 3) * 8, device='cuda', dtype=torch.bfloat16, generator=gen)[:, :512]
        out = gated_rms_norm(x, gate, weight, 1e-6)
        norm = zero_centered_rms_norm(x, weight, 1e-6)
        expected = (norm.float() * torch.nn.functional.silu(gate.reshape_as(x).float())).to(x.dtype)
        torch.testing.assert_close(out, expected, atol=1e-6, rtol=0.016)
        assert (out == expected).float().mean().item() > 0.995
    cache_after = len(_gated_rms_norm_kernel.device_caches[torch.cuda.current_device()][0])
    assert cache_after == cache_before


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize(
    ('capability', 'dtype', 'rows', 'expect_linear'),
    [
        ((8, 0), torch.bfloat16, 64, True),
        ((8, 0), torch.bfloat16, 96, True),
        ((8, 0), torch.bfloat16, 127, True),
        ((9, 0), torch.float16, 96, True),
        ((9, 0), torch.bfloat16, 64, True),
        ((9, 0), torch.bfloat16, 96, False),
        ((9, 0), torch.bfloat16, 127, False),
        ((9, 0), torch.bfloat16, 128, True),
    ],
)
def test_gdn_finish_output_projection_dispatch(monkeypatch, capability, dtype, rows, expect_linear):
    from types import SimpleNamespace

    from torch.nn import functional as F

    from lmdeploy.pytorch.backends.cuda.gated_delta_chunk import CudaGatedDeltaChunkImpl
    from lmdeploy.pytorch.kernels.cuda import gated_delta_chunk as gdn_chunk_mod
    from lmdeploy.pytorch.kernels.cuda import packed_linear as packed_linear_mod

    spec = SimpleNamespace(num_key_heads=16, key_head_dim=128, num_value_heads=32, value_head_dim=128, norm_eps=1e-6)
    impl = CudaGatedDeltaChunkImpl(spec)
    core = torch.zeros(rows, 32, 128, device='cuda', dtype=dtype)
    z = torch.zeros(rows, 4096, device='cuda', dtype=dtype)
    weights = SimpleNamespace(
        output_norm=torch.zeros(128, device='cuda', dtype=dtype),
        output=torch.zeros(4096, 4096, device='cuda', dtype=dtype),
    )
    calls = []
    monkeypatch.setattr(gdn_chunk_mod, 'zero_centered_rms_norm', lambda x, w, eps: x)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device=None: capability)
    monkeypatch.setattr(F, 'linear', lambda x, w: calls.append('linear') or x)
    monkeypatch.setattr(packed_linear_mod, 'packed_linear', lambda x, w, tile_n=None: calls.append('packed') or x)

    impl._finish(core, z, weights, decode=False)
    assert calls == (['linear'] if expect_linear else ['packed'])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_zero_centered_rms_norm_empty_and_fallback():
    from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import zero_centered_rms_norm

    gen = torch.Generator(device='cuda').manual_seed(2026)
    w = torch.randn(128, device='cuda', dtype=torch.bfloat16, generator=gen) * 0.5

    empty = torch.empty((0, 4, 128), device='cuda', dtype=torch.bfloat16)
    assert zero_centered_rms_norm(empty, w, 1e-6).shape == (0, 4, 128)

    # Non-128 fallback keeps FP32 (weight + 1).
    x64 = torch.randn((5, 64), device='cuda', dtype=torch.bfloat16, generator=gen)
    w64 = torch.randn((64,), device='cuda', dtype=torch.bfloat16, generator=gen) * 0.5
    xf = x64.float()
    expected64 = ((xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + 1e-6)) * (w64.float() + 1.0)).to(torch.bfloat16)
    assert torch.equal(zero_centered_rms_norm(x64, w64, 1e-6), expected64)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_zero_centered_rms_norm_bf16_reference():
    from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import zero_centered_rms_norm

    def expand(values):
        return torch.tensor(values, dtype=torch.bfloat16, device='cuda').repeat_interleave(32, dim=-1)

    # Frozen TE 2.14.1 rmsnorm_fwd outputs on H200 with zero_centered_gamma=True.
    # Nine rows exercise the last partially populated block. The first gamma
    # distinguishes FP32 addition from rounding (1 + weight) early in BF16.
    x = expand([[0.001, -0.002, 0.003, -0.004], [1, -1.5, 2.25, -3.5], [0.125, -0.5, 64, -12]])
    w = expand([0.00390625, -0.125, -1.25, 0.5])
    expected = expand([[0.34375, -0.6015625, -0.2578125, -2.0625],
                       [0.443359375, -0.578125, -0.248046875, -2.3125],
                       [0.0038604736328125, -0.013427734375, -0.4921875, -0.5546875]])
    torch.testing.assert_close(zero_centered_rms_norm(x.repeat(3, 1), w, 1e-6), expected.repeat(3, 1),
                               rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_zero_centered_rms_norm_te_parity():
    from lmdeploy.pytorch.kernels.cuda.gated_delta_chunk import zero_centered_rms_norm

    pytest.importorskip('transformer_engine')
    tex = pytest.importorskip('transformer_engine_torch')
    TE_DType = pytest.importorskip('transformer_engine.pytorch.constants').TE_DType

    gen = torch.Generator(device='cuda').manual_seed(2026)
    w = torch.randn(128, device='cuda', dtype=torch.bfloat16, generator=gen) * 0.5
    for rows in (1, 7, 17, 127, 256):
        x = torch.randn((rows, 32, 128), device='cuda', dtype=torch.bfloat16, generator=gen)
        actual = zero_centered_rms_norm(x, w, 1e-6)
        ref = tex.rmsnorm_fwd(x.view(-1, 128), w, 1e-6, None, None, TE_DType[torch.bfloat16], 0, True)[0].view_as(x)
        assert torch.equal(actual, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA FP32 recurrent state integration')
@torch.inference_mode()
def test_fp32_recurrent_state_prefill_append_decode_and_cold_graph(monkeypatch):
    from itertools import accumulate

    from lmdeploy.pytorch import envs as _envs
    from lmdeploy.pytorch.backends.cuda.graph_runner.gated_delta import ColdGatedDeltaGraphs
    from lmdeploy.pytorch.backends.cuda.graph_runner.piecewise import piecewise_graph_execution
    from lmdeploy.pytorch.backends.graph_runner import prefill_preparation_scope
    from lmdeploy.pytorch.kernels.cuda import (
        gated_delta_append,
        gated_delta_chunk,
        gated_delta_rule,
        indexed_chunk_state,
    )

    monkeypatch.setattr(_envs, 'fp32_mamba_ssm_dtype', True)
    model, cfg, cache, full_state = make_gdn_model(rows=384, requests=8)
    incremental = StateCacheEngine(cache, cfg)
    layer = model.model.encoder.layers[0].attention
    workspace = model.model.gdn_workspace

    assert full_state.named_state_caches['gdn_recurrent'].dtype == torch.float32
    assert full_state.named_state_caches['gdn_conv'].dtype == torch.bfloat16

    x = torch.randn(331, 16, generator=torch.Generator().manual_seed(193)).to(device='cuda', dtype=torch.bfloat16)
    full = layer(x, x * 2, x * 0.5, GatedDeltaChunkMetadata.build([0], [0, 331], [1], 'cuda'),
                 full_state.named_state_caches, workspace)

    # Track every GDN kernel route so none can silently bypass its FP32 path.
    seen_decode = []
    seen_append = []
    seen_indexed = []
    orig_decode = gated_delta_rule.fused_recurrent_gated_delta_rule
    orig_append = gated_delta_append.recurrent_append
    orig_indexed = indexed_chunk_state.indexed_chunk_state_fwd

    def track_decode(q, k, v, g, beta, **kwargs):
        seen_decode.append((kwargs['initial_state'].dtype, kwargs['transpose_state_layout']))
        return orig_decode(q, k, v, g, beta, **kwargs)

    def track_append(raw, alpha, beta, a_log, dt_bias, state, plan, spec):
        seen_append.append((state.dtype, plan.num_tokens))
        return orig_append(raw, alpha, beta, a_log, dt_bias, state, plan, spec)

    def track_indexed(k, w, u, pool, input_ids, final_ids, **kwargs):
        seen_indexed.append((pool.dtype, k.shape[1], bool(kwargs.get('partial_checkpoint')),
                             kwargs.get('checkpoint_ids') is not None))
        return orig_indexed(k, w, u, pool, input_ids, final_ids, **kwargs)

    monkeypatch.setattr(gated_delta_rule, 'fused_recurrent_gated_delta_rule', track_decode)
    monkeypatch.setattr(gated_delta_append, 'recurrent_append', track_append)
    monkeypatch.setattr(indexed_chunk_state, 'indexed_chunk_state_fwd', track_indexed)

    # Exercise cold prefill (63), single-step decode (1, 1), short warm append (3),
    # chunked warm append exceeding GDN_RECURRENT_APPEND_MAX_WARM=256 with partial
    # checkpoint (261), and trailing decode (1, 1).
    outputs, start = [], 0
    for count in [63, 1, 1, 3, 261, 1, 1]:
        part = x[start:start + count]
        checkpoints = {1: (130, 2)} if count == 261 else None
        meta = GatedDeltaChunkMetadata.build([start], [0, count], [1], 'cuda', checkpoints)
        outputs.append(layer(part, part * 2, part * 0.5, meta, incremental.named_state_caches, workspace))
        start += count

    assert seen_decode == [(torch.float32, True)] * 4
    if torch.cuda.get_device_capability() == (9, 0):
        assert seen_append == [(torch.float32, 3)]
    assert (torch.float32, 261, True, True) in seen_indexed

    torch.testing.assert_close(torch.cat(outputs), full, rtol=0.01, atol=0.002)
    a = layer.get_state_caches(full_state.named_state_caches)
    b = layer.get_state_caches(incremental.named_state_caches)
    assert a['gdn_recurrent'].dtype == b['gdn_recurrent'].dtype == torch.float32
    torch.testing.assert_close(a['gdn_conv'][1], b['gdn_conv'][1], rtol=0, atol=0)
    torch.testing.assert_close(a['gdn_recurrent'][1], b['gdn_recurrent'][1], rtol=1e-3, atol=1e-4)
    # Confirm FP32 state retains precision beyond BF16 rounding.
    assert not torch.equal(b['gdn_recurrent'][1], b['gdn_recurrent'][1].bfloat16().float())

    # Verify internal partial-chunk checkpoint (68 + 130 = 198) matches independent prefix run in FP32.
    prefix_state = StateCacheEngine(cache, cfg)
    layer(x[:198], x[:198] * 2, x[:198] * 0.5, GatedDeltaChunkMetadata.build([0], [0, 198], [1], 'cuda'),
          prefix_state.named_state_caches, workspace)
    prefix_cache = layer.get_state_caches(prefix_state.named_state_caches)
    torch.testing.assert_close(b['gdn_recurrent'][2], prefix_cache['gdn_recurrent'][1], rtol=1e-3, atol=1e-4)
    assert not torch.equal(b['gdn_recurrent'][2], b['gdn_recurrent'][2].bfloat16().float())

    # Verify direct recurrent_append kernel with FP32 state and checkpoint export on any CUDA arch.
    spec = layer.gdn.spec
    gen = torch.Generator(device='cuda').manual_seed(211)
    opts = dict(device='cuda', dtype=torch.bfloat16, generator=gen)
    raw = torch.randn(10, 2 * spec.num_key_heads * spec.key_head_dim + spec.num_value_heads * spec.value_head_dim,
                      **opts)
    alpha, beta = torch.randn(2, 10, spec.num_value_heads, **opts).unbind()
    a_log = torch.full((spec.num_value_heads,), -1.5, device='cuda')
    bias = torch.full((spec.num_value_heads,), -2.0, device='cuda')
    fp32_pool = torch.randn(4, spec.num_value_heads, spec.value_head_dim, spec.key_head_dim,
                            device='cuda', dtype=torch.float32, generator=gen)
    plan = GatedDeltaChunkMetadata.build([16], [0, 10], [1], 'cuda', {1: (6, 2)})
    isolated = fp32_pool.clone()
    orig_append(raw, alpha, beta, a_log, bias, fp32_pool, plan, spec)
    orig_append(raw[:6], alpha[:6], beta[:6], a_log, bias, isolated,
                GatedDeltaChunkMetadata.build([16], [0, 6], [1], 'cuda'), spec)
    assert torch.equal(fp32_pool[2], isolated[1])
    assert not torch.equal(fp32_pool[1], fp32_pool[1].bfloat16().float())

    # On Hopper, verify packed cold prefill CUDA graph (requests > 4) + store_packed_cold_states with FP32 state.
    if torch.cuda.get_device_capability() == (9, 0):
        seen_packed = []
        orig_packed = gated_delta_chunk.store_packed_cold_states

        def track_packed(raw_in, final, cu, slots, conv, state):
            seen_packed.append((state.dtype, len(slots)))
            return orig_packed(raw_in, final, cu, slots, conv, state)

        monkeypatch.setattr(gated_delta_chunk, 'store_packed_cold_states', track_packed)

        graph_state = StateCacheEngine(cache, cfg)
        ref_state = StateCacheEngine(cache, cfg)
        graphs = ColdGatedDeltaGraphs(128, torch.cuda.graph_pool_handle(), max_packed_rows=128)
        layer.cold_prefill_graphs = graphs
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                data = torch.randn(3, 128, 16, dtype=torch.bfloat16, device='cuda', generator=gen)
                streams = data.unbind()
                warm_slots = list(range(1, 9))
                warm = GatedDeltaChunkMetadata.build(
                    [0] * 8, tuple(accumulate((16,) * 8, initial=0)), warm_slots, 'cuda')
                with piecewise_graph_execution(128, 128), prefill_preparation_scope():
                    graphs.bind(warm, streams[0], 128)
                    assert graphs.active is not None and graphs.active[1].packed is True
                    layer(*streams, warm, graph_state.named_state_caches, workspace)
                assert len(graphs.graphs) == 1
                assert seen_packed and all(dtype == torch.float32 for dtype, _ in seen_packed)

                lengths = (19, 9, 15, 20, 27)
                n = sum(lengths)
                active_slots = [8, 7, 6, 5, 4]
                data.normal_(generator=gen)
                data[:, n:].fill_(float('nan'))
                for store in (graph_state, ref_state):
                    for name in GDN_STATE_NAMES:
                        store.named_state_caches[name].fill_(0.125)
                plan_packed = GatedDeltaChunkMetadata.build(
                    [0] * len(lengths), tuple(accumulate(lengths, initial=0)), active_slots, 'cuda',
                    {active_slots[0]: (lengths[0], 9)})
                with piecewise_graph_execution(n, 128):
                    graphs.bind(plan_packed, streams[0][:n], 128)
                    assert graphs.active is not None and graphs.active[1].packed is True
                    actual = layer(*streams, plan_packed, graph_state.named_state_caches, workspace)
                    assert actual.data_ptr() == graphs.active[1].output.data_ptr()
                expected = layer(*(t[:n] for t in streams), plan_packed, ref_state.named_state_caches, workspace)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                for name in GDN_STATE_NAMES:
                    torch.testing.assert_close(graph_state.named_state_caches[name],
                                               ref_state.named_state_caches[name], atol=0, rtol=0)
                live_fp32 = graph_state.named_state_caches['gdn_recurrent'][0, active_slots[0]]
                assert not torch.equal(live_fp32, live_fp32.bfloat16().float())
            stream.synchronize()
        finally:
            layer.cold_prefill_graphs = None
