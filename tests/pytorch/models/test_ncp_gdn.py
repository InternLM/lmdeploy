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
from lmdeploy.pytorch.model_inputs import BuildModelContext
from lmdeploy.pytorch.nn.gated_delta import GatedDeltaChunkWorkspace
from lmdeploy.pytorch.strategies.ar.model_inputs import get_model_inputs_next_decoding, index_select_model_inputs


def test_decode_replays_tail_but_not_old_projection_rows():
    plan = GatedDeltaChunkMetadata.build([66], [0, 1], [3], 'cpu')
    assert plan.num_tokens == 1 and plan.replay_tokens == 3
    assert len(plan.convolutions) == len(plan.chunks) == 1
    assert plan.convolutions[0].rows.tolist() == [0]
    assert plan.old_positions.tolist() == [0, 1]
    assert plan.new_destinations.tolist() == [2]
    assert plan.chunks[0].output_rows.tolist() == [2]
    assert plan.boundary_commit.tolist() == []
    boundary = GatedDeltaChunkMetadata.build([127], [0, 1], [3], 'cpu')
    assert boundary.replay_tokens == 64
    assert boundary.boundary_commit.tolist() == [0]
    assert boundary.tail_lengths.tolist() == [0]


@pytest.mark.parametrize('ids', [[0], [1, 1], [-1]])
def test_metadata_rejects_invalid_slot_identity(ids):
    with pytest.raises(ValueError, match='distinct positive'):
        GatedDeltaChunkMetadata.build([0] * len(ids), list(range(len(ids) + 1)), ids, 'cpu')


def test_metadata_grouping_and_empty_concept():
    plan = GatedDeltaChunkMetadata.build([0, 66, 127], [0, 65, 68, 69], [4, 2, 1], 'cpu')
    assert [g.kind for g in plan.convolutions] == ['initial', 'append', 'decode']
    assert [g.kind for g in plan.chunks] == ['complete', 'tail']
    assert plan.state_ids.tolist() == [4, 2, 1]
    assert sum(g.output_rows.numel() for g in plan.chunks) == 69
    empty = GatedDeltaChunkMetadata.build([], [0], [], 'cpu')
    assert empty.num_tokens == empty.replay_tokens == 0
    assert not empty.chunks and not empty.convolutions


def make_gdn_model(rows=256, requests=3):
    pytest.importorskip('transformer_engine')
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
    outputs, start = [], 0
    for count in [63, 1, 1, 1, 1, 60, 1, 1]:
        part = x[start:start + count]
        meta = GatedDeltaChunkMetadata.build([start], [0, count], [1], 'cuda')
        outputs.append(layer(part, part * 2, part * 0.5, meta, incremental.named_state_caches, workspace))
        assert all(projected_rows[w.data_ptr()] == count for w in projection_weights)
        projected_rows.clear()
        start += count
    torch.testing.assert_close(torch.cat(outputs), full, rtol=0, atol=0)
    a, b = layer.get_state_caches(full_state.named_state_caches), layer.get_state_caches(incremental.named_state_caches)
    for name in ('gdn_boundary', 'gdn_conv', 'gdn_tail_length', 'gdn_initialized'):
        torch.testing.assert_close(a[name][1], b[name][1], rtol=0, atol=0)
    for name in ('gdn_tail_q', 'gdn_tail_k', 'gdn_tail_v', 'gdn_tail_decay', 'gdn_tail_beta'):
        # Only one tail row is live at 129. Inactive bytes intentionally retain
        # different old blocks after incremental decode versus initial prefill.
        torch.testing.assert_close(a[name][1, :1], b[name][1, :1], rtol=0, atol=0)
    assert not incremental.allocation.pools[0].tensor[0].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA GDN framework integration')
@torch.inference_mode()
def test_model_forward_two_clocks_reorder_and_inactive_predictor():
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
    inactive = pred['gdn_conv'][[2, 3]].clone()
    decode = get_model_inputs_next_decoding(inputs, torch.tensor([2, 3, 4], device='cuda'), 1, None)
    decode = index_select_model_inputs(decode, torch.tensor([2, 0, 1], device='cuda'), np.array([2, 0, 1]))
    result = model_forward(consumer, decode, cfg, blocks, state)
    assert result['hidden_states'].shape == (3, 16)
    assert torch.equal(pred['gdn_conv'][[2, 3]], inactive)
    assert pred['gdn_tail_length'][[1, 2, 3]].tolist() == [16, 16, 16]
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
def test_decode_graph_refreshes_slots_and_chunk_boundaries(padding):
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
    plan = GatedDeltaDecodeMetadata.build([62, 63] + dummies, [1, 2] + dummies, 'cuda')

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
        current = GatedDeltaDecodeMetadata.build(starts + dummies, order + dummies, 'cuda')
        for field in ('slots', 'offsets', 'last_rows', 'positions'):
            getattr(plan, field).copy_(getattr(current, field))
        expected = run(reference, GatedDeltaChunkMetadata.build(starts, [0, 1, 2], order, 'cuda'), q[:2])
        graph.replay()
        torch.testing.assert_close(out[:2], expected, atol=0, rtol=0)
        for name in ref:
            torch.testing.assert_close(dst[name], ref[name], atol=0, rtol=0)
        for i in order:
            history[i] += 1
