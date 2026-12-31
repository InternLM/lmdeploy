# Copyright (c) OpenMMLab. All rights reserved.
"""CPU contracts for Qwen4 paged QSA.

Run kernel cases with TRITON_INTERPRET=1.
"""

import os
from types import SimpleNamespace
from weakref import ref

import pytest
import torch
from torch import nn

from lmdeploy.pytorch.backends import qsa as qsa_base
from lmdeploy.pytorch.backends.cuda.attention.qsa import Qwen4AttentionMetaBuilder, _coalesced_reader_rows
from lmdeploy.pytorch.backends.cuda.step_metadata import CudaSequenceMetadata, collect_step_metadata
from lmdeploy.pytorch.backends.default.op_backend import DefaultOpsBackend
from lmdeploy.pytorch.config import CacheConfig
from lmdeploy.pytorch.devices import DeviceContext, get_device_manager
from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.plan import build_block_cache_plan
from lmdeploy.pytorch.engine.cache_engine.view import NamedCacheView
from lmdeploy.pytorch.kernels.cuda import qwen4_qsa
from lmdeploy.pytorch.model_inputs import StepContextManager, step_ctx_manager
from lmdeploy.pytorch.models import qwen4_attention
from lmdeploy.pytorch.models.qwen4_attention import Qwen4Attention, Qwen4AttentionMetadata
from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight

_INTERPRETER = pytest.mark.skipif(os.getenv('TRITON_INTERPRET') != '1', reason='enable the Triton CPU interpreter')


def _config(**overrides):
    config = dict(hidden_size=16, num_attention_heads=16, num_key_value_heads=2, head_dim=256, rms_norm_eps=1e-6,
                  indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128, indexer_compress_ratio=4,
                  indexer_budget=2048, rope_parameters={'partial_rotary_factor': 0.25})
    return SimpleNamespace(**(config | overrides))


def _step(block_table, query_lens, history_lens, page_size=8, is_decoding=False):
    query_lens = torch.tensor(query_lens, dtype=torch.int32)
    kv_lens = query_lens + torch.tensor(history_lens, dtype=torch.int32)
    rows = int(query_lens.sum())
    return SimpleNamespace(block_offsets=torch.tensor(block_table), q_seqlens=query_lens, kv_seqlens=kv_lens,
                           q_start_loc=query_lens.cumsum(0) - query_lens, sum_kv_seqlen=int(kv_lens.sum()),
                           max_kv_seqlen=int(kv_lens.max()), max_q_seqlen=int(query_lens.max()),
                           input_ids=torch.zeros((1, rows), dtype=torch.int64), is_decoding=is_decoding,
                           is_dummy=False, kv_quant_policy=0, cache_config=_cache_config(page_size))


def _cache_config(block_size):
    return CacheConfig(max_batches=3, block_size=block_size, num_cpu_blocks=0, num_gpu_blocks=10)


def _metadata(step):
    return Qwen4AttentionMetadata.build(CudaSequenceMetadata.from_step_context(step), step.input_ids.numel(),
                                       step.cache_config.block_size, 4, step.max_q_seqlen, step.is_decoding)


def _cache_plan(model, block_size=8):
    return build_block_cache_plan(SimpleNamespace(use_standard_kv_cache=False, num_layers=40),
                                  _cache_config(block_size), 1,
                                  request_collector=lambda context: collect_block_cache_requests(model, context))


@pytest.mark.parametrize('block_size', [8, 64])
def test_qsa_plans_only_operator_rows_and_reuses_metadata(block_size):
    manager = StepContextManager()
    with collect_step_metadata(manager):
        layers = nn.ModuleList(Qwen4Attention(_config(), device='cpu') for _ in range(2))
    assert len(manager.backend_step_meta_plan.attention_builders) == 1
    assert layers[0]._step_meta_group == layers[1]._step_meta_group == 0

    plan = _cache_plan(layers, block_size)
    assert plan.model_cache_indices == ()
    layer_page_bytes = 2 * block_size * 2 * 144 + (block_size // 4) * 128 + 448 * 2
    assert plan.logical_block_nbytes == 2 * layer_page_bytes
    allocation = plan.allocate(10, 'cpu')
    assert allocation.nbytes == 10 * plan.logical_block_nbytes
    view = NamedCacheView(plan.tensor_specs, allocation.tensor_views)
    k, v, index, pending = layers[1]._get_cache(view)
    assert k.dtype == v.dtype == torch.uint8
    assert k.shape == v.shape == (10, block_size, 2, 144)
    assert index.shape == (10, block_size // 4, 128) and index.dtype == torch.float8_e4m3fn
    assert pending.shape == (10, 1, 448) and pending.dtype == torch.bfloat16
    k.fill_(42)
    assert not torch.any(layers[0]._get_cache(view)[0])

    with pytest.raises(ValueError, match='matching logical/kernel block sizes'):
        _cache_plan(layers, block_size=6)


@_INTERPRETER
@pytest.mark.parametrize('length,width,score_width', [
    (65, 128, 0), (2052, 2051, 1024), (4097, 2051, 2048),
    (8193, 2051, 3072), (12289, 2051, 4096), (16416, 2051, 5120)
])
def test_qsa_graph_metadata_reuses_storage_and_masks_dummy_rows(monkeypatch, length, width, score_width):
    monkeypatch.setattr(qsa_base, 'qsa_graph_tile_size', lambda: 64)
    builder = Qwen4AttentionMetaBuilder(4, 2048)
    graph_meta = SimpleNamespace(is_decoding=True, decode_query_len=1, max_batchs=2, device='cpu', block_size=64)
    pages = ((score_width * 4 or width) + 63) // 64
    table = torch.arange(2 * pages).reshape(pages, 2).T.flip((1, )).tolist()
    live = _step(table, [1, 1], [length - 1, 6], page_size=64, is_decoding=True)
    live.cache_config.num_gpu_blocks = 321
    sequence = CudaSequenceMetadata.from_step_context(live)
    buffers = dict(block_offsets=sequence.block_offsets, cu_seqlens_q=sequence.cu_seqlens_q,
                   kv_seqlens=sequence.kv_seqlens)
    graph = builder.make_cudagraph_buffer(graph_meta, buffers, live)
    assert graph.graph_geometry.reader_width == width
    assert graph.graph_geometry.score_width == score_width
    if score_width:
        assert graph.graph_scores.shape == (2, score_width)
    for flip in (False, True):
        if flip:
            for name in ('block_offsets', 'kv_seqlens'):
                target = buffers[name]
                target.copy_(target.flip(0))
        assert builder.fill_cudagraph_buffer(graph_meta, buffers, live, graph) is graph
        eager = builder.build(live, sequence)
        for name in ('positions', 'slots', 'token_to_request', 'query_starts'):
            torch.testing.assert_close(getattr(graph, name), getattr(eager, name), rtol=0, atol=0)
        if score_width:
            torch.testing.assert_close(graph.visible_groups, eager.visible_groups, rtol=0, atol=0)

    live.is_dummy = True
    builder.fill_cudagraph_buffer(graph_meta, buffers, live, graph)
    assert graph.slots.tolist() == [-1, -1]
    selected = qwen4_qsa.expand_qsa_selection(graph.positions, None, 512, 4, graph.graph_geometry.reader_width)
    assert selected[:, -1].tolist() == [0, 0]
    assert (selected[:, :-1] == -1).all()

    if score_width:
        assert graph.visible_groups.tolist() == [0, 0]
    live.max_kv_seqlen = 20481
    with pytest.raises(ValueError, match='supported decode geometry'):
        builder.make_cudagraph_buffer(graph_meta, buffers, live)


def test_qsa_metadata_uses_request_relative_causality_and_physical_pages():
    step = _step([[5, 1], [3, 4], [8, 2]], [3, 1, 2], [6, 11, 0])
    meta = _metadata(step)
    assert meta.query_starts.tolist() == [0, 3, 4, 6]
    assert meta.token_to_request.tolist() == [0, 0, 0, 1, 2, 2]
    assert meta.positions.tolist() == [6, 7, 8, 11, 0, 1]
    assert meta.visible_groups.tolist() == [1, 2, 2, 3, 0, 0]
    assert meta.slots.tolist() == [46, 47, 8, 35, 64, 65]


def test_qsa_norm_load_uses_checkpoint_offsets():
    model = Qwen4Attention(_config(), device='cpu')
    for norm in (model.q_norm, model.k_norm, model.indexer.q_layernorm, model.indexer.k_layernorm):
        offset = torch.linspace(-1, 0.24, norm.weight.numel(), dtype=torch.bfloat16)
        load_weight(norm.weight, offset)
        assert norm.weight.dtype == torch.float32
        torch.testing.assert_close(norm.weight, offset.float() + 1, rtol=0, atol=0)


@_INTERPRETER
def test_qsa_nvfp4_packed_ties_scales_and_slot_mask():
    # Each group has scale 1. The inputs include every exact E2M1 midpoint.
    values = torch.tensor([0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, -2],
                          dtype=torch.bfloat16)
    rows = values.repeat(3, 2, 16)
    rows[1, 1].mul_(2)
    cache = torch.full((3, 8, 2, 144), 255, dtype=torch.uint8)
    qwen4_qsa.store_qsa_nvfp4(cache, torch.tensor([-1, 18, 24], dtype=torch.int32), rows)
    expected = torch.tensor([0x00, 0x21, 0x22, 0x43, 0x44, 0x65, 0x66, 0xc7] * 16, dtype=torch.uint8)
    torch.testing.assert_close(cache[2, 2, :, :128], expected.expand(2, -1))
    assert cache[2, 2, :, 128:].view(torch.float8_e4m3fn).float()[:, 0].tolist() == [1, 2]
    cache[2, 2].fill_(255)
    assert torch.all(cache == 255)


def _rotary(positions):
    freqs = positions.float().unsqueeze(-1) * torch.linspace(.002, .86, 32)
    angles = torch.cat((freqs, freqs), dim=-1)
    return angles.cos().bfloat16(), angles.sin().bfloat16()


@_INTERPRETER
def test_qsa_compression_matches_full_prefill_after_partial_page_copy():
    generator = torch.Generator().manual_seed(71)
    request_a = torch.randn(13, 128, generator=generator).bfloat16()
    request_b = torch.randn(5, 128, generator=generator).bfloat16()
    model = Qwen4Attention(_config(), device='cpu')
    plan = _cache_plan(model)
    norm = torch.linspace(.25, 1.8, 128)

    def new_cache():
        allocation = plan.allocate(7, 'cpu')
        return NamedCacheView(plan.tensor_specs, allocation.tensor_views)

    def update(view, step, raw):
        _, _, index, pending = model._get_cache(view)
        meta = _metadata(step)
        qwen4_qsa.update_qsa_index_cache(pending, index, raw, _rotary(meta.positions), norm, 1e-6, meta.slots,
                                        meta.token_to_request, meta.query_starts, step.cache_config.block_size, 4)

    full = new_cache()
    update(full, _step([[3, 1], [5, 0]], [13, 5], [0, 0]), torch.cat((request_a, request_b)))
    full_index = model._get_cache(full)[2].view(torch.uint8)

    split = new_cache()
    update(split, _step([[3, 0], [5, 0]], [3, 2], [0, 0]), torch.cat((request_a[:3], request_b[:2])))
    for cache in model._get_cache(split):
        cache[4].copy_(cache[3])
        cache[3].zero_()
    update(split, _step([[5, 0], [4, 6]], [3, 10], [2, 3]), torch.cat((request_b[2:], request_a[3:])))
    split_index = model._get_cache(split)[2].view(torch.uint8)

    torch.testing.assert_close(split_index[[4, 6, 5]], full_index[[3, 1, 5]], rtol=0, atol=0)
    assert torch.count_nonzero(full_index[3]) > 0
    full_tail = model._get_cache(full)[3][[1, 5], 0]
    split_tail = model._get_cache(split)[3][[6, 5], 0]
    for span in (slice(None, 128), slice(-64, None)):
        torch.testing.assert_close(split_tail[:, span], full_tail[:, span], rtol=0, atol=0)


@_INTERPRETER
def test_qsa_pools_then_normalizes_and_rotates_at_group_start():
    # Keep the expected values exactly representable in BF16 and E4M3.
    # Triton's CPU interpreter emulates casts without NVIDIA's rounding.
    signs = torch.tensor([1., -1., 1., 1.], dtype=torch.bfloat16).repeat_interleave(32)
    raw = torch.tensor([1., 3., -1., 1.], dtype=torch.bfloat16)[:, None] * signs[None, :]
    scale = torch.tensor([.5, 1., 2., .25]).repeat_interleave(32)
    cos = torch.ones(4, 64, dtype=torch.bfloat16)
    sin = torch.zeros_like(cos)
    cos[0], sin[0] = 0, 1
    pending = torch.zeros(2, 1, 448, dtype=torch.bfloat16)
    index = torch.zeros(2, 1, 128, dtype=torch.float8_e4m3fn)
    meta = _metadata(_step([[1]], [4], [0], page_size=4))
    qwen4_qsa.update_qsa_index_cache(pending, index, raw, (cos, sin), scale, 0., meta.slots, meta.token_to_request,
                                    meta.query_starts, 4, 4)
    expected = torch.cat((scale[32:64], scale[:32], scale[64:]))
    torch.testing.assert_close(index[1, 0].float(), expected, rtol=0, atol=0)


@torch.inference_mode()
def test_qsa_index_query_preserves_the_unrotated_half(monkeypatch):
    monkeypatch.setattr('lmdeploy.pytorch.backends.selector._get_backend', lambda: DefaultOpsBackend)
    attn = Qwen4Attention(_config(), device='cpu')
    indexer = attn.indexer
    # Gate zero-rotation with sin=0. Exactly one sign change distinguishes
    # the passthrough half from an accidental zero/garbage fill.
    indexer.index_qk_proj.weight.zero_()
    indexer.index_qk_proj.weight[:, 0].fill_(1.)
    indexer.index_qk_proj.weight[64:128, 0].fill_(-1.)
    idx_q_raw, _ = indexer.index_qk_proj(torch.ones(1, 16, dtype=torch.bfloat16)).split((4 * 128, 128), dim=-1)
    cos, sin = _rotary(torch.tensor([0]))
    query = attn.impl.project_index_query(
        idx_q_raw, cos.reshape(-1, 64), sin.reshape(-1, 64), indexer.q_layernorm, attn.rotary)
    assert torch.all(query[0, 0, :64].float() == 1.)
    assert torch.all(query[0, 0, 64:].float() == -1.)
    assert torch.all(query[0, 1:].float() == 1.)


@_INTERPRETER
def test_qsa_scores_visible_groups_and_expands_only_topk_plus_tail():
    dtype = torch.float8_e4m3fn
    query = torch.tensor([[1., -2., 3., 0.]]).reshape(1, 4, 1).expand(4, -1, 128).contiguous().to(dtype)
    keys = torch.tensor([[1., 2., 3., 4.], [-1., -2., -3., -4.], [5., -6., 7., -8.]])
    cache = keys.unsqueeze(-1).expand(-1, -1, 128).contiguous().to(dtype)
    table = torch.tensor([[2, 0], [1, 2]], dtype=torch.int32)
    starts = torch.tensor([0, 3, 4], dtype=torch.int32)
    visible = torch.tensor([2, 5, 7, 6], dtype=torch.int32)
    scores = qwen4_qsa.score_qsa_index(query, cache, table, starts, visible, 1, 4, 3, 7, 2)
    for score, groups, count in zip(scores, [keys[[2, 0]], keys[[2, 0]], keys[[1, 2]]], visible[1:].tolist()):
        expected = (groups.flatten()[:count, None] * torch.tensor([1., -2., 3., 0.])).relu().sum(dim=-1) * 128
        torch.testing.assert_close(score[:count], expected, rtol=0, atol=0)
    best = torch.stack([score[:length].topk(2).indices for score, length in zip(scores, visible[1:].tolist())]).int()
    positions = 4 * visible[1:] + torch.tensor([1, 0, 2], dtype=torch.int32)
    expanded = qwen4_qsa.expand_qsa_selection(positions, best, 2, 4, 11)
    for chosen, row, pos in zip(best.tolist(), expanded.tolist(), positions.tolist()):
        expected = [4 * group + i for group in chosen for i in range(4)]
        expected += list(range((pos + 1) // 4 * 4, pos + 1))
        assert row[:-1] == expected + [-1] * (11 - len(expected))
        assert row[-1] == len(expected)


@_INTERPRETER
def test_qsa_sparse_reader_gets_stable_group_order_and_cutoff_ties(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda import sparse_index_topk

    with get_device_manager().context(DeviceContext('cuda')):
        model = Qwen4Attention(_config(), device='cpu')
    pages = list(range(1, 34))
    step = _step([pages, [34] + [0] * 32], [1, 1], [2052, 1], page_size=64, is_decoding=True)
    metadata = _metadata(step)
    query = torch.zeros(2, 16, 256, dtype=torch.bfloat16)
    cache = torch.empty(35, 64, 2, 144, dtype=torch.uint8)
    index_query = torch.zeros(2, 4, 128, dtype=torch.float8_e4m3fn)
    index_cache = torch.zeros(35, 16, 128, dtype=torch.float8_e4m3fn)

    # All 513 visible groups tie except for group 512. The short row is dense.
    scores = torch.zeros(2, 513)
    scores[0, -1] = 1
    def score(*args, fp16_decode=False):
        assert fp16_decode is True
        return scores

    monkeypatch.setattr(qwen4_qsa, 'score_qsa_index', score)

    def select(values, q_seqlens, kv_seqlens, topk, *, deterministic):
        assert deterministic
        assert values is scores and q_seqlens.tolist() == kv_seqlens.tolist() == [513, 0]
        groups = values[0].argsort(descending=True, stable=True)[:topk].sort().values.int()
        return torch.stack((groups, torch.full_like(groups, -1)))

    def read(q, k, v, indices, table, request, is_prefill, out, *args, **kwargs):
        assert not is_prefill and request.tolist() == [0, 1]
        assert table.tolist() == [pages, [34] + [0] * 32]
        assert indices[0].tolist() == [*range(2044), *range(2048, 2053), -1, -1, 2049]
        assert indices[1].tolist() == [0, 1, *([-1] * 2049), 2]
        out.zero_()

    monkeypatch.setattr(sparse_index_topk, 'sparse_index_topk', select)
    model.impl._attend(read, query, query, cache, cache, index_query, index_cache, metadata)


def test_qsa_releases_expanded_indices_before_allocating_next_chunk(monkeypatch):
    with get_device_manager().context(DeviceContext('cuda')):
        model = Qwen4Attention(_config(), device='cpu')
    metadata = _metadata(_step([[0]], [3], [0]))
    query = torch.zeros(3, 16, 256, dtype=torch.bfloat16)
    pages = torch.empty(1, 8, 2, 144, dtype=torch.uint8)
    chunk_indices = []

    def expand(positions, groups, topk, ratio, width):
        assert all(indices() is None for indices in chunk_indices)
        return torch.empty((positions.numel(), width + 1), dtype=torch.int32)

    def read(q, k, v, indices, table, request, is_prefill, out, *args, **kwargs):
        chunk_indices.append(ref(indices))
        out.zero_()

    monkeypatch.setattr(qsa_base, '_score_workspace_bytes', lambda: 32)
    monkeypatch.setattr(qwen4_qsa, 'expand_qsa_selection', expand)
    model.impl._attend(read, query, query, pages, pages, None, None, metadata)
    assert len(chunk_indices) == 2

    monkeypatch.setattr(qsa_base, '_score_workspace_bytes', lambda: 8)
    with pytest.raises(ValueError, match='LMDEPLOY_DSA_INDEXER_MAX_LOGITS_MB'):
        model.impl._attend(read, query, query, pages, pages, None, None, metadata)


@_INTERPRETER
@torch.inference_mode()
def test_qsa_forward_passes_packed_pages_and_gate_to_sparse_reader(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.attention import qsa as cuda_qsa

    manager = StepContextManager()
    with get_device_manager().context(DeviceContext('cuda')), collect_step_metadata(manager):
        model = Qwen4Attention(_config(), device='cpu')
    model.q_proj.weight.zero_()
    model.q_proj.weight.view(16, 2, 256, 16)[:, 1, :, 0].fill_(1.)
    model.k_proj.weight.zero_()
    model.v_proj.weight.zero_()
    model.v_proj.weight[:, 0].fill_(6.)
    model.o_proj.weight.zero_()
    model.o_proj.weight[:, 0].fill_(1.)
    step = _step([[2], [1]], [2, 1], [0, 0])
    plan = _cache_plan(model)
    step.block_caches = NamedCacheView(plan.tensor_specs, plan.allocate(3, 'cpu').tensor_views)
    attn_metadata = SimpleNamespace()
    manager.backend_step_meta_plan.prepare(step, CudaSequenceMetadata.from_step_context(step), attn_metadata)

    def sparse_reader(q, k, v, indices, table, request, prefill, out, k_scale, v_scale, *, output_gate, k_sf, v_sf,
                      backend):
        assert q.shape == output_gate.shape == (3, 16, 256)
        assert backend == 'default' and prefill and k_scale == v_scale == 1.
        assert k.shape == v.shape == (3, 8, 2, 128) and k.dtype == v.dtype == torch.uint8
        assert k_sf.shape == v_sf.shape == (3, 8, 2, 16) and k_sf.dtype == v_sf.dtype == torch.float8_e4m3fn
        assert table.tolist() == [[2], [1]] and request.tolist() == [0, 0, 1]
        assert indices.tolist() == [[0, -1, 1], [0, 1, 2], [0, -1, 1]]
        assert torch.all(output_gate == 1)
        assert torch.all(v[2, :2] == 0x77) and torch.all(v[1, :1] == 0x77)
        assert torch.all(v_sf[2, :2].float() == 1.)
        out.copy_((6. * output_gate.float().sigmoid()).bfloat16())

    monkeypatch.setattr(cuda_qsa, '_get_flashinfer_qsa', lambda device: sparse_reader)
    inputs = torch.ones(1, 3, 16, dtype=torch.bfloat16)
    with step_ctx_manager(manager), manager.context(step):
        out = model(inputs, _rotary(torch.tensor([0, 1, 0])), attn_metadata)
    torch.testing.assert_close(out, torch.full_like(inputs, 6. * torch.sigmoid(torch.tensor(1.)).item()))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason='Hopper QSA kernel')
@pytest.mark.parametrize('prefill', [False, True])
def test_qsa_nvfp4_flashinfer_reader(prefill):
    pytest.importorskip('flashinfer', minversion='0.7.6')
    from flashinfer.sparse import qsa_sparse_paged_attention
    # Use exactly representable E2M1 groups, with scale 1 in every 16 values.
    levels = torch.tensor([6., -.5, 1., -1.5, 2., -3., 4., -6.], device='cuda', dtype=torch.bfloat16)
    pages = torch.tensor([[2, 0]], device='cuda', dtype=torch.int32)
    ids = torch.arange(67, device='cuda')
    slots = pages[0, ids // 64] * 64 + ids % 64
    signs = (1 - 2 * (ids % 2)).to(torch.bfloat16)
    key = levels.repeat(32).expand(67, 2, 256) * signs[:, None, None]
    value = key.flip((-1,)).contiguous()
    caches = [torch.zeros(3, 64, 2, 144, dtype=torch.uint8, device='cuda') for _ in range(2)]
    for rows, cache in zip((key, value), caches, strict=True):
        qwen4_qsa.store_qsa_nvfp4(cache, slots, rows)
        assert (cache.flatten(0, 1)[slots.long()][:, :, 128:] == 0x38).all()

    selected = [0, 7, 62, 64, 65, 66]
    logical = torch.full((1, 8), -1, dtype=torch.int32, device='cuda')
    logical[0, :len(selected)] = torch.tensor(selected, device='cuda')
    logical[0, -1] = len(selected)
    q = torch.zeros(1, 16, 256, device='cuda', dtype=torch.bfloat16)
    q[..., 0] = .5
    gate = torch.ones_like(q)
    k, v = caches
    out = qsa_sparse_paged_attention(
        q, k[..., :128], v[..., :128], logical, pages, torch.zeros(1, device='cuda', dtype=torch.int32),
        prefill, k_scale=1., v_scale=1., output_gate=gate,
        k_sf=k[..., 128:].view(torch.float8_e4m3fn), v_sf=v[..., 128:].view(torch.float8_e4m3fn),
        backend='default')
    keys, values = [x[selected].float().repeat_interleave(8, dim=1) for x in (key, value)]
    scores = (q.float() * keys).sum(dim=-1) / 16
    expected = (scores.softmax(0)[..., None] * values).sum(0, keepdim=True) * gate.float().sigmoid()
    torch.testing.assert_close(out.float(), expected, rtol=1e-2, atol=7e-3)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason='Hopper QSA kernel')
@pytest.mark.parametrize('length', [63, 65, 2049])
@pytest.mark.parametrize('batch', [2, 3, 4])
@torch.inference_mode()
def test_qsa_nvfp4_graph_width_preserves_eager_splits(length, batch):
    sparse = pytest.importorskip('flashinfer.sparse')
    width = qwen4_attention.qsa_decode_graph_width(length, 4, 2048)
    if width is None:
        pytest.skip('FlashInfer graph split geometry is unavailable')
    device = torch.device('cuda')
    page_count = (width + 63) // 64
    table = torch.arange(batch * page_count, dtype=torch.int32, device=device).reshape(batch, page_count)
    value_shape = (batch * page_count, 64, 2, 144)
    k, v = (torch.randint(256, value_shape, device=device, dtype=torch.uint8) for _ in range(2))
    k[..., 128:].fill_(0x38)
    v[..., 128:].fill_(0x38)
    q = torch.randn(batch, 16, 256, device=device, dtype=torch.bfloat16)
    gate = torch.randn_like(q)
    request = torch.arange(batch, device=device, dtype=torch.int32)
    positions = torch.full_like(request, -1)
    out = torch.empty_like(q)

    def attend(selection_width, output=None):
        indices = qwen4_qsa.expand_qsa_selection(positions, None, 512, 4, selection_width)
        return sparse.qsa_sparse_paged_attention(
            q, k[..., :128], v[..., :128], indices, table, request,
            False, output, k_scale=1., v_scale=1., output_gate=gate,
            k_sf=k[..., 128:].view(torch.float8_e4m3fn), v_sf=v[..., 128:].view(torch.float8_e4m3fn),
            backend='default')

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        attend(width, out)
    with torch.cuda.graph(graph, stream=stream):
        attend(width, out)

    graph.replay()
    torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)
    positions.copy_(torch.tensor([length - 1, *range(6, 6 + batch - 1)], device=device))
    graph.replay()
    expected = attend(length)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    positions.copy_(positions.flip(0))
    graph.replay()
    expected = attend(length)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_qsa_index_query_rope_rejects_wrong_table_geometry():
    query = torch.empty(2, 4, 128, dtype=torch.bfloat16)
    cos = torch.empty(2, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match='nonempty'):
        qwen4_qsa.rotate_qsa_index_query(query, (cos, cos[:1]))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason='Hopper QSA indexer')
def test_qsa_index_query_rope_rounds_only_rotary_features():
    device = torch.device('cuda')
    generator = torch.Generator(device=device).manual_seed(23)
    query = torch.randn(3, 4, 136, dtype=torch.bfloat16, device=device, generator=generator)[..., 4:132]
    angles = torch.linspace(-3, 2, 3 * 32, device=device).reshape(3, 1, 32)
    cos = torch.empty(3, 72, dtype=query.dtype, device=device)[:, 4:68]
    sin = torch.empty(3, 80, dtype=query.dtype, device=device)[:, 8:72]
    cos.copy_(angles[:, 0].cos().repeat(1, 2))
    sin.copy_(angles[:, 0].sin().repeat(1, 2))

    lower, upper, tail = query.split((32, 32, 64), dim=-1)
    c, s = (table[:, None, :32].double() for table in (cos, sin))
    lower, upper = lower.double(), upper.double()
    rotated_lower = (lower * c - (upper * s).bfloat16().double()).bfloat16()
    rotated_upper = (lower * s + (upper * c).bfloat16().double()).bfloat16()
    expected = torch.cat((rotated_lower, rotated_upper, tail), dim=-1).to(torch.float8_e4m3fn)
    actual = qwen4_qsa.rotate_qsa_index_query(query, (cos, sin))
    assert actual.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)

    for bad_query, bad_tables in ((query.cpu(), (cos, sin)), (query.half(), (cos, sin)),
                                  (query, (cos.cpu(), sin)),
                                  (query, (cos, torch.empty(3, 128, dtype=query.dtype, device=device)[:, ::2]))):
        with pytest.raises(ValueError, match='unit feature strides'):
            qwen4_qsa.rotate_qsa_index_query(bad_query, bad_tables)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason='Hopper QSA indexer')
@pytest.mark.parametrize('batch,score_width', [(2, 2048), (3, 3072), (4, 5120)])
@torch.inference_mode()
def test_qsa_competitive_graph_uses_live_lengths_and_preserves_cutoff_ties(batch, score_width):
    from lmdeploy.pytorch.kernels.cuda.sparse_index_topk import sparse_index_topk

    device = torch.device('cuda')
    page_size = 64
    page_count = score_width * 4 // page_size
    table = torch.arange(batch * page_count, dtype=torch.int32, device=device).reshape(page_count, batch).T.flip((1, ))
    table = table.contiguous()
    keys = torch.zeros((batch * page_count, page_size // 4, 128), dtype=torch.uint8, device=device)
    # A high-scoring group past the cutoff and zero-score ties everywhere else.
    keys[table[:, 32].long(), 0] = 0x38  # E4M3 1.0
    keys = keys.view(torch.float8_e4m3fn)
    query = torch.ones((batch, 4, 128), device=device).to(keys.dtype)
    starts = torch.arange(batch + 1, dtype=torch.int32, device=device)
    lengths = torch.zeros(batch, dtype=torch.int32, device=device)
    positions, slots, visible = (torch.empty_like(lengths) for _ in range(3))
    scratch = torch.full((batch, score_width), float('inf'), device=device)

    def select(width, out=None):
        qwen4_qsa.fill_qsa_decode_coordinates(table, lengths, positions, slots, page_size, visible, 4)
        scores = qwen4_qsa.score_qsa_index(query, keys, table, starts, visible, 0, batch, 1, width, 512, out)
        return sparse_index_topk(scores, visible, visible, 512, deterministic=True)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        select(score_width, scratch)
    with torch.cuda.graph(graph, stream=stream):
        actual = select(score_width, scratch)

    graph.replay()
    assert (actual == -1).all()
    assert slots.tolist() == [-1] * batch
    for values in ([2052, 11, 19, 10], [67, 4099, 2051, 24], [score_width * 4 - 1, 2051, 79, 89]):
        values = values[:batch]
        table.copy_(table.flip((0, )))
        lengths.copy_(torch.tensor(values, device=device))
        graph.replay()
        expected = select(max(values) // 4)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for row, length in enumerate(values):
            position = length - 1
            assert slots[row].item() == table[row, position // page_size].item() * page_size + position % page_size
            if length >= 2052:
                assert actual[row].tolist() == [*range(511), 512]
            else:
                groups = length // 4
                assert actual[row].tolist() == [*range(groups), *([-1] * (512 - groups))]


def test_prefill_score_budget_preserves_reader_tiles(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda import sparse_index_topk

    with get_device_manager().context(DeviceContext('cuda')):
        model = Qwen4Attention(_config(), device='cpu')
    metadata = _metadata(_step([list(range(34))], [9], [2048], page_size=64))
    query = torch.empty(9, 16, 256, dtype=torch.bfloat16)
    keys = torch.empty(34, 64, 2, 144, dtype=torch.uint8)
    index_query = torch.zeros(9, 4, 128, dtype=torch.float8_e4m3fn)
    index_cache = torch.empty(34, 16, 128, dtype=torch.float8_e4m3fn)
    row_bytes = qsa_base._workspace_row_bytes(2051, metadata.max_kv_len // 4, 512)
    reader_limit = 4 * row_bytes
    monkeypatch.setattr(qsa_base, '_QSA_READER_TILE_BYTES', reader_limit)
    allocations = []
    tile_sizes = []

    def score(q, k, table, starts, visible, begin, end, max_query_len, width, topk, out, *, fp16_decode=False):
        assert out.shape == (end - begin, width)
        allocations.append(out.untyped_storage().data_ptr())
        return out

    monkeypatch.setattr(qwen4_qsa, 'score_qsa_index', score)
    monkeypatch.setattr(sparse_index_topk, 'sparse_index_topk',
                        lambda scores, *args, **kwargs: torch.zeros(scores.shape[0], 512, dtype=torch.int32))
    monkeypatch.setattr(qwen4_qsa, 'expand_qsa_selection',
                        lambda positions, groups, topk, ratio, width: torch.zeros(len(positions), width + 1))

    def reader(q, *args, **kwargs):
        tile_sizes.append(q.size(0))

    for limit in (reader_limit, 16 * reader_limit):
        monkeypatch.setattr(qsa_base, '_score_workspace_bytes', lambda limit=limit: limit)
        model.impl._attend(reader, query, query, keys, keys, index_query, index_cache, metadata)
        assert tile_sizes == [4, 4, 1]
        assert len(set(allocations)) == 1
        tile_sizes.clear()
        allocations.clear()


@pytest.mark.parametrize(('rows', 'tile_rows', 'expected'), [
    (4096, 442, 4096),  # All tiles, including the tail, use one split.
    (450, 442, 442),   # Preserve the eight-row tail's original split.
    (4096, 31, 31),    # Preserve the large-context, multi-split reduction.
    (66, 66, 66),      # A single tile already uses its original split.
])
def test_qsa_coalesces_only_single_split_reader_tiles(rows, tile_rows, expected):
    assert _coalesced_reader_rows(rows, tile_rows, 67) == expected
