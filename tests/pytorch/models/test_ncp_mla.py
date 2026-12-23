# Copyright (c) OpenMMLab. All rights reserved.
from functools import partial

import pytest
import torch
from test_ncp import make_config, make_model
from test_ncp_cache import make_inputs

from lmdeploy.pytorch.config import CacheConfig
from lmdeploy.pytorch.configurations import AutoModelConfigBuilder
from lmdeploy.pytorch.engine.cache_engine import CacheEngine, StateCacheEngine
from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.plan import build_block_cache_plan
from lmdeploy.pytorch.engine.model_agent.agent import model_forward
from lmdeploy.pytorch.nn.attention import Attention

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA paged MLA')


@pytest.mark.parametrize('page', [16, 32, 64, 128, 256])
@torch.inference_mode()
def test_paged_prefill_decode_history_reorder_and_fixed_split(page, monkeypatch):
    from lmdeploy.pytorch.backends.cuda.attention import fa3
    from lmdeploy.pytorch.third_party.flash_attn_interface import flash_attn_with_kvcache

    attention = Attention(24, 256, paged_prefill=True, num_splits=1, device='cuda')
    impl = attention.impl
    scheduler_calls, forward_calls = [], []
    original = fa3._get_meta_flashattn

    def scheduler(*args, **kwargs):
        scheduler_calls.append(kwargs['num_splits'])
        return original(*args, **kwargs)

    def paged(*args, **kwargs):
        forward_calls.append(kwargs['num_splits'])
        assert kwargs['scheduler_metadata'] is not None
        return flash_attn_with_kvcache(*args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError('Packed paged path must not flatten historical KV')

    monkeypatch.setattr(fa3, '_get_meta_flashattn', scheduler)
    monkeypatch.setattr(impl, 'flash_attn_with_kvcache_v3', paged)
    monkeypatch.setattr(impl, 'flatten_kv_cache', forbidden)
    table = torch.tensor([[3, 1, 4], [6, 2, 5]], device='cuda', dtype=torch.int32)
    k = torch.zeros(7, page, 24, 256, device='cuda', dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    expected_k, expected_v = k.clone(), v.clone()
    generator = torch.Generator().manual_seed(315)
    for order, histories, counts in [([0, 1], [0, 0], [page - 1, page]),
                                     ([1, 0], [page, page - 1], [1, 1]),
                                     ([0, 1], [page, page + 1], [page + 1, 2]),
                                     ([1, 0], [0, 2 * page + 1], [3, 1])]:
        pages = table[order]
        meta = attention.build_paged_metadata(histories, counts, pages, page)
        q, new_k, new_v = [torch.randn(sum(counts), 24, 256, generator=generator).to('cuda', torch.bfloat16)
                           for _ in range(3)]
        offset = 0
        for row, (h, count) in enumerate(zip(histories, counts)):
            for position in range(h, h + count):
                block = int(pages[row, position // page])
                expected_k[block, position % page] = new_k[offset]
                expected_v[block, position % page] = new_v[offset]
                offset += 1
        actual = attention(q, new_k, new_v, k, v, meta, inplace=False)
        dense_k = expected_k[pages.long()].flatten(1, 2)
        dense_v = expected_v[pages.long()].flatten(1, 2)
        expected = flash_attn_with_kvcache(q, dense_k, dense_v, cache_seqlens=meta.kv_seqlens,
                                          cu_seqlens_q=meta.cu_seqlens_q, max_seqlen_q=max(counts),
                                          causal=True, num_splits=1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.equal(k, expected_k) and torch.equal(v, expected_v)
    assert scheduler_calls == forward_calls == [1] * 4
    # Unused graph rows have queries but no KV history and cannot append into page zero.
    meta = attention.build_paged_metadata([1], [1], table[:1], page, decode_padding=2)
    assert meta.kv_seqlens.tolist() == [2, 0, 0]
    q, new_k, new_v = [torch.randn(3, 24, 256, generator=generator).to('cuda', torch.bfloat16) for _ in range(3)]
    expected_k[3, 1], expected_v[3, 1] = new_k[0], new_v[0]
    actual = attention(q, new_k, new_v, k, v, meta, inplace=False)
    dense_k, dense_v = (cache[table[:1].long()].flatten(1, 2) for cache in (expected_k, expected_v))
    expected = flash_attn_with_kvcache(q[:1], dense_k, dense_v, cache_seqlens=meta.kv_seqlens[:1],
                                       cu_seqlens_q=meta.cu_seqlens_q[:2], max_seqlen_q=1, causal=True, num_splits=1)
    torch.testing.assert_close(actual[:1], expected, atol=0, rtol=0)
    assert torch.equal(k, expected_k) and torch.equal(v, expected_v)
    before = k.clone()
    meta = attention.build_paged_metadata((), (), table[:0], page)
    empty = torch.empty(0, 24, 256, device='cuda', dtype=torch.bfloat16)
    assert attention(empty, empty, empty, k, v, meta).shape == empty.shape
    assert torch.equal(before, k) and not k[0].any()


@pytest.mark.parametrize('histories,counts', [([-1], [1]), ([0], [0]), ([200], [1]), ([0, 1], [1])])
def test_invalid_layout_rejected(histories, counts):
    attention = Attention(2, 64, paged_prefill=True, num_splits=1, device='cuda')
    table = torch.tensor([[1, 0]], device='cuda', dtype=torch.int32)
    with pytest.raises(ValueError):
        attention.build_paged_metadata(histories, counts, table, 64)


@torch.inference_mode()
def test_framework_two_clocks_continuation_and_dummy(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.mla_projection import CudaMLAProjectionImpl
    monkeypatch.setattr(CudaMLAProjectionImpl, 'supports_compact', lambda *args: False)
    c = make_config(qk_head_dim=192, v_head_dim=256, q_lora_rank=1536, kv_lora_rank=512,
                    num_attention_heads=24, num_key_value_heads=24, hidden_size=4096)
    # Operator fixture: the small-width parameter tree is not a deployable NCP model.
    base = make_model(c, device='cpu').cuda()
    assert base.model.encoder.mla_attention._get_attention(torch.device('cuda')).impl.num_splits == 1

    class MLAConsumer(type(base)):
        def prepare_inputs_for_generation(self, *args, **kwargs):
            inputs = super().prepare_inputs_for_generation(*args, **kwargs)
            meta = inputs['ncp_metadata']
            layers = (self.model.encoder.layers[3].attention, self.model.predictor.layers[3].attention)
            inputs['mla_metadata'] = tuple(layer.prepare_metadata(
                stage, inputs['block_offsets'], inputs['kernel_block_size'] // divisor, self.rotary)
                for layer, stage, divisor in zip(layers, (meta.text, meta.concept), (1, 4)))
            return inputs

        def forward(self, input_ids, ncp_metadata, mla_metadata, block_caches, **kwargs):
            self.last_positions = tuple(item.positions.clone() for item in mla_metadata)
            self.last_pages = self.ctx_mgr.current_context().block_offsets.clone()
            x = torch.nn.functional.one_hot(input_ids.flatten()[:ncp_metadata.text.num_tokens] % 4096, 4096)
            x = x.to(torch.bfloat16)
            text = self.model.encoder.layers[3].attention(x, x, mla_metadata[0], block_caches)
            ids = torch.tensor(ncp_metadata.concept_text_indices, device=x.device, dtype=torch.long)
            concept = x.index_select(0, ids)
            self.model.predictor.layers[3].attention(concept, concept, mla_metadata[1], block_caches)
            self.model.decoder.layers[3].attention(x, x, mla_metadata[0], block_caches)
            return text

    model = MLAConsumer(c, base.ctx_mgr, dtype=torch.bfloat16, device='cpu').cuda()
    for p in model.parameters():
        p.uniform_(-0.1, 0.1)
    cfg = AutoModelConfigBuilder.build(c)
    cfg.dtype = torch.bfloat16
    cache = CacheConfig(3, 64, 0, 8, kernel_block_size=64, num_state_caches=5, states_shapes=cfg.states_shapes)
    plan = build_block_cache_plan(cfg, cache, 1, partial(collect_block_cache_requests, model))
    blocks, state = CacheEngine(cache, block_cache_plan=plan), StateCacheEngine(cache, cfg)
    inputs = make_inputs([0, 0, 0], [63, 64, 65], [1, 2, 3], device='cuda')
    first = model_forward(model, inputs, cfg, blocks, state)
    assert first['hidden_states'].shape == (192, 4096)
    predictor = model.model.predictor.layers[3].attention
    pk, pv = predictor.get_kv_caches(blocks.block_caches)
    old_k, old_v = pk.clone(), pv.clone()
    next_inputs = make_inputs([65, 63, 64], [1, 1, 1], [3, 1, 2], device='cuda')
    next_inputs.block_offsets = inputs.block_offsets[[2, 0, 1]]
    second = model_forward(model, next_inputs, cfg, blocks, state)
    assert second['hidden_states'].shape == (3, 4096)
    # Only original request 0 completes a new concept; other physical pages stay unchanged.
    untouched = inputs.block_offsets[1:].flatten().long()
    assert torch.equal(pk[untouched], old_k[untouched]) and torch.equal(pv[untouched], old_v[untouched])
    assert model.last_positions[0].tolist() == [65, 63, 64]
    assert model.last_positions[1].tolist() == [15]
    assert torch.equal(model.last_pages, next_inputs.block_offsets)
    snapshot = pk.clone()
    result = model_forward(model, next_inputs.clone(is_dummy=True), cfg, blocks, state)
    assert result['hidden_states'].shape == (0, 4096) and torch.equal(pk, snapshot)


@torch.inference_mode()
def test_default_single_token_decode_keeps_existing_backend_contract():
    from lmdeploy.pytorch.backends.cuda.attention.default import TritonAttentionMetadata
    attention = Attention(2, 64, device='cuda')
    table = torch.tensor([[1], [0]], device='cuda', dtype=torch.int32)
    lengths = torch.ones(2, device='cuda', dtype=torch.int32)
    cu = torch.arange(3, device='cuda', dtype=torch.int32)
    meta = TritonAttentionMetadata(is_decoding=True, block_offsets=table, q_start_loc=cu[:-1],
                                   q_seqlens=lengths, kv_seqlens=lengths, cu_seqlens_q=cu)
    q, k, v = [torch.randn(2, 2, 64, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
    caches = [torch.zeros(2, 64, 2, 64, device='cuda', dtype=torch.bfloat16) for _ in range(2)]
    output = attention(q, k, v, *caches, meta, inplace=False)
    torch.testing.assert_close(output, v, rtol=0, atol=0)


def test_backend_without_paged_contract_rejects_request(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.pytorch.nn import attention as module
    monkeypatch.setattr(module, 'get_backend', lambda: SimpleNamespace(
        build_op=lambda *args, **kwargs: SimpleNamespace(supports_paged_prefill=False)))
    with pytest.raises(NotImplementedError, match='selected attention backend'):
        module.Attention(2, 64, paged_prefill=True, num_splits=1)


@pytest.mark.parametrize(('positions', 'config_kwargs'), [
    ((0, 8191, 8192, 262143), {}),
    ((0, 2047, 2048, 65535), {}),
    ((0, 1, 4096, 8191), dict(rope_parameters=None, max_position_embeddings=8192)),
    ((0, 1, 1024, 2047), dict(rope_parameters=None, max_position_embeddings=8192)),
])
@torch.inference_mode()
def test_mla_rotary_positions(positions, config_kwargs):
    from lmdeploy.pytorch.backends.mla_projection import MLAProjectionWeights
    from lmdeploy.pytorch.configurations.ncp import get_ncp_rotary_config
    from lmdeploy.pytorch.nn.mla_projection import MLAProjection
    from lmdeploy.pytorch.nn.rotary_embedding import build_rotary_embedding_from_config

    generator = torch.Generator(device='cuda').manual_seed(287)

    def weight(*shape):
        return torch.randn(shape, device='cuda', dtype=torch.bfloat16, generator=generator) * 0.01

    def scale(width):
        return torch.ones(width, device='cuda', dtype=torch.bfloat16)

    weights = MLAProjectionWeights(q_down=weight(1536, 4096), q_norm=weight(1536), q_up=weight(6144, 1536),
                                   kv_down=weight(576, 4096), kv_norm=weight(512), kv_up=weight(10752, 512),
                                   q_content_norm=scale(192), k_content_norm=scale(192),
                                   q_pos_norm=scale(64), k_pos_norm=scale(64))
    config = make_config(**config_kwargs)
    with torch.device('cuda'):
        rotary = build_rotary_embedding_from_config(get_ncp_rotary_config(config), torch.device('cuda'))
    factor = getattr(rotary, 'mscale', 1.0)
    operator = MLAProjection()
    pos = torch.tensor(positions, device='cuda')
    query, key = (weight(1, 4096).expand(len(pos), -1).contiguous() for _ in range(2))
    unrotated = operator(query, key, torch.zeros_like(pos), rotary.inv_freq, 1.0, weights)
    rotated = operator(query, key, pos, rotary.inv_freq, factor, weights)

    angles = (pos.float()[:, None] * rotary.inv_freq).repeat(1, 2)[:, None, :]
    for old, actual in zip(unrotated[:2], rotated[:2]):
        assert actual.shape == (len(pos), 24, 256)
        assert torch.equal(actual[..., :192], old[..., :192])
        vector = old[..., 192:].float()
        perpendicular = torch.cat((-vector[..., 32:], vector[..., :32]), dim=-1)
        expected = ((vector * angles.cos() + perpendicular * angles.sin()) * factor).bfloat16()
        torch.testing.assert_close(actual[..., 192:], expected, rtol=0, atol=0)
    assert torch.equal(rotated[2], unrotated[2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA FA3 attention')
@pytest.mark.parametrize('num_splits', [0, 1, 2])
def test_paged_prefill_respects_num_splits(num_splits):
    pytest.importorskip('flash_attn_interface')
    from lmdeploy.pytorch.nn.attention import Attention

    attention = Attention(2, 64, paged_prefill=True, num_splits=num_splits, device='cuda')
    assert attention.impl.num_splits == num_splits
