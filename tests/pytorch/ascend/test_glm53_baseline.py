# Copyright (c) OpenMMLab. All rights reserved.
"""CPU regressions for GLM-5.3 Ascend checkpoint and state handling."""

import json
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.backends.ascend.apply_rotary_emb import AscendApplyRotaryEmbImpl
from lmdeploy.pytorch.backends.ascend.kda import AscendKdaImpl
from lmdeploy.pytorch.backends.ascend.kpool import _select, kpool_score_bf16, update_cache
from lmdeploy.pytorch.backends.ascend.model_config import load_modelslim_config
from lmdeploy.pytorch.config import QuantizationConfig
from lmdeploy.pytorch.weight_loader.model_weight_loader import ModelWeightLoader


@pytest.mark.parametrize('sharded', [False, True])
def test_modelslim_loader(tmp_path, sharded):
    filename = 'quant_model_weights.safetensors'
    if sharded:
        shard = 'quant_model_weights-00001-of-00001.safetensors'
        (tmp_path / (filename + '.index.json')).write_text(json.dumps({'weight_map': {'w': shard}}))
        filename = shard
    (tmp_path / filename).touch()
    assert ModelWeightLoader(str(tmp_path))._shard_paths == (str(tmp_path / filename),)
    standard = tmp_path / 'model.safetensors'
    standard.touch()
    assert ModelWeightLoader(str(tmp_path))._shard_paths == (str(standard),)
    (tmp_path / 'quant_model_description.json').write_text('{}')
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'w': 'other.safetensors'}}))
    assert ModelWeightLoader(str(tmp_path))._shard_paths == (str(standard),)
    loader = ModelWeightLoader(str(tmp_path), quant_method='modelslim')
    assert loader._shard_paths == (str(tmp_path / filename),)
    from unittest.mock import patch

    with patch('lmdeploy.pytorch.weight_loader.model_weight_loader.get_runai_model_uri', return_value='s3://test'):
        loader = ModelWeightLoader(str(tmp_path), quant_method='modelslim')
        assert loader._runai_weight == 'quant_model_weights.safetensors'
        assert loader._is_sharded == sharded
        assert ModelWeightLoader(str(tmp_path))._runai_weight == 'model.safetensors'


@pytest.mark.parametrize('sharded', [False, True])
def test_standard_named_modelslim_and_pytorch_precedence(tmp_path, sharded):
    def checkpoint(filename):
        if sharded:
            shard = 'shard-' + filename
            (tmp_path / (filename + '.index.json')).write_text(json.dumps({'weight_map': {'w': shard}}))
            filename = shard
        (tmp_path / filename).touch()
        return (str(tmp_path / filename),)

    pt = checkpoint('pytorch_model.bin')
    standard = checkpoint('model.safetensors')
    assert ModelWeightLoader(str(tmp_path), quant_method='modelslim')._shard_paths == standard
    assert ModelWeightLoader(str(tmp_path))._shard_paths == standard
    (tmp_path / ('model.safetensors.index.json' if sharded else 'model.safetensors')).unlink()
    quant = checkpoint('quant_model_weights.safetensors')
    assert ModelWeightLoader(str(tmp_path))._shard_paths == pt
    assert ModelWeightLoader(str(tmp_path), quant_method='modelslim')._shard_paths == quant


def test_modelslim_rejects_unresolved_index_or_missing_weights(tmp_path):
    from lmdeploy.pytorch.weight_loader.model_weight_loader import _safetensors_names

    with pytest.raises(ValueError, match='ModelSlim requires'):
        ModelWeightLoader(str(tmp_path), quant_method='modelslim')
    (tmp_path / 'quant_model_weights.safetensors.index.json').touch()
    with pytest.raises(ValueError, match='Ambiguous'):
        _safetensors_names(str(tmp_path), remote=True)


def test_mixed_language_tower(tmp_path):
    prefix = 'model.language_model.layers.3.'
    description = {
        prefix + 'mlp.experts.0.' + proj + '.weight': 'W8A8_DYNAMIC' for proj in ('gate_proj', 'up_proj', 'down_proj')
    }
    for proj in ('gate_proj', 'up_proj'):
        description[prefix + 'mlp.shared_experts.' + proj + '.weight'] = 'FLOAT'
    (tmp_path / 'quant_model_description.json').write_text(json.dumps(description))
    hf = SimpleNamespace()
    load_modelslim_config(hf, tmp_path)
    cfg = QuantizationConfig.from_config(hf)
    assert cfg.get_quant_method('model.layers.3.mlp.experts', 'moe') == 'smooth_quant'
    with pytest.raises(ValueError, match='Incomplete ModelSlim expert'):
        cfg.get_quant_method('model.layers.3.mlp.experts', 'moe', num_experts=2)
    cfg.hf_quant_config['quant_description'][prefix + 'mlp.experts.1.up_proj.weight'] = 'FLOAT'
    with pytest.raises(ValueError, match='mixes quant types'):
        cfg.get_quant_method('model.layers.3.mlp.experts', 'moe')
    fused = 'model.layers.3.mlp.shared_experts.gate_up_proj'
    assert cfg.get_quant_method(fused) is None
    cfg.hf_quant_config['quant_description'][prefix + 'mlp.shared_experts.gate_proj.weight'] = 'W8A8_DYNAMIC'
    with pytest.raises(ValueError, match='mixes quant types'):
        cfg.get_quant_method(fused)


@pytest.mark.parametrize('history', [False, True])
def test_kda_prefill_conv(history):
    pytest.importorskip('triton')
    from lmdeploy.pytorch.kernels.ascend.triton_ops.causal_conv1d import causal_conv1d_ref

    x = torch.arange(8, dtype=torch.float32).reshape(1, 4, 2)
    w = torch.arange(16, dtype=x.dtype).reshape(4, 4)
    initial = torch.ones(1, 4, 3) if history else None
    args = (x, w, torch.arange(4, dtype=x.dtype), initial, True)
    torch.testing.assert_close(causal_conv1d_ref(*args, use_unfold=True), causal_conv1d_ref(*args))


def test_fp32_vision_rope():
    q = torch.arange(24).reshape(3, 2, 4).bfloat16()
    k = q[:, :1].clone()
    angles = torch.arange(12).reshape(3, 4).float()
    cos, sin = angles.cos(), angles.sin()
    op = AscendApplyRotaryEmbImpl(enable_fp32_compute=True)
    expanded = op.forward(q.unsqueeze(0).expand(2, -1, -1, -1), k.unsqueeze(0).expand(2, -1, -1, -1),
                          cos.unsqueeze(0), sin.unsqueeze(0), inplace=False)
    for x, out, batch in zip((q, k), op.forward(q, k, cos, sin, inplace=False), expanded):
        torch.testing.assert_close(batch, out.expand_as(batch), atol=0, rtol=0)
        a, b = x.float().chunk(2, dim=-1)
        expected = x.float() * cos[:, None] + torch.cat([-b, a], -1) * sin[:, None]
        torch.testing.assert_close(out, expected.bfloat16(), atol=0, rtol=0)
        assert out.data_ptr() != x.data_ptr()


def test_kpool_relu_before_reduction_and_tail():
    q = torch.tensor([[[1.0], [-1.0]]])
    gates = torch.tensor([[1.0, 2.0]])
    keys = torch.tensor([[3.0], [-2.0]], dtype=torch.bfloat16)
    torch.testing.assert_close(kpool_score_bf16(q, gates, keys), torch.tensor([[3.0, 4.0]]))
    cache = keys.view(2, 1, 1, 1)
    indices = _select(q, gates, cache, torch.tensor([[0, 1]]), torch.tensor([9]), 4, 4, 2, 1.0)
    assert indices.tolist() == [[4, 5, 6, 7, 8, -1, -1]]


def test_kpool_rollback_across_pool_boundary():
    cache = torch.zeros(2, 2, 1, 2, dtype=torch.bfloat16)
    indexer = SimpleNamespace(
        index_kpool=4,
        head_dim=2,
        index_kpool_compress_ape=torch.zeros(4, 2),
        get_block_cache=lambda: cache,
    )
    states = (torch.zeros(2, 4, 4, 2, dtype=torch.bfloat16), torch.zeros(2, 4, 4, 2, dtype=torch.bfloat16))

    def run(history, values):
        inputs = torch.tensor(values, dtype=torch.bfloat16)[None, :, None].expand(-1, -1, 2)
        meta = SimpleNamespace(
            q_seqlens=torch.tensor([len(values)]),
            kv_seqlens=torch.tensor([history + len(values)]),
            is_decoding=False,
            is_multi_token_decoding=history > 0,
            block_offsets=torch.tensor([[1]]),
        )
        update_cache(indexer, (inputs[0], torch.zeros_like(inputs[0])), states, torch.tensor([1]), meta)

    run(0, [1, 2])
    run(2, [3, 9, 10, 11])
    # Only the first draft token survived. Rewrite the pool from that exact boundary.
    run(3, [4])
    assert cache[1, 0, 0].tolist() == [2.5, 2.5]
    assert not cache[0].any()


def test_kda_prefill_state_slots():
    states = torch.zeros(3, 4, 1, 1, 1)
    ids = torch.tensor([2, 1])
    meta = SimpleNamespace(spec_state_offsets=(torch.tensor([1, 2]), torch.tensor([3, 0])))
    initial, ring, slots = AscendKdaImpl._select_state(states, ids, meta)
    AscendKdaImpl._write_state(states, ids, initial + 1, meta, ring, slots, prefill=True)
    assert states[2, 3].item() == states[1, 0].item() == 1
    assert states.sum() == 2


def test_kda_window_respects_layer_stride_and_wraparound():
    from lmdeploy.pytorch.backends.ascend.kda import _flat_state, _window_slots

    pool = torch.arange(3 * 2 * 4 * 9).view(3, 2, 4, 1, 3, 3)
    flat, stride = _flat_state(pool[:, 1])
    assert stride == 8
    table, src, dst = _window_slots(torch.tensor([2, 1]), torch.tensor([3, 6]), stride, 4, 4)
    assert table.tolist() == [[16, 17, 18, 19], [11, 8, 9, 10]]
    assert src.tolist() == [19, 10] and dst.tolist() == [16, 11]
    assert torch.equal(flat[table[1, 0]], pool[1, 1, 3])
    assert _flat_state(pool[:, 1].transpose(-2, -1)) == (None, 0)


def test_kpool_vectorized_compression():
    from lmdeploy.pytorch.backends.ascend.kpool import kpool_compress_bf16
    from lmdeploy.pytorch.nn.kpool import kpool_compress_two_pass

    generator = torch.Generator().manual_seed(7)
    keys = torch.randn(16, 4, 128, generator=generator).bfloat16()
    scores = torch.randn(16, 4, 128, generator=generator).bfloat16() * 100
    ape = torch.randn(4, 128, generator=generator)
    expected = kpool_compress_two_pass(keys, scores, ape, rotate=False)
    torch.testing.assert_close(kpool_compress_bf16(keys, scores, ape), expected)


def test_mhc_normalization_and_residual():
    from lmdeploy.pytorch.backends.ascend.hc_prepost import AscendHCPrePostImpl

    op = AscendHCPrePostImpl(4, 20, 1e-6)
    x = torch.arange(32).view(1, 2, 4, 4).float()
    reduced, post, comb = op.pre(x, torch.zeros(1, 2, 24), torch.ones(3), torch.zeros(24), torch.float32)
    torch.testing.assert_close(reduced, x.sum(-2) * (0.5 + 1e-6))
    torch.testing.assert_close(post, torch.ones_like(post))
    torch.testing.assert_close(comb, torch.full_like(comb, 0.25))
    out = op.post_expand(reduced, x, post, comb)
    expected = reduced.unsqueeze(-2) + x.mean(-2, keepdim=True)
    torch.testing.assert_close(out, expected.expand_as(x))


def test_w8a8_activation_between_grouped_matmuls(monkeypatch):
    from lmdeploy.pytorch.kernels.ascend.moe import apply_mlp_w8a8

    gate_up = torch.tensor([[20.0, -20.0, 20.0, -20.0]])
    calls = []

    def grouped(inputs, *args, **kwargs):
        calls.append(inputs[0])
        return [gate_up if len(calls) == 1 else inputs[0]]

    ops = SimpleNamespace(
        npu_dynamic_quant=lambda x, **kwargs: (x, None), npu_grouped_matmul=grouped, npu_swiglu=lambda x, dim: x
    )
    monkeypatch.setattr(torch.ops, 'npu', ops)
    weights = torch.empty(1, 2, 2)
    scales = torch.ones(1, 2, 1)
    args = (torch.zeros(1, 2), weights, scales, weights, scales, torch.ones(1), 0)
    result = apply_mlp_w8a8(*args, act_func=lambda x: x.clamp(-10, 10))
    torch.testing.assert_close(result, gate_up.clamp(-10, 10))
    calls.clear()
    torch.testing.assert_close(apply_mlp_w8a8(*args), gate_up)


@pytest.mark.parametrize('route', ['naive', 'mc2', 'all2all'])
@pytest.mark.parametrize('quantized', [True, False])
def test_moe_dispatch_preserves_activation(monkeypatch, route, quantized):
    pytest.importorskip('torch_npu')
    from lmdeploy.pytorch.kernels.ascend import npu_ops
    from lmdeploy.pytorch.kernels.ascend.types import MoECommType, MoeMetadata

    def dispatch(x, *args, act_func, valid_rows=None, prequant=False):
        if route == 'all2all':
            assert valid_rows == x.size(0) and not prequant
        return act_func(x)

    monkeypatch.setattr(npu_ops.moe, f"fused_moe_{route}", dispatch)
    comm = MoECommType.ALLTOALL if route == 'all2all' else MoECommType[route.upper()]
    meta = MoeMetadata(moe_comm_type=comm)
    x = torch.tensor([[11.0]])
    dispatch_moe = npu_ops.fused_moe_w8a8 if quantized else npu_ops.fused_moe
    weights = (x, x, x, x) if quantized else (x, x)
    output = dispatch_moe(
        x, *weights, torch.ones_like(x), torch.zeros_like(x).long(), 1, False, meta, act_func=lambda t: t.clamp_max(10)
    )
    assert output.item() == 10


def test_glm_pool_key_prefill_metadata():
    from lmdeploy.pytorch.kernels.ascend.pool_key_indexer import PoolKeyMetadata

    meta = SimpleNamespace(q_seqlens=torch.tensor([2, 3], dtype=torch.int32),
                           kv_seqlens=torch.tensor([2051, 7], dtype=torch.int32),
                           block_offsets=torch.arange(66).reshape(2, 33))
    selection = PoolKeyMetadata.for_prefill(meta, 5, 4, 2048)
    assert selection.query_ends.tolist() == [2, 5]
    assert selection.pool_counts.tolist() == [512, 1]
    assert selection.tails.tolist() == [3, 3]
    assert selection.visible.tolist() == [2050, 2051, 5, 6, 7]
    assert PoolKeyMetadata.for_prefill(meta, 4, 4, 2048) is None
    meta.kv_seqlens[1] = 3
    assert PoolKeyMetadata.for_prefill(meta, 5, 4, 2048) is None


def test_glm_pool_key_decode_padding():
    from lmdeploy.pytorch.kernels.ascend.pool_key_indexer import PoolKeyMetadata

    table = torch.arange(1, 100, dtype=torch.int32).reshape(3, 33)
    meta = SimpleNamespace(kv_seqlens=torch.tensor([0, 2, 2063]), block_offsets=table.clone())
    selection = PoolKeyMetadata.for_decode(meta, 4, 4)
    assert selection.query_ends.tolist() == [4, 8, 12]
    assert selection.pool_counts.tolist() == [1, 1, 515]
    assert selection.tails.tolist() == [0, 0, 3]
    assert selection.visible.tolist() == [0, 0, 0, 0, 0, 0, 1, 2, 2060, 2061, 2062, 2063]
    assert not selection.block_table[:2].any()
    assert torch.equal(selection.block_table[2], table[2])
    assert torch.equal(meta.block_offsets, table)


def test_mtp_graph_preserves_lookahead_pages(monkeypatch):
    from lmdeploy.pytorch.backends.ascend.graph_runner import AscendGraphRunner
    from lmdeploy.pytorch.config import CacheConfig, ModelConfig, SchedulerConfig, SpecDecodeConfig
    from lmdeploy.pytorch.paging.block_manager.default_block_manager import DefaultBlockManager
    from lmdeploy.pytorch.strategies.ar_spec.engine import ARSpecEngineStrategy

    cache = CacheConfig(max_batches=1, block_size=64, num_cpu_blocks=0, num_gpu_blocks=128,
                        device_type='ascend', max_session_len=4096)
    scheduler = SchedulerConfig(max_batches=1, max_session_len=4096, prefill_interval=64)
    reserve = ARSpecEngineStrategy(scheduler, cache, 3).get_prealloc_size(True)
    seq = SimpleNamespace(num_all_ids=4092, kv_token_limit=4096, block_size=64, logical_blocks=[])
    pages = DefaultBlockManager.num_required_blocks(SimpleNamespace(dcp=1), seq, reserve)
    assert pages == 68

    config = SimpleNamespace(hf_config=SimpleNamespace(model_type='glm5_next'))
    monkeypatch.setattr(ModelConfig, 'from_pretrained', lambda *args, **kwargs: config)
    npu = SimpleNamespace(graph_pool_handle=object, empty_cache=lambda: None)
    monkeypatch.setattr(torch, 'npu', npu, raising=False)
    draft = SpecDecodeConfig.from_config('deepseek_mtp', 3, 'draft', cache)
    assert draft.cache_config.max_session_len == cache.max_session_len
    for cfg in (cache, draft.cache_config):
        runner = AscendGraphRunner(SimpleNamespace(ctx_mgr=None), config, cfg, SimpleNamespace(eager_mode=False), 'cpu')
        assert runner.num_blocks == cache.num_gpu_blocks >= pages


@pytest.mark.parametrize('limit', [None, 65, 128])
def test_kpool_fallback_limits_only_scores(monkeypatch, limit):
    from lmdeploy.pytorch.backends.ascend import kpool

    ctx = SimpleNamespace(cache_config=SimpleNamespace(max_session_len=limit, decode_lookahead=0))
    monkeypatch.setattr(kpool, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=lambda: ctx))
    # The first two pages contain all visible pools. A speculative reservation
    # beyond the session must not be accessed by the bounded score gather.
    table = torch.tensor([[0, 1, 2 if limit is None else 999]], dtype=torch.int32)
    meta = SimpleNamespace(block_offsets=table, kv_seqlens=torch.tensor([65]), is_decoding=True)
    query = torch.ones(4, 1, 1)
    cache = torch.arange(48, dtype=torch.float).reshape(3, 16, 1, 1)
    indexer = SimpleNamespace(index_kpool=4, softmax_scale=1.0, project_query=lambda _: (query,),
                              project_head_gate=lambda _: (query.squeeze(-1),))
    indices = kpool.select_indices(indexer, None, None, cache, meta, 4)
    expected = _select(query, query.squeeze(-1), cache, table[:, :2].expand(4, -1), torch.arange(62, 66), 4, 4, 32, 1.0)
    torch.testing.assert_close(indices, expected)
    assert meta.block_offsets is table and table.shape == (1, 3)


def test_mtp_sharded_rotation_filter():
    from lmdeploy.pytorch.models.glm5_next import Glm5NextMTPModel

    model = Glm5NextMTPModel.__new__(Glm5NextMTPModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(num_hidden_layers=3, n_routed_experts=0)
    model.quantization_config = {'quant_method': 'modelslim'}
    model.rot = torch.nn.Linear(2, 2, bias=False)
    assert not model.is_unused_checkpoint_weight('rot.weight')
    assert not model.is_unused_checkpoint_weight('model.language_model.layers.3.mlp.weight')
    assert model.is_unused_checkpoint_weight('model.language_model.layers.2.mlp.weight')
    from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent

    agent = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
    agent.method = 'deepseek_mtp'
    agent._enabled = True
    agent.model_config = SimpleNamespace(draft_weight_names=('rot.weight',), llm_config=model.config)
    model.draft_head = torch.nn.Linear(2, 2, bias=False)
    head_name = 'model.language_model.layers.3.shared_head.head.weight'
    assert not model.is_unused_checkpoint_weight(head_name)
    main, draft = agent.split_updated_weights([('rot.weight', torch.eye(2)), ('lm_head.weight', torch.ones(2, 2)),
                                               (head_name, -torch.eye(2))])
    assert [name for name, _ in main] == ['lm_head.weight']
    model.load_weights(draft)
    assert model._draft_head_loaded
    torch.testing.assert_close(model.draft_head.weight, -torch.eye(2))
    assert model._rot_loaded
    torch.testing.assert_close(model.rot.weight, torch.eye(2))
    model.rot = None
    assert model.is_unused_checkpoint_weight('rot.weight')


@pytest.mark.parametrize('dtype, policy, error', [
    (torch.float16, 0, 'bfloat16'), (torch.bfloat16, 16, 'quant_policy=16')
])
def test_ascend_glm_rejects_unsupported_layouts(monkeypatch, dtype, policy, error):
    from lmdeploy.pytorch.config import CacheConfig, DistConfig, MiscConfig, ModelConfig
    from lmdeploy.pytorch.configurations.glm5_next import _validate_ascend_cache
    from lmdeploy.pytorch.engine.executor import build_executor

    config = SimpleNamespace(dtype=dtype, draft_weight_names=(), validate_cache_config_func=_validate_ascend_cache,
                             hf_config=SimpleNamespace(model_type='glm5_next'))
    monkeypatch.setattr(ModelConfig, 'from_pretrained', lambda *args, **kwargs: config)
    cache = CacheConfig(max_batches=1, block_size=64, num_cpu_blocks=0, num_gpu_blocks=32,
                        device_type='ascend', quant_policy=policy)
    with pytest.raises(ValueError, match=error):
        build_executor('glm', cache, None, DistConfig(), MiscConfig(), device_type='ascend', dtype='auto')
    assert cache.quant_policy == policy


@pytest.mark.parametrize('host_offsets', [True, False])
def test_kda_prefill_reuses_host_offsets(monkeypatch, host_offsets):
    from lmdeploy.pytorch.backends import gated_delta_rule
    from lmdeploy.pytorch.backends.ascend.gated_delta_rule import AscendGatedDeltaMeta

    manager = SimpleNamespace(build_ctx=SimpleNamespace(num_spec_tokens=0))
    monkeypatch.setattr(gated_delta_rule, 'get_step_ctx_manager', lambda: manager)
    lengths = torch.tensor([2, 1])
    cu = torch.tensor([0, 2, 3])
    attn = SimpleNamespace(is_decoding=False, is_multi_token_decoding=False, q_seqlens=lengths, kv_seqlens=lengths,
                           max_q_seqlen=2, cu_seqlens_q=cu, cu_seqlens_q_cpu=cu if host_offsets else None,
                           has_initial_state=None)
    meta = AscendGatedDeltaMeta(3, 2, torch.arange(2), attn)
    if host_offsets:
        # A device read here would fail, even in a CPU-only test.
        meta.cu_seqlens = torch.empty(3, device='meta')
    calls = []

    def chunk(q, *args, **kwargs):
        calls.append(kwargs['cu_seqlens'])
        return q, kwargs['initial_state']

    impl = AscendKdaImpl.__new__(AscendKdaImpl)
    impl.conv = SimpleNamespace(forward=lambda x, *args, **kwargs: x)
    impl.chunk_kda_fwd = chunk
    for _ in range(2):
        impl.forward(torch.zeros(1, 3, 6), torch.zeros(1, 3, 2), torch.zeros(1, 3, 1), None, None, torch.zeros(1),
                     torch.zeros(2), None, torch.zeros(2, 1, 2, 2), meta, 1, 2, None)
    assert calls[0] == [0, 2, 3] and calls[1] is calls[0]


def test_float_moe_scales_only_routed_experts(monkeypatch):
    pytest.importorskip('torch_npu')
    from lmdeploy.pytorch.backends.ascend import moe
    from lmdeploy.pytorch.models.deepseek_v2 import DeepseekV2MoE

    spec = SimpleNamespace(fp32_acc=False, output_scale=2.5, top_k=1, num_experts=1,
                           renormalize=False, ep_size=1, ep_group=None)
    impl = moe._build_fused_moe(spec)
    monkeypatch.setattr(moe, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=lambda: None))
    monkeypatch.setattr(moe, 'fused_moe', lambda x, *args, act_func: act_func(x))
    x = torch.tensor([[12.0]])

    def experts(hidden, weights, ids):
        return impl.forward(hidden, weights, ids, x, x, act_func=lambda t: t.clamp_max(10))

    layer = SimpleNamespace(experts=experts, shared_experts=lambda hidden: hidden)
    output = DeepseekV2MoE._forward_experts(layer, x, torch.ones_like(x), torch.zeros_like(x).long())
    assert output.item() == 10 * 2.5 + 12


@pytest.mark.parametrize('limit', [2048, 4096])
def test_kpool_decode_scores_new_pools_in_reserved_pages(monkeypatch, limit):
    from lmdeploy.pytorch.backends.ascend import kpool

    cfg = SimpleNamespace(max_session_len=limit, decode_lookahead=256)
    ctx = SimpleNamespace(cache_config=cfg)
    monkeypatch.setattr(kpool, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=lambda: ctx))
    # Scores increase with token position. The newest closed group must be selected.
    pages = limit // 64 + 1
    cache = torch.arange(pages * 16, dtype=torch.float).reshape(pages, 16, 1, 1)
    table = torch.arange(pages + 5).unsqueeze(0)
    query = torch.ones(4, 1, 1)
    indexer = SimpleNamespace(index_kpool=4, softmax_scale=1.0, project_query=lambda _: (query,),
                              project_head_gate=lambda _: (query.squeeze(-1),))
    meta = SimpleNamespace(block_offsets=table, kv_seqlens=torch.tensor([limit + 4]), is_decoding=True)
    indices = kpool.select_indices(indexer, None, None, cache, meta, 2048)
    assert set(indices[-1].tolist()) == set(range(limit + 4 - 2048, limit + 4)) | {-1}


@pytest.mark.parametrize('ring', [False, True])
def test_kpool_decode_skips_padding(ring):
    cache = torch.randn(2, 16, 1, 2, dtype=torch.bfloat16)
    indexer = SimpleNamespace(index_kpool=4, index_kpool_compress_ape=torch.zeros(4, 2), get_block_cache=lambda: cache)
    shape = (2, 4, 4, 2) if ring else (2, 4, 2)
    states = [torch.randn(*shape, dtype=cache.dtype) for _ in range(2)]
    saved = [x.clone() for x in (cache, *states)]
    meta = SimpleNamespace(block_offsets=torch.tensor([[1], [0], [0]]), kv_seqlens=torch.tensor([4, 0, 0]),
                           q_seqlens=torch.full((3,), 4), is_decoding=True)
    projections = [torch.randn(12, 2, dtype=cache.dtype) for _ in range(2)]
    update_cache(indexer, projections, states, torch.tensor([1, 0, 0]), meta)
    for before, after in zip(saved, (cache, *states)):
        assert torch.equal(before[0], after[0])
    assert not torch.equal(cache[1], saved[0][1])


def test_kda_padding_and_prefill_advancement():
    from lmdeploy.pytorch.backends.ascend.gated_delta_rule import AscendGatedDeltaMeta
    from lmdeploy.pytorch.backends.ascend.kda import _window_slots

    meta = SimpleNamespace(q_seqlens=torch.tensor([4, 4, 4]), cu_seqlens=torch.tensor([0, 4, 8, 12]))
    AscendGatedDeltaMeta._prepare_kda_decode(meta, torch.tensor([2, 0, -1]), torch.tensor([13, 0, 4]))
    assert meta.cu_seqlens.tolist() == [0, 4, 4, 4]
    assert meta.conv_state_indices.tolist() == [2, -1, -1]
    assert meta.cache_seqlens.tolist() == [9, 0, 0]
    _, _, dst = _window_slots(meta.state_ids, meta.cache_seqlens, 4, 4, 4)
    assert dst.tolist() == [10, -1, -1]

    state = torch.zeros(3, 4, 1, 1, 1)
    meta.q_seqlens = torch.tensor([2, 3])
    meta.cache_seqlens = torch.tensor([3, 2])
    AscendKdaImpl._write_state(state, torch.tensor([1, -1]), torch.ones(2, 1, 1, 1), meta, 4, None, prefill=True)
    assert state[1, 1].item() == 1 and state.sum().item() == 1


@pytest.mark.parametrize('ring', [False, True])
def test_kda_single_token_strided_update(ring):
    from lmdeploy.pytorch.backends.ascend.causal_conv1d import AscendCausalConv1dImpl

    op = AscendCausalConv1dImpl.__new__(AscendCausalConv1dImpl)
    op.use_kda = True
    op.use_fla_update = ring
    meta = SimpleNamespace(is_decoding=True, is_multi_token_decoding=False,
                           conv_state_indices=torch.tensor([1]), cache_seqlens=torch.tensor([9]))

    def update(x, *args, **kwargs):
        assert kwargs['cache_seqlens'] is (meta.cache_seqlens if ring else None)
        assert kwargs['conv_state_indices'] is meta.conv_state_indices
        assert kwargs['query_start_loc'] is None
        return x

    op.update_fn = update
    x = torch.ones(1, 1, 4)
    state = torch.zeros(2, 7 if ring else 3, 4)
    assert torch.equal(op.forward(x, torch.ones(4, 4), None, state, meta, 'silu'), x)


def test_zero_rope_cache_follows_storage_lifetime():
    import gc
    import weakref

    pytest.importorskip('torch_npu')
    from lmdeploy.pytorch.kernels.ascend.sparse_attention import _zero_rope_cache

    cache = torch.zeros(2, 5, 4, 1, 8)
    other = torch.zeros(2, 6, 4, 1, 8)
    operand = _zero_rope_cache(cache[0])
    assert _zero_rope_cache(other[0]).shape == (6, 4, 1, 64)
    assert _zero_rope_cache(cache[1]) is operand
    ref = weakref.ref(operand)
    del operand, cache
    gc.collect()
    assert ref() is None


def test_kda_fallback_negative_state_id():
    impl = AscendKdaImpl.__new__(AscendKdaImpl)
    impl.conv = SimpleNamespace(forward=lambda x, *args, **kwargs: x)

    def recurrent(q, k, v, gate, beta, pool, **kwargs):
        pool[1:].add_(1)
        return q, None

    impl.recurrent_kda = recurrent
    state = torch.zeros(3, 4, 1, 1, 1)
    meta = SimpleNamespace(state_ids=torch.tensor([1, -1]), cache_seqlens=torch.tensor([0, 0]),
                           is_decoding=False, is_multi_token_decoding=True, cu_seqlens=torch.tensor([0, 2, 4]))
    x = torch.ones(1, 4, 1)
    impl.forward(x.expand(-1, -1, 3), x, x, None, None, x, x, None, state, meta, 1, 1, None)
    assert state[1, :, 0, 0, 0].tolist() == [0, 1, 2, 0]
    assert not state[0].any() and not state[-1].any()


@pytest.mark.parametrize('error', [RuntimeError, AttributeError])
def test_cann_registration_failure_falls_back(monkeypatch, error):
    import builtins

    from lmdeploy.pytorch.kernels.ascend.pool_key_indexer import _get_indexer

    original = builtins.__import__

    def fail_registration(name, *args, **kwargs):
        if name == 'cann_ops_transformer':
            raise error('registration failed')
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', fail_registration)
    assert _get_indexer.__wrapped__() is None


def test_static_scale_preserves_fp32_checkpoint(monkeypatch):
    from lmdeploy.pytorch.nn.linear import w8a8

    monkeypatch.setattr(w8a8, 'get_backend', lambda: SimpleNamespace(build_op=lambda *args, **kwargs: None))
    monkeypatch.setattr(w8a8, 'get_build_model_context', lambda: SimpleNamespace(enable_deterministic=False))
    linear = w8a8.StaticW8A8Linear(2, 2, bias=False, dtype=torch.bfloat16, device='cpu')
    scale = torch.tensor([0.371])
    weight = torch.tensor([[1, -2], [3, 4]], dtype=torch.int8)
    linear.weight_loader(linear.weight, weight)
    linear.weight_loader(linear.input_scale, scale)
    linear.weight_loader(linear.deq_scale, scale * torch.tensor([0.5, 0.25]))
    assert torch.equal(linear.input_scale, scale)
    torch.testing.assert_close(linear.get_unquantized_weight(torch.float32),
                               weight.float() * torch.tensor([[0.5], [0.25]]), rtol=0, atol=0)


def test_ascend_glm_rejects_fp16_draft(monkeypatch):
    from lmdeploy.pytorch.config import CacheConfig, DistConfig, MiscConfig, ModelConfig
    from lmdeploy.pytorch.engine.executor import build_executor

    hf = SimpleNamespace(model_type='glm5_next')
    target = SimpleNamespace(dtype=torch.bfloat16, hf_config=hf)
    from lmdeploy.pytorch.configurations.glm5_next import _validate_ascend_cache

    draft = SimpleNamespace(dtype=torch.float16, hf_config=hf, draft_weight_names=('rot.weight',),
                            validate_cache_config_func=_validate_ascend_cache)
    spec = SimpleNamespace(model_config=draft, method='deepseek_mtp', num_speculative_tokens=3)
    monkeypatch.setattr(ModelConfig, 'from_pretrained', lambda *args, **kwargs: target)
    cache = CacheConfig(max_batches=1, block_size=64, num_cpu_blocks=0, num_gpu_blocks=32, device_type='ascend')
    with pytest.raises(ValueError, match='MTP on Ascend requires bfloat16'):
        build_executor('glm', cache, None, DistConfig(), MiscConfig(), specdecode_config=spec, device_type='ascend')


def test_nn_layout_partial_reload(monkeypatch):
    from lmdeploy.pytorch.backends.ascend.qmodules import AscendLinearW8A8Impl
    from lmdeploy.pytorch.nn.linear import w8a8
    from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight

    impl = AscendLinearW8A8Impl(3, 2)
    monkeypatch.setenv('DLINFER_LINEAR_USE_NN_LAYOUT', '1')
    monkeypatch.setattr(w8a8, 'get_backend', lambda: SimpleNamespace(build_op=lambda *args, **kwargs: impl))
    monkeypatch.setattr(w8a8, 'get_build_model_context', lambda: SimpleNamespace(enable_deterministic=False))
    linear = w8a8.W8A8Linear(3, 2, False, dtype=torch.bfloat16, device='cpu')
    weight = torch.arange(6, dtype=torch.int8).view(2, 3)
    scale = torch.tensor([[0.5], [1.]])
    with pytest.raises(TypeError, match='torch.int8'):
        load_weight(linear.weight, weight.float())
    load_weight(linear.weight, weight)
    load_weight(linear.scale, scale)
    linear.update_weights()
    ptr = linear.weight.data_ptr()
    linear.update_weights()
    assert linear.weight.data_ptr() == ptr and linear.weight.t().is_contiguous()
    load_weight(linear.weight, -weight)
    linear.update_weights()
    torch.testing.assert_close(linear.get_unquantized_weight(torch.float32), -weight * scale)


def test_kpool_prefill_gathers_shared_keys_once(monkeypatch):
    from lmdeploy.pytorch.backends.ascend import kpool

    shapes = []

    def score(q, gates, keys, scale):
        shapes.append(keys.shape)
        return q.new_zeros(q.size(0), keys.size(-2))

    monkeypatch.setattr(kpool, 'kpool_score_bf16', score)
    _select(torch.ones(128, 1, 1), torch.ones(128, 1), torch.ones(33, 16, 1, 1),
            torch.arange(33), torch.full((128,), 2052), 4, 2048, 513, 1.0)
    assert shapes == [(513, 1)]


def test_mtp_dummy_skips_raw_and_pooled_cache():
    from lmdeploy.pytorch.backends.ascend.kpool import update_mtp_cache

    raw = torch.zeros(2, 64, 2, 2, dtype=torch.bfloat16)
    pooled = torch.zeros(2, 16, 1, 2, dtype=raw.dtype)
    x = torch.ones(1, 8, 2, dtype=raw.dtype)
    indexer = SimpleNamespace(index_kpool=4, index_kpool_compress_ape=torch.zeros(4, 2), get_block_cache=lambda: pooled,
                              project_key=lambda x: x, project_compress_score=lambda x: x)
    meta = SimpleNamespace(q_seqlens=torch.tensor([4, 4]), kv_seqlens=torch.tensor([4, 4]), is_decoding=True,
                           cu_seqlens_q=torch.tensor([0, 4, 8]), block_offsets=torch.tensor([[0], [1]]),
                           cache_write_mask=torch.tensor([False, True]))
    update_mtp_cache(indexer, raw, x, meta)
    assert not raw[0].any() and not pooled[0].any()
    assert raw[1, :4].all() and pooled[1, 0].all()


def test_ep_capture_bucket_and_eager_sizes(monkeypatch):
    from lmdeploy.pytorch.backends.ascend import graph_runner, op_backend
    from lmdeploy.pytorch.kernels.ascend.types import MoECommType
    from lmdeploy.pytorch.model_inputs import DPMeta

    cfg = SimpleNamespace(cudagraph_capture_batch_sizes=[256], max_batches=256)
    tokens = graph_runner.capture_batch_size(cfg, 2) * 4
    monkeypatch.setattr(op_backend.SocVersion, 'is_A2', lambda: False)
    monkeypatch.setattr(op_backend.SocVersion, 'is_A3', lambda: True)
    route = op_backend._select_ep_dispatch(tokens, 512, 8, True)
    assert tokens == 1024 and route == MoECommType.ALLTOALL
    dp = DPMeta(tp_sizes=[4, 8], moe_tp_sizes=[4, 8], dp_is_decoding=True, dp_batches=[1, 2])
    context = SimpleNamespace(dp_meta=dp, moe_metadata=SimpleNamespace(moe_comm_type=route),
                              global_is_decoding=lambda: True)
    monkeypatch.setattr(graph_runner, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=lambda: context))
    runner = object.__new__(graph_runner.AscendGraphRunner)
    runner._runner_map = {}
    runner.model = torch.nn.Identity()
    runner.model.make_output_buffers = lambda x: x
    runner.backend_config = SimpleNamespace(eager_mode=False)
    runner.cache_config = cfg
    inputs = SimpleNamespace(dp_meta=dp, global_is_decoding=lambda: True)
    assert runner.update_inputs(inputs) is inputs
    assert runner(input=4) == 4
    assert dp.tp_sizes == dp.moe_tp_sizes == [4, 8]


@pytest.mark.parametrize('local_experts, receive', [(1, True), (1, False), (2, False)])
def test_alltoall_sparse_rank(monkeypatch, local_experts, receive):
    from lmdeploy.pytorch.backends.ascend.moe import AscendFusedMoEImpl
    from lmdeploy.pytorch.kernels.ascend import moe

    with pytest.raises(ValueError, match='divide evenly'):
        AscendFusedMoEImpl(1, 3, ep_size=2)
    # Simulate a rank sending one token and receiving either one or no rows.
    hidden = torch.ones(1, 3)
    ids = torch.tensor([[0 if receive else local_experts]])
    calls = []

    def exchange(out, x, **kwargs):
        calls.append((x.size(0), out.size(0)))
        if out.numel():
            out.copy_(hidden)
        return SimpleNamespace(wait=lambda: None)

    def counts(out, local, group):
        out.zero_()
        out[:local.numel()].copy_(local)

    monkeypatch.setattr(torch, 'npu', SimpleNamespace(current_device=lambda: 'cpu'), raising=False)
    monkeypatch.setattr(torch.distributed, 'all_gather_into_tensor', counts)
    monkeypatch.setattr(torch.distributed, 'all_to_all_single', exchange)
    monkeypatch.setattr(torch, 'histc', lambda x, bins, **kw: torch.bincount(x.flatten(), minlength=bins))
    monkeypatch.setattr(torch.ops.npu, 'npu_moe_token_permute',
                        lambda tokens, indices, **kw: (tokens, indices), raising=False)
    monkeypatch.setattr(torch.ops.npu, 'npu_moe_token_unpermute',
                        lambda permuted_tokens, **kw: permuted_tokens, raising=False)

    def mlp(x, *args, **kw):
        assert receive and x.size(0) == 1
        return x

    monkeypatch.setattr(moe, 'apply_mlp_w8a8', mlp)
    weights = torch.ones(local_experts, 2, 3)
    result = moe.fused_moe_all2all(hidden, weights, weights, torch.ones(1, 1), ids, False, 2, 0, None,
                                  torch.arange(local_experts).repeat(2), gate_up_scales=weights, down_scales=weights)
    assert calls == [(1, int(receive)), (int(receive), 1)]
    torch.testing.assert_close(result, hidden)


@pytest.mark.parametrize('key, value', [('linear_head_dim', 64), ('qk_rope_head_dim', 32)])
def test_ascend_glm_rejects_unsupported_geometry(key, value):
    from lmdeploy.hf_configs.configuration_glm5_next import Glm5NextConfig
    from lmdeploy.pytorch.configurations.glm5_next import Glm5NextModelConfigBuilder

    hf = Glm5NextConfig()
    setattr(hf.text_config, key, value)
    with pytest.raises(ValueError, match='KDA head_dim=128'):
        Glm5NextModelConfigBuilder.build(hf, device_type='ascend')


@pytest.mark.parametrize('overrides', [
    {'linear_head_dim': 64}, {'linear_attn_config': {'head_dim': 64}}, {'qk_rope_head_dim': 32}
])
def test_ascend_glm_rechecks_geometry_after_overrides(overrides):
    from lmdeploy.hf_configs.configuration_glm5_next import Glm5NextConfig
    from lmdeploy.pytorch.config import override_hf_config
    from lmdeploy.pytorch.configurations.glm5_next import Glm5NextModelConfigBuilder

    model = Glm5NextModelConfigBuilder.build(Glm5NextConfig(), device_type='ascend')
    model.dtype = torch.bfloat16
    cache = SimpleNamespace(quant_policy=0)
    model.validate_cache_config_func(model, cache)
    override_hf_config(model.hf_config, {'text_config': overrides})
    with pytest.raises(ValueError, match='KDA head_dim=128'):
        model.validate_cache_config_func(model, cache)


def test_ascend_glm_cache_budget():
    from lmdeploy.hf_configs.configuration_glm5_next import Glm5NextConfig
    from lmdeploy.pytorch.config import CacheConfig
    from lmdeploy.pytorch.configurations.glm5_next import Glm5NextModelConfigBuilder

    model = Glm5NextModelConfigBuilder.build(Glm5NextConfig(), device_type='ascend')
    assert model.uses_device_sparse_mla and model.mla_index_topk is None
    assert model.cache_workspace_bytes_per_token == 128
    cfg = CacheConfig(max_batches=1, block_size=64, num_cpu_blocks=0, num_gpu_blocks=32, num_reserved_gpu_blocks=1)
    assert cfg.resolve_session_len(None) == 30 * 64
    assert cfg.resolve_session_len(128) == 128
