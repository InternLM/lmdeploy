# Copyright (c) OpenMMLab. All rights reserved.
"""CPU contracts for the DeepSeek V4.1 model/backend boundary."""
import ast
import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from lmdeploy.pytorch.backends.activation import SiluAndMulBuildSpec
from lmdeploy.pytorch.backends.attention import V41AttentionBuildSpec, V41AttentionMetadata
from lmdeploy.pytorch.backends.base import OpsBackend
from lmdeploy.pytorch.backends.blockedf8_modules import V41GroupedWoABuildSpec
from lmdeploy.pytorch.backends.compressor import V41CompressorBuildSpec
from lmdeploy.pytorch.backends.cuda.op_backend import CudaOpsBackend
from lmdeploy.pytorch.backends.default.op_backend import DefaultOpsBackend
from lmdeploy.pytorch.backends.dspark import DSparkOpsBuildSpec
from lmdeploy.pytorch.backends.hc_prepost import HCPrePostBuildSpec
from lmdeploy.pytorch.backends.indexer import V41IndexerBuildSpec
from lmdeploy.pytorch.backends.moe_router import RouterNoauxTCBuildSpec
from lmdeploy.pytorch.backends.v41_engram import V41EngramOpsBuildSpec


def test_model_device_independence_and_cached_dispatch():
    root = Path(__file__).resolve().parents[3] / 'lmdeploy/pytorch/models/deepseek_v41'
    forbidden = re.compile(
        r'(?:backends|kernels)\.(?:cuda|ascend|maca)|(?:import|from) triton|torch_npu|@triton|importlib\.import_module'
    )
    for expected in ('model.py', 'engram.py', 'dspark.py', 'dspark_av.py', 'dspark_sampling.py', 'dspark_config.py'):
        assert (root / expected).is_file(), expected
    for path in root.rglob('*.py'):
        source = path.read_text()
        assert not forbidden.search(source), path
        for fn in ast.walk(ast.parse(source)):
            if not isinstance(fn, ast.FunctionDef) or fn.name == '__init__':
                continue
            for call in ast.walk(fn):
                if isinstance(call, ast.Call):
                    assert ast.unparse(call.func) != 'get_backend', (path, call.lineno)
                    assert not ast.unparse(call.func).endswith('.build_op'), (path, call.lineno)


@pytest.mark.parametrize('backend', [DefaultOpsBackend, CudaOpsBackend])
@pytest.mark.parametrize('renormalize', [True, False])
def test_clamped_swiglu_and_vl_router(backend, renormalize):
    act = backend.build_op(SiluAndMulBuildSpec(inplace=False, swiglu_limit=2.))
    x = torch.tensor([[-8., 5., .5, 4., -6., 1.]], dtype=torch.bfloat16)
    gate, up = x.float().chunk(2, -1)
    expected = F.silu(gate.clamp(max=2)) * up.clamp(-2, 2)
    torch.testing.assert_close(act.forward(x), expected.bfloat16(), rtol=0, atol=0)

    spec = RouterNoauxTCBuildSpec('sqrtsoftplus', 2, 1, 1, 4, 1.5, renormalize=renormalize)
    router = backend.build_op(spec, enable_deterministic=True)
    logits = torch.tensor([[1., 3., 2., 0.]]).repeat(2, 1)
    bias = torch.tensor([4., 0., 0., 0.])
    record = torch.full((3, 2, 2), -1, dtype=torch.int32)
    weights, ids = router.forward(logits, bias, image_mask=torch.tensor([False, True]), bias_vl=bias.flip(0),
                                  out_routed_experts=record, layer_id=1, ids_dtype=torch.int32)
    assert ids.dtype == torch.int32 and ids.tolist() == [[0, 1], [3, 1]]
    assert torch.equal(record[:2, 1], ids) and record[:, 0].eq(-1).all() and record[2].eq(-1).all()
    expected = F.softplus(logits).sqrt().gather(1, ids.long())
    if renormalize:
        expected /= expected.sum(-1, keepdim=True)
    torch.testing.assert_close(weights, expected * 1.5)
    assert router.try_fused_gate_router(logits, logits, bias) is None


def test_default_hc_sinkhorn_and_residual():
    eps = 1e-6
    impl = DefaultOpsBackend.build_op(HCPrePostBuildSpec(2, 3, eps))
    mixes = torch.arange(8).float().view(1, 1, -1)
    scale, base = torch.tensor([.5, .25, 1.]), torch.arange(8).float().square() * .1
    pre, post, comb = impl.split_sinkhorn(mixes, scale, base)
    torch.testing.assert_close(pre, torch.sigmoid(mixes[..., :2] * .5 + base[:2]) + eps)
    torch.testing.assert_close(post, 2 * torch.sigmoid(mixes[..., 2:4] * .25 + base[2:4]))
    ref = (mixes + base)[..., 4:].view(1, 1, 2, 2).softmax(-1) + eps
    for axis in (-2, -1, -2, -1, -2):
        ref = ref / (ref.sum(axis, keepdim=True) + eps)
    torch.testing.assert_close(comb, ref)
    x = torch.arange(6).float().reshape(1, 1, 2, 3)
    reduced, _, _ = impl.pre(x, mixes, scale, base, torch.float32)
    torch.testing.assert_close(reduced, (x * pre.unsqueeze(-1)).sum(-2))
    expected = reduced.unsqueeze(-2) * post.unsqueeze(-1) + torch.einsum('bsij,bsid->bsjd', ref, x)
    torch.testing.assert_close(impl.post_expand(reduced, x, post, comb), expected)


def test_default_cache_compressor_indexer_and_attention():
    from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata as CudaMetadata

    assert OpsBackend.get_v41_attention_metadata_cls() is V41AttentionMetadata
    assert CudaOpsBackend.get_v41_attention_metadata_cls() is CudaMetadata
    assert issubclass(CudaMetadata, V41AttentionMetadata)
    build = DefaultOpsBackend.build_op
    meta = V41AttentionMetadata(is_decoding=False, cu_q_seqlens=torch.tensor([0, 2]), kv_seqlens=torch.tensor([2]),
                                block_offsets=torch.tensor([[0]]), max_kv_seqlen=2, block_size=2)
    slots = torch.tensor([0])
    compressor = build(V41CompressorBuildSpec(2, 4))
    kv = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]])
    state = torch.zeros(2, 2, 2, 4)
    pooled = compressor.compress_r2(kv, torch.zeros_like(kv), state, slots, meta)
    torch.testing.assert_close(pooled.float(), torch.stack([kv[0] * 0, kv.mean(0)]))
    compressor.save_c2_internal_state(kv, kv, state, torch.tensor([1]), torch.tensor([1]), meta.cu_q_seqlens, slots)
    assert torch.equal(state[1, 0, 0], kv[0]) and not state[1, 0, 1].any()
    cache = torch.zeros((1, 2, 1, 8), dtype=torch.uint8)
    values, scales = compressor.get_packed_index_cache_views(cache, 4)
    compressor.fill_compressed_kv(kv, values, meta.cu_q_seqlens, meta.kv_seqlens, meta.block_offsets, 1, 2, 2,
                                  kv_scale_cache=scales)
    indexer = build(V41IndexerBuildSpec(1, 1, 1, 4))
    q = kv.view(1, 2, 1, 4)
    selected, candidates = indexer(q, torch.ones(1, 2, 1), cache, meta)
    assert candidates is None and selected.indices_in_kvcache.tolist() == [[0], [1]]
    attn = build(V41AttentionBuildSpec(4, 1., 2, 0))
    ring = torch.zeros_like(q[0].transpose(0, 1))
    out = attn(q, kv, torch.zeros(1), meta, ring, None, slots)
    scores = (kv @ kv.T).masked_fill(torch.ones(2, 2).triu(1).bool(), -torch.inf)
    torch.testing.assert_close(out.view(2, 4), F.pad(scores, (0, 1)).softmax(-1)[:, :2] @ kv)
    assert torch.equal(ring[0], kv)
    wo = build(V41GroupedWoABuildSpec(2, 4, 4))
    assert not wo.is_available() and wo.forward_bmm(q, kv, scales, out) is None


def test_default_engram_history_lookup_and_gate():
    ops = DefaultOpsBackend.build_op(V41EngramOpsBuildSpec())
    slots, lengths = torch.tensor([0]), torch.tensor([2])
    history = torch.full((1, 1), -1, dtype=torch.int32)
    token_map = torch.arange(8)
    ops.seed_history(history, slots, torch.tensor([[3]]), torch.tensor([1]), None, token_map)
    ids = ops.hash_ids(torch.tensor([2, 4]), lengths, torch.tensor([1]), slots, history, None, token_map,
                       torch.tensor([[1, 2]]), torch.tensor([[[13]]]), torch.tensor([[0]]), 0)
    assert ids.flatten().tolist() == [2 ^ 6, 4 ^ 4] and history.item() == 4
    # Saving the boundary after token 2 must leave the live history after token 4 intact.
    checkpoint = torch.tensor([[4, 4, 4], [-1, -1, -1]], dtype=torch.int32)
    ops.update_history_cache(checkpoint, torch.tensor([3, 2, 4]), torch.tensor([2]), torch.tensor([0]),
                             torch.tensor([2]), torch.tensor([1]))
    assert checkpoint.tolist() == [[4, 4, 4], [-1, 3, 2]]
    weight = torch.full((2, 32), 0x38, dtype=torch.uint8)
    scale = torch.tensor([[127], [128]], dtype=torch.uint8)
    rows = ops.gather(torch.tensor([1, 2, 3]), weight, scale, 1, 3, 32, torch.float32)
    torch.testing.assert_close(rows, torch.tensor([1., 2., 0.])[:, None].expand(3, 32))
    x, kv = torch.ones(1, 2, 2, 4), torch.ones(2, 12)
    w = torch.ones(2, 4)
    y = ops.post_wkv(x, kv, w, w, torch.tensor([True, False]), 1e-20, 1e-6, 1)
    assert torch.equal(y[:, 0], x[:, 0])
    torch.testing.assert_close(y[:, 1], x[:, 1] + torch.tensor(2.).sqrt().sigmoid())


def test_non_cuda_clamp_dispatch():
    from lmdeploy.pytorch.backends.ascend.op_backend import AscendOpsBackend
    from lmdeploy.pytorch.backends.dlinfer.op_backend import DlinferOpsBackend
    from lmdeploy.pytorch.backends.maca.op_backend import MacaOpsBackend

    x = torch.tensor([[9., -3., -6., 5.]])
    spec = SiluAndMulBuildSpec(inplace=False, swiglu_limit=2.)
    expected = F.silu(torch.tensor([[2., -3.]])) * torch.tensor([[-2., 2.]])
    for backend in (AscendOpsBackend, DlinferOpsBackend, MacaOpsBackend):
        torch.testing.assert_close(backend.build_op(spec).forward(x), expected)


@pytest.mark.parametrize('limit', [0.0, -1.0])
def test_swiglu_limit_nonpositive_disables_clamping(limit):
    from lmdeploy.pytorch.backends.cuda.activation import TritonSiluAndMulImpl
    from lmdeploy.pytorch.backends.default.activation import DefaultSiluAndMulImpl

    spec = SiluAndMulBuildSpec(inplace=False, swiglu_limit=limit)
    assert spec.swiglu_limit is None
    x = torch.tensor([[9., -3., -6., 5.]])
    expected = F.silu(torch.tensor([[9., -3.]])) * torch.tensor([[-6., 5.]])
    for impl in (
        DefaultSiluAndMulImpl(False, limit),
        TritonSiluAndMulImpl(False, limit),
        DefaultOpsBackend.build_op(spec),
        CudaOpsBackend.build_op(spec),
    ):
        assert impl.swiglu_limit is None
        torch.testing.assert_close(impl.forward(x), expected)


def test_cuda_cached_hooks_and_deterministic_dispatch(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda import v41_router, v41_spec_rollback

    build = CudaOpsBackend.build_op
    attn = build(V41AttentionBuildSpec(512, 512**-.5, 128, 1))
    assert attn.begin_spec_transaction is v41_spec_rollback.begin_v41_spec_transaction
    assert attn.commit_spec_state is v41_spec_rollback.commit_v41_spec_state
    index = build(V41IndexerBuildSpec(512, 1, 32, 128))
    index._tp_shard_allowed = False
    assert index.runner._tp_shard_allowed is False
    index.runner._tp_shard_allowed = True
    assert index._tp_shard_allowed is True
    hc = build(HCPrePostBuildSpec(4, 20, 1e-6), enable_deterministic=True)
    assert not hc.supports_shifted_mhc_prefill_fusion()
    assert hc.split_hc_fn_bf16x2(torch.ones(2)) is None

    spec = RouterNoauxTCBuildSpec('sqrtsoftplus', 1, 1, 1, 4, 1.5)
    router = build(spec)
    deterministic = build(spec, enable_deterministic=True)
    logits, bias = torch.arange(4.).view(1, 4), torch.zeros(4)
    sentinel = object()
    monkeypatch.setattr(v41_router, 'try_v41_fused_gate_router', lambda *a, **kw: sentinel)
    monkeypatch.setattr(v41_router, 'v41_fused_router', lambda *a, **kw: sentinel)
    monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda t: t is logits))
    assert router.try_fused_gate_router(logits, logits, bias) is sentinel
    assert router.forward(logits, bias) is sentinel
    assert deterministic.try_fused_gate_router(logits, logits, bias) is None
    values, ids = deterministic.forward(logits, bias)
    assert ids.dtype == torch.int64 and ids.item() == 3
    torch.testing.assert_close(values, 1.5 * F.softplus(logits[:, 3:]).sqrt())


def test_default_fp8_window_and_partial_replica():
    impl = DefaultOpsBackend.build_op(V41AttentionBuildSpec(512, 512**-.5, 2, 0))
    ring = torch.zeros(1, 3, 584, dtype=torch.uint8)
    replica = torch.zeros(1, 1, 2, 584, dtype=torch.uint8)
    kv = torch.ones(2, 512, dtype=torch.bfloat16)
    kv[1] *= 2
    slots = torch.tensor([0])
    impl.pack_window_tokens_fp8(kv, ring, torch.tensor([0, 0]), torch.tensor([2, 0]))
    impl.copy_ring_to_replica_fp8(ring[None], replica, slots, slots, torch.tensor([4]), num_layers=1,
                                  window_size=2, end_pos=torch.tensor([3]))
    flat = replica.flatten()
    assert torch.equal(flat[:576], ring.flatten()[2 * 576:3 * 576])
    assert torch.equal(flat[1152:1160], ring.flatten()[-8:])
    assert not flat[576:1152].any() and not flat[1160:].any()
    meta = V41AttentionMetadata(is_decoding=True, kv_seqlens=torch.tensor([5]), cu_q_seqlens=torch.tensor([0, 1]))
    out = impl(torch.zeros(1, 1, 1, 512), kv[:1], torch.zeros(1), meta, ring, None, slots)
    torch.testing.assert_close(out, torch.ones_like(out))


def test_dspark_ops_backend_cpu_and_cuda_contracts():
    from lmdeploy.pytorch.kernels.cuda.step_metadata.fill_graph_common_inputs import (
        fill_v41_dspark_decode_graph_inputs,
    )

    default_ops = DefaultOpsBackend.build_op(DSparkOpsBuildSpec())
    cuda_ops = CudaOpsBackend.build_op(DSparkOpsBuildSpec())
    assert default_ops.decode_graph_staging is None
    assert cuda_ops.decode_graph_staging is fill_v41_dspark_decode_graph_inputs
    assert not default_ops.supports_triton_kernels

    # Window pack/unpack + reference sparse attention.
    ring = torch.zeros(1, 8, 584, dtype=torch.uint8)
    kv = torch.ones(2, 512, dtype=torch.bfloat16)
    kv[1] *= 2
    default_ops.pack_window_tokens_fp8(kv, ring, torch.tensor([0, 0]), torch.tensor([0, 1]))
    unpacked = default_ops.unpack_window_tokens_fp8_ref(ring)
    torch.testing.assert_close(unpacked[0, 0], torch.ones(512))
    torch.testing.assert_close(unpacked[0, 1], torch.full((512,), 2.0))

    idx, topk_len = default_ops.build_draft_sparse_indices(
        torch.tensor([2]), torch.tensor([0]), query_len=2, window_size=4, ring_capacity=8, flashmla_pad_len=0, block=8
    )
    assert idx.shape == (2, 1, 8) and topk_len.tolist() == [4, 4]
    assert idx[0, 0, :4].tolist() == [0, 1, 4, 5]

    attn_out = default_ops.draft_sparse_attention(
        torch.zeros(1, 2, 512), ring, torch.tensor([[[0, 1, -1, -1]]], dtype=torch.int32),
        torch.tensor([2], dtype=torch.int32), torch.full((2,), -1e9), softmax_scale=512**-0.5,
    )
    torch.testing.assert_close(attn_out, torch.full((1, 2, 512), 1.5), atol=1e-4, rtol=1e-4)

    # Context metadata prep.
    pos = torch.empty(4, dtype=torch.int64)
    slot = torch.empty(4, dtype=torch.int64)
    ring_pos = torch.empty(4, dtype=torch.int64)
    default_ops.prepare_ctx_meta(
        torch.tensor([3, 5]), torch.tensor([2, 1]), torch.tensor([1, 1]), torch.tensor([0, 2]),
        None, 3, 4, 2, 4, pos, slot, ring_pos,
    )
    assert pos.tolist() == [3, 4, 5, 0]
    assert slot.tolist() == [0, -1, 2, -1]
    assert ring_pos.tolist() == [3, -1, 1, -1]

    # Argmax packing + tie breaking.
    base = torch.tensor([[1.0, 2.0, 2.0, 0.5]])
    bias = torch.zeros_like(base)
    packed = default_ops.fused_add_argmax_vocab_i64(base, bias, vocab_start=10, valid_local_v=4)
    assert (0xFFFFFF - (packed.item() & 0xFFFFFF)) == 11

    # Sharded Gumbel draw + normalize on DefaultOpsBackend (pure PyTorch).
    z = torch.empty(2, 4, dtype=torch.float32)
    mx = torch.empty(1, 2, dtype=torch.float32)
    mass = torch.empty(1, 2, dtype=torch.float32)
    out_p = torch.empty(1, dtype=torch.int64)
    default_ops.sharded_gumbel_draw(
        base, bias, torch.tensor([1.0]), torch.tensor([True]), out_p, z, mx, mass,
        seed=7, counter=1, step=0, start=0, valid=4, shard=4, steps=2,
    )
    assert (0xFFFFFF - (out_p.item() & 0xFFFFFF)) == 1
    default_ops.sharded_gumbel_draw(
        base, bias, torch.tensor([1.0]), torch.tensor([True]), out_p, z, mx, mass,
        seed=7, counter=2, step=1, start=0, valid=4, shard=4, steps=2,
    )
    default_ops.sharded_normalize(z, mx, mass, shard=4, valid=4, total_rows=2)
    torch.testing.assert_close(z[0], torch.softmax(base[0], dim=-1))

    # AV budget assignment + layout packing.
    conf = torch.tensor([[0.9, 0.8, 0.5], [0.95, 0.2, 0.1]])
    caps = torch.tensor([3, 3], dtype=torch.int32)
    default_ops.assign_draft_token_budget(conf, torch.tensor([0, 1]), caps, draft_budget=3)
    assert caps.tolist() == [2, 1]
    dense = torch.arange(8).view(2, 4)
    packed_ids = torch.empty(5, dtype=torch.long)
    ver, ql, off, rows, cols, restore = default_ops.pack_layout(caps, 4, 5, dense, packed_ids)
    assert ver.tolist() == [2, 1] and ql.tolist() == [3, 2] and off.tolist() == [0, 3, 5]
    assert packed_ids.tolist() == [0, 1, 2, 4, 5]
    assert restore.tolist() == [[0, 1, 2, 2], [3, 4, 4, 4]]


def test_dspark_model_caches_ops_without_altering_module_hierarchy():
    from lmdeploy.pytorch.models.patch import build_model_context

    from lmdeploy.hf_configs.configuration_deepseek_v41 import DeepseekV41Config
    from lmdeploy.pytorch.backends.dspark import DSparkOpsImpl
    from lmdeploy.pytorch.model_inputs import BuildModelContext, SpecModelBuildContext, StepContextManager
    from lmdeploy.pytorch.models.deepseek_v41.dspark import (
        DeepseekV41DSparkModel,
        prepare_v41_dspark_hf_config,
    )
    from lmdeploy.pytorch.spec_decode.dspark_utils import parse_dspark_config

    raw_cfg = DeepseekV41Config(
        architectures=['DeepseekV41ForCausalLM'],
        dtype='bfloat16',
        text_config={
            'model_type': 'deepseek_v41_text',
            'vocab_size': 256,
            'hidden_size': 128,
            'moe_intermediate_size': 64,
            'num_hidden_layers': 4,
            'num_attention_heads': 8,
            'num_key_value_heads': 1,
            'head_dim': 512,
            'qk_rope_head_dim': 64,
            'q_lora_rank': 64,
            'o_lora_rank': 64,
            'o_groups': 4,
            'n_routed_experts': 4,
            'n_shared_experts': 1,
            'num_experts_per_tok': 2,
            'sliding_window': 128,
            'compress_ratios': [0] * 7,
            'kv_source_layer_ids': [],
            'index_source_layer_ids': [],
            'hc_mult': 4,
            'hc_sinkhorn_iters': 4,
            'engram_layer_ids': [],
            'num_nextn_predict_layers': 3,
            'dspark_block_size': 5,
            'dspark_noise_token_id': 254,
            'dspark_target_layer_ids': [1, 2, 3],
            'dspark_markov_rank': 32,
            'dspark_n_routed_experts': 4,
            'dspark_num_experts_per_tok': 2,
        },
    )
    draft_hf = prepare_v41_dspark_hf_config(raw_cfg)
    dspark_cfg = parse_dspark_config(draft_hf, num_speculative_tokens=5, target_num_layers=4)
    for k, v in (
        ('markov_rank', dspark_cfg.markov_rank),
        ('markov_head_type', dspark_cfg.markov_head_type),
        ('draft_vocab_size', dspark_cfg.draft_vocab_size),
        ('dspark_sample_from_anchor', dspark_cfg.sample_from_anchor),
        ('dspark_draft_query_len', dspark_cfg.draft_query_len),
        ('dspark_num_speculative_tokens', 5),
        ('dspark_draft_sample_method', 'greedy'),
    ):
        setattr(draft_hf, k, v)
    bm_ctx = BuildModelContext(
        enable_deterministic=False,
        spec_model_ctx=SpecModelBuildContext(
            target_aux_hidden_state_layers=dspark_cfg.target_layer_ids,
            speculative_mask_token_id=dspark_cfg.mask_token_id,
        ),
    )
    with build_model_context(bm_ctx):
        model = DeepseekV41DSparkModel(draft_hf, StepContextManager(bm_ctx), dtype=torch.bfloat16, device='cpu')
    assert isinstance(model._dspark_ops, DSparkOpsImpl)
    assert all(isinstance(layer.attn._dspark_ops, DSparkOpsImpl) for layer in model.layers)
    assert not any('_dspark_ops' in name for name, _ in model.named_modules())
    assert not any('_dspark_ops' in name for name, _ in model.named_parameters())
    assert not any('_dspark_ops' in name for name in model.state_dict())


def test_multinomial_sampling_caches_impl_per_backend(monkeypatch):
    from lmdeploy.pytorch.nn import multinomial_sampling as ms_mod

    builds = 0
    calls = 0

    class _FakeImpl:

        def forward(self, scores, seeds, offsets, indices=None):
            nonlocal calls
            calls += 1
            return torch.zeros(scores.size(0), dtype=torch.long)

    class _FakeBackend:

        @classmethod
        def build_op(cls, spec):
            nonlocal builds
            builds += 1
            return _FakeImpl()

    monkeypatch.setattr(ms_mod, 'get_backend', lambda: _FakeBackend)
    try:
        scores = torch.ones((2, 4))
        seeds = torch.zeros(2, dtype=torch.long)
        ms_mod.multinomial_sampling(scores, seeds, seeds)
        ms_mod.multinomial_sampling(scores, seeds, seeds)
        assert builds == 1 and calls == 2
    finally:
        ms_mod._MULTINOMIAL_SAMPLING_IMPL_CACHE.pop(_FakeBackend, None)
