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
from lmdeploy.pytorch.backends.hc_prepost import HCPrePostBuildSpec
from lmdeploy.pytorch.backends.indexer import V41IndexerBuildSpec
from lmdeploy.pytorch.backends.moe_router import RouterNoauxTCBuildSpec
from lmdeploy.pytorch.backends.v41_engram import V41EngramOpsBuildSpec


def test_model_device_independence_and_cached_dispatch():
    root = Path(__file__).resolve().parents[3] / 'lmdeploy/pytorch/models/deepseek_v41'
    forbidden = re.compile(r'(?:backends|kernels)\.(?:cuda|ascend|maca)|(?:import|from) triton|torch_npu|@triton')
    assert (root / 'model.py').is_file()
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
