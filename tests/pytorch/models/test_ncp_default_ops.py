# Copyright (c) OpenMMLab. All rights reserved.
"""CPU coverage for the device-independent NCP operator implementations.

Tests that need the Ascend backend module self-skip when torch_npu is
unavailable (see ``test_ascend_gating_and_compact_attention_metadata``).
"""

from types import SimpleNamespace

import pytest
import torch
from test_ncp import make_config
from test_ncp_cache import make_inputs
from test_ncp_concept import reference_align, reference_pool
from torch.nn import functional as F

from lmdeploy.pytorch.backends.concept_injection import ConceptInjectionBuildSpec
from lmdeploy.pytorch.backends.concept_state import ConceptState, ConceptStateBuildSpec
from lmdeploy.pytorch.backends.default import DefaultOpsBackend
from lmdeploy.pytorch.backends.default.concept_injection import DefaultConceptInjectionImpl
from lmdeploy.pytorch.backends.default.concept_state import DefaultConceptStateImpl
from lmdeploy.pytorch.backends.default.gated_delta_chunk import DefaultGatedDeltaChunkImpl
from lmdeploy.pytorch.backends.default.mla_projection import DefaultMLAProjectionImpl
from lmdeploy.pytorch.backends.default.mudd import DefaultCrossMuddImpl, DefaultSelfMuddImpl
from lmdeploy.pytorch.backends.default.ncp_sampling import DefaultNCPSamplingImpl
from lmdeploy.pytorch.backends.default.residual_mlp import DefaultResidualMLPImpl
from lmdeploy.pytorch.backends.gated_delta_chunk import (
    GatedDeltaChunkBuildSpec,
    GatedDeltaChunkMetadata,
    GatedDeltaChunkState,
    GatedDeltaChunkWeights,
)
from lmdeploy.pytorch.backends.mla_projection import MLAProjectionBuildSpec, MLAProjectionWeights
from lmdeploy.pytorch.backends.mudd import (
    CrossMuddBuildSpec,
    CrossMuddWeights,
    SelfMuddBuildSpec,
    SelfMuddWeights,
)
from lmdeploy.pytorch.backends.ncp_sampling import NCPSamplingBuildSpec
from lmdeploy.pytorch.backends.residual_mlp import ResidualMLPBuildSpec
from lmdeploy.pytorch.configurations import ncp as ncp_cfg
from lmdeploy.pytorch.models.ncp.layers import NCPMLAttention, NCPNorm
from lmdeploy.pytorch.models.ncp.metadata import NCPMetadata, build_concept_metadata


def _rms(x, weight=None, eps=1e-6, zero_centered=False):
    xf = x.float()
    if weight is None:
        gain = 1.0
    else:
        gain = weight.float() + 1.0 if zero_centered else weight.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * gain


def test_default_backend_registers_all_ncp_specs():
    specs = [
        (ConceptInjectionBuildSpec(), DefaultConceptInjectionImpl),
        (ConceptStateBuildSpec(), DefaultConceptStateImpl),
        (ResidualMLPBuildSpec(), DefaultResidualMLPImpl),
        (SelfMuddBuildSpec(2, 4, 1e-6), DefaultSelfMuddImpl),
        (SelfMuddBuildSpec(3, 1, 1e-6), DefaultSelfMuddImpl),
        (CrossMuddBuildSpec(1e-6), DefaultCrossMuddImpl),
        (CrossMuddBuildSpec(1e-6, True), DefaultCrossMuddImpl),
        (MLAProjectionBuildSpec(), DefaultMLAProjectionImpl),
        (GatedDeltaChunkBuildSpec(2, 4, 4, 4, 4, 1e-6), DefaultGatedDeltaChunkImpl),
        (NCPSamplingBuildSpec(), DefaultNCPSamplingImpl),
    ]
    for spec, impl in specs:
        assert isinstance(DefaultOpsBackend.build_op(spec), impl)
    with pytest.raises(RuntimeError):
        DefaultOpsBackend.build_op(object())


def test_ascend_gating_and_compact_attention_metadata(monkeypatch):
    pytest.importorskip('torch_npu')
    from lmdeploy.pytorch.backends.ascend.op_backend import AscendOpsBackend

    monkeypatch.setattr(ncp_cfg, '_has_module_spec', lambda name: name != 'dlinfer')
    ncp_cfg.check_ncp_runtime('ascend')
    assert ncp_cfg._DEVICE_RUNTIME_CHECKS['ascend'] is ncp_cfg._check_ascend_ncp_runtime
    monkeypatch.setattr(ncp_cfg, '_has_module_spec', lambda name: name != 'torch_npu')
    with pytest.raises(ImportError, match='torch_npu'):
        ncp_cfg._check_ascend_ncp_runtime('ascend')
    monkeypatch.setattr(ncp_cfg, '_has_module_spec', lambda name: name in ('torch_npu', 'dlinfer'))
    with pytest.raises(ImportError, match='dlinfer'):
        ncp_cfg._check_ascend_ncp_runtime('ascend')

    from lmdeploy.pytorch.config import CacheConfig
    cache = CacheConfig(1, 64, 0, 8, kernel_block_size=64)
    cache.device_type = 'ascend'
    from lmdeploy.pytorch.models.ncp.cache import validate_cache_config
    validate_cache_config(cache)
    cache.device_type = 'cpu'
    with pytest.raises(ValueError, match='CUDA or Ascend'):
        validate_cache_config(cache)

    step_context = SimpleNamespace(kv_caches=[], attn_metadata='stale', is_decoding=True, max_q_seqlen=1,
                                   global_is_decoding=lambda: True, input_ids=torch.zeros(2, dtype=torch.long),
                                   q_seqlens=torch.ones(2, dtype=torch.int32), dp_meta=None)
    class _FakeCtxMgr:
        build_ctx = SimpleNamespace(num_spec_tokens=0)

    monkeypatch.setattr('lmdeploy.pytorch.backends.ascend.op_backend.get_step_ctx_manager',
                        lambda: _FakeCtxMgr())

    class _FakeDistConfig:
        dp = tp = ep = 1

        class attn_tp_group:
            rank = 0
            gpu_group = None

        ep_rank = 0
        ep_gpu_group = None

    fake_dist_ctx = SimpleNamespace(
        dist_config=_FakeDistConfig(),
        attn_tp_group=SimpleNamespace(rank=0, gpu_group=None),
        ep_rank=0,
        ep_gpu_group=None,
    )

    class _FakeDistMgr:
        current_context = staticmethod(lambda: fake_dist_ctx)

    monkeypatch.setattr('lmdeploy.pytorch.backends.ascend.op_backend.get_dist_manager', _FakeDistMgr)
    saved_backend_attrs = (AscendOpsBackend.dist_meta, AscendOpsBackend.enable_graph, AscendOpsBackend.max_batches)
    AscendOpsBackend.dist_meta = None
    AscendOpsBackend.enable_graph = False
    AscendOpsBackend.max_batches = 4
    try:
        assert AscendOpsBackend.update_step_context(step_context) is step_context
        assert step_context.attn_metadata is None
        # MoE/graph metadata is built even without standard KV caches.
        assert step_context.moe_metadata is not None
        assert step_context.moe_metadata.x_active_mask is None
    finally:
        (AscendOpsBackend.dist_meta, AscendOpsBackend.enable_graph,
         AscendOpsBackend.max_batches) = saved_backend_attrs

    c = make_config(num_attention_heads=2, num_key_value_heads=2, qk_head_dim=4, qk_pos_emb_head_dim=4,
                    v_head_dim=8, q_lora_rank=8, kv_lora_rank=8)
    attention = NCPMLAttention(c, torch.bfloat16, 'cpu', layer_id=0, clock='text')
    attention.compact_cache = True
    monkeypatch.setattr(attention, '_get_attention', lambda device: pytest.fail('compact path built attention'))
    stage = NCPMetadata.build(make_inputs([0], [4], [1]).sequence_info).text
    pages = torch.tensor([[1, 2]], dtype=torch.int32)
    rotary = SimpleNamespace(inv_freq=torch.ones(2), mscale=1.0)
    metadata = attention.prepare_metadata(stage, pages, 4, rotary)
    assert metadata.attention.block_offsets.tolist() == [[1, 2]]
    assert metadata.attention.kv_seqlens.tolist() == [4]
    assert metadata.attention.q_seqlens.tolist() == [4]
    assert metadata.attention.is_decoding is False
    assert metadata.positions.tolist() == [0, 1, 2, 3]

    # Padded decode metadata pads the page table with neutral int32 rows and
    # keeps max_q_seqlen as a real dataclass field for CUDA mixed paths.
    decode_stage = NCPMetadata.build(make_inputs([4], [1], [1]).sequence_info).text
    int64_pages = torch.tensor([[1, 2]], dtype=torch.int64)
    padded = attention.prepare_metadata(decode_stage, int64_pages, 4, rotary, decode_padding=2)
    attention_meta = padded.attention
    assert attention_meta.block_offsets.dtype == torch.int32
    assert attention_meta.block_offsets.tolist() == [[1, 2], [0, 0], [0, 0]]
    assert attention_meta.kv_seqlens.tolist() == [5, 0, 0]
    assert attention_meta.q_seqlens.tolist() == [1, 1, 1]
    assert attention_meta.max_q_seqlen == 1
    assert padded.positions.tolist() == [4, 0, 0]
    from dataclasses import replace as replace_meta
    assert replace_meta(attention_meta, max_q_seqlen=3).max_q_seqlen == 3


def test_has_module_spec_rejects_pep420_namespace_package(tmp_path, monkeypatch):
    import importlib.util

    from lmdeploy.pytorch.configurations import ncp as ncp_cfg

    namespace = tmp_path / 'ncp_namespace_only'
    namespace.mkdir()
    package = tmp_path / 'ncp_real_package'
    package.mkdir()
    (package / '__init__.py').write_text('', encoding='utf-8')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(importlib.util, 'find_spec', importlib.util.find_spec)
    importlib.invalidate_caches()
    assert ncp_cfg._has_module_spec('ncp_namespace_only') is False
    assert ncp_cfg._has_module_spec('ncp_real_package') is True


def test_ncp_norm_cpu_forward_matches_fp32_reference():
    torch.manual_seed(0)
    for kind in ('zero_centered', 'standard'):
        norm = NCPNorm(16, 1e-6, kind, torch.bfloat16, 'cpu')
        norm.weight.data.uniform_(-0.2, 0.2)
        hidden = torch.randn(3, 16, dtype=torch.bfloat16)
        gain = norm.effective_gain() if kind == 'zero_centered' else norm.weight
        expected = _rms(hidden, gain, 1e-6).to(hidden.dtype)
        assert torch.equal(norm(hidden), expected)


def test_concept_injection_matches_reference():
    op = DefaultConceptInjectionImpl()
    g = torch.Generator().manual_seed(1)
    weight = (torch.randn(4096, generator=g) * 0.1).bfloat16()
    diag = (torch.randn(4096, generator=g) * 0.2).bfloat16()
    hidden = torch.randn(5, 4096, generator=g).bfloat16()
    streams = tuple(torch.randn(5, 4096, generator=g).bfloat16() for _ in range(4))
    for prepared in (False, True):
        scale = weight if prepared else weight + 1.0
        expected = ((_rms(hidden, scale, 1e-5)) * diag.float()).bfloat16()
        got = op.forward(hidden, scale if prepared else weight, diag, prepared_scale=prepared)
        assert torch.equal(got, expected)
        added = op.forward_add(streams, hidden, scale if prepared else weight, diag, prepared_scale=prepared)
        assert all(torch.equal(a, s + got) for a, s in zip(added, streams))
    empty = hidden[:0]
    assert op.forward(empty, weight, diag).shape == (0, 4096)
    assert all(x.shape == (0, 4096)
               for x in op.forward_add(tuple(s[:0] for s in streams), empty, weight, diag))


@pytest.mark.parametrize('indexed', [False, True])
def test_concept_state_matches_reference(indexed):
    width = 16
    generator = torch.Generator().manual_seed(745)
    schedule = [([0], [n], [1]) for n in range(1, 6)] + [
        ([0, 0], [8, 4], [3, 1]), ([8, 4], [3, 8], [3, 1]), ([11, 12], [1, 12], [3, 1])]
    shapes = dict(encoder_pool=(5, 3, width), encoder_bank_pool=(5, 3, 3, width),
                  latest_concept=(5, width), latest_predictor_bank=(5, 5, width))
    actual = {name: torch.zeros(shape, dtype=torch.bfloat16) for name, shape in shapes.items()}
    expected = {name: value.clone() for name, value in actual.items()}
    op = DefaultConceptStateImpl()
    for histories, counts, slots in schedule:
        for h, slot in zip(histories, slots):
            if h == 0:
                for state in (actual, expected):
                    for tensor in state.values():
                        tensor[slot].zero_()
        meta = NCPMetadata.build(make_inputs(histories, counts, slots).sequence_info)
        plan = build_concept_metadata(meta, 'cpu', indexed=indexed)

        def values(rows, sources=1):
            return torch.randn(rows, sources, width, generator=generator).bfloat16()

        hidden, bank = values(sum(counts))[:, 0].contiguous(), values(sum(counts), 3)
        out, sources = op.pool(hidden, tuple(bank[:, i].contiguous() for i in range(3)),
                               ConceptState(**actual), plan)
        ref, ref_bank = reference_pool(hidden, bank, expected, meta)
        assert torch.equal(out, ref)
        assert torch.equal(torch.stack(sources, 1), ref_bank)
        concepts, predictor = values(len(out))[:, 0].contiguous(), values(len(out), 5)
        aligned, aligned_src = op.align(concepts, tuple(predictor[:, i].contiguous() for i in range(5)),
                                        ConceptState(**actual), plan)
        ref, ref_bank = reference_align(concepts, predictor, expected, meta)
        if indexed:
            dense = build_concept_metadata(meta, 'cpu').aligned_rows
            assert torch.equal(plan.aligned_rows.index_select(0, plan.text_to_concept), dense)
            streams = (hidden, bank[:, 0], bank[:, 1], bank[:, 2])
            adds = op.add_rows(streams, aligned, plan.text_to_concept)
            for result, stream in zip(adds, streams):
                assert torch.equal(result, stream + ref)
            aligned = aligned.index_select(0, plan.text_to_concept)
            aligned_src = tuple(x.index_select(0, plan.text_to_concept) for x in aligned_src)
        assert torch.equal(aligned, ref)
        assert torch.equal(torch.stack(aligned_src, 1), ref_bank)
        for name in actual:
            assert torch.equal(actual[name], expected[name]), name
        assert all(not tensor[0].any() for tensor in actual.values())


def test_residual_mlp_matches_reference():
    torch.manual_seed(42)
    op = DefaultResidualMLPImpl()

    def tensor(*shape):
        return (torch.randn(*shape) * 0.02).bfloat16()

    rows = 5
    attention, residual = tensor(rows, 4096), tensor(rows, 4096)
    scales = tuple(tensor(4096) for _ in range(3))
    fc1, fc2 = tensor(512, 4096), tensor(4096, 256)
    actual = op.forward(attention, residual, *scales, fc1, fc2, 2048)
    hidden = residual.float() + _rms(attention, scales[0], zero_centered=True)
    combined_inv = torch.rsqrt(hidden.square().mean(-1, keepdim=True) + 1e-6)
    normalized = ((hidden * combined_inv) * (scales[1].float() + 1.0)).bfloat16()
    packed = F.linear(normalized, fc1)
    gate, up = packed.chunk(2, dim=-1)
    activated = ((gate.float() * torch.sigmoid(gate.float())) * up.float()).bfloat16()
    projected = F.linear(activated, fc2)
    expected = (hidden + _rms(projected, scales[2], zero_centered=True)).bfloat16()
    # The CPU path is op-order identical to the reference; the bounds absorb
    # bf16 GEMM/FMA reordering when this op-level check runs on NPU.
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.055)
    assert op.normalize_streams((attention,), scales[0], 2048)[0].shape == attention.shape
    assert torch.equal(op.normalize(attention, scales[0], 2048),
                       _rms(attention, scales[0] + 1.0).bfloat16())


def _mudd_reference(current, sources, residuals, reciprocal, w, self_route):
    x = (current.float() * reciprocal.float() * (w.router_norm + 1).float()).bfloat16()
    hidden = F.linear(x.float(), w.router_w1.float()).bfloat16()
    hidden = F.gelu(hidden.float()).bfloat16()
    score = F.linear(hidden.float(), w.router_w2.float()).bfloat16()
    bias = w.static_weight if self_route else w.static_logits
    prob = (score.reshape(len(current), *bias.shape).float() + bias.float()).softmax(-1)
    normed = [s.float() * torch.rsqrt(s.float().square().mean(-1, keepdim=True) + 1e-6)
              * (w.source_norm + 1).float() for s in sources]
    outputs = []
    for role in range(prob.shape[1]):
        mix = sum(prob[:, role, i:i + 1] * value for i, value in enumerate(normed))
        inv = torch.rsqrt(mix.square().mean(-1, keepdim=True) + 1e-6)
        if self_route and len(sources) == 4:
            mix = mix.bfloat16().float()
        update = mix * inv * ((w.post_norm[role] + 1).float())
        if not self_route:
            update = w.gate[role].float().tanh() * update
        base = residuals[role] if role < len(residuals) else residuals[0]
        outputs.append((base.float() + update).bfloat16())
    return outputs


def test_self_and_cross_mudd_match_reference():
    g = torch.Generator().manual_seed(7)
    width = 16
    for sources, roles in ((2, 4), (3, 4), (3, 1), (4, 4), (5, 4), (5, 1)):
        x = (torch.randn(3, width, generator=g) * 0.5).bfloat16()
        history = tuple((torch.randn(3, width, generator=g) * 0.5).bfloat16() for _ in range(sources - 1))
        w = SelfMuddWeights(
            router_norm=(torch.randn(width, generator=g) * 0.1).bfloat16(),
            source_norm=(torch.randn(width, generator=g) * 0.1).bfloat16(),
            router_w1=(torch.randn(sources * roles, width, generator=g) * 0.05).bfloat16(),
            router_w2=(torch.randn(sources * roles, sources * roles, generator=g) * 0.05).bfloat16(),
            static_weight=(torch.randn(roles, sources, generator=g) * 0.1).bfloat16(),
            post_norm=(torch.randn(roles, width, generator=g) * 0.1).bfloat16())
        op = DefaultSelfMuddImpl(SelfMuddBuildSpec(sources, roles, 1e-6))
        out = op.forward(x, history, w)
        inv_x = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        expected = _mudd_reference(x, (*history, x), (x,) * 4, inv_x, w, True)
        compare = expected * 4 if roles == 1 else expected
        assert len(out) == 4 and len(compare) == 4
        for actual, ref in zip(out, compare):
            torch.testing.assert_close(actual, ref, rtol=0.02, atol=0.02)
        if roles == 1:
            assert len({t.data_ptr() for t in out}) == 1

    for sources in (3, 5):
        x = (torch.randn(4, width, generator=g) * 0.5).bfloat16()
        sources_data = tuple((torch.randn(6 if sources == 5 else 4, width, generator=g) * 0.5).bfloat16()
                             for _ in range(sources))
        rows = torch.tensor([0, 5, 2, 2]) if sources == 5 else None
        streams = tuple((torch.randn(4, width, generator=g) * 0.5).bfloat16() for _ in range(4))
        w = CrossMuddWeights(
            router_norm=(torch.randn(width, generator=g) * 0.1).bfloat16(),
            source_norm=(torch.randn(width, generator=g) * 0.1).bfloat16(),
            router_w1=(torch.randn(4 * sources, width, generator=g) * 0.05).bfloat16(),
            router_w2=(torch.randn(4 * sources, 4 * sources, generator=g) * 0.05).bfloat16(),
            static_logits=(torch.randn(4, sources, generator=g) * 0.1).bfloat16(),
            post_norm=(torch.randn(4, width, generator=g) * 0.1).bfloat16(),
            gate=(torch.randn(4, generator=g) * 0.1).bfloat16())
        op = DefaultCrossMuddImpl(CrossMuddBuildSpec(1e-6, True))
        inv = op.inverse_rms(x)
        out = op.forward(x, sources_data, streams, inv, w, source_rows=rows)
        selected = sources_data if rows is None else tuple(s.index_select(0, rows) for s in sources_data)
        expected = _mudd_reference(x, selected, streams, inv, w, False)
        for actual, ref in zip(out, expected):
            torch.testing.assert_close(actual, ref, rtol=0.02, atol=0.02)


def _mla_weights(g, heads, qk_dim, pos_dim, v_dim, rank, hidden, q_lora):
    def weight(*shape, scale=0.1):
        return (torch.randn(*shape, generator=g) * scale).bfloat16()
    return MLAProjectionWeights(
        q_down=weight(q_lora, hidden), q_norm=weight(q_lora), q_up=weight(heads * (qk_dim + pos_dim), q_lora),
        kv_down=weight(rank + pos_dim, hidden), kv_norm=weight(rank),
        kv_up=weight(heads * (qk_dim + v_dim), rank), q_content_norm=weight(qk_dim),
        k_content_norm=weight(qk_dim), q_pos_norm=weight(pos_dim), k_pos_norm=weight(pos_dim))


def test_mla_projection_expanded_and_compact_attention():
    g = torch.Generator().manual_seed(11)
    heads, qk_dim, pos_dim, v_dim, rank, hidden, q_lora = 2, 4, 4, 8, 8, 16, 8
    w = _mla_weights(g, heads, qk_dim, pos_dim, v_dim, rank, hidden, q_lora)
    op = DefaultMLAProjectionImpl()
    assert op.supports_compact(torch.bfloat16, object())
    assert not op.supports_compact(torch.float16, object())
    assert op.prepare_compact_plan(None, 4, (), ()) is None

    def rand(*shape):
        return (torch.randn(*shape, generator=g) * 0.1).bfloat16()

    query, key = rand(5, hidden), rand(5, hidden)
    positions = torch.tensor([0, 1, 2, 3, 4])
    inv_freq = torch.rand(pos_dim // 2, generator=g)
    factor = 1.346
    q, k, value = op.forward(query, key, positions, inv_freq, factor, w)
    assert q.shape == (5, heads, qk_dim + pos_dim)
    assert k.shape == q.shape and value.shape == (5, heads, v_dim)
    out_proj = (torch.randn(hidden, heads * v_dim, generator=g) * 0.1).bfloat16()
    hidden_out = op.project_output(value.flatten(-2), out_proj)
    assert hidden_out.shape == (5, hidden)

    page_size = 4
    npages = 8
    pages = torch.zeros(npages, page_size, 1, rank + pos_dim, dtype=torch.bfloat16)
    scales = torch.zeros(npages, page_size, heads, dtype=torch.float32)
    table = torch.tensor([[0, 4], [1, 5]], dtype=torch.int32)
    meta = SimpleNamespace(is_decoding=False, block_offsets=table,
                           q_seqlens=torch.tensor([3, 2], dtype=torch.int32),
                           kv_seqlens=torch.tensor([3, 2], dtype=torch.int32),
                           q_start_loc=torch.tensor([0, 3], dtype=torch.int32),
                           cu_seqlens_q=torch.tensor([0, 3, 5], dtype=torch.int32), max_q_seqlen=3)
    key_weight = w.kv_up.view(heads, qk_dim + v_dim, rank)[:, :qk_dim].contiguous()
    compact_out = op.forward_compact(query, key, positions, inv_freq, factor, w, key_weight, pages, scales,
                                     meta, (0, 0), (3, 2))
    _, record, scale_new = op._project_compact_inputs(query, key, positions, inv_freq, factor, w, key_weight)
    assert torch.equal(pages[0, 0, 0], record[0]) and torch.equal(pages[1, 1, 0], record[4])
    assert torch.equal(scales[1, 0], scale_new[3])
    expected_rows = []
    row = 0
    for count in (3, 2):
        qs, ks, vs = q[row:row + count].float(), k[row:row + count].float(), value[row:row + count].float()
        for t in range(count):
            logits = (qs[t][None, :, :] * ks[:t + 1]).sum(-1).T / ((qk_dim + pos_dim) ** 0.5)
            expected_rows.append(torch.einsum('hk,khd->hd', logits.softmax(-1), vs[:t + 1]).bfloat16())
        row += count
    torch.testing.assert_close(compact_out, torch.stack(expected_rows), rtol=0.02, atol=0.01)

    # Decode step appends one record per request and attends over history.
    q_dec, k_dec = rand(2, hidden), rand(2, hidden)
    pos_dec = torch.tensor([3, 2])
    meta_dec = SimpleNamespace(is_decoding=True, block_offsets=table,
                               q_seqlens=torch.tensor([1, 1], dtype=torch.int32),
                               kv_seqlens=torch.tensor([4, 3], dtype=torch.int32),
                               q_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                               cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32), max_q_seqlen=1)
    dec_out = op.forward_compact(q_dec, k_dec, pos_dec, inv_freq, factor, w, key_weight, pages, scales,
                                 meta_dec, (3, 2), (1, 1))
    assert dec_out.shape == (2, heads, v_dim)
    _, dec_record, dec_scale = op._project_compact_inputs(q_dec, k_dec, pos_dec, inv_freq, factor, w, key_weight)
    assert torch.equal(pages[0, 3, 0], dec_record[0])
    assert torch.equal(scales[1, 2], dec_scale[1])


def _gdn_fixture(heads_k=2, heads_v=4, kd=4, vd=4, hidden=8, seed=5):
    generator = torch.Generator().manual_seed(seed)
    key_width, value_width = heads_k * kd, heads_v * vd
    channels = 2 * key_width + value_width
    spec = GatedDeltaChunkBuildSpec(heads_k, heads_v, kd, vd, 4, 1e-6)

    def rand(*shape, scale=0.2):
        return (torch.randn(*shape, generator=generator) * scale).bfloat16()

    weights = GatedDeltaChunkWeights(
        projection=rand(key_width * 2 + value_width * 2 + heads_v * 2, hidden),
        convolution=rand(channels, 4), a_log=rand(heads_v), dt_bias=rand(heads_v),
        output_norm=rand(vd), output=rand(hidden, value_width))
    return spec, weights, generator


def test_gated_delta_chunk_matches_reference_and_states():
    heads_k, heads_v, kd, vd, hidden = 2, 4, 4, 4, 8
    spec, weights, generator = _gdn_fixture(heads_k, heads_v, kd, vd, hidden)
    op = DefaultGatedDeltaChunkImpl(spec)
    key_width, value_width = heads_k * kd, heads_v * vd
    channels = 2 * key_width + value_width

    def rand(rows):
        return (torch.randn(rows, hidden, generator=generator) * 0.2).bfloat16()

    def reference(q, k, v, conv_state, rec_state, starts, counts, slots):
        splits = (key_width, key_width, value_width, value_width, heads_v, heads_v)
        qp, kp, vp, zp, bp, ap = [F.linear(x, w) for x, w in
                                  zip((q, k, v, q, q, q), weights.projection.split(splits, 0))]
        raw = torch.cat((qp, kp, vp), -1)
        z = zp.reshape(-1, heads_v, vd)
        beta = torch.sigmoid(bp.float()).bfloat16().float()
        decay_g = (-weights.a_log.float().exp()) * F.softplus(ap.float() + weights.dt_bias.float())
        conv_w = weights.convolution.float()
        cores = []
        offset = 0
        for start, count, slot in zip(starts, counts, slots):
            if start != 0:
                hist = conv_state[slot].clone()
                state = rec_state[slot].float().clone()
            else:
                hist = torch.zeros_like(conv_state[slot])
                state = torch.zeros(heads_v, vd, kd)
            for local in range(count):
                row = offset + local
                nr = raw[row]
                acc = sum(hist[:, j].float() * conv_w[:, j] for j in range(3)) + nr.float() * conv_w[:, 3]
                conv = (acc * torch.sigmoid(acc)).bfloat16()
                hist = torch.stack((hist[:, 1], hist[:, 2], nr), 1)
                qk = conv[:2 * key_width].reshape(2 * heads_k, kd).float()
                qk = (qk * torch.rsqrt(qk.square().sum(-1, keepdim=True) + 1e-6)).bfloat16()
                qh, kh = qk.split(heads_k, 0)
                qh = qh.repeat_interleave(heads_v // heads_k, 0).float()
                kh = kh.repeat_interleave(heads_v // heads_k, 0).float()
                val = conv[2 * key_width:].reshape(heads_v, vd).float()
                decayed = state * decay_g[row].exp()[:, None, None]
                delta = (val - (decayed * kh[:, None, :]).sum(-1)) * beta[row][:, None]
                state = decayed + kh[:, None, :] * delta[:, :, None]
                cores.append((state * qh[:, None, :]).sum(-1) * (kd ** -0.5))
            if slot > 0:
                conv_state[slot].copy_(hist)
                rec_state[slot].copy_(state.to(rec_state.dtype))
            offset += count
        core = torch.stack(cores).bfloat16()
        gain = weights.output_norm.float() + 1.0
        core_f = core.float()
        normed = (core_f * torch.rsqrt(core_f.square().mean(-1, keepdim=True) + 1e-6) * gain).bfloat16()
        hidden_rows = (normed.float() * F.silu(z.float())).bfloat16()
        return F.linear(hidden_rows.reshape(len(q), -1), weights.output)

    q, k, v = rand(8), rand(8), rand(8)
    conv_state = torch.zeros(4, channels, 3, dtype=torch.bfloat16)
    rec_state = torch.zeros(4, heads_v, vd, kd, dtype=torch.bfloat16)
    plan = GatedDeltaChunkMetadata.build([0, 0], [0, 5, 8], [1, 2], 'cpu')
    out = op.forward(q, k, v, weights, GatedDeltaChunkState(conv_state, rec_state), plan, None)
    conv_ref = torch.zeros_like(conv_state)
    rec_ref = torch.zeros_like(rec_state)
    expected = reference(q, k, v, conv_ref, rec_ref, [0, 0], [5, 3], [1, 2])
    assert torch.equal(out, expected)
    assert torch.equal(conv_state, conv_ref)
    assert torch.equal(rec_state, rec_ref)

    # Warm append with a poisoned reserved slot and untouched inactive slot.
    conv_actual = torch.zeros(8, channels, 3, dtype=torch.bfloat16)
    rec_actual = torch.zeros(8, heads_v, vd, kd, dtype=torch.bfloat16)
    conv_actual[5].copy_(conv_state[1])
    rec_actual[5].copy_(rec_state[1])
    conv_actual[2].copy_(conv_state[2])
    rec_actual[2].copy_(rec_state[2])
    conv_actual[0].fill_(float('nan'))
    rec_actual[0].fill_(float('nan'))
    conv_actual[7].fill_(0.5)
    rec_actual[7].fill_(0.5)
    conv_expected = conv_actual.clone()
    rec_expected = rec_actual.clone()
    plan = GatedDeltaChunkMetadata.build([0, 6], [0, 3, 7], [5, 2], 'cpu')
    q, k, v = rand(7), rand(7), rand(7)
    out = op.forward(q, k, v, weights, GatedDeltaChunkState(conv_actual, rec_actual), plan, None)
    expected = reference(q, k, v, conv_expected, rec_expected, [0, 6], [3, 4], [5, 2])
    assert torch.equal(out, expected)
    assert torch.equal(conv_actual[5], conv_expected[5]) and torch.equal(rec_actual[5], rec_expected[5])
    assert torch.equal(conv_actual[2], conv_expected[2]) and torch.equal(rec_actual[2], rec_expected[2])
    assert conv_actual[0].isnan().all() and rec_actual[0].isnan().all()
    assert torch.equal(conv_actual[7], conv_expected[7]) and torch.equal(rec_actual[7], rec_expected[7])
    assert torch.equal(conv_actual[1], torch.zeros_like(conv_actual[1]))


def test_ncp_sampling_default_cpu():
    sampler = DefaultNCPSamplingImpl()
    scores = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    temperature = torch.tensor([0.0, 2.0])
    got = sampler.apply_temperature(scores.clone(), temperature)
    assert got[0].tolist() == [1.0, 2.0, 3.0]
    torch.testing.assert_close(got[1], torch.tensor([2.0, 2.5, 3.0]))
    # Pinned vLLM-NCP batch-8 sampled tokens from the CUDA test.
    batch = 8
    raw = torch.full((batch, 256), -20., dtype=torch.bfloat16)
    raw[:, [3, 17, 66, 110, 182]] = raw.new_tensor([32., 32., 32., 30., 29.])
    rows = torch.arange(batch)
    seeds = 42 + rows + (rows % 2) * (1 << 32)
    offsets = torch.full_like(rows, 513)
    processed = sampler.apply_temperature(raw.float(), torch.full((batch,), 0.6))
    filtered = sampler.filter_top_k_top_p(processed.clone(), None, torch.full((batch,), 0.6))
    assert sampler.sample_gumbel(filtered, seeds, offsets).tolist() == [3, 3, 3, 17, 17, 3, 3, 3]
    assert sampler.sample_gumbel(filtered.clone(), seeds, offsets).tolist() == [3, 3, 3, 17, 17, 3, 3, 3]
    # Fixed-seed V2 Murmur3 vectors shared with the CUDA sampler test.
    seeds = torch.tensor([0, 42, 42 + 2**32, 2**63 - 1, -1, -2**63, 42])
    offsets = torch.tensor([1, 513, 513, 65536, 65536, 65537, 514])
    logits = torch.zeros((len(seeds), 4099), dtype=torch.float32)
    assert sampler.sample_gumbel(logits, seeds, offsets).tolist() == [887, 3712, 80, 797, 699, 1264, 2306]


# ---------------------------------------------------------------------------
# Cross-step record-index cache (decode read window): warm/cold/verify/capture
# behaviour of the flat-index cache used by the compact decode path.
# ---------------------------------------------------------------------------


def _patch_idx_cache_envs(monkeypatch, **overrides):
    from lmdeploy.pytorch import envs as _envs

    values = dict(ncp_idx_cache_disable=False,
                  ncp_idx_cache_verify=False,
                  ncp_idx_min_window=0)
    values.update(overrides)
    for name, value in values.items():
        monkeypatch.setattr(_envs, name, value, raising=False)


def _idx_registry_key(blocks, page_size, rows):
    return (0, page_size, tuple(blocks.shape), rows)


def test_record_index_cache_matches_from_scratch_rebuild(monkeypatch):
    from lmdeploy.pytorch.backends.default.mla_projection import (
        _IDX_STATE_REGISTRY,
        _cold_record_index,
        _decode_idx_state,
    )

    _patch_idx_cache_envs(monkeypatch)
    page_size, rows = 4, 2
    blocks = torch.tensor([[3, 7, 1], [5, 9, 2]], dtype=torch.int32)
    _IDX_STATE_REGISTRY.pop(_idx_registry_key(blocks, page_size, rows), None)

    # Cold build: fill the whole table from the live block table.
    meta = object()
    idx = _decode_idx_state(blocks, torch.tensor([7, 3], dtype=torch.long), page_size,
                            [7, 3], meta, False, 0)
    assert idx is not None
    reference = _cold_record_index(blocks, page_size, rows, idx.shape[1], blocks.device)
    assert torch.equal(idx, reference)

    # Warm step: per-row totals grow by exactly one; one new column per row.
    meta2 = object()
    idx2 = _decode_idx_state(blocks, torch.tensor([8, 4], dtype=torch.long), page_size,
                             [8, 4], meta2, False, 0)
    assert idx2 is idx
    reference = _cold_record_index(blocks, page_size, rows, 9, blocks.device)
    assert torch.equal(idx[:, :9], reference[:, :9])


def test_record_index_cache_verify_detects_page_remap(monkeypatch):
    from lmdeploy.pytorch.backends.default.mla_projection import (
        _IDX_STATE_REGISTRY,
        _decode_idx_state,
    )

    _patch_idx_cache_envs(monkeypatch)
    page_size, rows = 4, 2
    blocks = torch.tensor([[3, 7, 1], [5, 9, 2]], dtype=torch.int32)
    _IDX_STATE_REGISTRY.pop(_idx_registry_key(blocks, page_size, rows), None)
    meta = object()
    assert _decode_idx_state(blocks, torch.tensor([7, 3], dtype=torch.long), page_size,
                             [7, 3], meta, False, 0) is not None

    # Remap a live page id between steps; verify mode must reject the warm
    # extension instead of silently serving stale slots.
    _patch_idx_cache_envs(monkeypatch, ncp_idx_cache_verify=True)
    blocks[0, 1] = 11
    with pytest.raises(AssertionError, match='record-index'):
        _decode_idx_state(blocks, torch.tensor([8, 4], dtype=torch.long), page_size,
                          [8, 4], object(), False, 0)


def test_record_index_cache_capture_requires_min_width(monkeypatch):
    from lmdeploy.pytorch.backends.default.mla_projection import (
        _IDX_STATE_REGISTRY,
        _decode_idx_state,
    )

    _patch_idx_cache_envs(monkeypatch)
    page_size, rows = 4, 2
    blocks = torch.tensor([[3, 7, 1], [5, 9, 2]], dtype=torch.int32)
    _IDX_STATE_REGISTRY.pop(_idx_registry_key(blocks, page_size, rows), None)

    # Capture needs a cache at least as wide as the graph read window; a
    # narrower table must fall back (caller keeps the per-step rebuild).
    assert _decode_idx_state(blocks, torch.tensor([7, 3], dtype=torch.long), page_size,
                             [7, 3], object(), True, 64) is None
    # A wide-enough request cold-builds and is adopted for capture.
    idx = _decode_idx_state(blocks, torch.tensor([7, 3], dtype=torch.long), page_size,
                            [7, 3], object(), True, 8)
    assert idx is not None and idx.shape[1] >= 8


def test_record_index_cache_disable_and_rebuild_fallback(monkeypatch):
    from lmdeploy.pytorch.backends.default.mla_projection import (
        _IDX_STATE_REGISTRY,
        _decode_idx_state,
    )

    _patch_idx_cache_envs(monkeypatch, ncp_idx_cache_disable=True)
    page_size, rows = 4, 2
    blocks = torch.tensor([[3, 7, 1], [5, 9, 2]], dtype=torch.int32)
    _IDX_STATE_REGISTRY.pop(_idx_registry_key(blocks, page_size, rows), None)
    assert _decode_idx_state(blocks, torch.tensor([7, 3], dtype=torch.long), page_size,
                             [7, 3], object(), False, 0) is None
    # Malformed inputs also fall back instead of raising.
    _patch_idx_cache_envs(monkeypatch)
    assert _decode_idx_state(blocks, torch.tensor([7, 3], dtype=torch.int64), page_size,
                             [7], object(), False, 0) is None


def test_mla_decode_index_cache_disabled_by_default_across_concept_steps(monkeypatch):
    from lmdeploy.pytorch import envs as _envs
    from lmdeploy.pytorch.backends.default import mla_projection as default_mla

    # Regression for the Predictor/concept clock: active requests can change
    # between decode steps while their per-row concept histories still grow by
    # exactly one. Cross-step index reuse must be off by default, so step 2
    # reads request B's page table instead of stale request A indices.
    assert _envs.ncp_idx_cache_disable is True

    g = torch.Generator().manual_seed(17)
    heads, qk_dim, pos_dim, v_dim, rank, hidden, q_lora = 2, 4, 4, 4, 8, 16, 8
    w = _mla_weights(g, heads, qk_dim, pos_dim, v_dim, rank, hidden, q_lora)
    op = DefaultMLAProjectionImpl()
    page_size, npages = 4, 8
    pages0 = (torch.randn(npages, page_size, 1, rank + pos_dim, generator=g) * 0.1).bfloat16()
    scales0 = torch.rand(npages, page_size, heads, generator=g)
    key_weight = w.kv_up.view(heads, qk_dim + v_dim, rank)[:, :qk_dim].contiguous()
    inv_freq = torch.rand(pos_dim // 2, generator=g)
    factor = 1.346

    def hrand(seed, *shape):
        return (torch.randn(*shape, generator=torch.Generator().manual_seed(seed)) * 0.1).bfloat16()

    q_a, k_a = hrand(101, 1, hidden), hrand(102, 1, hidden)
    q_b, k_b = hrand(201, 1, hidden), hrand(202, 1, hidden)
    blocks_a = torch.tensor([[0, 1]], dtype=torch.int32)
    blocks_b = torch.tensor([[2, 3]], dtype=torch.int32)

    def run_two_steps(cache_disabled):
        default_mla._IDX_STATE_REGISTRY.clear()
        monkeypatch.setattr(_envs, 'ncp_idx_cache_disable', cache_disabled, raising=False)
        pages, scales = pages0.clone(), scales0.clone()
        meta_a = SimpleNamespace(block_offsets=blocks_a, kv_seqlens=torch.tensor([2], dtype=torch.int32))
        op.forward_compact(q_a, k_a, torch.tensor([1]), inv_freq, factor, w, key_weight,
                           pages, scales, meta_a, (1,), (1,))
        meta_b = SimpleNamespace(block_offsets=blocks_b, kv_seqlens=torch.tensor([3], dtype=torch.int32))
        return op.forward_compact(q_b, k_b, torch.tensor([2]), inv_freq, factor, w, key_weight,
                                  pages, scales, meta_b, (2,), (1,))

    # Default configuration (cache disabled) and explicit disabled reference
    # must read B's page-table slots in step 2.
    default_out = run_two_steps(_envs.ncp_idx_cache_disable)
    reference_out = run_two_steps(True)
    torch.testing.assert_close(default_out, reference_out, rtol=0, atol=0)
    monkeypatch.setattr(_envs, 'ncp_idx_cache_disable', True, raising=False)
    default_mla._IDX_STATE_REGISTRY.clear()


def test_mla_graph_padded_decode_masks_cache_writes(monkeypatch):
    from lmdeploy.pytorch.backends.default import mla_projection as default_mla

    g = torch.Generator().manual_seed(23)
    heads, qk_dim, pos_dim, v_dim, rank, hidden, q_lora = 2, 4, 4, 8, 8, 16, 8
    w = _mla_weights(g, heads, qk_dim, pos_dim, v_dim, rank, hidden, q_lora)
    op = DefaultMLAProjectionImpl()
    page_size, npages = 4, 8
    pages = (torch.randn(npages, page_size, 1, rank + pos_dim, generator=g) * 0.1).bfloat16()
    scales = torch.rand(npages, page_size, heads, generator=g)
    sentinel_rec = torch.full((rank + pos_dim,), 3.0, dtype=torch.bfloat16)
    sentinel_sc = torch.full((heads,), 7.0)
    pages[0, 0, 0] = sentinel_rec
    scales[0, 0] = sentinel_sc
    table = torch.tensor([[0, 1], [2, 3], [4, 5], [0, 0]], dtype=torch.int32)  # last row padding
    meta = SimpleNamespace(
        is_decoding=True, block_offsets=table,
        q_seqlens=torch.ones(4, dtype=torch.int32),
        kv_seqlens=torch.tensor([3, 2, 1, 0], dtype=torch.int32),
        q_start_loc=torch.arange(4, dtype=torch.int32),
        cu_seqlens_q=torch.arange(5, dtype=torch.int32), max_q_seqlen=1)
    query = (torch.randn(4, hidden, generator=g) * 0.1).bfloat16()
    key = (torch.randn(4, hidden, generator=g) * 0.1).bfloat16()
    positions = torch.tensor([2, 1, 0, 0])
    inv_freq = torch.rand(pos_dim // 2, generator=g)
    key_weight = w.kv_up.view(heads, qk_dim + v_dim, rank)[:, :qk_dim].contiguous()
    monkeypatch.setattr(default_mla, 'stream_capturing', lambda query: True)
    out = op.forward_compact(query, key, positions, inv_freq, 1.346, w, key_weight,
                             pages, scales, meta, (2, 1, 0), (1, 1, 1))
    assert out.shape == (4, heads, v_dim)
    assert torch.isfinite(out.float()).all() and torch.equal(out[3], torch.zeros_like(out[3]))
    # The padding row (kv_len == 0) must not overwrite block 0 slot 0.
    assert torch.equal(pages[0, 0, 0], sentinel_rec)
    assert torch.equal(scales[0, 0], sentinel_sc)
    assert not torch.equal(pages[0, 2, 0], sentinel_rec)


def test_mudd_float_cache_identity_and_inference_mode(monkeypatch):
    from lmdeploy.pytorch.backends.default.mudd import _cached_float

    with torch.inference_mode():
        source = torch.randn(3, 4)
        cache, src = _cached_float(source, None, None)
        cache2, src2 = _cached_float(source, cache, src)
        assert cache2 is cache and src2 is source
    first = torch.zeros(2, 3)
    cache, src = _cached_float(first, None, None)
    second = torch.ones(2, 3)
    refreshed, new_src = _cached_float(second, cache, src)
    assert refreshed is not cache and new_src is second
    torch.testing.assert_close(refreshed, second.float())

    impl = DefaultSelfMuddImpl(SelfMuddBuildSpec(2, 4, 1e-6))
    w1, w2 = torch.randn(8, 4), torch.randn(8, 8)
    impl.prepare_weights(w1, w2)
    pointer = impl._router_w1_f32.data_ptr()
    impl.prepare_weights(w1 * 2, w2 * 2)
    assert impl._router_w1_f32.data_ptr() == pointer
    torch.testing.assert_close(impl._router_w1_f32, (w1 * 2).float())


def test_mudd_route_weight_reload_refreshes_in_place_under_inference_mode():
    from lmdeploy.pytorch.backends.mudd import SelfMuddWeights

    impl = DefaultSelfMuddImpl(SelfMuddBuildSpec(2, 4, 1e-6))
    w1, w2 = torch.randn(8, 4), torch.randn(8, 8)
    router_norm = torch.zeros(4)
    source_norm = torch.zeros(4)
    post_norm = torch.zeros(4, 4)
    static = torch.zeros(4, 2)
    weights = SelfMuddWeights(router_norm, source_norm, w1, w2, static, post_norm,
                              router_norm + 1.0, source_norm + 1.0, post_norm + 1.0)
    with torch.inference_mode():
        impl.prepare_route_weights(weights)
        ptr = impl._router_gain_f32.data_ptr()
        router_norm.data.copy_(torch.ones(4))
    weights = SelfMuddWeights(router_norm, source_norm, w1, w2, static, post_norm,
                              router_norm + 1.0, source_norm + 1.0, post_norm + 1.0)
    with torch.inference_mode():
        impl.prepare_route_weights(weights)
        assert impl._router_gain_f32.data_ptr() == ptr
        torch.testing.assert_close(impl._router_gain_f32, torch.full((4, ), 2.0))


def test_ascend_decode_save_mask_and_copy():
    from lmdeploy.pytorch.backends.ascend.cache import AscendCacheBackend

    history = torch.tensor([62, 62, 62, 62, 64, 60, 0])
    lengths = torch.tensor([4, 4, 4, 4, 4, 3, 64])
    tokens = torch.tensor([[1, -1, -1, -1], [1, 2, -1, -1], [1, 2, 3, 4],
                           [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], [1, -1, -1, -1]])
    stops = torch.tensor([-1, -1, 0, 1, -1, -1, -1])
    rows = torch.arange(7)
    plan = torch.stack((rows, torch.full_like(rows, 64), rows, rows + 7))
    mask = AscendCacheBackend.get_decode_save_mask(
        plan, history, lengths, tokens, stops, is_decoding=True, lookahead=1)
    assert mask.tolist() == [False, True, False, True, False, False, False]
    mask_prefill = AscendCacheBackend.get_decode_save_mask(
        plan, history, lengths, tokens, stops, is_decoding=False, lookahead=1)
    assert mask_prefill.tolist() == [False] * 6 + [True]
    cache = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    src_dst_plan = torch.tensor([[0, 0, 1], [64, 64, 64], [1, 1, 2], [3, 4, 5]])
    cache_before = cache.clone()
    AscendCacheBackend.copy_decode_slots(((cache, 0),), src_dst_plan,
                                          torch.tensor([True, True, False]))
    assert torch.equal(cache[3], cache_before[1])
    assert torch.equal(cache[4], cache_before[1])
    assert torch.equal(cache[5], cache_before[5])


def test_fill_ncp_decode_clock_torch_fallback():
    from lmdeploy.pytorch.kernels.cuda.step_metadata.fill_ncp_decode_inputs import _fill_ncp_decode_clock_torch

    clock = SimpleNamespace(
        positions=torch.zeros(4, dtype=torch.long),
        attention=SimpleNamespace(block_offsets=torch.full((4, 3), 99, dtype=torch.int32),
                                  kv_seqlens=torch.full((4,), -1, dtype=torch.int32)))
    source_pages = torch.arange(6, dtype=torch.int32).reshape(2, 3)
    records = torch.tensor([[0, 7, 3, 5], [1, 4, 2, 0]], dtype=torch.long)
    slots = torch.full((4,), -1, dtype=torch.long)
    routing = torch.full((4, 4), 99, dtype=torch.long)
    row_index = torch.full((4,), 99, dtype=torch.long)
    _fill_ncp_decode_clock_torch(records, source_pages, clock, slots, routing, row_index, concept=True)
    assert clock.attention.block_offsets.tolist() == [[0, 1, 2], [3, 4, 5], [0, 0, 0], [0, 0, 0]]
    assert clock.positions.tolist() == [7, 4, 0, 0]
    assert clock.attention.kv_seqlens.tolist() == [8, 5, 0, 0]
    assert slots.tolist() == [3, 2, 0, 0]
    assert routing.tolist() == [[-1, -2, -3, 5], [-1, -2, -3, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    assert row_index.tolist() == [0, 1, 0, 0]
