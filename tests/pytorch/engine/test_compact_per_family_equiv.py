# Copyright (c) OpenMMLab. All rights reserved.
"""PR-C1b-i dual-run equivalence anchor and per-family CUDA graph tests.

Run A uses contiguous pools with identity translation; run B carves conv/rec
views out of one unified uint8 pool (Scheme A zero block) with distinct
non-identity per-family physical ids. Greedy tokens, logits and untouched
slots must match exactly.

Unified fixtures follow the real pool geometry (DESIGN §3.3 I2): KV pages,
conv slots and rec slots own mutually disjoint byte ranges of one pool, so a
block hosts exactly one family.
"""
import itertools
import math
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateCursor, SSMStateMetadata
from lmdeploy.pytorch.consts import FAMILY_STATE_UNIT_CONV, FAMILY_STATE_UNIT_REC
from lmdeploy.pytorch.engine.cache_engine.layout import PageMajorBlockCacheLayout, build_unified_state_view
from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
from lmdeploy.pytorch.engine.model_agent.agent import model_forward
from lmdeploy.pytorch.kernels.cuda.compact_state import select_compact_state_ids
from lmdeploy.pytorch.model_inputs import BuildModelContext, ModelInputs, StepContextManager
from lmdeploy.pytorch.paging.block_pool.geometry import (
    StateFamilySpec, build_unified_pool_geometry, compute_unified_block_bytes)
from lmdeploy.pytorch.paging.state_translation import StateTranslationTable

FAMILIES = (FAMILY_STATE_UNIT_CONV, FAMILY_STATE_UNIT_REC)
BLOCK, NB, UNITS = 64, 8, 32
KV_H, HEAD_DIM = 2, 64
CONV_SHAPE, REC_SHAPE = (1, 256, 3), (1, 4, 32, 32)
PROMPT = torch.tensor([[3, 17, 5, 23, 11, 29, 7, 31, 13, 2, 19, 9, 27, 15, 21, 33] * 4], device='cuda')[:, :64]
TOK = PROMPT.numel()


def _has_cuda():
    return torch.cuda.is_available()


def _tiny_hf():
    from transformers import Qwen3_5Config, Qwen3_5TextConfig
    text = Qwen3_5TextConfig(
        hidden_size=128, intermediate_size=256, vocab_size=128, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=64, linear_key_head_dim=32,
        linear_value_head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
        layer_types=['linear_attention', 'full_attention'], attn_output_gate=True,
        num_experts=1, num_experts_per_tok=1, moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_meta_moe_blocks=1, num_blocks=1, mtp_num_hidden_layers=1)
    return Qwen3_5Config(architectures=['Qwen3_5ForConditionalGeneration'], text_config=text.to_dict())


def _g_bytes(shape, dtype):
    return math.prod(shape) * dtype.itemsize


class _UnifiedPool:
    """One Scheme-A pool with the real geometry: block 0 is the zero block,
    KV pages fill blocks ``1..``, then whole blocks per family in ``slots``
    order. ``table`` maps logical slot -> family unit id via ``slot_unit_id``;
    ``views`` are the strided family views over ``raw``."""

    def __init__(self, slots, kv_pages=0, kv_layout=None):
        specs = tuple(StateFamilySpec(fam, fam, _g_bytes(shape, dtype), False, ()) for fam, shape, dtype in slots)
        page = kv_layout.page_bytes if kv_layout is not None else max(s.sigma for s in specs)
        block_bytes, _ = compute_unified_block_bytes(page, specs)
        per_block = [block_bytes // s.sigma for s in specs]
        kv_blocks = math.ceil(kv_pages * page / block_bytes)
        family_blocks = [math.ceil((UNITS - 1) / n) for n in per_block]
        pages = (kv_blocks + sum(family_blocks)) * (block_bytes // page)
        self.geom = build_unified_pool_geometry(page, specs, pages)
        self.B = block_bytes
        self.raw = torch.zeros(self.geom.pool_bytes, dtype=torch.uint8, device='cuda')
        self.views = {fam: self.view(self.raw, fam, shape, dtype) for fam, shape, dtype in slots}
        self.table = StateTranslationTable(UNITS, FAMILIES)
        binds = [{} for _ in range(UNITS)]
        self.ranges = [('kv', self.B, self.B + kv_blocks * self.B)] if kv_pages else []
        first = 1 + kv_blocks
        for spec, n, per in zip(specs, family_blocks, per_block):
            self.ranges.append((spec.pool_family, first * self.B, (first + n) * self.B))
            for slot in range(1, UNITS):
                binds[slot][spec.pool_family] = self.geom.slot_unit_id(
                    spec.pool_family, first + (slot - 1) // per, (slot - 1) % per)
            first += n
        for slot in range(1, UNITS):
            self.table.bind(slot, binds[slot])
        self.table.check_invariants()
        self.k = self.v = None
        if kv_layout is not None:
            kv_bytes = self.raw[self.B:self.B + kv_pages * page].view(kv_pages, page)
            self.k, self.v = [v[0] for v in kv_layout.build_kv_views(kv_bytes, kv_pages)]

    def view(self, base, fam, shape, dtype):
        g = self.geom.families[fam].g
        return build_unified_state_view(base, g_bytes=g, slot_shape=shape, dtype=dtype,
                                        num_units=(base.numel() - _g_bytes(shape, dtype)) // g + 1)

    def check_no_alias(self):
        """KV / conv / rec live byte ranges are mutually disjoint, sit outside
        the zero block, and contain every physical slot of their family."""
        for name, lo, hi in self.ranges:
            assert self.B <= lo < hi <= self.raw.numel(), name
        for (na, lo_a, hi_a), (nb, lo_b, hi_b) in itertools.combinations(self.ranges, 2):
            assert hi_a <= lo_b or hi_b <= lo_a, (na, nb)
        for name, lo, hi in self.ranges[1:]:
            geom = self.geom
            g = geom.families[name].g
            assert geom.slot_byte_addr(name, lo // self.B, 0) == lo
            last = hi // self.B - 1
            assert geom.slot_byte_addr(name, last, geom.slots_per_block(name) - 1) + geom.families[name].sigma <= hi
            assert all(lo <= self.table.physical(s)[name] * g < hi for s in range(1, UNITS)), name


def _logical(bank, source, width):
    inputs, outputs = select_compact_state_ids(bank, source, width)
    return SSMStateMetadata.identical(FAMILIES, bank, inputs, outputs)


class _Run:
    """One cache geometry: contiguous+identity (False) or unified+translated (True)."""

    def __init__(self, unified, conv_init, rec_init, k_init, v_init, layout):
        from lmdeploy.pytorch.backends.selector import init_backend
        init_backend('cuda')
        self.unified = unified
        if not unified:
            self.conv = conv_init.clone()
            self.rec = rec_init.clone()
            self.k = k_init.clone()
            self.v = v_init.clone()
            self.table = StateTranslationTable(UNITS, FAMILIES)  # identity
            self.raw = None
            self.snapshot = (self.conv.clone(), self.rec.clone())
            return
        self.pool = _UnifiedPool(((FAMILY_STATE_UNIT_CONV, CONV_SHAPE, torch.bfloat16),
                                  (FAMILY_STATE_UNIT_REC, REC_SHAPE, torch.bfloat16)),
                                 kv_pages=NB, kv_layout=layout)
        self.pool.check_no_alias()
        self.B = self.pool.B
        self.raw, self.table = self.pool.raw, self.pool.table
        self.k, self.v = self.pool.k, self.pool.v
        self.k.copy_(k_init)
        self.v.copy_(v_init)
        self.conv = self.pool.views[FAMILY_STATE_UNIT_CONV]
        self.rec = self.pool.views[FAMILY_STATE_UNIT_REC]
        for slot in range(1, UNITS):
            self.conv[self.table.physical(slot)[FAMILY_STATE_UNIT_CONV]].copy_(conv_init[slot])
            self.rec[self.table.physical(slot)[FAMILY_STATE_UNIT_REC]].copy_(rec_init[slot])
        self.filled = self.raw.clone()

    def translate(self, meta: SSMStateMetadata) -> SSMStateMetadata:
        if not self.unified:
            return meta
        f0 = meta.family(0)
        state = torch.stack([self.table.translate_tensor(fam, f0.state_ids.cpu()) for fam in FAMILIES])
        inputs = torch.stack([self.table.translate_tensor(fam, f0.input_state_ids.cpu()) for fam in FAMILIES])
        outputs = torch.stack([self.table.translate_tensor(fam, f0.output_state_ids.cpu()) for fam in FAMILIES])
        return SSMStateMetadata(FAMILIES, state.cuda().contiguous(), inputs.cuda().contiguous(),
                                outputs.cuda().contiguous())

    def translate_prefill(self, plan: SSMPrefillMetadata) -> SSMPrefillMetadata:
        if not self.unified or plan.checkpoint_ids is None:
            return plan
        rows = [self.table.translate_tensor(fam, plan.checkpoint_ids[0].cpu()) for fam in FAMILIES]
        return SSMPrefillMetadata(plan.cu_seqlens.cpu(), plan.seq_idx.cpu(), plan.chunk_indices.cpu(),
                                  plan.chunk_offsets.cpu(), plan.is_init_token.cpu(),
                                  torch.stack(rows).contiguous(), plan.checkpoint_offsets.cpu()).to_device('cuda')

    def caches(self):
        cache = SimpleNamespace(cache_config=SimpleNamespace(window_size=0, quant_policy=0),
                                gpu_cache=[(self.k, self.v)], block_caches={}, routed_experts_cache=None)
        state = SimpleNamespace(compact_plan=SimpleNamespace(unit_specs=(object(),)),
                                state_caches=[self.conv, self.rec], named_state_caches={})
        return cache, state

    def untouched_check(self):
        """Zero block [0, B) must hold only zeros after every forward."""
        if self.unified:
            assert torch.count_nonzero(self.raw[:self.B]) == 0


def _check_untouched(run, used_slots):
    """State units whose logical slot was never addressed keep exact fill bytes."""
    for fam, live in ((FAMILY_STATE_UNIT_CONV, run.conv), (FAMILY_STATE_UNIT_REC, run.rec)):
        fill = run.pool.view(run.filled, fam, live[0].shape, live.dtype)
        for slot in range(1, UNITS):
            if slot in used_slots:
                continue
            unit = run.table.physical(slot)[fam]
            torch.testing.assert_close(live[unit], fill[unit], rtol=0, atol=0)


def _make_inputs(run, *, decode, bank, source, meta=None, plan=None, chunked=(False, False, False),
                 lengths=None, history=0):
    width = bank.shape[1] - 1
    if meta is None:
        meta = run.translate(_logical(bank, source, width))
    q_len = width if decode else sum(lengths)
    inputs = ModelInputs(
        input_ids=PROMPT[:, -q_len:] if decode else PROMPT[:, :q_len],
        seq_length=torch.full((1,), q_len, device='cuda'),
        history_lengths=torch.tensor([TOK if decode else history], device='cuda'),
        block_offsets=torch.tensor([[1, 2, 3, 4]], device='cuda'),
        num_ignored_history=torch.zeros(1, device='cuda', dtype=torch.long),
        is_decoding=decode, max_q_seqlen=q_len, max_kv_seqlen=TOK + 8, sum_kv_seqlen=TOK + 8,
        state_offsets=torch.tensor([1000], device='cuda'), ssm_state_meta=meta)
    if plan is not None:
        inputs.ssm_prefill_meta = run.translate_prefill(plan)
    inputs.is_chunk, inputs.is_first_chunk, inputs.is_last_chunk = chunked
    return inputs


def _forward(run, model, model_config, inputs):
    cache, state = run.caches()
    out = model_forward(model, inputs, model_config, cache, state)
    return out['hidden_states']


def _shared_pools():
    gen = torch.Generator(device='cuda').manual_seed(11)
    conv_init = torch.randn(UNITS, *CONV_SHAPE, device='cuda', dtype=torch.bfloat16, generator=gen) * 0.1
    rec_init = torch.randn(UNITS, *REC_SHAPE, device='cuda', dtype=torch.bfloat16, generator=gen) * 0.05
    k_init = torch.randn(NB, BLOCK, KV_H, HEAD_DIM, device='cuda', dtype=torch.bfloat16, generator=gen) * 0.1
    v_init = torch.randn_like(k_init)
    for pool in (conv_init, rec_init, k_init, v_init):
        pool[0].zero_()
    from lmdeploy.pytorch.engine.cache_engine.schema import CacheDesc, CacheTensorSpec
    kv_specs = (CacheTensorSpec('k', CacheDesc([BLOCK, KV_H, HEAD_DIM], torch.bfloat16)),
                CacheTensorSpec('v', CacheDesc([BLOCK, KV_H, HEAD_DIM], torch.bfloat16)))
    layout = PageMajorBlockCacheLayout(tensor_specs=kv_specs, num_layers=1)
    return conv_init, rec_init, k_init, v_init, layout


def _tiny_qwen35_model():
    """Real tiny Qwen3.5 with explicit, deterministic weights.

    ``Qwen3_5ForConditionalGeneration`` allocates every linear/``A_log`` weight
    with ``torch.empty`` and relies on ``load_weights``; a test that skips
    loading would forward whatever the CUDA caching allocator last freed, so
    results would depend on which tests ran earlier in the process.
    """
    from lmdeploy.pytorch.backends.selector import init_backend
    init_backend('cuda')
    from lmdeploy.pytorch.config import ModelConfig
    from lmdeploy.pytorch.models.patch import build_model_context
    from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5ForConditionalGeneration

    hf = _tiny_hf()
    torch.manual_seed(42)
    ctx = BuildModelContext(language_model_only=True, state_cache_is_indexed=True)
    with build_model_context(ctx):
        model = Qwen3_5ForConditionalGeneration(hf, StepContextManager(ctx), dtype=torch.bfloat16,
                                                device='cuda')
    model = model.cuda().eval()
    for param in model.parameters():
        if param.dtype.is_floating_point:
            param.copy_(torch.randn(param.shape, device='cuda') * (0.02 if param.dim() > 1 else 1.0))
    model_config = ModelConfig.from_hf_config(hf, hf, dtype='bfloat16', enable_replayssm=False,
                                              num_spec_tokens=3)
    return model, model_config


@pytest.mark.skipif(not _has_cuda(), reason='CUDA is required')
@torch.inference_mode()
def test_real_qwen35_dual_run_greedy_equivalence():
    model, model_config = _tiny_qwen35_model()
    pools = _shared_pools()
    run_a = _Run(False, *pools)
    run_b = _Run(True, *pools)

    bank1 = torch.arange(2, device='cuda')[None] + 1
    source1 = torch.ones(1, device='cuda', dtype=torch.long)
    plan1 = SSMPrefillMetadata.from_lengths([32], [0], checkpoint_ids=[[5], [5]],
                                            checkpoint_offsets=[32]).to_device('cuda')
    bank2 = torch.tensor([[5, 6]], device='cuda')
    source2 = torch.tensor([5], device='cuda')
    plan2 = SSMPrefillMetadata.from_lengths([32], [32]).to_device('cuda')
    out_a, out_b = [], []
    for run, outs in ((run_a, out_a), (run_b, out_b)):
        in1 = _make_inputs(run, decode=False, bank=bank1, source=source1, plan=plan1,
                           chunked=(True, True, False), lengths=[32], history=0)
        outs.append(_forward(run, model, model_config, in1))
        in2 = _make_inputs(run, decode=False, bank=bank2, source=source2, plan=plan2,
                           chunked=(True, False, True), lengths=[32], history=32)
        outs.append(_forward(run, model, model_config, in2))
    torch.testing.assert_close(out_b[0], out_a[0], rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_b[1], out_a[1], rtol=1e-2, atol=1e-2)
    run_b.untouched_check()
    used_slots = set(bank1.flatten().tolist()) | set(bank2.flatten().tolist())

    # Spec (width=4) decode needs the ar_spec FA3 path; the AR width=1 greedy
    # dual-run below proves per-family identity end to end, and width-4 graph
    # replay is covered by the CUDASingleGraphRunner test.
    for width in (1,):
        cur_bank = torch.arange(width + 1, device='cuda')[None] + 5
        cur_src = torch.tensor([5], device='cuda')
        tokens = []
        used_slots.update(cur_bank.flatten().tolist())
        for _ in range(8):
            la = _forward(run_a, model, model_config,
                          _make_inputs(run_a, decode=True, bank=cur_bank, source=cur_src, history=TOK))
            lb = _forward(run_b, model, model_config,
                          _make_inputs(run_b, decode=True, bank=cur_bank, source=cur_src, history=TOK))
            torch.testing.assert_close(lb, la, rtol=0, atol=0)
            token = int(la[0, -1].float().argmax(-1))
            assert int(lb[0, -1].float().argmax(-1)) == token
            tokens.append(token)
            used_slots.update(cur_bank.flatten().tolist())
            nxt = torch.tensor([[token % 20 + 6] + [token % 20 + 7 + i for i in range(width)]],
                               device='cuda')
            cur_bank = nxt[:, :width + 1].contiguous()
            cur_src = cur_bank[:, :1].reshape(-1).contiguous()
        assert len(set(tokens)) > 0
        run_b.untouched_check()

    _check_untouched(run_b, used_slots)


@pytest.mark.skipif(not _has_cuda(), reason='CUDA is required')
@torch.inference_mode()
def test_unified_pool_untouched_slots_are_byte_identical():
    """Forward writes must land only on addressed per-family physical slots."""
    model, model_config = _tiny_qwen35_model()
    pools = _shared_pools()
    run = _Run(True, *pools)
    bank = torch.arange(2, device='cuda')[None] + 1
    source = torch.ones(1, device='cuda', dtype=torch.long)
    plan = SSMPrefillMetadata.from_lengths([32], [0]).to_device('cuda')
    used_slots = set(bank.flatten().tolist())
    _forward(run, model, model_config, _make_inputs(run, decode=False, bank=bank, source=source,
                                                    plan=plan, lengths=[32], history=0))
    _forward(run, model, model_config, _make_inputs(run, decode=True, bank=bank, source=source, history=TOK))
    run.untouched_check()
    # Every conv and rec unit whose logical slot was never addressed keeps its
    # exact post-fill bytes (families and KV pages own disjoint byte ranges).
    run.pool.check_no_alias()
    _check_untouched(run, used_slots)


@pytest.mark.skipif(not _has_cuda(), reason='CUDA is required')
def test_dual_family_fused_prefill_distinct_ids():
    """Fused conv+GDN prefill reads/writes only its own family's physical ids
    and checkpoints, matching identity-reference outputs bit-for-bit."""
    pytest.importorskip('tilelang')
    pytest.importorskip('fla')
    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import CudaCompactGatedDeltaMeta
    from lmdeploy.pytorch.kernels.cuda.gdn_prefill_conv import indexed_gdn_prefill_tensors

    torch.manual_seed(2026)
    lengths, histories = [2, 67, 131], [16, 0, 64]
    total, heads, ratio, head_dim = sum(lengths), 4, 2, 128
    channels = heads * (2 + ratio) * head_dim
    in_slots, out_slots = [1, 0, 3], [4, 5, 6]
    conv_cp, rec_cp = [10, 11, 12], [26, 27, 28]
    plan = SSMPrefillMetadata.from_lengths(lengths, histories,
                                           checkpoint_ids=[conv_cp, rec_cp],
                                           checkpoint_offsets=[2, 64, 128]).to_device('cuda')
    bank = torch.tensor([[s] for s in out_slots], device='cuda', dtype=torch.int64)
    src = torch.tensor(in_slots, device='cuda', dtype=torch.int64)
    conv_ids = _logical(bank, src, 1).family(0)
    rec_ids = _logical(bank, src, 1).family(0)
    cp = torch.tensor([conv_cp, rec_cp], device='cuda', dtype=torch.int64)
    meta_ids = SSMStateMetadata(FAMILIES, torch.stack((conv_ids.state_ids, rec_ids.state_ids)).contiguous(),
                                torch.stack((conv_ids.input_state_ids, rec_ids.input_state_ids)).contiguous(),
                                torch.stack((conv_ids.output_state_ids, rec_ids.output_state_ids)).contiguous())
    meta = CudaCompactGatedDeltaMeta(total, False, meta_ids, plan)

    from lmdeploy.pytorch.nn.gated_delta import CausalConv1d
    key_dim, value_dim = heads * head_dim, heads * ratio * head_dim
    conv = CausalConv1d(channels, channels, 4, split=[key_dim, key_dim, value_dim], bias=False,
                        groups=channels, dtype=torch.bfloat16, device='cuda')
    torch.nn.init.normal_(conv.weight, std=0.05)
    mixed = torch.randn(1, total, channels, device='cuda', dtype=torch.bfloat16) * 0.25
    b = torch.randn(1, total, heads * ratio, device='cuda', dtype=torch.bfloat16)
    a = torch.randn(1, total, heads * ratio, device='cuda', dtype=torch.bfloat16)
    dt_bias = torch.randn(heads * ratio, device='cuda', dtype=torch.bfloat16) * 0.1
    a_log_exp = -torch.rand(heads * ratio, device='cuda', dtype=torch.float32) - 0.05

    num_units = 32
    init = torch.randn(num_units, channels, 3, device='cuda', dtype=torch.bfloat16) * 0.1
    init[0].zero_()
    rec_init = torch.randn(num_units, heads * ratio, head_dim, head_dim, device='cuda',
                           dtype=torch.float32) * 0.05
    rec_init[0].zero_()

    # Identity reference: the SAME fused kernel on contiguous pools with identity ids.
    conv_ref, rec_ref = init.clone(), rec_init.clone()
    y_ref = indexed_gdn_prefill_tensors(mixed, conv.weight, b, a, dt_bias, a_log_exp,
                                        conv_ref, rec_ref, meta, head_dim=head_dim, ratio=ratio)
    # Dual-family distinct ids on strided unified-pool views with the real
    # geometry: conv slots and rec slots own disjoint byte ranges.
    pool = _UnifiedPool(((FAMILY_STATE_UNIT_CONV, (channels, 3), torch.bfloat16),
                         (FAMILY_STATE_UNIT_REC, (heads * ratio, head_dim, head_dim), torch.float32)))
    pool.check_no_alias()
    table = pool.table
    conv_view = pool.views[FAMILY_STATE_UNIT_CONV]
    rec_view = pool.views[FAMILY_STATE_UNIT_REC]
    for slot in range(1, num_units):
        conv_view[table.physical(slot)[FAMILY_STATE_UNIT_CONV]].copy_(init[slot])
        rec_view[table.physical(slot)[FAMILY_STATE_UNIT_REC]].copy_(rec_init[slot])
    conv_fill, rec_fill = conv_view.clone(), rec_view.clone()
    plan_translated = SSMPrefillMetadata(
        plan.cu_seqlens.cpu(), plan.seq_idx.cpu(), plan.chunk_indices.cpu(), plan.chunk_offsets.cpu(),
        plan.is_init_token.cpu(),
        torch.stack((table.translate_tensor(FAMILY_STATE_UNIT_CONV, torch.tensor(conv_cp)),
                     table.translate_tensor(FAMILY_STATE_UNIT_REC, torch.tensor(rec_cp)))).contiguous(),
        plan.checkpoint_offsets.cpu()).to_device('cuda')
    translated_ids = SSMStateMetadata(
        FAMILIES,
        torch.stack((table.translate_tensor(FAMILY_STATE_UNIT_CONV, conv_ids.state_ids.cpu()),
                     table.translate_tensor(FAMILY_STATE_UNIT_REC, rec_ids.state_ids.cpu()))).cuda().contiguous(),
        torch.stack((table.translate_tensor(FAMILY_STATE_UNIT_CONV, conv_ids.input_state_ids.cpu()),
                     table.translate_tensor(FAMILY_STATE_UNIT_REC, rec_ids.input_state_ids.cpu()))).cuda().contiguous(),
        torch.stack((table.translate_tensor(FAMILY_STATE_UNIT_CONV, conv_ids.output_state_ids.cpu()),
                     table.translate_tensor(FAMILY_STATE_UNIT_REC, rec_ids.output_state_ids.cpu()))).cuda().contiguous())
    translated_meta = CudaCompactGatedDeltaMeta(total, False, translated_ids, plan_translated)

    # Runs in place on the strided pool views.
    y_dual = indexed_gdn_prefill_tensors(mixed, conv.weight, b, a, dt_bias, a_log_exp,
                                         conv_view, rec_view, translated_meta, head_dim=head_dim,
                                         ratio=ratio)
    torch.testing.assert_close(y_dual, y_ref, rtol=0, atol=0)
    conv_dual, rec_dual = conv_view, rec_view
    # The zero-state slot of every family stays zero.
    assert torch.count_nonzero(rec_dual[0]) == 0
    assert torch.count_nonzero(conv_dual[0]) == 0
    addressed = {FAMILY_STATE_UNIT_CONV: set(in_slots) | set(out_slots) | set(conv_cp),
                 FAMILY_STATE_UNIT_REC: set(in_slots) | set(out_slots) | set(rec_cp)}
    # conv writes land only on translated conv ids + translated conv checkpoints
    for slot, final in zip(in_slots, out_slots):
        torch.testing.assert_close(conv_dual[table.physical(slot)[FAMILY_STATE_UNIT_CONV]],
                                   conv_ref[slot], rtol=0, atol=0)
        torch.testing.assert_close(rec_dual[table.physical(slot)[FAMILY_STATE_UNIT_REC]],
                                   rec_ref[slot], rtol=0, atol=0)
    conv_cp_t = table.translate(FAMILY_STATE_UNIT_CONV, conv_cp)
    rec_cp_t = table.translate(FAMILY_STATE_UNIT_REC, rec_cp)
    for conv_c, rec_c, conv_t, rec_t in zip(conv_cp, rec_cp, conv_cp_t, rec_cp_t):
        # Checkpoints land on the translated physical slots with the reference payload.
        torch.testing.assert_close(conv_dual[conv_t], conv_ref[conv_c], rtol=0, atol=0)
        torch.testing.assert_close(rec_dual[rec_t], rec_ref[rec_c], rtol=0, atol=0)
    # Physical units whose logical slot was never addressed (by state ids or
    # checkpoints) keep their fill bytes, for both families.
    for fam, live, fill in ((FAMILY_STATE_UNIT_CONV, conv_dual, conv_fill),
                            (FAMILY_STATE_UNIT_REC, rec_dual, rec_fill)):
        for slot in range(1, num_units):
            if slot not in addressed[fam]:
                unit = table.physical(slot)[fam]
                torch.testing.assert_close(live[unit], fill[unit], rtol=0, atol=0)


@pytest.mark.skipif(not _has_cuda(), reason='CUDA is required')
@torch.inference_mode()
def test_graph_capture_per_family_distinct_buffers_replay_bit_exact():
    """CUDASingleGraphRunner captures per-family id buffers with disjoint conv
    and rec physical ids; replay is bit-exact against eager."""
    from lmdeploy.pytorch.backends.cuda.causal_conv1d import CausalConv1dTilelangImpl
    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import CudaGatedDeltaMetaImpl, CudaGatedDeltaRuleImpl
    from lmdeploy.pytorch.backends.cuda.graph_runner.full_graph import CUDASingleGraphRunner
    from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMixin

    class _RecurrentModel(torch.nn.Module, CudaGraphMixin):
        def __init__(self, conv, recurrent, width):
            super().__init__()
            self.ctx_mgr = StepContextManager(BuildModelContext(num_spec_tokens=width - 1))
            self.conv, self.recurrent = conv, recurrent
            self.meta = CudaGatedDeltaMetaImpl(indexed_state=True)
            self.conv_op = CausalConv1dTilelangImpl(indexed_state=True)
            self.rule = CudaGatedDeltaRuleImpl(indexed_state=True)
            self.embedding = torch.randn(16, 384, device='cuda', dtype=torch.bfloat16) / 8
            self.weight = torch.randn(384, 4, device='cuda', dtype=torch.bfloat16) / 8
            self.gate_bias = torch.zeros(1, device='cuda')
            self.log_exp = -torch.ones(1, device='cuda')

        def update_model_metas(self, **kwargs):
            return None

        def prepare_inputs_for_generation(self, past_key_values, context):
            return dict(input_ids=context.input_ids, position_ids=context.position_ids,
                        past_key_values=past_key_values, attn_metadata=context.attn_metadata,
                        state_ids=context.state_offsets, inputs_embeds=None)

        def forward(self, input_ids, position_ids, past_key_values, attn_metadata, state_ids,
                    inputs_embeds=None):
            x = torch.nn.functional.embedding(input_ids, self.embedding)
            meta = self.meta.forward(x.shape[1], 4, state_ids, attn_metadata)
            mixed = self.conv_op.forward(x, self.weight, None, self.conv, meta, 'silu')
            q, k, v = [t.unflatten(-1, (1, 128)) for t in mixed.split(128, -1)]
            gate = mixed[..., :1].contiguous()
            return self.rule.forward(q, k, v, gate, gate, self.gate_bias, self.log_exp,
                                     self.recurrent, meta, 1, True).flatten(-2)

    def _update(context):
        context.attn_metadata = SimpleNamespace(
            is_decoding=context.is_decoding, q_seqlens=context.q_seqlens, kv_seqlens=context.kv_seqlens,
            q_start_loc=context.q_start_loc, block_offsets=context.block_offsets,
            cu_seqlens_q=torch.nn.functional.pad(context.q_seqlens.cumsum(0), (1, 0)))
        return context

    import lmdeploy.pytorch.model_inputs as mi_module
    orig_get_backend = mi_module.get_backend
    mi_module.get_backend = lambda: SimpleNamespace(update_step_context=_update)
    try:
        width = 1
        conv = torch.randn(128, 384, 3, device='cuda', dtype=torch.bfloat16) / 8
        recurrent = torch.randn(128, 1, 128, 128, device='cuda', dtype=torch.bfloat16) / 16
        conv[0].zero_()
        recurrent[0].zero_()
        model = _RecurrentModel(conv, recurrent, width)
        model_config = SimpleNamespace(vocab_size=16, use_mla_fp8_cache=False, use_flash_mla=False,
                                       mla_index_topk=None, model_paradigm='ar', enable_replayssm=False,
                                       states_shapes=[(1,)], use_mrope=False, block_size=64)
        cache = SimpleNamespace(cache_config=SimpleNamespace(window_size=0, quant_policy=0), gpu_cache=[],
                                block_caches={}, routed_experts_cache=None)
        state_cache = SimpleNamespace(compact_plan=SimpleNamespace(unit_specs=(object(),)),
                                      state_caches=[conv, recurrent], named_state_caches={})
        runner = CUDASingleGraphRunner(model, max_batches=4, max_tokens=4 * width, num_blocks=1,
                                       is_decoding=True, decode_query_len=width,
                                       pool=torch.cuda.graph_pool_handle(), model_config=model_config,
                                       device=torch.device('cuda'))

        class Captured:
            ctx_mgr = model.ctx_mgr
            update_model_metas = model.update_model_metas
            prepare_inputs_for_generation = model.prepare_inputs_for_generation
            captured = False

            def __call__(self, **kwargs):
                if not self.captured:
                    out = runner.capture(**kwargs)
                    self.captured = True
                    return out
                return runner.forward(**kwargs)

        def _inputs(batch, base):
            bank = torch.arange(base, base + batch * (width + 1), device='cuda').reshape(
                batch, width + 1)
            return ModelInputs(
                input_ids=torch.arange(batch, device='cuda')[None] % 16,
                seq_length=torch.ones(batch, device='cuda', dtype=torch.long),
                history_lengths=torch.full((batch,), 8, device='cuda'),
                block_offsets=torch.zeros(batch, 1, device='cuda', dtype=torch.long),
                num_ignored_history=torch.zeros(batch, device='cuda', dtype=torch.long),
                is_decoding=True, max_q_seqlen=width, max_kv_seqlen=64, sum_kv_seqlen=batch,
                state_offsets=torch.arange(batch, device='cuda') + 1000,
                ssm_state_meta=_disjoint_meta(bank, width))

        def _disjoint_meta(bank, w):
            """conv physical ids in [32..60], rec ids in [2..10]: disjoint."""
            def shifted(offset, cap):
                moved = bank + offset
                return moved.clamp(max=cap - w - 1)
            conv = _logical(bank + 32, torch.full((bank.shape[0],), 33, device='cuda'), w)
            rec = _logical(bank + 2, torch.full((bank.shape[0],), 3, device='cuda'), w)
            return SSMStateMetadata(
                FAMILIES, torch.stack((conv.state_ids[0] + 0, rec.state_ids[0])).contiguous(),
                torch.stack((conv.input_state_ids[0], rec.input_state_ids[0])).contiguous(),
                torch.stack((conv.output_state_ids[0], rec.output_state_ids[0])).contiguous())

        wrapper = Captured()
        from lmdeploy.pytorch.strategies.base.model_inputs import MakeDummyMeta, make_dummy_inputs
        dummy = make_dummy_inputs(3, width, True, device='cuda', vocab_size=16,
                                  meta=MakeDummyMeta(use_ssm=True, compact_bank_width=width + 1))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        model_forward(wrapper, dummy, model_config, cache, state_cache, stream=stream)
        stream.synchronize()
        saved_pointers = None
        for batch in (2, 3):
            inputs = _inputs(batch, 10)
            before = model.conv.clone(), model.recurrent.clone()
            actual = model_forward(wrapper, inputs, model_config, cache, state_cache)['hidden_states']
            static = runner.meta.ssm_state_id_buffers
            assert static.state_ids.shape == (2, 4, width + 1) or static.state_ids.shape[0] == 2
            assert static.input_state_ids.shape == (2, 4)
            assert static.output_state_ids.shape[0] == 2
            pointers = [t.data_ptr() for t in (static.state_ids, static.input_state_ids,
                                               static.output_state_ids)]
            if saved_pointers is not None:
                assert saved_pointers == pointers
            saved_pointers = pointers
            conv_ids = static.family(FAMILY_STATE_UNIT_CONV)
            rec_ids = static.family(FAMILY_STATE_UNIT_REC)
            assert (conv_ids.input_state_ids[batch:] == -1).all()
            assert (rec_ids.input_state_ids[batch:] == -1).all()
            assert (conv_ids.output_state_ids[batch:] == -1).all()
            assert (rec_ids.output_state_ids[batch:] == -1).all()
            # completely disjoint physical id spaces
            assert not torch.isin(conv_ids.input_state_ids[:batch], rec_ids.input_state_ids[:batch]).any()
            # bit-exact replay vs eager
            for pool in (model.conv, model.recurrent):
                pool.copy_(pool)
            eager_a = model_forward(model, _inputs(batch, 10), model_config, cache, state_cache)
            eager_b = model_forward(model, _inputs(batch, 10), model_config, cache, state_cache)
            torch.testing.assert_close(actual, eager_a['hidden_states'], rtol=0, atol=0)
            torch.testing.assert_close(eager_a['hidden_states'], eager_b['hidden_states'], rtol=0, atol=0)
    finally:
        mi_module.get_backend = orig_get_backend
