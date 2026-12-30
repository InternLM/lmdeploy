# Copyright (c) OpenMMLab. All rights reserved.
"""Regression tests for P0/P1 fixes:

- P0: Single-launch whole-window FP8 KV MTP verification (BI ON & BI OFF) + CUDA Graph replay.
- P1: Clean paging-first cold import (no circular dependency with engine).
- P1: Mooncake BI arithmetic-phase remote key differentiation & compact decode-save guard.
- BIEvictSnapshotManager H200 GPU roundtrip bit-exactness.
"""
from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.messages import KVTransferConfig, PytorchEngineConfig
from lmdeploy.pytorch.bi_evict_types import BIEvictInOp, BIEvictOutOp, BIEvictStepOps
from lmdeploy.pytorch.config import CacheConfig, QuantPolicy
from lmdeploy.pytorch.engine.cache_engine.bi_evict_snapshot import BIEvictSnapshotManager


def test_paging_first_cold_import_no_cycle():
    """Verify clean subprocess can import lmdeploy.pytorch.paging.Scheduler
    directly."""
    env = dict(os.environ)
    res = subprocess.run(
        [sys.executable, '-c', 'from lmdeploy.pytorch.paging import Scheduler; assert Scheduler is not None'],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"paging-first import failed:\n{res.stderr}"


def test_config_builder_allows_mooncake_store_under_bi(monkeypatch):
    from lmdeploy.pytorch.engine import config_builder as mod

    monkeypatch.setattr(mod, 'apply_backend_policy', lambda *args: None)
    kv_cfg = KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_both')
    cfg = PytorchEngineConfig(enable_batch_invariant=True, kv_transfer_config=kv_cfg)
    updated = mod.ConfigBuilder.update_engine_config(cfg)
    assert updated.enable_batch_invariant is True
    assert updated.kv_transfer_config.kv_connector == 'MooncakeStoreConnector'


@pytest.mark.parametrize('bi_on', [False, True])
@pytest.mark.parametrize('window', [3, 4])
def test_fa3_fp8_mtp_single_whole_window_dispatch(monkeypatch, bi_on, window):
    """P0: FA3 _decoding_speculative with FP8 KV must invoke paged_attention_fwd ONCE for the full window."""
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.backends.cuda.attention.fa3 import FA3Impl

    monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', bi_on)
    impl = object.__new__(FA3Impl)
    impl.scale = 0.125
    impl.causal = True
    impl.logit_softcapping = 0.0
    impl.sliding_window = -1

    calls = []
    def _fake_paged(query, k_cache, v_cache, **kwargs):
        calls.append((tuple(query.shape), kwargs.get('max_seqlen_q'), kwargs.get('quant_policy')))
        return torch.zeros_like(query)

    impl.paged_attention_fwd = _fake_paged
    B, H, D = 2, 4, 16
    q = torch.zeros(B * window, H, D, dtype=torch.bfloat16)
    meta = SimpleNamespace(
        quant_policy=QuantPolicy.FP8,
        kv_seqlens=torch.tensor([128, 128], dtype=torch.int32),
        block_offsets=torch.zeros(B, 4, dtype=torch.int32),
    )
    out = impl._decoding_speculative(
        q, None, None, meta, window,
        k_scales_zeros=torch.tensor(1.0), v_scales_zeros=torch.tensor(1.0),
    )
    assert len(calls) == 1, f"Expected 1 whole-window call, got {len(calls)}: {calls}"
    assert calls[0] == ((B * window, H, D), window, QuantPolicy.FP8)
    assert tuple(out.shape) == (B, window, H, D)


@pytest.mark.parametrize('bi_on', [False, True])
def test_mooncake_remote_hash_encodes_arithmetic_phase_only_under_bi(bi_on):
    """P1: 128 identical tokens with single prefill vs turn-cut at 96:
    - BI ON: block-1 hashes must differ (64 vs SegmentedPrompt(64, (32,))).
    - BI OFF: hashes remain identical (zero change to BI OFF hit rate).
    """
    from lmdeploy.pytorch.kv_connector.mooncake.store.scheduler import MooncakeStoreScheduler

    sched = object.__new__(MooncakeStoreScheduler)
    sched._cache_config = CacheConfig(
        max_batches=4, block_size=64, num_cpu_blocks=0, num_gpu_blocks=16,
        enable_batch_invariant=bi_on, prefix_cache_token_lookahead=0,
    )
    sched._request_hash_trackers = {}

    tokens = np.arange(128, dtype=np.int64)
    def _make_seq(seq_id, turn_cuts):
        return SimpleNamespace(
            seq_id=seq_id,
            adapter_name=None,
            valid_ids=tokens,
            num_valid_ids=128,
            num_new_tokens=128,
            input_end_pos=128,
            past_prefill_ends=turn_cuts,
            prefix_cache=SimpleNamespace(multimodal_spans=()),
        )

    s_single = _make_seq(1, ())
    s_cut = _make_seq(2, (96,))
    h_single = sched._get_request_block_hashes(s_single, 1, 128, 64)
    h_cut = sched._get_request_block_hashes(s_cut, 2, 128, 64)
    assert len(h_single) == 2 and len(h_cut) == 2
    assert h_single[0] == h_cut[0]  # block 0 [0..64) has identical phase=64
    if bi_on:
        assert h_single[1] != h_cut[1], 'BI ON must distinguish turn-cut arithmetic history in Mooncake keys'
    else:
        assert h_single[1] == h_cut[1], 'BI OFF must keep original Mooncake key hashing unchanged'


_fp8_kv = pytest.mark.parametrize('qp,fp8_dtype', [
    pytest.param(QuantPolicy.FP8, torch.float8_e4m3fn, marks=pytest.mark.skipif(
        torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 9),
        reason='Triton E4M3FN requires SM89 or newer')),
    (QuantPolicy.FP8_E5M2, torch.float8_e5m2),
])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@_fp8_kv
def test_pagedattention_fp8_mtp_whole_window_gpu_bi_and_cudagraph(monkeypatch, qp, fp8_dtype):
    """GPU: single-launch FP8 KV MTP window (seq_len=1,3,4) is bit-exact across B=1 vs B=16 and CUDA Graph."""
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.kernels.cuda.pagedattention import flash_attn_with_kvcache

    monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    torch.manual_seed(77)

    for seq_len in (1, 3, 4):
        B, H, H_kv, D, BS = 16, 16, 2, 256, 64
        num_blocks = 64
        q = torch.randn(B * seq_len, H, D, device='cuda', dtype=torch.bfloat16)
        k_fp8 = torch.randn(num_blocks, BS, H_kv, D, device='cuda', dtype=torch.bfloat16).to(fp8_dtype)
        v_fp8 = torch.randn(num_blocks, BS, H_kv, D, device='cuda', dtype=torch.bfloat16).to(fp8_dtype)
        ks = torch.tensor(0.5, device='cuda', dtype=torch.float32)
        vs = torch.tensor(0.5, device='cuda', dtype=torch.float32)
        pt = torch.arange(B * 4, device='cuda', dtype=torch.int32).view(B, 4) % num_blocks
        seqlens = torch.tensor(
            [197, seq_len] + [64 + (i * 17) % 180 for i in range(2, B)], device='cuda', dtype=torch.int32
        )
        scale = D ** -0.5

        out_b = flash_attn_with_kvcache(
            q, k_fp8, v_fp8, cache_seqlens=seqlens, page_table=pt,
            max_seqlen_q=seq_len, softmax_scale=scale, causal=True,
            k_scales_zeros=ks, v_scales_zeros=vs, quant_policy=qp,
        )
        out_1 = flash_attn_with_kvcache(
            q[:seq_len], k_fp8, v_fp8, cache_seqlens=seqlens[:1], page_table=pt[:1],
            max_seqlen_q=seq_len, softmax_scale=scale, causal=True,
            k_scales_zeros=ks, v_scales_zeros=vs, quant_policy=qp,
        )
        assert not torch.isnan(out_b).any()
        assert torch.equal(out_b[:seq_len].view(torch.int16), out_1.view(torch.int16))

        # Verify CUDA Graph replay bit-exactness
        g = torch.cuda.CUDAGraph()
        out_g = torch.empty_like(out_b)
        with torch.cuda.graph(g):
            out_g.copy_(flash_attn_with_kvcache(
                q, k_fp8, v_fp8, cache_seqlens=seqlens, page_table=pt,
                max_seqlen_q=seq_len, softmax_scale=scale, causal=True,
                k_scales_zeros=ks, v_scales_zeros=vs, quant_policy=qp,
            ))
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_g.view(torch.int16), out_b.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_bi_evict_snapshot_roundtrip_bitexact():
    """Verify BIEvictSnapshotManager captures & restores FP8 KV, scales, spec
    KV, and SSM state with 0-bit diff."""
    torch.manual_seed(7)
    device = torch.device('cuda')
    kv_pool = torch.randn(8, 4, 2, 16, device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    scale_pool = torch.randn(8, 4, 2, 1, device=device, dtype=torch.float32)
    spec_pool = torch.randn(8, 4, 2, 16, device=device, dtype=torch.bfloat16)
    ssm_pool = torch.randn(4, 2, 8, 8, device=device, dtype=torch.float32)

    orig_kv, orig_scale = kv_pool[[1, 3]].clone(), scale_pool[[1, 3]].clone()
    orig_spec, orig_ssm = spec_pool[[1, 3]].clone(), ssm_pool[2].clone()

    ce = SimpleNamespace(
        cache_stream=torch.cuda.Stream(),
        swap_event=torch.cuda.Event(),
        block_cache_plan=SimpleNamespace(kernel_blocks_per_logical_block=1),
        gpu_allocation=SimpleNamespace(pools=(
            SimpleNamespace(tensor=kv_pool, entry_axis=0),
            SimpleNamespace(tensor=scale_pool, entry_axis=0),
        )),
    )
    spec_ce = SimpleNamespace(
        block_cache_plan=SimpleNamespace(kernel_blocks_per_logical_block=1),
        gpu_allocation=SimpleNamespace(pools=(SimpleNamespace(tensor=spec_pool, entry_axis=0),)),
    )
    state_ce = SimpleNamespace(_slot_tensors=((ssm_pool, 0),))

    mgr = BIEvictSnapshotManager()
    mgr.apply(
        BIEvictStepOps(evict_out=(BIEvictOutOp(seq_id=42, src_block_ids=(1, 3), src_state_slot=2),)),
        ce,
        state_ce,
        spec_ce,
    )
    size = sum(t.nbytes for t in (orig_kv, orig_scale, orig_spec, orig_ssm))
    assert mgr.current_bytes == mgr.peak_bytes == size
    kv_pool[[1, 3]] = 0
    scale_pool[[1, 3]] = -999.0
    spec_pool[[1, 3]] = -777.0
    ssm_pool[2] = -555.0
    mgr.apply(
        BIEvictStepOps(evict_in=(BIEvictInOp(seq_id=42, dst_block_ids=(5, 6), dst_state_slot=0),)),
        ce,
        state_ce,
        spec_ce,
    )
    assert torch.equal(kv_pool[[5, 6]].view(torch.uint8), orig_kv.view(torch.uint8))
    assert torch.equal(scale_pool[[5, 6]], orig_scale)
    assert torch.equal(spec_pool[[5, 6]], orig_spec)
    assert torch.equal(ssm_pool[0], orig_ssm)
    assert mgr.current_bytes == 0 and mgr.peak_bytes == size
    mgr.apply(BIEvictStepOps(evict_out=(BIEvictOutOp(43, (5, 6), 0),)), ce, state_ce, spec_ce)
    mgr.apply(BIEvictStepOps(discard=(43, 43)), ce)
    assert mgr.current_bytes == 0 and mgr.peak_bytes == size


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@_fp8_kv
@pytest.mark.parametrize('bi_on', [False, True])
def test_pagedattention_fp8_mtp_sliding_window_cross_page(monkeypatch, qp, fp8_dtype, bi_on):
    """FP8 whole-window sliding window must start from earliest query page
    (page=64, KV=130, q=4, W=64)."""
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.kernels.cuda.pagedattention import flash_attn_with_kvcache

    monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', bi_on)
    B, W, H, H_kv, D, BS = 1, 4, 16, 2, 128, 64
    kv_len, num_blocks = 130, 4
    q = torch.zeros(B * W, H, D, device='cuda', dtype=torch.bfloat16)
    k = torch.zeros(num_blocks, BS, H_kv, D, device='cuda', dtype=torch.bfloat16).to(fp8_dtype)
    v = torch.zeros(num_blocks, BS, H_kv, D, device='cuda', dtype=torch.bfloat16)
    v[0] = 1.0
    v = v.to(fp8_dtype)
    ks = torch.tensor(1.0, device='cuda', dtype=torch.float32)
    vs = torch.tensor(1.0, device='cuda', dtype=torch.float32)
    pt = torch.arange(num_blocks, device='cuda', dtype=torch.int32).view(1, num_blocks)
    seqlens = torch.tensor([kv_len], device='cuda', dtype=torch.int32)

    out = flash_attn_with_kvcache(
        q, k, v, cache_seqlens=seqlens, page_table=pt,
        max_seqlen_q=W, softmax_scale=D ** -0.5, causal=True,
        window_size=64, k_scales_zeros=ks, v_scales_zeros=vs, quant_policy=qp,
    )
    ref = torch.cat([
        flash_attn_with_kvcache(
            q[t:t + 1], k, v, cache_seqlens=seqlens - (W - 1 - t), page_table=pt,
            max_seqlen_q=1, softmax_scale=D ** -0.5, causal=True,
            window_size=64, k_scales_zeros=ks, v_scales_zeros=vs, quant_policy=qp,
        )
        for t in range(W)
    ], dim=0)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize('bi_on,expected_splits', [(False, 0), (True, 1)])
def test_fa3_block_anchor_decode_passes_bi_num_splits(monkeypatch, bi_on, expected_splits):
    """P1 regression (Dec 10): block-anchor FA3 decode must forward
    get_fa3_decode_num_splits()."""
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.backends.cuda.attention.fa3 import FA3Impl

    monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', bi_on)
    impl = object.__new__(FA3Impl)
    impl.block_anchor_window = 64
    impl._step_meta_group = None
    impl.scale = 0.125
    impl.logit_softcapping = 0.0

    seen = []
    def _fake_v3(*args, **kwargs):
        seen.append(kwargs.get('num_splits'))
        return torch.zeros_like(args[0])

    impl.flash_attn_with_kvcache_v3 = _fake_v3
    q = torch.zeros(4, 4, 16, dtype=torch.bfloat16)
    meta = SimpleNamespace(
        kv_seqlens=torch.tensor([128], dtype=torch.int32),
        block_offsets=torch.zeros(1, 4, dtype=torch.int32),
        kernel_metadata=None,
    )
    impl._forward_decoding(q, None, None, meta, 4)
    assert seen == [expected_splits]


def test_bi_megamoe_mixed_step_allows_valid_decode_and_rejects_over_capacity():
    """P2 regression (Dec 24): mixed prefill(64) + MTP3 decode(132) within
    workspace capacity(160) must not fail."""
    from lmdeploy.pytorch.backends.cuda.moe.mega_moe import Sm90MegaMoE

    runner = object.__new__(Sm90MegaMoE)
    runner.batch_invariant = True
    runner.capacity = 160
    runner.prefill_runner = None

    ctx_ok = SimpleNamespace(
        global_is_decoding=lambda: False,
        dp_meta=SimpleNamespace(dp_token_counts=[64, 132]),
        cache_config=SimpleNamespace(max_prefill_token_num=64),
    )
    assert runner.for_step(ctx_ok) is runner

    ctx_over = SimpleNamespace(
        global_is_decoding=lambda: False,
        dp_meta=SimpleNamespace(dp_token_counts=[64, 161]),
        cache_config=SimpleNamespace(max_prefill_token_num=64),
    )
    with pytest.raises(RuntimeError, match='capacity limit is 160'):
        runner.for_step(ctx_over)


def test_bi_evict_restore_preserves_arspec_draft_tokens():
    """BI mid-decode snapshot restore must preserve pending MTP draft
    tokens."""
    import numpy as np

    from lmdeploy.pytorch.config import SchedulerConfig
    from lmdeploy.pytorch.messages import MessageStatus, SamplingParam, UpdateTokenMode
    from lmdeploy.pytorch.paging import Scheduler
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecModelAgentStrategy
    from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy

    cache_cfg = CacheConfig(
        max_batches=4,
        block_size=4,
        num_cpu_blocks=0,
        num_gpu_blocks=16,
        enable_batch_invariant=True,
    )
    sched_cfg = SchedulerConfig(max_batches=4, max_session_len=256)
    scheduler = Scheduler(sched_cfg, cache_cfg)
    scheduler.seq_meta.strategy = ARSpecSequenceStrategy()
    session = scheduler.add_session(session_id=77)
    seq = session.add_sequence(
        token_ids=np.arange(10, 20, dtype=np.int64),
        sampling_param=SamplingParam(top_k=1, max_new_tokens=32),
    )
    scheduler.block_manager.allocate(seq, prealloc_size=1)
    seq.state.activate()
    # Simulate prefill producing 1 valid token + 3 draft tokens (MTP3)
    seq.update_token_ids(
        token_ids=torch.tensor([101]),
        draft_token_ids=torch.tensor([201, 202, 203]),
        mode=UpdateTokenMode.PREFILL,
    )
    assert seq.num_history_ids == 10
    assert seq.num_valid_ids == 11
    assert seq.num_token_ids == 4
    assert seq.token_ids.tolist() == [101, 201, 202, 203]

    # Preempt + reclaim under BI -> records snapshot + draft tokens
    scheduler.preempt_seqs((seq,))
    reclaimed = scheduler.eviction_helper._reclaim_candidate(seq)
    assert reclaimed
    assert seq.num_history_ids == 0
    assert seq.num_blocks == 0
    assert scheduler.has_bi_evicted_seqs()

    # Restore directly into decode -> must restore exact 1 + 3 tokens
    restored = scheduler.schedule_bi_evict_restore(prealloc_size=1)
    assert restored == [seq]
    assert seq.status == MessageStatus.READY
    assert seq.num_history_ids == 10
    assert seq.num_valid_ids == 11
    assert seq.num_token_ids == 4
    assert seq.token_ids.tolist() == [101, 201, 202, 203]

    # Verify ARSpecModelAgentStrategy.make_extra_inputs reshapes [1, 4] cleanly
    strategy = ARSpecModelAgentStrategy(num_spec_tokens=3)
    dummy_inputs = SimpleNamespace(
        is_decoding=True,
        input_ids=torch.tensor([seq.token_ids.tolist()], dtype=torch.long),
    )
    extra = strategy.make_extra_inputs(restored, dummy_inputs)
    assert extra.output_draft_token_ids.tolist() == [[201, 202, 203]]


def test_mooncake_bi_layout_fingerprint_isolates_moe_backend():
    """BI ON Mooncake layout fingerprint isolates moe_backend; BI OFF stays
    unchanged."""
    from lmdeploy.pytorch.kv_connector.mooncake.store.worker import MooncakeStoreWorker

    def _fp(enable_bi: bool, moe_backend: str) -> str:
        worker = object.__new__(MooncakeStoreWorker)
        worker.tp_size = 4
        worker.key_metadata = SimpleNamespace(kv_head_replica_num=1)
        worker._cache_config = CacheConfig(
            max_batches=4,
            block_size=64,
            num_cpu_blocks=0,
            num_gpu_blocks=16,
            enable_batch_invariant=enable_bi,
            moe_backend=moe_backend,
        )
        return worker._layout_fingerprint(
            kv_caches={},
            state_registrations=(),
            row_block_sizes=(),
            cache_schema='test-schema',
        )

    assert _fp(True, 'default') != _fp(True, 'deepgemm_mega_moe')
    assert _fp(False, 'default') == _fp(False, 'deepgemm_mega_moe')
    assert _fp(True, 'default') != _fp(False, 'default')


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
                    reason='Requires SM90 H200 with FlashMLA')
def test_sparse_mla_fp8_bi_flashmla_zero_bit_diff():
    """FlashMLA FP8 BI_S1 schedule is 0-bit invariant across batch size and row
    order."""
    import flash_mla

    from lmdeploy.pytorch.backends.cuda.attention.sparse_mla import FlashMLASparseImpl

    torch.manual_seed(7)
    device = torch.device('cuda')
    impl = object.__new__(FlashMLASparseImpl)
    impl._bi_fp8_sched_cache = {}
    impl.v_head_size = 512
    impl.scale = 576 ** -0.5
    impl.flash_mla_with_kvcache = flash_mla.flash_mla_with_kvcache
    sched_tpl, _ = flash_mla.get_mla_metadata()
    impl._get_scheduler_metadata = lambda meta: (sched_tpl, None)

    num_blocks, block_size = 64, 64
    k_cache = torch.randint(0, 120, (num_blocks, block_size, 1, 656), dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    k_u8 = k_cache.view(torch.uint8)
    k_u8[..., 512:528].view(torch.float32).fill_(0.05)
    k_u8[..., 528:656].view(torch.bfloat16).normal_(0, 0.1)

    sq, h, topk = 6, 64, 512
    q_all = torch.randn(24, sq, h, 576, dtype=torch.bfloat16, device=device)
    idx_all = torch.randint(0, num_blocks * block_size, (24, sq, topk), dtype=torch.int32, device=device)
    idx_all[0, :, 200:] = -1

    meta1 = SimpleNamespace(q_seqlens=torch.full((1,), sq, dtype=torch.int32, device=device))
    o1, l1 = impl._try_decoding_sparse_fp8_bi_flashmla(
        q_all[:1].flatten(0, 1), k_cache, idx_all[:1], meta1, sq, return_lse=True
    )
    perm = list(range(1, 24)) + [0]
    meta24 = SimpleNamespace(q_seqlens=torch.full((24,), sq, dtype=torch.int32, device=device))
    o24, l24 = impl._try_decoding_sparse_fp8_bi_flashmla(
        q_all[perm].flatten(0, 1), k_cache, idx_all[perm], meta24, sq, return_lse=True
    )
    assert torch.equal(o1.view(torch.int16), o24[-sq:].view(torch.int16))
    assert torch.equal(l1.view(torch.int32), l24[-sq:].view(torch.int32))


@pytest.mark.parametrize('discard', [False, True])
def test_bi_evict_restores_stopped_history_for_new_turn_prefill(monkeypatch, discard):
    """STOPPED multi-turn sessions must not be snapshotted as mid-decode."""
    import numpy as np

    from lmdeploy.pytorch.config import SchedulerConfig
    from lmdeploy.pytorch.messages import MessageStatus, SamplingParam, UpdateTokenMode
    from lmdeploy.pytorch.paging import Scheduler
    from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy

    cache_cfg = CacheConfig(
        max_batches=4, block_size=4, num_cpu_blocks=0, num_gpu_blocks=16,
        enable_batch_invariant=True,
    )
    monkeypatch.setenv('LMDEPLOY_BI_SNAPSHOT_MAX_BYTES', '300')
    cache_cfg.bi_snapshot_block_bytes = 101
    scheduler = Scheduler(SchedulerConfig(max_batches=4, max_session_len=256), cache_cfg)
    scheduler.seq_meta.strategy = ARSpecSequenceStrategy()
    session = scheduler.add_session(session_id=88)
    seq = session.add_sequence(
        token_ids=np.arange(10, 20, dtype=np.int64),
        sampling_param=SamplingParam(top_k=1, max_new_tokens=32),
    )
    scheduler.block_manager.allocate(seq, prealloc_size=1)
    seq.state.activate()
    seq.update_token_ids(
        token_ids=torch.tensor([101]),
        draft_token_ids=torch.tensor([201, 202, 203]),
        mode=UpdateTokenMode.PREFILL,
    )
    seq.state.activate()
    seq.state.finish()
    assert seq.status == MessageStatus.STOPPED
    assert not scheduler.eviction_helper._reclaim_candidate(seq)
    assert seq.num_blocks == 3 and seq.num_history_ids == 10
    assert scheduler.take_bi_evict_ops() is None
    cache_cfg.bi_snapshot_block_bytes = 100
    assert scheduler.eviction_helper._reclaim_candidate(seq)
    assert scheduler._bi_reserved_bytes == 300
    if discard:
        scheduler.end_session(88)
        assert scheduler._bi_reserved_bytes == 0
        assert not scheduler.take_bi_evict_ops().evict_out
        return
    assert seq.num_blocks == seq.num_history_ids == 0
    assert scheduler.has_bi_evicted_seqs()
    seq.update_token_ids(torch.arange(16), mode=UpdateTokenMode.INPUTS)
    seq.activate()
    assert scheduler.schedule_bi_evict_restore() == []
    assert scheduler.schedule(is_prefill=True).running == [seq]
    assert seq.num_history_ids == 10
    assert seq.token_ids.tolist() == [101, *range(16)]
    assert scheduler._bi_reserved_bytes == 300
    ops = scheduler.take_bi_evict_ops()
    assert scheduler._bi_reserved_bytes == 0
    assert len(ops.evict_out) == len(ops.evict_in) == 1
    assert len(ops.evict_out[0].src_block_ids) == len(ops.evict_in[0].dst_block_ids) == 3
    assert not scheduler.has_bi_evicted_seqs()


def test_bi_evict_compact_restore_does_not_fall_through_to_legacy():
    """Compact restore with auxiliary pools and no cursor must never execute
    legacy copy."""
    from lmdeploy.pytorch.engine.cache_engine.bi_evict_snapshot import BIEvictSnapshotManager

    mgr = BIEvictSnapshotManager()
    unit_t = torch.arange(4 * 8, dtype=torch.uint8).reshape(4, 8)
    aux_t = torch.arange(3 * 6, dtype=torch.int64).reshape(3, 6)
    unit_pool = SimpleNamespace(tensor=unit_t, entry_axis=0)
    aux_pool = SimpleNamespace(tensor=aux_t, entry_axis=0)
    state_ce = SimpleNamespace(
        compact_plan=object(),
        unit_allocation=SimpleNamespace(pools=(unit_pool,)),
        auxiliary_allocation=SimpleNamespace(pools=(aux_pool,)),
        _slot_tensors=((unit_t, 0), (aux_t, 0)),
    )
    # Capture & restore without ssm_state_cursor (ReplaySSM auxiliary pool non-empty)
    op_out = BIEvictOutOp(seq_id=9, src_block_ids=(), src_state_slot=1, src_state_unit_ids=(1, 2))
    op_in = BIEvictInOp(seq_id=9, dst_block_ids=(), dst_state_slot=2, dst_state_unit_ids=(2, 3))
    mgr._capture(op_out, None, state_ce, None, ssm_state_cursor=None)
    mgr._restore(op_in, None, state_ce, None, ssm_state_cursor=None)
    assert torch.equal(aux_t[2], aux_t[1])


@pytest.mark.parametrize('limit', [0, 299, 300])
def test_bi_snapshot_budget_reserves_decode_growth(monkeypatch, limit):
    """Two prompts fit together, but the decodes cannot both finish in ten
    blocks."""
    from lmdeploy.pytorch.config import SchedulerConfig
    from lmdeploy.pytorch.messages import SamplingParam, UpdateTokenMode
    from lmdeploy.pytorch.paging import Scheduler
    from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy

    monkeypatch.setenv('LMDEPLOY_BI_SNAPSHOT_MAX_BYTES', str(limit))
    cache = CacheConfig(max_batches=3, block_size=4, num_cpu_blocks=0, num_gpu_blocks=10,
                        enable_batch_invariant=True, bi_snapshot_block_bytes=100)
    scheduler = Scheduler(SchedulerConfig(max_batches=3, max_session_len=128), cache)
    scheduler.seq_meta.strategy = ARSpecSequenceStrategy()

    def add(sid):
        return scheduler.add_session(sid).add_sequence(
            token_ids=np.arange(10), sampling_param=SamplingParam(top_k=1, max_new_tokens=16))

    if limit == 300:
        idle = add(10)
        scheduler.block_manager.allocate(idle)
        idle.state.activate()
        idle.update_token_ids(token_ids=torch.tensor([101]), draft_token_ids=torch.tensor([1, 2, 3]),
                              mode=UpdateTokenMode.PREFILL)
        idle.state.activate()
        idle.state.finish()
        assert scheduler.eviction_helper._reclaim_candidate(idle)
        assert scheduler._bi_reserved_bytes == limit
    first, second = add(20), add(21)
    assert scheduler.schedule(is_prefill=True).running == [first]
    assert not scheduler.schedule(is_prefill=True).running
    scheduler.end_session(20)
    assert scheduler.schedule(is_prefill=True).running == [second]
    if limit == 300:
        scheduler.end_session(10)
        assert scheduler._bi_reserved_bytes == 0


def test_bi_budget_stall_reports_error_and_releases_owner(monkeypatch):
    import asyncio
    from unittest.mock import Mock

    from lmdeploy.pytorch.config import SchedulerConfig
    from lmdeploy.pytorch.engine import engine_loop
    from lmdeploy.pytorch.messages import SamplingParam
    from lmdeploy.pytorch.paging import Scheduler
    from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy

    cache = CacheConfig(max_batches=2, block_size=4, num_cpu_blocks=0, num_gpu_blocks=10,
                        enable_batch_invariant=True)
    scheduler = Scheduler(SchedulerConfig(max_batches=2, max_session_len=128), cache)
    scheduler.seq_meta.strategy = ARSpecSequenceStrategy()
    seq = scheduler.add_session(11).add_sequence(token_ids=np.arange(10), sampling_param=SamplingParam())
    seq.resp = Mock()
    before = scheduler.block_manager.get_num_free_gpu_blocks()
    scheduler.block_manager.allocate(seq)
    scheduler.bi_snapshot_blocked = True
    monkeypatch.setattr(scheduler.kv_save_coordinator, 'has_pending', lambda: True)
    assert scheduler.bi_stalled_request() is None
    monkeypatch.setattr(scheduler.kv_save_coordinator, 'has_pending', lambda: False)
    loop = engine_loop.EngineLoop.__new__(engine_loop.EngineLoop)
    loop.scheduler = scheduler
    loop.req_manager = Mock()
    loop.has_runable_event = SimpleNamespace(has_unfinished=lambda: True)
    loop._prefill_stall = (0, 0)
    response = Mock()
    monkeypatch.setattr(engine_loop, 'response_reqs', response)
    asyncio.run(loop._wait_for_schedulable_prefill())
    assert response.call_args.args[2] == engine_loop.ResponseType.INTERNAL_ENGINE_ERROR
    assert 11 not in scheduler.sessions
    assert scheduler.block_manager.get_num_free_gpu_blocks() == before
