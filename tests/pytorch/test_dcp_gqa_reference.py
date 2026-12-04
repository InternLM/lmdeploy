# Copyright (c) OpenMMLab. All rights reserved.
"""Real GQA cache/attention/collective path versus independent dense attention.

FP8 prefill intentionally rounds only the cached prefix in DCP. The reference models that contract separately from the
all-quantized, non-DCP comparison.
"""
from dataclasses import replace
from datetime import timedelta
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist

from lmdeploy.messages import QuantPolicy
from tests.pytorch.distributed_test_utils import spawn_with_timeout


def _round_cache(value, dtype, scale):
    if dtype == value.dtype:
        return value
    limits = torch.finfo(dtype)
    return (value.float().div(scale).clamp(limits.min, limits.max).to(dtype).float() * scale).to(value.dtype)


def _avoid_e5m2_midpoints(value, scale):
    """Keep exact cache-ownership checks independent of compiler tie rounding.

    Triton's pre-SM89 E5M2 software conversion rounds midpoints away from zero; native conversion and PyTorch use ties-
    to-even. Move only those inputs one BF16 ULP toward zero, retaining ordinary FP8 rounding elsewhere.
    """
    magnitude = value.float().abs() / scale
    spacing = torch.exp2(torch.floor(torch.log2(magnitude)) - 2).clamp_min(2**-16)
    midpoint = (magnitude / spacing).frac() == 0.5
    return torch.where(midpoint, torch.nextafter(value, torch.zeros_like(value)), value)


def test_e5m2_fixture_agrees_with_native_and_software_rounding():
    values = (torch.arange(-128, 129) / 128).to(torch.bfloat16)
    for scale in (0.25, 0.5):
        adjusted = _avoid_e5m2_midpoints(values, scale)
        scaled = adjusted.float() / scale
        # Independent emulation of Triton's pre-SM89 FP16 -> E5M2 lowering.
        half_bits = scaled.half().view(torch.int16).int() & 0xffff
        software = (((half_bits & 0xfffe) + 0x80) >> 8).byte()
        native = scaled.to(torch.float8_e5m2).view(torch.uint8)
        torch.testing.assert_close(software, native, rtol=0, atol=0)
        changed = adjusted != values
        assert changed.any()
        torch.testing.assert_close(adjusted[changed],
                                   torch.nextafter(values[changed], torch.zeros_like(values[changed])), rtol=0, atol=0)


def _dense_reference(query, key, value, history):
    """FP32 causal attention with one KV head; no production DCP helpers."""
    positions = torch.arange(key.size(0), device=query.device)
    ends = history + torch.arange(query.size(0), device=query.device)
    scores = torch.einsum('qhd,khd->hqk', query.float(), key.expand(-1, query.size(1), -1).float())
    scores *= query.size(-1)**-0.5
    scores.masked_fill_(positions[None, None, :] > ends[None, :, None], -torch.inf)
    return torch.einsum('hqk,khd->qhd', scores.softmax(-1), value.expand(-1, query.size(1), -1).float())


def _gqa_worker(rank, rendezvous, quant_policy, world_size=2, use_fa3=False, dist_spec=None):
    from lmdeploy.pytorch.backends.cp_utils import build_dcp_prefix_chunks, get_dcp_local_seq_lens
    from lmdeploy.pytorch.backends.cuda.attention.cp import DCPAttentionImpl
    from lmdeploy.pytorch.backends.cuda.attention.default import TritonAttentionImpl, TritonAttentionMetadata
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, DistGroup, get_dist_manager

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', init_method=rendezvous, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=60))
    if dist_spec is None:
        dist_config = DistConfig(tp=world_size, dcp=2)
    else:
        tp, dp, ep, dcp = dist_spec
        dist_config = DistConfig(tp=tp, dp=dp, ep=ep, dcp=dcp, dp_rank=rank // (world_size // dp))
    context = DistContext.build(rank, dist_config)
    dcp_rank = context.dcp_group.rank
    manager = get_dist_manager()
    try:
        kwargs = dict(num_heads=2, head_size=64, num_kv_heads=1, v_head_size=64,
                      sliding_window=(-1, -1), causal=True)
        with manager.context(context):
            dcp_impl = DCPAttentionImpl(**kwargs, use_fa3=use_fa3)
            if use_fa3:
                dcp_impl._fa3_prefill = Mock(wraps=dcp_impl._fa3_prefill)
        with manager.context(DistContext(dist_config=DistConfig(tp=2), dcp_group=DistGroup())):
            reference_impl = TritonAttentionImpl(**kwargs)
        device = torch.device('cuda', rank)
        torch.manual_seed(5172 + rank // 2)
        # Four global Q heads; each rank owns two and shares the single KV head.
        query = torch.rand(2, 104, 4, 64, device=device, dtype=torch.bfloat16) * 2 - 1
        key = torch.rand(2, 104, 1, 64, device=device, dtype=torch.bfloat16) * 2 - 1
        value = torch.rand_like(key) * 2 - 1
        query = query[:, :, dcp_rank * 2:(dcp_rank + 1) * 2]
        dtype = {QuantPolicy.NONE: torch.bfloat16, QuantPolicy.FP8: torch.float8_e4m3fn,
                 QuantPolicy.FP8_E5M2: torch.float8_e5m2}[quant_policy]
        k_scale = torch.tensor([0.25], device=device)
        v_scale = torch.tensor([0.5], device=device)
        if quant_policy == QuantPolicy.FP8_E5M2:
            key = _avoid_e5m2_midpoints(key, k_scale)
            value = _avoid_e5m2_midpoints(value, v_scale)
        # Precision tradeoff bounds for this fixed, bounded workload. These are
        # separate from the tighter error against the exact mixed-precision oracle.
        quant_tol = {QuantPolicy.NONE: 0.02, QuantPolicy.FP8: 0.04, QuantPolicy.FP8_E5M2: 0.08}[quant_policy]
        block_size = 16
        # Non-contiguous physical page indices exercise the page table itself.
        blocks = torch.arange(1, 17, device=device).flip(0).reshape(2, 8).contiguous()
        full_outputs = None
        for mode in ('full', 'chunked', 'prefix_reuse', 'mixed_prefix', 'decode_one', 'decode_many'):
            cache_shape = (17, block_size, 1, 64)
            dcp_k, dcp_v = [torch.zeros(cache_shape, device=device, dtype=dtype) for _ in range(2)]
            ref_k, ref_v = [torch.zeros(cache_shape, device=device, dtype=dtype) for _ in range(2)]
            if mode == 'chunked':
                steps = [(37, 64), (71, 97)]
            elif mode == 'prefix_reuse':
                # Both prefixes end on reusable DCP logical-page boundaries.
                steps = [(32, 64), (71, 97)]
            elif mode == 'mixed_prefix':
                # One request has no history while the other reuses its prefix.
                steps = [(32, 32), (71, 97)]
            elif mode.startswith('decode'):
                steps = [(71, 97), (72, 98) if mode == 'decode_one' else (74, 100)]
            else:
                steps = [(71, 97)]
            history = (0, 0)
            for step, ends in enumerate(steps):
                decoding = mode.startswith('decode') and step == 1
                q_lens = torch.tensor([end - start for start, end in zip(history, ends)],
                                      dtype=torch.int32, device=device)
                kv_lens = torch.tensor(ends, dtype=torch.int32, device=device)
                cu_q = torch.nn.functional.pad(q_lens.cumsum(0, dtype=torch.int32), (1, 0))
                cu_k = torch.nn.functional.pad(kv_lens.cumsum(0, dtype=torch.int32), (1, 0))
                slices = [(i, start, end) for i, (start, end) in enumerate(zip(history, ends))]
                q, k, v = [torch.cat([tensor[i, start:end] for i, start, end in slices])
                           for tensor in (query, key, value)]
                meta = TritonAttentionMetadata(
                    is_decoding=decoding, block_offsets=blocks, q_start_loc=cu_q[:-1], q_seqlens=q_lens,
                    kv_start_loc=cu_k[:-1], kv_seqlens=kv_lens, quant_policy=quant_policy,
                    kv_flatten_size=sum(ends), cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                    max_kv_seqlen=max(ends), max_q_seqlen=max(end - start for _, start, end in slices),
                    dcp_local_kv_seqlens=get_dcp_local_seq_lens(kv_lens, (2, dcp_rank)),
                    dcp_prefix_chunks=build_dcp_prefix_chunks(
                        prefix_lens=kv_lens - q_lens, prefix_limit=max(history),
                        block_size=block_size, kv_width=128, dcp_world_rank=(2, dcp_rank)))
                # A reused prefix uses the existing cache without writing prefix tokens again.
                with manager.context(context):
                    output = dcp_impl.forward(q.clone(), k, v, dcp_k, dcp_v, meta,
                                              k_scales_zeros=k_scale, v_scales_zeros=v_scale, inplace=False)
                # Standard Triton decode accepts one query token. Verify a
                # multi-token decode against its causal prefill path instead.
                ref_meta = replace(meta, is_decoding=False) if decoding and meta.max_q_seqlen > 1 else meta
                reference = reference_impl.forward(q.clone(), k, v, ref_k, ref_v, ref_meta,
                                                    k_scales_zeros=k_scale, v_scales_zeros=v_scale, inplace=False)
                oracle, quantized_oracle = [], []
                for i, start, end in slices:
                    rounded_k = _round_cache(key[i, :end], dtype, k_scale)
                    rounded_v = _round_cache(value[i, :end], dtype, v_scale)
                    quantized_oracle.append(_dense_reference(query[i, start:end], rounded_k, rounded_v, start))
                    mixed_k, mixed_v = rounded_k.clone(), rounded_v.clone()
                    if not decoding:
                        mixed_k[start:], mixed_v[start:] = key[i, start:end], value[i, start:end]
                    oracle.append(_dense_reference(query[i, start:end], mixed_k, mixed_v, start))
                    # Verify cache ownership/rounding independently of the attention result.
                    positions = torch.arange(dcp_rank, end, 2, device=device)
                    local = positions // 2
                    page_ids = blocks[i, local // block_size]
                    for cache, expected, scale in ((dcp_k, rounded_k, k_scale), (dcp_v, rounded_v, v_scale)):
                        actual = cache.float()[page_ids, local % block_size]
                        if quant_policy != QuantPolicy.NONE:
                            actual = (actual * scale).to(torch.bfloat16).float()
                        torch.testing.assert_close(actual, expected[positions].float(), rtol=0, atol=0)
                torch.testing.assert_close(output.float(), torch.cat(oracle), rtol=0.02, atol=0.02)
                torch.testing.assert_close(reference.float(), torch.cat(quantized_oracle), rtol=0.02, atol=0.02)
                torch.testing.assert_close(output.float(), reference.float(), rtol=quant_tol, atol=quant_tol)
                if rank == 0:
                    oracle_error = (output.float() - torch.cat(oracle)).abs().max().item()
                    native_error = (output.float() - reference.float()).abs().max().item()
                    print(f'GQA {quant_policy.name} {mode} step={step}: '
                          f'max_abs_oracle={oracle_error:.6g} max_abs_non_dcp={native_error:.6g}', flush=True)
                if mode == 'full':
                    full_outputs = list(output.split([71, 97]))
                elif not decoding and step == 1:
                    full_slice = torch.cat([full_outputs[i][start:end] for i, start, end in slices])
                    torch.testing.assert_close(output, full_slice, rtol=quant_tol, atol=quant_tol)
                # Reuse the first request slot for a fresh request. Every
                # scheduled request still has at least one query token.
                history = (0, ends[1]) if mode == 'mixed_prefix' and step == 0 else ends
        if use_fa3:
            calls = dcp_impl._fa3_prefill.call_args_list
            assert any(call.kwargs['return_lse'] for call in calls), 'FA3 prefix merge was not exercised'
            assert any(not call.kwargs['return_lse'] for call in calls), 'FA3 full prefill was not exercised'
    finally:
        context.close()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires two idle CUDA GPUs')
@pytest.mark.parametrize('quant_policy', [QuantPolicy.NONE, QuantPolicy.FP8, QuantPolicy.FP8_E5M2])
@pytest.mark.parametrize('use_fa3', [False, True], ids=['triton', 'fa3'])
def test_gqa_dcp_cache_and_attention_reference(tmp_path, quant_policy, use_fa3):
    if quant_policy == QuantPolicy.FP8 and any(torch.cuda.get_device_capability(i)[0] < 9 for i in range(2)):
        pytest.skip('Triton float8_e4m3fn conversion requires device with cc>=9.0')
    if use_fa3:
        if any(torch.cuda.get_device_capability(i)[0] < 9 for i in range(2)):
            pytest.skip('FA3 requires device with cc>=9.0')
        pytest.importorskip('flash_attn_interface')
    spawn_with_timeout(_gqa_worker, args=(f'file://{tmp_path}/gqa', quant_policy, 2, use_fa3))


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason='requires eight CUDA GPUs')
def test_gqa_tp8_dcp2_groups(tmp_path):
    # Each DCP pair shares one KV head; different pairs use different K/V.
    spawn_with_timeout(_gqa_worker, args=(f'file://{tmp_path}/gqa_tp8', QuantPolicy.NONE, 8), nprocs=8)


def _scheduled_page_steps(scheduler):
    """Yield each forward while its scheduler-owned page table is live."""
    from lmdeploy.pytorch.messages import UpdateTokenMode

    source = scheduler.add_session(0).add_sequence(list(range(128)))
    assert scheduler.schedule(is_prefill=True).running == [source]
    scheduler.activate_seqs([source])
    assert source.kv_token_limit == 127 and source.num_blocks == 1
    yield source, 127, False

    source.set_step(127)
    assert scheduler.reserve_long_context_chunk(source, 1, is_last_chunk=True)
    assert source.num_blocks == 1
    yield source, 128, False
    source.update_token_ids([128], mode=UpdateTokenMode.PREFILL)
    assert scheduler.schedule_running([source]) == [True]
    prefix_page, tail_page = scheduler.get_block_tables([source])[0]
    assert prefix_page != tail_page
    yield source, 129, True
    scheduler.end_session(0)
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 1

    # Only the completed prefix stays in the trie. The new suffix gets the freed page.
    hit = scheduler.add_session(1).add_sequence([*range(128), 220, 221, 222])
    assert scheduler.schedule(is_prefill=True).running == [hit]
    scheduler.activate_seqs([hit])
    assert hit.num_history_ids == hit.cached_tokens == 128
    assert scheduler.get_block_tables([hit])[0].tolist() == [prefix_page, tail_page]
    yield hit, 131, False
    hit.update_token_ids([223, 224, 225], mode=UpdateTokenMode.PREFILL)
    assert scheduler.schedule_running([hit], num_required_tokens=3, prealloc_size=3) == [True]
    yield hit, 134, True
    scheduler.end_session(1)

    # Occupy the only free page, then force admission to evict the old prefix.
    guard = scheduler.add_session(2).add_sequence([310])
    assert scheduler.schedule(is_prefill=True).running == [guard]
    assert scheduler.get_block_tables([guard])[0].tolist() == [tail_page]
    yield guard, 1, False
    fresh = scheduler.add_session(3).add_sequence([400])
    assert scheduler.schedule(is_prefill=True).running == [fresh]
    assert scheduler.block_trie.num_evicted_blocks == 1
    assert fresh.cached_tokens == fresh.num_history_ids == 0
    assert scheduler.get_block_tables([fresh])[0].tolist() == [prefix_page]
    yield fresh, 1, False
    # Probe paged decode on the same single token: rank 1 has only stale slots.
    yield fresh, 1, True
    scheduler.end_session(2)
    scheduler.end_session(3)
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 2


def _speculative_page_steps(scheduler):
    """Verify two proposals across a logical page boundary, then read the
    rolled-back cache."""
    from lmdeploy.pytorch.engine.logits_process import SamplingInputs
    from lmdeploy.pytorch.messages import UpdateTokenMode
    from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler

    sampler = RejectionSampler('cuda')
    target = torch.arange(128, 131, device='cuda')
    logits = torch.zeros(1, 3, 512, device='cuda')
    logits.scatter_(-1, target.view(1, 3, 1), 1.0)
    for accepted, draft in enumerate(([400, 401], [128, 401], [128, 129])):
        seq = scheduler.add_session(accepted).add_sequence(list(range(127)))
        assert scheduler.schedule(is_prefill=True).running == [seq]
        scheduler.activate_seqs([seq])
        yield seq, 127, False

        seq.update_token_ids([127], draft_token_ids=draft, mode=UpdateTokenMode.PREFILL)
        assert scheduler.schedule_running([seq], num_required_tokens=3, prealloc_size=3) == [True]
        assert seq.num_blocks == 2
        yield seq, 130, True

        verified, rejected, _ = sampler(logits, target.new_tensor([draft]), SamplingInputs(batch_size=3))
        assert rejected.item() == 2 - accepted
        end = 129 + accepted
        seq.update_token_ids(verified[0].cpu(), draft_token_ids=[end, end + 1], mode=UpdateTokenMode.DECODE)
        assert seq.num_history_ids == end - 1
        assert seq.history_cache[:end + 2].tolist() == list(range(end + 2))
        assert scheduler.schedule_running([seq], num_required_tokens=3, prealloc_size=3) == [True]
        yield seq, end + 2, True
        scheduler.end_session(accepted)


def _scheduled_gqa_worker(rank, rendezvous, speculative=False):
    from lmdeploy.pytorch.backends.cuda.attention.cp import DCPAttentionImpl
    from lmdeploy.pytorch.config import CacheConfig, DistConfig, ModelConfig, SchedulerConfig
    from lmdeploy.pytorch.distributed import DistContext, get_dist_manager
    from lmdeploy.pytorch.messages import SequenceMeta
    from lmdeploy.pytorch.model_inputs import ModelInputs, StepContext, StepContextManager, step_ctx_manager
    from lmdeploy.pytorch.paging import Scheduler
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
    from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy

    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    context = DistContext.build(rank, DistConfig(tp=2, dcp=2))
    try:
        with get_dist_manager().context(context), step_ctx_manager(StepContextManager()):
            config = CacheConfig(max_batches=2, block_size=64, dcp=2, num_gpu_blocks=2, num_cpu_blocks=0,
                                 enable_prefix_caching=not speculative, max_prefill_token_num=127)
            strategy = ARSpecSequenceStrategy() if speculative else ARSequenceStrategy()
            scheduler = Scheduler(SchedulerConfig(max_batches=2, max_session_len=256), config,
                                  SequenceMeta(config.block_size, strategy=strategy))
            model = ModelConfig(hidden_size=256, num_layers=1, num_attention_heads=4, num_key_value_heads=1,
                                bos_token_id=0, eos_token_id=[1], head_dim=64, k_head_dim=64, v_head_dim=64,
                                dist_config=context.dist_config, dtype=torch.bfloat16)
            attn = DCPAttentionImpl(num_heads=2, num_kv_heads=1, head_size=64, v_head_size=64)
            torch.manual_seed(2317)
            q, k, v = [torch.rand(512, heads, 64, device='cuda', dtype=torch.bfloat16) * 2 - 1
                       for heads in (4, 1, 1)]
            caches = [k.new_full((2, 64, 1, 64), fill) for fill in (-7, 11)]
            expected_caches = [cache.clone() for cache in caches]
            steps = _speculative_page_steps if speculative else _scheduled_page_steps
            for seq, end, decoding in steps(scheduler):
                start = seq.num_history_ids
                ids = torch.as_tensor(seq.history_cache[:end], device='cuda', dtype=torch.long)
                pages = torch.as_tensor(scheduler.get_block_tables([seq])[0], device='cuda', dtype=torch.int32)
                lengths = pages.new_tensor([end - start])
                inputs = ModelInputs(input_ids=ids[None, start:], seq_length=lengths,
                                     history_lengths=pages.new_tensor([start]), block_offsets=pages[None],
                                     is_decoding=decoding, num_ignored_history=torch.zeros_like(lengths),
                                     max_q_seqlen=end - start, max_kv_seqlen=end, sum_kv_seqlen=end)
                meta = StepContext.new(inputs, model, config).attn_metadata
                query = q[ids[start:]]
                local_q = query[:, 2 * rank:2 * rank + 2].contiguous()
                with patch.object(attn.dcp_manager, 'combine', wraps=attn.dcp_manager.combine) as combine:
                    output = attn.forward(local_q, k[ids[start:]], v[ids[start:]], *caches, meta, inplace=False)
                reference = _dense_reference(local_q, k[ids], v[ids], start)
                torch.testing.assert_close(output.float(), reference, rtol=0.02, atol=0.02)

                # Check every slot, including the stale tail of a recycled page.
                owned = torch.arange(rank, end, 2, device='cuda')
                assert meta.dcp_local_kv_seqlens.tolist() == [len(owned)]
                writes = owned[owned >= start]
                slots = writes // 2
                for actual, expected, values in zip(caches, expected_caches, (k, v)):
                    expected[pages[slots // 64], slots % 64] = values[ids[writes]]
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                if decoding:
                    combine.assert_called_once()
                    local_output, lse = combine.call_args.args
                    visible = owned[None, :] <= torch.arange(start, end, device='cuda')[:, None]
                    counts = visible.sum(-1).int()
                    torch.testing.assert_close(combine.call_args.kwargs['valid_counts'], counts)
                    scores = torch.einsum('qhd,kd->qhk', query.float(), k[ids[owned], 0].float()) / 8
                    oracle_lse = scores.masked_fill(~visible[:, None], -torch.inf).logsumexp(-1)
                    torch.testing.assert_close(lse, oracle_lse, rtol=0.001, atol=0.002)
                    assert (local_output[counts == 0] == 0).all()
                    finite = oracle_lse.isfinite()
                    lse_error = (lse[finite] - oracle_lse[finite]).abs().max().item() if finite.any() else 0.0
                    output_error = (output.float() - reference).abs().max().item()
                    print(f'GQA paging rank={rank} end={end} local_counts={counts.tolist()} '
                          f'max_abs_lse={lse_error:.6g} max_abs_output={output_error:.6g}', flush=True)
    finally:
        context.close()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires two CUDA GPUs')
@pytest.mark.parametrize('speculative', [False, True], ids=['prefix-reuse', 'draft-rollback'])
def test_gqa_dcp_scheduler_page_lifecycle(tmp_path, speculative):
    spawn_with_timeout(_scheduled_gqa_worker, args=(f'file://{tmp_path}/gqa_pages', speculative))
