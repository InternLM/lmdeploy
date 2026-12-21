# Copyright (c) OpenMMLab. All rights reserved.
"""Compare the GLM KPool cache and distributed selection to an unsharded
request."""
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _check_selection(rank, token_topk=2048):
    from lmdeploy.pytorch.backends.cuda.kpool import prepare_kpool_selection
    from lmdeploy.pytorch.distributed import DefaultContext, get_dcp_world_rank, get_dist_manager
    from lmdeploy.pytorch.models.glm5_next import Glm5NextSparseAttention
    from lmdeploy.pytorch.nn.kpool import kpool_packed_cache_views

    device = torch.device('cuda', rank)
    group_topk = token_topk // 4
    size, local_rank = get_dcp_world_rank()
    prepare_kpool_selection(group_topk, device)
    group_id = rank // size if size > 1 else 0
    query = torch.ones(1, 1, 32, 128, device=device, dtype=torch.bfloat16)
    weights = torch.ones(1, 1, 32, device=device)

    def project_query(_):
        assert size > 1 or rank == 0, 'Only TP rank zero should score replicated pools'
        return query

    indexer = SimpleNamespace(cache_dtype=torch.bfloat16, project_query=project_query,
                              project_head_gate=lambda _: weights, softmax_scale=1.)
    attention = SimpleNamespace(indexer=indexer, index_kpool=4, index_topk=token_topk)
    for length in (7, 8, 9, 127, 128, 129, *range(token_topk, token_topk + 5), 4 * token_topk + 3):
        groups, tail = divmod(length, 4)
        global_ids = torch.arange(groups, device=device)
        # Equal scores at the cutoff exercise the DCP1 lower-id tie rule.
        scores = (global_ids * 19 + 5 + group_id * 11) % 37
        pages = max((groups + 15) // 16, 1)
        table = torch.arange(pages - 1, -1, -1, device=device, dtype=torch.int32)[None]
        packed = torch.zeros(pages, 16, 1, 260, device=device, dtype=torch.uint8)
        keys, scales = kpool_packed_cache_views(packed, 128)
        local = scores[local_rank::size]
        slots = torch.arange(local.numel(), device=device)
        keys[table[0, slots // 16], slots % 16, 0] = local.to(keys.dtype)
        scales.fill_(1)
        metadata = SimpleNamespace(is_decoding=True, q_seqlens=torch.ones(1, device=device, dtype=torch.int32),
                                   kv_seqlens=torch.tensor([length], device=device), block_offsets=table)
        actual = Glm5NextSparseAttention._select_kpool_indices(attention, query, query, packed, metadata)
        selected = scores.argsort(descending=True, stable=True)[:group_topk].sort().values
        tokens = (selected[:, None] * 4 + torch.arange(4, device=device)).flatten()
        tokens = torch.cat((tokens, torch.arange(groups * 4, groups * 4 + tail, device=device)))
        expected = torch.full_like(actual, -1)
        expected[0, :tokens.numel()] = tokens
        if size == 1:
            # The TP broadcast preserves the selector's unsorted pool order.
            torch.testing.assert_close(actual.sort().values, expected.sort().values, rtol=0, atol=0)
            continue
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=f'rank={rank}, length={length}')
        # The unsharded selector must choose the same multiset; only the order differs.
        unsharded = torch.zeros_like(packed)
        unsharded_keys, unsharded_scales = kpool_packed_cache_views(unsharded, 128)
        all_slots = torch.arange(groups, device=device)
        unsharded_keys[table[0, all_slots // 16], all_slots % 16, 0] = scores.to(unsharded_keys.dtype)
        unsharded_scales.fill_(1)
        with get_dist_manager().context(DefaultContext):
            plain = Glm5NextSparseAttention._select_kpool_indices(attention, query, query, unsharded, metadata)
        torch.testing.assert_close(plain.sort().values,
                                   actual.sort().values,
                                   rtol=0,
                                   atol=0,
                                   msg=f'unsharded set differs, rank={rank}, length={length}')


def _check_cache(rank):
    from lmdeploy.pytorch.backends.cuda.attention.default import TritonAttentionImpl, TritonAttentionMetadata

    device = torch.device('cuda', rank)
    impl = TritonAttentionImpl(num_heads=2, num_kv_heads=1, head_size=64, v_head_size=64,
                               sliding_window=(-1, -1), causal=True)
    table = torch.tensor([[2, 1], [3, 0]], dtype=torch.int32, device=device)
    cache = torch.full((4, 64, 1, 64), -1, device=device, dtype=torch.bfloat16)
    reference = cache.clone()
    starts = (0, 0)
    for ends in ((7, 4), (8, 6), (9, 7), (127, 125), (128, 126), (129, 127)):
        query_lengths = torch.tensor([e - s for s, e in zip(starts, ends)], device=device, dtype=torch.int32)
        positions = [torch.arange(s, e, device=device) for s, e in zip(starts, ends)]
        values = torch.cat([pos + 200 * req for req, pos in enumerate(positions)]).to(cache.dtype)
        states = values[:, None, None].expand(-1, 1, 64).contiguous()
        meta = TritonAttentionMetadata(False, table, q_start_loc=query_lengths.cumsum(0) - query_lengths,
                                       q_seqlens=query_lengths, kv_seqlens=torch.tensor(ends, device=device))
        meta.dcp_interleave = 4
        impl._fill_kv_cache_impl(states, states, cache, cache, meta, int(query_lengths.max()))
        for req, positions_for_request in enumerate(positions):
            owned = positions_for_request[(positions_for_request // 4) % 2 == rank]
            local = (owned // 8) * 4 + owned % 4
            reference[table[req, local // 64], local % 64] = (owned + 200 * req).to(cache.dtype)[:, None, None]
        torch.testing.assert_close(cache, reference, rtol=0, atol=0, msg=f'rank={rank}, lengths={ends}')
        starts = ends



def _check_chunked_decode(rank):
    from lmdeploy.pytorch.backends.cuda import kpool
    from lmdeploy.pytorch.backends.cuda.attention.cp import get_dcp_manager
    from lmdeploy.pytorch.nn.kpool import kpool_packed_cache_views

    kpool.prepare_kpool_selection(512, torch.device('cuda', rank))
    # A 1 MiB budget splits three MTP3 requests across chunks, including a short final chunk.
    rows = 12
    table = torch.zeros(rows, 3072, device='cuda', dtype=torch.int32)
    packed = torch.zeros(1, 16, 1, 260, device='cuda', dtype=torch.uint8)
    keys, scales = kpool_packed_cache_views(packed, 128)
    keys.fill_(1)
    scales.fill_(1)
    query = torch.ones(rows, 32, 128, device='cuda', dtype=torch.bfloat16)
    weights = torch.ones(rows, 32, device='cuda')
    groups = torch.tensor([0, 1, 2, 3, 511, 512, 513, 1025, 17, 18, 19, 20], device='cuda', dtype=torch.int32)
    lengths = (groups + 1 - rank) // 2

    def select():
        return kpool.kpool_select_paged_cuda(query, weights, packed, lengths, table, group_topk=512,
                                             dcp_manager=get_dcp_manager())

    score = kpool.kpool_score_paged_cuda

    def bounded_score(*args, **kwargs):
        logits = score(*args, **kwargs)
        assert logits.nbytes <= 1 << 20
        return logits

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kpool._envs, 'dsa_indexer_max_logits_mb', 1)
        patch.setattr(kpool, 'kpool_score_paged_cuda', bounded_score)
        select()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = select()
    # Equal scores select the lowest global pool IDs. Replay changes padding and shard lengths.
    ids = torch.arange(512, device='cuda', dtype=torch.int32)
    for counts in (groups, groups.flip(0)):
        lengths.copy_((counts + 1 - rank) // 2)
        graph.replay()
        torch.testing.assert_close(actual, torch.where(ids < counts[:, None], ids, -1))


def _check_prefill_selection(rank):
    from lmdeploy.pytorch.backends.cuda.attention.cp import get_dcp_manager
    from lmdeploy.pytorch.backends.cuda.kpool import (
        kpool_prefill_metadata_cuda,
        kpool_select_prefill_cuda,
        prepare_kpool_selection,
    )
    from lmdeploy.pytorch.nn.kpool import kpool_packed_cache_views

    prepare_kpool_selection(512, torch.device('cuda', rank))
    manager = get_dcp_manager()
    lengths, chunks = (2061, 131), (3, 2)
    table = torch.arange(34, device='cuda', dtype=torch.int32).flip(0).view(2, 17)
    q = torch.tensor(chunks, device='cuda', dtype=torch.int32)
    kv = torch.tensor(lengths, device='cuda', dtype=torch.int32)
    metadata = kpool_prefill_metadata_cuda(q, kv, table, sum(chunks), 4, page_size=16)
    for dtype in (torch.bfloat16, torch.float8_e4m3fn):
        packed = torch.zeros(34, 16, 1, 128 * dtype.itemsize + 4, device='cuda', dtype=torch.uint8)
        keys, scales = kpool_packed_cache_views(packed, 128)
        scales.fill_(1)
        expected = []
        for req, (length, chunk) in enumerate(zip(lengths, chunks)):
            scores = (torch.arange(length // 4, device='cuda') * 3 + req) % 11
            local = scores[rank::2]
            slots = torch.arange(local.numel(), device='cuda')
            # Write raw bytes because CUDA advanced indexing does not support every FP8 operation.
            values = local[:, None].expand(-1, 128).contiguous().to(dtype).view(torch.uint8)
            keys.view(torch.uint8)[table[req, slots // 16], slots % 16] = values
            for end in range(length - chunk + 1, length + 1):
                selected = scores[:end // 4].argsort(descending=True, stable=True)[:512].sort().values
                expected.append(torch.nn.functional.pad(selected.to(torch.int32),
                                                        (0, 512 - selected.numel()), value=-1))
        query = torch.ones(sum(chunks), 32, 128, device='cuda', dtype=torch.bfloat16).to(dtype)
        gates = torch.ones(sum(chunks), 32, device='cuda')
        ids = kpool_select_prefill_cuda(query, gates, packed, q, kv, table, sum(lengths), 4, 2048,
                                        return_groups=True, metadata=metadata, dcp_manager=manager)
        torch.testing.assert_close(ids, torch.stack(expected), rtol=0, atol=0)


def _check_dense_mha(impl, meta, key, pages, latent):
    from lmdeploy.pytorch.models.glm5_next import Glm5NextSparseAttention
    from lmdeploy.pytorch.nn.attention import FlashAttention
    from lmdeploy.pytorch.nn.linear import build_colwise_linear

    proj = build_colwise_linear(512, 64 * 512, bias=False, dtype=key.dtype, device=key.device, is_tp=True)
    proj.weight.normal_(std=0.02)
    heads = proj.weight.size(0) // 512
    query = torch.randn(len(key), heads, 256, dtype=key.dtype, device=key.device)
    flash = FlashAttention(64, 256, causal=True)
    layer = SimpleNamespace(attn_fwd=impl, prefill_attn_fwd=flash, kv_b_proj=proj, kv_lora_rank=512,
                            qk_nope_head_dim=256, v_head_dim=256)
    # The reference projects all heads from the unsharded cache in one call.
    k, v = proj(latent.flatten(0, 1)).view(-1, heads, 512).chunk(2, -1)
    expected = flash(query, k, v, meta.q_start_loc, meta.q_seqlens, meta.kv_start_loc, meta.kv_seqlens)
    assert 0 < meta.dcp_mha_heads_per_chunk < heads
    groups = []
    flash.register_forward_pre_hook(lambda _, args: groups.append(args[0].size(1)))
    actual = Glm5NextSparseAttention._forward_prefill_mha(layer, query, key, (pages, pages), meta, heads)
    assert sum(groups) == heads and max(groups) <= meta.dcp_mha_heads_per_chunk
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def _check_prefix(rank, override_topk=None):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from lmdeploy.pytorch.backends.cp_utils import update_dcp_metadata
    from lmdeploy.pytorch.backends.cuda.attention.default import TritonAttentionMetadata
    from lmdeploy.pytorch.backends.cuda.attention.mla import FlashMLAImpl
    from lmdeploy.pytorch.config import ModelConfig
    from lmdeploy.pytorch.distributed import DefaultContext, get_dist_manager

    def make_impl():
        return FlashMLAImpl(num_heads=4, num_kv_heads=1, head_size=512, v_head_size=512)

    distributed = make_impl()
    with get_dist_manager().context(DefaultContext):
        single = make_impl()
    with TemporaryDirectory() as checkpoint:
        Path(checkpoint, 'config.json').write_text(
            '{"model_type":"glm5_next","text_config":{"num_hidden_layers":4,"index_kpool":4,"index_topk":2048}}')
        config = ModelConfig.from_pretrained(checkpoint, dtype='bfloat16',
                                             dist_config=get_dist_manager().current_context().dist_config,
                                             hf_overrides={'text_config': {'index_topk': override_topk}}
                                             if override_topk is not None else None)
    chunks = [(7, 3), (129, 65), (132, 127), (2047, 127), (2048, 128)]
    if override_topk is not None:
        # The override keeps this prefix on the dense path past the checkpoint's original cutoff.
        chunks.append((2050, 130))
    for dtype in (torch.bfloat16, torch.float8_e4m3fn):
        config.mla_kv_cache_dtype = 'fp8_ds_mla' if dtype == torch.float8_e4m3fn else 'bfloat16'
        width = 656 if config.use_mla_fp8_cache else 512
        pages = torch.zeros(66, 64, 1, width, device='cuda', dtype=dtype)
        reference = torch.zeros_like(pages)
        table = torch.arange(66, device='cuda', dtype=torch.int32).view(33, 2).T.flip(1).contiguous()
        start = (0, 0)
        for end in chunks:
            q = torch.tensor([e - s for e, s in zip(end, start)], device='cuda', dtype=torch.int32)
            kv = torch.tensor(end, device='cuda', dtype=torch.int32)
            cu_q = torch.nn.functional.pad(q.cumsum(0, dtype=torch.int32), (1, 0))
            cu_k = torch.nn.functional.pad(kv.cumsum(0, dtype=torch.int32), (1, 0))
            meta = TritonAttentionMetadata(False, table, q_start_loc=cu_q[:-1], q_seqlens=q,
                                           kv_start_loc=cu_k[:-1], kv_seqlens=kv, kv_flatten_size=sum(end),
                                           cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_kv_seqlen=max(end))
            torch.manual_seed(sum(end))
            key = torch.randn(sum(end) - sum(start), 1, 512, device='cuda', dtype=torch.bfloat16)
            cache = SimpleNamespace(block_size=64, max_batches=2, max_prefill_token_num=max(64, len(key)))
            step = SimpleNamespace(input_ids=key[:, 0, 0], model_config=config, cache_config=cache)
            with get_dist_manager().context(DefaultContext):
                update_dcp_metadata(meta, step)
                expected = single.fill_and_flatten_latent_kv_cache(key, reference, meta)
            update_dcp_metadata(meta, step)
            actual = distributed.fill_and_flatten_latent_kv_cache(key, pages, meta)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if end == (2048, 128) and override_topk is None:
                _check_dense_mha(distributed, meta, key, pages, expected)
            start = end


def _check_draft(rank):
    from lmdeploy.pytorch.backends.cuda.kpool import kpool_gather_token_tail_cuda, kpool_write_token_cache_cuda

    table = torch.tensor([[2, 1], [3, 0]], dtype=torch.int32, device='cuda')
    cache = torch.full((4, 64, 2, 128), -1, dtype=torch.bfloat16, device='cuda')
    # Start each verification at the accepted prefix and overwrite the rejected suffix.
    history = cache.new_zeros(len(table), table.size(1) * cache.size(1) * 2)
    for start, end, shift in [((0, 0), (130, 7), 0), ((128, 6), (131, 9), 48),
                              ((129, 8), (133, 12), 96), ((131, 9), (135, 13), 112)]:
        q = torch.tensor([e - s for e, s in zip(end, start)], dtype=torch.int32, device='cuda')
        kv = torch.tensor(end, dtype=torch.int32, device='cuda')
        cu = torch.nn.functional.pad(q.cumsum(0, dtype=torch.int32), (1, 0))
        offsets = torch.cat([torch.arange(s, e, device='cuda') for s, e in zip(start, end)])
        key = (offsets + shift).to(cache.dtype)[:, None].expand(-1, 128).contiguous()
        kpool_write_token_cache_cuda(cache, key, -key, table, q, kv, cu, pool_size=4)
        tail, scores, _ = kpool_gather_token_tail_cuda(cache, table, torch.ones_like(q), kv + 1, 4)
        for req, length in enumerate(end):
            begin = start[req]
            history[req][begin:length] = torch.arange(begin, length, device='cuda') + shift
            pos = torch.arange(length, device='cuda')
            owned = pos[(pos // 4) % 2 == rank]
            local = torch.arange(owned.numel(), device='cuda')
            rows = cache[table[req, local // 64], local % 64]
            expected_k = history[req][owned, None].expand(-1, 128)
            torch.testing.assert_close(rows[:, 0], expected_k, rtol=0, atol=0)
            torch.testing.assert_close(rows[:, 1], -expected_k, rtol=0, atol=0)
            expected = torch.zeros_like(tail[req])
            for slot in range(length % 4):
                pos = length // 4 * 4 + slot
                if pos // 4 % 2 == rank:
                    expected[slot] = history[req][pos]
            torch.testing.assert_close(tail[req], expected, rtol=0, atol=0)
            torch.testing.assert_close(scores[req], -expected, rtol=0, atol=0)



def _check_pool_writes(rank):
    from functools import partial

    from lmdeploy.pytorch.distributed import DefaultContext, get_dist_manager
    from lmdeploy.pytorch.models.glm5_next import Glm5NextSparseAttention
    from lmdeploy.pytorch.nn.kpool import kpool_packed_cache_views

    distributed = get_dist_manager().current_context()
    table = torch.tensor([[2, 0, 1], [5, 3, 4]], dtype=torch.int32, device='cuda')
    state_ids = torch.tensor([1, 0], device='cuda')
    torch.manual_seed(42)
    ape = torch.randn(4, 128, device='cuda')
    for dtype in (torch.float8_e4m3fn, torch.bfloat16):
        def make_layer():
            cache = torch.full((6, 16, 1, 128 * dtype.itemsize + 4), 123, device='cuda', dtype=torch.uint8)
            ring = tuple(torch.zeros(2, 7, 128, device='cuda', dtype=torch.bfloat16) for _ in range(2))
            indexer = SimpleNamespace(project_key=lambda x: x[..., :128], project_compress_score=lambda x: x[..., 128:],
                                      index_kpool_compress_ape=ape, scale_fmt=None, get_block_cache=lambda: cache)
            layer = SimpleNamespace(indexer=indexer, index_kpool=4)
            layer._write_kpool_prefill_pools = partial(Glm5NextSparseAttention._write_kpool_prefill_pools, layer)
            return layer, cache, ring

        sharded, full = make_layer(), make_layer()
        for start, end, decode in [((0, 0), (123, 61), False), ((123, 61), (126, 64), True),
                                   ((124, 63), (128, 67), True), ((126, 64), (130, 68), True),
                                   ((130, 68), (134, 71), False)]:
            q = torch.tensor([e - s for e, s in zip(end, start)], device='cuda', dtype=torch.int32)
            meta = SimpleNamespace(is_decoding=decode, q_seqlens=q, kv_seqlens=torch.tensor(end, device='cuda'),
                                   cu_seqlens_q=torch.nn.functional.pad(q.cumsum(0, dtype=torch.int32), (1, 0)),
                                   block_offsets=table)
            hidden = torch.randn(1, sum(end) - sum(start), 256, device='cuda', dtype=torch.bfloat16)
            for ctx, (layer, _, ring) in [(distributed, sharded), (DefaultContext, full)]:
                with get_dist_manager().context(ctx):
                    Glm5NextSparseAttention._update_kpool_cache(layer, hidden, ring, state_ids, meta)
            expected_cache = torch.full_like(sharded[1], 123)
            expected_fields = kpool_packed_cache_views(expected_cache, 128)
            full_fields = kpool_packed_cache_views(full[1], 128)
            for expected_field, full_field in zip(expected_fields, full_fields):
                for req, length in enumerate(end):
                    groups = torch.arange(rank, length // 4, 2, device='cuda')
                    local = groups // 2
                    expected_field.view(torch.uint8)[table[req, local // 16], local % 16] = (
                        full_field.view(torch.uint8)[table[req, groups // 16], groups % 16])
            torch.testing.assert_close(sharded[1], expected_cache, rtol=0, atol=0)
            for actual_ring, expected_ring in zip(sharded[2], full[2]):
                torch.testing.assert_close(actual_ring, expected_ring, rtol=0, atol=0)



def _check_graph(rank, *, fp8=False, q_len=3):
    from lmdeploy.pytorch.backends.cuda.attention.default import TritonAttentionMetadata
    from lmdeploy.pytorch.backends.cuda.attention.sparse_mla import FlashMLASparseImpl

    impl = FlashMLASparseImpl(mla_index_topk=2048, mla_index_tail=3, num_heads=4, num_kv_heads=1,
                              head_size=512, v_head_size=512, scale=512**-0.5)
    torch.manual_seed(15)
    source = torch.randn(2056, 512, device='cuda', dtype=torch.bfloat16)
    table = torch.arange(17, device='cuda', dtype=torch.int32).flip(0)[None]
    cache = torch.zeros(17, 64, 1, 512, device='cuda', dtype=torch.bfloat16)
    pos = torch.arange(len(source), device='cuda')
    owned = pos[(pos // 4) % 2 == rank]
    local = owned // 8 * 4 + owned % 4
    cache[table[0, local // 64], local % 64, 0] = source[owned]
    if fp8:
        from lmdeploy.pytorch.distributed import DefaultContext, get_dist_manager

        raw = source
        num_tokens = len(raw)
        torch_length = torch.tensor([num_tokens], dtype=torch.int32, device='cuda')
        starts = torch.zeros_like(torch_length)
        cu = torch.cat((starts, torch_length))
        prefill = TritonAttentionMetadata(False, table, q_start_loc=starts, q_seqlens=torch_length,
                                          kv_start_loc=starts, kv_seqlens=torch_length, cu_seqlens_q=cu,
                                          cu_seqlens_k=cu, kv_flatten_size=num_tokens, dcp_interleave=4)
        cache = torch.zeros(17, 64, 1, 656, device='cuda', dtype=torch.float8_e4m3fn)
        impl._fill_kv_cache_impl(raw[:, None], raw[:, None], cache, cache[..., :0], prefill, num_tokens)
        with get_dist_manager().context(DefaultContext):
            single = FlashMLASparseImpl(mla_index_topk=2048, mla_index_tail=3, num_heads=4, num_kv_heads=1,
                                        head_size=512, v_head_size=512)
            prefill.block_offsets = torch.arange(33, dtype=torch.int32, device='cuda')[None]
            ref_cache = torch.zeros(33, 64, 1, 656, device='cuda', dtype=torch.float8_e4m3fn)
            source = single.fill_and_flatten_latent_kv_cache(raw[:, None], ref_cache, prefill)[:, 0]
    query = torch.randn(q_len, 4, 512, device='cuda', dtype=torch.bfloat16) + rank * 0.125
    ids = torch.full((q_len, 2051), -1, device='cuda', dtype=torch.int32)
    meta = TritonAttentionMetadata(True, table, q_seqlens=torch.tensor([q_len], device='cuda'),
                                   kv_seqlens=torch.tensor([q_len], dtype=torch.int32, device='cuda'), dcp_interleave=4,
                                   dcp_local_kv_seqlens=torch.zeros(1, dtype=torch.int32, device='cuda'))
    if fp8:
        import flash_mla
        meta.tile_scheduler_metadata, meta.num_splits = flash_mla.get_mla_metadata()

    def prepare(length):
        meta.kv_seqlens.fill_(length)
        meta.dcp_local_kv_seqlens.fill_(length // 8 * 4 + min(max(length % 8 - rank * 4, 0), 4))
        ids.fill_(-1)
        refs = []
        for row, end in enumerate(range(length - q_len + 1, length + 1)):
            # Keep the most recent 512 closed pools and all live tail tokens.
            start = max(0, end // 4 - 512) * 4
            ids[row, :end - start] = pos[start:end]
            keys = source[start:end].float()
            weights = (query[row].float() @ keys.T * impl.scale).softmax(dim=-1)
            refs.append(weights @ keys)
        return torch.stack(refs)

    def forward():
        return impl._forward_decoding(query, cache, meta, nsa_indices=ids)

    prepare(129)
    forward()
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward()
    for length in (q_len, 129, 2052, 2054, 9):
        expected = prepare(length)
        graph.replay()
        torch.testing.assert_close(captured.float(), expected, rtol=0.025, atol=0.015)



def _check_sparse_prefill(rank, *, fp8=False):
    from lmdeploy.pytorch.backends.cp_utils import update_dcp_metadata
    from lmdeploy.pytorch.backends.cuda.attention.default import TritonAttentionMetadata
    from lmdeploy.pytorch.backends.cuda.attention.sparse_mla import FlashMLASparseImpl

    torch.manual_seed(73)
    impl = FlashMLASparseImpl(mla_index_topk=2048, mla_index_tail=3, num_heads=4, num_kv_heads=1,
                              head_size=512, v_head_size=512, scale=512**-0.5)
    cfg = SimpleNamespace(use_flash_mla=True, head_dim=512, mla_index_topk=None, kpool_topk=2048,
                          dcp_interleave=4, use_mla_fp8_cache=fp8)
    table = torch.arange(34, device='cuda', dtype=torch.int32).flip(0).view(2, 17)
    cache = torch.zeros(34, 64, 1, 656 if fp8 else 512, device='cuda',
                        dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16)
    v_cache = cache[..., :0] if fp8 else cache
    previous, lengths = (2050, 127), (2054, 129)
    keys = [torch.randn(n, 1, 512, device='cuda', dtype=torch.bfloat16) for n in lengths]

    def metadata(new, ends):
        q = torch.tensor(new, device='cuda', dtype=torch.int32)
        kv = torch.tensor(ends, device='cuda', dtype=torch.int32)
        cu_q = torch.nn.functional.pad(q.cumsum(0, dtype=torch.int32), (1, 0))
        cu_k = torch.nn.functional.pad(kv.cumsum(0, dtype=torch.int32), (1, 0))
        meta = TritonAttentionMetadata(False, table, q_start_loc=cu_q[:-1], q_seqlens=q, kv_start_loc=cu_k[:-1],
                                       kv_seqlens=kv, kv_flatten_size=sum(ends), cu_seqlens_q=cu_q,
                                       cu_seqlens_k=cu_k, max_kv_seqlen=max(ends), max_q_seqlen=max(new))
        step = SimpleNamespace(input_ids=torch.empty(sum(new), device='cuda'), model_config=cfg,
                               cache_config=SimpleNamespace(block_size=64))
        update_dcp_metadata(meta, step)
        return meta

    history = torch.cat([k[:n] for k, n in zip(keys, previous)])
    # The first 2,050 tokens still fit in 512 closed pools and a two-token tail.
    columns = torch.arange(2051, device='cuda', dtype=torch.int32)
    ends = torch.cat([torch.arange(n, device='cuda') for n in previous])
    causal = torch.where(columns <= ends[:, None], columns, -1)
    cold_query = history.expand(-1, 4, -1).contiguous()
    cold = impl.forward(cold_query, history, history, cache, v_cache, metadata(previous, previous), nsa_indices=causal)
    x = keys[0][:previous[0], 0].float()
    weights = (x[-1] @ x.T * impl.scale).softmax(-1)
    torch.testing.assert_close(cold[previous[0] - 1, 0].float(), weights @ x, rtol=0.025, atol=0.015)
    qlens = [e - p for e, p in zip(lengths, previous)]
    query = torch.randn(sum(qlens), 4, 512, device='cuda', dtype=torch.bfloat16) + rank * 0.125
    current = torch.cat([k[n:] for k, n in zip(keys, previous)])
    indices = torch.full((sum(qlens), 2051), -1, dtype=torch.int32, device='cuda')
    expected = []
    for req, (start, stop) in enumerate(zip(previous, lengths)):
        reference = keys[req][:, 0].float()
        if fp8:
            # Only history is read back from FP8. Reproduce its per-128-element UE8M0 scaling independently.
            latent = reference[:start].unflatten(-1, (4, 128))
            scales = (latent.abs().amax(-1, keepdim=True).clamp_min(1e-6) / 448).log2().ceil().exp2()
            reference[:start] = ((latent / scales).to(torch.float8_e4m3fn).float() * scales).flatten(-2)
        for end in range(start + 1, stop + 1):
            groups = end // 4
            ids = torch.cat((torch.arange(min(groups, 512) * 4, device='cuda'),
                             torch.arange(groups * 4, end, device='cuda')))
            row = len(expected)
            indices[row, :len(ids)] = ids
            if fp8:
                # Focus one head on history and one on the current chunk to expose incorrect rounding.
                query[row, 0] = keys[req][0, 0]
                query[row, 1] = current[row, 0]
            selected = reference[ids]
            weights = (query[row].float() @ selected.T * impl.scale).softmax(-1)
            expected.append(weights @ selected)
    actual = impl.forward(query, current, current, cache, v_cache, metadata(qlens, lengths), nsa_indices=indices)
    torch.testing.assert_close(actual.float(), torch.stack(expected), rtol=0.025, atol=0.015)


def _worker(rank, rendezvous, case, tp=2, dcp=2):
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, get_dist_manager

    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', init_method=rendezvous, rank=rank, world_size=tp, timeout=timedelta(minutes=4))
    context = DistContext.build(rank, DistConfig(tp=tp, dcp=dcp))
    try:
        with get_dist_manager().context(context):
            checks = {'cache': _check_cache, 'topk': _check_selection,
                      'topk_8192': lambda rank: _check_selection(rank, 8192), 'prefill_topk': _check_prefill_selection,
                      'prefix': _check_prefix, 'prefix_override': lambda rank: _check_prefix(rank, 8192),
                      'draft': _check_draft, 'pool_writes': _check_pool_writes,
                      'chunked_decode': _check_chunked_decode,
                      'graph': _check_graph, 'fp8_graph': lambda rank: _check_graph(rank, fp8=True),
                      'mtp3_graph': lambda rank: _check_graph(rank, q_len=4),
                      'mtp3_fp8_graph': lambda rank: _check_graph(rank, fp8=True, q_len=4),
                      'sparse_prefill': _check_sparse_prefill,
                      'fp8_sparse_prefill': lambda rank: _check_sparse_prefill(rank, fp8=True)}
            checks[case](rank)
    finally:
        context.close()
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires the CUDA KPool backend')
def test_cuda_kpool_rejects_unsupported_selection_width():
    from lmdeploy.pytorch.models.glm5_next import Glm5NextSparseAttention

    # 4,096 tokens form 1,024 pools. The CUDA selector has no specialization for this width.
    config = SimpleNamespace(index_topk=4096, index_kpool=4)
    with pytest.raises(ValueError, match='index_topk.*1024 pools'):
        Glm5NextSparseAttention(config, layer_idx=0, device=torch.device('cuda'))


@pytest.mark.skipif(torch.cuda.device_count() < 2 or any(torch.cuda.get_device_capability(i)[0] != 9 for i in (0, 1)),
                    reason='requires two Hopper CUDA devices')
@pytest.mark.parametrize('case', ['cache', 'topk', 'topk_8192', 'prefill_topk', 'prefix', 'prefix_override',
                                  'draft', 'pool_writes',
                                  'chunked_decode', 'graph', 'fp8_graph', 'mtp3_graph', 'mtp3_fp8_graph',
                                  'sparse_prefill', 'fp8_sparse_prefill'])
def test_kpool_dcp_against_unsharded_reference(tmp_path, case):
    mp.spawn(_worker, args=((tmp_path / 'rendezvous').as_uri(), case), nprocs=2)


@pytest.mark.skipif(torch.cuda.device_count() < 4 or any(torch.cuda.get_device_capability(i)[0] != 9 for i in range(4)),
                    reason='requires four Hopper CUDA devices')
@pytest.mark.parametrize('dcp', [1, 2, 4])
def test_distributed_kpool_selection(tmp_path, dcp):
    mp.spawn(_worker, args=((tmp_path / 'rendezvous').as_uri(), 'topk', 4, dcp), nprocs=4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires a CUDA device')
@pytest.mark.parametrize('dcp', [2, 4])
def test_graph_common_inputs_dcp_interleave(dcp):
    """MTP3 replay uses global offsets but rank-local KV lengths, including
    padded requests."""
    from lmdeploy.pytorch.backends.cp_utils import get_dcp_local_seq_lens
    from lmdeploy.pytorch.kernels.cuda.step_metadata.fill_graph_common_inputs import fill_graph_common_inputs

    q_len, max_batch = 4, 8
    kv = torch.tensor([4, 5, 127, 128, 129, 2049], device='cuda', dtype=torch.int32)
    q = torch.full_like(kv, q_len)
    starts = torch.arange(len(kv), device='cuda', dtype=torch.int32) * q_len
    ids = torch.arange(len(kv) * q_len, device='cuda')
    table = kv.new_zeros(len(kv), 17)
    graph_ids = ids.new_empty(1, max_batch * q_len)
    lengths = kv.new_empty(3, max_batch)
    cu = kv.new_empty(2, max_batch + 1)
    local = kv.new_empty(max_batch)
    padded = torch.nn.functional.pad(kv, (0, max_batch - len(kv)), value=q_len)
    for rank in range(dcp):
        local.fill_(-1)
        fill_graph_common_inputs(ids, ids, table, starts, q, kv, graph_ids, torch.empty_like(graph_ids),
                                 kv.new_empty(max_batch, 17), lengths, cu, q_len, dcp_local_kv_seqlens=local,
                                 dcp_size=dcp, dcp_rank=rank, dcp_interleave=4)
        expected = get_dcp_local_seq_lens(padded, (dcp, rank), 4)
        torch.testing.assert_close(local, expected, rtol=0, atol=0)
        torch.testing.assert_close(lengths[2], padded, rtol=0, atol=0)
        torch.testing.assert_close(cu[1, 1:], padded.cumsum(0, dtype=cu.dtype), rtol=0, atol=0)
