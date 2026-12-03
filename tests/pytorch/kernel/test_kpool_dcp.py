# Copyright (c) OpenMMLab. All rights reserved.
"""Compare the GLM KPool cache and distributed selection to an unsharded request."""
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _check_selection(rank):
    from lmdeploy.pytorch.backends.cuda.attention.cp import get_dcp_manager
    from lmdeploy.pytorch.models.glm5_next import Glm5NextSparseAttention
    from lmdeploy.pytorch.nn.kpool import kpool_packed_cache_views

    device = torch.device('cuda', rank)
    manager = get_dcp_manager()
    manager.prepare_candidate_gather(512)
    query = torch.ones(1, 1, 32, 128, device=device, dtype=torch.bfloat16)
    weights = torch.ones(1, 1, 32, device=device)
    indexer = SimpleNamespace(cache_dtype=torch.bfloat16, project_query=lambda _: query,
                              project_head_gate=lambda _: weights, softmax_scale=1.)
    attention = SimpleNamespace(indexer=indexer, index_kpool=4, index_topk=2048)
    for length in (7, 8, 9, 127, 128, 129, 2051, 2052, 8195):
        groups, tail = divmod(length, 4)
        global_ids = torch.arange(groups, device=device)
        # Equal scores at the cutoff exercise the DCP1 lower-id tie rule.
        scores = (global_ids * 19 + 5) % 37
        pages = max((groups + 15) // 16, 1)
        table = torch.arange(pages - 1, -1, -1, device=device, dtype=torch.int32)[None]
        packed = torch.zeros(pages, 16, 1, 260, device=device, dtype=torch.uint8)
        keys, scales = kpool_packed_cache_views(packed, 128)
        local = scores[rank::2]
        slots = torch.arange(local.numel(), device=device)
        keys[table[0, slots // 16], slots % 16, 0] = local.to(keys.dtype)
        scales.fill_(1)
        metadata = SimpleNamespace(is_decoding=True, q_seqlens=torch.ones(1, device=device, dtype=torch.int32),
                                   kv_seqlens=torch.tensor([length], device=device), block_offsets=table)
        actual = Glm5NextSparseAttention._select_kpool_indices(attention, query, query, packed, metadata)
        selected = scores.argsort(descending=True, stable=True)[:512].sort().values
        tokens = (selected[:, None] * 4 + torch.arange(4, device=device)).flatten()
        tokens = torch.cat((tokens, torch.arange(groups * 4, groups * 4 + tail, device=device)))
        expected = torch.full_like(actual, -1)
        expected[0, :tokens.numel()] = tokens
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=f'rank={rank}, length={length}')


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


def _worker(rank, rendezvous, selection):
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, get_dist_manager

    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(minutes=4))
    context = DistContext.build(rank, DistConfig(tp=2, dcp=2))
    try:
        with get_dist_manager().context(context):
            (_check_selection if selection else _check_cache)(rank)
    finally:
        context.close()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires two CUDA devices')
@pytest.mark.parametrize('selection', [False, True], ids=['cache', 'topk'])
def test_kpool_dcp_against_unsharded_reference(tmp_path, selection):
    mp.spawn(_worker, args=((tmp_path / 'rendezvous').as_uri(), selection), nprocs=2)
