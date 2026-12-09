# Copyright (c) OpenMMLab. All rights reserved.
"""Compare DCP and unsharded Dense MLA decode in two DP replicas."""
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from tests.pytorch.distributed_test_utils import spawn_with_timeout


def _check_decode(context, device):
    from lmdeploy.pytorch.backends.cp_utils import get_dcp_local_seq_lens
    from lmdeploy.pytorch.backends.cuda.attention.default import TritonAttentionMetadata
    from lmdeploy.pytorch.backends.cuda.attention.mla import FlashMLAImpl, update_flash_mla_metadata

    dcp = context.dist_config.dcp
    shard = context.dcp_group.rank
    num_heads, head_dim, value_dim = 8, 576, 512
    scale = head_dim**-0.5
    impl = FlashMLAImpl(num_heads=num_heads, head_size=head_dim, num_kv_heads=1, v_head_size=value_dim, scale=scale)
    # KV is shared within one replica. Each rank has its own query heads.
    keys_rng = torch.Generator(device=device).manual_seed(5230 + context.dp_rank)
    query_rng = torch.Generator(device=device).manual_seed(4952 + context.rank)
    keys = torch.randn(4, head_dim, device=device, dtype=torch.bfloat16, generator=keys_rng)
    pages = torch.zeros((1, 1), dtype=torch.int32, device=device)
    # The first query sees two KV tokens on replica 0 and just its own token on replica 1.
    history = int(context.dp_rank == 0)
    for query_len in (1, 3):
        end = history + query_len
        local_keys = keys[shard:end:dcp]
        cache = keys.new_full((1, 64, 1, head_dim), 7)
        cache[0, :len(local_keys), 0] = local_keys
        lengths = pages.new_tensor([end])
        metadata = TritonAttentionMetadata(
            is_decoding=True, block_offsets=pages, q_seqlens=pages.new_tensor([query_len]),
            kv_seqlens=lengths, dcp_local_kv_seqlens=get_dcp_local_seq_lens(lengths, (dcp, shard)))
        update_flash_mla_metadata(metadata, num_heads, query_len, is_fp8_kvcache=False, index_topk=None)
        query = torch.randn(query_len, num_heads, head_dim, device=device, dtype=keys.dtype, generator=query_rng)
        actual = impl._forward_decoding(query, cache, metadata)

        # Use global token positions, independently of DCP length and merge helpers.
        scores = (query.float() @ keys[:end].float().T) * scale
        visible = torch.arange(end, device=device) <= (history + torch.arange(query_len, device=device))[:, None]
        probs = scores.masked_fill(~visible[:, None, :], -torch.inf).softmax(-1)
        expected = probs @ keys[:end, :value_dim].float()
        torch.testing.assert_close(actual.float(), expected, rtol=0.02, atol=0.02)


def _mla_worker(rank, rendezvous, dcp):
    from lmdeploy.pytorch.config import DistConfig
    from lmdeploy.pytorch.distributed import DistContext, get_dist_manager

    world_size = 2 * dcp
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', init_method=rendezvous, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=120))
    config = DistConfig(tp=world_size, dp=2, ep=world_size, dcp=dcp, dp_rank=rank // dcp)
    context = DistContext.build(rank, config)
    try:
        with torch.inference_mode(), get_dist_manager().context(context):
            _check_decode(context, device)
    finally:
        context.close()
        dist.destroy_process_group()


@pytest.mark.parametrize('dcp', [2, 4])
def test_dense_mla_short_decode_under_dp_ep(tmp_path, dcp):
    if torch.cuda.device_count() < 2 * dcp:
        pytest.skip(f'requires {2 * dcp} CUDA GPUs')
    pytest.importorskip('flash_mla')
    if any(torch.cuda.get_device_capability(i)[0] < 9 for i in range(2 * dcp)):
        pytest.skip('requires CUDA devices supported by FlashMLA')
    spawn_with_timeout(_mla_worker, args=(f'file://{tmp_path}/mla', dcp), nprocs=2 * dcp, timeout=240)
