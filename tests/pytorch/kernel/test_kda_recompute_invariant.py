"""Exact recompute restores the arithmetic used for generated history."""

import pytest
import torch


@pytest.mark.parametrize(
    'prefix,generated,checkpoint',
    [
        (1280, 64, 1024),
        (1280, 128, 1344),
        (1280, 64, 1344),
        (0, 64, 64),
        (1279, 65, None),
        (1280, 1024, 2048),
    ],
)
def test_kda_recompute_matches_original_recurrence(prefix, generated, checkpoint):
    from lmdeploy.pytorch.backends.cuda.kda import CudaKdaImpl, _configure_invariant_kda_kernels
    from lmdeploy.pytorch.kernels.cuda.indexed_chunk_gated_delta import indexed_chunk_kda, indexed_kda_recompute

    _configure_invariant_kda_kernels()
    impl = CudaKdaImpl()
    torch.manual_seed(31)
    dim, heads = 128, 2
    length = prefix + generated
    inputs = [torch.randn(1, length, heads, dim, device='cuda', dtype=torch.bfloat16) * 0.2 for _ in range(4)]
    inputs.append(torch.randn(1, length, heads, device='cuda', dtype=torch.bfloat16))
    pool = torch.zeros(7, heads, dim, dim, device='cuda', dtype=torch.float32)
    if not prefix:
        pool[1].normal_(std=0.01)
    actual_pool = pool.clone()
    source = 1 if not prefix else 0
    def ids(n):
        return torch.tensor([n], device='cuda', dtype=torch.int64)
    a = torch.zeros(heads, device='cuda')
    b = torch.zeros(heads * dim, device='cuda')
    args = dict(A_log=a, dt_bias=b, lower_bound=-5.0)

    def sliced(start, end):
        return [x[:, start:end].contiguous() for x in inputs]

    pieces = []
    if prefix:
        cpids = ids(4 if checkpoint is not None and checkpoint <= prefix else -1)
        y = indexed_chunk_kda(
            *sliced(0, prefix),
            pool,
            ids(source),
            ids(5),
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            state_v_first=True,
            checkpoint_ids=cpids,
            checkpoint_offsets=ids(checkpoint or 0),
            **args,
        )
        pieces.append(y)
        source = 5
    for token in range(prefix, length):
        y, _ = impl._decode_recurrent(
            *sliced(token, token + 1),
            initial_state=pool,
            state_indices=ids(source),
            output_state_indices=ids(5).view(1, 1),
            **args,
        )
        pieces.append(y)
        source = 5
        if token + 1 == checkpoint:
            pool[4].copy_(pool[5])
    expected = torch.cat(pieces, dim=1)
    actual = indexed_kda_recompute(
        *inputs,
        actual_pool,
        ids(1 if not prefix else 0),
        ids(5),
        query_lengths=(length,),
        prefix_lengths=(prefix,),
        checkpoint_ids=ids(4) if checkpoint else None,
        checkpoint_offsets=ids(checkpoint) if checkpoint else None,
        **args,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_pool[5], pool[5], rtol=0, atol=0)
    if checkpoint:
        torch.testing.assert_close(actual_pool[4], pool[4], rtol=0, atol=0)
    torch.testing.assert_close(actual_pool[:2], pool[:2], rtol=0, atol=0)
    assert not actual_pool[2:4].count_nonzero()


@pytest.mark.parametrize('checkpoint', [48, 64, 81])
def test_two_turn_chunk_decode_chunk_replay(checkpoint):
    from lmdeploy.pytorch.backends.cuda.kda import CudaKdaImpl, _configure_invariant_kda_kernels
    from lmdeploy.pytorch.kernels.cuda.indexed_chunk_gated_delta import indexed_chunk_kda, indexed_kda_recompute

    _configure_invariant_kda_kernels()
    impl = CudaKdaImpl()
    torch.manual_seed(701)
    heads, dim = 2, 128
    data = [torch.randn(1, 81, heads, dim, device='cuda', dtype=torch.bfloat16) * .2 for _ in range(4)]
    data.append(torch.randn(1, 81, heads, device='cuda', dtype=torch.bfloat16))
    hot = torch.zeros(4, heads, dim, dim, device='cuda')
    cold = hot.clone()
    src, dst, cp, pos = (torch.tensor([n], device='cuda') for n in (0, 1, 2, checkpoint))
    args = dict(A_log=torch.zeros(heads, device='cuda'), dt_bias=torch.zeros(heads * dim, device='cuda'),
                lower_bound=-5.)
    pieces = []
    for start, end in [(0, 32), *((i, i + 1) for i in range(32, 64)), (64, 81)]:
        x = [t[:, start:end].contiguous() for t in data]
        source = src if not start else dst
        if end - start == 1:
            y, _ = impl._decode_recurrent(*x, initial_state=hot, state_indices=source,
                                          output_state_indices=dst.view(1, 1), **args)
        else:
            y = indexed_chunk_kda(*x, hot, source, dst, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                                  use_beta_sigmoid_in_kernel=True, safe_gate=True, state_v_first=True, **args)
        pieces.append(y)
        if end == checkpoint:
            hot[2].copy_(hot[1])
    actual = indexed_kda_recompute(*data, cold, src, dst, query_lengths=(81,), prefix_lengths=(((32, 64),),),
                                   checkpoint_ids=cp, checkpoint_offsets=pos, **args)
    assert torch.equal(actual.view(torch.int16), torch.cat(pieces, dim=1).view(torch.int16))
    assert torch.equal(cold.view(torch.int32), hot.view(torch.int32))
