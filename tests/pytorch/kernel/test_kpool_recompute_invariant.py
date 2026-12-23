import pytest
import torch

from ._kpool_recompute_case import kpool_recompute_case


@pytest.mark.parametrize('out_dtype', [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize('round_scale', [False, True])
def test_mixed_phase_compression_matches_original_modes(round_scale, out_dtype):
    if out_dtype == torch.float8_e4m3fn and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip('Triton E4M3 conversion requires SM89 or newer')
    from lmdeploy.pytorch.kernels.cuda.kpool import compress_kpool

    case = kpool_recompute_case()
    keys, scores, ape = [case[k].cuda() for k in ['keys', 'scores', 'ape']]
    n = keys.size(0)
    mask = torch.arange(n, device='cuda') % 2 == 1
    extend, se = compress_kpool(keys, scores, ape, mode='extend', round_scale=round_scale, out_dtype=out_dtype)
    decode, sd = compress_kpool(keys, scores, ape, mode='decode', round_scale=round_scale, out_dtype=out_dtype)
    actual, scales = compress_kpool(
        keys, scores, ape, mode='extend', round_scale=round_scale, decode_mask=mask, out_dtype=out_dtype
    )
    if not round_scale:
        assert (extend.view(torch.uint8) != decode.view(torch.uint8)).any(), 'fixture must expose phase drift'
    expected = torch.where(mask[:, None], decode.view(torch.uint8), extend.view(torch.uint8))
    torch.testing.assert_close(actual.view(torch.uint8), expected, rtol=0, atol=0)
    torch.testing.assert_close(scales, torch.where(mask[:, None], sd, se), rtol=0, atol=0)


@pytest.mark.parametrize('out_dtype', [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize('history', [0, 3])
@pytest.mark.parametrize('later_prompt', [False, True])
def test_prefill_generated_pools_keep_decode_arithmetic(history, out_dtype, later_prompt):
    if out_dtype == torch.float8_e4m3fn and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip('Triton E4M3 conversion requires SM89 or newer')
    from lmdeploy.pytorch.backends.cuda.kpool import kpool_prefill_update_cuda
    from lmdeploy.pytorch.kernels.cuda.kpool import compress_kpool
    from lmdeploy.pytorch.nn.kpool import kpool_packed_cache_views

    case = kpool_recompute_case()
    keys, scores, ape = [case[k][:3].cuda() if k != 'ape' else case[k].cuda() for k in ['keys', 'scores', 'ape']]
    pool, dim = ape.shape
    allkeys = keys.flatten(0, 1)
    allscores = scores.flatten(0, 1)
    tail_k = torch.zeros(1, pool, dim, device='cuda', dtype=keys.dtype)
    tail_s = torch.zeros(1, pool, dim, device='cuda', dtype=scores.dtype)
    if history:
        tail_k[0, :history] = allkeys[:history]
        tail_s[0, :history] = allscores[:history]
    cache = torch.zeros(1, 16, 1, dim * out_dtype.itemsize + 4, device='cuda', dtype=torch.uint8)
    kpool_prefill_update_cuda(
        allkeys[history:],
        allscores[history:],
        tail_k,
        tail_s,
        torch.tensor([0], device='cuda'),
        torch.tensor([12 - history], device='cuda'),
        torch.tensor([12], device='cuda'),
        cache,
        torch.tensor([[0]], device='cuda'),
        ape,
        pool,
        False,
        recompute_lengths=((12 - history, ((5 - history, 8 - history),) if later_prompt else 5 - history),),
    )
    expected, scale = compress_kpool(
        keys,
        scores,
        ape,
        mode='extend',
        round_scale=False,
        decode_mask=torch.tensor([False, True, not later_prompt], device='cuda'),
        out_dtype=out_dtype,
    )
    ck, cs = kpool_packed_cache_views(cache, dim)
    torch.testing.assert_close(ck[0, :3].view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(cs[0, :3], scale, rtol=0, atol=0)


@pytest.mark.parametrize('prefixes', [(5, 0), (0, 0), (((2, 6),), ((1, 3), (5, 7)))])
def test_recompute_generated_selection_matches_original_paged_decode(monkeypatch, prefixes):
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip('DeepGEMM paged scoring requires SM90 or newer')
    import lmdeploy.pytorch.backends.cuda.kpool as module
    from lmdeploy.pytorch.nn.kpool import kpool_packed_cache_views

    torch.manual_seed(49)
    lengths = [9, 7]
    history = [2200, 2300]
    rows = sum(lengths)
    dim, heads = 128, 32
    query = torch.randn(rows, heads, dim, device='cuda', dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    weight = torch.randn(rows, heads, device='cuda') * 0.1
    cache = torch.zeros(80, 16, 1, dim + 4, device='cuda', dtype=torch.uint8)
    ck, cs = kpool_packed_cache_views(cache, dim)
    ck.copy_(torch.randn(ck.shape, device='cuda', dtype=torch.bfloat16).to(torch.float8_e4m3fn))
    cs.copy_(torch.rand(cs.shape, device='cuda') * 0.02 + 0.001)
    q = torch.tensor(lengths, device='cuda', dtype=torch.int32)
    kv = torch.tensor([h + n for h, n in zip(history, lengths)], device='cuda', dtype=torch.int32)
    table = torch.arange(80, device='cuda', dtype=torch.int32).reshape(2, 40)
    metadata = module.kpool_prefill_metadata_cuda(q, kv, table, rows, 4, page_size=16)
    old = module.kpool_select_prefill_cuda(
        query, weight, cache, q, kv, table, sum(history) + rows, 4, 2048, return_groups=True, metadata=metadata
    )
    row_ids = torch.tensor([0] * lengths[0] + [1] * lengths[1], device='cuda', dtype=torch.int64)
    paged_logits = module.kpool_score_paged_cuda(
        query, weight, cache, metadata.group_lengths, metadata.block_table.index_select(0, row_ids), page_size=16
    )
    paged = module.kpool_select_groups_cuda(paged_logits, metadata.group_lengths, group_topk=512)
    positions = (list(range(prefixes[0], lengths[0])) + list(range(lengths[0] + prefixes[1], rows))
                 if isinstance(prefixes[0], int) else [2, 3, 4, 5, 10, 11, 14, 15])
    expected = old.clone()
    expected[positions] = paged[positions]
    if not any(prefixes):
        monkeypatch.setattr(
            module,
            '_get_deep_gemm',
            lambda: (_ for _ in ()).throw(AssertionError('all-generated replay must not invoke continuous scorer')),
        )
    actual = module.kpool_select_prefill_cuda(
        query,
        weight,
        cache,
        q,
        kv,
        table,
        sum(history) + rows,
        4,
        2048,
        return_groups=True,
        metadata=metadata,
        recompute_lengths=tuple(zip(lengths, prefixes)),
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('out_dtype', [torch.float8_e4m3fn, torch.bfloat16])
def test_cpu_fallback_preserves_phase_mask_and_destination_dtype(out_dtype):
    from lmdeploy.pytorch.backends.cuda.kpool import kpool_compress_quantize_cuda

    case = kpool_recompute_case()
    mask = torch.arange(case['keys'].size(0)) % 2 == 1
    extended, se = kpool_compress_quantize_cuda(
        case['keys'], case['scores'], case['ape'], mode='extend', round_scale=False, out_dtype=out_dtype
    )
    decoded, sd = kpool_compress_quantize_cuda(
        case['keys'], case['scores'], case['ape'], mode='decode', round_scale=False, out_dtype=out_dtype
    )
    actual, sa = kpool_compress_quantize_cuda(
        case['keys'],
        case['scores'],
        case['ape'],
        mode='extend',
        round_scale=False,
        out_dtype=out_dtype,
        decode_mask=mask,
    )
    assert actual.dtype == out_dtype
    torch.testing.assert_close(
        actual.view(torch.uint8),
        torch.where(mask[:, None], decoded.view(torch.uint8), extended.view(torch.uint8)),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(sa, torch.where(mask[:, None], sd, se), rtol=0, atol=0)


@pytest.mark.parametrize('bad_mask', [torch.zeros(1, dtype=torch.bool), torch.zeros(16)])
def test_cpu_fallback_rejects_invalid_phase_mask(bad_mask):
    from lmdeploy.pytorch.backends.cuda.kpool import kpool_compress_quantize_cuda

    case = kpool_recompute_case()
    with pytest.raises(ValueError, match='Decode mask'):
        kpool_compress_quantize_cuda(
            case['keys'], case['scores'], case['ape'], mode='extend', round_scale=False, decode_mask=bad_mask
        )
