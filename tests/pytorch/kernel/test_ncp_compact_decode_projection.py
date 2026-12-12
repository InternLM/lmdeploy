# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize('page_size', [16, 64, 128])
@torch.inference_mode()
def test_compact_decode_projection_replays_into_live_pages(page_size):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('NCP compact MLA requires Hopper')
    from lmdeploy.pytorch.backends.mla_projection import MLAProjectionWeights
    from lmdeploy.pytorch.kernels.cuda.compact_mla import _absorb_query, append_compact_kv
    from lmdeploy.pytorch.kernels.cuda.compact_mla_decode import project_decode_query
    from lmdeploy.pytorch.kernels.cuda.mla_projection import project_mla, project_mla_inputs

    gen = torch.Generator(device='cuda').manual_seed(231)
    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device='cuda', generator=gen)

    # These are the real per-head dimensions. Only the incoming residual width can be reduced.
    m = 8
    w = MLAProjectionWeights(rand(1536, 64), rand(1536), rand(6144, 1536), rand(576, 64), rand(512),
                             rand(24 * 448, 512), rand(192), rand(192), rand(64), rand(64))
    wk = w.kv_up.view(24, 448, 512)[:, :192].contiguous()
    q, k = rand(m, 64), rand(m, 64)
    freq = torch.rand(32, device='cuda', generator=gen)
    pos = torch.arange(m, device='cuda') + 65533
    table = torch.arange(m * 3, device='cuda', dtype=torch.int32).view(m, 3)
    lengths = torch.full((m,), page_size, device='cuda', dtype=torch.int32)
    meta = SimpleNamespace(block_offsets=table, kv_seqlens=lengths,
                           q_start_loc=torch.arange(m, dtype=torch.int32, device='cuda'),
                           q_seqlens=torch.ones_like(lengths), max_q_seqlen=1)
    pages = rand(m * 3, page_size, 1, 576)
    scales = torch.randn(m * 3, page_size, 24, dtype=torch.float32, device='cuda', generator=gen)
    reference_pages, reference_scales = pages.clone(), scales.clone()

    def decode():
        deps = project_mla_inputs(q, k, w, wk.view(-1, 512))
        return project_decode_query(*deps, pos, freq, 1.125, w, wk, pages, scales, meta)

    decode()
    pages.copy_(reference_pages)
    scales.copy_(reference_scales)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        absorbed = decode()
    for step in range(3):
        table.copy_(torch.randperm(m * 3, device='cuda', generator=gen).reshape_as(table))
        lengths.copy_(torch.arange(m, device='cuda') + page_size + step - 1)
        lengths[step] = 0
        pos.add_(1)
        q.copy_(rand(m, 64))
        k.copy_(rand(m, 64))
        ref_q, _, _, record, scale = project_mla(q, k, pos, freq, 1.125, w, compact=True,
                                                  key_weight=wk.view(-1, 512))
        append_compact_kv(record, scale, reference_pages, reference_scales, meta)
        graph.replay()
        assert torch.equal(absorbed, _absorb_query(ref_q, wk, w.k_content_norm))
        assert torch.equal(pages, reference_pages)
        assert torch.equal(scales, reference_scales)


@pytest.mark.parametrize('rows', [1, 8, 32, 33])
@torch.inference_mode()
def test_restore_decode_value_matches_strided_reference(rows):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('NCP compact MLA requires Hopper')
    from lmdeploy.pytorch.kernels.cuda.compact_mla_decode import restore_decode_value

    gen = torch.Generator(device='cuda').manual_seed(149)
    options = dict(device='cuda', dtype=torch.bfloat16, generator=gen)
    latent = torch.randn(24, rows, 512, **options).transpose(0, 1)
    weight = torch.randn(24, 448, 512, **options)[:, 192:]
    lengths = torch.arange(rows, device='cuda', dtype=torch.int32) % 3
    lengths[-1] = 1
    expected = torch.bmm(latent.transpose(0, 1), weight.transpose(1, 2)).transpose(0, 1)
    expected = expected.masked_fill(lengths[:, None, None] <= 0, 0)
    actual = restore_decode_value(latent, weight, lengths)
    assert torch.equal(actual, expected)
    assert actual.is_contiguous()


@pytest.mark.parametrize(('batch', 'width'), [(1, 64), (2, 64), (4, 64), (4, 16)])
@torch.inference_mode()
def test_paged_decode_hopper_matches_reference_and_replays(batch, width):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('NCP compact MLA requires Hopper')
    ncp_flash_mla = pytest.importorskip('ncp_flash_mla')
    from lmdeploy.pytorch.kernels.cuda.compact_mla_decode import paged_decode_hopper

    gen = torch.Generator(device='cuda').manual_seed(7243 + batch * 100 + width)
    capacity = 4096
    columns = capacity // width
    pages = batch * columns
    table = torch.randperm(pages, generator=gen, device='cuda', dtype=torch.int32).view(batch, columns)
    lengths = torch.full((batch,), capacity, device='cuda', dtype=torch.int32)
    q = torch.randn(batch, 1, 24, 576, generator=gen, device='cuda', dtype=torch.bfloat16)
    kv = torch.randn(pages, width, 1, 576, generator=gen, device='cuda', dtype=torch.bfloat16) * 0.2
    scales = torch.rand(pages, width, 24, generator=gen, device='cuda', dtype=torch.float32) + 0.25
    out = torch.empty((batch, 1, 24, 512), device='cuda', dtype=torch.bfloat16)

    def run():
        plan = ncp_flash_mla.prepare_ncp_decode_metadata(table, lengths, width)
        return paged_decode_hopper(q, kv, scales, plan.block_table, plan.tiled_lengths, 1 / 16, out=out)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual, lse = run()
    assert actual.data_ptr() == out.data_ptr()

    # Replay with skewed lengths, partial tail page, flipped page table, and empty row with -1 pages.
    table.copy_(table.flip(-1))
    if batch > 1:
        table[1].fill_(-1)
    visible = [4087, 0, width + 3, 1][:batch]
    lengths.copy_(torch.tensor(visible, device='cuda', dtype=torch.int32))
    graph.replay()

    for row, length in enumerate(visible):
        if length == 0:
            assert actual[row].count_nonzero().item() == 0
            assert lse[row].isneginf().all().item()
            continue
        ids = table[row, :(length + width - 1) // width].long()
        rec = kv[ids].reshape(-1, 576)[:length].double()
        sc = scales[ids].reshape(-1, 24)[:length].double()
        qr = q[row, 0].double()
        scores = ((qr[:, :512] @ rec[:, :512].T) * sc.T + qr[:, 512:] @ rec[:, 512:].T) * (1 / 16)
        ref_lse = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1)
        ref_out = (probs @ rec[:, :512]).to(torch.bfloat16)
        torch.testing.assert_close(actual[row, 0], ref_out, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(lse[row, :, 0].double(), ref_lse, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize(('batch', 'width'), [(1, 64), (2, 64), (4, 64), (2, 16), (4, 16)])
@torch.inference_mode()
def test_paged_decode_hopper_ignores_invalid_tail_values_on_replay(batch, width):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('NCP compact MLA requires Hopper')
    ncp_flash_mla = pytest.importorskip('ncp_flash_mla')
    from lmdeploy.pytorch.kernels.cuda.compact_mla_decode import paged_decode_hopper

    capacity = 4096
    columns = capacity // width
    pages = batch * columns
    table = torch.arange(pages, device='cuda', dtype=torch.int32).view(batch, columns)
    length = width + 1
    lengths = torch.full((batch,), length, device='cuda', dtype=torch.int32)
    q = torch.ones((batch, 1, 24, 576), device='cuda', dtype=torch.bfloat16) * 0.1
    kv = torch.ones((pages, width, 1, 576), device='cuda', dtype=torch.bfloat16)
    scales = torch.ones((pages, width, 24), device='cuda', dtype=torch.float32)

    def run():
        plan = ncp_flash_mla.prepare_ncp_decode_metadata(table, lengths, width)
        return paged_decode_hopper(q, kv, scales, plan.block_table, plan.tiled_lengths, 1 / 16)

    clean_out, clean_lse = run()
    assert torch.equal(clean_out, torch.ones_like(clean_out))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual, lse = run()

    # Poison every invalid slot on request 0's partial tail page (latent, RoPE, and scales).
    tail_page = int(table[0, 1].item())
    third = max(2, width // 3)
    kv[tail_page, 1:third] = float('nan')
    kv[tail_page, third:min(width, 2 * third)] = float('inf')
    if 2 * third < width:
        kv[tail_page, 2 * third:] = float('-inf')
    scales[tail_page, 1:third] = float('nan')
    scales[tail_page, third:] = float('inf')
    graph.replay()

    assert torch.equal(actual, clean_out)
    assert torch.equal(lse, clean_lse)

    # Also test single-token partial page (0 full pages) with poisoned slots 1..width-1.
    first_page = int(table[0, 0].item())
    kv[first_page, 1:] = float('nan')
    scales[first_page, 1:] = float('nan')
    lengths[0] = 1
    graph.replay()
    assert torch.equal(actual[0], torch.ones_like(actual[0]))
    assert torch.isfinite(lse[0]).all().item()
    if batch > 1:
        assert torch.equal(actual[1:], clean_out[1:])


@pytest.mark.parametrize(('batch', 'length'), [(1, 63), (1, 4095), (2, 4095), (32, 65), (32, 1023), (32, 4095),
                                               (32, 4096)])
@torch.inference_mode()
def test_paged_decode_hopper_preserves_every_tail_slot_contribution(batch, length):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('NCP compact MLA requires Hopper')
    ncp_flash_mla = pytest.importorskip('ncp_flash_mla')
    from lmdeploy.pytorch.kernels.cuda.compact_mla_decode import paged_decode_hopper

    width = 64
    count = (length + width - 1) // width
    cols = max(64, count)
    table = torch.zeros((batch, cols), device='cuda', dtype=torch.int32)
    table[:, :count] = torch.arange(batch * count, device='cuda', dtype=torch.int32).view(batch, count)
    lengths = torch.full((batch,), length, device='cuda', dtype=torch.int32)
    plan = ncp_flash_mla.prepare_ncp_decode_metadata(table, lengths, width)
    q = torch.zeros((batch, 1, 24, 576), device='cuda', dtype=torch.bfloat16)
    scales = torch.ones((batch * count, width, 24), device='cuda', dtype=torch.float32)

    # 1. Per-slot identity basis on the final page (plus NaN/Inf on invalid tail slots).
    kv = torch.zeros((batch * count, width, 1, 576), device='cuda', dtype=torch.bfloat16)
    last_col = (length - 1) // width
    rem = length - last_col * width
    eye = torch.eye(width, device='cuda', dtype=torch.bfloat16)
    kv[table[0, last_col], :rem, 0, :width] = eye[:rem]
    if last_col >= 1:
        kv[table[0, last_col - 1], :, 0, width:2 * width] = eye
    if rem < width:
        kv[table[0, last_col], rem:] = float('nan')
        scales[table[0, last_col], rem:] = float('inf')
    out, lse = paged_decode_hopper(q, kv, scales, plan.block_table, plan.tiled_lengths, 1 / 16)
    assert torch.isfinite(out[0]).all().item() and torch.isfinite(lse[0]).all().item()
    got = (out[0, 0, :, :width].float() * length).round().int()
    expected = torch.tensor([1] * rem + [0] * (width - rem), device='cuda', dtype=torch.int32)[None, :].expand(24, -1)
    assert torch.equal(got, expected)
    if last_col >= 1:
        got_prev = (out[0, 0, :, width:2 * width].float() * length).round().int()
        assert torch.equal(got_prev, torch.ones_like(got_prev))

    # 2. Single-token impulse on the very last valid token (Q=0 => exact bf16(1 / length)).
    kv.zero_()
    scales.fill_(1.0)
    kv[table[0, last_col], rem - 1, 0, :512] = 1.0
    if rem < width:
        kv[table[0, last_col], rem:] = float('nan')
    out, _ = paged_decode_hopper(q, kv, scales, plan.block_table, plan.tiled_lengths, 1 / 16)
    expected_val = torch.tensor(1.0 / length, dtype=torch.bfloat16).item()
    assert torch.equal(out[0, 0], torch.full_like(out[0, 0], expected_val))

    # 3. Random finite Q/K/V/scales vs FP64 reference (guards against partial-page L2 drift).
    gen = torch.Generator(device='cuda').manual_seed(83 + batch * 1000 + length)
    q_r = torch.randn((batch, 1, 24, 576), generator=gen, device='cuda', dtype=torch.bfloat16)
    kv_r = torch.randn((batch * count, width, 1, 576), generator=gen, device='cuda', dtype=torch.bfloat16)
    sc_r = torch.rand((batch * count, width, 24), generator=gen, device='cuda', dtype=torch.float32) + 0.25
    if rem < width:
        kv_r[table[0, last_col], rem:] = float('nan')
        sc_r[table[0, last_col], rem:] = float('nan')
    out_r, lse_r = paged_decode_hopper(q_r, kv_r, sc_r, plan.block_table, plan.tiled_lengths, 1 / 16)
    ids = table[0, :count].long()
    rec = kv_r[ids].reshape(-1, 576)[:length].double()
    scr = sc_r[ids].reshape(-1, 24)[:length].double()
    qr = q_r[0, 0].double()
    scores = ((qr[:, :512] @ rec[:, :512].T) * scr.T + qr[:, 512:] @ rec[:, 512:].T) * (1 / 16)
    ref_lse = torch.logsumexp(scores, dim=-1)
    ref_out = torch.softmax(scores, dim=-1) @ rec[:, :512]
    rel_l2 = (out_r[0, 0].double() - ref_out).norm().item() / ref_out.norm().item()
    assert rel_l2 < 5e-3, f'rel_l2={rel_l2:.5f}'
    torch.testing.assert_close(lse_r[0, :, 0].double(), ref_lse, atol=1e-4, rtol=1e-4)


@torch.inference_mode()
def test_paged_decode_reuses_kernel_across_table_layouts():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('NCP compact MLA requires Hopper')
    from lmdeploy.pytorch.kernels.cuda.compact_mla_decode import _paged_decode_scan, paged_decode_hopper

    device = torch.cuda.current_device()
    # Two distinct page lists. The second row catches stale first-row strides.
    table = torch.tensor([[0, 1, 2, 3], [7, 6, 5, 4]], dtype=torch.int32, device=device)
    lengths = torch.tensor([65, 194], dtype=torch.int32, device=device)
    q = torch.zeros((2, 1, 24, 576), dtype=torch.bfloat16, device=device)
    kv = torch.zeros((8, 64, 1, 576), dtype=q.dtype, device=device)
    kv[4:, ..., :512] = 1
    scales = torch.ones((8, 64, 24), device=device)

    def run(stride, width=4):
        padded = torch.nn.functional.pad(table, (0, stride - table.size(1)))[:, :width]
        out, lse = paged_decode_hopper(q, kv, scales, padded, lengths, 1 / 16)
        assert torch.equal(out[0], torch.zeros_like(out[0]))
        assert torch.equal(out[1], torch.ones_like(out[1]))
        return lse

    reference = run(16)
    count = len(_paged_decode_scan.device_caches[device][0])
    torch.testing.assert_close(run(23), reference, atol=0, rtol=0)
    # The extra logical column allocates another split, with no valid keys.
    torch.testing.assert_close(run(23, 5), reference, atol=0, rtol=0)
    assert len(_paged_decode_scan.device_caches[device][0]) == count
