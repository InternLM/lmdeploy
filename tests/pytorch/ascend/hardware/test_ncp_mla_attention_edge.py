# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend Triton MLA edge cases: CAUSAL row indexing and NaN tail isolation."""
import pytest
import torch

torch_npu = pytest.importorskip('torch_npu')
if not torch.npu.is_available():
    pytest.skip('Ascend NPU is required', allow_module_level=True)

from lmdeploy.pytorch.kernels.ascend.triton_ops.mla_attention import (  # noqa: E402
    batched_mla_attention,
    batched_mla_attention_fused_decode,
    batched_mla_attention_sk_decode,
)


def _edge_inputs(rows=1, heads=2, rank=128, qk_dim=64, pos_dim=64, v_dim=64):
    dev = 'npu'
    d = rank + pos_dim
    q_all = torch.randn((rows, heads, qk_dim + pos_dim), dtype=torch.bfloat16, device=dev) * 0.1
    gain = torch.ones(qk_dim, dtype=torch.float32, device=dev)
    content_key_weight = torch.randn((heads, qk_dim, rank), dtype=torch.bfloat16, device=dev) * 0.1
    value_weight_t = torch.randn((heads, rank, v_dim), dtype=torch.bfloat16, device=dev) * 0.1
    return q_all, gain, content_key_weight, value_weight_t, d


def _mla_reference(q_all, gain, ckw, vwt, idx, pages, scales, tokend, window,
                   scale_factor, rank, qk_dim, v_dim, heads, *, causal=False):
    """Float32 mathematical reference matching batched_mla_attention."""
    q = q_all.float()
    q_scaled = q[..., :qk_dim] * gain.float()
    absorbed = torch.einsum('rhq,hqk->rhk', q_scaled, ckw.float())
    qa = torch.cat((absorbed, q[..., qk_dim:]), dim=-1)
    rec = pages.float()[idx]  # [rows, window, rank + pos]
    sc = scales.float()[idx].transpose(1, 2)  # [rows, heads, window]
    m1 = torch.einsum('rhk,rwk->rhw', qa[..., :rank], rec[..., :rank])
    m2 = torch.einsum('rhp,rwp->rhw', qa[..., rank:], rec[..., rank:])
    scores = (m1 * sc + m2) * scale_factor
    positions = torch.arange(window, device=q_all.device)
    if causal:
        valid = positions[None, :] <= tokend[:, None]
    else:
        valid = torch.ones_like(scores, dtype=torch.bool)
    scores = scores.masked_fill(~valid[:, None, :], -1e30)
    probs = torch.softmax(scores, dim=-1)
    latent = torch.einsum('rhw,rwk->rhk', probs, rec[..., :rank]).to(torch.bfloat16).float()
    return torch.einsum('rhk,hkv->rhv', latent, vwt.float())


def _mla_edge_tensors(rows, heads, rank, qk_dim, pos_dim, v_dim, window, slots, seed):
    torch.manual_seed(seed)
    q_all = (torch.randn((rows, heads, qk_dim + pos_dim)) * 0.1).to('npu').bfloat16()
    gain = torch.ones(qk_dim, dtype=torch.bfloat16, device='npu')
    ckw = (torch.randn((heads, qk_dim, rank)) * 0.1).to('npu').bfloat16()
    vwt = (torch.randn((heads, rank, v_dim)) * 0.1).to('npu').bfloat16()
    pages = (torch.randn((slots, rank + pos_dim)) * 0.3).to('npu').bfloat16()
    scales = torch.rand((slots, heads)).to('npu').float() + 0.5
    idx = (torch.arange(window, dtype=torch.int64)[None, :]
           .expand(rows, -1).contiguous().to('npu'))
    return q_all, gain, ckw, vwt, pages, scales, idx


def test_mla_causal_row_indexing_matches_reference_and_rejects_wrong_indexing():
    heads, rank, qk_dim, pos_dim, v_dim = 2, 128, 64, 64, 64
    rows, window, slots = 4, 16, 32
    q_all, gain, ckw, vwt, pages, scales, idx = _mla_edge_tensors(
        rows, heads, rank, qk_dim, pos_dim, v_dim, window, slots, seed=17)
    tokend = torch.tensor([15, 8, 3, 0], dtype=torch.int32, device='npu')
    scale_factor = (qk_dim + pos_dim) ** -0.5
    out = batched_mla_attention(q_all, gain, ckw, vwt, idx, pages, scales, tokend,
                                window, scale_factor, rank, qk_dim, v_dim, heads,
                                torch.bfloat16, causal=True)
    assert out.shape == (rows, heads, v_dim) and torch.isfinite(out.float()).all()
    expected = _mla_reference(q_all, gain, ckw, vwt, idx, pages, scales, tokend,
                              window, scale_factor, rank, qk_dim, v_dim, heads, causal=True)
    torch.testing.assert_close(out.float(), expected, rtol=3e-2, atol=3e-2)
    # Simulate the old `tokend[pid_r // HEADS]` indexing: correct output must
    # be strictly closer to the true reference than to the buggy one.
    wrong_tokend = tokend[torch.arange(rows, device='npu') // heads].to(torch.int32)
    wrong = _mla_reference(q_all, gain, ckw, vwt, idx, pages, scales, wrong_tokend,
                           window, scale_factor, rank, qk_dim, v_dim, heads, causal=True)
    correct_err = float((out.float() - expected).abs().max().item())
    wrong_err = float((out.float() - wrong).abs().max().item())
    assert correct_err < 3e-2
    assert wrong_err > 3.0 * correct_err, (correct_err, wrong_err)


def test_mla_causal_masked_tail_does_not_leak_into_earlier_row():
    heads, rank, qk_dim, pos_dim, v_dim = 2, 128, 64, 64, 64
    rows, window, slots = 2, 16, 32
    q_all, gain, ckw, vwt, pages, scales, idx = _mla_edge_tensors(
        rows, heads, rank, qk_dim, pos_dim, v_dim, window, slots, seed=23)
    tokend = torch.tensor([15, 7], dtype=torch.int32, device='npu')
    scale_factor = (qk_dim + pos_dim) ** -0.5
    args = (q_all, gain, ckw, vwt, idx)
    before = batched_mla_attention(*args, pages, scales, tokend, window, scale_factor,
                                   rank, qk_dim, v_dim, heads, torch.bfloat16, causal=True)
    pages_mut = pages.clone()
    scales_mut = scales.clone()
    # Slot 12 is inside row 0's window (tokend=15) but outside row 1's
    # (tokend=7); mutating it must leave row 1 bit-unchanged.
    pages_mut[12] = 6.0
    scales_mut[12] = 8.0
    after = batched_mla_attention(*args, pages_mut, scales_mut, tokend, window, scale_factor,
                                  rank, qk_dim, v_dim, heads, torch.bfloat16, causal=True)
    torch.testing.assert_close(after[1], before[1], rtol=0, atol=1e-5)
    assert not torch.allclose(after[0], before[0], rtol=0, atol=1e-4)


def test_mla_input_layout_contract_rejects_noncontiguous_and_accepts_outer_padded():
    heads, rank, qk_dim, pos_dim, v_dim = 2, 128, 64, 64, 64
    rows, window, slots = 2, 16, 32
    q_all, gain, ckw, vwt, pages, scales, idx = _mla_edge_tensors(
        rows, heads, rank, qk_dim, pos_dim, v_dim, window, slots, seed=29)
    tokend = torch.tensor([15, 7], dtype=torch.int32, device='npu')
    scale_factor = (qk_dim + pos_dim) ** -0.5

    # Outer-padded slices with unit inner stride are legal.
    pages_base = torch.empty((slots * 2, rank + pos_dim), dtype=torch.bfloat16, device='npu')
    pages_base[::2], pages_base[1::2] = pages, pages
    pages_padded = pages_base[::2]
    scales_base = torch.empty((slots * 2, heads), dtype=torch.float32, device='npu')
    scales_base[::2], scales_base[1::2] = scales, scales
    scales_padded = scales_base[::2]
    assert pages_padded.stride(-1) == 1 and scales_padded.stride(-1) == 1
    out_padded = batched_mla_attention(q_all, gain, ckw, vwt, idx, pages_padded, scales_padded,
                                       tokend, window, scale_factor, rank, qk_dim, v_dim,
                                       heads, torch.bfloat16, causal=True)
    out_contig = batched_mla_attention(q_all, gain, ckw, vwt, idx, pages_padded.contiguous(),
                                       scales_padded.contiguous(), tokend, window, scale_factor,
                                       rank, qk_dim, v_dim, heads, torch.bfloat16, causal=True)
    torch.testing.assert_close(out_padded, out_contig, rtol=0, atol=0)

    # Transposed idx/pages/scales keep valid shapes but violate unit inner stride.
    idx_transposed = torch.arange(rows * window, dtype=torch.int64, device='npu').view(window, rows).t()
    assert idx_transposed.shape == idx.shape and idx_transposed.stride(-1) != 1
    with pytest.raises(ValueError, match='idx requires unit last-dimension stride'):
        batched_mla_attention(q_all, gain, ckw, vwt, idx_transposed, pages, scales, tokend,
                              window, scale_factor, rank, qk_dim, v_dim, heads,
                              torch.bfloat16, causal=True)
    pages_transposed = torch.empty((rank + pos_dim, slots), dtype=torch.bfloat16, device='npu').t()
    assert pages_transposed.shape == pages.shape and pages_transposed.stride(-1) != 1
    with pytest.raises(ValueError, match='pages_flat requires unit last-dimension stride'):
        batched_mla_attention(q_all, gain, ckw, vwt, idx, pages_transposed, scales, tokend,
                              window, scale_factor, rank, qk_dim, v_dim, heads,
                              torch.bfloat16, causal=True)
    scales_transposed = torch.empty((heads, slots), dtype=torch.float32, device='npu').t()
    assert scales_transposed.shape == scales.shape and scales_transposed.stride(-1) != 1
    with pytest.raises(ValueError, match='scales_flat requires unit last-dimension stride'):
        batched_mla_attention(q_all, gain, ckw, vwt, idx, pages, scales_transposed, tokend,
                              window, scale_factor, rank, qk_dim, v_dim, heads,
                              torch.bfloat16, causal=True)
    tokend_strided = torch.arange(rows * 2, dtype=torch.int32, device='npu')[::2]
    with pytest.raises(ValueError, match='tokend requires contiguous row indexing'):
        batched_mla_attention(q_all, gain, ckw, vwt, idx, pages, scales, tokend_strided,
                              window, scale_factor, rank, qk_dim, v_dim, heads,
                              torch.bfloat16, causal=True)


@pytest.mark.parametrize('fused', ['FUSED_A', 'FUSED_SK'])
def test_mla_fused_kernels_ignore_nan_tail_slots(fused):
    rows, heads, rank, qk_dim, pos_dim, v_dim = 1, 1, 128, 64, 64, 64
    window = 32
    q_all, gain, ckw, vwt, _ = _edge_inputs(rows, heads, rank, qk_dim, pos_dim, v_dim)
    slots = 2
    pages = torch.zeros((slots, rank + pos_dim), dtype=torch.bfloat16, device='npu')
    pages[1].fill_(float('nan'))  # poisoned tail KV slot
    scales = torch.ones((slots, heads), dtype=torch.float32, device='npu')
    idx = torch.zeros((rows, window), dtype=torch.int64, device='npu')
    idx[:, 15:] = 1  # lanes after tokend point at the NaN tail slot
    tokend = torch.tensor([14], dtype=torch.int32, device='npu')  # CAUSAL end = 14
    fn = (batched_mla_attention_fused_decode if fused == 'FUSED_A'
          else batched_mla_attention_sk_decode)
    out = fn(q_all, gain, ckw, vwt, idx, pages, scales, tokend, window,
             (qk_dim + pos_dim) ** -0.5, rank, qk_dim, v_dim, heads, torch.bfloat16)
    assert torch.isfinite(out.float()).all(), f'{fused} leaked NaN from masked tail slot'
