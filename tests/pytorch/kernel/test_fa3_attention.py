# Copyright (c) OpenMMLab. All rights reserved.
import sys
from types import SimpleNamespace

import pytest

import torch

from lmdeploy.messages import QuantPolicy
from lmdeploy.pytorch.backends.cuda.attention.default import TritonAttentionMetadata
from lmdeploy.pytorch.backends.cuda.attention.fa3 import FA3Impl

_BLOCK_SIZE = 16
_PREFILL_SEQLENS = (29, 18)


def _make_prefill_metadata(q_seqlens, block_offsets):
    cu_seqlens = torch.nn.functional.pad(torch.cumsum(q_seqlens, dim=0, dtype=torch.int32), (1, 0))
    return TritonAttentionMetadata(
        is_decoding=False,
        block_offsets=block_offsets,
        q_start_loc=cu_seqlens[:-1],
        q_seqlens=q_seqlens,
        kv_start_loc=cu_seqlens[:-1],
        kv_seqlens=q_seqlens,
        quant_policy=QuantPolicy.NONE,
        kv_flatten_size=int(q_seqlens.sum().item()),
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens.clone(),
        max_kv_seqlen=int(q_seqlens.max().item()),
        max_q_seqlen=int(q_seqlens.max().item()),
    )


def _make_recycled_block_offsets(device):
    return torch.tensor([
        [0, 2, 1],
        [3, 4, 0],
    ],
                        dtype=torch.int32,
                        device=device)


def _make_prefill_seqlens(device='cpu'):
    return torch.tensor(_PREFILL_SEQLENS, dtype=torch.int32, device=device)


def _guarded_flatten_size(q_seqlens):
    kv_flatten_size = int(q_seqlens.sum().item())
    return (kv_flatten_size + _BLOCK_SIZE - 1) // _BLOCK_SIZE * _BLOCK_SIZE + _BLOCK_SIZE


def _num_cache_blocks(block_offsets):
    return int(block_offsets.max().item()) + 1


def test_fa3_normalizes_softcap_during_initialization(monkeypatch):
    fake_interface = SimpleNamespace(
        flash_attn_varlen_func=lambda *args, **kwargs: None,
        flash_attn_with_kvcache=lambda *args, **kwargs: None,
    )
    monkeypatch.setitem(
        sys.modules,
        'lmdeploy.pytorch.third_party.flash_attn_interface',
        fake_interface,
    )

    for configured, expected in ((-1.0, 0.0), (0.0, 0.0), (30.0, 30.0)):
        impl = FA3Impl(
            num_heads=2,
            head_size=8,
            logit_softcapping=configured,
        )
        assert impl.logit_softcapping == expected


def test_fa3_prefill_uses_guarded_flatten_buffer_and_max_kv_seqlen():
    """Regression test for FA3 prefill with recycled paged KV blocks."""
    impl = FA3Impl.__new__(FA3Impl)
    impl.scale = 1.0
    impl.causal = True
    impl.sliding_window = None
    # Match the state of an initialized FA3Impl.
    impl.logit_softcapping = 0.0

    q_seqlens = _make_prefill_seqlens()
    block_offsets = _make_recycled_block_offsets(device='cpu')
    metadata = _make_prefill_metadata(q_seqlens, block_offsets)

    query = torch.empty((int(q_seqlens.sum().item()), 2, 8), dtype=torch.float16)
    k_cache = torch.empty((_num_cache_blocks(block_offsets), _BLOCK_SIZE, 2, 8), dtype=torch.float16)
    v_cache = torch.empty_like(k_cache)
    captured = {}

    def fake_flatten_kv_cache(k_cache_arg, v_cache_arg, seqlens, offsets, **kwargs):
        captured['flatten_out_size'] = kwargs['out_size']
        captured['flatten_start_loc'] = kwargs['start_loc']
        return (
            torch.empty((kwargs['out_size'], 2, 8), dtype=kwargs['out_dtype']),
            torch.empty((kwargs['out_size'], 2, 8), dtype=kwargs['out_dtype']),
        )

    def fake_flash_attn_varlen_func(**kwargs):
        captured['flash_max_seqlen_k'] = kwargs['max_seqlen_k']
        captured['flash_k_size'] = kwargs['k'].size(0)
        captured['flash_softcap'] = kwargs['softcap']
        return torch.empty_like(kwargs['q'])

    impl.flatten_kv_cache = fake_flatten_kv_cache
    impl.flash_attn_varlen_func_v3 = fake_flash_attn_varlen_func

    out = impl._forward_prefill(query, k_cache, v_cache, metadata, max_q_seqlen=int(q_seqlens.max().item()))

    assert out.shape == query.shape
    assert captured['flatten_start_loc'] is metadata.kv_start_loc
    assert captured['flatten_out_size'] == _guarded_flatten_size(q_seqlens)
    assert captured['flash_k_size'] == _guarded_flatten_size(q_seqlens)
    assert captured['flash_max_seqlen_k'] == metadata.max_kv_seqlen
    assert captured['flash_softcap'] == 0.0


def test_fa3_speculative_decode_uses_normalized_disabled_softcap():
    impl = FA3Impl.__new__(FA3Impl)
    impl.scale = 1.0
    impl.causal = True
    impl.sliding_window = None
    # Match the state of an initialized FA3Impl.
    impl.logit_softcapping = 0.0
    impl._step_meta_group = None

    captured = {}

    def fake_flash_attn_with_kvcache(query, k_cache, v_cache, **kwargs):
        captured['softcap'] = kwargs['softcap']
        return torch.empty_like(query)

    impl.flash_attn_with_kvcache_v3 = fake_flash_attn_with_kvcache
    metadata = SimpleNamespace(
        quant_policy=QuantPolicy.NONE,
        block_offsets=torch.tensor([[0], [1]], dtype=torch.int32),
        kv_seqlens=torch.tensor([5, 7], dtype=torch.int32),
        scheduler_metadata=None,
        kernel_metadata=(),
    )
    query = torch.empty((4, 2, 8), dtype=torch.float16)
    k_cache = torch.empty((2, _BLOCK_SIZE, 2, 8), dtype=torch.float16)
    v_cache = torch.empty_like(k_cache)

    output = impl._decoding_speculative(query, k_cache, v_cache, metadata, max_q_seqlen=2)

    assert output.shape == (2, 2, 2, 8)
    assert captured['softcap'] == 0.0


def _spec_decode_metadata(kv_seqlens, block_offsets, device='cuda'):
    """Metadata shape mirrors test_fa3_speculative_decode_uses_normalized_disabled_softcap."""
    return SimpleNamespace(
        quant_policy=QuantPolicy.NONE,
        block_offsets=block_offsets.to(device=device, dtype=torch.int32),
        kv_seqlens=torch.tensor(kv_seqlens, dtype=torch.int64, device=device),
        scheduler_metadata=None,
        kernel_metadata=(),
    )


def _make_spec_impl(scale):
    impl = FA3Impl.__new__(FA3Impl)
    impl.scale = scale
    impl.causal = True
    impl.sliding_window = None
    impl.logit_softcapping = 0.0
    impl._step_meta_group = None
    impl.block_anchor_window = None
    from lmdeploy.pytorch.third_party.flash_attn_interface import flash_attn_with_kvcache
    impl.flash_attn_with_kvcache_v3 = flash_attn_with_kvcache
    return impl


def _fill_paged_cache(k_cache, v_cache, block_offsets, full_k, full_v, kv_seqlens, block_size):
    """Write per-request full sequences into paged caches."""
    for b, offsets in enumerate(block_offsets):
        for block_id, page in enumerate(offsets):
            start = block_id * block_size
            size = min(block_size, kv_seqlens[b] - start)
            if size <= 0:
                break
            k_cache[page, :size] = full_k[b, start:start + size]
            v_cache[page, :size] = full_v[b, start:start + size]


def _fp32_causal_reference(query, full_k, full_v, kv_seqlens, width, scale):
    """Standard causal attention reference.

    Query token i of request b sits at absolute position kv_seqlens[b] - width + i;
    the draft tokens are already written into the KV cache, so kv_seqlens includes
    them and the causal window is [0, pos_i].
    """
    B = query.size(0)
    outputs = []
    for b in range(B):
        kv_len = int(kv_seqlens[b])
        k = full_k[b, :kv_len].double()
        v = full_v[b, :kv_len].double()
        num_heads_q = query.size(-2)
        if full_k.size(2) != num_heads_q:
            k = k.repeat_interleave(num_heads_q // full_k.size(2), dim=1)
            v = v.repeat_interleave(num_heads_q // full_v.size(2), dim=1)
        q = query[b].double()
        logits = torch.einsum('qhd,khd->hqk', q, k) * scale
        pos = kv_len - width + torch.arange(width, device=query.device)
        mask = torch.arange(kv_len, device=query.device)[None, :] > pos[:, None]
        logits = logits.masked_fill(mask[None, :, :], float('-inf'))
        probs = torch.softmax(logits, dim=-1)
        outputs.append(torch.einsum('hqk,khd->qhd', probs, v))
    return torch.stack(outputs, dim=0)


@pytest.mark.parametrize('width', [2, 4])
def test_speculative_decode_strided_page_major_view_matches_contiguous(width):
    pytest.importorskip('flash_attn_interface')

    B, Hq, Hk, D, P, NB = 2, 8, 2, 128, 64, 16
    kv_seqlens = [70, 33]
    block_offsets = [[3, 7], [11, 0]]
    num_pages = int(max(max(row) for row in block_offsets)) + 1
    scale = 1.0 / D**0.5
    gen = torch.Generator(device='cuda').manual_seed(42)

    query = torch.randn((B * width, Hq, D), device='cuda', dtype=torch.bfloat16, generator=gen)
    full_k = torch.randn((B, B * P, Hk, D), device='cuda', dtype=torch.bfloat16, generator=gen)
    full_v = torch.randn((B, B * P, Hk, D), device='cuda', dtype=torch.bfloat16, generator=gen)

    # Contiguous layout.
    k_cache = full_k.new_zeros((num_pages, P, Hk, D))
    v_cache = full_v.new_zeros((num_pages, P, Hk, D))
    _fill_paged_cache(k_cache, v_cache, block_offsets, full_k, full_v, kv_seqlens, P)

    impl = _make_spec_impl(scale)
    metadata = _spec_decode_metadata(kv_seqlens, torch.tensor(block_offsets))
    out_contig = impl._decoding_speculative(query, k_cache, v_cache, metadata, max_q_seqlen=width)
    assert out_contig.shape == (B, width, Hq, D)

    # Strided page-major view: pages of the k layer and v layer are interleaved
    # inside one unified block pool, so each layer's cache is a non-contiguous
    # strided view over the pool instead of a dense tensor.
    pool = torch.zeros((num_pages, 2, P, Hk, D), device='cuda', dtype=torch.bfloat16)
    k_strided = torch.as_strided(pool, (num_pages, P, Hk, D), (2 * P * Hk * D, Hk * D, D, 1))
    v_strided = torch.as_strided(
        pool, (num_pages, P, Hk, D), (2 * P * Hk * D, Hk * D, D, 1), storage_offset=P * Hk * D)
    k_strided.copy_(k_cache)
    v_strided.copy_(v_cache)
    assert not k_strided.is_contiguous() and not v_strided.is_contiguous()

    out_strided = impl._decoding_speculative(query, k_strided, v_strided, metadata, max_q_seqlen=width)
    assert out_strided.shape == (B, width, Hq, D)
    assert torch.equal(out_strided, out_contig)


def test_speculative_decode_matches_fp32_reference():
    pytest.importorskip('flash_attn_interface')

    B, Hq, Hk, D, P = 2, 8, 2, 128, 64
    width = 2
    kv_seqlens = [70, 33]
    block_offsets = [[3, 7], [11, 0]]
    num_pages = int(max(max(row) for row in block_offsets)) + 1
    scale = 1.0 / D**0.5
    gen = torch.Generator(device='cuda').manual_seed(1234)

    query = torch.randn((B * width, Hq, D), device='cuda', dtype=torch.bfloat16, generator=gen)
    full_k = torch.randn((B, kv_seqlens[0], Hk, D), device='cuda', dtype=torch.bfloat16, generator=gen)
    full_v = torch.randn((B, kv_seqlens[0], Hk, D), device='cuda', dtype=torch.bfloat16, generator=gen)

    k_cache = full_k.new_zeros((num_pages, P, Hk, D))
    v_cache = full_v.new_zeros((num_pages, P, Hk, D))
    _fill_paged_cache(k_cache, v_cache, block_offsets, full_k, full_v, kv_seqlens, P)

    impl = _make_spec_impl(scale)
    metadata = _spec_decode_metadata(kv_seqlens, torch.tensor(block_offsets))
    output = impl._decoding_speculative(query, k_cache, v_cache, metadata, max_q_seqlen=width)

    reference = _fp32_causal_reference(query.view(B, width, Hq, D), full_k, full_v, kv_seqlens, width, scale)
    diff = (output.double() - reference).abs()
    assert torch.allclose(output.double(), reference, atol=2e-2, rtol=1e-2), \
        f'max abs diff {diff.max().item()}'
