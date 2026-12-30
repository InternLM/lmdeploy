# Copyright (c) OpenMMLab. All rights reserved.
"""Numeric contract of the fused DFlash2 context-KV kernel."""
import pytest
import torch


def _reference(kv, cos, sin, norm, eps, keys, values, history, blocks, valid):
    """Per-token RMSNorm -> RoPE -> paged store in float32 arithmetic."""
    batch, width = history.numel(), kv.size(0) // history.numel()
    rows = batch * width
    num_layers = len(keys)
    page_size, heads, head_dim = keys[0].shape[1:]
    x = kv.view(rows, num_layers, 2, heads, head_dim)
    k, v = x[:, :, 0], x[:, :, 1]
    xf = k.float()
    normed = (norm.float()[None, :, None, :] * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(
        torch.bfloat16).float()).to(torch.bfloat16)
    lo, hi = normed[..., :head_dim // 2].float(), normed[..., head_dim // 2:].float()
    cl = cos[:, :head_dim // 2].to(torch.bfloat16).float()[:, None, None, :]
    ch = cos[:, head_dim // 2:].to(torch.bfloat16).float()[:, None, None, :]
    sl = sin[:, :head_dim // 2].to(torch.bfloat16).float()[:, None, None, :]
    sh = sin[:, head_dim // 2:].to(torch.bfloat16).float()[:, None, None, :]
    out_k = torch.cat((lo * cl - hi * sl, hi * ch + lo * sh), dim=-1).to(torch.bfloat16)
    out = [t.clone() for t in keys], [t.clone() for t in values]
    out_k_all, out_v_all = out
    for row in range(rows):
        b, j = divmod(row, width)
        if j >= int(valid[b]):
            continue
        loc = int(history[b]) + j
        page = int(blocks[b, loc // page_size])
        for layer in range(num_layers):
            out_k_all[layer][page, loc % page_size] = out_k[row, layer]
            out_v_all[layer][page, loc % page_size] = v[row, layer]
    return out_k_all, out_v_all


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('layers,heads,head_dim,page_size', [(2, 2, 64, 64), (3, 4, 128, 64)])
def test_context_kv_kernel_parity(layers, heads, head_dim, page_size):
    from lmdeploy.pytorch.kernels.cuda.dflash_context_kv import launch_context_kv

    torch.manual_seed(7)
    batch, width = 3, 8
    pages = 6
    history = torch.tensor([0, page_size - 1, page_size * 2], device='cuda', dtype=torch.long)
    valid = torch.tensor([width, 5, 0], device='cuda', dtype=torch.long)
    blocks = torch.stack([torch.randperm(pages)[:4] for _ in range(batch)]).to(device='cuda', dtype=torch.int32)
    opts = dict(device='cuda', dtype=torch.bfloat16)
    kv = torch.randn(batch * width, layers * 2 * heads * head_dim, **opts)
    rope = (torch.randn(batch * width, head_dim, **opts), torch.randn(batch * width, head_dim, **opts))
    norm = torch.randn(layers, head_dim, **opts)
    eps = 1e-6
    shape = (pages, page_size, heads, head_dim)
    keys = [torch.full(shape, 3.25, **opts) for _ in range(layers)]
    values = [torch.full(shape, -1.5, **opts) for _ in range(layers)]
    ref_k, ref_v = _reference(kv, *rope, norm, eps, keys, values, history, blocks, valid)

    launch_context_kv(kv, rope, norm, eps, tuple(keys), tuple(values), history, blocks, valid)
    for layer in range(layers):
        torch.testing.assert_close(keys[layer], ref_k[layer], atol=0.05, rtol=0.02)
        torch.testing.assert_close(values[layer], ref_v[layer], atol=0.05, rtol=0.02)
    # Invalid rows never write: the sentinel survives in every untouched page.
    touched = set()
    for b in range(batch):
        for j in range(int(valid[b])):
            loc = int(history[b]) + j
            touched.add(int(blocks[b, loc // page_size]))
    for layer in range(layers):
        for page in range(pages):
            if page not in touched:
                assert (keys[layer][page] == 3.25).all() and (values[layer][page] == -1.5).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_context_kv_kernel_wide_valid():
    """Every row valid: all pages are written and match the reference."""
    from lmdeploy.pytorch.kernels.cuda.dflash_context_kv import launch_context_kv

    torch.manual_seed(11)
    layers, heads, head_dim, page_size = 1, 2, 64, 64
    batch, width = 2, 4
    pages = 2
    history = torch.tensor([0, 60], device='cuda', dtype=torch.long)
    valid = torch.full((batch, ), width, device='cuda', dtype=torch.long)
    blocks = torch.tensor([[0, 1], [1, 0]], device='cuda', dtype=torch.int32)
    opts = dict(device='cuda', dtype=torch.bfloat16)
    kv = torch.randn(batch * width, layers * 2 * heads * head_dim, **opts)
    rope = (torch.randn(batch * width, head_dim, **opts), torch.randn(batch * width, head_dim, **opts))
    norm = torch.randn(layers, head_dim, **opts)
    eps = 1e-6
    shape = (pages, page_size, heads, head_dim)
    keys = [torch.zeros(shape, **opts)]
    values = [torch.zeros(shape, **opts)]
    ref_k, ref_v = _reference(kv, *rope, norm, eps, keys, values, history, blocks, valid)
    launch_context_kv(kv, rope, norm, eps, tuple(keys), tuple(values), history, blocks, valid)
    torch.testing.assert_close(keys[0], ref_k[0], atol=0.05, rtol=0.02)
    torch.testing.assert_close(values[0], ref_v[0], atol=0.05, rtol=0.02)


def _draft_fixture(hidden, fc_in, layers, heads, head_dim, device, quantized=False, qkv_in=None):
    """GLM-5.3 DFlash2 shape fixture: fc takes fused target features, QKV takes
    the draft hidden size."""
    from types import SimpleNamespace as NS

    from lmdeploy.pytorch.models.qwen3_dflash2 import DFlash2DraftModel

    class _Proj(torch.nn.Module):

        def __init__(self):
            super().__init__()
            rows = 6 * heads * head_dim
            self.weight = torch.nn.Parameter(torch.ones(rows, qkv_in or hidden, device=device, dtype=torch.bfloat16),
                                             requires_grad=False)
            self.bias = None
            self.lora_adapters = None
            self.all_out_features = (4 * heads * head_dim, heads * head_dim, heads * head_dim)

    class _Norm(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(head_dim, device=device, dtype=torch.bfloat16),
                                             requires_grad=False)
            self.eps = 1e-6

    class _Attn(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.qkv_proj = _Proj()
            self.k_norm = _Norm()

    class _Layer(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.self_attn = _Attn()

    class _Draft(DFlash2DraftModel):

        def __init__(self):
            torch.nn.Module.__init__(self)
            self.config = NS(hidden_size=hidden, quantization_config=object() if quantized else None)
            self.layers = torch.nn.ModuleList([_Layer() for _ in range(layers)])
            self.fc = NS(in_features=fc_in)
            self.candidate_selector = object()

        def project_target_hidden(self, hidden):
            return hidden

        def _rotary_pos_emb_for_context(self, projected, position_ids):
            size = (projected.size(0), head_dim)
            return torch.zeros(size, device=projected.device, dtype=torch.bfloat16)

    return _Draft()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_model_packing_accepts_real_draft_shapes():
    """The audited GLM-5.3 draft layout packs; a wrong QKV input axis does
    not."""
    model = _draft_fixture(4096, 5 * 4096, 5, 4, 128, 'cuda')
    assert model.context_kv_packable()
    packed, norm, eps = model.context_kv_weights()
    assert packed.shape == (5 * 2 * 4 * 128, 4096) and norm.shape == (5, 128)
    assert eps == model.layers[0].self_attn.k_norm.eps
    # A quantized draft and a QKV axis that copies the fused fc input are rejected.
    assert not _draft_fixture(4096, 5 * 4096, 5, 4, 128, 'cuda', quantized=True).context_kv_packable()
    assert not _draft_fixture(4096, 5 * 4096, 5, 4, 128, 'cuda', qkv_in=5 * 4096).context_kv_packable()
    with pytest.raises(ValueError):
        _draft_fixture(4096, 5 * 4096, 5, 4, 128, 'cuda', quantized=True).context_kv_weights()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_model_packed_weights_follow_generation():
    """Packed rows are cached per weight generation and rebuilt after
    reload."""
    model = _draft_fixture(4096, 5 * 4096, 5, 4, 128, 'cuda')
    packed, _, _ = model.context_kv_weights()
    assert model.context_kv_weights()[0] is packed
    with torch.no_grad():
        model.layers[0].self_attn.qkv_proj.weight.add_(1)
    assert model.context_kv_weights()[0] is packed  # same generation: still cached
    model._kv_generation = 1
    rebuilt, _, _ = model.context_kv_weights()
    assert rebuilt is not packed
    assert not torch.equal(rebuilt, packed)


def test_plan_matches_tracks_generation_and_cache():
    """A plan is bound to one weight generation and one cache object."""
    from types import SimpleNamespace as NS

    from lmdeploy.pytorch.spec_decode.proposers.context_kv import ContextKV

    model = NS(_kv_generation=0)
    cache = [object()]
    plan = ContextKV.__new__(ContextKV)
    plan.model = model
    plan.cache = cache
    plan.generation = 0
    assert plan.matches(model, cache)
    model._kv_generation = 1
    assert not plan.matches(model, cache)
    assert not plan.matches(model, [object()])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_context_kv_project_and_release_lifecycle():
    """The model projects for both consumers, and an offload releases packed
    rows."""
    model = _draft_fixture(4096, 5 * 4096, 5, 4, 128, 'cuda')
    hidden = torch.ones(3, 4096, device='cuda', dtype=torch.bfloat16)
    kv, rope = model.context_kv_project(hidden, torch.arange(3, device='cuda'))
    assert kv.shape == (3, 5 * 2 * 4 * 128) and rope.shape == (3, 128)

    packed = model.context_kv_weights()[0]
    assert model.context_kv_weights()[0] is packed  # same generation: reused
    size = packed.numel() * packed.element_size()
    baseline = torch.cuda.memory_allocated()
    model.release_context_kv_weights()
    assert '_context_kv_weights' not in model.__dict__
    del packed
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated() <= baseline - size
    # Rebuilding after offload/wakeup yields the same rows.
    _, ref, _ = model.context_kv_weights()
    assert ref.dtype == torch.bfloat16 and ref.shape == (5, 128)


def test_context_kv_run_falls_back_on_av_width_shrink():
    """F24: AV dynamic width shrink (k < captured decode_q_len) falls back to fused instead of crashing."""
    from types import SimpleNamespace as NS

    from lmdeploy.pytorch.spec_decode.proposers.context_kv import ContextKV

    plan = ContextKV.__new__(ContextKV)
    # Captured bucket for batch=1, width=8 (8 rows).
    h_buf = torch.zeros(8, 16)
    table_buf = torch.zeros(1, 4, dtype=torch.int32)
    plan.graphs = {1: (None, (h_buf, None, None, None, table_buf))}
    fused_calls = []
    plan.fused = lambda model, hidden, pos, history, valid, blocks: fused_calls.append(tuple(hidden.shape))

    inputs = NS(
        input_ids=torch.zeros(1, 4, dtype=torch.long),
        seq_length=torch.tensor([4]),
        history_lengths=torch.tensor([10]),
        num_ignored_history=torch.tensor([0]),
        block_offsets=torch.zeros(1, 2, dtype=torch.int32),
        target_position_ids=None,
        is_decoding=True,
        max_q_seqlen=4,
    )
    hidden = torch.zeros(4, 16)  # AV shrank width from 8 -> 4
    valid = torch.tensor([4])
    plan.run(object(), inputs, hidden, valid, NS(window_size=0))
    assert fused_calls == [(4, 16)]
