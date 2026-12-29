# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend GLM-5.3 inference kernels against the unfused reference paths."""
from types import SimpleNamespace

import pytest
import torch

torch_npu = pytest.importorskip('torch_npu')


@pytest.mark.parametrize('n', [1, 4, 33])
def test_glm_mhc(n):
    from lmdeploy.pytorch.backends.ascend.hc_prepost import AscendHCPrePostImpl

    torch.manual_seed(42)
    op = AscendHCPrePostImpl(4, 20, 1e-6)
    x = torch.randn(1, n, 4, 4096, device='npu', dtype=torch.bfloat16)
    mixes = torch.randn(1, n, 24, device='npu')
    scale = torch.tensor([0.7, 0.3, 0.13], device='npu')
    base = torch.randn(24, device='npu')
    pre, post, comb = mixes.split([4, 4, 16], dim=-1)
    pre = torch.sigmoid(pre * scale[0] + base[:4]) + op.eps
    post = 2 * torch.sigmoid(post * scale[1] + base[4:8])
    comb = torch.softmax((comb * scale[2] + base[8:]).unflatten(-1, (4, 4)), dim=-1) + op.eps
    comb = comb / (comb.sum(-2, keepdim=True) + op.eps)
    for _ in range(op.sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + op.eps)
        comb = comb / (comb.sum(-2, keepdim=True) + op.eps)
    expected = (x.float() * pre.unsqueeze(-1)).sum(-2).to(x.dtype), post, comb
    actual = op.pre(x, mixes, scale, base, x.dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('width,checkpoint', [(2, False), (4, False), (8, False), (9, False), (4, True)])
def test_glm_kda_window(width, checkpoint):
    pytest.importorskip('fla_npu.ops.ascendc')
    from lmdeploy.pytorch.backends.ascend.kda import AscendKdaImpl, _flat_state
    from lmdeploy.pytorch.kernels.ascend.triton_ops.kda_state import copy_state_rows

    torch.manual_seed(43)
    impl = AscendKdaImpl()
    # Compare the recurrent paths on identical inputs after convolution.
    impl.conv = SimpleNamespace(forward=lambda x, *args, **kwargs: x)
    ids = torch.tensor([2, 1], device='npu')
    history = torch.tensor([3, 6], device='npu', dtype=torch.int32)
    meta = SimpleNamespace(is_decoding=False, is_multi_token_decoding=True, cache_seqlens=history,
                           state_ids=ids, cu_seqlens=torch.arange(3, device='npu', dtype=torch.int32) * width)
    initial = torch.randn(3, 2, width, 8, 128, 128, device='npu')
    if checkpoint:
        from lmdeploy.pytorch.backends.ascend.kda_state import KDAState
        from lmdeploy.pytorch.config import StateCacheSpec
        cache = SimpleNamespace(num_state_caches=4, runtime_state_slots=3, kda_checkpoint_ring=width, block_size=64)
        specs = [StateCacheSpec('conv', (2, 7, 3072), torch.bfloat16),
                 StateCacheSpec('recurrent', tuple(initial.shape[1:]), torch.float32)]
        state = KDAState(cache, specs, 'npu')
        runtime = state.allocation.tensor_views[1]
        runtime.copy_(initial)
        state.copy_checkpoint([2], [3])
        runtime[2].fill_(0)
        state.copy_checkpoint([3], [2])
        torch.testing.assert_close(runtime[2, :, 0], initial[2, :, 0], rtol=0, atol=0)
        history[0] = 64
        initial = runtime
    flat, stride = _flat_state(initial[:, 1])
    rows = ids * stride + history.remainder(width)
    rows = torch.stack((rows, torch.zeros_like(rows)), dim=1)[:, 0]
    assert not rows.is_contiguous()
    dense = initial.new_empty((2, 8, 128, 128))
    copy_state_rows(flat, dense, src_ids=rows)
    torch.testing.assert_close(dense, flat[rows], atol=0, rtol=0)
    scratch = torch.zeros_like(flat)
    copy_state_rows(dense, scratch, dst_ids=rows)
    torch.testing.assert_close(scratch[rows], dense, atol=0, rtol=0)

    def inputs(channels):
        return torch.randn(1, 2 * width, channels, device='npu', dtype=torch.bfloat16)

    args = (inputs(3 * 1024), inputs(1024), inputs(8), None, None, torch.zeros(8, device='npu'),
            torch.zeros(1024, device='npu'), None)

    # Interleaved layers cannot be flattened into a table of state rows.
    # This exercises the stepwise fallback on the same NPU and state values.
    reference = initial.transpose(1, 2).contiguous().transpose(1, 2)
    assert _flat_state(reference[:, 1])[0] is None
    expected = impl.forward(*args, reference[:, 1], meta, 8, 128, -5.0)
    actual = impl.forward(*args, initial[:, 1], meta, 8, 128, -5.0)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(initial, reference, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('width', [1, 2, 4])
def test_glm_kpool_decode_updates(width):
    from lmdeploy.pytorch.backends.ascend.kpool import update_cache
    from lmdeploy.pytorch.kernels.ascend.triton_ops.kpool import update_pools

    torch.manual_seed(45)
    ids = torch.tensor([2, 1], device='npu')
    history = torch.tensor([63, 66], device='npu', dtype=torch.int32)
    table = torch.tensor([[2, 3], [1, 4]], device='npu', dtype=torch.int32)
    meta = SimpleNamespace(is_decoding=True, kv_seqlens=history + width, block_offsets=table,
                           q_seqlens=torch.full_like(history, width))

    def rand(*shape):
        return torch.randn(*shape, device='npu', dtype=torch.bfloat16)

    key, score = rand(2 * width, 128), rand(2 * width, 128)
    ape = rand(4, 128)
    cache = rand(5, 16, 1, 128)
    expected = cache.clone()
    indexer = SimpleNamespace(index_kpool=4, index_kpool_compress_ape=ape, get_block_cache=lambda: expected)
    shape = (3, 2, width, 4, 128) if width > 1 else (3, 2, 4, 128)
    tails = (rand(*shape), rand(*shape))
    reference = tuple(t.clone() for t in tails)
    # A non-contiguous key selects the Torch fallback without changing its values.
    strided_key = key.t().contiguous().t()
    assert not strided_key.is_contiguous()
    update_cache(indexer, (strided_key, score), tuple(t[:, 1] for t in reference), ids, meta)
    assert update_pools(key, score, tails[0][:, 1], tails[1][:, 1], ids, history, cache, table, ape, width)
    torch.testing.assert_close(cache, expected)
    torch.testing.assert_close(tails, reference, rtol=0, atol=0)


def test_glm_kpool_expand():
    from lmdeploy.pytorch.kernels.ascend.triton_ops.kpool import expand_indices
    from lmdeploy.pytorch.nn.kpool import kpool_expand_selected_groups

    lengths = torch.tensor([0, 1, 4, 7, 2047, 2048, 2051, 2052, 2055, 8193])
    ranks = torch.arange(512).expand(lengths.numel(), -1)
    picked = ranks.flip(1).contiguous() + 1
    selected = torch.where(lengths[:, None] // 4 > 512, picked, ranks)
    expected = kpool_expand_selected_groups(selected, lengths // 4, 4, 2048, seq_lens=lengths)
    strided = picked.npu().t().contiguous().t()
    assert not strided.is_contiguous()
    actual = expand_indices(strided, lengths.npu(), 2048, 4)
    torch.testing.assert_close(actual.cpu(), expected)
    dense = expand_indices(None, lengths[:7].npu(), 2048, 4)
    torch.testing.assert_close(dense.cpu(), expected[:7])


@pytest.mark.parametrize('drafts', [0, 3])
def test_glm_kda_packed_prefill_conv(drafts):
    from lmdeploy.pytorch.backends.ascend.causal_conv1d import AscendCausalConv1dImpl

    torch.manual_seed(17)
    channels = 3 * 128
    x = torch.randn(1, 21, channels, device='npu', dtype=torch.bfloat16)
    weight = torch.randn(channels, 1, 4, device='npu')
    # One- and two-token continuations need the previous state for the write as well.
    state = torch.randn(5, 2, 4 + drafts, channels, device='npu', dtype=x.dtype)
    cu = torch.tensor([0, 1, 3, 6, 21], device='npu', dtype=torch.int32)
    history = torch.tensor([6, 13, 0, 8], device='npu')
    offsets = None
    if drafts:
        end = history + cu[1:] - cu[:-1]
        slots = torch.arange(-4, 0, device='npu')
        offsets = ((history[:, None] + slots[1:]) % 7, (end[:, None] + slots) % 7)
    meta = SimpleNamespace(is_decoding=False, is_multi_token_decoding=False, cu_seqlens=cu,
                           conv_state_indices=torch.tensor([3, 2, 4, 1], device='npu', dtype=torch.int32),
                           has_initial_state=history > 0, spec_conv_offsets=offsets)
    conv = AscendCausalConv1dImpl(use_kda=True)

    states = state.clone()
    read_offsets, write_offsets = offsets if offsets is not None else (None, None)
    expected = conv.causal_conv1d_fn(
        x.squeeze(0).t(), weight[:, 0], None, activation='silu', conv_states=states[:, 1].transpose(1, 2),
        use_unfold=True, has_initial_state=meta.has_initial_state, cache_indices=meta.conv_state_indices,
        query_start_loc=cu, read_conv_offsets=read_offsets, write_conv_offsets=write_offsets)
    actual = conv.forward(x, weight, None, state[:, 1], meta, 'silu')
    expected = expected.t().unsqueeze(0)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(state, states, rtol=0, atol=0)


@pytest.mark.parametrize('rows', [257, 1024])
def test_glm_kda_tiled_norm(rows):
    from lmdeploy.pytorch.kernels.ascend.triton_ops.rms_norm_gated import rmsnorm_fn

    torch.manual_seed(19)
    x, gate = torch.randn(rows, 256, device='npu', dtype=torch.bfloat16).chunk(2, dim=1)
    weight = torch.randn(128, device='npu', dtype=torch.bfloat16)
    # Batches below 256 rows use the single-row reduction.
    reference = torch.cat([
        rmsnorm_fn(x_part, weight, None, z=gate_part, activation='sigmoid')
        for x_part, gate_part in zip(x.split(128), gate.split(128))
    ])
    tiled = rmsnorm_fn(x, weight, None, z=gate, activation='sigmoid')
    torch.testing.assert_close(tiled, reference, rtol=1e-2, atol=1e-3)


def test_glm_pool_key_indexer():
    from lmdeploy.pytorch.kernels.ascend.pool_key_indexer import _get_indexer, build_pool_key_metadata, select_pool_keys
    from lmdeploy.pytorch.kernels.ascend.utils import SocVersion

    if not SocVersion.is_A3() or _get_indexer() is None:
        pytest.skip('Requires A3 and CANN PoolKeyIndexer')
    table = torch.arange(1, 34, dtype=torch.int32, device='npu').expand(2, -1).contiguous()
    meta = SimpleNamespace(block_size=64, is_decoding=True, is_multi_token_decoding=True,
                           kv_seqlens=torch.tensor([2063, 0], device='npu'), block_offsets=table)
    # Ordinary one-token decode still uses the fallback selector.
    assert build_pool_key_metadata(meta, 2, 4, 2048) is None
    selection = build_pool_key_metadata(meta, 8, 4, 2048)
    assert selection is not None
    cache = torch.full((34, 16, 1, 128), -1., device='npu', dtype=torch.bfloat16)
    cache[1:33] = 1
    query = torch.ones((8, 32, 128), device='npu', dtype=torch.bfloat16)
    gates = torch.ones((8, 32), device='npu', dtype=torch.bfloat16)
    actual = select_pool_keys(query, gates, cache, selection, 2048, 4, 128**-0.5).cpu()
    # The first 512 pools win regardless of tie ordering. The incomplete
    # pool may contribute only tokens visible at this position.
    history = torch.arange(2048, dtype=torch.int32).expand(4, -1)
    torch.testing.assert_close(actual[:4, :2048].sort(dim=-1).values, history)
    for row in range(4):
        assert actual[row, 2048:].tolist() == list(range(2060, 2060 + row)) + [-1] * (3 - row)
    assert (actual[4:] == -1).all()


@pytest.mark.parametrize('method', ['FLOAT', 'W8A8_DYNAMIC', 'W8A8'])
def test_glm_modelslim_kv_b_absorption(method):
    from lmdeploy.pytorch.config import QuantizationConfig
    from lmdeploy.pytorch.devices import DeviceContext, get_device_manager
    from lmdeploy.pytorch.model_inputs import BuildModelContext
    from lmdeploy.pytorch.models.glm5_next import Glm5NextForConditionalGeneration, Glm5NextSparseAttention
    from lmdeploy.pytorch.models.patch import build_model_context
    from lmdeploy.pytorch.weight_loader.model_weight_loader import process_weights_after_loading

    prefix = 'model.language_model.layers.0.self_attn.kv_b_proj.'
    quant = dict(quant_method='modelslim', quant_dtype='int8', quant_description={prefix + 'weight': method})
    cfg = SimpleNamespace(quantization_config=quant, hidden_size=128, num_attention_heads=2, q_lora_rank=64,
                          kv_lora_rank=64, qk_nope_head_dim=64, qk_rope_head_dim=0, v_head_dim=64, rms_norm_eps=1e-6,
                          attention_bias=False, num_hidden_layers=1, linear_layer_ids=[], full_attention_layer_ids=[0],
                          index_topk=2048, index_kpool=4, index_n_heads=32, index_head_dim=128,
                          n_routed_experts=0, tie_word_embeddings=False)
    ctx = BuildModelContext(quant_config=QuantizationConfig.from_config(cfg))
    with get_device_manager().context(DeviceContext('ascend')), build_model_context(ctx):
        attn = Glm5NextSparseAttention(cfg, 0, dtype=torch.bfloat16, device=torch.device('npu'))
    model = Glm5NextForConditionalGeneration.__new__(Glm5NextForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.config = cfg
    model.quantization_config = quant
    model._load_buffers = {}
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.model.layers[0].self_attn = attn
    weight = torch.arange(256 * 64).reshape(256, 64).remainder(17).sub(8).to(torch.int8)
    # An odd denominator avoids exact BF16 rounding ties after the FP32
    # activation scale is folded and recovered on different devices.
    scale = torch.arange(1, 257).float().view(-1, 1) / (257 if method == 'W8A8' else 256)
    expected = (weight * scale).bfloat16()
    if method == 'FLOAT':
        checkpoint = dict(weight=expected)
    elif method == 'W8A8_DYNAMIC':
        checkpoint = dict(weight=weight, weight_scale=scale)
    else:
        checkpoint = dict(weight=weight, deq_scale=scale.flatten() * 0.371, input_scale=torch.tensor([0.371]),
                          input_offset=torch.zeros(1, dtype=torch.int8), quant_bias=torch.zeros(256, dtype=torch.int32))
    model.load_weights((prefix + name, value) for name, value in checkpoint.items())
    if method == 'W8A8':
        torch.testing.assert_close(attn.kv_b_proj.input_scale.cpu(), checkpoint['input_scale'], rtol=0, atol=0)
    process_weights_after_loading(attn)
    kc, vc = expected.reshape(2, 128, 64).chunk(2, dim=1)
    torch.testing.assert_close(attn.kc.weight.cpu(), kc, rtol=0, atol=0)
    torch.testing.assert_close(attn.vc.weight.cpu(), vc.transpose(1, 2), rtol=0, atol=0)
    assert attn.kv_b_proj.weight.dtype == checkpoint['weight'].dtype


def test_glm_float_expert_activation():
    from lmdeploy.pytorch.kernels.ascend.moe import apply_mlp
    from lmdeploy.pytorch.models.glm5_next import Glm5NextMoE

    x = torch.full((16, 128), 20.0, dtype=torch.bfloat16, device='npu')
    down = torch.eye(128, dtype=x.dtype, device=x.device).unsqueeze(0)
    up = torch.cat([down, down], dim=1)
    counts = torch.tensor([16], device=x.device, dtype=torch.int64)
    out = apply_mlp(x, up, down, counts, act_func=Glm5NextMoE.fused_moe_act_func)
    torch.testing.assert_close(out, torch.full_like(x, 100))
