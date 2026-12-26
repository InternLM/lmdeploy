# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch


def _has_gdn_prefill_deps() -> bool:
    try:
        import fla  # noqa: F401
        import tilelang  # noqa: F401
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    except Exception:
        return False


def _reference_conv_silu_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    history: torch.Tensor,
    cu_seqlens: torch.Tensor,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32-accumulated width-4 depthwise conv + SiLU cast to BF16."""
    w = weight.reshape(weight.size(0), 4).double()
    pieces = []
    units = history.size(0)
    for row in range(input_ids.numel()):
        start = int(cu_seqlens[row].item())
        end = int(cu_seqlens[row + 1].item())
        seq = x[0, start:end].float()
        slot = int(input_ids[row].item())
        if 0 <= slot < units:
            past = history[slot].transpose(0, 1).float()
        else:
            past = torch.zeros((3, x.size(-1)), device=x.device, dtype=torch.float32)
        padded = torch.cat([past, seq], dim=0).double()
        acc = torch.zeros_like(seq)
        for tap in range(4):
            # Round once per tap, as in the fused FP32 multiply-add.
            acc = (acc.double() + padded[tap:tap + (end - start)] * w[:, tap]).float()
        conv = (torch.sigmoid(acc) * acc).to(torch.bfloat16)
        pieces.append(conv)
    return torch.cat(pieces, dim=0).unsqueeze(0)


@pytest.mark.skipif(not _has_gdn_prefill_deps(), reason='CUDA BF16, triton, tilelang and fla are required')
def test_can_use_indexed_gdn_prefill_contracts():
    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import CudaCompactGatedDeltaMeta
    from lmdeploy.pytorch.backends.gated_delta_rule import GatedDeltaReplayState
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata
    from lmdeploy.pytorch.kernels.cuda.gdn_prefill_conv import can_use_indexed_gdn_prefill

    lengths = [8, 19]
    total = sum(lengths)
    heads, ratio, head_dim = 4, 2, 128
    channels = heads * (2 + ratio) * head_dim
    prefill = SSMPrefillMetadata.from_lengths(lengths, [0, 8]).to_device('cuda')
    ids = SSMStateMetadata(
        torch.tensor([[1], [2]], device='cuda', dtype=torch.int64),
        torch.tensor([0, 1], device='cuda', dtype=torch.int64),
        torch.tensor([[1], [2]], device='cuda', dtype=torch.int64),
    )
    meta = CudaCompactGatedDeltaMeta(total, False, ids, prefill)

    x = torch.randn(1, total, channels, device='cuda', dtype=torch.bfloat16)
    w3d = torch.randn(channels, 1, 4, device='cuda', dtype=torch.bfloat16)
    w2d = w3d.squeeze(1).contiguous()
    b = torch.randn(1, total, heads * ratio, device='cuda', dtype=torch.bfloat16)
    a = torch.randn(1, total, heads * ratio, device='cuda', dtype=torch.bfloat16)
    history = torch.zeros(4, channels, 3, device='cuda', dtype=torch.bfloat16)

    base_kwargs = dict(
        x=x,
        conv_weight=w3d,
        conv_bias=None,
        conv_activation='silu',
        b=b,
        a=a,
        history=history,
        meta=meta,
        head_k_dim=head_dim,
        head_v_dim=head_dim,
        ratio=ratio,
        use_qk_l2norm_in_kernel=True,
    )
    assert can_use_indexed_gdn_prefill(**base_kwargs) is True
    assert can_use_indexed_gdn_prefill(**{**base_kwargs, 'conv_weight': w2d}) is True
    assert can_use_indexed_gdn_prefill(**{
        **base_kwargs,
        'x': x.half(),
        'conv_weight': w3d.half(),
        'b': b.half(),
        'a': a.half(),
        'history': history.half(),
    }) is True

    padded_x = torch.randn(1, total, channels + 64, device='cuda', dtype=torch.bfloat16)[:, :, :channels]
    padded_ba = torch.randn(1, total, heads * ratio * 2, device='cuda', dtype=torch.bfloat16)
    b_slice, a_slice = padded_ba.split(heads * ratio, dim=-1)
    assert can_use_indexed_gdn_prefill(**{**base_kwargs, 'x': padded_x, 'b': b_slice, 'a': a_slice}) is True

    decode_meta = CudaCompactGatedDeltaMeta(2, True, ids, None)
    no_prefill_meta = SimpleNamespace(is_decoding=False, ssm_prefill_meta=None, ssm_state_meta=ids)
    aux_ids = SSMStateMetadata(
        torch.empty((2, 0), device='cuda', dtype=torch.int64),
        torch.tensor([-1, -1], device='cuda', dtype=torch.int64),
        torch.tensor([[-1], [-1]], device='cuda', dtype=torch.int64),
    )
    replay_meta = SimpleNamespace(is_decoding=False, ssm_prefill_meta=prefill, ssm_state_meta=aux_ids)
    short_prefill = SSMPrefillMetadata.from_lengths([8], [0]).to_device('cuda')
    short_prefill_meta = SimpleNamespace(is_decoding=False, ssm_prefill_meta=short_prefill, ssm_state_meta=ids)
    short_replay_meta = SimpleNamespace(is_decoding=False, ssm_prefill_meta=short_prefill, ssm_state_meta=aux_ids)
    assert can_use_indexed_gdn_prefill(**{
        **base_kwargs,
        'x': x[:, :8],
        'b': b[:, :8],
        'a': a[:, :8],
        'meta': short_prefill_meta,
    }) is True
    assert can_use_indexed_gdn_prefill(**{
        **base_kwargs,
        'x': x[:, :8],
        'b': b[:, :8],
        'a': a[:, :8],
        'meta': short_replay_meta,
        'replay': True,
    }) is True
    replay_state = GatedDeltaReplayState(history, history, history, history, history, None, shared_conv_state=history)
    invalid_cases = [
        {'meta': decode_meta},
        {'meta': no_prefill_meta},
        {'meta': replay_meta},
        {'x': x[:, :9], 'b': b[:, :9], 'a': a[:, :9], 'meta': short_prefill_meta},
        {'x': x[:, :9], 'b': b[:, :9], 'a': a[:, :9], 'meta': short_replay_meta, 'replay': True},
        {'history': replay_state},
        {'use_qk_l2norm_in_kernel': False},
        {'conv_bias': torch.zeros(channels, device='cuda', dtype=torch.bfloat16)},
        {'conv_activation': 'gelu'},
        {'x': x.float(), 'conv_weight': w3d.float(), 'b': b.float(), 'a': a.float(), 'history': history.float()},
        {'x': x.half(), 'conv_weight': w3d.half(), 'b': b.half(), 'a': a.half()},
        {'x': x.expand(2, -1, -1)},
        {'x': x[:, :0], 'b': b[:, :0], 'a': a[:, :0]},
        {
            'x': torch.empty((1, 32769, channels), device='cuda', dtype=torch.bfloat16),
            'b': torch.empty((1, 32769, heads * ratio), device='cuda', dtype=torch.bfloat16),
            'a': torch.empty((1, 32769, heads * ratio), device='cuda', dtype=torch.bfloat16),
        },
        {'x': x[:, :, ::2]},
        {'head_v_dim': 64},
        {'head_k_dim': 96, 'head_v_dim': 96},
        {'head_k_dim': 512, 'head_v_dim': 512},
        {'ratio': 0},
        {'b': torch.randn(1, total, heads * ratio + 1, device='cuda', dtype=torch.bfloat16)},
        {'b': b[:, :, ::2], 'a': a[:, :, ::2]},
        {'history': history[:, :-1, :]},
        {'history': torch.zeros(4, channels, 4, device='cuda', dtype=torch.bfloat16)},
        {'conv_weight': torch.empty((4, channels), device='cuda', dtype=torch.bfloat16).t()},
        {'conv_weight': torch.randn(channels, 1, 5, device='cuda', dtype=torch.bfloat16)},
    ]
    for override in invalid_cases:
        assert can_use_indexed_gdn_prefill(**{**base_kwargs, **override}) is False


def test_qwen3_5_replayssm_decode_bypasses_fused_mixer():
    from lmdeploy.pytorch.backends.gated_delta_rule import GatedDeltaReplayState
    from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5GatedDeltaNet

    value = torch.zeros(1, 1, 128)
    state = GatedDeltaReplayState(value, value, value, value, value, None, shared_conv_state=value)

    class ReachedConv(Exception):
        pass

    def conv(x, conv_state, metadata):
        assert conv_state is state
        raise ReachedConv

    def forbidden_mixer(*args, **kwargs):
        raise AssertionError('ReplaySSM must not route through fused forward_mixer')

    model = SimpleNamespace(
        allow_fused_prefill=True,
        in_proj_qkv=lambda x: value,
        in_proj_z=lambda x: value,
        in_proj_ba=lambda x: value,
        head_v_dim=128,
        fix_ba_ordering=lambda x: (value, value),
        conv1d=conv,
        gated_delta=SimpleNamespace(forward_mixer=forbidden_mixer),
    )
    with pytest.raises(ReachedConv):
        Qwen3_5GatedDeltaNet.forward(model, value, state, SimpleNamespace(is_decoding=True))


@pytest.mark.skipif(not _has_gdn_prefill_deps(), reason='CUDA BF16, triton, tilelang and fla are required')
@pytest.mark.parametrize('head_dim,ratio', [(128, 2), (64, 1), (128, 4)])
@pytest.mark.parametrize('weight_2d', [False, True])
@torch.inference_mode()
def test_conv_prepare_matches_reference_across_boundaries_and_strides(head_dim: int, ratio: int, weight_2d: bool):
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata
    from lmdeploy.pytorch.kernels.cuda.causal_conv1d import indexed_causal_conv1d_fwd
    from lmdeploy.pytorch.kernels.cuda.gated_delta_preprocess import gated_delta_preprocess
    from lmdeploy.pytorch.kernels.cuda.gdn_prefill_conv import conv_prepare

    torch.manual_seed(17)
    lengths = [1, 2, 3, 19, 67]
    histories = [0, 16, 32, 0, 64]
    total = sum(lengths)
    heads = 4
    v_heads = heads * ratio
    channels = heads * (2 + ratio) * head_dim

    prefill = SSMPrefillMetadata.from_lengths(lengths, histories).to_device('cuda')
    input_ids = torch.tensor([0, 2, 3, -1, 5], device='cuda', dtype=torch.int64)

    x_buf = torch.randn(1, total, channels + 32, device='cuda', dtype=torch.bfloat16)
    x = x_buf[:, :, :channels]
    ba_buf = torch.randn(1, total, v_heads * 2 + 16, device='cuda', dtype=torch.bfloat16)
    b = ba_buf[:, :, :v_heads]
    a_sliced = ba_buf[:, :, v_heads:2 * v_heads]
    a_sliced[:, ::7, 0] = 28.0

    w = (torch.randn(channels, 4, device='cuda', dtype=torch.bfloat16)
         if weight_2d else torch.randn(channels, 1, 4, device='cuda', dtype=torch.bfloat16))
    hist_backing = torch.randn(7, channels + 16, 3, device='cuda', dtype=torch.bfloat16)
    hist_backing[0].zero_()
    history = hist_backing[:, :channels, :]

    dt_bias = torch.randn(v_heads, device='cuda', dtype=torch.bfloat16)
    a_scale = -torch.rand(v_heads, device='cuda', dtype=torch.float32) - 0.1

    q_exp, k_exp, v_out, beta_out, g_out = conv_prepare(
        x,
        w,
        history,
        prefill.seq_idx,
        prefill.cu_seqlens,
        input_ids,
        b,
        a_sliced,
        dt_bias,
        a_scale,
        head_dim=head_dim,
        ratio=ratio,
        expand_qk=True,
    )
    q_unexp, k_unexp, v_unexp, beta_unexp, g_unexp = conv_prepare(
        x,
        w,
        history,
        prefill.seq_idx,
        prefill.cu_seqlens,
        input_ids,
        b,
        a_sliced,
        dt_bias,
        a_scale,
        head_dim=head_dim,
        ratio=ratio,
        expand_qk=False,
    )

    assert q_unexp.shape == (1, total, heads, head_dim)
    assert q_exp.shape == (1, total, v_heads, head_dim)
    assert torch.equal(q_unexp.repeat_interleave(ratio, dim=2), q_exp)
    assert torch.equal(k_unexp.repeat_interleave(ratio, dim=2), k_exp)
    assert torch.equal(v_unexp, v_out)
    assert torch.equal(beta_unexp, beta_out)
    assert torch.equal(g_unexp, g_out)

    # Compare exactly against the production convolution. PyTorch's sigmoid
    # can round to the adjacent BF16 value near a rounding boundary.
    conv_ref = indexed_causal_conv1d_fwd(
        x.transpose(1, 2), w.reshape(channels, 4), history, input_ids, torch.full_like(input_ids, -1),
        seq_idx=prefill.seq_idx, cu_seqlens=prefill.cu_seqlens, activation='silu').transpose(1, 2)
    torch_ref = _reference_conv_silu_bf16(x, w, history, prefill.cu_seqlens, input_ids)
    torch.testing.assert_close(conv_ref, torch_ref, rtol=torch.finfo(torch.bfloat16).eps, atol=0)
    q_raw, k_raw, v_raw = torch.split(conv_ref, [heads * head_dim, heads * head_dim, v_heads * head_dim], dim=-1)
    q_raw = q_raw.unflatten(-1, (heads, head_dim))
    k_raw = k_raw.unflatten(-1, (heads, head_dim))
    v_ref = v_raw.unflatten(-1, (v_heads, head_dim))
    q_ref, k_ref, beta_ref, g_ref = gated_delta_preprocess(
        q_raw, k_raw, b, a_sliced, dt_bias, a_scale, ratio, init_token_mask=None, apply_qk_l2norm=True)

    torch.testing.assert_close(v_out, v_ref, rtol=0, atol=0)
    torch.testing.assert_close(beta_out, beta_ref, rtol=0, atol=0)
    torch.testing.assert_close(g_out, g_ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(q_exp, q_ref, rtol=0, atol=1e-3)
    torch.testing.assert_close(k_exp, k_ref, rtol=0, atol=1e-3)


@pytest.mark.skipif(not _has_gdn_prefill_deps(), reason='CUDA BF16, triton, tilelang and fla are required')
@pytest.mark.parametrize('in_place_slots', [False, True])
@pytest.mark.parametrize('with_checkpoints', [False, True])
@torch.inference_mode()
def test_forward_mixer_fused_matches_unfused_and_checkpoints(in_place_slots: bool, with_checkpoints: bool):
    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import CudaCompactGatedDeltaMeta, CudaGatedDeltaRuleImpl
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata
    from lmdeploy.pytorch.kernels.cuda.gdn_prefill_conv import try_indexed_gdn_prefill
    from lmdeploy.pytorch.nn.gated_delta import CausalConv1d

    torch.manual_seed(42)
    lengths = [2, 67, 131]
    histories = [16, 0, 64]
    total = sum(lengths)
    heads, ratio, head_dim = 4, 2, 128
    key_dim = heads * head_dim
    value_dim = heads * ratio * head_dim
    channels = 2 * key_dim + value_dim

    in_slots = [1, 0, 3]
    out_slots = [1, 2, 3] if in_place_slots else [4, 5, 6]
    ckpt_ids = [0, 7, 8] if with_checkpoints else None
    ckpt_offsets = [0, 64, 128] if with_checkpoints else None

    prefill = SSMPrefillMetadata.from_lengths(
        lengths, histories, checkpoint_ids=ckpt_ids, checkpoint_offsets=ckpt_offsets).to_device('cuda')
    ids = SSMStateMetadata(
        torch.tensor([[s] for s in out_slots], device='cuda', dtype=torch.int64),
        torch.tensor(in_slots, device='cuda', dtype=torch.int64),
        torch.tensor([[s] for s in out_slots], device='cuda', dtype=torch.int64),
    )
    meta = CudaCompactGatedDeltaMeta(total, False, ids, prefill)

    conv = CausalConv1d(
        channels,
        channels,
        4,
        split=[key_dim, key_dim, value_dim],
        bias=False,
        groups=channels,
        dtype=torch.bfloat16,
        device='cuda',
    )
    conv.causal_conv1d_func.impl.indexed_state = True
    torch.nn.init.normal_(conv.weight, std=0.05)
    impl = CudaGatedDeltaRuleImpl(indexed_state=True)

    mixed_qkv = torch.randn(1, total, channels, device='cuda', dtype=torch.bfloat16) * 0.25
    b = torch.randn(1, total, heads * ratio, device='cuda', dtype=torch.bfloat16)
    a = torch.randn(1, total, heads * ratio, device='cuda', dtype=torch.bfloat16)
    dt_bias = torch.randn(heads * ratio, device='cuda', dtype=torch.bfloat16) * 0.1
    a_log_exp = -torch.rand(heads * ratio, device='cuda', dtype=torch.float32) - 0.05

    num_units = 10
    conv_init = torch.randn(num_units, channels, 3, device='cuda', dtype=torch.bfloat16) * 0.1
    conv_init[0].zero_()
    rec_init = torch.randn(num_units, heads * ratio, head_dim, head_dim, device='cuda', dtype=torch.float32) * 0.05
    rec_init[0].zero_()

    conv_fused = conv_init.clone()
    rec_fused = rec_init.clone()
    conv_unfused = conv_init.clone()
    rec_unfused = rec_init.clone()

    y_fused = impl.forward_mixer(
        mixed_qkv,
        conv,
        conv.weight,
        conv.bias,
        'silu',
        b,
        a,
        dt_bias,
        a_log_exp,
        conv_fused,
        rec_fused,
        meta,
        key_dim,
        value_dim,
        head_dim,
        head_dim,
        ratio,
        True,
        allow_fused_prefill=True,
    )
    y_unfused = impl.forward_mixer(
        mixed_qkv,
        conv,
        conv.weight,
        conv.bias,
        'silu',
        b,
        a,
        dt_bias,
        a_log_exp,
        conv_unfused,
        rec_unfused,
        meta,
        key_dim,
        value_dim,
        head_dim,
        head_dim,
        ratio,
        True,
        allow_fused_prefill=False,
    )

    assert torch.equal(conv_fused, conv_unfused)
    torch.testing.assert_close(y_fused, y_unfused, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(rec_fused, rec_unfused, rtol=1e-4, atol=1e-4)

    written = set(out_slots) | ({7, 8} if with_checkpoints else set())
    untouched = [u for u in range(num_units) if u not in written]
    assert torch.equal(conv_fused[untouched], conv_init[untouched])
    assert torch.equal(rec_fused[untouched], rec_init[untouched])

    layer = SimpleNamespace(
        conv1d=conv,
        dt_bias=dt_bias,
        get_A_log_exp=lambda: a_log_exp,
        head_k_dim=head_dim,
        head_v_dim=head_dim,
        kv_ratio=ratio,
        gated_delta=SimpleNamespace(use_qk_l2norm_in_kernel=True),
    )
    conv_layer = conv_init.clone()
    rec_layer = rec_init.clone()
    y_layer = try_indexed_gdn_prefill(layer, mixed_qkv, b, a, conv_layer, rec_layer, meta)
    assert y_layer is not None
    assert torch.equal(y_layer, y_fused)
    assert torch.equal(conv_layer, conv_fused)
    assert torch.equal(rec_layer, rec_fused)


@pytest.mark.skipif(not _has_gdn_prefill_deps(), reason='CUDA BF16, triton, tilelang and fla are required')
@torch.inference_mode()
def test_piecewise_forward_mixer_single_split_and_padded_replay():
    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import CudaCompactGatedDeltaMeta, CudaGatedDeltaRuleImpl
    from lmdeploy.pytorch.backends.cuda.graph_runner.piecewise import (
        GraphStep,
        ReusableBridgePool,
        piecewise_graph_execution,
        trace_piecewise_cuda_graph,
    )
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata
    from lmdeploy.pytorch.nn.gated_delta import CausalConv1d

    torch.manual_seed(7)
    bucket = 256
    heads, ratio, head_dim = 4, 2, 128
    key_dim = heads * head_dim
    value_dim = heads * ratio * head_dim
    channels = 2 * key_dim + value_dim

    conv = CausalConv1d(
        channels,
        channels,
        4,
        split=[key_dim, key_dim, value_dim],
        bias=False,
        groups=channels,
        dtype=torch.bfloat16,
        device='cuda',
    )
    conv.causal_conv1d_func.impl.indexed_state = True
    torch.nn.init.normal_(conv.weight, std=0.02)
    impl = CudaGatedDeltaRuleImpl(indexed_state=True)
    impl.enable_piecewise_cuda_graph()
    conv.causal_conv1d_func.impl.enable_piecewise_cuda_graph()

    dt_bias = torch.randn(heads * ratio, device='cuda', dtype=torch.bfloat16)
    a_log_exp = -torch.rand(heads * ratio, device='cuda', dtype=torch.float32) - 0.1
    in_qkv = torch.nn.Linear(256, channels, bias=False, device='cuda', dtype=torch.bfloat16)
    in_ba = torch.nn.Linear(256, heads * ratio * 2, bias=False, device='cuda', dtype=torch.bfloat16)
    out_proj = torch.nn.Linear(value_dim, 256, bias=False, device='cuda', dtype=torch.bfloat16)

    conv_pool_pcg = torch.zeros(8, channels, 3, device='cuda', dtype=torch.bfloat16)
    rec_pool_pcg = torch.zeros(8, heads * ratio, head_dim, head_dim, device='cuda', dtype=torch.float32)

    def make_meta(lengths, in_slots, out_slots):
        ids = SSMStateMetadata(
            torch.tensor([[s] for s in out_slots], device='cuda', dtype=torch.int64),
            torch.tensor(in_slots, device='cuda', dtype=torch.int64),
            torch.tensor([[s] for s in out_slots], device='cuda', dtype=torch.int64),
        )
        prefill = SSMPrefillMetadata.from_lengths(lengths, [0] * len(lengths)).to_device('cuda')
        return CudaCompactGatedDeltaMeta(sum(lengths), False, ids, prefill)

    capture_meta = make_meta([bucket], [0], [1])

    def fail_conv(*args, **kwargs):
        raise AssertionError('unexpected unfused convolution fallback')

    def block_forward(h, meta):
        qkv = in_qkv(h)
        b, a = torch.split(in_ba(h), [heads * ratio, heads * ratio], dim=-1)
        y = impl.forward_mixer(
            qkv,
            fail_conv,
            conv.weight,
            conv.bias,
            'silu',
            b,
            a,
            dt_bias,
            a_log_exp,
            conv_pool_pcg,
            rec_pool_pcg,
            meta,
            key_dim,
            value_dim,
            head_dim,
            head_dim,
            ratio,
            True,
            allow_fused_prefill=True,
        )
        return out_proj(y.flatten(-2, -1))

    ex_h = torch.randn(1, bucket, 256, device='cuda', dtype=torch.bfloat16)
    bridge_pool = ReusableBridgePool()
    with piecewise_graph_execution(raw_tokens=bucket, token_bucket=bucket):
        block_forward(ex_h, capture_meta)
        plan = trace_piecewise_cuda_graph(
            lambda h: block_forward(h, capture_meta),
            (ex_h,),
            warmup_iterations=0,
            bridge_pool=bridge_pool,
            frame_inputs={'meta': capture_meta},
        )

    graph_steps = [s for s in plan.steps if isinstance(s, GraphStep)]
    assert len(graph_steps) == 2

    lengths = [67, 131]
    raw_tokens = sum(lengths)
    live_meta = make_meta(lengths, [2, 3], [4, 5])
    conv_pool_pcg.normal_(std=0.05)
    rec_pool_pcg.normal_(std=0.05)
    conv_pool_ref = conv_pool_pcg.clone()
    rec_pool_ref = rec_pool_pcg.clone()

    h_raw = torch.randn(1, raw_tokens, 256, device='cuda', dtype=torch.bfloat16)
    h_padded = torch.zeros(1, bucket, 256, device='cuda', dtype=torch.bfloat16)
    h_padded[:, :raw_tokens].copy_(h_raw)

    with piecewise_graph_execution(raw_tokens=raw_tokens, token_bucket=bucket):
        out_pcg = plan.replay_with_input_binder(
            lambda static_inputs: static_inputs[0].copy_(h_padded),
            frame_inputs={'meta': live_meta},
        )[:, :raw_tokens].clone()

    qkv_ref = in_qkv(h_raw)
    b_ref, a_ref = torch.split(in_ba(h_raw), [heads * ratio, heads * ratio], dim=-1)
    y_ref = impl.forward_mixer(
        qkv_ref,
        conv,
        conv.weight,
        conv.bias,
        'silu',
        b_ref,
        a_ref,
        dt_bias,
        a_log_exp,
        conv_pool_ref,
        rec_pool_ref,
        live_meta,
        key_dim,
        value_dim,
        head_dim,
        head_dim,
        ratio,
        True,
        allow_fused_prefill=False,
    )
    out_ref = out_proj(y_ref.flatten(-2, -1))

    torch.testing.assert_close(out_pcg, out_ref, rtol=1e-2, atol=1e-2)
    assert torch.equal(conv_pool_pcg[4:6], conv_pool_ref[4:6])
    torch.testing.assert_close(rec_pool_pcg[4:6], rec_pool_ref[4:6], rtol=1e-4, atol=1e-4)


def _count_cached_binaries(kernel) -> int:
    device_caches = getattr(kernel, 'device_caches', None)
    if device_caches is not None:
        return sum(len(entry[0]) for entry in device_caches.values())
    cache = kernel.cache
    if not cache:
        return 0
    first = next(iter(cache.values()))
    if isinstance(first, dict):
        return sum(len(entry) for entry in cache.values())
    return len(cache)


@pytest.mark.skipif(not _has_gdn_prefill_deps(), reason='CUDA BF16, triton, tilelang and fla are required')
@torch.inference_mode()
def test_conv_prepare_reuses_binary_across_history_units():
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata
    from lmdeploy.pytorch.kernels.cuda.causal_conv1d import indexed_causal_conv1d_fwd
    from lmdeploy.pytorch.kernels.cuda.gated_delta_preprocess import gated_delta_preprocess
    from lmdeploy.pytorch.kernels.cuda.gdn_prefill_conv import _conv_prepare, conv_prepare

    torch.manual_seed(29)
    total = 512
    heads, ratio, head_dim = 4, 2, 128
    v_heads = heads * ratio
    channels = heads * (2 + ratio) * head_dim

    x = torch.randn(1, total, channels, device='cuda', dtype=torch.bfloat16)
    w = torch.randn(channels, 1, 4, device='cuda', dtype=torch.bfloat16)
    b = torch.randn(1, total, v_heads, device='cuda', dtype=torch.bfloat16)
    a = torch.randn(1, total, v_heads, device='cuda', dtype=torch.bfloat16)
    dt_bias = torch.randn(v_heads, device='cuda', dtype=torch.bfloat16)
    a_scale = -torch.rand(v_heads, device='cuda', dtype=torch.float32) - 0.1

    compiled_after_first = None
    for num_requests in (1, 2, 5, 8, 16):
        base_len, rem = divmod(total, num_requests)
        lengths = [base_len + (1 if idx < rem else 0) for idx in range(num_requests)]
        prefill = SSMPrefillMetadata.from_lengths(lengths, [16] * num_requests).to_device('cuda')
        history = torch.randn(num_requests, channels, 3, device='cuda', dtype=torch.bfloat16)
        input_ids = torch.arange(num_requests, device='cuda', dtype=torch.int64)
        if num_requests >= 2:
            input_ids[-1] = num_requests  # Exercise out-of-bounds slot guard for non-constexpr UNITS.

        q_out, k_out, v_out, beta_out, g_out = conv_prepare(
            x,
            w,
            history,
            prefill.seq_idx,
            prefill.cu_seqlens,
            input_ids,
            b,
            a,
            dt_bias,
            a_scale,
            head_dim=head_dim,
            ratio=ratio,
            expand_qk=True,
        )
        compiled_now = _count_cached_binaries(_conv_prepare)
        if compiled_after_first is None:
            compiled_after_first = compiled_now
            assert compiled_after_first >= 1
        else:
            assert compiled_now == compiled_after_first

        conv_ref = indexed_causal_conv1d_fwd(
            x.transpose(1, 2),
            w.reshape(channels, 4),
            history,
            input_ids,
            torch.full_like(input_ids, -1),
            seq_idx=prefill.seq_idx,
            cu_seqlens=prefill.cu_seqlens,
            activation='silu',
        ).transpose(1, 2)
        q_raw, k_raw, v_raw = torch.split(conv_ref, [heads * head_dim, heads * head_dim, v_heads * head_dim], dim=-1)
        q_ref, k_ref, beta_ref, g_ref = gated_delta_preprocess(
            q_raw.unflatten(-1, (heads, head_dim)),
            k_raw.unflatten(-1, (heads, head_dim)),
            b,
            a,
            dt_bias,
            a_scale,
            ratio,
            init_token_mask=None,
            apply_qk_l2norm=True,
        )
        v_ref = v_raw.unflatten(-1, (v_heads, head_dim))

        torch.testing.assert_close(v_out, v_ref, rtol=0, atol=0)
        torch.testing.assert_close(beta_out, beta_ref, rtol=0, atol=0)
        torch.testing.assert_close(g_out, g_ref, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(q_out, q_ref, rtol=0, atol=1e-3)
        torch.testing.assert_close(k_out, k_ref, rtol=0, atol=1e-3)


@pytest.mark.skipif(not _has_gdn_prefill_deps(), reason='CUDA BF16, triton, tilelang and fla are required')
def test_qwen3_5_gdn_allow_fused_prefill_quantized():
    from lmdeploy.pytorch.config import QuantizationConfig
    from lmdeploy.pytorch.devices import DeviceContext, get_device_manager
    from lmdeploy.pytorch.model_inputs import BuildModelContext
    from lmdeploy.pytorch.models.patch import build_model_context
    from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5GatedDeltaNet

    cfg = SimpleNamespace(
        hidden_size=256,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        hidden_act='silu',
        rms_norm_eps=1e-6,
        quantization_config={'quant_method': 'fp8', 'fmt': 'e4m3', 'weight_block_size': [128, 128]},
    )
    qcfg = QuantizationConfig.from_config(cfg)

    with get_device_manager().context(DeviceContext('cuda')):
        ctx = BuildModelContext(state_cache_is_indexed=True, quant_config=qcfg)
        with build_model_context(ctx):
            layer = Qwen3_5GatedDeltaNet(cfg, 0, dtype=torch.bfloat16, device='cuda')
        assert layer.allow_fused_prefill is True

        det_ctx = BuildModelContext(state_cache_is_indexed=True, enable_deterministic=True, quant_config=qcfg)
        with build_model_context(det_ctx):
            det_layer = Qwen3_5GatedDeltaNet(cfg, 0, dtype=torch.bfloat16, device='cuda')
        assert det_layer.allow_fused_prefill is False

        with build_model_context(ctx):
            fp16_layer = Qwen3_5GatedDeltaNet(cfg, 0, dtype=torch.float16, device='cuda')
        assert fp16_layer.allow_fused_prefill is True

        with build_model_context(ctx):
            fp32_layer = Qwen3_5GatedDeltaNet(cfg, 0, dtype=torch.float32, device='cuda')
        assert fp32_layer.allow_fused_prefill is False


@pytest.mark.skipif(not _has_gdn_prefill_deps(), reason='CUDA BF16/FP16, triton, tilelang and fla are required')
@pytest.mark.parametrize('expand_qk', [False, True])
@torch.inference_mode()
def test_conv_prepare_fp16_parity(expand_qk):
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata
    from lmdeploy.pytorch.kernels.cuda.causal_conv1d import indexed_causal_conv1d_fwd
    from lmdeploy.pytorch.kernels.cuda.gated_delta_preprocess import gated_delta_preprocess
    from lmdeploy.pytorch.kernels.cuda.gdn_prefill_conv import conv_prepare

    torch.manual_seed(17)
    lengths = [1, 3, 19, 64]
    total = sum(lengths)
    heads, ratio, head_dim = 4, 2, 128
    v_heads = heads * ratio
    channels = heads * (2 + ratio) * head_dim
    prefill = SSMPrefillMetadata.from_lengths(lengths, [0, 1, 4, 23]).to_device('cuda')
    input_ids = torch.tensor([0, 2, 0, 5], device='cuda', dtype=torch.int64)

    x = (torch.randn(1, total, channels, device='cuda', dtype=torch.float16) * 0.5).contiguous()
    w = (torch.randn(channels, 1, 4, device='cuda', dtype=torch.float16) * 0.25).contiguous()
    history = (torch.randn(7, channels, 3, device='cuda', dtype=torch.float16) * 0.5).contiguous()
    history[0].zero_()
    b = torch.randn(1, total, v_heads, device='cuda', dtype=torch.float16)
    a = torch.randn(1, total, v_heads, device='cuda', dtype=torch.float16)
    dt_bias = torch.randn(v_heads, device='cuda', dtype=torch.float16)
    a_scale = -torch.rand(v_heads, device='cuda', dtype=torch.float32) - 0.1

    q_out, k_out, v_out, beta_out, g_out = conv_prepare(
        x,
        w,
        history,
        prefill.seq_idx,
        prefill.cu_seqlens,
        input_ids,
        b,
        a,
        dt_bias,
        a_scale,
        head_dim=head_dim,
        ratio=ratio,
        expand_qk=expand_qk,
    )
    assert q_out.dtype == torch.float16
    assert k_out.dtype == torch.float16
    assert v_out.dtype == torch.float16
    assert beta_out.dtype == torch.float16
    assert g_out.dtype == torch.float32

    conv_ref = indexed_causal_conv1d_fwd(
        x.transpose(1, 2),
        w.reshape(channels, 4),
        history,
        input_ids,
        torch.full_like(input_ids, -1),
        seq_idx=prefill.seq_idx,
        cu_seqlens=prefill.cu_seqlens,
        activation='silu',
    ).transpose(1, 2)
    q_raw, k_raw, v_raw = torch.split(conv_ref, [heads * head_dim, heads * head_dim, v_heads * head_dim], dim=-1)
    q_ref, k_ref, beta_ref, g_ref = gated_delta_preprocess(
        q_raw.unflatten(-1, (heads, head_dim)),
        k_raw.unflatten(-1, (heads, head_dim)),
        b,
        a,
        dt_bias,
        a_scale,
        ratio,
        init_token_mask=None,
        apply_qk_l2norm=True,
        repeat_kv=expand_qk,
    )
    torch.testing.assert_close(v_out, v_raw.unflatten(-1, (v_heads, head_dim)), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(q_out, q_ref, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(k_out, k_ref, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(beta_out, beta_ref, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(g_out, g_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not _has_gdn_prefill_deps(), reason='CUDA BF16/FP16, triton, tilelang and fla are required')
@torch.inference_mode()
def test_indexed_gdn_prefill_fp16_end_to_end_parity():
    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import CudaCompactGatedDeltaMeta
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata
    from lmdeploy.pytorch.kernels.cuda.causal_conv1d import indexed_causal_conv1d_fwd
    from lmdeploy.pytorch.kernels.cuda.gated_delta_preprocess import gated_delta_preprocess
    from lmdeploy.pytorch.kernels.cuda.gdn_prefill_conv import indexed_gdn_prefill_tensors
    from lmdeploy.pytorch.kernels.cuda.indexed_chunk_gated_delta import indexed_chunk_gated_delta_rule

    torch.manual_seed(23)
    lengths = [5, 70]
    total = sum(lengths)
    heads, ratio, head_dim = 2, 2, 128
    v_heads = heads * ratio
    channels = heads * (2 + ratio) * head_dim
    prefill = SSMPrefillMetadata.from_lengths(lengths, [0, 5]).to_device('cuda')
    input_ids = torch.tensor([0, 1], device='cuda', dtype=torch.int64)
    final_ids = torch.tensor([2, 3], device='cuda', dtype=torch.int64)
    meta = CudaCompactGatedDeltaMeta(
        total, False, SSMStateMetadata(final_ids[:, None], input_ids, final_ids[:, None]), prefill)

    x = (torch.randn(1, total, channels, device='cuda', dtype=torch.float16) * 0.25).contiguous()
    w = (torch.randn(channels, 1, 4, device='cuda', dtype=torch.float16) * 0.25).contiguous()
    b = torch.randn(1, total, v_heads, device='cuda', dtype=torch.float16)
    a = torch.randn(1, total, v_heads, device='cuda', dtype=torch.float16)
    dt_bias = torch.randn(v_heads, device='cuda', dtype=torch.float16)
    a_scale = -torch.rand(v_heads, device='cuda', dtype=torch.float32) - 0.1
    hist_fused = (torch.randn(4, channels, 3, device='cuda', dtype=torch.float16) * 0.25).contiguous()
    hist_fused[0].zero_()
    hist_ref = hist_fused.clone()
    state_fused = (torch.randn(4, v_heads, head_dim, head_dim, device='cuda', dtype=torch.float16) * 0.1).contiguous()
    state_fused[0].zero_()
    state_ref = state_fused.clone()

    out_fused = indexed_gdn_prefill_tensors(
        x, w, b, a, dt_bias, a_scale, hist_fused, state_fused, meta, head_dim=head_dim, ratio=ratio)

    conv_ref = indexed_causal_conv1d_fwd(
        x.transpose(1, 2), w.reshape(channels, 4), hist_ref, input_ids, final_ids,
        seq_idx=prefill.seq_idx, cu_seqlens=prefill.cu_seqlens, activation='silu').transpose(1, 2)
    q_raw, k_raw, v_raw = torch.split(conv_ref, [heads * head_dim, heads * head_dim, v_heads * head_dim], dim=-1)
    q_ref, k_ref, beta_ref, g_ref = gated_delta_preprocess(
        q_raw.unflatten(-1, (heads, head_dim)), k_raw.unflatten(-1, (heads, head_dim)),
        b, a, dt_bias, a_scale, ratio, init_token_mask=None, apply_qk_l2norm=True, repeat_kv=False)
    out_ref = indexed_chunk_gated_delta_rule(
        q_ref, k_ref, v_raw.unflatten(-1, (v_heads, head_dim)), g_ref, beta_ref, state_ref,
        input_ids, final_ids, state_v_first=True, cu_seqlens=prefill.cu_seqlens,
        chunk_indices=prefill.chunk_indices, chunk_offsets=prefill.chunk_offsets)

    assert out_fused.dtype == torch.float16
    assert torch.isfinite(out_fused).all()
    torch.testing.assert_close(out_fused, out_ref, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(hist_fused[final_ids], hist_ref[final_ids], rtol=0, atol=0)
    torch.testing.assert_close(state_fused[final_ids], state_ref[final_ids], rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize(('cuda_ver', 'capability', 'expected', 'expect_cap_called'), [
    (None, None, False, False),
    (None, (9, 0), False, False),
    ('12.8', None, False, True),
    ('12.8', (7, 5), False, True),
    ('12.8', (8, 0), True, True),
])
def test_qwen3_5_gdn_allow_fused_prefill_requires_cuda_capability(
    monkeypatch,
    cuda_ver,
    capability,
    expected,
    expect_cap_called,
):
    from lmdeploy.pytorch.model_inputs import BuildModelContext
    from lmdeploy.pytorch.models import qwen3_5 as qwen3_5_mod
    from lmdeploy.pytorch.models.patch import build_model_context
    from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5GatedDeltaNet

    class _DummyConv(torch.nn.Module):
        tp = 1
        bias = None
        causal_conv1d_func = SimpleNamespace(activation='silu')

    class _DummyGDN(torch.nn.Module):
        impl = SimpleNamespace(indexed_state=True)
        use_qk_l2norm_in_kernel = True

    monkeypatch.setattr(qwen3_5_mod, 'CausalConv1d', lambda *a, **kw: _DummyConv())
    monkeypatch.setattr(qwen3_5_mod, 'build_colwise_linear', lambda *a, **kw: torch.nn.Identity())
    monkeypatch.setattr(qwen3_5_mod, 'build_merged_colwise_linear', lambda *a, **kw: torch.nn.Identity())
    monkeypatch.setattr(qwen3_5_mod, 'build_o_proj', lambda *a, **kw: torch.nn.Identity())
    monkeypatch.setattr(qwen3_5_mod, 'RMSNormGated', lambda *a, **kw: torch.nn.Identity())
    monkeypatch.setattr(qwen3_5_mod, 'GatedDelta', lambda *a, **kw: _DummyGDN())
    monkeypatch.setattr(Qwen3_5GatedDeltaNet, 'make_params', lambda self, *a, **kw: None)
    monkeypatch.setattr(Qwen3_5GatedDeltaNet, '_patch_qkv_weight_loader', lambda self, *a, **kw: None)
    monkeypatch.setattr(torch.version, 'cuda', cuda_ver)

    called = []

    def _fake_cap(dev):
        called.append(dev)
        return capability

    monkeypatch.setattr(torch.cuda, 'get_device_capability', _fake_cap)

    cfg = SimpleNamespace(
        hidden_size=256,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        hidden_act='silu',
        rms_norm_eps=1e-6,
    )
    with build_model_context(BuildModelContext(state_cache_is_indexed=True)):
        layer = Qwen3_5GatedDeltaNet(cfg, 0, dtype=torch.bfloat16, device='cuda:0')

    assert layer.allow_fused_prefill is expected
    assert bool(called) is expect_cap_called


@pytest.mark.skipif(not _has_gdn_prefill_deps(), reason='CUDA BF16, triton, tilelang and fla are required')
@torch.inference_mode()
def test_conv_prepare_strided_qkvz_split_slice():
    from lmdeploy.pytorch.backends.cuda.gated_delta_rule import CudaCompactGatedDeltaMeta
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata
    from lmdeploy.pytorch.kernels.cuda.causal_conv1d import indexed_causal_conv1d_fwd
    from lmdeploy.pytorch.kernels.cuda.gated_delta_preprocess import gated_delta_preprocess
    from lmdeploy.pytorch.kernels.cuda.gdn_prefill_conv import can_use_indexed_gdn_prefill, conv_prepare

    torch.manual_seed(37)
    lengths = [5, 19, 37]
    total = sum(lengths)
    heads, ratio, head_dim = 4, 2, 128
    v_heads = heads * ratio
    qkv_dim = heads * (2 + ratio) * head_dim
    z_dim = v_heads * head_dim

    prefill = SSMPrefillMetadata.from_lengths(lengths, [0, 8, 16]).to_device('cuda')
    ids = SSMStateMetadata(
        torch.tensor([[1], [2], [3]], device='cuda', dtype=torch.int64),
        torch.tensor([0, 1, 2], device='cuda', dtype=torch.int64),
        torch.tensor([[1], [2], [3]], device='cuda', dtype=torch.int64),
    )
    meta = CudaCompactGatedDeltaMeta(total, False, ids, prefill)

    qkvz = torch.randn(1, total, qkv_dim + z_dim, device='cuda', dtype=torch.bfloat16)
    x_slice, _ = qkvz.split([qkv_dim, z_dim], dim=-1)
    assert not x_slice.is_contiguous()

    w = torch.randn(qkv_dim, 1, 4, device='cuda', dtype=torch.bfloat16)
    b = torch.randn(1, total, v_heads, device='cuda', dtype=torch.bfloat16)
    a = torch.randn(1, total, v_heads, device='cuda', dtype=torch.bfloat16)
    history = torch.randn(4, qkv_dim, 3, device='cuda', dtype=torch.bfloat16)
    dt_bias = torch.randn(v_heads, device='cuda', dtype=torch.bfloat16)
    a_scale = -torch.rand(v_heads, device='cuda', dtype=torch.float32) - 0.1

    assert can_use_indexed_gdn_prefill(
        x=x_slice,
        conv_weight=w,
        conv_bias=None,
        conv_activation='silu',
        b=b,
        a=a,
        history=history,
        meta=meta,
        head_k_dim=head_dim,
        head_v_dim=head_dim,
        ratio=ratio,
        use_qk_l2norm_in_kernel=True,
    ) is True

    q_out, k_out, v_out, beta_out, g_out = conv_prepare(
        x_slice,
        w,
        history,
        prefill.seq_idx,
        prefill.cu_seqlens,
        ids.input_state_ids,
        b,
        a,
        dt_bias,
        a_scale,
        head_dim=head_dim,
        ratio=ratio,
        expand_qk=True,
    )

    conv_ref = indexed_causal_conv1d_fwd(
        x_slice.transpose(1, 2),
        w.reshape(qkv_dim, 4),
        history,
        ids.input_state_ids,
        torch.full_like(ids.input_state_ids, -1),
        seq_idx=prefill.seq_idx,
        cu_seqlens=prefill.cu_seqlens,
        activation='silu',
    ).transpose(1, 2)
    q_raw, k_raw, v_raw = torch.split(conv_ref, [heads * head_dim, heads * head_dim, v_heads * head_dim], dim=-1)
    q_ref, k_ref, beta_ref, g_ref = gated_delta_preprocess(
        q_raw.unflatten(-1, (heads, head_dim)),
        k_raw.unflatten(-1, (heads, head_dim)),
        b,
        a,
        dt_bias,
        a_scale,
        ratio,
        init_token_mask=None,
        apply_qk_l2norm=True,
    )
    v_ref = v_raw.unflatten(-1, (v_heads, head_dim))

    torch.testing.assert_close(v_out, v_ref, rtol=0, atol=0)
    torch.testing.assert_close(beta_out, beta_ref, rtol=0, atol=0)
    torch.testing.assert_close(g_out, g_ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(q_out, q_ref, rtol=0, atol=1e-3)
    torch.testing.assert_close(k_out, k_ref, rtol=0, atol=1e-3)
