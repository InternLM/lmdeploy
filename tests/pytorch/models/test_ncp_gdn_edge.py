# Copyright (c) OpenMMLab. All rights reserved.
"""GDN edge-case regressions: skew guard, cache refresh hooks, frontend conv."""
import torch

from lmdeploy.pytorch.backends.default.gated_delta_chunk import (
    DefaultGatedDeltaChunkImpl,
    _fla_npu_supported,
)
from lmdeploy.pytorch.backends.gated_delta_chunk import (
    GatedDeltaChunkBuildSpec,
    GatedDeltaChunkState,
    GatedDeltaChunkWeights,
    GatedDeltaDecodeMetadata,
)


def test_gdn_prefill_skew_batch_guard():
    impl = DefaultGatedDeltaChunkImpl.__new__(DefaultGatedDeltaChunkImpl)
    # [4033, 1, ...] style skew: padding 4033 to 4032+64 inflates >2x
    # relative to the per-request chunked path (each request rounded to BT=64).
    assert impl._prefill_batch_skewed([4033, 2, 2, 2])
    # Normal mixed chunked-prefill groups: raw token sum is much smaller than
    # R * Tp, but each request's BT=64-rounded sum makes the ratio <=2x, so
    # these must stay on the batched path (otherwise numerics regress).
    assert not impl._prefill_batch_skewed([64, 64, 64])
    assert not impl._prefill_batch_skewed([64, 16, 8])
    assert not impl._prefill_batch_skewed([32, 32, 8])
    assert not impl._prefill_batch_skewed([])


def test_gdn_fla_npu_geometry_and_dtype_guard():
    q = torch.zeros((4, 2, 4), dtype=torch.float32)
    k = torch.zeros((4, 2, 4), dtype=torch.bfloat16)
    v = torch.zeros((4, 2, 4), dtype=torch.bfloat16)
    # Tiny KD=VD=4 geometry is rejected; bf16-only output is enforced.
    assert not _fla_npu_supported(q, k, v, torch.bfloat16)
    k128 = torch.zeros((4, 2, 128), dtype=torch.bfloat16)
    v128 = torch.zeros((4, 2, 128), dtype=torch.bfloat16)
    assert not _fla_npu_supported(q, k128, v128, torch.float32)


def test_gdn_derived_cache_refresh_in_place_under_inference_mode():
    spec = GatedDeltaChunkBuildSpec(2, 4, 4, 4, 4, 1e-6)
    impl = DefaultGatedDeltaChunkImpl(spec)
    channels = 2 * 2 * 4 + 4 * 4
    conv = torch.randn(channels, 4, dtype=torch.bfloat16)
    dt = torch.randn(4, dtype=torch.bfloat16)
    a_log = torch.randn(4, dtype=torch.bfloat16)
    output_norm = torch.randn(4, dtype=torch.bfloat16)
    proj_len = 8 + 8 + 16 + 16 + 4 + 4
    proj = torch.randn(proj_len, 8, dtype=torch.bfloat16)
    out_proj = torch.randn(8, 16, dtype=torch.bfloat16)

    def weights():
        return GatedDeltaChunkWeights(proj, conv, a_log, dt, output_norm, out_proj, None)

    with torch.inference_mode():
        impl.prepare_weights(weights())
        conv_ptr = impl._f32_weights_cache[1].data_ptr()
        gain_ptr = impl._out_norm_gain_f32.data_ptr()
        conv.data.copy_(torch.ones_like(conv))
        output_norm.data.copy_(torch.ones_like(output_norm))
        impl.prepare_weights(weights())
        assert impl._f32_weights_cache[1].data_ptr() == conv_ptr
        assert impl._out_norm_gain_f32.data_ptr() == gain_ptr
        assert torch.allclose(impl._f32_weights_cache[1], torch.ones(channels, 4))
        assert torch.allclose(impl._out_norm_gain_f32, torch.full((4, ), 2.0))


def test_gdn_decode_frontend_uses_pairwise_conv_order():
    from pathlib import Path
    path = Path('lmdeploy/pytorch/kernels/ascend/triton_ops/gdn_decode_frontend.py')
    src = path.read_text(encoding='utf-8')
    # pairwise conv accumulation: (tap0 + tap1) + (tap2 + tap3)
    assert '(qh0 * wq0 + qh1 * wq1) + (qh2 * wq2 + rq * wq3)' in src


def _gdn_step_reference(query, key, value, beta, g, s0, query_scale):
    """Per-token fp32 delta-rule reference for one request."""
    state = s0.float().clone()
    outputs = []
    for t in range(query.shape[0]):
        decayed = state * g[t].float().exp()[:, None, None]
        prediction = (decayed * key[t].float()[:, None, :]).sum(-1)
        delta = (value[t].float() - prediction) * beta[t].float()[:, None]
        state = decayed + key[t].float()[:, None, :] * delta[:, :, None]
        outputs.append((state * query[t].float()[:, None, :]).sum(-1) * query_scale)
    return torch.stack(outputs, 0), state


def test_gdn_fp32_state_bf16_conv_long_recurrence_and_request_isolation():
    gen = torch.Generator().manual_seed(123)
    R, T, H, K, V = 2, 512, 2, 4, 4
    q = torch.randn((R, T, H, K), generator=gen)
    k = torch.randn((R, T, H, K), generator=gen)
    q = q / q.norm(dim=-1, keepdim=True)
    k = k / k.norm(dim=-1, keepdim=True)
    v = torch.randn((R, T, H, V), generator=gen) * 0.1
    beta = torch.rand((R, T, H), generator=gen) * 0.8 + 0.1
    g = -torch.rand((R, T, H), generator=gen) * 0.05
    s0 = torch.randn((R, H, V, K), generator=gen) * 0.1
    impl = DefaultGatedDeltaChunkImpl.__new__(DefaultGatedDeltaChunkImpl)
    scale = K ** -0.5

    out, final = impl._chunked_recurrent_b(q, k, v, beta, g, s0.clone(), scale, torch.float32)
    out = out.reshape(R, T, H, V)
    assert final.dtype == torch.float32 and out.dtype == torch.float32
    for request in range(R):
        ref_out, ref_state = _gdn_step_reference(q[request], k[request], v[request],
                                                beta[request], g[request], s0[request], scale)
        torch.testing.assert_close(out[request], ref_out, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(final[request], ref_state, rtol=1e-4, atol=1e-4)

    # Mutating request 1 must not perturb request 0 outputs or final state.
    q_mut, k_mut, v_mut = q.clone(), k.clone(), v.clone()
    beta_mut, g_mut = beta.clone(), g.clone()
    q_mut[1] *= 3.0
    k_mut[1] *= -2.0
    v_mut[1] += 4.0
    beta_mut[1] = 1.0 - beta_mut[1]
    g_mut[1] = -1.0
    out_mut, final_mut = impl._chunked_recurrent_b(
        q_mut, k_mut, v_mut, beta_mut, g_mut, s0.clone(), scale, torch.float32)
    out_mut = out_mut.reshape(R, T, H, V)
    torch.testing.assert_close(out_mut[0], out[0], rtol=0, atol=1e-6)
    torch.testing.assert_close(final_mut[0], final[0], rtol=0, atol=1e-6)
    assert not torch.allclose(out_mut[1], out[1])


def test_gdn_forward_accepts_fp32_recurrent_and_bf16_conv_state():
    gen = torch.Generator().manual_seed(7)
    spec = GatedDeltaChunkBuildSpec(1, 2, 4, 4, 4, 1e-6)
    impl = DefaultGatedDeltaChunkImpl(spec)
    hidden = 8
    channels = 2 * spec.num_key_heads * spec.key_head_dim + spec.num_value_heads * spec.value_head_dim
    projection = torch.randn((sum(impl.split_sizes), hidden), generator=gen).bfloat16() * 0.1
    convolution = torch.randn((channels, 4), generator=gen).bfloat16() * 0.1
    a_log = torch.randn((spec.num_value_heads, ), generator=gen).bfloat16() * 0.1
    dt_bias = torch.randn((spec.num_value_heads, ), generator=gen).bfloat16() * 0.1
    output_norm = torch.randn((spec.value_head_dim, ), generator=gen).bfloat16() * 0.1
    output = torch.randn((hidden, spec.num_value_heads * spec.value_head_dim), generator=gen).bfloat16() * 0.1
    weights = GatedDeltaChunkWeights(projection, convolution, a_log, dt_bias, output_norm, output, None)
    conv_state = torch.zeros((3, channels, 3), dtype=torch.bfloat16)
    recurrent_state = torch.zeros((3, spec.num_value_heads, spec.value_head_dim, spec.key_head_dim),
                                  dtype=torch.float32)
    state = GatedDeltaChunkState(conv_state=conv_state, recurrent_state=recurrent_state)
    q = torch.randn((64, hidden), generator=gen).bfloat16() * 0.1
    k = torch.randn((64, hidden), generator=gen).bfloat16() * 0.1
    v = torch.randn((64, hidden), generator=gen).bfloat16() * 0.1
    metadata = impl.build_metadata((0,), (0, 64), (1,), torch.device('cpu'))
    out = impl.forward(q, k, v, weights, state, metadata, None)
    assert out.shape == (64, hidden) and torch.isfinite(out.float()).all()
    assert state.conv_state.dtype == torch.bfloat16
    assert state.recurrent_state.dtype == torch.float32
    assert torch.count_nonzero(state.conv_state[1]) > 0
    assert torch.count_nonzero(state.recurrent_state[1]) > 0
    # Unused private slots and the protected padding slot remain untouched.
    assert torch.equal(state.conv_state[0], torch.zeros_like(state.conv_state[0]))
    assert torch.equal(state.recurrent_state[0], torch.zeros_like(state.recurrent_state[0]))
    assert torch.equal(state.conv_state[2], torch.zeros_like(state.conv_state[2]))
    assert torch.equal(state.recurrent_state[2], torch.zeros_like(state.recurrent_state[2]))
    # One decode step on the same fp32/bf16 state pair.
    decode_meta = GatedDeltaDecodeMetadata(slots=torch.tensor([1], dtype=torch.long))
    out_decode = impl.forward(q[:1], k[:1], v[:1], weights, state, decode_meta, None)
    assert out_decode.shape == (1, hidden) and torch.isfinite(out_decode.float()).all()
    assert state.recurrent_state.dtype == torch.float32
