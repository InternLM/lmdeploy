# Copyright (c) OpenMMLab. All rights reserved.
"""GDN decode fallback contract: r64 ordering and fp32/bf16 input dtypes."""
import pytest
import torch

torch_npu = pytest.importorskip('torch_npu')
if not torch.npu.is_available():
    pytest.skip('Ascend NPU is required', allow_module_level=True)

from lmdeploy.pytorch.kernels.ascend.triton_ops.gdn_decode_fused import (  # noqa: E402
    gdn_decode_fused_update,
)
from lmdeploy.pytorch.kernels.ascend.triton_ops.gdn_decode_frontend import (  # noqa: E402
    gdn_conv_silu_norm,
)


def _reference_update(state, idx, g_t, beta_t, key, query, value, query_scale):
    state_new = state.clone()
    rows, H, V, K = state.shape[0], state.shape[1], state.shape[2], state.shape[3]
    core = torch.zeros((idx.shape[0], H, V), dtype=torch.float32, device=state.device)
    kf = key.float()
    qf = query.float()
    vf = value.float()
    for r in range(idx.shape[0]):
        slot = int(idx[r].item())
        if slot == 0:
            delta = vf[r] * beta_t[r].to(torch.float32)[:, None]
            rn = kf[r][:, None, :] * delta[:, :, None]
            core[r] = (rn * qf[r][:, None, :]).sum(-1) * query_scale
            continue
        rec = state[slot].float()
        decayed = rec * g_t[r].float()[:, None, None]
        pred = (decayed * kf[r][:, None, :]).sum(-1)
        delta = (vf[r] - pred) * beta_t[r].float()[:, None]
        rn = decayed + kf[r][:, None, :] * delta[:, :, None]
        state_new[slot] = rn.to(state.dtype)
        core[r] = (rn * qf[r][:, None, :]).sum(-1) * query_scale
    return core, state_new


@pytest.mark.parametrize('input_dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('graph_mode', [False, True])
@torch.inference_mode()
def test_gdn_decode_fused_fallback_fp32_and_bf16_state(input_dtype, graph_mode):
    """Covers NCP_GDN_DECODE_SMALL_OP=0 (fp32 inputs) and =1 (bf16 frontend
    outputs) on the non-batched-state fallback path, including graph capture
    and replay and the r64 row offset with multiple rows."""
    torch.manual_seed(7)
    torch.npu.manual_seed_all(7)
    rows, H, V, K, slots = 3, 2, 4, 8, 4
    state0 = (torch.randn(slots, H, V, K, dtype=torch.float32) * 0.05).to('npu').bfloat16()
    idx = torch.tensor([1, 0, 2], dtype=torch.int64, device='npu')
    g_t = torch.rand(rows, H, dtype=torch.float32, device='npu') * 0.5 + 0.5
    beta_t = torch.rand(rows, H, dtype=torch.float32, device='npu')
    key = (torch.randn(rows, H, K) * 0.2).to('npu').to(input_dtype)
    query = (torch.randn(rows, H, K) * 0.2).to('npu').to(input_dtype)
    value = (torch.randn(rows, H, V) * 0.2).to('npu').to(input_dtype)
    scale = K ** -0.5

    state = state0.clone()
    expected_core, expected_state = _reference_update(state0, idx, g_t, beta_t, key, query, value, scale)

    def call():
        return gdn_decode_fused_update(state, idx, g_t, beta_t, key, query, value, scale)

    call()
    torch.npu.synchronize()
    graph = None
    if graph_mode:
        graph = torch.npu.NPUGraph()
        side = torch.npu.Stream()
        side.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(side):
            with torch.npu.graph(graph, auto_dispatch_capture=True, stream=side):
                captured = call()
        torch.npu.current_stream().wait_stream(side)
    try:
        for _ in range(2):
            state.copy_(state0)
            if graph is None:
                core = call()
            else:
                graph.replay()
                core = captured
            torch.npu.synchronize()
            torch.testing.assert_close(core.float(), expected_core, rtol=2e-4, atol=2e-4)
            torch.testing.assert_close(state.float(), expected_state.float(), rtol=2e-4, atol=2e-4)
    finally:
        if graph is not None:
            graph.reset()


def test_gdn_frontend_bf16_outputs_feed_fused_update():
    """The NCP_GDN_DECODE_SMALL_OP=1 frontend emits bf16 q/k/v; the fused
    update must accept those without the old fp32 assertion."""
    torch.manual_seed(11)
    torch.npu.manual_seed_all(11)
    rows, nk, nv, kd, vd = 2, 1, 2, 4, 4
    channels = 2 * nk * kd + nv * vd
    history = torch.randn(rows, channels, 3, dtype=torch.bfloat16, device='npu')
    raw = torch.randn(rows, channels, dtype=torch.bfloat16, device='npu')
    conv_weight = torch.randn(4, channels, dtype=torch.float32, device='npu')
    q_e, k_e, v, new_hist = gdn_conv_silu_norm(history, raw, conv_weight, nk, kd, nv, vd, 1e-6)
    assert q_e.dtype == k_e.dtype == v.dtype == torch.bfloat16
    state = torch.zeros(3, nv, vd, kd, dtype=torch.bfloat16, device='npu')
    idx = torch.tensor([1, 2], dtype=torch.int64, device='npu')
    g_t = torch.ones(rows, nv, dtype=torch.float32, device='npu') * 0.9
    beta_t = torch.ones(rows, nv, dtype=torch.float32, device='npu') * 0.5
    core = gdn_decode_fused_update(state, idx, g_t, beta_t, k_e, q_e, v, kd ** -0.5)
    torch.npu.synchronize()
    assert torch.isfinite(core).all()
    expected_core, expected_state = _reference_update(
        torch.zeros_like(state), idx, g_t, beta_t, k_e, q_e, v, kd ** -0.5)
    torch.testing.assert_close(core.float(), expected_core, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(state.float(), expected_state.float(), rtol=2e-4, atol=2e-4)
