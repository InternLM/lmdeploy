# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.backends.blockedf8_modules import LinearBlockedF8BuildSpec
from lmdeploy.pytorch.backends.cuda import blockedf8_modules as bmod


def test_tm_blocked_fp8_disabled_on_hopper_and_turing(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import blocked_fp8 as mmod
    from lmdeploy.pytorch.backends.moe import FusedMoEBlockedF8BuildSpec

    assert bmod.CudaLinearBlockedF8Impl._is_tm_packed is False
    assert bmod.TritonLinearBlockedF8Impl._is_tm_packed is False
    assert bmod.GluonLinearBlockedF8Impl._is_tm_packed is False
    assert bmod.DeepGemmLinearBlockedF8Impl._is_tm_packed is False
    assert bmod.HopperSmallMLinearBlockedF8Impl._is_tm_packed is False
    assert getattr(mmod.TritonFusedMoEBlockedF8Impl, '_is_tm_packed', False) is False
    assert getattr(mmod.FusedDeepEpMoEBlockedF8Impl, '_is_tm_packed', False) is False
    assert bmod.TmLinearBlockedF8Impl._is_tm_packed is True
    assert mmod.TmFusedMoEBlockedF8Impl._is_tm_packed is True

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    for cap in ((7, 5), (8, 9), (9, 0)):
        bmod._has_tm_blocked_fp8.cache_clear()
        mmod._has_tm_blocked_fp8_moe.cache_clear()
        monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda *a, **k: cap)
        assert bmod._has_tm_blocked_fp8(0) is False
        assert mmod._has_tm_blocked_fp8_moe(0) is False
    bmod._has_tm_blocked_fp8.cache_clear()
    mmod._has_tm_blocked_fp8_moe.cache_clear()

    # Gate rejects ep_size>1, bias, custom act_func, unaligned ffn_dim.
    monkeypatch.setattr(mmod, '_has_tm_blocked_fp8_moe', lambda *a, **k: True)
    base_kw = dict(top_k=2, num_experts=4, hidden_dim=256, renormalize=True, block_size=128,
                   ep_size=1, ep_group=None, output_dtype=torch.bfloat16, fp8_dtype=torch.float8_e4m3fn,
                   num_max_dispatch_tokens_per_rank=16, layer_idx=0, act_func=None, scale_fmt=None,
                   ffn_dim=256, has_bias=False)
    assert mmod._supports_tm_blocked_fp8_moe(FusedMoEBlockedF8BuildSpec(**base_kw)) is True
    assert mmod._supports_tm_blocked_fp8_moe(FusedMoEBlockedF8BuildSpec(**{**base_kw, 'ep_size': 2})) is False
    assert mmod._supports_tm_blocked_fp8_moe(FusedMoEBlockedF8BuildSpec(**{**base_kw, 'has_bias': True})) is False
    act_spec = FusedMoEBlockedF8BuildSpec(**{**base_kw, 'act_func': lambda x: x})
    assert mmod._supports_tm_blocked_fp8_moe(act_spec) is False
    assert mmod._supports_tm_blocked_fp8_moe(FusedMoEBlockedF8BuildSpec(**{**base_kw, 'ffn_dim': 192})) is False


@pytest.mark.skipif(
    not torch.cuda.is_available() or not ((8, 0) <= torch.cuda.get_device_capability() < (8, 9)),
    reason='Requires SM80..SM87 GPU',
)
@pytest.mark.parametrize('keep_cpu', [False, True])
@torch.inference_mode()
def test_tm_blocked_fp8_linear_parity_and_sleep(monkeypatch, keep_cpu):
    from lmdeploy.pytorch import envs

    monkeypatch.setenv('LMDEPLOY_TM_KEEP_CPU_WEIGHTS', '1' if keep_cpu else '0')
    assert envs.tm_keep_cpu_weights() is keep_cpu

    bmod._has_tm_blocked_fp8.cache_clear()
    spec = LinearBlockedF8BuildSpec(
        in_features=512, out_features=256, block_size=128, bias=True,
        output_dtype=torch.bfloat16, fp8_dtype=torch.float8_e4m3fn, scale_fmt=None,
    )
    impl = bmod._build_linear_blocked_f8(spec)
    assert isinstance(impl, bmod.TmLinearBlockedF8Impl)

    torch.manual_seed(0)
    k, n = 512, 256
    w_bf16 = torch.randn(n, k, device='cuda', dtype=torch.bfloat16) * 0.05
    wb = w_bf16.float().view(n // 128, 128, k // 128, 128)
    s = wb.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0
    wq = (wb / s[:, None, :, None]).clamp(-448, 448).view(n, k).to(torch.float8_e4m3fn)
    bias = torch.randn(n, device='cuda', dtype=torch.bfloat16) * 0.1
    w_deq = (wq.float().view(n // 128, 128, k // 128, 128) * s[:, None, :, None]).view(n, k).to(torch.bfloat16)

    new_w, new_s, new_b = impl.update_weights(wq, s, bias)
    if keep_cpu:
        assert new_w.device.type == 'cpu'
        assert new_s.device.type == 'cpu'
    else:
        assert new_w.is_meta
        assert new_s.is_meta
    assert len(impl.tm_tune_targets()) == 1

    x = torch.randn(1, 8, k, device='cuda', dtype=torch.bfloat16)
    out = impl.forward(x, new_w, new_s, new_b)
    ref = x @ w_deq.t() + bias
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    assert out.shape == ref.shape
    assert cos > 0.9999

    impl.sleep_release()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not ((8, 0) <= torch.cuda.get_device_capability() < (8, 9)),
    reason='Requires SM80..SM87 GPU',
)
@pytest.mark.parametrize('keep_cpu', [False, True])
@torch.inference_mode()
def test_tm_blocked_fp8_moe_parity_and_sleep(monkeypatch, keep_cpu):
    from lmdeploy.pytorch.backends.cuda.moe import blocked_fp8 as mmod
    from lmdeploy.pytorch.backends.moe import FusedMoEBlockedF8BuildSpec

    monkeypatch.setenv('LMDEPLOY_TM_KEEP_CPU_WEIGHTS', '1' if keep_cpu else '0')
    mmod._has_tm_blocked_fp8_moe.cache_clear()

    e_cnt, k, n, top_k = 4, 256, 256, 2
    spec = FusedMoEBlockedF8BuildSpec(
        top_k=top_k, num_experts=e_cnt, hidden_dim=k, renormalize=True, block_size=128,
        ep_size=1, ep_group=None, output_dtype=torch.bfloat16, fp8_dtype=torch.float8_e4m3fn,
        num_max_dispatch_tokens_per_rank=16, layer_idx=0, act_func=None, scale_fmt=None,
        ffn_dim=n, has_bias=False,
    )
    impl = mmod._build_fused_moe_blocked_f8(spec)
    assert isinstance(impl, mmod.TmFusedMoEBlockedF8Impl)

    torch.manual_seed(3)

    def _q_fp8(w):
        wb = w.float().view(w.shape[0], w.shape[1] // 128, 128, w.shape[2] // 128, 128)
        s = wb.abs().amax(dim=(2, 4)).clamp(min=1e-12) / 448.0
        wq = (wb / s[:, :, None, :, None]).clamp(-448, 448).view_as(w).to(torch.float8_e4m3fn)
        wd = (wq.float().view_as(wb) * s[:, :, None, :, None]).view_as(w)
        return wq, s, wd

    wgu_q, wgu_s, wgu_d = _q_fp8(torch.randn(e_cnt, 2 * n, k, device='cuda', dtype=torch.bfloat16) * 0.05)
    wd_q, wd_s, wd_d = _q_fp8(torch.randn(e_cnt, k, n, device='cuda', dtype=torch.bfloat16) * 0.05)

    nwgu, nwd, nsgu, nsd = impl.update_weights(wgu_q, wd_q, wgu_s, wd_s)
    assert (nwgu.device.type == 'cpu') if keep_cpu else nwgu.is_meta
    assert (nwd.device.type == 'cpu') if keep_cpu else nwd.is_meta
    assert (nsgu.device.type == 'cpu') if keep_cpu else nsgu.is_meta
    assert (nsd.device.type == 'cpu') if keep_cpu else nsd.is_meta
    assert len(impl.tm_tune_targets()) == 2

    x = torch.randn(1, 5, k, device='cuda', dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 2], [1, 3], [0, 1], [2, 3], [1, 2]], device='cuda', dtype=torch.long)
    topk_w = torch.tensor([[0.6, 0.2], [0.5, 0.5], [0.7, 0.1], [0.3, 0.3], [0.8, 0.4]],
                          device='cuda', dtype=torch.float32)
    out = impl.forward(x, topk_w, topk_ids, nwgu, nsgu, nwd, nsd)

    ref = torch.zeros_like(x, dtype=torch.float32)
    wn = topk_w / topk_w.sum(dim=-1, keepdim=True)
    for t in range(5):
        xt = x[0, t].float()
        for r in range(top_k):
            eid = int(topk_ids[t, r])
            gu = xt @ wgu_d[eid].t()
            inter = torch.nn.functional.silu(gu[:n]) * gu[n:]
            ref[0, t] += wn[t, r] * (inter @ wd_d[eid].t())
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    assert out.shape == x.shape
    assert cos > 0.9999

    empty = impl.forward(x[:, :0, :], topk_w[:0], topk_ids[:0], nwgu, nsgu, nwd, nsd)
    assert empty.shape == (1, 0, k)
    impl.sleep_release()
