# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.backends.blockedf8_modules import LinearBlockedF8BuildSpec
from lmdeploy.pytorch.backends.cuda import blockedf8_modules as bmod


def test_tm_blocked_fp8_disabled_on_hopper_and_turing(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    for cap in ((7, 5), (8, 9), (9, 0)):
        bmod._has_tm_blocked_fp8.cache_clear()
        monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda *a, **k: cap)
        assert bmod._has_tm_blocked_fp8(0) is False
    bmod._has_tm_blocked_fp8.cache_clear()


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
