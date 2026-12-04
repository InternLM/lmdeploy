"""AWQ Triton fallback MLA-absorption accessor.

The legacy ``AwqLinear`` route (PyTorch-only installs, or the ``triton``
backend forced) is exactly the population that needs this fallback, so
these tests deliberately live OUTSIDE the TurboMind-gated suite.
Finding-9 class: ``get_unquantized_weight`` must return exactly
``[N, K]`` -- the inherited accessor produced ``[N, K, 1]`` and crashed
the MLA post-load hook.

Reference numerics follow the AWQ contract at zero point 0 (``qzeros``
nibbles 8): ``W[n, k] = code[k, n] * scale[k // group, n]``.
"""
import pytest
import torch
import torch.nn as nn

from lmdeploy.pytorch.nn.linear.awq import AwqLinear
from lmdeploy.pytorch.nn.linear.base import LinearBase

cuda_required = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')

K, N, GROUP = 512, 256, 128


def _forced_triton(monkeypatch):
    import lmdeploy.pytorch.envs as envs
    monkeypatch.setattr(envs, 'w4a16_gemm_backend', 'triton')
    # An exported LMDEPLOY_TM_KERNELS would win over the patched value.
    monkeypatch.setenv('LMDEPLOY_TM_KERNELS', '')


def _random_awq(seed=0):
    generator = torch.Generator(device='cpu').manual_seed(seed)
    qweight = torch.randint(-(1 << 31), (1 << 31) - 1, (K, N // 8), dtype=torch.int32, generator=generator)
    scales = torch.randn(K // GROUP, N, dtype=torch.float16, generator=generator)
    qzeros = torch.full((K // GROUP, N // 8), 0x88888888 - (1 << 32), dtype=torch.int32)
    return qweight, scales, qzeros


def _unpack_awq_gemm(x):
    """Pure-torch copy of
    ``lmdeploy.turbomind.weight_format._unpack_awq_gemm``.

    Kept local so this suite never imports the native TurboMind extension.
    """
    xs = []
    for _ in range(8 if x.dtype == torch.int32 else 2):
        xs.append((x & 15).to(torch.uint8))
        x = x >> 4
    order = [0, 4, 1, 5, 2, 6, 3, 7]
    ys = [xs[i] for i in order]
    return torch.stack(ys, dim=-1).view(*x.shape[:-1], -1)


def _manual_weight(qweight, qzeros, scales):
    """First-principles AWQ dequant (kernel nibble order), zero point 0."""
    codes = _unpack_awq_gemm(qweight).float()  # [K, N]
    zeros = _unpack_awq_gemm(qzeros).float()  # [G, N]
    w = (codes - zeros.repeat_interleave(GROUP, dim=0)) * scales.float().repeat_interleave(GROUP, dim=0)
    return w.T.contiguous()  # [N, K]


def _build(qweight, scales, qzeros, bias=None):
    module = AwqLinear(K, N, w_bit=4, group_size=GROUP, bias=bias is not None, device=torch.device('cuda'))
    module.qweight.data.copy_(qweight.cuda())
    module.scales.data.copy_(scales.cuda())
    module.qzeros.data.copy_(qzeros.cuda())
    if bias is not None:
        module.bias.data.copy_(bias.cuda())
    module.update_weights()
    return module


@cuda_required
def test_fallback_accessor_returns_n_by_k(monkeypatch):
    _forced_triton(monkeypatch)
    qw, sc, qz = _random_awq(seed=3)
    module = _build(qw, sc, qz)
    w = module.get_unquantized_weight(torch.float16)
    assert w.dim() == 2 and tuple(w.shape) == (N, K)
    assert w.device.type == 'cuda'
    ref = _manual_weight(qw, qz, sc)
    err = (w.float().cpu() - ref).abs().max().item()
    assert err < 1e-2 * ref.abs().max().item() + 0.05, err


@cuda_required
def test_fallback_accessor_with_bias_returns_clean_weight(monkeypatch):
    """The accessor contract is the WEIGHT: the kernel's transient bias add
    and the accessor's bias subtraction cancel, so a bias-carrying module
    still yields the bias-free weight."""
    _forced_triton(monkeypatch)
    bias = torch.randn(N, dtype=torch.float16)
    qw, sc, qz = _random_awq(seed=5)
    module = _build(qw, sc, qz, bias=bias)
    w = module.get_unquantized_weight(torch.float16).float().cpu()
    clean = _manual_weight(qw, qz, sc)
    err = (w - clean).abs().max().item()
    assert err < 1e-2 * clean.abs().max().item() + 0.05, err


class _Promoting(LinearBase):
    """LinearBase stub whose forward promotes [K, N] to [1, K, N] -- the shape
    the inherited accessor used to leak as [N, K, 1]."""

    def __init__(self, k, n):
        LinearBase.__init__(self, dtype=torch.float16, device=torch.device('cpu'), colwise=True,
                            is_tp=False, all_reduce=False, layer_type='attn')
        self.in_features = k
        self.out_features = n
        self.register_parameter('weight', nn.Parameter(torch.randn(n, k) * 0.05))

    def _forward_default(self, x, all_reduce, tp_sizes):
        return (x @ self.weight.T).unsqueeze(0)


def test_base_accessor_rank_guard():
    """Defense-in-depth: LinearBase squeezes a batched [1, K, N] forward so
    un-overridden implementations cannot leak [N, K, 1]."""
    module = _Promoting(K, N)
    w = module.get_unquantized_weight(torch.float32)
    assert w.dim() == 2 and tuple(w.shape) == (N, K)
