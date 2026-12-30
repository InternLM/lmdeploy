# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.kernels.cuda.awq_kernels import awq_linear, awq_linear_kernel

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')

# column c of the unpacked weight holds nibble _ORDER[c] of the packed int32
# (traced from the join order in _unpack_weight)
_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


@pytest.fixture(params=[64, 128])
def block_size_n(request):
    """Pin one autotune tiling so both BLOCK_SIZE_N values get covered."""
    original = awq_linear_kernel.configs
    pinned = [c for c in original if c.kwargs['BLOCK_SIZE_N'] == request.param]
    if not pinned:
        pytest.skip(f'no autotune config with BLOCK_SIZE_N={request.param}')
    awq_linear_kernel.configs = pinned
    awq_linear_kernel.cache.clear()
    yield request.param
    awq_linear_kernel.configs = original
    awq_linear_kernel.cache.clear()


def _unpack_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """(R, N // 8) int32 -> (R, N) raw 4-bit values in {0..15}."""
    shifts = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28], device=packed.device, dtype=torch.int32)
    nibbles = ((packed.unsqueeze(-1) >> shifts) & 0xF)
    return nibbles[:, :, _ORDER].reshape(packed.shape[0], -1)


def _make_case(M, K, N, G, seed, scale=1.0):
    """Random AWQ layer with all eight nibbles of qweight/qzeros random."""
    generator = torch.Generator(device='cuda')
    generator.manual_seed(seed)
    qweight = torch.randint(-(2**31),
                            2**31, (K, N // 8),
                            generator=generator,
                            device='cuda',
                            dtype=torch.int32)
    qzeros = torch.randint(-(2**31),
                           2**31, (K // G, N // 8),
                           generator=generator,
                           device='cuda',
                           dtype=torch.int32)
    scales = (scale * (1.0 + 0.1 * torch.randn((K // G, N), generator=generator, device='cuda'))).half()
    x = torch.randn((M, K), generator=generator, device='cuda').half()
    return x, qweight, scales, qzeros


def _reference(x, qweight, scales, qzeros, G):
    """fp32 reference: b = ((w - z) fp16) * s fp16, accumulate, fp16 out."""
    w = _unpack_nibbles(qweight).float()
    z = _unpack_nibbles(qzeros).float().repeat_interleave(G, dim=0)
    b = ((w - z) * scales.float().repeat_interleave(G, dim=0)).half().float()
    return (x.float() @ b).half()


@pytest.mark.parametrize(('M', 'K', 'N', 'G'), [
    # N not a multiple of BLOCK_SIZE_N: the last column tile is partly out of bounds
    (16, 128, 96, 128),
    (16, 256, 160, 64),
    (16, 512, 224, 128),
    (13, 128, 64, 128),
    # aligned controls
    (16, 128, 128, 128),
    (32, 256, 256, 64),
])
def test_awq_linear_matches_reference(block_size_n, M, K, N, G):
    x, qweight, scales, qzeros = _make_case(M, K, N, G, seed=M * 1000 + N)
    out = awq_linear(x, qweight, scales, qzeros)
    ref = _reference(x, qweight, scales, qzeros, G)
    assert out.shape == (M, N)
    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(('M', 'K', 'N', 'G'), [
    (16, 8192, 96, 128),  # SPLIT_K = 2, unaligned N
    (16, 8192, 128, 128),  # SPLIT_K = 2, aligned N
])
def test_awq_linear_split_k_matches_reference(block_size_n, M, K, N, G):
    # K >= 4096 takes the split-K path, which rounds each split's partial sum to
    # fp16 before the fp16 atomic adds. Small scales keep the partial sums around
    # 0.3 so that this rounding stays well below the tolerance.
    x, qweight, scales, qzeros = _make_case(M, K, N, G, seed=K + N, scale=1e-3)
    out = awq_linear(x, qweight, scales, qzeros)
    ref = _reference(x, qweight, scales, qzeros, G)
    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize('K', [128, 512])
def test_awq_linear_unaligned_matches_padded(block_size_n, K):
    """Unaligned N=96 equals the valid columns of an aligned N=128 call."""
    # K=128/G=128 runs a single loop iteration, so only the prefetch loads are
    # exercised; K=512/G=128 runs four groups and also covers the in-loop
    # reloads under memcheck.
    M, G, N, N_PAD = 16, 128, 96, 128
    x, qweight, scales, qzeros = _make_case(M, K, N_PAD, G, seed=5)
    out_pad = awq_linear(x, qweight, scales, qzeros)
    out = awq_linear(x, qweight[:, :N // 8].contiguous(), scales[:, :N].contiguous(),
                     qzeros[:, :N // 8].contiguous())
    assert out.shape == (M, N)
    assert torch.equal(out, out_pad[:, :N])
