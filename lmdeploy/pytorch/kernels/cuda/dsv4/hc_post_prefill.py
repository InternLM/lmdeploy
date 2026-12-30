# Copyright (c) OpenMMLab. All rights reserved.
"""Materialize one GLM residual row and prepare the next PCG Pre."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rounded_post(x, r0, r1, r2, r3, post, c0, c1, c2, c3, odd):
    # Match the two lanes of the SM90 vectorized Post. The first pair
    # uses one rounded product and one FMA, in opposite orders.
    first = tl.where(odd, x, r0)
    other = tl.where(odd, r0, x)
    first_weight = tl.where(odd, post, c0)
    other_weight = tl.where(odd, c0, post)
    acc = tl.fma(first_weight, first, other_weight * other)
    acc = tl.fma(c1 + tl.full((2048,), 0., tl.float32), r1, acc)
    acc = tl.fma(c2 + tl.full((2048,), 0., tl.float32), r2, acc)
    acc = tl.fma(c3 + tl.full((2048,), 0., tl.float32), r3, acc)
    return acc.to(tl.bfloat16).to(tl.float32)


@triton.jit(do_not_specialize=['col_stride'])
def _post_prefill_kernel(X, Residual, Post, Comb, Out, Wide, Mean, col_stride):
    row = tl.program_id(0)
    # Match the scalar lane layout of the compiled mean-square reduction.
    # Specializing a unit stride lets Triton assign four adjacent elements
    # per thread and changes the order of the FP32 additions.
    col = tl.arange(0, 2048) * col_stride
    odd = col % 2 == 1
    src = row * 4096 + col
    off = row * 16384 + col
    x = tl.load(X + src).to(tl.float32)
    y = tl.load(X + src + 2048).to(tl.float32)
    a0 = tl.load(Residual + off).to(tl.float32)
    a1 = tl.load(Residual + off + 4096).to(tl.float32)
    a2 = tl.load(Residual + off + 8192).to(tl.float32)
    a3 = tl.load(Residual + off + 12288).to(tl.float32)
    b0 = tl.load(Residual + off + 2048).to(tl.float32)
    b1 = tl.load(Residual + off + 6144).to(tl.float32)
    b2 = tl.load(Residual + off + 10240).to(tl.float32)
    b3 = tl.load(Residual + off + 14336).to(tl.float32)

    # Preserve the eight contiguous 2048-element chunks of the FP32
    # reduction. Both outputs and the norm use the rounded BF16 value.
    energy = tl.full((2048,), 0., tl.float32)
    for i in tl.static_range(4):
        post = tl.load(Post + row * 4 + i)
        c = row * 16 + i
        c0 = tl.load(Comb + c)
        c1 = tl.load(Comb + c + 4)
        c2 = tl.load(Comb + c + 8)
        c3 = tl.load(Comb + c + 12)
        lo = _rounded_post(x, a0, a1, a2, a3, post, c0, c1, c2, c3, odd)
        hi = _rounded_post(y, b0, b1, b2, b3, post, c0, c1, c2, c3, odd)
        dst = off + i * 4096
        tl.store(Out + dst, lo)
        tl.store(Out + dst + 2048, hi)
        tl.store(Wide + dst, lo)
        tl.store(Wide + dst + 2048, hi)
        energy = energy + lo * lo
        energy = energy + hi * hi
    tl.store(Mean + row, tl.sum(energy, axis=0) * (1. / 16384))


def hc_post_prefill(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor):
    """Prepare the 8192-row input to the original FP32 linear projection."""
    if not x.is_cuda or torch.cuda.get_device_capability(x.device) != (9, 0):
        return None
    for tensor, shape, dtype in (
        (x, (1, 8192, 4096), torch.bfloat16),
        (residual, (1, 8192, 4, 4096), torch.bfloat16),
        (post, (1, 8192, 4), torch.float32),
        (comb, (1, 8192, 4, 4), torch.float32),
    ):
        if (tensor.shape != shape or tensor.dtype != dtype or tensor.device != x.device
                or not tensor.is_contiguous() or tensor.data_ptr() % 16):
            return None
    out = torch.empty_like(residual)
    wide = torch.empty((1, 8192, 16384), dtype=torch.float32, device=x.device)
    mean = torch.empty((1, 8192, 1), dtype=torch.float32, device=x.device)
    _post_prefill_kernel[(8192,)](x, residual, post, comb, out, wide, mean, x.stride(-1), num_warps=16)
    return out, wide, mean
