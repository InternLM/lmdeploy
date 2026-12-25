# Copyright (c) OpenMMLab. All rights reserved.
"""Fused Triton kernel for the NCP MUDD probability-weighted source mix.

Replaces the eager loop in ``backends/default/mudd.py``::

    mix = zeros((T, R, D), fp32)
    for i in range(num_sources):
        mix = mix + normed[i].unsqueeze(1) * probs[:, :, i].unsqueeze(-1)

which launches 2*num_sources elementwise kernels over the [T, R, D] fp32
``mix`` (64 MB per pass at T=1024, R=4, D=4096) plus a zeros init, with one
kernel per source regardless of size.  The fused kernel does the identical
fp32 arithmetic (mul then add, sequential source order) in one kernel and
writes each output element exactly once (no zeros init needed).

Bit-exactness: per element the eager chain computes
``acc = acc + probs[t,r,i] * normed_i[t,d]`` with fp32 mul and fp32 add in
source order; the kernel performs the same two fp32 ops in the same order.
Verified at op level by the ut script (see results dir).

Graph capture safe: no host sync, grid depends on shapes only.
"""
import torch
import triton
import triton.language as tl

MAX_SOURCES = tl.constexpr(8)


@triton.jit(do_not_specialize=['T', 'R', 'S', 'width'])
def mudd_mix_kernel(
    probs_ptr,
    out_ptr,
    n0_ptr,
    n1_ptr,
    n2_ptr,
    n3_ptr,
    n4_ptr,
    n5_ptr,
    n6_ptr,
    n7_ptr,
    T,
    R,
    S,
    width,
    BLOCK_D: tl.constexpr,
):
    """out[t, r, :] = sum_{s<S} probs[t, r, s] * normed_s[t, :]  (fp32)."""
    pid_d = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_r = tl.program_id(2)
    t = pid_t
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = d < width
    acc = tl.zeros((BLOCK_D, ), dtype=tl.float32)
    for s in tl.static_range(MAX_SOURCES):
        if s < S:
            if s == 0:
                ptr = n0_ptr
            elif s == 1:
                ptr = n1_ptr
            elif s == 2:
                ptr = n2_ptr
            elif s == 3:
                ptr = n3_ptr
            elif s == 4:
                ptr = n4_ptr
            elif s == 5:
                ptr = n5_ptr
            elif s == 6:
                ptr = n6_ptr
            else:
                ptr = n7_ptr
            p = tl.load(probs_ptr + t * R * S + pid_r * S + s)
            v = tl.load(ptr + t * width + d, mask=dmask, other=0.0)
            acc += p.to(tl.float32) * v.to(tl.float32)
    tl.store(out_ptr + (t * R + pid_r) * width + d, acc, mask=dmask)


def fused_mudd_mix(normed: list[torch.Tensor], probs: torch.Tensor) -> torch.Tensor:
    """mix[T, R, D] fp32 from normed sources ([T, D] fp32 each) and
    probs ([T, R, S] fp32).  Sequential source order, bit-exact vs eager."""
    T, R, S = probs.shape
    width = normed[0].shape[-1]
    out = torch.empty((T, R, width), dtype=torch.float32, device=probs.device)
    block_d = 1024 if width >= 1024 else triton.next_power_of_2(max(width, 1))
    ptrs = []
    for s in range(MAX_SOURCES):
        ptrs.append(normed[s] if s < S else probs)  # dummy pointer, never loaded
    grid = (triton.cdiv(width, block_d), T, R)
    mudd_mix_kernel[grid](
        probs,
        out,
        *ptrs,
        T,
        R,
        S,
        width,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out
