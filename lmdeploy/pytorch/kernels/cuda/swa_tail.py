# Copyright (c) OpenMMLab. All rights reserved.
import triton
import triton.language as tl


@triton.jit
def _copy_tail(ptrs, src, dst, count, stride: tl.constexpr, width: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < count * width
    src_off = tl.cast(src, tl.int64) * stride + i
    dst_off = tl.cast(dst, tl.int64) * stride + i
    for j in tl.static_range(10):
        x = tl.load(ptrs[j] + src_off, mask, other=0.)
        tl.store(ptrs[j] + dst_off, x, mask)


def copy_tail(cache, descriptor):
    src, dst, start, end = descriptor
    data = tuple(t for pair in cache for t in pair)
    t = data[0]
    off = start % t.size(1)
    n = end - start
    if (off == 0 and len(data) == 10 and t.is_cuda and t[0].is_contiguous()
            and all(x.shape == t.shape and x.stride() == t.stride() for x in data)):
        width = t[0, 0].numel()
        _copy_tail[(triton.cdiv(n * width, 256),)](data, src, dst, n, t.stride(0), width, 256)
    else:
        for x in data:
            x[dst, off:off+n].copy_(x[src, off:off+n])
