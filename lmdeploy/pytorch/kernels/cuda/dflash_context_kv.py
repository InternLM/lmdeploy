# Copyright (c) OpenMMLab. All rights reserved.
"""Write BF16 DFlash2 context KV directly into TP-local paged storage."""

import triton
import triton.language as tl

from .apply_rotary_pos_emb import _apply_rotary_impl
from .rms_norm import _compute_rms_norm


@triton.jit(do_not_specialize=['table_stride'])
def _context_kv_kernel(
    X,
    Cos,
    Sin,
    Norm,
    Keys,
    Values,
    History,
    Blocks,
    Valid,
    table_stride,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    MASK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_LAYERS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    layer = tl.program_id(1)
    head = tl.program_id(2)
    batch = row // WIDTH
    if MASK:
        if row % WIDTH >= tl.load(Valid + batch):
            return
    loc = tl.load(History + batch) + row % WIDTH
    page = tl.load(Blocks + batch * table_stride + loc // PAGE_SIZE).to(tl.int64)
    dst = page * PAGE_STRIDE + (loc % PAGE_SIZE) * HEADS * HEAD_DIM + head * HEAD_DIM
    src = (row * NUM_LAYERS + layer) * 2 * HEADS * HEAD_DIM + head * HEAD_DIM
    d = tl.arange(0, HEAD_DIM)
    x = tl.load(X + src + d)
    v = tl.load(X + src + HEADS * HEAD_DIM + d)
    w = tl.load(Norm + layer * HEAD_DIM + d)
    k = _compute_rms_norm(x, w, EPS, HEAD_DIM).to(tl.bfloat16)
    lo, hi = tl.split(tl.trans(tl.reshape(k, (2, HEAD_DIM // 2))))
    j = tl.arange(0, HEAD_DIM // 2)
    p = row * HEAD_DIM + j
    cl = tl.load(Cos + p).to(tl.bfloat16)
    ch = tl.load(Cos + p + HEAD_DIM // 2).to(tl.bfloat16)
    sl = tl.load(Sin + p).to(tl.bfloat16)
    sh = tl.load(Sin + p + HEAD_DIM // 2).to(tl.bfloat16)
    a, b = _apply_rotary_impl(lo, hi, cl, ch, sl, sh)
    for i in tl.static_range(NUM_LAYERS):
        if layer == i:
            tl.store(Keys[i] + dst + j, a)
            tl.store(Keys[i] + dst + HEAD_DIM // 2 + j, b)
            tl.store(Values[i] + dst + d, v)


def launch_context_kv(kv, rope, norm, eps, keys, values, history, blocks, valid):
    cos, sin = rope
    num_layers = len(keys)
    page_size = int(keys[0].size(1))
    heads = int(keys[0].size(2))
    head_dim = int(keys[0].size(3))
    assert cos.shape == sin.shape == (kv.size(0), head_dim)
    assert blocks.stride(1) == 1 and history.is_contiguous()
    assert kv.shape[1] == num_layers * 2 * heads * head_dim and kv.is_contiguous()
    _context_kv_kernel[(kv.size(0), num_layers, heads)](
        kv,
        cos.contiguous(),
        sin.contiguous(),
        norm,
        keys,
        values,
        history,
        blocks,
        valid,
        blocks.stride(0),
        heads,
        kv.size(0) // history.numel(),
        keys[0].stride(0),
        eps,
        valid is not None,
        head_dim,
        num_layers,
        page_size,
        num_warps=1,
    )
