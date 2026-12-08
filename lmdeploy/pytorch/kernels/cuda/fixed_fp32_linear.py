# Copyright (c) OpenMMLab. All rights reserved.
"""FP32 projection with a batch-independent IEEE K32 accumulation schedule."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['rows'])
def _fixed_fp32_linear(
    X,
    W,
    Bias,
    Out,
    rows,
    N: tl.constexpr,
    K: tl.constexpr,
    WS0: tl.constexpr,
    WS1: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr = 64,
    BLOCK_M: tl.constexpr = 16,
):
    m = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    n = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    kk = tl.arange(0, 32)
    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for block in range(tl.cdiv(K, 32)):
        k = block * 32 + kk
        x = tl.load(X + m[:, None] * K + k[None, :], (m[:, None] < rows) & (k[None, :] < K), 0)
        w = tl.load(W + n[None, :] * WS0 + k[:, None] * WS1, (n[None, :] < N) & (k[:, None] < K), 0)
        acc = tl.dot(x, w, acc, input_precision='ieee')
    if HAS_BIAS:
        acc += tl.load(Bias + n, n < N, 0)[None, :]
    tl.store(Out + m[:, None] * N + n[None, :], acc, (m[:, None] < rows) & (n[None, :] < N))


@triton.jit(do_not_specialize=['M'])
def _fixed_fp32_splitk_partial(X,W,S,M,N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    split=tl.program_id(2)
    kk=tl.arange(0,32)
    acc=tl.full((BM,BN),0,tl.float32)
    for block in range(tl.cdiv(K,128)):
        k=split*(K//4)+block*32+kk
        x=tl.load(X+m[:,None]*K+k[None,:],m[:,None]<M,0)
        w=tl.load(W+n[None,:]*K+k[:,None],n[None,:]<N,0)
        acc=tl.dot(x,w,acc,input_precision='ieee')
    off=(split.to(tl.int64)*M+m[:,None].to(tl.int64))*N+n[None,:]
    tl.store(S+off,acc,(m[:,None]<M)&(n[None,:]<N))


@triton.jit(do_not_specialize=['size'])
def _fixed_fp32_splitk_combine(S,Y,size,B:tl.constexpr):
    size=tl.cast(size,tl.int64)
    i=tl.program_id(0).to(tl.int64)*B+tl.arange(0,B)
    a = tl.load(S + i, i < size, 0)
    b = tl.load(S + size + i, i < size, 0)
    c = tl.load(S + 2 * size + i, i < size, 0)
    d = tl.load(S + 3 * size + i, i < size, 0)
    tl.store(Y+i,(a+b)+(c+d),i<size)




def _fixed_splitk4_projection(x: torch.Tensor, weight: torch.Tensor):
    """Fixed four-part K schedule, independent of the query batch size.

    Bound scratch by row chunks without changing any row's K accumulation. All temporaries and consumers use the
    caller's current CUDA stream.
    """
    rows, k = x.shape
    n = weight.shape[0]
    out = x.new_empty((rows, n))
    if not rows or not n:
        return out
    scratch = x.new_empty((4, min(rows, 128), n))
    for start in range(0, rows, 128):
        count = min(rows - start, 128)
        large, single = count >= 64, count == 1
        bm = 1 if single else 64 if large else 8 if count <= 8 else 16
        bn = 128 if single or large else 256
        _fixed_fp32_splitk_partial[(triton.cdiv(count, bm), triton.cdiv(n, bn), 4)](
            x[start:start + count], weight, scratch, count, n, k, bm, bn,
            num_warps=4 if large else 2, num_stages=4 if large else 2)
        _fixed_fp32_splitk_combine[(triton.cdiv(count * n, 512),)](
            scratch, out[start:start + count], count * n, 512)
    return out


def fixed_fp32_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None):
    """Project the final dimension using a fixed FP32 reduction geometry."""
    if (x.ndim < 1 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]
            or x.dtype != torch.float32 or weight.dtype != torch.float32
            or not x.is_cuda or weight.device != x.device):
        raise ValueError('Fixed FP32 projection requires matching CUDA FP32 operands.')
    if bias is not None and (bias.shape != weight.shape[:1] or bias.dtype != weight.dtype or bias.device != x.device):
        raise ValueError('Fixed FP32 projection bias must match weight rows, dtype and device.')
    values = x.reshape(-1, x.shape[-1]).contiguous()
    # Never vary K partitions with M: that would reintroduce batch dependence.
    # Bound vocabulary so the fast kernel row products fit signed int32.
    # Generic/noncontiguous/bias projections retain the original fixed path.
    if weight.is_contiguous() and weight.shape[1] == 4096 and 8192 <= weight.shape[0] <= 524288 and bias is None:
        return _fixed_splitk4_projection(values, weight).reshape(*x.shape[:-1], weight.shape[0])
    out = x.new_empty((*x.shape[:-1], weight.shape[0]))
    # Wider vocabulary tiles amortize the IEEE K32 loop without changing its reduction.
    # Small K2048 vocabulary shards under-fill the wider SM90 tiles.
    wide = (weight.is_contiguous()
            and ((weight.shape[1] == 4096 and weight.shape[0] >= 1024)
                 or (weight.shape[1] == 2048 and weight.shape[0] >= 24576)))
    # Reuse each weight tile across more rows without changing K32 accumulation.
    large = wide and values.shape[0] >= 64
    single = wide and weight.shape[1] == 4096 and values.shape[0] == 1
    block_n = 128 if large or single else (256 if wide else 64)
    block_m = 1 if single else (64 if large else (8 if wide and values.shape[0] <= 8 else 16))
    warps = 4 if large or not wide else 2
    stages = 4 if large else 2
    if values.shape[0] and weight.shape[0]:
        _fixed_fp32_linear[(triton.cdiv(values.shape[0], block_m), triton.cdiv(weight.shape[0], block_n))](
            values, weight, bias, out, values.shape[0], weight.shape[0], weight.shape[1],
            weight.stride(0), weight.stride(1), bias is not None, block_n, block_m, num_warps=warps, num_stages=stages)
    return out
