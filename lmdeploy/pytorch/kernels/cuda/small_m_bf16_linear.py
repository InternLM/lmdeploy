# Copyright (c) OpenMMLab. All rights reserved.
"""Fixed-K BF16 eager projection.

Graph and unvalidated shapes stay with cuBLASLt.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _fixed_bf16_linear_kernel(X,W,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,XS:tl.constexpr,WS:tl.constexpr):
 n=tl.program_id(0)*64+tl.arange(0,64)
 m=tl.program_id(1)*16+tl.arange(0,16)
 k=tl.arange(0,128)
 acc=tl.full((64,16),0,tl.float32)
 for start in range(tl.cdiv(K,128)):
  kk=start*128+k
  w=tl.load(W+n[:,None]*WS+kk[None,:],(n[:,None]<N)&(kk[None,:]<K),other=0)
  x=tl.load(X+m[None,:]*XS+kk[:,None],(m[None,:]<M)&(kk[:,None]<K),other=0)
  acc=tl.dot(w,x,acc)
 tl.store(Y+m[None,:]*N+n[:,None],acc,(m[None,:]<M)&(n[:,None]<N))


@triton.jit(do_not_specialize=['M'],do_not_specialize_on_alignment=['M'])
def _fixed_bf16_runtime_m_kernel(X,W,Y,M,N:tl.constexpr,K:tl.constexpr,XS:tl.constexpr,WS:tl.constexpr):
 n=tl.program_id(0)*64+tl.arange(0,64)
 m=tl.program_id(1)*16+tl.arange(0,16)
 k=tl.arange(0,128)
 acc=tl.full((64,16),0,tl.float32)
 for start in range(tl.cdiv(K,128)):
  kk=start*128+k
  w=tl.load(W+n[:,None]*WS+kk[None,:],(n[:,None]<N)&(kk[None,:]<K),other=0)
  x=tl.load(X+m[None,:]*XS+kk[:,None],(m[None,:]<M)&(kk[:,None]<K),other=0)
  acc=tl.dot(w,x,acc)
 tl.store(Y+m[None,:]*N+n[:,None],acc,(m[None,:]<M)&(n[:,None]<N))


_BF16_SHAPES = frozenset({(4096, 24576), (8192, 4096), (4096, 64),
                          (4096, 128), (4096, 256), (1536, 4096)})


# Actual Qwen3.5 TP4 eager shapes; legacy GLM eligibility stays unchanged.
_QWEN_BF16_SHAPES = frozenset({(2048, 2048), (2048, 1024), (2048, 16),
                               (1024, 2048), (2048, 256), (128, 2048),
                               (2048, 2560), (4096, 2048)})


def _qwen_eager_eligible(x, weight, m, n, k, dtype):
    small = 1 <= m <= 512 and (k, n) in _QWEN_BF16_SHAPES
    prefill = 2048 <= m <= 8192 and k == 2048 and n in (8, 64, 256)
    if (dtype != torch.bfloat16 or not (small or prefill)
            or x.storage_offset() or weight.storage_offset()):
        return False
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        return False
    if torch.cuda.get_device_capability(x.device)[0] != 9:
        return False
    from lmdeploy.pytorch.model_inputs import get_step_ctx_manager
    manager = get_step_ctx_manager()
    ctx = manager.current_context() if manager is not None else None
    # Keep batches of short prompts on their original projection path.
    if prefill and (getattr(ctx, 'max_q_seqlen', None) or 0) < 2048:
        return False
    config = getattr(ctx, 'model_config', None)
    hf_config = getattr(config, 'hf_config', None)
    return getattr(hf_config, 'model_type', None) == 'qwen3_5_moe'


def try_small_m_bf16_linear(x, weight, *, out_dtype=None):
    """Return a fresh result for validated eager shapes, otherwise None.

    No persistent output buffer: callers and captured consumers own their outputs.
    """
    from lmdeploy.pytorch.backends.cuda.batch_invariant import is_batch_invariant_policy_enabled

    if not is_batch_invariant_policy_enabled() or torch.compiler.is_compiling():
        return None
    if (not x.is_cuda or x.device != weight.device or x.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16 or x.ndim < 2 or weight.ndim != 2):
        return None
    if not x.is_contiguous() or not weight.is_contiguous():
        return None
    k = x.shape[-1]
    if k != weight.shape[1] or k == 0:
        return None
    m, n = x.numel() // k, weight.shape[0]
    dtype = x.dtype if out_dtype is None else out_dtype
    legacy = 1 <= m <= 32 and (
        (dtype == torch.float32 and (k, n) == (4096, 288))
        or (dtype == torch.bfloat16 and (k, n) in _BF16_SHAPES))
    # Graph/compile stay on the library path, including Qwen eager shapes.
    if torch.cuda.is_current_stream_capturing():
        return None
    qwen = not legacy and _qwen_eager_eligible(x, weight, m, n, k, dtype)
    if not legacy and not qwen:
        return None
    y = torch.empty((*x.shape[:-1], n), device=x.device, dtype=dtype)
    kernel = _fixed_bf16_runtime_m_kernel if qwen else _fixed_bf16_linear_kernel
    stages = 4 if (k == 8192 and n == 4096) else 2
    kernel[(triton.cdiv(n, 64), triton.cdiv(m, 16))](
        x, weight, y, m, n, k, k, k, num_warps=4, num_stages=stages)
    return y
