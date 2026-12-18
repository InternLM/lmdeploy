# Copyright (c) OpenMMLab. All rights reserved.
"""Hopper Qwen4 NVFP4 reader with the original split count for each query."""

import os
import shlex
from functools import cache
from hashlib import sha256
from pathlib import Path

import torch

from lmdeploy.utils import get_logger

_READER_SCRATCH_BYTES = 32 * 1024**2
_FLASHINFER_QSA_HEADER_SHA256 = 'e3b4241a4dc80de1e126fb05cacd10c3a7eead560dfa2b0475fa4feeb5cb8a3b'


def _reader_source(header: bytes) -> str | None:
    """Adapt the installed FlashInfer kernel entries, preserving their bodies.

    The SHA covers the entire FlashInfer 0.7.6 header at ebf047a43bf84a2d0a635d25c697b51f4addded9. Keep its notice and
    annotate our launch-only modifications in the source passed to the compiler.
    """
    if sha256(header).hexdigest() != _FLASHINFER_QSA_HEADER_SHA256:
        return None
    source = header.decode('utf-8')
    edits = (
        (
            '__global__ void __launch_bounds__(kNumThreads) SparsePagedAttentionKernel(const Params p) {',
            '// LMDeploy adaptation: caller supplies the row, head and split.\n'
            '__device__ __forceinline__ void ReadRow(const Params p, int row, int kv_head, int split) {',
        ),
        (
            '  const int row = F == KvFormat::kNVFP4 ? blockIdx.y : blockIdx.x;\n'
            '  const int kv_head = F == KvFormat::kNVFP4 ? blockIdx.x : blockIdx.y, split = blockIdx.z;\n',
            '',
        ),
        (
            '  extern __shared__ __align__(16) uint8_t smem_buffer[];\n'
            '  SharedStorage<F>& smem = *reinterpret_cast<SharedStorage<F>*>(smem_buffer);',
            '  // LMDeploy adaptation: the Hopper NVFP4 storage fits static shared memory.\n'
            '  __shared__ SharedStorage<F> smem;',
        ),
        (
            '__global__ void __launch_bounds__(32 * kMergeWarps<F>) MergeKernel(const MergeParams p) {\n'
            '  const int row = blockIdx.x, head = blockIdx.y;',
            '// LMDeploy adaptation: caller supplies the row and output head.\n'
            '__device__ __forceinline__ void MergeRow(const MergeParams p, int row, int head) {',
        ),
    )
    for old, new in edits:
        if source.count(old) != 1:
            return None
        source = source.replace(old, new, 1)
    start = source.index('template <KvFormat F>\ninline cudaError_t PrepareKernel()')
    end = source.index('}  // namespace qsa_sparse_paged', start)
    bridge = Path(__file__).with_suffix('.cuh').read_text(encoding='utf-8')
    return ('// FlashInfer 0.7.6 header adapted by LMDeploy for per-row split dispatch.\n'
            + source[:start] + source[end:] + '\n' + bridge)


def _mixed_split_plan(rows: int, tile: int, width: int, sm_count: int) -> tuple[int, int, int] | None:
    """Group full tiles and keep an eligible short tail's own split count."""
    tiles = (width + 63) // 64
    # This is the NVFP4 split rule of the audited FlashInfer reader. Its
    # group size is eight query heads over each of the two KV heads.
    full_splits = min(tiles, max(1, sm_count // tile))
    full_rows = rows - rows % tile
    if full_rows < 2 * tile or not 2 <= full_splits <= 8:
        return None
    per_row = 16 * (256 + 1) * 4  # FP32 partials plus LSE
    if full_rows * full_splits * per_row > _READER_SCRATCH_BYTES:
        return None
    if full_rows == rows:
        return rows, full_splits, full_splits
    tail_splits = min(tiles, max(1, sm_count // (rows - full_rows)))
    if tail_splits <= 8 and rows * max(full_splits, tail_splits) * per_row <= _READER_SCRATCH_BYTES:
        return rows, full_splits, tail_splits
    return full_rows, full_splits, full_splits


def _compile_reader(include: Path, source: str):
    import tilelang
    from tilelang import language as T
    from tilelang.contrib import nvcc

    cccl = Path(nvcc.find_cuda_path()) / 'include' / 'cccl'
    flags = [f'-I{include}', '-DFLASHINFER_ENABLE_F16', '-DFLASHINFER_ENABLE_BF16',
             '-DFLASHINFER_ENABLE_FP8_E4M3', '-DFLASHINFER_ENABLE_FP8_E5M2',
             '-DFLASHINFER_ENABLE_FP8_E8M0', '-DFLASHINFER_ENABLE_FP4_E2M1']
    if cccl.is_dir():
        flags.append(f'-I{cccl}')
    flags.extend(shlex.split(os.environ.get('FLASHINFER_EXTRA_CUDAFLAGS', '')))

    @tilelang.jit(compile_flags=flags, execution_backend='tvm_ffi',
                  pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
    def build_kernels(cuda_source: str):
        rows = T.dynamic('rows')
        blocks = T.dynamic('blocks')
        requests = T.dynamic('requests')
        table_width = T.dynamic('table_width')
        index_width = T.dynamic('index_width')
        table_stride = T.dynamic('table_stride')
        q_stride = T.dynamic('q_stride')
        out_stride = T.dynamic('out_stride')
        page_stride = T.dynamic('page_stride')
        token_stride = T.dynamic('token_stride')
        head_stride = T.dynamic('head_stride')
        splits = T.dynamic('splits')

        @T.prim_func
        def qwen4_mixed_nvfp4_reader(Q: T.StridedTensor[(rows, 16, 256), (q_stride, 256, 1), T.bfloat16],
                      Key: T.StridedTensor[(blocks, 64, 2, 144), (page_stride, token_stride, head_stride, 1), T.uint8],
                      Value: T.StridedTensor[(blocks, 64, 2, 144),
                                             (page_stride, token_stride, head_stride, 1), T.uint8],
                      Indices: T.Tensor[(rows, index_width), T.int32],
                      BlockMap: T.StridedTensor[(requests, table_width), (table_stride, 1), T.int32],
                      Request: T.Tensor[(rows,), T.int32],
                      Gate: T.Tensor[(rows, 16, 256), T.bfloat16],
                      Out: T.StridedTensor[(rows, 16, 256), (out_stride, 256, 1), T.bfloat16],
                      Partial: T.Tensor[(splits, rows, 16, 256), T.float32],
                      Lse: T.Tensor[(splits, rows, 16), T.float32],
                      full_rows: T.int32, full_splits: T.int32, tail_splits: T.int32):
            with T.Kernel(2, rows, splits, threads=128, prelude=cuda_source):
                T.evaluate(T.call_extern('int32', 'flashinfer::qsa_sparse_paged::read_qwen4_window',
                                         Q.data, Key.data, Value.data, Indices.data, BlockMap.data, Request.data,
                                         Gate.data, T.access_ptr(Out, 'w'), T.access_ptr(Partial, 'w'),
                                         T.access_ptr(Lse, 'w'), rows, blocks, requests, table_width, index_width,
                                         table_stride, q_stride, out_stride, page_stride, token_stride, head_stride,
                                         full_rows, full_splits, tail_splits))
            with T.Kernel(rows, 16, threads=32, prelude=cuda_source):
                T.evaluate(T.call_extern('int32', 'flashinfer::qsa_sparse_paged::merge_qwen4_window',
                                         Gate.data, T.access_ptr(Out, 'w'), T.access_ptr(Partial, 'rw'),
                                         T.access_ptr(Lse, 'rw'), rows, out_stride, full_rows, full_splits,
                                         tail_splits))

        return qwen4_mixed_nvfp4_reader

    return build_kernels(source)


@cache
def _sm90_count(device: torch.device) -> int:
    if device.type != 'cuda' or torch.version.cuda is None or torch.cuda.get_device_capability(device) != (9, 0):
        return 0
    return torch.cuda.get_device_properties(device).multi_processor_count


@cache
def _prepare_mixed_reader(device: torch.device):
    try:
        import flashinfer

        if flashinfer.__version__ != '0.7.6' or os.environ.get('FLASHINFER_DISABLE_JIT'):
            return None
        include = Path(flashinfer.__file__).resolve().parent / 'data' / 'include'
        header = include / 'flashinfer' / 'attention' / 'qsa_sparse_paged.cuh'
        if not header.is_file():
            return None
        source = _reader_source(header.read_bytes())
        if source is None:
            return None
        with torch.cuda.device(device):
            reader = _compile_reader(include, source)
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        get_logger('lmdeploy').warning('Qwen4 mixed NVFP4 reader setup failed: %s', str(exc).partition('\n')[0])
        return None
    get_logger('lmdeploy').info('Qwen4 long prefill uses the mixed NVFP4 reader on %s.', device)
    return reader


def _reader_layout_supported(q, k_cache, v_cache, indices, table, request, gate, out) -> bool:
    """Check the vector loads and non-overlapping output of the CUDA bridge."""
    if q.ndim != 3 or q.shape[1:] != (16, 256) or q.dtype != torch.bfloat16:
        return False
    if (out.shape != q.shape or out.dtype != q.dtype or gate.shape != q.shape or gate.dtype != q.dtype
            or not gate.is_contiguous()):
        return False
    for t in (q, out):
        if t.stride()[1:] != (256, 1) or t.stride(0) < 16 * 256 or t.stride(0) % 8:
            return False
    if (k_cache.shape[1:] != (64, 2, 144) or not k_cache.size(0) or k_cache.dtype != torch.uint8
            or v_cache.shape != k_cache.shape or v_cache.dtype != k_cache.dtype
            or v_cache.stride() != k_cache.stride()):
        return False
    block_stride, token_stride, head_stride, inner_stride = k_cache.stride()
    if (inner_stride != 1 or head_stride < 144 or token_stride < head_stride + 144
            or block_stride < 63 * token_stride + head_stride + 144
            or any(s % 16 for s in (block_stride, token_stride, head_stride))):
        return False
    rows = q.size(0)
    if (indices.ndim != 2 or indices.size(0) != rows or indices.size(1) < 2 or not indices.is_contiguous()
            or table.ndim != 2 or not table.numel() or table.stride(1) != 1 or table.stride(0) < table.size(1)
            or request.shape != (rows, ) or not request.is_contiguous()
            or any(t.dtype != torch.int32 for t in (indices, table, request))):
        return False
    inputs = (q, k_cache, v_cache, indices, table, request, gate)
    if any(t.device != q.device for t in (*inputs, out)):
        return False
    if any(t.data_ptr() % 16 for t in (q, k_cache, v_cache, gate, out)):
        return False
    # The bridge passes its metadata as int32 and forms byte offsets in int64.
    if any(v >= 2**31 for v in (rows, k_cache.size(0), *table.shape, indices.size(1), table.stride(0),
                                  q.stride(0), out.stride(0), block_stride, token_stride, head_stride)):
        return False
    out_storage = out.untyped_storage().data_ptr()
    return all(t.untyped_storage().data_ptr() != out_storage for t in inputs)


def read_qwen4_nvfp4_window(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, indices: torch.Tensor,
                           table: torch.Tensor, request: torch.Tensor, gate: torch.Tensor, out: torch.Tensor,
                           reader_rows: int) -> int:
    """Read a long score window and return the number of query rows consumed.

    The caller can dispatch any remaining tail through its original reader.
    """
    if not q.is_cuda or not _reader_layout_supported(q, k_cache, v_cache, indices, table, request, gate, out):
        return 0
    sm_count = _sm90_count(q.device)
    if not sm_count or reader_rows <= 0 or q.size(0) > 65535:
        return 0
    plan = _mixed_split_plan(q.size(0), reader_rows, indices.size(1) - 1, sm_count)
    if plan is None:
        return 0
    with torch.cuda.device(q.device):
        if torch.cuda.is_current_stream_capturing():
            return 0
        reader = _prepare_mixed_reader(q.device)
        if reader is None:
            return 0
        read_rows, full_splits, tail_splits = plan
        full_rows = read_rows - read_rows % reader_rows
        slots = max(full_splits, tail_splits)
        partial = q.new_empty((slots, read_rows, 16, 256), dtype=torch.float32)
        lse = q.new_empty((slots, read_rows, 16), dtype=torch.float32)
        reader(q[:read_rows], k_cache, v_cache, indices[:read_rows], table, request[:read_rows], gate[:read_rows],
               out[:read_rows], partial, lse, full_rows, full_splits, tail_splits)
    return read_rows
