# Copyright (c) OpenMMLab. All rights reserved.
"""FlashKDA providers for GLM's compact, indexed recurrent state."""

from functools import cache, partial

import torch
import triton
import triton.language as tl

from lmdeploy.utils import get_logger

from .gated_delta_rule import _state_select


@triton.jit
def _export_states(Pool, Final, Checkpoint, Sources, Destinations, CheckpointIds, Offsets, Cu,
                   unit_stride, num_units, INNER: tl.constexpr, BLOCK: tl.constexpr,
                   HAS_CHECKPOINT: tl.constexpr):
    row = tl.program_id(0)
    lanes = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(Cu + row + 1) - tl.load(Cu + row)
    src = tl.load(Sources + row)
    dst = tl.load(Destinations + row)
    if (length > 0) & (src >= 0) & (src < num_units):
        dense = row.to(tl.int64) * INNER + lanes
        final = tl.load(Final + dense, lanes < INNER, 0)
        if (dst > 0) & (dst < num_units):
            tl.store(Pool + dst.to(tl.int64) * unit_stride + lanes, final, lanes < INNER)
        if HAS_CHECKPOINT:
            cp = tl.load(CheckpointIds + row)
            offset = tl.load(Offsets + row)
            if (cp > 0) & (cp < num_units) & (cp != src) & (cp != dst):
                # A terminal checkpoint can have a partial last tile. The
                # provider only guarantees interior snapshots on tile boundaries.
                if offset == length:
                    tl.store(Pool + cp.to(tl.int64) * unit_stride + lanes, final, lanes < INNER)
                elif Checkpoint is not None:
                    if (offset > 0) & (offset < length) & (offset % 64 == 0):
                        value = tl.load(Checkpoint + dense, lanes < INNER, 0)
                        tl.store(Pool + cp.to(tl.int64) * unit_stride + lanes, value, lanes < INNER)


def _indexed_prefill(kernel, q, k, v, gate, beta, pool, sources, destinations, meta, a_log, dt_bias, lower_bound,
                     *, out=None):
    if q.size(1) == 0:
        return torch.empty_like(gate)
    # Snapshot every input before exporting any writable or aliased unit.
    initial = _state_select(pool.unsqueeze(1), sources, torch.zeros_like(sources))
    if out is None:
        out, final, checkpoint = kernel(q, k, v, gate, beta, initial, meta, a_log, dt_bias, lower_bound)
    else:
        out, final, checkpoint = kernel(q, k, v, gate, beta, initial, meta, a_log, dt_bias, lower_bound, out=out)
    inner = q.size(2) * q.size(3)**2
    _export_states[(sources.numel(), triton.cdiv(inner, 1024))](
        pool, final, checkpoint, sources, destinations.contiguous(), meta.checkpoint_ids,
        meta.checkpoint_offsets, meta.cu_seqlens, pool.stride(0), pool.size(0),
        INNER=inner, BLOCK=1024, HAS_CHECKPOINT=meta.checkpoint_ids is not None)
    return out


@cache
def load_fla_flashkda_prefill():
    """Use FLA's public FlashKDA backend for compact prefills without
    checkpoint requests."""
    from fla.ops.kda import chunk_kda
    from flash_kda import fwd  # noqa: F401 - validate the explicitly requested wheel at startup

    @torch.inference_mode()
    def kernel(q, k, v, gate, beta, initial, meta, a_log, dt_bias, lower_bound):
        # FLA 0.5.2 allocates an FP32 final state. The wheel requires matching initial/final dtypes.
        out, final = chunk_kda(q=q.contiguous(), k=k.contiguous(), v=v.contiguous(), g=gate, beta=beta,
                               A_log=a_log, dt_bias=dt_bias, initial_state=initial.float(), output_final_state=True,
                               use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                               safe_gate=True, lower_bound=lower_bound, state_v_first=True, cu_seqlens=meta.cu_seqlens)
        return out, final, None

    get_logger('lmdeploy').info('Using FLA FlashKDA for indexed prefill without checkpoint metadata.')
    return partial(_indexed_prefill, kernel)


@cache
def load_flashkda_prefill(library: str = ''):
    """Load only the stable-ABI operators from the selected FlashKDA build."""
    if library:
        torch.ops.load_library(library)
    else:
        try:
            from lmdeploy_flashkda import _flashkda_C
        except ModuleNotFoundError as exc:
            raise ImportError('Indexed FlashKDA requires the lmdeploy-flashkda provider from the CUDA 13 image '
                              'or an explicit LMDEPLOY_FLASH_KDA_LIB_PATH path.') from exc
        library = _flashkda_C.__file__

    get_size = torch.ops._flashkda_C.get_workspace_size.default
    forward = torch.ops._flashkda_C.fwd.default
    get_logger('lmdeploy').info('Loaded SM90 FlashKDA prefill operators from %s.', library)

    def kernel(q, k, v, gate, beta, initial, meta, a_log, dt_bias, lower_bound, *, out=None):
        _, tokens, heads, dim = q.shape
        if out is None:
            out = torch.empty_like(gate)
        final = torch.empty_like(initial)
        checkpoint = (torch.empty_like(initial)
                      if meta.checkpoint_ids is not None and meta.needs_interior_checkpoint else None)
        workspace = q.new_empty(get_size(tokens, heads, initial.size(0)), dtype=torch.uint8)
        forward(q, k, v, gate, beta, dim**-0.5, out, workspace, a_log.view(heads), dt_bias.view(heads, dim),
                lower_bound, initial, final, meta.cu_seqlens, checkpoint,
                meta.checkpoint_offsets if checkpoint is not None else None)
        return out, final, checkpoint

    return partial(_indexed_prefill, kernel)
