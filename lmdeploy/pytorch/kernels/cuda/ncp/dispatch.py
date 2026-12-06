# Copyright (c) OpenMMLab. All rights reserved.
"""Centralized Hopper BF16 dispatch thresholds and predicates for NCP 9B.

Every threshold below records an empirically validated crossover or a BF16 bit-exact rounding boundary. Keep changes
paired with step10000 regression checks.
"""
import torch

from ..utils import is_hopper

# Generic packed linear projection (BF16 full-K FP32 accumulation).
PACKED_LINEAR_DENSE_MIN_ROWS = 256
PACKED_LINEAR_BMM_GROUPS = 2

# Gated DeltaNet (GDN) projection & recurrence crossovers (Hopper BF16).
GDN_RECURRENT_APPEND_MAX_WARM = 256
GDN_RECURRENT_APPEND_MAX_TOKENS = 512
GDN_PREFILL_DENSE_PROJ_MIN_ROWS = 128
GDN_OUT_PROJ_DENSE_MIN_ROWS = 128
GDN_OUT_PROJ_DECODE_TILE_N_MAX_ROWS = 48
GDN_GROUPED_DECODE_EAGER_MAX_ROWS = 32
GDN_GROUPED_DECODE_CAPTURE_MAX_ROWS = 64
_GDN_9B_SPLIT_SIZES = (2048, 2048, 4096, 4096, 32, 32)
_GDN_9B_IN_PROJ_SHAPE = (12352, 4096)

# Multi-head Latent Attention (MLA) compact cache & output projection thresholds.
MLA_OUT_PROJ_DENSE_MIN_ROWS = 256
MLA_OUT_PROJ_DENSE_MULTIPLES = (64, 128, 192)
MLA_OUT_PROJ_9B_SHAPE = (4096, 6144)
MLA_OUT_PROJ_DECODE_TILE_N_MAX_ROWS = 16
MLA_COMPACT_APPEND_SHORT_MAX_LEN = 128
MLA_COMPACT_DECODE_MIN_CAPACITY = 4096
MLA_COMPACT_DECODE_B1_P64_MIN_CAPACITY = 32768

# FFN SwiGLU & down-projection thresholds (Hopper BF16).
FFN_FUSED_SWIGLU_MAX_ROWS = 32
FFN_9B_GATE_UP_SHAPE = (24576, 4096)
FFN_DOWN_PROJ_BMM_MAX_ROWS = 1024
FFN_DOWN_PROJ_BMM_GROUPS = 4

# MUDD routing thresholds.
SELF_MUDD_HOPPER_MAX_ROWS = 4096
SELF_MUDD_INPUT_NORM_MAX_ROWS = 64


def use_hopper_packed_bmm(x: torch.Tensor, weight: torch.Tensor, bias, groups: int) -> bool:
    """Split N into two batched GEMMs to prevent cuBLAS split-K on small M
    while matching full-K FP32 accumulation bit-for-bit across M=1..255 on
    Hopper."""
    rows, features = x.shape
    width = weight.shape[0]
    return (rows > 0 and bias is None and groups == 1 and x.is_cuda and weight.device == x.device
            and x.dtype == torch.bfloat16 and weight.dtype == x.dtype
            and width % 32 == 0 and features % 16 == 0
            and ((width >= 512 and features >= 1536)
                 or (rows >= 64 and width >= 4096 and features >= 512))
            and is_hopper(x.device))


def use_gdn_recurrent_append(max_warm_append, num_tokens, device) -> bool:
    """Measured per clock on Hopper; keep cold rows on chunk arithmetic."""
    return (max_warm_append is not None
            and max_warm_append <= GDN_RECURRENT_APPEND_MAX_WARM
            and num_tokens <= GDN_RECURRENT_APPEND_MAX_TOKENS
            and device.type == 'cuda'
            and is_hopper(device))


def use_gdn_dense_out_proj(flat: torch.Tensor, weight: torch.Tensor) -> bool:
    """Select dense F.linear vs packed_linear (2-group BMM on SM90 BF16)."""
    rows = len(flat)
    if rows >= GDN_OUT_PROJ_DENSE_MIN_ROWS:
        return True
    if weight.shape != (4096, 4096):
        return False
    if rows == 64:
        return True
    if rows > 64:
        use_hopper_bmm = (flat.is_cuda and flat.dtype == torch.bfloat16
                          and weight.dtype == flat.dtype
                          and weight.device == flat.device
                          and is_hopper(flat.device))
        return not use_hopper_bmm
    return False


def gdn_out_proj_tile_n(rows: int, decode: bool) -> int | None:
    return 32 if decode and rows <= GDN_OUT_PROJ_DECODE_TILE_N_MAX_ROWS else None


def use_gdn_grouped_decode_proj(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                weight: torch.Tensor, split_sizes: tuple[int, ...]) -> bool:
    """Use the fused grouped GDN input projection on Hopper decode shapes."""
    rows = len(q)
    row_ok = (0 < rows <= GDN_GROUPED_DECODE_EAGER_MAX_ROWS
              or (GDN_GROUPED_DECODE_EAGER_MAX_ROWS < rows <= GDN_GROUPED_DECODE_CAPTURE_MAX_ROWS
                  and torch.cuda.is_current_stream_capturing()))
    return (row_ok and split_sizes == _GDN_9B_SPLIT_SIZES
            and weight.shape == _GDN_9B_IN_PROJ_SHAPE and weight.is_contiguous()
            and q.dtype == k.dtype == v.dtype == weight.dtype == torch.bfloat16
            and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
            and is_hopper(q.device))


def use_mla_dense_out_proj(rows: int, weight_shape: tuple[int, ...]) -> bool:
    return (rows >= MLA_OUT_PROJ_DENSE_MIN_ROWS
            or (rows in MLA_OUT_PROJ_DENSE_MULTIPLES and weight_shape == MLA_OUT_PROJ_9B_SHAPE))


def mla_out_proj_tile_n(rows: int, decoding: bool) -> int | None:
    # On the Hopper compact path, narrow N tiles expose more independent work for one M tile.
    return 16 if decoding and rows <= MLA_OUT_PROJ_DECODE_TILE_N_MAX_ROWS else None


def use_compact_mla_append(history: int, length: int, page_size: int, batch: int) -> bool:
    """Hopper: native 64-position tiles amortize the compact read over longer histories."""
    if not history:
        return False
    if length <= MLA_COMPACT_APPEND_SHORT_MAX_LEN:
        return True
    if page_size < 64:
        return False
    return (history >= 8192 and length <= 160) or (batch == 1 and history >= 32768 and length <= 192)


def use_hopper_mla_decode(query: torch.Tensor, kv: torch.Tensor, scale_view: torch.Tensor,
                          rank: int, width: int, decode_plan) -> bool:
    """Check whether the wave-aware Hopper split-K decode kernel applies."""
    plan_table = getattr(decode_plan, 'block_table', None)
    plan_lengths = getattr(decode_plan, 'tiled_lengths', None)
    if plan_table is None or plan_lengths is None:
        return False
    batch = query.size(0)
    capacity = plan_table.size(1) * width
    return (plan_table.size(0) == batch
            and capacity >= MLA_COMPACT_DECODE_MIN_CAPACITY
            and (batch != 1 or width == 16 or capacity >= MLA_COMPACT_DECODE_B1_P64_MIN_CAPACITY)
            and getattr(decode_plan, 'page_size', None) == width
            and batch >= 1 and query.is_cuda and query.dtype == torch.bfloat16
            and query.stride(-1) == 1 and query.shape[1:] == (1, 24, 576) and rank == 512
            and width in (16, 64) and kv.is_contiguous() and kv.dtype == query.dtype
            and kv.device == query.device and (width != 64 or kv.data_ptr() % 16 == 0)
            and scale_view.shape == (kv.size(0), width, 24) and scale_view.is_contiguous()
            and scale_view.dtype == torch.float32 and scale_view.device == query.device
            and plan_lengths.device == query.device
            and is_hopper(query.device))


def supports_hopper_gate_up_swiglu(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Check Hopper BF16 9B gate/up geometry for fused SwiGLU or dense F.linear
    fast path."""
    rows, features = x.shape
    return (rows > 0 and features == FFN_9B_GATE_UP_SHAPE[1]
            and weight.shape == FFN_9B_GATE_UP_SHAPE
            and x.is_cuda and x.dtype == torch.bfloat16 and weight.dtype == x.dtype
            and x.is_contiguous() and weight.is_contiguous()
            and is_hopper(x.device))
