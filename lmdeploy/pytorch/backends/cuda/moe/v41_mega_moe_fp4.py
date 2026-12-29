# Copyright (c) OpenMMLab. All rights reserved.
"""DeepGEMM SM90 FP8xFP4 MegaMoE backend for DeepSeek-V4.1-Flash (DP8+EP8 &
TP8+EP8).

Uses ``deep_gemm_mega 2.8.1+`` (``fp8_fp4_mega_moe`` with ``recipe=(1, 1, 128)``,
``activation='swiglu'``, ``activation_clamp=10.0``, external shared experts
``num_shared_experts=0``).

Key SM90 invariants enforced here:
- **Zero-extra-VRAM in-place SF packing:** Transformed MN-major ``int32`` scale
  factors ``[E_loc, MN, K//128]`` have the exact same byte count as canonical
  ``float8_e8m0fnu`` ``[E_loc, MN, K//32]`` and are stored back into the
  canonical scale parameter storage (per-expert contiguous ``[K//128, MN]``
  transposed view), keeping canonical shapes/dtypes intact for zero-copy
  ``forward()``, pointer-stable CUDA graphs, and single-expert RL dirty reload!
- **Never calls ``transform_sf_into_required_layout(..., (1, 32))`` on SM90.**
- **One-shot transform guard + partial dirty-expert slice transform:** Never
  double-transforms weights on repeated ``update_weights()``; RL partial expert
  updates transform ONLY the dirty expert slices and copy in-place.
- **Uniform cross-EP ``num_tokens_for_block_m``:** All EP ranks pass identical
  ``num_tokens_for_block_m`` (even under heterogeneous DP batches / dummy steps
  or uneven TP row splits) and loop identical chunks when prefill exceeds
  workspace capacity.
- **Sleep/wakeup lifecycle:** Caller drains CUDA work & resets CUDA graphs;
  ``release_workspaces()`` executes ``dist.barrier(group)`` before destroying
  ``SymmBuffer``; ``restore_workspaces()`` recreates buffers before recapture.
"""

from __future__ import annotations

import functools
import importlib
import importlib.util
import os
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import triton
import triton.language as tl

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends.moe import FusedMoEV4FP4Impl
from lmdeploy.pytorch.model_inputs import get_step_ctx_manager
from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')

# SM90 MegaMoE aligns capacity to 1920 and reserves <= 2**15 signal blocks of 8 tokens.
_MAX_WORKSPACE_TOKENS = ((1 << 15) * 8 // 1920) * 1920
_DEFAULT_MIN_CAPACITY = 16
_DEFAULT_DECODE_CAPACITY = 128

# Shared runner registry keyed by (id(ep_group), num_experts, top_k, hidden_dim, ffn_dim, capacity, ...)
# so all 40 target layers (or 3 draft layers) share one SymmBuffer instead of allocating 40x!
_SHARED_RUNNERS: dict[tuple[Any, ...], weakref.ref] = {}


def _adaptive_decode_block_m_enabled() -> bool:
    """Return whether adaptive decode block_m selection is enabled for FP4
    MegaMoE."""
    raw = os.environ.get('LMDEPLOY_V41_MEGA_MOE_ADAPTIVE_DECODE_BLOCK_M', '1').strip().lower()
    return raw not in ('0', 'false', 'off', 'no')


@dataclass(frozen=True)
class V41MegaMoEConfig:
    """Validated shape and activation contract for SM90 V4.1 FP4 MegaMoE."""

    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    swiglu_limit: float = 10.0
    output_scale: float = 1.0
    activation: str = 'swiglu'

    def validate(self, ep_size: int) -> None:
        """Validate V4.1 SM90 FP4 MegaMoE configuration against the EP world
        size."""
        if ep_size <= 1:
            raise ValueError(f'V4.1 SM90 FP4 MegaMoE requires ep_size > 1, got {ep_size}.')
        if self.hidden_size <= 0 or (self.hidden_size % 128) != 0:
            raise ValueError(f'V4.1 SM90 FP4 MegaMoE requires hidden_size % 128 == 0, got {self.hidden_size}.')
        if self.intermediate_size <= 0 or (self.intermediate_size % 128) != 0:
            raise ValueError(
                f'V4.1 SM90 FP4 MegaMoE requires intermediate_size % 128 == 0, got {self.intermediate_size}.'
            )
        if self.num_experts <= 0 or (self.num_experts % ep_size) != 0:
            raise ValueError(
                f'V4.1 SM90 FP4 MegaMoE requires num_experts ({self.num_experts}) divisible by ep_size ({ep_size}).'
            )
        if not (1 <= self.top_k <= 8):
            raise ValueError(f'V4.1 SM90 FP4 MegaMoE requires 1 <= top_k <= 8, got {self.top_k}.')
        if self.activation != 'swiglu':
            raise ValueError(f'V4.1 SM90 FP4 MegaMoE requires activation="swiglu", got {self.activation!r}.')


@functools.lru_cache(maxsize=1)
def is_v41_mega_moe_available() -> bool:
    """Return True if ``deep_gemm_mega`` exposes SM90 FP8xFP4 MegaMoE APIs."""
    try:
        if importlib.util.find_spec('deep_gemm_mega') is None:
            return False
        provider = importlib.import_module('deep_gemm_mega')
    except Exception:
        return False
    required = (
        'fp8_fp4_mega_moe',
        'get_symm_buffer_for_mega_moe',
        'transform_weights_for_mega_moe',
        'get_block_m_for_mega_moe',
    )
    return all(hasattr(provider, name) for name in required)


def _is_sm90_device(device: torch.device | str | int | None = None) -> bool:
    """Return whether the target CUDA device has SM90 Hopper compute
    capability."""
    if isinstance(device, torch.device) and device.type != 'cuda':
        return False
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.get_device_capability(device) == (9, 0)
    except Exception:
        return False


def _is_valid_ep_group(ep_group: Any, ep_size: int) -> bool:
    """Return whether the provided process group matches the requested EP
    size."""
    if ep_group is None:
        return False
    size_fn = getattr(ep_group, 'size', None)
    rank_fn = getattr(ep_group, 'rank', None)
    if not callable(size_fn) or not callable(rank_fn):
        return False
    try:
        return int(size_fn()) == ep_size
    except Exception:
        return False


def should_use_v41_mega_moe(
    backend: str | None = None,
    *,
    ep_size: int,
    ep_group: Any,
    dist_config: Any,
    hidden_dim: int,
    ffn_dim: int,
    num_experts: int,
    top_k: int,
    swiglu_limit: float = 10.0,
    enable_deterministic: bool,
    device: torch.device | str | int | None = None,
) -> bool:
    """Determine whether ``FusedMoEV4FP4`` should select SM90 FP4 MegaMoE."""
    del swiglu_limit
    if enable_deterministic:
        return False
    selected = (backend if backend is not None else os.environ.get('LMDEPLOY_V41_MOE_BACKEND', envs.v41_moe_backend))
    selected = str(selected).strip().lower()
    if selected == 'deepgemm_mega_moe':
        selected = 'mega_moe'
    if selected not in ('auto', 'mega_moe'):
        return False

    explicit = selected == 'mega_moe'
    dp = int(getattr(dist_config, 'dp', 1) or 1)
    attn_tp = int(getattr(dist_config, 'attn_tp', 1) or 1)
    moe_tp = int(getattr(dist_config, 'moe_tp', 1) or 1)
    world_size = int(getattr(dist_config, 'world_size', dp * attn_tp) or (dp * attn_tp))

    topo_ok = (
        ep_size > 1
        and moe_tp == 1
        and dp * attn_tp == ep_size
        and world_size == ep_size
        and _is_valid_ep_group(ep_group, ep_size)
    )
    shape_ok = (
        hidden_dim > 0
        and hidden_dim % 128 == 0
        and ffn_dim > 0
        and ffn_dim % 128 == 0
        and num_experts > 0
        and num_experts % ep_size == 0
        and 1 <= top_k <= 8
    )
    cuda_dev = device if (isinstance(device, torch.device) and device.type == 'cuda') else None
    sm90_ok = _is_sm90_device(cuda_dev)
    pkg_ok = is_v41_mega_moe_available()

    if explicit:
        if not pkg_ok:
            raise RuntimeError('LMDEPLOY_V41_MOE_BACKEND=mega_moe requires deep_gemm_mega >= 2.8.1.')
        if not sm90_ok:
            raise RuntimeError('LMDEPLOY_V41_MOE_BACKEND=mega_moe requires SM90 (Hopper) CUDA GPUs.')
        if not topo_ok:
            raise ValueError(
                f'LMDEPLOY_V41_MOE_BACKEND=mega_moe requires ep>1, moe_tp==1, dp*attn_tp==ep==world_size '
                f'with a valid EP ProcessGroup; got dp={dp}, attn_tp={attn_tp}, moe_tp={moe_tp}, '
                f'ep={ep_size}, world_size={world_size}.'
            )
        if not shape_ok:
            raise ValueError(
                f'LMDEPLOY_V41_MOE_BACKEND=mega_moe requires hidden%128==0, ffn%128==0, '
                f'num_experts%ep==0, 1<=top_k<=8; got H={hidden_dim}, I={ffn_dim}, E={num_experts}, K={top_k}.'
            )
        return True

    # In auto mode: enable MegaMoE on real SM90 DP+EP / TP+EP topologies when deep_gemm_mega is installed.
    return bool(topo_ok and shape_ok and sm90_ok and pkg_ok)


@triton.jit(do_not_specialize=['rows', 'hidden_row', 'sf_row', 'sf_col', 'ids_row', 'weights_row'])
def _stage_v41_fp4_mega_moe_kernel(
    hidden_ptr,
    ids_ptr,
    weights_ptr,
    x_ptr,
    x_sf_ptr,
    route_ids_ptr,
    route_weights_ptr,
    valid_tokens_ptr,
    rows,
    hidden_row,
    sf_row,
    sf_col,
    ids_row,
    weights_row,
    output_scale,
    H: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    CHUNK_G: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_VALID_COUNT: tl.constexpr,
    DUMMY: tl.constexpr,
):
    """Quantize BF16 hidden ``[rows, H]`` (any ``H % 128 == 0``, incl.

    5120) to FP8 + FP32 128-K scales.
    """
    row = tl.program_id(0).to(tl.int64)
    has_row = row < rows
    valid = has_row & (not DUMMY)
    if HAS_VALID_COUNT:
        valid = has_row & (row < tl.load(valid_tokens_ptr))

    offs_in_chunk = tl.arange(0, CHUNK_G * 128)
    offs_g = tl.arange(0, CHUNK_G)
    for g0 in tl.static_range(0, NUM_GROUPS, CHUNK_G):
        cols = g0 * 128 + offs_in_chunk
        vals = tl.load(hidden_ptr + row * hidden_row + cols, mask=valid, other=0.0).to(tl.float32)
        grouped = tl.reshape(vals, (CHUNK_G, 128))
        amax = tl.max(tl.abs(grouped), axis=1)
        raw_scale = amax / 448.0
        # Guard NaN/Inf so an invalid row never writes an Inf scale.
        bits = tl.cast(raw_scale, tl.uint32, bitcast=True)
        is_nonfinite = ((bits >> 23) & 0xFF) == 0xFF
        scales = tl.where(is_nonfinite, 1.0, tl.maximum(raw_scale, 1.0e-4 / 448.0))
        scaled = grouped / scales[:, None]
        quantized = tl.reshape(tl.clamp(scaled, -448.0, 448.0), (CHUNK_G * 128,))
        tl.store(x_ptr + row * H + cols, quantized.to(x_ptr.dtype.element_ty))
        tl.store(x_sf_ptr + row * sf_row + (g0 + offs_g) * sf_col, scales)

    slots = tl.arange(0, BLOCK_K)
    mask_k = slots < TOPK
    expert_ids = tl.load(ids_ptr + row * ids_row + slots, mask=valid & mask_k, other=-1).to(tl.int64)
    route_valid = valid & mask_k & (expert_ids >= 0)
    topk_w = tl.load(weights_ptr + row * weights_row + slots, mask=route_valid, other=0.0).to(tl.float32)
    tl.store(route_ids_ptr + row * TOPK + slots, expert_ids.to(route_ids_ptr.dtype.element_ty), mask=mask_k)
    tl.store(route_weights_ptr + row * TOPK + slots, topk_w * output_scale, mask=mask_k)


def pack_e8m0_sf_for_sm90_mega(sf_e8m0: torch.Tensor) -> torch.Tensor:
    """Pack canonical UE8M0 ``[E, MN, K//32]`` into MN-major TMA-aligned
    ``int32 [E, MN, K//128]``.

    Never calls ``transform_sf_into_required_layout(..., (1, 32))`` (which is
    SM100/SM120-only and throws on SM90).
    """
    e8m0_dtype = getattr(torch, 'float8_e8m0fnu', None)
    valid_dtypes = (torch.uint8,) if e8m0_dtype is None else (e8m0_dtype, torch.uint8)
    if sf_e8m0.dtype not in valid_dtypes:
        raise TypeError(f'Expected UE8M0 scale dtype in {valid_dtypes}, got {sf_e8m0.dtype}.')
    if sf_e8m0.ndim != 3 or (sf_e8m0.shape[-1] % 4) != 0:
        raise ValueError(f'Expected 3D UE8M0 scale [E, MN, K//32] with (K//32)%4==0, got {tuple(sf_e8m0.shape)}.')
    sf_i32 = sf_e8m0.contiguous().view(torch.uint8).view(torch.int32)
    return sf_i32.transpose(-1, -2).contiguous().transpose(-1, -2)


def view_as_sm90_mega_sf(scale_param: torch.Tensor) -> torch.Tensor:
    """Zero-copy view of canonical ``[E, MN, K//32]`` E8M0 storage holding
    transformed MN-major ``int32`` SF."""
    num_experts, mn, k_groups = scale_param.shape
    k_sf = k_groups // 4
    return scale_param.view(torch.uint8).view(torch.int32).view(num_experts, k_sf, mn).transpose(-1, -2)


def _store_transformed_sf_inplace(
    scale_param: torch.Tensor,
    sf_t: torch.Tensor,
    *,
    indices: list[int] | None = None,
) -> None:
    """Copy MN-major transformed ``int32`` SF into canonical ``float8_e8m0fnu``
    storage in-place."""
    num_experts, mn, k_groups = scale_param.shape
    k_sf = k_groups // 4
    # Transformed SF has shape [M_e, MN, k_sf] with MN-major stride; transpose(-1,-2) is contiguous [M_e, k_sf, MN].
    sf_k_major = sf_t.transpose(-1, -2).contiguous()
    dst_view = scale_param.data.view(torch.uint8).view(torch.int32).view(num_experts, k_sf, mn)
    if indices is None:
        dst_view.copy_(sf_k_major)
    else:
        for dst_pos, e_idx in enumerate(indices):
            dst_view[e_idx].copy_(sf_k_major[dst_pos])


class Sm90V41FP4MegaMoE:
    """Shared SM90 FP8xFP4 MegaMoE symmetric-workspace runner across layers of
    a model."""

    def __init__(
        self,
        capacity: int,
        group: Any,
        config: V41MegaMoEConfig,
        *,
        dp_size: int = 1,
        attn_tp: int = 1,
        adaptive_block_m: bool = False,
        max_decode_width: int = 1,
        adaptive_decode_block_m: bool | None = None,
        provider: Any | None = None,
    ):
        ep_size = group.size()
        config.validate(ep_size)
        if dp_size < 1:
            raise ValueError(f'V4.1 SM90 FP4 MegaMoE requires dp_size >= 1, got {dp_size}.')
        if attn_tp < 1:
            raise ValueError(f'V4.1 SM90 FP4 MegaMoE requires attn_tp >= 1, got {attn_tp}.')
        if provider is None:
            import deep_gemm_mega as provider

        self.provider = provider
        self.group = group
        self.ep_size = ep_size
        self.dp_size = dp_size
        self.attn_tp = attn_tp
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.swiglu_limit = float(config.swiglu_limit)
        self.output_scale = config.output_scale
        self.capacity = max(int(capacity), _DEFAULT_MIN_CAPACITY)
        self.adaptive_block_m = bool(adaptive_block_m)
        self.max_decode_width = max(1, int(max_decode_width))
        self.adaptive_decode_block_m = (
            _adaptive_decode_block_m_enabled()
            if adaptive_decode_block_m is None
            else adaptive_decode_block_m
        )
        self.prefill_runner: Sm90V41FP4MegaMoE | None = None
        self.workspace: Any = None
        self._defer_workspace_restore = False
        self._chunk_g = 8 if (self.hidden_size // 128) % 8 == 0 else (4 if (self.hidden_size // 128) % 4 == 0 else 1)

    def restore_workspaces(self) -> None:
        """Allocate missing symmetric buffers (decode-then-prefill order)
        before graph capture."""
        for runner in (self, self.prefill_runner):
            if runner is not None and runner.workspace is None:
                runner.workspace = runner.provider.get_symm_buffer_for_mega_moe(
                    runner.group,
                    num_experts=runner.num_experts,
                    num_max_tokens_per_rank=runner.capacity,
                    num_topk=runner.top_k,
                    hidden=runner.hidden_size,
                    intermediate_hidden=runner.intermediate_size,
                    num_shared_experts=0,
                    mma_type='fp8xfp4',
                    activation=runner.config.activation,
                )

    def release_workspaces(self) -> None:
        """Barrier across EP peers then destroy all symmetric workspaces (after
        graph reset)."""
        if self.workspace is None and (self.prefill_runner is None or self.prefill_runner.workspace is None):
            return
        if torch.distributed.is_initialized():
            torch.distributed.barrier(group=self.group)
        for runner in (self, self.prefill_runner):
            if runner is not None and runner.workspace is not None:
                runner.workspace.destroy()
                runner.workspace = None

    def transform_weights(
        self,
        l1_weight: torch.Tensor,
        l1_scale: torch.Tensor,
        l2_weight: torch.Tensor,
        l2_scale: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        """Transform canonical FP4 ``int8`` + UE8M0 scales via
        ``deep_gemm_mega`` (SM90)."""
        if l1_weight.dtype != torch.int8 or l2_weight.dtype != torch.int8:
            raise TypeError(
                f'SM90 FP4 MegaMoE requires int8 packed FP4 weights, got {l1_weight.dtype}/{l2_weight.dtype}.'
            )
        l1_sf = pack_e8m0_sf_for_sm90_mega(l1_scale)
        l2_sf = pack_e8m0_sf_for_sm90_mega(l2_scale)
        return self.provider.transform_weights_for_mega_moe(
            (l1_weight.contiguous(), l1_sf),
            (l2_weight.contiguous(), l2_sf),
            activation=self.config.activation,
            arch_major=9,
        )

    def _select_token_hint(
        self,
        local_rows: int,
        *,
        total_rows: int | None = None,
        max_rows_ep: int | None = None,
        ctx: Any = None,
    ) -> int:
        """Compute an EP-uniform ``num_tokens_for_block_m`` across all ranks.

        ``deep_gemm_mega.fp8_fp4_mega_moe`` requires every EP rank to pass the
        exact same ``num_tokens_for_block_m`` because it picks the
        symmetric-ring TMA ``BLOCK_M``.
        """
        del local_rows
        # Under DP > 1, local_rows, local query_len (speculative vs dummy), and
        # graph-vs-eager fallback (e.g. ragged AV) can differ across ranks.
        if self.dp_size > 1:
            dp_meta = getattr(ctx, 'dp_meta', None) if ctx is not None else None
            dp_counts = getattr(dp_meta, 'dp_token_counts', None) if dp_meta is not None else None
            cg_max_tokens = getattr(ctx, '_cudagraph_max_tokens', None)
            cg_max_batches = getattr(ctx, '_cudagraph_max_batches', None)
            # During global decode or any CUDA-graph binding/capture, always
            # use fixed self.capacity so full-graph ranks with varying
            # query_len and eager-fallback ranks select the same BLOCK_M
            # (matching lmdeploy/pytorch/backends/cuda/moe/mega_moe.py).
            if (
                (ctx is not None and ctx.global_is_decoding())
                or cg_max_tokens is not None
                or cg_max_batches is not None
                or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
            ):
                return self.capacity
            # On non-decode steps (global prefill / DP hybrid), CUDAGraphRunner
            # never enters full CUDA graph on any rank and MegaMoE is an eager
            # boundary under PCG, so all EP ranks see identical dp_token_counts.
            if (self.adaptive_block_m or self.adaptive_decode_block_m) and dp_counts:
                total_ep_rows = sum(n * self.attn_tp if n < self.attn_tp else n for n in dp_counts)
                return max(1, min(self.capacity, triton.cdiv(total_ep_rows, len(dp_counts) * self.attn_tp)))
            return self.capacity
        # Under TP == EP (dp == 1), all ranks run identical inputs and graph/eager paths.
        if ctx is not None and ctx.global_is_decoding() and not self.adaptive_decode_block_m:
            return self.capacity
        if max_rows_ep is not None and max_rows_ep > 0:
            return max(1, min(self.capacity, int(max_rows_ep)))
        if total_rows is not None and total_rows > 0:
            return max(1, min(self.capacity, triton.cdiv(total_rows, self.ep_size)))
        return self.capacity

    def _stage_inputs(
        self,
        hidden: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        valid_count: torch.Tensor | None = None,
        is_dummy: bool = False,
    ) -> None:
        """Stage token hidden states, routing weights, and expert IDs into
        workspace buffers."""
        ws = self.workspace
        assert ws is not None, 'Sm90V41FP4MegaMoE workspace is not initialized; call restore_workspaces().'
        rows = hidden.shape[0]
        x_buf = ws.x.view(torch.float8_e4m3fn)
        block_k = triton.next_power_of_2(self.top_k)
        _stage_v41_fp4_mega_moe_kernel[(max(1, rows),)](
            hidden,
            topk_ids,
            topk_weights,
            x_buf,
            ws.x_sf,
            ws.topk_idx,
            ws.topk_weights,
            valid_count,
            rows,
            hidden.stride(0),
            ws.x_sf.stride(0),
            ws.x_sf.stride(1),
            topk_ids.stride(0),
            topk_weights.stride(0),
            self.output_scale,
            H=self.hidden_size,
            NUM_GROUPS=self.hidden_size // 128,
            CHUNK_G=self._chunk_g,
            TOPK=self.top_k,
            BLOCK_K=block_k,
            HAS_VALID_COUNT=valid_count is not None,
            DUMMY=bool(is_dummy),
            num_warps=4,
        )

    def _run_chunk(
        self,
        hidden: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        l1_weights: tuple[torch.Tensor, torch.Tensor],
        l2_weights: tuple[torch.Tensor, torch.Tensor],
        *,
        token_hint: int,
        valid_count: torch.Tensor | None = None,
        is_dummy: bool = False,
    ) -> torch.Tensor:
        """Execute one chunk of fused SM90 FP4 MegaMoE dispatch, GEMM, and
        combine."""
        if self.workspace is None:
            self.restore_workspaces()
        rows = hidden.shape[0]
        if rows > self.workspace.num_max_tokens_per_rank:
            raise ValueError(
                f'Sm90V41FP4MegaMoE chunk rows={rows} exceeds workspace limit {self.workspace.num_max_tokens_per_rank}.'
            )
        result = hidden.new_empty((max(1, rows), self.hidden_size))
        self._stage_inputs(hidden, topk_weights, topk_ids, valid_count=valid_count, is_dummy=is_dummy)
        self.provider.fp8_fp4_mega_moe(
            result,
            l1_weights,
            l2_weights,
            self.workspace,
            recipe=(1, 1, 128),
            activation=self.config.activation,
            activation_clamp=self.swiglu_limit if self.swiglu_limit > 0 else None,
            num_tokens_for_block_m=token_hint,
        )
        return result if rows > 0 else result[:0]

    def forward(
        self,
        hidden: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        l1_weights: tuple[torch.Tensor, torch.Tensor],
        l2_weights: tuple[torch.Tensor, torch.Tensor],
        *,
        total_rows: int | None = None,
        max_rows_ep: int | None = None,
        num_tokens_for_block_m: int | None = None,
        apply_valid_count: bool = True,
    ) -> torch.Tensor:
        """Execute SM90 FP8xFP4 MegaMoE, chunking uniformly across EP if ``rows
        > capacity``."""
        manager = get_step_ctx_manager()
        ctx = manager.current_context() if manager is not None else None
        rows = hidden.shape[0]
        raw_valid_count = None if ctx is None else getattr(ctx, 'moe_valid_token_count', None)
        valid_count = raw_valid_count if apply_valid_count else None
        is_dummy = False if (ctx is None or raw_valid_count is not None) else bool(getattr(ctx, 'is_dummy', False))

        # Determine EP-uniform maximum row count to guarantee identical chunk loop iterations across ranks.
        runner = self
        dp_meta = getattr(ctx, 'dp_meta', None) if ctx is not None else None
        dp_counts = getattr(dp_meta, 'dp_token_counts', None) if dp_meta is not None else None
        if max_rows_ep is None:
            max_rows_ep = rows
            if self.dp_size > 1 and dp_counts:
                if self.attn_tp > 1:
                    dp_max = max(int(c) if int(c) < self.attn_tp else triton.cdiv(int(c), self.attn_tp)
                                 for c in dp_counts)
                else:
                    dp_max = max(int(c) for c in dp_counts)
                max_rows_ep = max(max_rows_ep, dp_max)
            elif total_rows is not None:
                max_rows_ep = max(rows, triton.cdiv(total_rows, self.ep_size))

        if self.prefill_runner is not None and max_rows_ep > self.capacity:
            runner = self.prefill_runner

        if runner.workspace is None:
            runner.restore_workspaces()
        ws_limit = runner.workspace.num_max_tokens_per_rank

        if max_rows_ep <= ws_limit:
            hint = (
                int(num_tokens_for_block_m)
                if num_tokens_for_block_m is not None
                else runner._select_token_hint(rows, total_rows=total_rows, max_rows_ep=max_rows_ep, ctx=ctx)
            )
            return runner._run_chunk(
                hidden,
                topk_weights,
                topk_ids,
                l1_weights,
                l2_weights,
                token_hint=hint,
                valid_count=valid_count,
                is_dummy=is_dummy,
            )

        # Uniform multi-chunk loop when prefill exceeds workspace capacity (zero extra SymmBuffer VRAM).
        out = hidden.new_empty((rows, self.hidden_size))
        num_chunks = triton.cdiv(max_rows_ep, ws_limit)
        for chunk_idx in range(num_chunks):
            start = chunk_idx * ws_limit
            end = min(rows, start + ws_limit)
            if start < rows:
                h_slice = hidden[start:end]
                w_slice = topk_weights[start:end]
                i_slice = topk_ids[start:end]
                chunk_dummy = is_dummy
            else:
                h_slice = hidden[:0]
                w_slice = topk_weights[:0]
                i_slice = topk_ids[:0]
                chunk_dummy = True
            if self.dp_size > 1 and dp_counts:
                if self.attn_tp > 1:
                    chunk_sum = 0
                    for c in dp_counts:
                        if c < self.attn_tp:
                            chunk_sum += max(0, min(ws_limit, c - start)) * self.attn_tp
                        else:
                            base, rem = divmod(c, self.attn_tp)
                            chunk_sum += rem * max(0, min(ws_limit, base + 1 - start))
                            chunk_sum += (self.attn_tp - rem) * max(0, min(ws_limit, base - start))
                    chunk_hint = max(1, min(ws_limit, triton.cdiv(chunk_sum, len(dp_counts) * self.attn_tp)))
                else:
                    chunk_sum = sum(max(0, min(ws_limit, c - start)) for c in dp_counts)
                    chunk_hint = max(1, min(ws_limit, triton.cdiv(chunk_sum, len(dp_counts))))
            else:
                chunk_hint = max(1, min(ws_limit, max_rows_ep - start))
            chunk_out = runner._run_chunk(
                h_slice,
                w_slice,
                i_slice,
                l1_weights,
                l2_weights,
                token_hint=chunk_hint,
                valid_count=(None if valid_count is None or chunk_dummy
                             else (valid_count - start).clamp(min=0, max=end - start)),
                is_dummy=chunk_dummy,
            )
            if start < rows:
                out[start:end].copy_(chunk_out)
        return out


def get_or_create_v41_mega_moe_runner(
    *,
    capacity: int,
    group: Any,
    config: V41MegaMoEConfig,
    dp_size: int = 1,
    attn_tp: int = 1,
    prefill_capacity: int | None = None,
    max_decode_width: int = 1,
    adaptive_decode_block_m: bool | None = None,
) -> Sm90V41FP4MegaMoE:
    """Share one ``Sm90V41FP4MegaMoE`` symmetric workspace across sequential
    layers."""
    if dp_size < 1:
        raise ValueError(f'V4.1 SM90 FP4 MegaMoE requires dp_size >= 1, got {dp_size}.')
    if attn_tp < 1:
        raise ValueError(f'V4.1 SM90 FP4 MegaMoE requires attn_tp >= 1, got {attn_tp}.')
    cap = min(max(int(capacity), _DEFAULT_MIN_CAPACITY), _MAX_WORKSPACE_TOKENS)
    decode_w = max(1, int(max_decode_width))
    adapt_dec = _adaptive_decode_block_m_enabled() if adaptive_decode_block_m is None else bool(adaptive_decode_block_m)
    key = (id(group), config.num_experts, config.top_k, config.hidden_size, config.intermediate_size, cap, decode_w,
           adapt_dec)
    ref = _SHARED_RUNNERS.get(key)
    runner = ref() if ref is not None else None
    if runner is not None:
        return runner
    runner = Sm90V41FP4MegaMoE(
        cap,
        group,
        config,
        dp_size=dp_size,
        attn_tp=attn_tp,
        max_decode_width=decode_w,
        adaptive_decode_block_m=adapt_dec,
    )
    if prefill_capacity is not None:
        pcap = min(int(prefill_capacity), _MAX_WORKSPACE_TOKENS)
        if pcap > runner.capacity:
            runner.prefill_runner = Sm90V41FP4MegaMoE(
                pcap,
                group,
                config,
                dp_size=dp_size,
                attn_tp=attn_tp,
                adaptive_block_m=True,
                max_decode_width=decode_w,
                adaptive_decode_block_m=adapt_dec,
            )
    _SHARED_RUNNERS[key] = weakref.ref(runner)
    return runner


class Sm90V41FP4MegaMoEImpl(FusedMoEV4FP4Impl):
    """``FusedMoEV4FP4Impl`` adapter backed by :class:`Sm90V41FP4MegaMoE`."""

    prefers_int32_topk_ids = True
    supports_partial_expert_repack = True
    requires_ep_all_reduce = False
    requires_dp_equal_rows = False
    requires_weight_repack = True

    def __init__(
        self,
        *,
        runner: Sm90V41FP4MegaMoE,
        num_local_experts: int,
        expert_offset: int,
        act_group_size: int = 128,
    ):
        self.runner = runner
        self.ep_size = runner.ep_size
        self.ep_group = runner.group
        self.num_experts = runner.num_experts
        self.num_local_experts = num_local_experts
        self.expert_offset = expert_offset
        self.hidden_dim = runner.hidden_size
        self.ffn_dim = runner.intermediate_size
        self.top_k = runner.top_k
        self.swiglu_limit = runner.swiglu_limit
        self.act_group_size = act_group_size

        self._gate_up_repacked = False
        self._down_repacked = False
        self._needs_repack = False
        self._warned_unrepacked = False

    @property
    def _repacked(self) -> bool:
        """Return whether both gate/up and down FP4 expert weights are
        repacked."""
        return self._gate_up_repacked and self._down_repacked

    def _is_unmaterialized_warmup(
        self,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        target_device: torch.device,
    ) -> bool:
        """Return whether weights are still unmaterialized during empty-init
        warmup."""
        if (
            (target_device.type == 'cuda' or gate_up_weight.is_cuda or down_weight.is_cuda)
            and torch.cuda.is_current_stream_capturing()
        ):
            return False
        manager = get_step_ctx_manager()
        step_ctx = manager.current_context() if manager is not None else None
        if step_ctx is not None and not getattr(step_ctx, 'is_dummy', False):
            return False
        return (
            not self._gate_up_repacked
            and not self._down_repacked
            and not self._needs_repack
            and target_device.type != 'meta'
            and gate_up_weight.device == target_device
            and down_weight.device == target_device
        )

    def set_act_group_size(self, act_group_size: int) -> None:
        """Configure the activation quantization group size for MegaMoE
        execution."""
        if act_group_size not in (32, 128):
            raise ValueError(f'Unsupported act_group_size={act_group_size}; expected 32 or 128.')
        self.act_group_size = act_group_size

    def mark_unrepacked(self, *, gate_up: bool = True, down: bool = True) -> None:
        """Mark gate/up or down expert weights as needing repacking before
        execution.

        Clearing ``_needs_repack`` is intentional for the ``abort_weight_update``
        poison contract (matching ``FusedMoEV4FP4.abort_weight_update``): untouched
        layers never call this method and preserve any pending CPU-staged repack,
        whereas dirty/aborted layers must drop deferred auto-repack so a subsequent
        ``.cuda()`` in ``_apply()`` cannot silently repack half-written CPU weights
        instead of requiring a full local-expert reload and ``update_weights()``.
        """
        if gate_up:
            self._gate_up_repacked = False
        if down:
            self._down_repacked = False
        if gate_up or down:
            self._needs_repack = False
            self._warned_unrepacked = False

    def ensure_buffers(self, device: torch.device) -> None:
        """Ensure MegaMoE CUDA workspace buffers are allocated on the target
        device."""
        if device.type == 'cuda' and not getattr(self.runner, '_defer_workspace_restore', False):
            self.runner.restore_workspaces()

    def offload_residuals(self, device: torch.device) -> None:
        """Offload any residual MegaMoE helper buffers during sleep
        transitions."""
        del device

    def release_weights(self, *, drop_residuals: bool = False) -> None:
        """Release repacked weight state and optionally drop residual
        buffers."""
        if drop_residuals:
            self._gate_up_repacked = False
            self._down_repacked = False
            self._needs_repack = False
            self._warned_unrepacked = False
            self.runner.release_workspaces()

    def release_workspaces(self) -> None:
        """Release MegaMoE symmetric and scratch CUDA workspaces."""
        self.runner.release_workspaces()

    def restore_workspaces(self) -> None:
        """Restore MegaMoE CUDA workspaces after wakeup."""
        self.runner.restore_workspaces()

    @torch.no_grad()
    def _transform_pair_inplace(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor,
        *,
        is_l1: bool,
        expert_indices: list[int] | None,
    ) -> None:
        """Transform full tensor or dirty expert slices in-place (zero extra
        permanent VRAM)."""
        device = weight.device
        if expert_indices is not None:
            idx = sorted(set(int(e) for e in expert_indices))
            if not idx:
                return
            w_src = weight.data[idx].contiguous()
            s_src = scale.data[idx].contiguous()
        else:
            idx = None
            w_src = weight.data.contiguous()
            s_src = scale.data.contiguous()

        e8m0_dtype = getattr(torch, 'float8_e8m0fnu', torch.uint8)
        if is_l1:
            # Tiny 1-expert canonical dummy partner for L2 (never written back).
            dummy_w = torch.zeros((1, self.hidden_dim, self.ffn_dim // 2), dtype=torch.int8, device=device)
            dummy_s = torch.full(
                (1, self.hidden_dim, self.ffn_dim // 32), 127, dtype=torch.uint8, device=device
            ).view(e8m0_dtype)
            (w_t, sf_t), _ = self.runner.transform_weights(w_src, s_src, dummy_w, dummy_s)
        else:
            dummy_w = torch.zeros((1, 2 * self.ffn_dim, self.hidden_dim // 2), dtype=torch.int8, device=device)
            dummy_s = torch.full(
                (1, 2 * self.ffn_dim, self.hidden_dim // 32), 127, dtype=torch.uint8, device=device
            ).view(e8m0_dtype)
            _, (w_t, sf_t) = self.runner.transform_weights(dummy_w, dummy_s, w_src, s_src)

        if idx is None:
            weight.data.copy_(w_t)
        else:
            for pos, e_idx in enumerate(idx):
                weight.data[e_idx].copy_(w_t[pos])
        _store_transformed_sf_inplace(scale, sf_t, indices=idx)

    @torch.no_grad()
    def update_weights(
        self,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        *,
        gate_up_dirty_experts: list[int] | None = None,
        down_dirty_experts: list[int] | None = None,
    ):
        """Repack updated MXFP4 expert weights into the SM90 MegaMoE layout."""
        device = gate_up_weight.device
        if device.type != 'cuda':
            if not self._repacked or gate_up_dirty_experts or down_dirty_experts:
                self._needs_repack = True
            return gate_up_weight, gate_up_scale, down_weight, down_scale

        # Initial full transform of both pairs in one call when neither is transformed yet.
        if not self._gate_up_repacked and not self._down_repacked:
            (l1_w, l1_sf), (l2_w, l2_sf) = self.runner.transform_weights(
                gate_up_weight.data, gate_up_scale.data, down_weight.data, down_scale.data
            )
            gate_up_weight.data.copy_(l1_w)
            _store_transformed_sf_inplace(gate_up_scale, l1_sf, indices=None)
            down_weight.data.copy_(l2_w)
            _store_transformed_sf_inplace(down_scale, l2_sf, indices=None)
            self._gate_up_repacked = True
            self._down_repacked = True
        else:
            if not self._gate_up_repacked:
                self._transform_pair_inplace(gate_up_weight, gate_up_scale, is_l1=True, expert_indices=None)
                self._gate_up_repacked = True
            elif gate_up_dirty_experts:
                self._transform_pair_inplace(
                    gate_up_weight, gate_up_scale, is_l1=True, expert_indices=gate_up_dirty_experts
                )

            if not self._down_repacked:
                self._transform_pair_inplace(down_weight, down_scale, is_l1=False, expert_indices=None)
                self._down_repacked = True
            elif down_dirty_experts:
                self._transform_pair_inplace(
                    down_weight, down_scale, is_l1=False, expert_indices=down_dirty_experts
                )

        self._needs_repack = False
        self._warned_unrepacked = False
        if not getattr(self.runner, '_defer_workspace_restore', False):
            self.runner.restore_workspaces()
        return gate_up_weight, gate_up_scale, down_weight, down_scale

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        expert_list: list[int] | None = None,
    ) -> torch.Tensor:
        """Execute fused SM90 FP4 MegaMoE forward over routed tokens."""
        del expert_list
        if not self._repacked:
            if not self._is_unmaterialized_warmup(gate_up_weight, down_weight, hidden_states.device):
                raise RuntimeError('Sm90V41FP4MegaMoEImpl requires update_weights() before forward().')
            if not self._warned_unrepacked:
                logger.warning(
                    'Sm90V41FP4MegaMoEImpl.forward() invoked before update_weights() '
                    '(unmaterialized empty_init/sleep(2) warmup); returning zeros until weights are finalized.'
                )
                self._warned_unrepacked = True
            return hidden_states.new_zeros((hidden_states.size(0), self.hidden_dim))

        l1_weights = (gate_up_weight, view_as_sm90_mega_sf(gate_up_scale))
        l2_weights = (down_weight, view_as_sm90_mega_sf(down_scale))

        # For attn_tp > 1 (e.g. TP8+EP8 or DP2+TP4+EP8): split replicated tokens across
        # attn_tp peers, run MegaMoE across EP, then all-gather back to full token sequence.
        if self.runner.attn_tp > 1:
            from lmdeploy.pytorch.backends.cuda.moe.ep_utils import gather_outputs_by_attn_tp, split_inputs_by_attn_tp

            total_rows = hidden_states.size(0)
            manager = get_step_ctx_manager()
            ctx = manager.current_context() if manager is not None else None
            needs_mask = bool(
                ctx is not None
                and (
                    getattr(ctx, 'moe_valid_token_count', None) is not None
                    or getattr(ctx, 'is_dummy', False)
                    or ctx.global_is_decoding()
                )
            )
            hidden_states, topk_weights, topk_ids, split_size = split_inputs_by_attn_tp(
                hidden_states, topk_weights, topk_ids, mask_padding=needs_mask
            )
            ep_rows_hint = max(split_size) if split_size is not None else total_rows
            out_local = self.runner.forward(
                hidden_states,
                topk_weights,
                topk_ids,
                l1_weights,
                l2_weights,
                total_rows=total_rows if self.runner.dp_size == 1 else None,
                max_rows_ep=ep_rows_hint if self.runner.dp_size == 1 else None,
                apply_valid_count=split_size is None,
            )
            return gather_outputs_by_attn_tp(out_local, split_size)

        return self.runner.forward(
            hidden_states,
            topk_weights,
            topk_ids,
            l1_weights,
            l2_weights,
        )


def build_v41_sm90_mega_moe_impl(
    *,
    ep_size: int,
    ep_group: Any,
    dist_config: Any,
    top_k: int,
    num_experts: int,
    hidden_dim: int,
    ffn_dim: int,
    expert_offset: int,
    swiglu_limit: float = 10.0,
    decode_capacity: int = _DEFAULT_DECODE_CAPACITY,
    prefill_capacity: int | None = None,
    max_decode_width: int = 1,
    act_group_size: int = 128,
) -> Sm90V41FP4MegaMoEImpl:
    """Construct an :class:`Sm90V41FP4MegaMoEImpl` sharing one workspace per EP
    group/shape."""
    cfg = V41MegaMoEConfig(
        hidden_size=hidden_dim,
        intermediate_size=ffn_dim,
        num_experts=num_experts,
        top_k=top_k,
        swiglu_limit=swiglu_limit,
        output_scale=1.0,
    )
    raw_dp = getattr(dist_config, 'dp', 1)
    dp_size = 1 if raw_dp is None else raw_dp
    raw_attn_tp = getattr(dist_config, 'attn_tp', 1)
    attn_tp = 1 if raw_attn_tp is None else raw_attn_tp
    if dp_size < 1:
        raise ValueError(f'V4.1 SM90 FP4 MegaMoE requires dp_size >= 1, got {dp_size}.')
    if attn_tp < 1:
        raise ValueError(f'V4.1 SM90 FP4 MegaMoE requires attn_tp >= 1, got {attn_tp}.')
    env_pcap = os.environ.get('LMDEPLOY_V41_MEGA_MOE_PREFILL_CAP')
    if env_pcap is not None and env_pcap.strip():
        try:
            parsed_pcap = int(env_pcap.strip())
            prefill_capacity = None if parsed_pcap <= 0 else parsed_pcap
        except ValueError:
            pass
    runner = get_or_create_v41_mega_moe_runner(
        capacity=decode_capacity,
        group=ep_group,
        config=cfg,
        dp_size=dp_size,
        attn_tp=attn_tp,
        prefill_capacity=prefill_capacity,
        max_decode_width=max_decode_width,
    )
    return Sm90V41FP4MegaMoEImpl(
        runner=runner,
        num_local_experts=num_experts // ep_size,
        expert_offset=expert_offset,
        act_group_size=act_group_size,
    )
