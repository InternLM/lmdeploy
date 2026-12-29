# Copyright (c) OpenMMLab. All rights reserved.
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from functools import cache, lru_cache, partial
from inspect import signature
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from lmdeploy.pytorch.backends.gated_delta_rule import GatedDeltaReplayState
from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata
from lmdeploy.pytorch.model_inputs import get_step_ctx_manager
from lmdeploy.utils import get_logger

from ..gated_delta_rule import (
    GatedDeltaMeta,
    GatedDeltaMetaImpl,
    GatedDeltaRuleImpl,
)
from .step_metadata import CudaStepMetaUpdater, register_piecewise_graph_impl, register_step_metadata_impl
from .utils import has_tilelang

logger = get_logger('lmdeploy')


def prepare_chunked_gated_delta_rule(cu_seqlens_q: torch.Tensor) -> None:
    """Populate FLA's chunk-index cache for the current sequence lengths."""
    try:
        from fla.ops.utils import prepare_chunk_indices
    except ImportError:
        logger.warning(
            'Failed to import fla.ops.utils.prepare_chunk_indices for gated delta rule. '
            'Please make sure the version of fla is installed, up to date and compatible with lmdeploy.'
        )
        return

    # prepare_chunk_indices forces a stream synchronization. Retaining CPU
    # cumulative lengths is a separate follow-up optimization.
    try:
        chunk_size = 64
        try:
            prepare_chunk_indices(cu_seqlens_q, chunk_size, cu_seqlens_cpu=None)
        except TypeError:
            prepare_chunk_indices(cu_seqlens_q, chunk_size)
    except Exception as exc:
        logger.exception(
            'Unexpected error while preparing chunk indices for gated delta rule. '
            'Please make sure the version of fla is up to date and compatible with lmdeploy.'
        )
        raise RuntimeError('Failed to prepare chunk indices for gated delta rule; see logs for details.') from exc


@dataclass(frozen=True)
class GatedDeltaStepMetaUpdater(CudaStepMetaUpdater):
    """Prepare step-local state owned by the selected CUDA gated-delta op."""

    indexed_state: bool = False
    output_key: ClassVar[str] = 'gated_delta'
    priority: ClassVar[int] = 20

    @property
    def key(self) -> Hashable:
        return type(self), self.indexed_state

    def update(self, step_context, sequence_metadata) -> None:
        if self.indexed_state:
            if not step_context.is_decoding and step_context.ssm_prefill_meta is None:
                raise ValueError('Compact prefill requires prebuilt host-length metadata.')
            return
        if not step_context.is_decoding:
            prepare_chunked_gated_delta_rule(sequence_metadata.cu_seqlens_q)


class CudaCompactGatedDeltaMeta(GatedDeltaMeta):
    """CUDA indexed metadata: no legacy ring offsets or payload-gather indices."""

    def __init__(
        self,
        num_tokens: int,
        is_decoding: bool,
        ssm_state_meta: SSMStateMetadata,
        ssm_prefill_meta: SSMPrefillMetadata | None,
    ) -> None:
        self.is_decoding = is_decoding
        self.ssm_state_meta = ssm_state_meta
        self.ssm_prefill_meta = ssm_prefill_meta
        self.is_init_token = None
        batch, width = ssm_state_meta.output_state_ids.shape
        if is_decoding:
            if num_tokens != batch * width or ssm_prefill_meta is not None:
                raise ValueError('Compact decode requires one destination per input token and no prefill plan.')
        else:
            if (width != 1 or ssm_prefill_meta is None or ssm_prefill_meta.cu_seqlens.numel() != batch + 1
                    or ssm_prefill_meta.seq_idx.numel() != num_tokens
                    or ssm_prefill_meta.cu_seqlens.device != ssm_state_meta.input_state_ids.device):
                raise ValueError('Compact prefill requires matching packed metadata and one final destination.')
            self.is_init_token = ssm_prefill_meta.is_init_token


class CudaReplayGatedDeltaMeta(GatedDeltaMeta):
    """Indexed shared checkpoints, with private request-slot Replay updates."""

    def __init__(self, num_tokens, conv_kernel_size, state_ids, attn_metadata, context):
        super().__init__(num_tokens, conv_kernel_size, state_ids, attn_metadata)
        self.ssm_state_meta = context.ssm_state_meta
        self.ssm_prefill_meta = context.ssm_prefill_meta
        self.history_lengths = attn_metadata.kv_seqlens - attn_metadata.q_seqlens
        if not self.ssm_state_meta.runtime_is_auxiliary:
            raise ValueError('Indexed Replay requires auxiliary runtime ownership.')
        if not self.is_decoding and self.ssm_prefill_meta is None:
            raise ValueError('Indexed Replay prefill requires host-built chunk/export metadata.')


class CudaGatedDeltaMetaImpl(GatedDeltaMetaImpl):
    """Build explicit gated-delta metadata, eagerly during piecewise
    prefill."""

    def __init__(self, indexed_state: bool = False) -> None:
        self.indexed_state = indexed_state
        self._piecewise_forward: Callable[..., GatedDeltaMeta] | None = None
        register_piecewise_graph_impl(self)

    def _build(
        self,
        num_tokens: int,
        conv_kernel_size: int,
        state_ids: torch.Tensor,
        attn_metadata: Any,
    ) -> GatedDeltaMeta:
        if not self.indexed_state:
            return GatedDeltaMeta(num_tokens, conv_kernel_size, state_ids, attn_metadata)
        context = get_step_ctx_manager().current_context()
        if context.packed_q_lengths is not None:
            from lmdeploy.pytorch.spec_decode.packed_verification import PackedState
            packed, state = PackedState.build(num_tokens, context.packed_q_lengths, attn_metadata,
                                              context.ssm_state_meta)
            meta = CudaCompactGatedDeltaMeta(state.output_state_ids.numel(), True, state, None)
            meta.packed_state = packed
            return meta
        if context.ssm_state_meta.runtime_is_auxiliary:
            return CudaReplayGatedDeltaMeta(num_tokens, conv_kernel_size, state_ids, attn_metadata, context)
        return CudaCompactGatedDeltaMeta(num_tokens, attn_metadata.is_decoding,
                                         context.ssm_state_meta, context.ssm_prefill_meta)

    def forward(
        self,
        num_tokens: int,
        conv_kernel_size: int,
        state_ids: torch.Tensor,
        attn_metadata: Any,
    ) -> GatedDeltaMeta:
        if self._piecewise_forward is None:
            return self._build(num_tokens, conv_kernel_size, state_ids, attn_metadata)
        return self._piecewise_forward(num_tokens, conv_kernel_size, state_ids, attn_metadata)

    def supports_piecewise_cuda_graph(self) -> bool:
        """Return whether metadata can be produced outside graph pieces."""
        return True

    def enable_piecewise_cuda_graph(self) -> None:
        """Install an eager producer whose result stays outside graph
        pieces."""
        if self._piecewise_forward is not None:
            return

        from lmdeploy.pytorch.backends.cuda.graph_runner.piecewise import (
            eager_boundary,
            get_piecewise_graph_execution,
        )

        @eager_boundary(eager_only_output=True)
        def build_eager(
            conv_kernel_size: int,
            state_ids: torch.Tensor,
            attn_metadata: Any,
        ) -> GatedDeltaMeta:
            execution = get_piecewise_graph_execution()
            assert execution is not None
            return self._build(execution.raw_tokens, conv_kernel_size, state_ids, attn_metadata)

        def piecewise_forward(
            num_tokens: int,
            conv_kernel_size: int,
            state_ids: torch.Tensor,
            attn_metadata: Any,
        ) -> GatedDeltaMeta:
            if get_piecewise_graph_execution() is None:
                return self._build(num_tokens, conv_kernel_size, state_ids, attn_metadata)
            return build_eager(conv_kernel_size, state_ids, attn_metadata)

        self._piecewise_forward = piecewise_forward


@lru_cache
def has_fla():
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401
        return True
    except Exception:
        return False


@cache
def _sm90(device: torch.device) -> bool:
    return (device.type == 'cuda' and torch.version.cuda is not None
            and torch.cuda.get_device_capability(device) == (9, 0))


@cache
def hopper_chunk_gdn():
    """Return FlashInfer's SM90 chunk gated-delta-rule entrypoint when
    available."""
    try:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule
    except (ImportError, OSError):
        return None
    if not callable(chunk_gated_delta_rule):
        return None
    required = {'initial_state', 'cu_seqlens', 'output_final_state', 'backend'}
    if required <= signature(chunk_gated_delta_rule).parameters.keys():
        return chunk_gated_delta_rule
    return None


@cache
def supports_periodic_checkpoints() -> bool:
    """Return whether FlashInfer's SM90 chunk scan supports periodic checkpoint
    exports."""
    scan = hopper_chunk_gdn()
    if not callable(scan):
        return False
    required = {'state_checkpoints', 'checkpoint_cu_starts', 'checkpoint_every_n_tokens'}
    return required <= signature(scan).parameters.keys()


@triton.jit
def _state_select_kernel(
    state_ptr,
    out_ptr,
    state_indices_ptr,
    spec_offsets_ptr,
    stride_s0,
    stride_s1,
    stride_o0,
    INNER_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_STATES: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
):
    """Fused state select: out[b] = state[state_indices[b],
    spec_offsets[b]]."""
    batch_id = tl.program_id(0).to(tl.int64)
    block_id = tl.program_id(1)

    state_idx = tl.load(state_indices_ptr + batch_id)
    spec_off = tl.load(spec_offsets_ptr + batch_id)

    offs = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < INNER_SIZE

    src_ptr = state_ptr + state_idx * stride_s0 + spec_off * stride_s1 + offs
    dst_ptr = out_ptr + batch_id * stride_o0 + offs

    valid = (state_idx >= 0) & (state_idx < NUM_STATES) & (spec_off >= 0) & (spec_off < NUM_SLOTS)
    data = tl.load(src_ptr, mask=mask & valid, other=0)
    tl.store(dst_ptr, data, mask=mask)


@triton.jit
def _state_scatter_kernel(
    state_ptr,
    src_ptr,
    state_indices_ptr,
    spec_offsets_ptr,
    stride_s0,
    stride_s1,
    stride_i0,
    INNER_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_STATES: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
):
    """Fused state scatter: state[si[b], so[b]] = src[b]."""
    batch_id = tl.program_id(0).to(tl.int64)
    block_id = tl.program_id(1)

    state_idx = tl.load(state_indices_ptr + batch_id)
    spec_off = tl.load(spec_offsets_ptr + batch_id)

    offs = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (offs < INNER_SIZE) & (state_idx >= 0) & (state_idx < NUM_STATES)
    mask = mask & (spec_off >= 0) & (spec_off < NUM_SLOTS)

    in_ptr = src_ptr + batch_id * stride_i0 + offs
    dst_ptr = state_ptr + state_idx * stride_s0 + spec_off * stride_s1 + offs

    data = tl.load(in_ptr, mask=mask)
    tl.store(dst_ptr, data, mask=mask)


def _state_select(state, state_indices, spec_offsets):
    """Fused state select: out = state[state_indices, spec_offsets].

    Requires inner dims [2:] to be contiguous. Invalid state/slot ids yield
    zeros, allowing callers to clear initial or padded requests in this load.
    """
    B = state_indices.shape[0]
    inner_shape = state.shape[2:]
    inner_size = 1
    for s in inner_shape:
        inner_size *= s

    out = state.new_empty((B, *inner_shape))

    BLOCK_SIZE = 1024
    num_blocks = triton.cdiv(inner_size, BLOCK_SIZE)
    grid = (B, num_blocks)

    _state_select_kernel[grid](
        state,
        out,
        state_indices,
        spec_offsets,
        state.stride(0),
        state.stride(1),
        out.stride(0),
        INNER_SIZE=inner_size,
        BLOCK_SIZE=BLOCK_SIZE,
        NUM_STATES=state.shape[0],
        NUM_SLOTS=state.shape[1],
    )
    return out


def _state_scatter(state, state_indices, spec_offsets, src):
    """Fused state scatter: state[state_indices, spec_offsets] =
    src.to(state.dtype).

    Requires inner dims [2:] to be contiguous. Invalid state/slot ids are
    ignored so padded requests cannot overwrite a live cache row.
    """
    if src.dtype != state.dtype:
        src = src.to(state.dtype)

    inner_size = 1
    for s in state.shape[2:]:
        inner_size *= s

    BLOCK_SIZE = 1024
    num_blocks = triton.cdiv(inner_size, BLOCK_SIZE)
    B = state_indices.shape[0]
    grid = (B, num_blocks)

    _state_scatter_kernel[grid](
        state,
        src,
        state_indices,
        spec_offsets,
        state.stride(0),
        state.stride(1),
        src.stride(0),
        INNER_SIZE=inner_size,
        BLOCK_SIZE=BLOCK_SIZE,
        NUM_STATES=state.shape[0],
        NUM_SLOTS=state.shape[1],
    )


class CudaGatedDeltaRuleImpl(GatedDeltaRuleImpl):

    hopper_chunk_gdn = staticmethod(hopper_chunk_gdn)
    supports_periodic_checkpoints = staticmethod(supports_periodic_checkpoints)

    def __init__(self, indexed_state: bool = False):
        self.indexed_state = indexed_state
        # intracard_cp implement would force sync cuda stream
        import os
        os.environ['FLA_INTRACARD_CP'] = '0'

        if not has_fla() or not has_tilelang():
            raise ImportError('fla and tilelang is required for CudaGatedDeltaRuleImpl')
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        from lmdeploy.pytorch.kernels.cuda.gated_delta_rule import fused_recurrent_gated_delta_rule
        self.chunk_func = chunk_gated_delta_rule
        self.recurrent_func = fused_recurrent_gated_delta_rule
        self._piecewise_forward: Callable[..., torch.Tensor] | None = None
        self._piecewise_forward_mixer: Callable[..., torch.Tensor] | None = None
        self._packed_qkvzba: torch.Tensor | None = None
        self._packed_qkvzba_key: tuple | None = None

        register_step_metadata_impl(self)

    def invalidate_packed_cache(self) -> None:
        """Drop the cached packed QKVZBA projection buffer."""
        self._packed_qkvzba = None
        self._packed_qkvzba_key = None

    def release_resources(self) -> None:
        """Release cached buffers owned by this CUDA gated-delta
        implementation."""
        self.invalidate_packed_cache()

    @staticmethod
    def _make_packed_key(qkv_w: torch.Tensor, z_w: torch.Tensor, ba_w: torch.Tensor) -> tuple:
        return (
            qkv_w.device,
            qkv_w.data_ptr(),
            z_w.data_ptr(),
            ba_w.data_ptr(),
            qkv_w.untyped_storage()._cdata,
            z_w.untyped_storage()._cdata,
            ba_w.untyped_storage()._cdata,
            None if qkv_w.is_inference() else qkv_w._version,
            None if z_w.is_inference() else z_w._version,
            None if ba_w.is_inference() else ba_w._version,
        )

    @torch.no_grad()
    def _refresh_packed_qkvzba(
        self,
        qkv_w: torch.Tensor,
        z_w: torch.Tensor,
        ba_w: torch.Tensor,
    ) -> torch.Tensor:
        """Populate or copy in-place into the internal packed ``[qkv, z, ba]``
        weight buffer."""
        qkv_rows = qkv_w.shape[0]
        z_rows = z_w.shape[0]
        total_rows = qkv_rows + z_rows + ba_w.shape[0]
        buf = self._packed_qkvzba
        if (buf is not None and buf.device == qkv_w.device
                and buf.dtype == qkv_w.dtype and buf.shape == (total_rows, qkv_w.shape[1])):
            buf[:qkv_rows].copy_(qkv_w)
            buf[qkv_rows:qkv_rows + z_rows].copy_(z_w)
            buf[qkv_rows + z_rows:].copy_(ba_w)
        else:
            buf = torch.cat((qkv_w, z_w, ba_w), dim=0).contiguous()
            self._packed_qkvzba = buf
        self._packed_qkvzba_key = self._make_packed_key(qkv_w, z_w, ba_w)
        return buf

    @torch.no_grad()
    def update_weights(
        self,
        in_proj_qkv_w: torch.Tensor | None,
        in_proj_z_w: torch.Tensor | None,
        in_proj_ba_w: torch.Tensor | None,
    ) -> None:
        """Pre-allocate or refresh the SM90 packed ``[qkv, z, ba]`` buffer
        after weight load."""
        weights = (in_proj_qkv_w, in_proj_z_w, in_proj_ba_w)
        if (any(w is None or not w.is_cuda or w.dtype != torch.bfloat16 or w.ndim != 2 or not w.is_contiguous()
                for w in weights)
                or not (in_proj_qkv_w.device == in_proj_z_w.device == in_proj_ba_w.device)
                or not (in_proj_qkv_w.shape[1] == in_proj_z_w.shape[1] == in_proj_ba_w.shape[1])
                or not _sm90(in_proj_qkv_w.device)):
            self.invalidate_packed_cache()
            return
        self._refresh_packed_qkvzba(in_proj_qkv_w, in_proj_z_w, in_proj_ba_w)

    def _get_packed_qkvzba(
        self,
        qkv_w: torch.Tensor,
        z_w: torch.Tensor,
        ba_w: torch.Tensor,
    ) -> torch.Tensor | None:
        """Return a non-aliasing packed ``[qkv, z, ba]`` weight buffer rebuilt
        on device/version change."""
        key = self._make_packed_key(qkv_w, z_w, ba_w)
        if self._packed_qkvzba is not None and self._packed_qkvzba_key == key:
            return self._packed_qkvzba
        if torch.cuda.is_current_stream_capturing():
            return None
        return self._refresh_packed_qkvzba(qkv_w, z_w, ba_w)

    def forward_compact(
        self,
        hidden_states: torch.Tensor,
        in_proj_qkv_w: torch.Tensor | None,
        in_proj_z_w: torch.Tensor | None,
        in_proj_ba_w: torch.Tensor | None,
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor | None,
        conv_activation: str,
        a_log: torch.Tensor,
        a_log_exp: torch.Tensor | None,
        dt_bias: torch.Tensor,
        conv_state: torch.Tensor | GatedDeltaReplayState,
        recurrent_state: torch.Tensor | GatedDeltaReplayState,
        gated_delta_meta: GatedDeltaMeta,
        *,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_kernel_size: int,
        is_chunk: bool = False,
        fallback_qkvzba_fn: Callable[
            [torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Run SM90 compact-state projection, conv1d, and recurrence returning
        ``(core_out, z)``, or ``None``."""
        if self._packed_qkvzba is not None and self._packed_qkvzba.device != hidden_states.device:
            self.invalidate_packed_cache()
        if (not _sm90(hidden_states.device) or hidden_states.dtype != torch.bfloat16 or torch.is_grad_enabled()
                or hidden_states.ndim != 3 or hidden_states.shape[0] != 1
                or (head_k_dim, head_v_dim, conv_kernel_size) != (128, 128, 4)):
            return None
        if self._piecewise_forward is not None:
            from lmdeploy.pytorch.backends.cuda.graph_runner.piecewise import get_piecewise_graph_execution

            if get_piecewise_graph_execution() is not None:
                return None

        from lmdeploy.pytorch.qwen4_prefill import qwen4_prefill_tokens

        tokens = hidden_states.shape[1]
        if not (0 < tokens <= 64 or tokens in qwen4_prefill_tokens()):
            return None
        if (not isinstance(gated_delta_meta, CudaCompactGatedDeltaMeta)
                or isinstance(conv_state, GatedDeltaReplayState)
                or isinstance(recurrent_state, GatedDeltaReplayState)):
            return None
        if (tokens > (64 if gated_delta_meta.is_decoding else 48)
                and (gated_delta_meta.is_decoding or tokens not in qwen4_prefill_tokens()
                     or (num_k_heads, num_v_heads) != (16, 32))):
            return None

        ids = gated_delta_meta.ssm_state_meta
        prefill = gated_delta_meta.ssm_prefill_meta
        if ids.runtime_is_auxiliary or ids.output_state_ids.shape[1] != 1:
            return None

        chunk_gdn = None
        if not gated_delta_meta.is_decoding:
            if is_chunk:
                if (prefill.has_active_checkpoints or tokens % 64
                        or prefill.cu_seqlens.numel() != 2 or conv_activation != 'silu'):
                    return None
            else:
                if prefill.use_indexed_gdn:
                    return None
                chunk_gdn = self.hopper_chunk_gdn()
                if chunk_gdn is None:
                    return None

        key_dim = num_k_heads * head_k_dim
        value_dim = num_v_heads * head_v_dim
        conv_dim = key_dim * 2 + value_dim
        hidden_size = hidden_states.shape[-1]
        taps = conv_weight[:, 0] if conv_weight.ndim == 3 else conv_weight
        if (conv_bias is not None or taps.dtype != torch.bfloat16 or not taps.is_contiguous()
                or taps.shape != (conv_dim, 4)
                or conv_state.dtype != torch.bfloat16 or conv_state.shape[1:] != (conv_dim, 3)
                or recurrent_state.dtype != torch.float32
                or recurrent_state.shape[1:] != (num_v_heads, 128, 128)
                or recurrent_state.stride()[1:] != (128 * 128, 128, 1)
                or conv_state.shape[0] != recurrent_state.shape[0]
                or not (taps.device == conv_state.device == recurrent_state.device == hidden_states.device)
                or ids.input_state_ids.device != hidden_states.device):
            return None

        from lmdeploy.pytorch.kernels.cuda import qwen4_gated_delta as gdn
        from lmdeploy.pytorch.kernels.cuda.qwen4_small_m_gemm import small_m_bf16_linear

        qkv_rows = conv_dim
        z_rows = value_dim
        ba_rows = num_v_heads * 2
        can_pack = (
            in_proj_qkv_w is not None and in_proj_z_w is not None and in_proj_ba_w is not None
            and in_proj_qkv_w.device == in_proj_z_w.device == in_proj_ba_w.device == hidden_states.device
            and in_proj_qkv_w.dtype == in_proj_z_w.dtype == in_proj_ba_w.dtype == torch.bfloat16
            and in_proj_qkv_w.shape == (qkv_rows, hidden_size)
            and in_proj_z_w.shape == (z_rows, hidden_size)
            and in_proj_ba_w.shape == (ba_rows, hidden_size)
            and in_proj_qkv_w.is_contiguous() and in_proj_z_w.is_contiguous() and in_proj_ba_w.is_contiguous()
        )
        packed = self._get_packed_qkvzba(in_proj_qkv_w, in_proj_z_w, in_proj_ba_w) if can_pack else None
        if packed is not None:
            if gated_delta_meta.is_decoding and tokens <= 32 and (num_k_heads, num_v_heads) == (16, 32):
                qkvzba = small_m_bf16_linear(hidden_states[0], packed)
                if qkvzba is None:
                    qkvzba = F.linear(hidden_states[0], packed)
                x, z_flat, b, a = qkvzba.split((qkv_rows, z_rows, num_v_heads, num_v_heads), dim=-1)
                z = z_flat.unsqueeze(0).unflatten(-1, (-1, head_v_dim))
            else:
                qkvz = F.linear(hidden_states[0], packed[:qkv_rows + z_rows])
                x, z_flat = qkvz.split((qkv_rows, z_rows), dim=-1)
                z = z_flat.unsqueeze(0).unflatten(-1, (-1, head_v_dim))
                b, a = F.linear(hidden_states[0], in_proj_ba_w).split((num_v_heads, num_v_heads), dim=-1)
        elif fallback_qkvzba_fn is not None:
            x, z, b, a = fallback_qkvzba_fn(hidden_states)
            if x.ndim == 3:
                x = x[0]
            if b.ndim == 3:
                b = b[0]
            if a.ndim == 3:
                a = a[0]
            if z.ndim == 2:
                z = z.unsqueeze(0).unflatten(-1, (-1, head_v_dim))
            elif z.ndim == 3:
                z = z.unflatten(-1, (-1, head_v_dim))
        else:
            return None

        source, dest = ids.input_state_ids, ids.output_state_ids[:, 0]
        if gated_delta_meta.is_decoding:
            filtered = gdn.decode_conv(x, taps, conv_state, source, dest)
            core = gdn.decode_recurrent(filtered, a, b, a_log, dt_bias, recurrent_state, source, dest,
                                        num_k_heads, num_v_heads)
        elif is_chunk:
            from lmdeploy.pytorch.kernels.cuda.causal_conv1d import _export_conv_history
            from lmdeploy.pytorch.kernels.cuda.indexed_chunk_gated_delta import (
                _wide_output_kernel,
                indexed_chunk_gated_delta_rule,
            )

            # The wide FLA output kernel addresses one Q/K head per value-head group.
            grouped_qk = (tokens >= 512 and tokens % 64 == 0 and _sm90(x.device)
                          and _wide_output_kernel() is not None)
            if a_log_exp is None:
                a_log_exp = -a_log.float().exp()
            prepared = gdn.indexed_prefill_inputs(x, taps, conv_state, source, a, b, a_log_exp, dt_bias,
                                                  grouped_qk=grouped_qk)
            export = _export_conv_history(conv_dim, 4, x.dtype, x.stride(0), conv_state.stride(), source.dtype, False)
            export(x.T, conv_state, source, dest, prefill.cu_seqlens, None, None)
            core = indexed_chunk_gated_delta_rule(
                *prepared, recurrent_state, source, dest, state_v_first=True, cu_seqlens=prefill.cu_seqlens,
                chunk_indices=prefill.chunk_indices, chunk_offsets=prefill.chunk_offsets, prefer_wide_output=True)
        else:
            from lmdeploy.pytorch.kernels.cuda.causal_conv1d import _export_conv_history

            cu_seqlens = prefill.cu_seqlens
            q, k, v = gdn.prefill_qkv(x, taps, conv_state, cu_seqlens, prefill.seq_idx, source,
                                      num_k_heads, num_v_heads)
            decay, beta = gdn.prefill_gates(a, b, a_log, dt_bias)
            units = recurrent_state.unsqueeze(1)
            offsets = torch.zeros_like(source)
            initial = _state_select(units, source, offsets)
            checkpoints = None
            checkpoint_kwargs = {}
            if prefill.needs_interior_checkpoint:
                if not prefill.checkpoint_interval:
                    raise ValueError('Native Qwen4 GDN checkpoints require a periodic export plan.')
                requests = prefill.checkpoint_requests
                checkpoints = recurrent_state.new_empty((requests.numel(), *recurrent_state.shape[1:]))
                checkpoint_kwargs = dict(state_checkpoints=checkpoints,
                                         checkpoint_cu_starts=prefill.checkpoint_cu_starts,
                                         checkpoint_every_n_tokens=prefill.checkpoint_interval)
            core, final = chunk_gdn(q, k, v, decay, beta, initial_state=initial, cu_seqlens=cu_seqlens.int(),
                                    output_final_state=True, backend='flashinfer', **checkpoint_kwargs)
            has_checkpoints = checkpoints is not None
            export = _export_conv_history(conv_dim, 4, x.dtype, x.stride(0), conv_state.stride(), source.dtype,
                                          has_checkpoints)
            export(x.T, conv_state, source, dest, cu_seqlens, prefill.checkpoint_ids if has_checkpoints else None,
                   prefill.checkpoint_offsets if has_checkpoints else None)
            valid = (source >= 0) & (source < recurrent_state.size(0)) & (dest > 0) & (cu_seqlens.diff() > 0)
            _state_scatter(units, dest, offsets.masked_fill(~valid, -1), final)
            if has_checkpoints:
                rows = requests.clamp_min(0)
                checkpoint_dest = prefill.checkpoint_ids[rows]
                checkpoint_source = source[rows]
                valid = ((requests >= 0) & (checkpoint_source >= 0) & (checkpoint_source < recurrent_state.size(0))
                         & (checkpoint_dest > 0) & (checkpoint_dest != checkpoint_source)
                         & (checkpoint_dest != dest[rows]))
                _state_scatter(units, checkpoint_dest.masked_fill(~valid, -1), torch.zeros_like(requests), checkpoints)

        if core.ndim == 3:
            core = core.unsqueeze(0)
        return core, z

    def get_step_metadata_provider(self):
        """Describe preparation required by this selected implementation."""
        return GatedDeltaStepMetaUpdater(indexed_state=self.indexed_state)

    def supports_piecewise_cuda_graph(self) -> bool:
        """Return whether this CUDA implementation can run in an eager
        island."""
        return True

    def enable_piecewise_cuda_graph(self) -> None:
        """Install the phase-dispatching gated-delta boundary used by PCG.

        Wraps ``forward`` (the decode/prefill dispatcher) so a replaying plan
        runs the phase-appropriate rule eagerly from live metadata. This keeps
        decode requests on the recurrent decode kernel for batch-invariant
        outputs while still letting DP hybrid decode ranks share the prefill
        plan. Mirrors the CUDA attention boundary.
        """
        if self._piecewise_forward is not None:
            return

        from lmdeploy.pytorch.backends.cuda.graph_runner.piecewise import (
            PaddedTensorOutputAdapter,
            eager_boundary,
            get_piecewise_graph_execution,
        )

        original_forward = self.forward
        original_forward_mixer = self.forward_mixer

        @eager_boundary(
            adapter_factory=partial(PaddedTensorOutputAdapter, token_axis=1),
            reuse_bridge_after_next_step=True,
        )
        def run_eager(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            b: torch.Tensor,
            a: torch.Tensor,
            dt_bias: torch.Tensor,
            a_log_exp: torch.Tensor,
            recurrent_state: torch.Tensor | GatedDeltaReplayState,
            gated_delta_meta: GatedDeltaMeta,
            kv_ratio: int,
            use_qk_l2norm_in_kernel: bool,
        ) -> torch.Tensor:
            execution = get_piecewise_graph_execution()
            assert execution is not None
            raw_tokens = execution.raw_tokens
            return original_forward(
                query[:, :raw_tokens],
                key[:, :raw_tokens],
                value[:, :raw_tokens],
                b[:, :raw_tokens],
                a[:, :raw_tokens],
                dt_bias,
                a_log_exp,
                recurrent_state,
                gated_delta_meta,
                kv_ratio,
                use_qk_l2norm_in_kernel,
            )

        @eager_boundary(
            adapter_factory=partial(PaddedTensorOutputAdapter, token_axis=1),
            reuse_bridge_after_next_step=True,
        )
        def run_eager_mixer(
            mixed_qkv: torch.Tensor,
            conv_fn: Callable[[torch.Tensor, torch.Tensor | GatedDeltaReplayState, GatedDeltaMeta], torch.Tensor],
            conv_weight: torch.Tensor,
            conv_bias: torch.Tensor | None,
            conv_activation: str,
            b: torch.Tensor,
            a: torch.Tensor,
            dt_bias: torch.Tensor,
            a_log_exp: torch.Tensor,
            conv_state: torch.Tensor | GatedDeltaReplayState,
            recurrent_state: torch.Tensor | GatedDeltaReplayState,
            gated_delta_meta: GatedDeltaMeta,
            key_dim: int,
            value_dim: int,
            head_k_dim: int,
            head_v_dim: int,
            kv_ratio: int,
            use_qk_l2norm_in_kernel: bool,
            allow_fused_prefill: bool = False,
        ) -> torch.Tensor:
            execution = get_piecewise_graph_execution()
            assert execution is not None
            raw_tokens = execution.raw_tokens
            return original_forward_mixer(
                mixed_qkv[:, :raw_tokens],
                conv_fn,
                conv_weight,
                conv_bias,
                conv_activation,
                b[:, :raw_tokens],
                a[:, :raw_tokens],
                dt_bias,
                a_log_exp,
                conv_state,
                recurrent_state,
                gated_delta_meta,
                key_dim,
                value_dim,
                head_k_dim,
                head_v_dim,
                kv_ratio,
                use_qk_l2norm_in_kernel,
                allow_fused_prefill,
            )

        def piecewise_forward(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            b: torch.Tensor,
            a: torch.Tensor,
            dt_bias: torch.Tensor,
            a_log_exp: torch.Tensor,
            recurrent_state: torch.Tensor | GatedDeltaReplayState,
            gated_delta_meta: GatedDeltaMeta,
            kv_ratio: int,
            use_qk_l2norm_in_kernel: bool,
        ) -> torch.Tensor:
            if get_piecewise_graph_execution() is None:
                return original_forward(
                    query,
                    key,
                    value,
                    b,
                    a,
                    dt_bias,
                    a_log_exp,
                    recurrent_state,
                    gated_delta_meta,
                    kv_ratio,
                    use_qk_l2norm_in_kernel,
                )
            return run_eager(
                query,
                key,
                value,
                b,
                a,
                dt_bias,
                a_log_exp,
                recurrent_state,
                gated_delta_meta,
                kv_ratio,
                use_qk_l2norm_in_kernel,
            )

        def piecewise_forward_mixer(
            mixed_qkv: torch.Tensor,
            conv_fn: Callable[[torch.Tensor, torch.Tensor | GatedDeltaReplayState, GatedDeltaMeta], torch.Tensor],
            conv_weight: torch.Tensor,
            conv_bias: torch.Tensor | None,
            conv_activation: str,
            b: torch.Tensor,
            a: torch.Tensor,
            dt_bias: torch.Tensor,
            a_log_exp: torch.Tensor,
            conv_state: torch.Tensor | GatedDeltaReplayState,
            recurrent_state: torch.Tensor | GatedDeltaReplayState,
            gated_delta_meta: GatedDeltaMeta,
            key_dim: int,
            value_dim: int,
            head_k_dim: int,
            head_v_dim: int,
            kv_ratio: int,
            use_qk_l2norm_in_kernel: bool,
            allow_fused_prefill: bool = False,
        ) -> torch.Tensor:
            if get_piecewise_graph_execution() is None:
                return original_forward_mixer(
                    mixed_qkv,
                    conv_fn,
                    conv_weight,
                    conv_bias,
                    conv_activation,
                    b,
                    a,
                    dt_bias,
                    a_log_exp,
                    conv_state,
                    recurrent_state,
                    gated_delta_meta,
                    key_dim,
                    value_dim,
                    head_k_dim,
                    head_v_dim,
                    kv_ratio,
                    use_qk_l2norm_in_kernel,
                    allow_fused_prefill,
                )
            return run_eager_mixer(
                mixed_qkv,
                conv_fn,
                conv_weight,
                conv_bias,
                conv_activation,
                b,
                a,
                dt_bias,
                a_log_exp,
                conv_state,
                recurrent_state,
                gated_delta_meta,
                key_dim,
                value_dim,
                head_k_dim,
                head_v_dim,
                kv_ratio,
                use_qk_l2norm_in_kernel,
                allow_fused_prefill,
            )

        self._piecewise_forward = piecewise_forward
        self._piecewise_forward_mixer = piecewise_forward_mixer
        self.forward = piecewise_forward
        self.forward_mixer = piecewise_forward_mixer

    def forward_mixer(
        self,
        mixed_qkv: torch.Tensor,
        conv_fn: Callable[[torch.Tensor, torch.Tensor | GatedDeltaReplayState, GatedDeltaMeta], torch.Tensor],
        conv_weight: torch.Tensor,
        conv_bias: torch.Tensor | None,
        conv_activation: str,
        b: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        a_log_exp: torch.Tensor,
        conv_state: torch.Tensor | GatedDeltaReplayState,
        recurrent_state: torch.Tensor | GatedDeltaReplayState,
        gated_delta_meta: GatedDeltaMeta,
        key_dim: int,
        value_dim: int,
        head_k_dim: int,
        head_v_dim: int,
        kv_ratio: int,
        use_qk_l2norm_in_kernel: bool,
        allow_fused_prefill: bool = False,
    ) -> torch.Tensor:
        """Run fused indexed GDN prefill when eligible, else fall back."""
        if allow_fused_prefill and self.indexed_state:
            from lmdeploy.pytorch.kernels.cuda.gdn_prefill_conv import (
                can_use_indexed_gdn_prefill,
                conv_prepare,
                indexed_gdn_prefill_tensors,
            )
            replay = isinstance(recurrent_state, GatedDeltaReplayState)
            history = conv_state
            if replay:
                history = None
                if (conv_state is recurrent_state and recurrent_state.shared_checkpoint is not None
                        and recurrent_state.shared_conv_state is not None
                        and recurrent_state.conv_state.size(-1) == 4 + gated_delta_meta.num_spec_tokens):
                    history = recurrent_state.conv_state[..., -3:]
            if can_use_indexed_gdn_prefill(
                mixed_qkv,
                conv_weight,
                conv_bias,
                conv_activation,
                b,
                a,
                history,
                gated_delta_meta,
                head_k_dim=head_k_dim,
                head_v_dim=head_v_dim,
                ratio=kv_ratio,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                replay=replay,
            ):
                if replay:
                    from lmdeploy.pytorch.kernels.cuda.replayssm_indexed import replay_conv_boundaries

                    from .causal_conv1d import update_prefill_conv_state
                    meta = gated_delta_meta
                    replay_conv_boundaries(mixed_qkv, recurrent_state, meta, 4)
                    initial = update_prefill_conv_state(mixed_qkv, recurrent_state.conv_state, meta)
                    rows = torch.arange(initial.size(0), device=initial.device)
                    prefill = meta.ssm_prefill_meta
                    q, k, v, beta, g = conv_prepare(
                        mixed_qkv, conv_weight, initial, prefill.seq_idx, prefill.cu_seqlens, rows,
                        b, a, dt_bias, a_log_exp, head_dim=head_k_dim, ratio=kv_ratio)
                    g.masked_fill_(meta.is_init_token[None, :, None], -1.e6)
                    return self._forward_replay_prefill(q, k, v, g, beta, recurrent_state, meta, True)
                return indexed_gdn_prefill_tensors(
                    mixed_qkv,
                    conv_weight,
                    b,
                    a,
                    dt_bias,
                    a_log_exp,
                    conv_state,
                    recurrent_state,
                    gated_delta_meta,
                    head_dim=head_k_dim,
                    ratio=kv_ratio,
                )
        return super().forward_mixer(
            mixed_qkv,
            conv_fn,
            conv_weight,
            conv_bias,
            conv_activation,
            b,
            a,
            dt_bias,
            a_log_exp,
            conv_state,
            recurrent_state,
            gated_delta_meta,
            key_dim,
            value_dim,
            head_k_dim,
            head_v_dim,
            kv_ratio,
            use_qk_l2norm_in_kernel,
            allow_fused_prefill,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        a_log_exp: torch.Tensor,
        recurrent_state: torch.Tensor,
        gated_delta_meta: GatedDeltaMeta,
        kv_ratio: int,
        use_qk_l2norm_in_kernel: bool,
    ) -> torch.Tensor:
        if isinstance(recurrent_state, GatedDeltaReplayState):
            return self._forward_replay(
                query, key, value, b, a, dt_bias, a_log_exp, recurrent_state,
                gated_delta_meta, kv_ratio, use_qk_l2norm_in_kernel)
        if not self.indexed_state:
            return super().forward(
                query, key, value, b, a, dt_bias, a_log_exp, recurrent_state,
                gated_delta_meta, kv_ratio, use_qk_l2norm_in_kernel)
        meta = gated_delta_meta
        ids = meta.ssm_state_meta
        # Indexed requests without history read the immutable zero-state unit.
        # Keep their real gate: a -1e6 reset loses the smaller decays when FLA
        # forms FP32 cumulative sums in the first chunk.
        query, key, g, beta, normalized = self.prepare_inputs(
            query, key, b, a, dt_bias, a_log_exp, kv_ratio,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, is_decoding=meta.is_decoding,
            init_token_mask=None)
        if meta.is_decoding:
            batch, width = ids.output_state_ids.shape
            q, k, v, g, beta = [x[0].unflatten(0, (batch, width)).contiguous()
                                for x in (query, key, value, g, beta)]
            output, _ = self.recurrent_func(
                q, k, v, g=g, beta=beta, initial_state=recurrent_state, output_final_state=True,
                state_indices=ids.input_state_ids, output_state_indices=ids.output_state_ids,

                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel and not normalized, transpose_state_layout=True)
            return output.flatten(0, 1).unsqueeze(0)
        from lmdeploy.pytorch.kernels.cuda.indexed_chunk_gated_delta import indexed_chunk_gated_delta_rule
        if use_qk_l2norm_in_kernel and not normalized:
            query = torch.nn.functional.normalize(query, p=2, dim=-1)
            key = torch.nn.functional.normalize(key, p=2, dim=-1)
        prefill = meta.ssm_prefill_meta
        return indexed_chunk_gated_delta_rule(
            query, key, value, g, beta, recurrent_state, ids.input_state_ids, ids.output_state_ids[:, 0],
            state_v_first=True, cu_seqlens=prefill.cu_seqlens, chunk_indices=prefill.chunk_indices,
            chunk_offsets=prefill.chunk_offsets, checkpoint_ids=prefill.checkpoint_ids,
            checkpoint_offsets=prefill.checkpoint_offsets)

    def prepare_inputs(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        a_log_exp: torch.Tensor,
        kv_ratio: int,
        use_qk_l2norm_in_kernel: bool = False,
        is_decoding: bool = False,
        init_token_mask: torch.Tensor | None = None,
        repeat_kv: bool = True,
    ):
        """Prepare q/k/g/beta for gated delta rule."""
        if use_qk_l2norm_in_kernel:
            from lmdeploy.pytorch.kernels.cuda.gated_delta_preprocess import gated_delta_preprocess
            init_token_mask = None if is_decoding else init_token_mask
            apply_qk_l2norm = not is_decoding
            q, k, beta, g = gated_delta_preprocess(
                q,
                k,
                b,
                a,
                dt_bias,
                a_log_exp,
                kv_ratio,
                init_token_mask=init_token_mask,
                apply_qk_l2norm=apply_qk_l2norm,
                repeat_kv=repeat_kv,
            )
            return q, k, g, beta, apply_qk_l2norm
        return super().prepare_inputs(
            q,
            k,
            b,
            a,
            dt_bias,
            a_log_exp,
            kv_ratio,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            is_decoding=is_decoding,
            init_token_mask=init_token_mask,
            repeat_kv=repeat_kv,
        )

    def _forward_replay_prefill(self, query, key, value, g, beta, replay_state, meta, qk_l2norm_done):
        if replay_state.shared_checkpoint is not None:
            from lmdeploy.pytorch.kernels.cuda.replayssm_indexed import restore_replay_checkpoint
            restore_replay_checkpoint(replay_state, meta)
        if meta.num_spec_tokens == 0:
            from lmdeploy.pytorch.kernels.cuda.gated_delta_replayssm import (
                fold_gdn_replayssm_standard_history,
            )
            fold_gdn_replayssm_standard_history(
                replay_state.checkpoint,
                replay_state.d_ring,
                replay_state.k_ring,
                replay_state.g_ring,
                replay_state.cursor.packed_cursor,
                meta.origin_state_ids,
            )
        else:
            from lmdeploy.pytorch.kernels.cuda.gated_delta_replayssm_spec import (
                fold_gdn_replayssm_mtp_history,
            )
            fold_gdn_replayssm_mtp_history(replay_state, meta.origin_state_ids)

        if replay_state.shared_checkpoint is not None:
            from lmdeploy.pytorch.kernels.cuda.indexed_chunk_gated_delta import indexed_chunk_gated_delta_rule
            prefill = meta.ssm_prefill_meta
            return indexed_chunk_gated_delta_rule(
                query, key, value, g, beta, replay_state.checkpoint,
                meta.origin_state_ids, meta.origin_state_ids, state_v_first=True,
                cu_seqlens=prefill.cu_seqlens, chunk_indices=prefill.chunk_indices,
                chunk_offsets=prefill.chunk_offsets, checkpoint_ids=prefill.checkpoint_ids,
                checkpoint_offsets=prefill.checkpoint_offsets, checkpoint_pool=replay_state.shared_checkpoint)
        core_attn_out, _ = self.chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=replay_state.checkpoint,
            state_indices=meta.state_ids,
            output_final_state=True,
            use_qk_l2norm_in_kernel=not qk_l2norm_done,
            cu_seqlens=meta.cu_seqlens,
            # ReplaySSM owns one checkpoint; tentative MTP state offsets
            # are represented by the transition rings instead.
            spec_state_offsets=None,
            transpose_state_layout=True,
        )
        return core_attn_out

    def _forward_replay(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        a_log_exp: torch.Tensor,
        recurrent_state: torch.Tensor | GatedDeltaReplayState,
        gated_delta_meta: GatedDeltaMeta,
        kv_ratio: int,
        use_qk_l2norm_in_kernel: bool,
    ) -> torch.Tensor:
        if not use_qk_l2norm_in_kernel:
            raise ValueError('ReplaySSM requires Q/K L2 normalization.')
        replay_state = recurrent_state
        meta = gated_delta_meta
        is_speculative = meta.num_spec_tokens > 0
        is_decoding = meta.is_decoding
        query, key, g, beta, qk_l2norm_done = self.prepare_inputs(
            query,
            key,
            b,
            a,
            dt_bias,
            a_log_exp,
            kv_ratio,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            is_decoding=is_decoding,
            init_token_mask=meta.is_init_token,
            # Prefill retains the value-head-expanded FLA layout. Replay
            # decode kernels consume compact key heads directly.
            repeat_kv=not is_decoding,
        )

        if not is_decoding:
            return self._forward_replay_prefill(query, key, value, g, beta, replay_state, meta, qk_l2norm_done)

        batch_size = meta.state_ids.size(0)
        query = query[0].unflatten(0, (batch_size, -1)).contiguous()
        key = key[0].unflatten(0, (batch_size, -1)).contiguous()
        value = value[0].unflatten(0, (batch_size, -1)).contiguous()
        g = g[0].unflatten(0, (batch_size, -1)).contiguous()
        beta = beta[0].unflatten(0, (batch_size, -1)).contiguous()

        if not is_speculative:
            from lmdeploy.pytorch.kernels.cuda.gated_delta_replayssm import (
                fused_recurrent_gdn_replayssm_decode,
            )
            core_attn_out, _ = fused_recurrent_gdn_replayssm_decode(
                query,
                key,
                value,
                g,
                beta,
                checkpoint=replay_state.checkpoint,
                d_ring=replay_state.d_ring,
                k_ring=replay_state.k_ring,
                g_ring=replay_state.g_ring,
                packed_cursor=replay_state.cursor.packed_cursor,
                state_indices=meta.origin_state_ids,
                force_flush=replay_state.force_flush,
            )
        else:
            from lmdeploy.pytorch.kernels.cuda.gated_delta_replayssm_spec import (
                fused_recurrent_gdn_replayssm_spec,
                make_gdn_replayssm_spec_workspace,
            )
            # Keep every graph bucket's addresses alive until model release.
            # A resize-and-replace buffer could leave an older graph pointing
            # at freed storage. Scratch is indexed by active batch row, not
            # persistent state slot; prefix-cache slots must not inflate it.
            if not hasattr(self, '_replayssm_workspaces'):
                self._replayssm_workspaces = {}
            capacity = 1 << (query.shape[0] - 1).bit_length()
            workspace_key = (query.device, capacity, replay_state.raw_v_ring.shape[1:],
                             replay_state.raw_k_ring.shape[1:], replay_state.raw_v_ring.dtype,
                             replay_state.raw_k_ring.dtype, replay_state.g_ring.dtype, replay_state.beta_ring.dtype)
            workspace = self._replayssm_workspaces.get(workspace_key)
            if workspace is None:
                workspace = make_gdn_replayssm_spec_workspace(replay_state, capacity)
                self._replayssm_workspaces[workspace_key] = workspace
            core_attn_out, _ = fused_recurrent_gdn_replayssm_spec(
                query,
                key,
                value,
                g,
                beta,
                state=replay_state,
                state_indices=meta.origin_state_ids,
                q_seqlens=meta.q_seqlens,
                workspace=workspace,
            )

        if not is_speculative and replay_state.shared_checkpoint is not None:
            from lmdeploy.pytorch.kernels.cuda.replayssm_indexed import export_replay_checkpoint
            export_replay_checkpoint(replay_state, meta)

        # out (batch, seqlen, ...) -> (1, batch * seqlen, ...)
        return core_attn_out.flatten(0, 1).unsqueeze(0)

    def chunk_gated_delta_rule(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        state_indices: torch.Tensor | None = None,
        scale: float | None = None,
        use_qk_l2norm_in_kernel: bool = False,
        cu_seqlens: torch.Tensor | None = None,
        output_final_state: bool = False,
        spec_state_offsets: torch.Tensor | None = None,
        transpose_state_layout: bool = False,
    ):

        assert initial_state is not None
        recurrent_state = initial_state

        if spec_state_offsets is not None:
            spec_read_offsets = spec_state_offsets[0]
            init_state = _state_select(recurrent_state, state_indices, spec_read_offsets)
        else:
            batch_state = recurrent_state.index_select(0, state_indices)
            init_state = batch_state

        if use_qk_l2norm_in_kernel:
            # l2norm in fla would recompile when seqlen changed.
            q = torch.nn.functional.normalize(q, p=2, dim=-1)
            k = torch.nn.functional.normalize(k, p=2, dim=-1)
        core_attn_out, last_state = self.chunk_func(
            q,
            k,
            v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=init_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=False,
            cu_seqlens=cu_seqlens,
            transpose_state_layout=transpose_state_layout,
        )
        if spec_state_offsets is not None:
            # write to next slots
            spec_write_offsets = spec_state_offsets[1]
            _state_scatter(recurrent_state, state_indices, spec_write_offsets, last_state)
        else:
            last_state = recurrent_state.index_copy_(0, state_indices, last_state.to(recurrent_state.dtype))
        if not output_final_state:
            last_state = None
        return core_attn_out, last_state

    def fused_recurrent_gated_delta_rule(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        state_indices: torch.Tensor | None = None,
        scale: float | None = None,
        use_qk_l2norm_in_kernel: bool = False,
        output_final_state: bool = False,
        cache_seqlens: torch.Tensor | None = None,
        transpose_state_layout: bool = False,
    ):
        return self.recurrent_func(
            q,
            k,
            v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            state_indices=state_indices,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            output_final_state=output_final_state,
            cache_seqlens=cache_seqlens,
            transpose_state_layout=transpose_state_layout,
        )
