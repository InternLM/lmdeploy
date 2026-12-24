import os
from functools import lru_cache
from typing import Any

import torch

from lmdeploy.pytorch.backends.kda import KdaImpl
from lmdeploy.pytorch.kernels.ascend.kda_state import (
    copy_state_rows, gather_state_rows, scatter_state_rows)


def _row_kernels_enabled() -> bool:
    return os.environ.get('LMD_KDA_STATE_ROWS', '1') == '1'


def _state_check() -> bool:
    return os.environ.get('LMD_STATE_CHECK', '0') == '1'


def _flat_state(recurrent_state: torch.Tensor):
    """2-D flat row view of a ring pool, or ``(None, 0)`` when unsupported.

    A layer is a strided view of the state cache, so its slot rows are not a
    linear run.  as_strided keeps the layer's storage offset and lays the rows
    out linearly, which is exactly the row namespace of the op's 2-D state
    table and of the row kernels above.
    """
    if recurrent_state.dim() != 5:
        return None, 0
    tail = recurrent_state.shape[2:]
    row = tail.numel()
    if recurrent_state.stride(1) == row and recurrent_state.stride(0) % row == 0:
        span = (recurrent_state.size(0) - 1) * (
            recurrent_state.stride(0) // row) + recurrent_state.size(1)
        flat = recurrent_state.as_strided(
            (span, *tail), (row, *recurrent_state.stride()[2:]))
        return flat, recurrent_state.stride(0) // row
    return None, 0


def _load_ops():
    """Load the public AscendC KDA provider used by vLLM-Ascend."""
    try:
        from fla_npu.ops.ascendc import chunk_kda_fwd, recurrent_kda
    except Exception as exc:
        raise RuntimeError(
            "Ascend KDA operators are unavailable; install "
            "flash-linear-attention-npu."
        ) from exc
    return chunk_kda_fwd, recurrent_kda


@lru_cache(maxsize=1)
def _report_ascendc_conv_launch(heads):
    from lmdeploy.utils import get_logger

    get_logger('lmdeploy').info('Mega-KDA 910C active: ascendc_conv, tile_v=128, heads=%d', heads)


class AscendKdaImpl(KdaImpl):
    """GLM-5.3 KDA using the vLLM-Ascend AscendC contracts."""

    def __init__(self):
        # KDA is registered by fla_npu.ops.ascendc, not _C_ascend. Keep the
        # handles for an early, actionable dependency error. The execution
        # wrappers below are shared with vLLM-Ascend so gate/beta/L2 semantics
        # cannot silently diverge again.
        self.chunk_kda_fwd, self.recurrent_kda = _load_ops()
        from .causal_conv1d import AscendCausalConv1dImpl
        self.conv = AscendCausalConv1dImpl()
        self._use_mega_kda_ascendc_conv = (
            os.getenv('LMD_MEGA_KDA', '0') == 'ascendc_conv'
            and os.getenv('LMD_MEGA_KDA_TILE', '128') == '128')

    @staticmethod
    def _heads(x: torch.Tensor, heads: int, dim: int) -> torch.Tensor:
        return x.unflatten(-1, (heads, dim)).contiguous()

    @staticmethod
    def _select_state(recurrent_state: torch.Tensor, state_ids: torch.Tensor,
                      metadata: Any) -> tuple[torch.Tensor, int | None, torch.Tensor | None]:
        state_ids = state_ids.to(torch.int64).clamp_min(0)
        if recurrent_state.dim() == 5:
            ring = recurrent_state.size(1)
            offsets = getattr(metadata, "spec_state_offsets", None)
            history = getattr(metadata, "cache_seqlens", None)
            if offsets is not None:
                read_slots = offsets[0].to(torch.int64).remainder(ring)
            elif history is not None:
                read_slots = history.to(torch.int64).remainder(ring)
            else:
                read_slots = torch.zeros_like(state_ids)
            if _row_kernels_enabled():
                flat, state_rows = _flat_state(recurrent_state)
                if flat is not None:
                    initial = torch.empty(
                        (state_ids.numel(), *recurrent_state.shape[2:]),
                        dtype=recurrent_state.dtype,
                        device=recurrent_state.device)
                    rows = state_ids * state_rows + read_slots
                    if gather_state_rows(flat, rows, initial):
                        if _state_check():
                            assert torch.equal(
                                initial,
                                recurrent_state[state_ids,
                                                read_slots].contiguous()
                            ), 'KDA state gather mismatch'
                        return initial, ring, read_slots
            initial = recurrent_state[state_ids, read_slots].contiguous()
            return initial, ring, read_slots
        return recurrent_state.index_select(0, state_ids).contiguous(), None, None

    @staticmethod
    def _write_state(recurrent_state: torch.Tensor, state_ids: torch.Tensor,
                     final_state: torch.Tensor, metadata: Any, ring: int | None,
                     read_slots: torch.Tensor | None, *, prefill: bool) -> None:
        state_ids = state_ids.to(torch.int64).clamp_min(0)
        final_state = final_state.to(recurrent_state.dtype)
        if ring is None:
            recurrent_state.index_copy_(0, state_ids, final_state)
            return
        offsets = getattr(metadata, "spec_state_offsets", None)
        history = getattr(metadata, "cache_seqlens", None)
        if offsets is not None:
            write_slots = offsets[1].to(torch.int64)
        elif history is not None:
            write_slots = history.to(torch.int64) + (0 if prefill else 1)
        else:
            write_slots = read_slots if read_slots is not None else torch.zeros_like(state_ids)
        w = write_slots.remainder(ring)
        if _row_kernels_enabled():
            flat, state_rows = _flat_state(recurrent_state)
            if flat is not None:
                if not final_state.is_contiguous():
                    final_state = final_state.contiguous()
                rows = state_ids * state_rows + w
                if scatter_state_rows(flat, final_state, rows):
                    if _state_check() and len(set(rows.tolist())) == len(rows):
                        assert torch.equal(flat[rows], final_state), (
                            'KDA state scatter mismatch')
                    return
        # setitem, not .copy_() on the advanced-index result: that result is a
        # copy, so the state was silently never stored.
        recurrent_state[state_ids, w] = final_state


    def _ascendc_conv_mtp(self, mixed_qkv, raw_gate, raw_beta, conv_weight, conv_bias,
                          a_log, dt_bias, conv_state, recurrent_state, metadata,
                          num_heads, head_dim, lower_bound):
        if (not metadata.is_multi_token_decoding or num_heads not in (8, 16, 32) or head_dim != 128
                or lower_bound != -5.0 or conv_bias is not None
                or not isinstance(recurrent_state, torch.Tensor)
                or recurrent_state.dtype != torch.float32
                or not isinstance(conv_state, torch.Tensor) or conv_state.ndim != 3
                or conv_state.dtype != torch.bfloat16
                or mixed_qkv.ndim != 3 or mixed_qkv.shape[0] != 1
                or mixed_qkv.dtype != torch.bfloat16
                or raw_gate.dtype != torch.bfloat16 or raw_beta.dtype != torch.bfloat16
                or a_log.dtype != torch.float32 or dt_bias.dtype != torch.float32
                or not all(t.is_contiguous() for t in (mixed_qkv, raw_gate, raw_beta,
                                                        a_log, dt_bias))):
            return None

        history = metadata.cache_seqlens
        live = metadata.kda_live_lengths
        cu = metadata.cu_seqlens
        ids = metadata.conv_state_indices
        if any(t is None or t.dtype != torch.int32 or not t.is_contiguous()
               for t in (history, live, cu, ids)):
            return None

        flat, row_stride = _flat_state(recurrent_state)
        requests = metadata.state_ids_i64.numel()
        tokens = mixed_qkv.size(1)
        channels = num_heads * head_dim
        if (flat is None or flat.shape[1:] != (num_heads, head_dim, head_dim)
                or flat.stride()[1:] != (head_dim * head_dim, head_dim, 1)
                or not requests or not tokens or tokens % requests
                or mixed_qkv.size(-1) != 3 * channels
                or raw_gate.numel() != tokens * channels or raw_beta.numel() != tokens * num_heads
                or a_log.numel() != num_heads or dt_bias.numel() != channels
                or cu.shape != (requests + 1,)
                or any(t.shape != (requests,) for t in (history, live, ids))):
            return None

        steps = tokens // requests
        ring = recurrent_state.size(1)
        conv_stride, token_stride, channel_stride = conv_state.stride()
        if (not 1 <= steps <= 4 or steps > ring or conv_state.size(1) < steps + 3
                or conv_state.size(2) != 3 * channels or channel_stride != 1
                or token_stride < 3 * channels or conv_stride < conv_state.size(1) * token_stride
                or token_stride % 16 or conv_stride % 16 or conv_stride > 2**31 - 1
                or conv_weight.dtype not in (torch.bfloat16, torch.float32)
                or conv_weight.size(-1) != 4 or conv_weight.numel() != 3 * channels * 4):
            return None

        spec = getattr(metadata, 'kda_spec_slots', None)
        if spec is None:
            rows = metadata.state_ids_i64 * row_stride
            reads = rows + history.remainder(ring)
            offsets = torch.arange(1, steps + 1, dtype=history.dtype, device=history.device)
            writes = rows[:, None] + (history[:, None] + offsets).remainder(ring)
            spec = writes, reads, rows + (history + 1).remainder(ring)
            metadata.kda_spec_slots = spec
        writes, reads, _ = spec
        if (writes.shape != (requests, steps) or reads.shape != (requests,)
                or writes.dtype != torch.int64 or reads.dtype != torch.int64
                or not writes.is_contiguous() or not reads.is_contiguous()):
            return None

        if num_heads == 16:
            try:
                from ascendc_recurrent import FUSED_CONV_HEADS
            except ImportError:
                return None
            if num_heads not in FUSED_CONV_HEADS:
                return None

        from ascendc_recurrent import recurrent_decode

        weights = self.conv._t_weight(self.conv._weight_2d(conv_weight))
        result = recurrent_decode(
            mixed_qkv, raw_gate.view(1, tokens, num_heads, head_dim),
            raw_beta.view(1, tokens, num_heads), a_log.view(num_heads), dt_bias.view(num_heads, head_dim),
            cu, reads, writes, flat, lower_bound, tile_v=128, live_lengths=live,
            conv=(weights, conv_state, ids, history))
        _report_ascendc_conv_launch(num_heads)
        return result

    def forward(self, mixed_qkv, raw_gate, raw_beta, conv_weight, conv_bias,
                a_log, dt_bias, conv_state, recurrent_state, metadata,
                num_heads, head_dim, lower_bound):
        if self._use_mega_kda_ascendc_conv:
            result = self._ascendc_conv_mtp(
                mixed_qkv, raw_gate, raw_beta, conv_weight, conv_bias,
                a_log, dt_bias, conv_state, recurrent_state, metadata,
                num_heads, head_dim, lower_bound)
            if result is not None:
                return result
        jobs = getattr(metadata, 'ascend_ic', None)
        raw_qkv = mixed_qkv if jobs else None
        mixed_qkv = self.conv.forward(
            mixed_qkv, conv_weight, conv_bias, conv_state, metadata, activation="silu")
        q, k, v = mixed_qkv.split(num_heads * head_dim, dim=-1)
        q = self._heads(q, num_heads, head_dim)
        k = self._heads(k, num_heads, head_dim)
        v = self._heads(v, num_heads, head_dim)
        gate = raw_gate.unflatten(-1, (num_heads, head_dim)).contiguous()
        beta = raw_beta.unflatten(-1, (num_heads,)).contiguous()
        cu = metadata.cu_seqlens
        # D6: AscendGatedDeltaMeta clamps at construction and
        # derives both int32/int64 once per step.
        state_ids = metadata.state_ids_i64
        if metadata.is_decoding and recurrent_state.dim() == 4:
            # D5a: non-MTP decode updates the slot-leading pool in place.
            # The aclnn descriptor carries the per-layer view's dim0 stride
            # and the kernel reads/writes exactly the indexed slots --
            # bitwise equal to the compact-bank round trip below (see
            # bench/parity/test_d5a_kda_confirm.py) while dropping its
            # per-layer gather + bank build + index_copy_ writeback
            # (34 x ~340us ScatterUpdate per decode step).
            output, _ = self.recurrent_kda(
                q.contiguous(), k.contiguous(), v.contiguous(), gate.contiguous(),
                beta.contiguous(), recurrent_state, cu_seqlens=cu,
                ssm_state_indices=metadata.conv_state_indices,
                A_log=a_log.reshape(-1).contiguous(),
                dt_bias=dt_bias.contiguous(),
                layout="BSND", scale=head_dim ** -0.5,
                output_final_state=False, inplace_final_state=True,
                state_v_first=True, use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                safe_gate=lower_bound is not None,
                lower_bound=lower_bound if lower_bound is not None else -5.0)
            return output
        if (recurrent_state.dim() == 5 and  # per-step ring pool
                (metadata.is_decoding or metadata.is_multi_token_decoding)):
            # Spec window. The op reads each row's entry from column 0 and
            # writes token t's state to column t, so a single launch covers the
            # whole window once the entry is staged one slot ahead (the slot
            # the first token overwrites) and every later write lands on the
            # ring slot the next step reads. Its state table addresses rows of
            # a [row, heads, v, k] tensor, so a pool whose rows cannot be laid
            # out that way keeps the per-step loop below.
            orig = q.shape
            ids = state_ids.to(torch.int64).clamp_min(0)
            reqs = ids.numel()
            steps = orig[1] // reqs
            ring = recurrent_state.size(1)
            flat, state_rows = _flat_state(recurrent_state)
            if flat is not None:
                # The slot vectors are step-wide, not per-layer.
                spec = getattr(metadata, 'kda_spec_slots', None)
                if spec is None:
                    history = metadata.cache_seqlens.to(torch.int64)
                    rows = ids * state_rows
                    spec = ((rows[:, None] + torch.stack(
                        [(history + t + 1).remainder(ring)
                         for t in range(steps)], dim=1)),
                        rows + history.remainder(ring),
                        rows + (history + 1).remainder(ring))
                    metadata.kda_spec_slots = spec
                table, src, dst = spec
                # One flat copy kernel; the torch pair (IndexSelect + the
                # setitem's IndexPutV2/IndexCheck) measured ~82us per layer
                # against ~50us for the same bytes through one launch.
                # setitem stays the fallback -- index_copy_ is slower still.
                if not copy_state_rows(flat, src, dst):
                    flat[dst] = flat.index_select(0, src)
                output, _ = self.recurrent_kda(
                    q.contiguous(), k.contiguous(), v.contiguous(),
                    gate.contiguous(), beta.contiguous(), flat,
                    cu_seqlens=cu, ssm_state_indices=table,
                    A_log=a_log.reshape(-1).contiguous(),
                    dt_bias=dt_bias.contiguous(),
                    layout="BSND", scale=head_dim ** -0.5,
                    output_final_state=False, inplace_final_state=True,
                    state_v_first=True, use_qk_l2norm_in_kernel=True,
                    use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                    safe_gate=lower_bound is not None,
                    lower_bound=lower_bound if lower_bound is not None else -5.0)
                return output
            # Tokens are request-blocked (metadata.cu_seqlens = [0, steps,
            # 2*steps, ...]) while each call yields [1, 1, reqs, ...] per step
            # and reuses the state buffer it leaves behind, so only the first
            # step gathers from the pool and the outputs are interleaved with
            # stack, not concatenated.
            window = torch.arange(
                1, reqs + 1, device=q.device, dtype=torch.int32)
            step_cu = torch.arange(
                reqs + 1, device=q.device, dtype=torch.int32)
            history = metadata.cache_seqlens.to(torch.int64)
            outs, padded = [], None
            for step in range(steps):
                if padded is None:
                    initial = recurrent_state[ids, (history + step).remainder(ring)].contiguous()
                    padded = torch.cat([torch.zeros_like(initial[:1]), initial], dim=0)
                out, _ = self.recurrent_kda(
                    q[:, step::steps].contiguous(),
                    k[:, step::steps].contiguous(),
                    v[:, step::steps].contiguous(),
                    gate[:, step::steps].contiguous(),
                    beta[:, step::steps].contiguous(),
                    padded, cu_seqlens=step_cu, ssm_state_indices=window,
                    A_log=a_log.reshape(-1).contiguous(),
                    dt_bias=dt_bias.contiguous(),
                    layout="BSND", scale=head_dim ** -0.5,
                    output_final_state=False, inplace_final_state=True,
                    state_v_first=True, use_qk_l2norm_in_kernel=True,
                    use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                    safe_gate=lower_bound is not None,
                    lower_bound=lower_bound if lower_bound is not None else -5.0)
                outs.append(out)
                write = (history + step + 1).remainder(ring)
                recurrent_state[ids, write] = padded[1:].to(
                    recurrent_state.dtype)
            return torch.stack(outs, dim=2).reshape(orig)

        initial, ring, read_slots = self._select_state(recurrent_state, state_ids, metadata)

        if getattr(metadata, "has_initial_state", None) is not None:
            initial = initial.clone()
            initial[~metadata.has_initial_state.to(torch.bool)] = 0

        # vLLM-Ascend passes host cu-seqlens to the AscendC chunk wrapper.
        # chunk_indices is optional in the public fla_npu API; omitting it
        # selects the same internal 64-token chunk construction.
        cu_host = cu.to(device="cpu", dtype=torch.int32).tolist()

        def run_chunk(tensors, carry, lengths):
            out, last, *_ = self.chunk_kda_fwd(
                *tensors, head_dim ** -0.5,
                chunk_size=64, layout="BSND", initial_state=carry.float().contiguous(),
                output_final_state=True, cu_seqlens=lengths, chunk_indices=None,
                safe_gate=lower_bound is not None,
                lower_bound=lower_bound if lower_bound is not None else -5.0,
                use_gate_in_kernel=True, A_log=a_log.reshape(-1).contiguous(),
                dt_bias=dt_bias.contiguous(), state_v_first=True,
                use_qk_l2norm_in_kernel=True)
            return out, last

        tensors = (q.contiguous(), k.contiguous(), v.contiguous(), gate.contiguous(),
                   beta.float().sigmoid().contiguous())
        if jobs:
            from .kda_checkpoint import checkpoint_prefill
            output, final_state = checkpoint_prefill(
                run_chunk, tensors, initial, cu_host, jobs, raw_qkv, conv_state, recurrent_state)
        else:
            output, final_state = run_chunk(tensors, initial, cu_host)
        self._write_state(recurrent_state, state_ids, final_state, metadata,
                          ring, read_slots, prefill=True)
        return output
