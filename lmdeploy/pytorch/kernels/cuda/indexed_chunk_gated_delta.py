# Copyright (c) OpenMMLab. All rights reserved.
# ruff: noqa: E402
# Snapshot the opt-in precision flag before importing FLA bindings.
"""Inference-only indexed GDN/KDA prefill using FLA 0.5.2 chunk math.

Only the common state propagation is LMDeploy-owned. Gate scans, WY transforms and output contractions remain the
installed FLA implementations. Neither entry point gathers initial states nor stages/scatters dense final states. The
caller owns destination validation and supplies prebuilt packed chunk metadata.
"""
import os

import torch

from lmdeploy.pytorch.prefix_cache_state import phase_segments

from .kda_gate_prefix import FIXED_PREFIX
from .replay_checkpoint import copy_final_checkpoint, replay_output_ids

_ALIGN_INTRA_TF32X3 = os.getenv('GLM53_ALIGN_KDA_INTRA_TF32X3', '0').lower() in {'1', 'true', 'yes', 'on'}
from fla.modules.l2norm import l2norm_fwd
from fla.ops.common.chunk_o import chunk_fwd_o
from fla.ops.common.gate import fused_beta_sigmoid
from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from fla.ops.gla.chunk import chunk_gla_fwd_o_gk
from fla.ops.kda.chunk_intra import chunk_kda_fwd_intra
from fla.ops.kda.gate import kda_gate_chunk_cumsum
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2

from .indexed_chunk_state import indexed_chunk_state_fwd


@torch.inference_mode()
def indexed_chunk_gated_delta_rule(q, k, v, g, beta, pool, input_ids, final_ids, *, scale=None,
                                  state_v_first=False, cu_seqlens=None, chunk_indices=None, chunk_offsets=None,
                                  checkpoint_ids=None, checkpoint_offsets=None, checkpoint_pool=None):
    """GDN with preprocessed q/k, log decay g and sigmoid beta (Qwen path)."""
    if cu_seqlens is not None and (chunk_indices is None or chunk_offsets is None):
        raise ValueError('Indexed varlen prefill requires prebuilt chunk metadata.')
    # Match FLA's public input_guard for projection views. This is activation
    # layout normalization, never a gather/clone of the persistent state pool.
    q, k, v, g, beta = (x.contiguous() for x in (q, k, v, g, beta))
    scale = q.shape[-1]**-0.5 if scale is None else scale
    common = dict(cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, chunk_size=64)
    g = chunk_local_cumsum(g, scale=RCP_LN2, **common)
    w, u, _ = chunk_gated_delta_rule_fwd_intra(k=k, v=v, g=g, beta=beta, **common)
    h, v_new = indexed_chunk_state_fwd(
        k, w, u, pool, input_ids, final_ids, g=g, state_v_first=state_v_first,
        cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, chunk_offsets=chunk_offsets,
        checkpoint_ids=checkpoint_ids, checkpoint_offsets=checkpoint_offsets, checkpoint_pool=checkpoint_pool)
    return chunk_fwd_o(q=q, k=k, v=v_new, h=h, g=g, scale=scale,
                       state_v_first=state_v_first, **common).to(q.dtype)


@torch.inference_mode()
def indexed_chunk_kda(q, k, v, g, beta, pool, input_ids, final_ids, *, A_log=None, dt_bias=None, scale=None,
                      use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False,
                      safe_gate=False, lower_bound=None, state_v_first=True,
                      cu_seqlens=None, chunk_indices=None, chunk_offsets=None,
                      checkpoint_ids=None, checkpoint_offsets=None, checkpoint_pool=None):
    """KDA including GLM's normalized q/k, raw gate/beta and safe-gate path."""
    if cu_seqlens is not None and (chunk_indices is None or chunk_offsets is None):
        raise ValueError('Indexed varlen prefill requires prebuilt chunk metadata.')
    # Match FLA's public input_guard for projection views. This is activation
    # layout normalization, never a gather/clone of the persistent state pool.
    q, k, v, g, beta = (x.contiguous() for x in (q, k, v, g, beta))
    scale = q.shape[-1]**-0.5 if scale is None else scale
    common = dict(cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, chunk_size=64)
    if use_qk_l2norm_in_kernel:
        q, _ = l2norm_fwd(q)
        k, _ = l2norm_fwd(k)
    if use_beta_sigmoid_in_kernel:
        beta = fused_beta_sigmoid(beta, scale=1.0)
    if use_gate_in_kernel:
        gate_prefix = kda_gate_chunk_cumsum
        if FIXED_PREFIX:
            from .kda_gate_prefix import fixed_kda_gate_chunk_cumsum
            gate_prefix = fixed_kda_gate_chunk_cumsum
        g = gate_prefix(g=g, A_log=A_log, dt_bias=dt_bias, scale=RCP_LN2,
                        lower_bound=lower_bound, **common)
    else:
        g = chunk_local_cumsum(g, scale=RCP_LN2, **common)
    intra = chunk_kda_fwd_intra
    if _ALIGN_INTRA_TF32X3:
        from .fla_dot_precision import fp32_dot_function
        intra = fp32_dot_function(intra, 'tf32x3')
    w, u, _, kg, aqk, _ = intra(q=q, k=k, v=v, gk=g, beta=beta, scale=scale,
                              safe_gate=safe_gate, disable_recompute=False, **common)
    h, v_new = indexed_chunk_state_fwd(
        kg, w, u, pool, input_ids, final_ids, gk=g, state_v_first=state_v_first,
        cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, chunk_offsets=chunk_offsets,
        checkpoint_ids=checkpoint_ids, checkpoint_offsets=checkpoint_offsets, checkpoint_pool=checkpoint_pool)
    return chunk_gla_fwd_o_gk(q=q, v=v_new, g=g, A=aqk, h=h, scale=scale,
                             state_v_first=state_v_first, **common).to(q.dtype)


@torch.inference_mode()
def indexed_kda_recompute(q, k, v, g, beta, pool, input_ids, final_ids, *,
                          query_lengths, prefix_lengths, A_log, dt_bias, lower_bound,
                          checkpoint_ids=None, checkpoint_offsets=None):
    """Rebuild generated history with its original recurrent arithmetic.

    Rare recompute-only path. Host lengths come from the input planner, never device readback. Prefix-cache checkpoints
    keep their reserved owner; only the final recurrent candidate may reuse the row's private destination.
    """
    from .gated_delta_rule import fused_recurrent_gated_delta_rule

    if len(query_lengths) != len(prefix_lengths) or len(query_lengths) != input_ids.numel():
        raise ValueError('KDA recompute lengths must describe every packed row.')
    if sum(query_lengths) != q.shape[1]:
        raise ValueError('KDA recompute lengths do not cover the packed input.')
    if (checkpoint_ids is None) != (checkpoint_offsets is None):
        raise ValueError('Checkpoint IDs and offsets must be supplied together.')
    pieces = []
    start = 0
    segments = ((row, offset, size, prefix)
                for row, (length, phase) in enumerate(zip(query_lengths, prefix_lengths, strict=True))
                for offset, size, prefix in phase_segments(length, phase))
    for row, row_offset, length, prefix in segments:
        if not 0 <= prefix <= length or length <= 0:
            raise ValueError('KDA recompute requires positive rows and an in-range prompt boundary.')
        end = start + length
        source, destination = input_ids[row:row + 1], final_ids[row:row + 1]
        checkpoint = None if checkpoint_ids is None else checkpoint_ids[row:row + 1]
        offset = None if checkpoint_offsets is None else checkpoint_offsets[row:row + 1]
        if row_offset:
            source = destination
            if offset is not None:
                offset = offset - row_offset
        if prefix:
            # Prefix math is identical to ordinary single-row indexed prefill.
            prefix_checkpoint = None if checkpoint is None else torch.where(
                (offset > 0) & (offset <= prefix), checkpoint, -1)
            prefix_output = indexed_chunk_kda(
                *(x[:, start:start + prefix].contiguous() for x in (q, k, v, g, beta)),
                pool, source, destination, A_log=A_log, dt_bias=dt_bias,
                use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=lower_bound,
                state_v_first=True, checkpoint_ids=prefix_checkpoint, checkpoint_offsets=offset)
            pieces.append(prefix_output)
            source = destination
        # The verification kernel stages gate inputs in shared memory. Keep
        # replay tiles bounded instead of allocating O(full history) per CTA.
        stream_replay = (prefix == 0 and length > 64 and pool.dtype == torch.float32
                         and q.dtype == torch.bfloat16 and q.shape[-1] == v.shape[-1] == 128)
        replay_tile = length if stream_replay else 64
        for replay_start in range(prefix, length, replay_tile):
            replay_end = min(replay_start + replay_tile, length)
            generated = replay_end - replay_start
            if checkpoint is None:
                outputs = torch.full((1, generated), -1, dtype=torch.int64, device=q.device)
                outputs[:, -1] = destination
            else:
                outputs = replay_output_ids(checkpoint, offset, destination, replay_start, generated)
            recurrent_output, _ = fused_recurrent_gated_delta_rule(
                *(x[:, start + replay_start:start + replay_end].contiguous() for x in (q, k, v, g, beta)),
                initial_state=pool, output_final_state=True, state_indices=source,
                output_state_indices=outputs, a_log=A_log, dt_bias=dt_bias,
                lower_bound=lower_bound, use_qk_l2norm_in_kernel=True, transpose_state_layout=True,
                stream_kda_replay=stream_replay)
            pieces.append(recurrent_output)
            if checkpoint is not None:
                copy_final_checkpoint(pool, checkpoint, offset, destination, replay_end)
            source = destination
        start = end
    return torch.cat(pieces, dim=1)
