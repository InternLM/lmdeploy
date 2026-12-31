# Copyright (c) OpenMMLab. All rights reserved.
"""Shared utilities for DeepSeek-V4 model and backend implementations."""

from dataclasses import dataclass

import torch


@dataclass
class V4PrefillTokenMeta:
    """Per-token sequence mapping for one prefill step."""

    token_pos: torch.Tensor
    seq_id: torch.Tensor


def build_prefill_token_meta(q_seqlens: torch.Tensor,
                             cu_q_seqlens: torch.Tensor | None = None,
                             total_tokens: int | None = None):
    """Use an exact host total for sync-free mapping, or derive it from the
    packed row ends.

    Given q_seqlens [bsz], returns token_pos [total_q] where token_pos[i] is the position of token i within its
    sequence, plus seq_id [total_q]. ``total_tokens`` must be the exact packed
    query extent, known on the host (e.g. input_ids.numel()). Do not derive it
    from a device scalar: torch.arange would implicitly synchronize with CUDA.
    """
    if total_tokens is not None and not isinstance(total_tokens, int):
        raise TypeError('total_tokens must be a host int, not a tensor')
    if total_tokens is not None and total_tokens < 0:
        raise ValueError('total_tokens must be non-negative')
    if cu_q_seqlens is None:
        cu_q_seqlens = torch.cat([
            q_seqlens.new_zeros(1, device=q_seqlens.device),
            q_seqlens.cumsum(0),
        ])
    if total_tokens is None:
        total_tokens = int(cu_q_seqlens[-1])
    token_id = torch.arange(total_tokens, dtype=cu_q_seqlens.dtype,
                            device=q_seqlens.device)
    seq_id = torch.searchsorted(cu_q_seqlens[1:], token_id, right=True)
    token_pos = token_id - cu_q_seqlens[seq_id]
    return V4PrefillTokenMeta(
        token_pos=token_pos,
        seq_id=seq_id,
    )
