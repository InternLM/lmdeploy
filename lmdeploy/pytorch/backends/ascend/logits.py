# Copyright (c) 2024, DeepLink. All rights reserved.
import torch

from lmdeploy.pytorch import envs


def _process_bad_words_(
    scores: torch.Tensor,
    bad_words: torch.LongTensor,
    mask: torch.BoolTensor,
    filter_value: float = -float('inf'),
):
    """Process bad words."""
    indices = bad_words.where(mask, 0)
    is_zero = indices == 0
    # Padding scatters to token 0 so all those writes must agree with its
    # actual ban status. Keep the scatter tensors fixed-size for graph replay.
    ban_zero = (is_zero & mask).any(dim=1, keepdim=True)
    zero_scores = scores[:, :1].masked_fill(ban_zero, filter_value)
    updates = torch.where(is_zero, zero_scores, filter_value)
    scores.scatter_(1, indices, updates)
    return scores


def restore_vocab_mask(logits: torch.Tensor, indices: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Restore a filtered full-vocabulary permutation without random writes.

    The filters only change rejected scores to -inf. The portable fallback
    encodes rejection as token_id + 0.5, keeping keys in [id, id + 1). After
    sorting these keys, column i holds i or i + 0.5 even for tied scores.
    All keys are exactly representable in FP32 for vocab <= 2**23.
    """
    if logits.device.type == 'npu' and logits.size(-1) == 154880 and envs.ascend_vocab_restore != 'sort':
        from lmdeploy.pytorch.kernels.ascend.ascendc.vocab_restore import try_restore

        restored = try_restore(logits, indices, scores)
        if restored is not None:
            return restored
        if envs.ascend_vocab_restore == 'ascendc':
            raise RuntimeError('Ascend C vocabulary restore unavailable. Check the 910C build and tensor layout.')

    keys = indices.float().add_(scores.eq(-torch.inf), alpha=0.5)
    ordered = keys.sort(dim=-1).values
    token_ids = torch.arange(logits.size(-1), device=logits.device, dtype=torch.float32)
    return logits.masked_fill(ordered != token_ids, -torch.inf)
