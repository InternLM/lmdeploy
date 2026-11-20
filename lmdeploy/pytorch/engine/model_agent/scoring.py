# Copyright (c) OpenMMLab. All rights reserved.
import torch


@torch.inference_mode()
def compute_input_ce_loss(logits: torch.Tensor,
                          input_ids: torch.Tensor,
                          seq_length: torch.Tensor,
                          prev_last_logit: torch.Tensor | None = None):
    """Compute the per-sequence cross-entropy sum of the input prompt.

    For one sequence ``[t0, t1, ..., t_{n-1}]``, the logits at position ``i``
    predict ``t_{i+1}``, so the scored targets are ``t1..t_{n-1}`` (``n - 1`` of
    them); the final position predicts the first *generated* token (no
    ground-truth) and is excluded. The returned ``ce_loss`` is the summed,
    unnormalized negative log-likelihood; the caller divides by ``n - 1`` to
    get the mean cross-entropy loss, matching ``Pipeline.get_ppl`` semantics.

    Only this cheap scalar reduction is kept; the full ``[num_tokens, vocab]``
    logits tensor is never transferred off device.

    Chunked prefill (a single long prompt split across several forward steps to
    bound peak memory) needs ``prev_last_logit`` to stay exact: the per-chunk
    loop below scores positions ``0..L-2`` of each chunk and leaves the last
    position unscored, because its target is the *next* chunk's first token,
    which is not in this chunk. The next chunk recovers it via
    ``prev_last_logit``. Without it a prompt split into ``k`` chunks would
    under-count ``k - 1`` boundary tokens.

    Args:
        logits: ``[num_tokens, vocab]`` logits of this forward step -- all
            sequences of the batch concatenated along dim 0.
        input_ids: ``[num_tokens]`` (or ``[1, num_tokens]``) token ids of this
            step, in the same order as ``logits``.
        seq_length: per-sequence token counts; sums to ``num_tokens``. Splits
            ``logits``/``input_ids`` back into individual sequences.
        prev_last_logit: the previous chunk's last logit row ``[1, vocab]``,
            supplied only for non-first chunks of a chunked prefill. When given,
            this chunk's first token is scored against it (the cross-chunk
            boundary). Chunked prefill always runs **one** sequence at a time
            (``inputs_maker`` only chunks when ``len(running) == 1``), so this
            boundary belongs to the sole sequence (index 0).

    Returns:
        torch.Tensor: ``ce_loss`` of shape ``[batch_size]`` (summed NLL per
            sequence).
    """
    input_ids = input_ids.flatten()
    sections = seq_length.tolist() if isinstance(seq_length, torch.Tensor) else list(seq_length)
    batch_size = len(sections)
    ce_loss = logits.new_zeros(batch_size, dtype=torch.float32)
    logits_per_seq = logits.split(sections)
    ids_per_seq = input_ids.split(sections)
    for i, (_logits, _ids) in enumerate(zip(logits_per_seq, ids_per_seq)):
        if _logits.size(0) < 2:
            # decode step or single token: no in-prompt target to score
            continue
        target = _ids[1:].long()
        # fused cross-entropy (sum of NLL); avoids materializing log_softmax,
        # matching Pipeline._get_ppl numerically
        ce_loss[i] = torch.nn.functional.cross_entropy(_logits[:-1].float(), target, reduction='sum')
    if prev_last_logit is not None:
        # Only chunked prefill passes prev_last_logit, and the engine chunks a
        # single sequence at a time -- hence exactly one sequence here, index 0.
        # Score its first token against the previous chunk's last logit (the
        # cross-chunk boundary the per-chunk loop above leaves out).
        assert batch_size == 1, 'prev_last_logit is only valid for single-sequence chunked prefill'
        first_tok = input_ids[:1].long()
        ce_loss[0] += torch.nn.functional.cross_entropy(prev_last_logit.float(), first_tok, reduction='sum')
    return ce_loss


@torch.inference_mode()
def compact_token_scores(logits, targets, num_logprobs=0, extra_token_ids=None,
                         normalize=True, return_ranks=False):
    """Reduce one bounded logits tile to requested scores and strict ranks.

    Projection keeps the model's dtype. Normalization is FP32 over the entire vocabulary. Rank is one plus the number of
    strictly greater raw logits, so every member of a tie has the same rank.
    """
    from ..logits_process import _torch_topk

    indices = targets[:, None].long()
    if num_logprobs > 0:
        _, top_indices = _torch_topk(logits, min(num_logprobs, logits.shape[-1]), dim=-1)
        indices = torch.cat((indices, top_indices), dim=-1)
    if extra_token_ids is not None:
        extra = extra_token_ids.to(device=logits.device, dtype=torch.long)
        indices = torch.cat((indices, extra[None].expand(logits.shape[0], -1)), dim=-1)
    vals = logits.gather(-1, indices).float()
    ranks = None
    if return_ranks:
        # Iterate compact columns, not rows or vocabulary entries. A [rows,V,K]
        # broadcast would multiply peak storage by the candidate count.
        ranks = torch.stack([(logits > vals[:, i:i + 1]).sum(-1) + 1
                             for i in range(vals.shape[1])], dim=-1)
    if normalize:
        vals = vals - torch.logsumexp(logits.float(), dim=-1, keepdim=True)
    return vals, indices.to(torch.int32), ranks


def iter_score_tiles(hidden_states, chunk_size=128):
    """Yield the same bounded LM-head inputs on every vocabulary shard."""
    if chunk_size <= 0:
        raise ValueError('chunk_size must be positive')
    for start in range(0, hidden_states.shape[0], chunk_size):
        yield start, hidden_states[start:start + chunk_size]


@torch.inference_mode()
def project_token_scores(hidden_states, targets, get_logits, num_logprobs=0,
                         extra_token_ids=None, normalize=True, return_ranks=False,
                         prev_logits=None, boundary_target=None, save_last=False,
                         chunk_size=128):
    """Project and immediately reduce at most ``chunk_size`` hidden rows.

    Returns compact values/ids/ranks and at most one unnormalized boundary logit row. No full prompt-by-vocabulary
    tensor is allocated or returned. The last hidden row is reserved as carry when its target is in the next prefill
    chunk; the caller supplies that target with the next chunk.
    """
    num_rows = hidden_states.shape[0]
    if targets.numel() != num_rows - int(save_last):
        raise ValueError('targets must match scored hidden rows')
    parts = []
    carry = None
    if prev_logits is not None:
        parts.append(compact_token_scores(prev_logits, boundary_target, num_logprobs,
                                           extra_token_ids, normalize, return_ranks))
    for start, tile in iter_score_tiles(hidden_states, chunk_size):
        logits = get_logits(tile.unsqueeze(0))[0]
        if save_last and start + tile.shape[0] == num_rows:
            carry = logits[-1:].clone()
            logits = logits[:-1]
        if logits.shape[0]:
            parts.append(compact_token_scores(logits, targets[start:start + logits.shape[0]],
                                               num_logprobs, extra_token_ids, normalize, return_ranks))
        del logits
    if parts:
        vals = torch.cat([p[0] for p in parts])
        indices = torch.cat([p[1] for p in parts])
        ranks = torch.cat([p[2] for p in parts]) if return_ranks else None
    else:
        width = 1 + num_logprobs + (0 if extra_token_ids is None else extra_token_ids.numel())
        vals = hidden_states.new_empty((0, width), dtype=torch.float32)
        indices = hidden_states.new_empty((0, width), dtype=torch.int32)
        ranks = indices.new_empty((0, width), dtype=torch.long) if return_ranks else None
    return vals, indices, ranks, carry
