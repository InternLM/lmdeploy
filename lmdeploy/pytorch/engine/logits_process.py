# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from dataclasses import dataclass, fields
from functools import lru_cache
from typing import Any

import numpy as np
import torch

from lmdeploy.messages import LogitsProcessor
from lmdeploy.pytorch import envs
from lmdeploy.pytorch.devices import is_ascend

from ..messages import SchedulerSequence
from .guided_process import GuidedDecodingManager


def _process_temperature_(scores: torch.Tensor, temperature: torch.Tensor):
    """Process temperature."""
    temperature = temperature.to(scores.dtype)
    scores.div_(temperature[:, None])
    return scores


def _process_bad_words_(scores: torch.Tensor,
                        bad_words: torch.Tensor,
                        mask: torch.Tensor,
                        filter_value: float = -float('inf')):
    """Apply bad-word filtering to token scores.

    This function updates ``scores`` in place by setting the scores of
    "bad" token indices to ``filter_value``.
    Args:
        scores (torch.Tensor): A tensor of shape ``[batch_size, vocab_size]``
            containing the logits or scores for each token in the vocabulary.
        bad_words (torch.Tensor): A tensor of shape
            ``[batch_size, num_bad_words]`` containing token indices that
            should be suppressed. Invalid or masked positions may contain
            negative values; these entries are ignored and not used as
            indices into ``scores``.
        mask (torch.Tensor): A boolean tensor with the same shape as
            ``bad_words``. Positions with ``True`` indicate that the
            corresponding entry in ``bad_words`` is a valid bad-word index
            that should be filtered. Positions with ``False`` are treated as
            invalid/masked and are not applied to ``scores``.
        filter_value (float, optional): The value to assign to the scores of
            bad-word tokens. Defaults to ``-float('inf')``.
    Returns:
        torch.Tensor: The ``scores`` tensor after bad-word filtering has
        been applied.
    """
    if is_ascend():
        from lmdeploy.pytorch.backends.ascend.logits import _process_bad_words_ as ascend_bad_words
        return ascend_bad_words(scores, bad_words, mask, filter_value)
    # invalid badwords might be negative
    valid_bad_words = bad_words.where(mask, 0)
    filtered_scores = scores.gather(1, valid_bad_words)
    filtered_scores[mask] = filter_value
    scores.scatter_(1, valid_bad_words, filtered_scores)
    return scores


def _process_repetition_penalty_(scores: torch.Tensor, input_ids: torch.Tensor, penalty: torch.Tensor):
    """Process repetition penalty."""
    score = torch.gather(scores, 1, input_ids)
    penalty = penalty.to(score.dtype)
    score = torch.where(score < 0, score * penalty[:, None], score / penalty[:, None])
    scores.scatter_(1, input_ids, score)
    return scores


def _filter_topk_sorted_(scores: torch.Tensor, topk: torch.LongTensor, filter_value: float = -float('inf')):
    """Filter topk on sorted scores."""
    filter_value = -float('inf')
    num_tokens = scores.size(1)
    token_idx = torch.arange(num_tokens, device=scores.device)
    mask = token_idx[None, :] >= topk[:, None]
    scores.masked_fill_(mask, filter_value)
    return scores


def _filter_topp_sorted_(scores: torch.Tensor, topp: torch.Tensor, filter_value: float = -float('inf')):
    """Filter topp on sorted scores."""
    softmax_scores = scores.softmax(-1)
    cum_scores = softmax_scores.cumsum(1) - softmax_scores
    mask = cum_scores > topp[:, None]
    mask[:, 0] = False  # keep at least one
    scores.masked_fill_(mask, filter_value)
    return scores


def _filter_minp_sorted_(scores: torch.Tensor, minp: torch.Tensor, filter_value: float = -float('inf')):
    """Filter minp on sorted scores."""
    softmax_scores = scores.softmax(-1)
    top_probs, _ = softmax_scores.max(dim=-1, keepdim=True)
    scaled_min_p = minp.unsqueeze(dim=1) * top_probs
    mask = softmax_scores < scaled_min_p
    scores.masked_fill_(mask, filter_value)
    return scores


@lru_cache
def _ngram_one(dtype: torch.dtype, device: torch.device, fill: int = 1):
    return torch.ones(fill, dtype=dtype, device=device)


def ngram(
    token_ids: torch.Tensor,
    n: torch.Tensor | None,
    threshold: torch.Tensor,
    max_n: int,
    max_window_size: int,
):
    """Compute n-gram matches between sliding windows and a target sequence.

    For each batch, performs cosine similarity checking between:
      - All sliding windows of length `max_n` from the full sequence
      - The last `max_n` tokens of the sequence (target window)

    A match is counted when both:
      1. Cosine similarity ≈ 1 (normalized vectors match)
      2. Vector lengths match (preventing zero/normalization artifacts)

    Parameters
    ----------
    token_ids : torch.Tensor
        Input token IDs of shape (batch_size, seq_len).
        Values are typically ≥0 (0 may represent padding/special tokens).
    n : torch.Tensor
        Effective n-gram length for each batch element, shape (batch_size,).
        When `same_n=False`, positions beyond `n` in the last `max_n` tokens are masked.
    threshold : torch.Tensor
        Minimum number of matching windows required for validity, shape (batch_size,).
    max_n : int
        Maximum n-gram length (window size for matching).
    max_window_size: int
        Maximum window size for matching.

    Returns
    -------
    matched_mask : torch.Tensor
        Boolean mask of shape (batch_size, seq_len - max_n + 1) indicating
        which sliding windows match the target n-gram.
    found : torch.Tensor
        Boolean tensor of shape (batch_size,) indicating whether each batch
        element has at least `threshold` matches.
    """

    batch_size, seq_len = token_ids.size()
    if seq_len < max_n:
        # Not enough tokens to form a single n-gram
        matched_mask = torch.zeros((batch_size, 0), dtype=torch.bool, device=token_ids.device)
        found = torch.zeros((batch_size, ), dtype=torch.bool, device=token_ids.device)
        return matched_mask, found
    # token_ids could be 0, so we add 2 to avoid div 0
    token_ids = (token_ids + 2).to(torch.float32).log2()

    # Trim to max_window_size
    if seq_len >= max_window_size:
        token_ids = token_ids[:, -max_window_size:]
    max_window_size = token_ids.size(1)

    # normalize ids
    # we would set n=None if n shared same value. Read lmdeploy/pytorch/strategies/ar/sampling.py for more details
    same_n = n is None
    norm = token_ids[:, -max_n:]
    if not same_n:
        # fill 0 for n < max_n
        mask = torch.arange(max_n, device=token_ids.device).unsqueeze(0) >= (max_n - n.unsqueeze(1))
        norm = norm * mask.to(torch.float32)
    norm = norm.norm(2, dim=-1, keepdim=True)
    normed_ids = token_ids / norm

    # concate p1 and p2 so we can check distance and vector in one conv1d
    normed_n_ids = normed_ids[:, -max_n:]
    normed_ids_p2 = normed_ids * normed_ids
    ones_ids = torch.ones_like(normed_n_ids)
    if not same_n:
        # fill 0 for n < max_n
        normed_n_ids = normed_n_ids * mask.to(torch.float32)
        ones_ids = ones_ids * mask.to(torch.float32)
    normed_ids = torch.cat([normed_ids, normed_ids_p2], dim=0)
    normed_n_ids = torch.cat([normed_n_ids, ones_ids], dim=0)

    # check cos distance & check vector length
    match_norm = torch.conv1d(normed_ids.unsqueeze(0), normed_n_ids.unsqueeze(1), groups=batch_size * 2)[0]
    match_norm, match_ones = match_norm.chunk(2, dim=0)

    # both match result should be close to 1
    one_tensor = _ngram_one(dtype=match_norm.dtype, device=match_norm.device, fill=1)
    matched_mask = match_norm.isclose(one_tensor) & match_ones.isclose(one_tensor)

    # threshold
    count = matched_mask.sum(-1)
    found = (count >= threshold) & (threshold > 0)

    return matched_mask, found


def _filter_repetition_ngram_(
    scores: torch.Tensor,
    stop_words: torch.Tensor,
    generated_ids: torch.Tensor,
    n: torch.Tensor | None,
    threshold: torch.Tensor,
    max_n: int,
    max_ngram_window_size: int,
):
    """Filter ngram.

    if generated ngram found, set all scores -inf, and set stop words to 0. We assume that stop words always exist.
    """
    if stop_words is None or stop_words.numel() == 0:
        return scores
    # use first stop words
    _, found = ngram(generated_ids, n, threshold, max_n, max_ngram_window_size)
    stop_words = stop_words[:, 0]
    # fill all scores -inf
    scores.masked_fill_(found[:, None], -float('inf'))
    # set stop words to 0
    stop_scores = scores.gather(1, stop_words[:, None])
    stop_scores.masked_fill_(found[:, None], 0)
    scores.scatter_(1, stop_words[:, None], stop_scores)
    return scores


def _multinomial_sampling(scores: torch.Tensor,
                          seeds: torch.LongTensor,
                          offsets: torch.LongTensor,
                          indices: torch.LongTensor = None):
    """sampling."""
    from lmdeploy.pytorch.nn.multinomial_sampling import multinomial_sampling
    return multinomial_sampling(scores, seeds, offsets, indices)


SeqList = list[SchedulerSequence]


@dataclass
class SamplingInputsDelta:
    num_ignore_eos: torch.Tensor = None
    random_offsets: torch.Tensor = None
    all_ids: None | torch.Tensor = None


@dataclass
class SamplingInputs:
    temperature: torch.Tensor = None
    bad_words: torch.LongTensor = None
    bad_mask: torch.BoolTensor = None
    stop_words: torch.LongTensor = None
    stop_mask: torch.BoolTensor = None
    repetition_penalty: torch.Tensor = None
    # Raw token-sampling fields. Keep select_sampling_rows in sync.
    top_k: torch.LongTensor = None
    top_p: torch.Tensor = None
    min_p: torch.Tensor = None
    random_seeds: torch.Tensor = None
    random_offsets: torch.Tensor = None
    # Host-side summaries used to route sampling without reading device data.
    max_top_k: int = 1
    has_greedy: bool = False
    min_top_p: float = 1.0
    response_formats: list[str, ...] = ()
    logits_processors: list[list[LogitsProcessor]] = None
    max_num_logprobs: None | int = None
    # sorted union of requested candidate ids for input-logprob rows
    logprob_extra_token_ids: None | torch.LongTensor = None
    all_ids: None | torch.Tensor = None
    num_ignore_eos: torch.Tensor = None
    batch_size: int = 0
    session_ctx: None | list[dict[str, Any]] = None
    session_to_cleanup: None | list[int] = None
    # Worker-side identity for speculative proposal rows; immutable within a step loop.
    sequence_ids: torch.LongTensor | None = None
    # for repetition_penalty and ngram
    generated_ids: torch.Tensor | None = None
    generated_ids_cpu: np.ndarray | None = None

    # n gram
    repetition_ngram_size: torch.Tensor | None = None
    repetition_ngram_threshold: torch.Tensor | None = None
    max_repetition_ngram_size: int = 0

    def select_rows(self, indices_or_slice) -> 'SamplingInputs':
        """Select complete request policies.

        Batch extrema remain conservative on GPU.
        """
        rows = indices_or_slice
        if isinstance(rows, slice):
            host = range(self.batch_size)[rows]
        else:
            host = rows.tolist() if isinstance(rows, (torch.Tensor, np.ndarray)) else list(rows)
            if host and isinstance(host[0], (bool, np.bool_)):
                host = [i for i, keep in enumerate(host) if keep]
            rows = host
        values = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name not in ('session_to_cleanup', 'logprob_extra_token_ids'):
                if isinstance(value, (torch.Tensor, np.ndarray)) and value.ndim and len(value) == self.batch_size:
                    value = value[rows]
                elif isinstance(value, (list, tuple)) and len(value) == self.batch_size:
                    value = type(value)(value[i] for i in host)
            values[f.name] = value
        values['batch_size'] = len(host)
        result = SamplingInputs(**values)
        if host and result.top_k is not None and not result.top_k.is_cuda:
            top_k = result.top_k.tolist()
            result.max_top_k = max(top_k) if min(top_k) > 0 else 0
            result.has_greedy = 1 in top_k
        if host and result.top_p is not None and not result.top_p.is_cuda:
            result.min_top_p = result.top_p.min().item()
        if host and result.repetition_ngram_size is not None and not result.repetition_ngram_size.is_cuda:
            result.max_repetition_ngram_size = result.repetition_ngram_size.max().item()
        return result

    def overlay_decode_delta(self, delta: SamplingInputsDelta, num_decode_seqs: int):
        """Replace stale decode state while preserving initial prompt
        counters."""
        k = num_decode_seqs
        for f in fields(delta):
            old = getattr(delta, f.name)
            if old is None:
                continue
            if f.name == 'max_ignore_eos':
                cur = getattr(self, 'max_ignore_eos', None)
                self.max_ignore_eos = max(old, cur or 0)
                if hasattr(self, 'has_ignore_eos'):
                    self.has_ignore_eos = self.max_ignore_eos > 0
                continue
            if not isinstance(old, torch.Tensor):
                continue
            fresh = getattr(self, f.name)
            if old.size(0) != k or not 0 <= k <= self.batch_size:
                raise ValueError('Invalid decode sampling row count.')
            if fresh is None:
                tail = old.new_full((self.batch_size - k, *old.shape[1:]), -1)
            else:
                tail = fresh[k:]
            if f.name in ('all_ids', 'generated_ids'):
                width = max(old.size(1), tail.size(1))
                old = torch.nn.functional.pad(old, (0, width - old.size(1)), value=-1)
                tail = torch.nn.functional.pad(tail, (0, width - tail.size(1)), value=-1)
            setattr(self, f.name, torch.cat((old, tail)))
        return self

    def select_sampling_rows(self, rows: slice) -> 'SamplingInputs':
        """Select the fields consumed by raw token sampling."""
        start, stop, step = rows.indices(self.batch_size)
        if step <= 0:
            raise ValueError('sampling row selection requires a positive step')

        batch_size = len(range(start, stop, step))
        if start == 0 and step == 1 and batch_size == self.batch_size:
            return self

        rows = slice(start, stop, step)

        def select(value: torch.Tensor | None) -> torch.Tensor | None:
            if value is None:
                return None
            return value[rows]

        return SamplingInputs(
            top_k=select(self.top_k),
            top_p=select(self.top_p),
            min_p=select(self.min_p),
            random_seeds=select(self.random_seeds),
            random_offsets=select(self.random_offsets),
            max_top_k=self.max_top_k,
            has_greedy=self.has_greedy,
            batch_size=batch_size,
        )

    def to_device(self, device: str, non_blocking: bool = False):
        """To device."""
        out_dict = dict()
        if self.generated_ids is None and self.generated_ids_cpu is not None:
            self.generated_ids = torch.from_numpy(self.generated_ids_cpu.copy())
        for f in fields(self):
            k = f.name
            v = getattr(self, k)
            if isinstance(v, torch.Tensor):
                v = v.to(device, non_blocking=non_blocking)
            out_dict[k] = v

        return SamplingInputs(**out_dict)

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Record forward-stream use of tensor fields."""
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, torch.Tensor) and value.is_cuda:
                value.record_stream(stream)

    def get_delta(self) -> SamplingInputsDelta:
        """Get delta."""
        delta = SamplingInputsDelta()
        for f in fields(self):
            k = f.name
            v = getattr(self, k)
            if isinstance(v, torch.Tensor):
                setattr(delta, k, v)
        return delta

    def update_delta(self, delta: SamplingInputsDelta):
        """Update from delta."""
        for f in fields(delta):
            k = f.name
            v = getattr(delta, k)
            if v is not None:
                setattr(self, k, v)


def _apply_custom_logits_processors(batched_logits_processors, all_ids, logits):
    """Apply custom logits processors."""
    for seq_id, processors in enumerate(batched_logits_processors):
        if processors:
            # History tensors retain padding for batching and rejected MTP drafts.
            # Materialize the committed row only at the custom-processor boundary.
            history = all_ids[seq_id]
            history = history[history >= 0]
            for processor in processors:
                logits[seq_id] = processor(history, logits[seq_id])
    return logits


def _torch_topk(x: torch.Tensor, k: int, dim: int = -1, largest: bool = True, sorted: bool = True):
    if k == 1:
        # torch.topk would not fallback to torch.max/torch.min automatically
        if largest:
            return torch.max(x, dim=dim, keepdim=True)
        else:
            return torch.min(x, dim=dim, keepdim=True)
    else:
        return torch.topk(x, k, dim=dim, largest=largest, sorted=sorted)


class FusedLogitsProcessor:
    """Custom logits processor."""

    def __init__(
        self,
        sampling_inputs: SamplingInputs,
        logprobs_mode: None | str = None,
        guided_decoding_manager: None | GuidedDecodingManager = None,
    ):
        self.sampling_inputs: SamplingInputs = sampling_inputs
        self.logprobs_mode = logprobs_mode
        self.guided_decoding_manager = guided_decoding_manager
        if sampling_inputs.session_to_cleanup:
            self.cleanup_sessions(sampling_inputs.session_to_cleanup)

        if self.guided_decoding_manager:
            self.guided_processors = self.guided_decoding_manager.get_processors(sampling_inputs.session_ctx,
                                                                                 sampling_inputs.response_formats)
        else:
            self.guided_processors = {}

    async def _wait_stream_once(self):
        """Wait stream once."""
        stream = torch.cuda.current_stream()
        if not stream.query():
            await asyncio.sleep(0)

    def _fill_guided_bitmask(self, guided_bitmask: torch.Tensor):
        guided_bitmask.data.fill_(-1)
        for i, processor in self.guided_processors.items():
            if not self.guided_decoding_manager.is_terminated(processor):
                self.guided_decoding_manager.fill_bitmap(processor, guided_bitmask, i)

    def _accept_guided_tokens(self, next_token_ids: torch.Tensor, ready_event: torch.cuda.Event | None):
        if ready_event is not None:
            ready_event.synchronize()
        cpu_result = next_token_ids.tolist()
        for i, processor in self.guided_processors.items():
            if self.guided_decoding_manager.is_terminated(processor):
                continue
            token = cpu_result[i]
            self.guided_decoding_manager.accept_token(processor, int(token))

    async def accept_guided_tokens(self, next_token_ids: torch.Tensor):
        if self.guided_decoding_manager and self.guided_processors:
            ready_event = None
            if next_token_ids.is_cuda:
                # Sampling runs on the forward stream, while to_thread uses a
                # different thread-local CUDA stream. Preserve that dependency.
                ready_event = torch.cuda.Event()
                ready_event.record()
            await asyncio.to_thread(self._accept_guided_tokens, next_token_ids, ready_event)

    async def __call__(self, scores: torch.Tensor, *,
                       apply_custom_processors: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Process scores and optionally retain raw logits or logprobs.

        Non-final AR prefill chunks still need the internal sampling result, but user callbacks may advance state on
        every invocation.
        """
        num_logprobs = self.sampling_inputs.max_num_logprobs
        # get raw logprobs
        if num_logprobs < 0:
            logprobs = None
        else:
            if self.logprobs_mode == 'raw_logits':
                logprobs = scores.clone()
            elif self.logprobs_mode == 'raw_logprobs':
                logprobs = scores.log_softmax(dim=-1)
            else:
                logprobs = None

        sampling_inputs = self.sampling_inputs
        all_ids = sampling_inputs.all_ids
        custom_logits_processors = self.sampling_inputs.logits_processors
        if self.guided_decoding_manager and self.guided_processors:
            if not hasattr(self, 'guided_bitmask'):
                self.guided_bitmask = self.guided_decoding_manager.allocate_batched_bitmap(len(scores))

            assert self.guided_bitmask is not None
            guided_bitmask = self.guided_bitmask

            await self._wait_stream_once()
            await asyncio.to_thread(self._fill_guided_bitmask, guided_bitmask)
            self.guided_decoding_manager.apply_batched_bitmap(scores, guided_bitmask)

        if apply_custom_processors and any(custom_logits_processors or ()):
            await self._wait_stream_once()
            scores = _apply_custom_logits_processors(custom_logits_processors, all_ids, scores)

        repetition_penalty = sampling_inputs.repetition_penalty
        if repetition_penalty is not None:
            generated_ids = sampling_inputs.generated_ids
            scores = _process_repetition_penalty_(scores, generated_ids, repetition_penalty)

        if sampling_inputs.max_repetition_ngram_size > 0:
            generated_ids = sampling_inputs.generated_ids
            assert generated_ids is not None
            assert sampling_inputs.repetition_ngram_threshold is not None
            max_repetition_ngram_window_size = envs.repetition_window_size
            scores = _filter_repetition_ngram_(
                scores,
                sampling_inputs.stop_words,
                generated_ids,
                sampling_inputs.repetition_ngram_size,
                sampling_inputs.repetition_ngram_threshold,
                sampling_inputs.max_repetition_ngram_size,
                max_repetition_ngram_window_size,
            )

        temperature = sampling_inputs.temperature
        if temperature is not None:
            scores = _process_temperature_(scores, temperature)

        bad_words = sampling_inputs.bad_words
        if bad_words is not None:
            bad_mask = sampling_inputs.bad_mask
            scores = _process_bad_words_(scores, bad_words, bad_mask)

        stop_words = sampling_inputs.stop_words
        if stop_words is not None:
            ignore_eos = sampling_inputs.num_ignore_eos > 0
            stop_mask = sampling_inputs.stop_mask
            stop_mask = torch.where(ignore_eos[:, None], stop_mask, False)
            scores = _process_bad_words_(scores, stop_words, stop_mask)

        return scores, logprobs

    def _sort_logits(self, logits: torch.Tensor):
        """Sort and apply the per-row top-k limits."""
        sampling_inputs = self.sampling_inputs
        max_topk = sampling_inputs.max_top_k
        top_k = sampling_inputs.top_k
        # Sorting is only needed when the full vocabulary can be sampled.
        if max_topk <= 0:
            scores, indices = logits.sort(1, descending=True)
            if top_k is not None:
                top_k = torch.masked_fill(top_k, top_k <= 0, scores.size(1))
        else:
            scores, indices = _torch_topk(logits, max_topk, dim=1)
        if top_k is not None:
            scores = _filter_topk_sorted_(scores, top_k)
        return scores, indices

    def _filter_probs_(self, scores: torch.Tensor):
        """Apply probability thresholds in the original scan shape."""
        sampling_inputs = self.sampling_inputs
        if sampling_inputs.top_p is not None:
            scores = _filter_topp_sorted_(scores, sampling_inputs.top_p)
        if sampling_inputs.min_p is not None:
            scores = _filter_minp_sorted_(scores, sampling_inputs.min_p)
        return scores

    def _filter_sorted_logits(self, logits: torch.Tensor):
        scores, indices = self._sort_logits(logits)
        return self._filter_probs_(scores), indices

    @torch.inference_mode()
    def filter_spec_logits(self, logits: torch.Tensor, bonus_inputs: SamplingInputs):
        """Filter [batch, drafts + 1, vocab] once and sample the bonus rows."""
        inputs = self.sampling_inputs
        batch, width, _ = logits.shape
        bonus = FusedLogitsProcessor(bonus_inputs)
        if inputs.max_top_k <= 0 and inputs.top_k is None and inputs.min_p is None:
            if inputs.top_p is None:
                return logits[:, :-1], bonus.sampling(logits[:, -1])
            if logits.is_cuda and torch.version.cuda is not None and logits.dtype == torch.bfloat16:
                from lmdeploy.pytorch.kernels.cuda.spec_topp import try_spec_topp

                filtered = try_spec_topp(logits, inputs.top_p)
                if filtered is not None:
                    drafts, scores, indices = filtered
                    return drafts, bonus._sample_sorted(logits[:, -1], scores, indices)

        scores, indices = self._sort_logits(logits.flatten(0, 1))
        # ATen chooses its cumsum tree from both dimensions. Share the sort,
        # but preserve [B, K] for sampling and [B * width, K] for verification.
        bonus_scores = scores[width - 1::width]
        if inputs.top_p is not None or inputs.min_p is not None:
            bonus_scores = bonus._filter_probs_(bonus_scores.clone())
            self._filter_probs_(scores)
        scores = scores.view(batch, width, -1)
        indices = indices.view(batch, width, -1)
        bonus_ids = bonus._sample_sorted(logits[:, -1], bonus_scores, indices[:, -1])
        # Only the draft positions need to be restored to vocabulary order.
        drafts = logits.new_full(logits[:, :-1].shape, -float('inf'))
        drafts.scatter_(-1, indices[:, :-1], scores[:, :-1])
        return drafts, bonus_ids

    @torch.inference_mode()
    def sampling(self, logits: torch.Tensor):
        """sampling."""
        sampling_inputs = self.sampling_inputs
        if sampling_inputs.max_top_k == 1:
            return logits.argmax(-1)
        return self._sample_sorted(logits, *self._filter_sorted_logits(logits))

    def _sample_sorted(self, logits, scores, indices):
        """Sample filtered scores using the original logits for greedy ties."""
        sampling_inputs = self.sampling_inputs
        output = _multinomial_sampling(scores.softmax(1), sampling_inputs.random_seeds,
                                       sampling_inputs.random_offsets, indices)
        if sampling_inputs.has_greedy:
            # Match all-greedy AR and speculative verification on tied maxima;
            # topk/sort need not retain the lowest vocabulary ID first.
            output = torch.where(sampling_inputs.top_k == 1, logits.argmax(-1), output)
        return output

    @torch.inference_mode()
    def compute_logprobs(self, raw_logprobs: torch.Tensor, token_ids: torch.LongTensor):
        """Compute logprobs."""
        if raw_logprobs is None:
            return None

        indices = token_ids.unsqueeze(-1)
        logprobs = raw_logprobs.gather(-1, indices)
        num_logprobs = self.sampling_inputs.max_num_logprobs
        if num_logprobs > 0:
            topk_logprobs, topk_indices = _torch_topk(raw_logprobs, num_logprobs, dim=-1)
            logprobs = torch.cat([logprobs, topk_logprobs], dim=-1)
            indices = torch.cat([indices, topk_indices], dim=-1)

        return logprobs, indices.to(torch.int32)

    def cleanup_sessions(self, session_ids: list[int]):
        if self.guided_decoding_manager:
            for session_id in session_ids:
                self.guided_decoding_manager.remove_processor(session_id)
