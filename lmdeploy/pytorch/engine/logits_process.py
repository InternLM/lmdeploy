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
                        filter_value: float = -float('inf'),
                        all_valid: bool = False):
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
    if all_valid:
        scores.scatter_(1, bad_words, filter_value)
        return scores
    # invalid badwords might be negative
    valid_bad_words = bad_words.where(mask, 0)
    filtered_scores = scores.gather(1, valid_bad_words)
    filtered_scores.masked_fill_(mask, filter_value)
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
    max_ignore_eos: int | None = None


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
    bad_words_all_valid: bool = False
    has_ignore_eos: bool = True
    max_ignore_eos: int | None = None
    reuse_static: bool = False
    static_cache_epoch: int = 0

    def is_pure_greedy(self) -> bool:
        """Return True when sampling reduces to unconstrained argmax."""
        return (
            self.max_top_k == 1
            and (self.max_num_logprobs is None or self.max_num_logprobs < 0)
            and not any(self.logits_processors or ())
            and self.repetition_penalty is None
            and self.max_repetition_ngram_size == 0
            and self.bad_words is None
            and (self.stop_words is None
                 or (self.max_ignore_eos is not None and self.max_ignore_eos <= 0)
                 or not self.has_ignore_eos)
            and not any(self.response_formats or ())
        )

    def is_greedy_with_stop_words(self) -> bool:
        """Return True when sampling reduces to argmax after stop-word suppression."""
        return (
            self.max_top_k == 1
            and (self.max_num_logprobs is None or self.max_num_logprobs < 0)
            and not any(self.logits_processors or ())
            and self.repetition_penalty is None
            and self.max_repetition_ngram_size == 0
            and self.bad_words is None
            and self.temperature is None
            and not any(self.response_formats or ())
            and self.stop_words is not None
            and self.stop_mask is not None
            and self.num_ignore_eos is not None
            and self.stop_words.ndim == 2
            and 0 < self.stop_words.size(1) <= 8
        )

    def is_greedy_with_token_filters(self) -> bool:
        """Return True when sampling reduces to argmax after stop-word or bad-word suppression."""
        need_stop = (
            self.stop_words is not None
            and self.has_ignore_eos
            and (self.max_ignore_eos is None or self.max_ignore_eos > 0)
        )
        stop_ok = (
            not need_stop
            or (self.stop_mask is not None
                and self.num_ignore_eos is not None
                and self.stop_words.ndim == 2
                and 0 < self.stop_words.size(1) <= 8)
        )
        need_bad = self.bad_words is not None
        bad_ok = (
            not need_bad
            or (self.bad_mask is not None
                and self.bad_words.ndim == 2
                and 0 < self.bad_words.size(1) <= 8)
        )
        return (
            self.max_top_k == 1
            and (self.max_num_logprobs is None or self.max_num_logprobs < 0)
            and not any(self.logits_processors or ())
            and self.repetition_penalty is None
            and self.max_repetition_ngram_size == 0
            and self.temperature is None
            and not any(self.response_formats or ())
            and (need_stop or need_bad)
            and stop_ok
            and bad_ok
        )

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
            max_ignore_eos=self.max_ignore_eos,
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
        return SamplingInputsDelta(
            num_ignore_eos=self.num_ignore_eos,
            random_offsets=self.random_offsets,
            all_ids=self.all_ids,
            max_ignore_eos=self.max_ignore_eos,
        )

    def update_delta(self, delta: SamplingInputsDelta):
        """Update from delta."""
        if delta.num_ignore_eos is not None:
            self.num_ignore_eos = delta.num_ignore_eos
        if delta.random_offsets is not None:
            self.random_offsets = delta.random_offsets
        if delta.all_ids is not None:
            self.all_ids = delta.all_ids
        if delta.max_ignore_eos is not None:
            self.max_ignore_eos = delta.max_ignore_eos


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

        if apply_custom_processors and any(custom_logits_processors):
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
            scores = _process_bad_words_(scores, bad_words, bad_mask,
                                         all_valid=sampling_inputs.bad_words_all_valid)

        stop_words = sampling_inputs.stop_words
        if stop_words is not None and sampling_inputs.has_ignore_eos and (
                sampling_inputs.max_ignore_eos is None or sampling_inputs.max_ignore_eos > 0):
            ignore_eos = sampling_inputs.num_ignore_eos > 0
            stop_mask = sampling_inputs.stop_mask
            stop_mask = torch.where(ignore_eos[:, None], stop_mask, False)
            scores = _process_bad_words_(scores, stop_words, stop_mask)

        return scores, logprobs

    def _filter_sorted_logits(self, logits: torch.Tensor):
        """Shared top-k/top-p/min-p policy for sampling and verification."""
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
        if sampling_inputs.top_p is not None:
            scores = _filter_topp_sorted_(scores, sampling_inputs.top_p)
        if sampling_inputs.min_p is not None:
            scores = _filter_minp_sorted_(scores, sampling_inputs.min_p)
        return scores, indices

    @torch.inference_mode()
    def filter_logits(self, logits: torch.Tensor):
        """Apply sampling filters in vocabulary order without modifying logits.

        Speculative verification needs the same target distribution as AR, but its backend consumes logits rather than
        sampled token IDs.
        """
        inputs = self.sampling_inputs
        if inputs.max_top_k <= 0 and inputs.top_k is None and inputs.top_p is None and inputs.min_p is None:
            return logits
        scores, indices = self._filter_sorted_logits(logits)
        return torch.full_like(logits, -float('inf')).scatter_(1, indices, scores)

    @torch.inference_mode()
    def sampling(self, logits: torch.Tensor):
        """sampling."""
        sampling_inputs = self.sampling_inputs
        if sampling_inputs.max_top_k == 1:
            return logits.argmax(-1)
        scores, indices = self._filter_sorted_logits(logits)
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
