# Copyright (c) OpenMMLab. All rights reserved.

import numpy as np
import torch
from torch.profiler import record_function

from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.messages import SchedulerSequence

from ..base.sampling import SamplingStrategy

SeqList = list[SchedulerSequence]


def _gather_all_ids(pad_id: int, seqs: SeqList, sampling_inputs: SamplingInputs):
    """Gather history."""
    if not any(sampling_inputs.logits_processors):
        return None
    batch = len(seqs)
    max_len = max(seq.num_valid_ids for seq in seqs)
    output = torch.full((batch, max_len), pad_id, dtype=torch.int64)
    for idx, seq in enumerate(seqs):
        h_len = seq.num_valid_ids
        if h_len == 0:
            continue
        h_ids = torch.from_numpy(seq.valid_ids)
        output[idx, -h_len:] = h_ids
    return output


def _gather_repetition_ids(seqs: SeqList, sampling_inputs: SamplingInputs) -> torch.Tensor:
    """Pack prompt and output IDs without adding a pad token."""
    pending = [getattr(seq, 'output_pending', False) for seq in seqs]
    sampling_inputs.pending_history = any(pending)
    rows = [seq.prompt_and_output_ids() if seq.sampling_param.repetition_penalty != 1. else () for seq in seqs]
    width = max(len(row) + wait for row, wait in zip(rows, pending))
    output = np.empty((len(rows), width), dtype=np.int64)
    for out, row, wait in zip(output, rows, pending):
        # Membership ignores duplicates. Only repeat an actual token of this
        # request. Empty rows have unit penalty and need no history.
        if len(row) < width:
            out[len(row):] = row[0] if len(row) else 0
        out[:len(row)] = row
        if wait:
            out[-1] = -1
    return torch.from_numpy(output)


def _gather_generated_ids(pad_id: int, seqs: SeqList, sampling_inputs: SamplingInputs) -> np.ndarray | None:
    """Reserve the last column for pending decode tokens."""
    needs_output = sampling_inputs.repetition_penalty is not None and sampling_inputs.repetition_ids is None
    if not needs_output and sampling_inputs.max_repetition_ngram_size == 0:
        return None
    pending = [getattr(seq, 'output_pending', False) for seq in seqs]
    sampling_inputs.pending_history = any(pending)
    lengths = [seq.num_new_tokens + wait for seq, wait in zip(seqs, pending)]
    max_len = max(lengths)
    histories = [getattr(seq, 'repetition_history', None) for seq in seqs]
    # N-grams need the original order and multiplicity. For RP alone, preserve
    # exactly the set of IDs, including pad_id only for shorter histories.
    compact = not sampling_inputs.max_repetition_ngram_size and any(h is not None for h in histories)
    rows = [h.view() if compact and h is not None else seq.generated_ids for h, seq in zip(histories, seqs)]
    width = max_len
    if compact:
        width = max(len(row) + wait + (n < max_len) for row, wait, n in zip(rows, pending, lengths))
    output = np.empty((len(seqs), width), dtype=np.int64)
    for out, row, wait, length in zip(output, rows, pending, lengths):
        end = width - wait
        start = end - len(row)
        if start:
            out[:start] = pad_id if length < max_len else row[0]
        out[start:end] = row
        if wait:
            out[-1] = -1
    return output


def _get_num_ignore_eos(seqs: SeqList):
    """Get num ignore eos."""
    ret = [seq.sampling_param.min_new_tokens - seq.num_new_tokens for seq in seqs]
    return torch.tensor(ret)


class ARSamplingStrategy(SamplingStrategy):
    """Sampling strategy for autoregressive models."""

    def __init__(self, pad_token_id: int, *, seed_bits: int = 32, penalize_prompt: bool = False) -> None:
        self.seed_bits = seed_bits
        self.penalize_prompt = penalize_prompt
        pad_token_id = 0 if pad_token_id is None else pad_token_id
        self.pad_token_id = pad_token_id
        self.session_to_cleanup = []

    @record_function('make_sampling_inputs')
    def make_sampling_inputs(self, seqs: SeqList) -> SamplingInputs:
        """Create sampling inputs from the sequences."""
        batch_size = len(seqs)
        temperature = [None] * batch_size
        repetition_penalty = [None] * batch_size
        top_k = [None] * batch_size
        top_p = [None] * batch_size
        min_p = [None] * batch_size
        bad_words = [None] * batch_size
        stop_words = [None] * batch_size
        random_seeds = [np.random.randint(0xffffffff)] * batch_size
        random_offsets = [None] * batch_size
        response_formats = [None] * batch_size
        logits_processors = [None] * batch_size
        num_logprobs = [None] * batch_size
        session_to_cleanup = self.session_to_cleanup
        self.session_to_cleanup = []
        repetition_ngram_sizes = [None] * batch_size
        repetition_ngram_thresholds = [None] * batch_size

        def __gather_params():
            """Gather params."""
            for idx, seq in enumerate(seqs):
                param = seq.sampling_param
                temperature[idx] = param.temperature
                repetition_penalty[idx] = param.repetition_penalty
                if self.penalize_prompt and not seq.num_valid_ids:
                    repetition_penalty[idx] = 1.0
                top_k[idx] = max(0, param.top_k)
                top_p[idx] = param.top_p
                min_p[idx] = param.min_p
                random_offsets[idx] = seq.num_valid_ids
                response_formats[idx] = param.response_format
                if param.random_seed is not None:
                    bits = self.seed_bits
                    seed = param.random_seed % (1 << bits)
                    # torch.int64 carries a full 64-bit bit pattern as a signed integer.
                    random_seeds[idx] = seed - (1 << 64) if seed >= (1 << 63) else seed

                bw = param.bad_words
                sw = param.stop_words
                generated = seq.num_new_tokens + getattr(seq, 'output_pending', False)
                if not param.ignore_eos and generated < param.min_new_tokens:
                    bw = bw + sw
                bad_words[idx] = bw
                stop_words[idx] = sw
                logits_processors[idx] = param.logits_processors
                num_logprobs[idx] = param.num_logprobs
                repetition_ngram_sizes[idx] = param.repetition_ngram_size
                repetition_ngram_thresholds[idx] = param.repetition_ngram_threshold

        def __get_topp(top_p):
            """Get topp."""
            min_top_p = min(top_p)
            if min_top_p == 1.0:
                top_p = None
            else:
                top_p = torch.tensor(top_p)
            return top_p, min_top_p

        def __get_minp(min_p):
            """Get minp."""
            max_min_p = max(min_p)
            if max_min_p == 0.0:
                min_p = None
            else:
                min_p = torch.Tensor(min_p)
            return min_p

        def __get_bad_words(bad_words):
            """Get bad words."""
            max_bw_len = max(len(bw) for bw in bad_words)
            if max_bw_len == 0:
                return None, None
            if all(len(bw) == max_bw_len for bw in bad_words):
                ret = torch.tensor(bad_words)
                mask = torch.ones_like(ret, dtype=bool)
                return ret, mask
            ret = torch.full((batch_size, max_bw_len), -1, dtype=torch.int64)
            for idx, bw in enumerate(bad_words):
                bw_len = len(bw)
                if bw_len == 0:
                    continue
                bw = ret.new_tensor(bw)
                ret[idx, :bw_len] = bw

            mask = ret >= 0
            return ret, mask

        __gather_params()

        if all(rp == 1.0 for rp in repetition_penalty):
            repetition_penalty = None
        else:
            repetition_penalty = torch.tensor(repetition_penalty)

        temperature = torch.tensor(temperature)
        if (temperature == 1.0).all():
            # skip temperature processing if all temperature are 1.0
            temperature = None

        bad_words, bad_mask = __get_bad_words(bad_words)
        stop_words, stop_mask = __get_bad_words(stop_words)

        has_greedy = 1 in top_k
        max_top_k = max(top_k)
        if min(top_k) <= 0:
            max_top_k = 0
        if max_top_k == 1:
            top_k = None
            top_p, min_top_p = None, 1.0
            min_p = None
            random_seeds = None
        else:
            top_k = torch.tensor(top_k)
            if (top_k == max_top_k).all():
                # we would perform max_top_k before top_k
                # if all top_k are same, we do not need to filter topk again
                top_k = None
            top_p, min_top_p = __get_topp(top_p)
            min_p = __get_minp(min_p)
            random_seeds = torch.tensor(random_seeds)
        random_offsets = torch.tensor(random_offsets)

        max_num_logprobs = max(num_logprobs)

        # rows share one column layout, so batch requests use the union of ids
        logprob_extra_token_ids = set()
        for seq in seqs:
            logprob_extra_token_ids.update(seq.sampling_param.logprob_extra_token_ids or ())
        logprob_extra_token_ids = torch.tensor(sorted(logprob_extra_token_ids)) if logprob_extra_token_ids else None

        session_ctx = [{
            'session_id': seq.session.session_id,
            'seq_id': seq.seq_id,
        } for seq in seqs]

        # repetition ngram
        max_repetition_ngram_size = max(repetition_ngram_sizes)
        if max_repetition_ngram_size == 0:
            repetition_ngram_sizes = None
            repetition_ngram_thresholds = None
        else:
            repetition_ngram_sizes = torch.tensor(repetition_ngram_sizes)
            repetition_ngram_thresholds = torch.tensor(repetition_ngram_thresholds)
            repetition_ngram_same_n = (repetition_ngram_sizes == max_repetition_ngram_size).all().item()
            if repetition_ngram_same_n:
                repetition_ngram_sizes = None

        sampling_input = SamplingInputs(
            temperature=temperature,
            bad_words=bad_words,
            bad_mask=bad_mask,
            stop_words=stop_words,
            stop_mask=stop_mask,
            repetition_penalty=repetition_penalty,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            random_seeds=random_seeds,
            random_offsets=random_offsets,
            response_formats=tuple(response_formats),
            max_top_k=max_top_k,
            has_greedy=has_greedy,
            min_top_p=min_top_p,
            logits_processors=logits_processors,
            max_num_logprobs=max_num_logprobs,
            logprob_extra_token_ids=logprob_extra_token_ids,
            return_token_ranks=any(seq.sampling_param.return_token_ranks for seq in seqs),
            batch_size=batch_size,
            session_ctx=session_ctx,
            session_to_cleanup=session_to_cleanup,
            repetition_ngram_size=repetition_ngram_sizes,
            repetition_ngram_threshold=repetition_ngram_thresholds,
            max_repetition_ngram_size=max_repetition_ngram_size,
        )

        pad_token_id = self.pad_token_id
        sampling_input.all_ids = _gather_all_ids(pad_token_id, seqs, sampling_input)
        if self.penalize_prompt and repetition_penalty is not None:
            sampling_input.repetition_ids = _gather_repetition_ids(seqs, sampling_input)
        sampling_input.generated_ids_cpu = _gather_generated_ids(pad_token_id, seqs, sampling_input)
        sampling_input.num_ignore_eos = _get_num_ignore_eos(seqs)
        return sampling_input

    def on_session_end(self, session_id: int):
        self.session_to_cleanup.append(session_id)
