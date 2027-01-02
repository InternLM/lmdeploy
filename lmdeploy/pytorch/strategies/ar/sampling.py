# Copyright (c) OpenMMLab. All rights reserved.

import numpy as np
import torch
from torch.profiler import record_function

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.messages import SchedulerSequence

from ..base.sampling import SamplingStrategy

SeqList = list[SchedulerSequence]


def _gather_all_ids(seqs: SeqList, sampling_inputs: SamplingInputs):
    """Gather history."""
    if not any(sampling_inputs.logits_processors):
        return None
    batch = len(seqs)
    max_len = max(seq.num_valid_ids for seq in seqs)
    # Negative history entries are padding, never real token IDs (including 0).
    output = torch.full((batch, max_len), -1, dtype=torch.int64)
    for idx, seq in enumerate(seqs):
        h_len = seq.num_valid_ids
        if h_len == 0:
            continue
        h_ids = torch.from_numpy(seq.valid_ids)
        output[idx, -h_len:] = h_ids
    return output


def _gather_generated_ids(seqs: SeqList, sampling_inputs: SamplingInputs) -> np.ndarray | None:
    """Gather generated history, including replayed output prefix tokens."""
    if sampling_inputs.repetition_penalty is None and sampling_inputs.max_repetition_ngram_size == 0:
        return None
    batch = len(seqs)
    spans: list[tuple[int | None, int]] = []
    for seq in seqs:
        raw_prefix = getattr(seq.sampling_param, 'internal_output_prefix_len', 0)
        if raw_prefix > 0:
            prefix_len = min(raw_prefix, seq.input_end_pos)
            spans.append((seq.input_end_pos - prefix_len, prefix_len + seq.num_new_tokens))
        else:
            spans.append((None, seq.num_new_tokens))
    max_len = max((h_len for _, h_len in spans), default=0)
    if sampling_inputs.repetition_penalty is None and envs.repetition_window_size > 0:
        max_len = min(max_len, envs.repetition_window_size)
    if max_len == 0:
        return np.empty((batch, 0), dtype=np.int64)
    output = np.full((batch, max_len), -1, dtype=np.int64)
    for idx, (seq, (start, total_len)) in enumerate(zip(seqs, spans)):
        h_len = min(total_len, max_len)
        if h_len == 0:
            continue
        if start is None:
            h_ids = np.asarray(seq.generated_ids[-h_len:])
        else:
            h_ids = np.asarray(seq.valid_ids[start + total_len - h_len:start + total_len])
        output[idx, -h_len:] = h_ids
    return output


def _get_num_ignore_eos(seqs: SeqList):
    """Get num ignore eos."""
    ret = [seq.sampling_param.min_new_tokens - seq.num_new_tokens for seq in seqs]
    return torch.tensor(ret)


class ARSamplingStrategy(SamplingStrategy):
    """Sampling strategy for autoregressive models."""

    def __init__(self, pad_token_id: int) -> None:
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
        random_seeds = [None] * batch_size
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
                top_k[idx] = max(0, param.top_k)
                top_p[idx] = param.top_p
                min_p[idx] = param.min_p
                random_offsets[idx] = seq.num_valid_ids
                response_formats[idx] = param.response_format
                if param.random_seed is None:
                    param.random_seed = int(np.random.randint(0xffffffff))
                random_seeds[idx] = param.random_seed & 0xffffffff

                bw = param.bad_words
                sw = param.stop_words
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
                # Equal-width rows may already contain -1 padding. Zero
                # remains a valid token, including when it is the EOS ID.
                ret = torch.tensor(bad_words, dtype=torch.long)
                return ret, ret >= 0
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

        temperature = None if all(t == 1.0 for t in temperature) else torch.tensor(temperature)

        bad_words, bad_mask = __get_bad_words(bad_words)
        stop_words, stop_mask = __get_bad_words(stop_words)

        has_greedy = 1 in top_k
        max_top_k = max(top_k)
        has_random_top_k = max_top_k > 1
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
        for ctx, seq in zip(session_ctx, seqs):
            if seq.sampling_param.response_format is None:
                continue
            raw_prefix = getattr(seq.sampling_param, 'internal_output_prefix_len', 0)
            if raw_prefix > 0:
                prefix_len = min(raw_prefix, seq.input_end_pos)
                start = seq.input_end_pos - prefix_len
                end = start + prefix_len + (1 if seq.num_new_tokens else 0)
                ids = np.asarray(seq.valid_ids[start:end])
            elif seq.num_new_tokens:
                ids = np.asarray(seq.generated_ids[:1])
            else:
                continue
            if len(ids):
                ctx['initial_token_ids'] = tuple(int(t) for t in ids)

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

        max_ignore_eos = max(0, max(seq.sampling_param.min_new_tokens - seq.num_new_tokens for seq in seqs))
        sampling_input = SamplingInputs(
            bad_words_all_valid=bad_mask is not None and bool(bad_mask.all()),
            has_ignore_eos=max_ignore_eos > 0,
            max_ignore_eos=max_ignore_eos,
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
            has_random_top_k=has_random_top_k,
            min_top_p=min_top_p,
            logits_processors=logits_processors,
            max_num_logprobs=max_num_logprobs,
            logprob_extra_token_ids=logprob_extra_token_ids,
            batch_size=batch_size,
            session_ctx=session_ctx,
            session_to_cleanup=session_to_cleanup,
            repetition_ngram_size=repetition_ngram_sizes,
            repetition_ngram_threshold=repetition_ngram_thresholds,
            max_repetition_ngram_size=max_repetition_ngram_size,
        )

        sampling_input.all_ids = _gather_all_ids(seqs, sampling_input)
        sampling_input.generated_ids_cpu = _gather_generated_ids(seqs, sampling_input)
        sampling_input.num_ignore_eos = _get_num_ignore_eos(seqs)
        return sampling_input

    def on_session_end(self, session_id: int):
        self.session_to_cleanup.append(session_id)
