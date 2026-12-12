# Copyright (c) OpenMMLab. All rights reserved.
from functools import cache

import torch

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.ncp_sampling import NCPSamplingBuildSpec
from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor


@cache
def _sampler_for_backend(backend):
    return backend.build_op(NCPSamplingBuildSpec())


def _get_sampler():
    return _sampler_for_backend(get_backend())


class NCPLogitsProcessor(FusedLogitsProcessor):
    """Match the target vLLM-NCP V2 sampler in ordinary autoregressive
    decoding."""

    seed_bits = 64
    penalize_prompt = True
    raw_logprobs_dtype = torch.float32

    async def __call__(self, scores):
        if self.sampling_inputs.max_top_k != 1 or self.sampling_inputs.repetition_penalty is not None:
            scores = scores.float()
        return await super().__call__(scores)

    @staticmethod
    def _apply_repetition_penalty(scores, input_ids, penalty):
        # Gather before writing so a token shared by the prompt and the
        # continuation is penalized just once. Match V2's FP32 scale order.
        values = scores.gather(1, input_ids)
        scale = penalty.float()[:, None]
        values *= torch.where(values > 0, scale.reciprocal(), scale)
        return scores.scatter_(1, input_ids, values)

    @staticmethod
    def _apply_temperature(scores, temperature):
        return _get_sampler().apply_temperature(scores, temperature)

    @torch.inference_mode()
    def sampling(self, logits):
        inputs = self.sampling_inputs
        if inputs.max_top_k == 1:
            return logits.argmax(-1)

        sampler = _get_sampler()
        k = inputs.top_k
        vocab = logits.size(-1)
        if k is not None:
            k = torch.where(k > 0, k.clamp(max=vocab), vocab)
        elif inputs.max_top_k > 0:
            k = torch.full_like(inputs.random_seeds,
                                min(inputs.max_top_k, vocab))
        greedy_ids = logits.argmax(-1) if inputs.has_greedy else None
        if inputs.min_p is not None:
            threshold = logits.amax(
                -1, keepdim=True) + inputs.min_p[:, None].log()
            logits = logits.masked_fill(logits < threshold, -float('inf'))
        scores = sampler.filter_top_k_top_p(logits, k, inputs.top_p)
        ids = sampler.sample_gumbel(scores, inputs.random_seeds,
                                    inputs.random_offsets)
        if greedy_ids is not None:
            ids = torch.where(k == 1, greedy_ids, ids)
        return ids
