# Copyright (c) OpenMMLab. All rights reserved.
import torch

from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor


class NCPLogitsProcessor(FusedLogitsProcessor):
    """Match the CUDA vLLM-NCP V2 target sampler in ordinary autoregressive
    decoding."""

    seed_bits = 64
    raw_logprobs_dtype = torch.float32

    async def __call__(self, scores):
        if self.sampling_inputs.max_top_k != 1:
            scores = scores.float()
        return await super().__call__(scores)

    @staticmethod
    def _apply_temperature(scores, temperature):
        from lmdeploy.pytorch.kernels.cuda.ncp.sampling import apply_temperature

        return apply_temperature(scores, temperature)

    @torch.inference_mode()
    def sampling(self, logits):
        inputs = self.sampling_inputs
        if inputs.max_top_k == 1:
            return logits.argmax(-1)

        from lmdeploy.pytorch.kernels.cuda.ncp.sampling import filter_top_k_top_p, sample_gumbel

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
        scores = filter_top_k_top_p(logits, k, inputs.top_p)
        ids = sample_gumbel(scores, inputs.random_seeds, inputs.random_offsets)
        if greedy_ids is not None:
            ids = torch.where(k == 1, greedy_ids, ids)
        return ids
