# Copyright (c) OpenMMLab. All rights reserved.
import torch

from lmdeploy.pytorch.config import DistConfig
from lmdeploy.pytorch.messages import SchedulerSequence

from ..ar.sampling import ARSamplingStrategy

SeqList = list[SchedulerSequence]


class ARSpecSamplingStrategy(ARSamplingStrategy):
    """Sampling strategy for AR with spec models."""

    def __init__(self, pad_token_id: int, num_spec_tokens: int, *, av_dist_config: DistConfig | None = None) -> None:
        super().__init__(pad_token_id)
        self.num_spec_tokens = num_spec_tokens
        self.av_dist_config = av_dist_config

    def make_sampling_inputs(self, seqs: SeqList):
        """Attach proposal identity and isolate all competing AV draws."""
        inputs = super().make_sampling_inputs(seqs)
        # Built on CPU with the sampling policy and transferred once, never a
        # GPU-to-host read or per-verification host copy.
        inputs.sequence_ids = torch.tensor([seq.seq_id for seq in seqs], dtype=torch.long)
        dist = self.av_dist_config
        if dist is not None and inputs.random_seeds is not None:
            # A peer's prefix can reveal a target draw from an earlier round.
            # Use both words of the Philox key for every AV sampler, including
            # prefill and rejection. Sequence IDs are local to a DP replica.
            request_ids = inputs.sequence_ids * dist.dp + dist.dp_rank + 1
            inputs.random_seeds |= request_ids << 32
        return inputs
