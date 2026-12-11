# Copyright (c) OpenMMLab. All rights reserved.
import torch

from lmdeploy.pytorch.messages import SchedulerSequence

from ..ar.sampling import ARSamplingStrategy

SeqList = list[SchedulerSequence]


class ARSpecSamplingStrategy(ARSamplingStrategy):
    """Sampling strategy for AR with spec models."""

    def __init__(self, pad_token_id: int, num_spec_tokens: int) -> None:
        super().__init__(pad_token_id)
        self.num_spec_tokens = num_spec_tokens

    def make_sampling_inputs(self, seqs: SeqList):
        """Attach CPU-built sequence IDs to the sampling inputs for proposal
        identity checks."""
        inputs = super().make_sampling_inputs(seqs)
        # Built on CPU with the sampling policy and transferred once, never a
        # GPU-to-host read or per-verification host copy.
        inputs.sequence_ids = torch.tensor([seq.seq_id for seq in seqs], dtype=torch.long)
        return inputs
