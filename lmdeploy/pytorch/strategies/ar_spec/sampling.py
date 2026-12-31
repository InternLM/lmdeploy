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
        self._av_streams: dict[int, dict[int, int]] = {}
        self._next_stream = 0

    def _av_stream(self, seq: SchedulerSequence) -> int:
        """Keep a sequence's stream across chunking, preemption and
        rebatching."""
        streams = self._av_streams.setdefault(seq.session.session_id, {})
        if seq.seq_id not in streams:
            dist = self.av_dist_config
            stream = self._next_stream * dist.dp + dist.dp_rank + 1
            if stream > 0xffffffff:
                raise RuntimeError('AV request RNG streams exhausted; restart the engine before reusing streams.')
            streams[seq.seq_id] = stream
            self._next_stream += 1
        return streams[seq.seq_id]

    def on_session_end(self, session_id: int):
        super().on_session_end(session_id)
        self._av_streams.pop(session_id, None)
        # The estimator and measured costs outlive sessions. Their feedback
        # can reveal a previous draw, so an idle engine must not recycle keys.

    def make_sampling_inputs(self, seqs: SeqList):
        """Attach proposal identity and isolate all competing AV draws."""
        inputs = super().make_sampling_inputs(seqs)
        # Built on CPU with the sampling policy and transferred once, never a
        # GPU-to-host read or per-verification host copy.
        inputs.sequence_ids = torch.tensor([seq.seq_id for seq in seqs], dtype=torch.long)
        if self.av_dist_config is not None and inputs.random_seeds is not None:
            # A peer's prefix may reveal an earlier target draw. Separate
            # all sampling stages, without keying on a lifetime sequence ID.
            streams = torch.tensor([self._av_stream(seq) for seq in seqs], dtype=torch.long)
            inputs.random_seeds |= streams << 32
        return inputs
