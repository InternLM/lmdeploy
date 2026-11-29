# Copyright (c) OpenMMLab. All rights reserved.
from ..residual_mlp import ResidualMLPImpl


class CudaResidualMLPImpl(ResidualMLPImpl):
    def __init__(self, *, concept_clock: bool = False):
        self.concept_clock = concept_clock

    def normalize_streams(self, streams, gain, block, *, grouped=True):
        """Apply the prepared scale independently to each packed input
        stream."""
        from lmdeploy.pytorch.kernels.cuda.residual_rms_norm import normalize_streams
        return normalize_streams(streams, gain, block, grouped=grouped)

    def normalize(self, hidden, weight, block):
        from lmdeploy.pytorch.kernels.cuda.residual_rms_norm import input_rms
        return input_rms(hidden, weight, block)

    def forward(self, attention, residual, attention_scale, post_scale, mlp_scale, fc1, fc2, block,
                prepared_scales=False):
        from lmdeploy.pytorch.kernels.cuda.residual_rms_norm import residual_mlp
        return residual_mlp(attention, residual, attention_scale, post_scale, mlp_scale, fc1, fc2, block,
                            prepared_scales, concept_clock=self.concept_clock)
