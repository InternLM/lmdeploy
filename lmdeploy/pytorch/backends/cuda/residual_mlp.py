# Copyright (c) OpenMMLab. All rights reserved.
from lmdeploy.pytorch.kernels.cuda.residual_rms_norm import input_rms, normalize_streams, residual_mlp

from ..residual_mlp import ResidualMLPImpl


class CudaResidualMLPImpl(ResidualMLPImpl):
    def normalize_streams(self, streams, gain, block, *, grouped=True):
        """Apply the prepared scale independently to each packed input
        stream."""
        return normalize_streams(streams, gain, block, grouped=grouped)

    def normalize(self, hidden, weight, block):
        return input_rms(hidden, weight, block)

    def forward(self, attention, residual, attention_scale, post_scale, mlp_scale, fc1, fc2, block,
                prepared_scales=False):
        return residual_mlp(attention, residual, attention_scale, post_scale, mlp_scale, fc1, fc2, block,
                            prepared_scales)
