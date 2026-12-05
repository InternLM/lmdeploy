# Copyright (c) OpenMMLab. All rights reserved.
from ..residual_mlp import ResidualMLPImpl


class CudaResidualMLPImpl(ResidualMLPImpl):
    def normalize_streams(self, streams, gain, block, *, grouped=True):
        """Apply the prepared scale independently to each packed input
        stream."""
        from lmdeploy.pytorch.kernels.cuda import residual_rms_norm as _residual_rms_norm
        return _residual_rms_norm.normalize_streams(streams, gain, block, grouped=grouped)

    def normalize(self, hidden, weight, block):
        from lmdeploy.pytorch.kernels.cuda import residual_rms_norm as _residual_rms_norm
        return _residual_rms_norm.input_rms(hidden, weight, block)

    def forward(self, attention, residual, attention_scale, post_scale, mlp_scale, fc1, fc2, block,
                prepared_scales=False):
        from lmdeploy.pytorch.kernels.cuda import residual_rms_norm as _residual_rms_norm
        return _residual_rms_norm.residual_mlp(
            attention, residual, attention_scale, post_scale, mlp_scale, fc1, fc2, block, prepared_scales)
