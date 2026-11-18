# Copyright (c) OpenMMLab. All rights reserved.
from ..residual_mlp import ResidualMLPImpl


class CudaResidualMLPImpl(ResidualMLPImpl):
    def normalize(self, hidden, weight, block):
        from lmdeploy.pytorch.kernels.cuda.residual_rms_norm import input_rms
        return input_rms(hidden, weight, block)

    def forward(self, attention, residual, attention_scale, post_scale, mlp_scale, fc1, fc2, rows, block):
        from lmdeploy.pytorch.kernels.cuda.residual_rms_norm import residual_mlp
        return residual_mlp(attention, residual, attention_scale, post_scale, mlp_scale, fc1, fc2, rows, block)
