# Copyright (c) OpenMMLab. All rights reserved.
from ..mla_projection import MLAProjectionImpl


class CudaMLAProjectionImpl(MLAProjectionImpl):
    def forward(self, query, key, positions, inv_freq, factor, rows, weights):
        from lmdeploy.pytorch.kernels.cuda.mla_projection import project_mla
        return project_mla(query, key, positions, inv_freq, factor, rows, weights)

    def output(self, hidden, weight, rows):
        from lmdeploy.pytorch.kernels.cuda.norm_linear import padded_linear
        return padded_linear(hidden, weight, rows)
