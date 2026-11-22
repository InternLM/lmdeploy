# Copyright (c) OpenMMLab. All rights reserved.
from ..mla_projection import MLAProjectionImpl


class CudaMLAProjectionImpl(MLAProjectionImpl):
    def forward(self, query, key, positions, inv_freq, factor, weights):
        from lmdeploy.pytorch.kernels.cuda.mla_projection import project_mla
        return project_mla(query, key, positions, inv_freq, factor, weights)

    def project_output(self, hidden, weight):
        from lmdeploy.pytorch.kernels.cuda.packed_linear import packed_linear
        return packed_linear(hidden, weight)
