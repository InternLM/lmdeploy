# Copyright (c) OpenMMLab. All rights reserved.
from ..concept_injection import ConceptInjectionImpl


class CudaConceptInjectionImpl(ConceptInjectionImpl):
    def forward(self, hidden, weight, diagonal, *, prepared_scale: bool = False):
        from lmdeploy.pytorch.kernels.cuda import concept_injection as _concept_injection
        return _concept_injection.inject_concept(hidden, weight, diagonal, prepared_scale=prepared_scale)

    def forward_add(self, streams, hidden, weight, diagonal, *, prepared_scale: bool = False):
        from lmdeploy.pytorch.kernels.cuda import concept_injection as _concept_injection
        return _concept_injection.inject_concept_add(
            streams, hidden, weight, diagonal, prepared_scale=prepared_scale)
