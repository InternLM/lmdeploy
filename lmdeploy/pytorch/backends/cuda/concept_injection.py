# Copyright (c) OpenMMLab. All rights reserved.
from lmdeploy.pytorch.kernels.cuda.concept_injection import inject_concept, inject_concept_add

from ..concept_injection import ConceptInjectionImpl


class CudaConceptInjectionImpl(ConceptInjectionImpl):
    def forward(self, hidden, weight, diagonal, *, prepared_scale: bool = False):
        return inject_concept(hidden, weight, diagonal, prepared_scale=prepared_scale)

    def forward_add(self, streams, hidden, weight, diagonal, *, prepared_scale: bool = False):
        return inject_concept_add(streams, hidden, weight, diagonal, prepared_scale=prepared_scale)
