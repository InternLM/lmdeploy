# Copyright (c) OpenMMLab. All rights reserved.
from ..concept_injection import ConceptInjectionImpl


class CudaConceptInjectionImpl(ConceptInjectionImpl):
    def forward(self, hidden, weight, diagonal):
        from lmdeploy.pytorch.kernels.cuda.concept_injection import inject_concept
        return inject_concept(hidden, weight, diagonal)
