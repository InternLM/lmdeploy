# Copyright (c) OpenMMLab. All rights reserved.
"""Backend-dispatched pooling and causal state publication."""
from torch import Tensor

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.concept_state import ConceptState, ConceptStateBuildSpec, ConceptStateMetadata
from lmdeploy.pytorch.models.patch import get_build_model_context


class ConceptStateOperator:
    """Apply the ConceptStateImpl contract to borrowed framework state
    views."""

    def __init__(self):
        self.impl = get_backend().build_op(ConceptStateBuildSpec(),
            enable_deterministic=get_build_model_context().enable_deterministic)

    def add_rows(self, streams, delta, indices=None):
        return self.impl.add_rows(streams, delta, indices)

    def project_heads(self, hidden: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
        return self.impl.project_heads(hidden, weight, bias)

    def pool(self, hidden: Tensor, sources: tuple[Tensor, ...], state: ConceptState,
             metadata: ConceptStateMetadata) -> tuple[Tensor, tuple[Tensor, ...]]:
        return self.impl.pool(hidden, sources, state, metadata)

    def align(self, concepts: Tensor, sources: tuple[Tensor, ...], state: ConceptState,
              metadata: ConceptStateMetadata) -> tuple[Tensor, tuple[Tensor, ...]]:
        return self.impl.align(concepts, sources, state, metadata)
