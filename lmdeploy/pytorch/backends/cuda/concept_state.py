# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA pooling and publication of per-request concept state."""
import triton
from torch import Tensor

from lmdeploy.pytorch.kernels.cuda.concept_state import (
    add_indexed_rows,
    align_rows,
    pool_rows,
    update_carry,
    update_latest,
)
from lmdeploy.pytorch.kernels.cuda.packed_linear import packed_linear

from ..concept_state import ConceptState, ConceptStateImpl, ConceptStateMetadata


class CudaConceptStateImpl(ConceptStateImpl):
    def add_rows(self, streams, delta, indices):
        if indices is None or not delta.is_cuda:
            return super().add_rows(streams, delta, indices)
        return add_indexed_rows(streams, delta, indices)

    def project_heads(self, hidden: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
        if not hidden.is_cuda:
            return super().project_heads(hidden, weight, bias)
        return packed_linear(hidden, weight, bias)

    def pool(self, hidden: Tensor, sources: tuple[Tensor, ...], state: ConceptState,
             metadata: ConceptStateMetadata) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Pool hidden and every Encoder source before replacing their
        carries."""
        inputs = tuple(value.contiguous() for value in (hidden, *sources))
        bank = state.encoder_bank_pool
        carries = (state.encoder_pool, *(bank.select(2, i) for i in range(len(sources))))
        width = hidden.shape[-1]
        outputs = tuple(hidden.new_empty((len(metadata.pool_slots), width)) for _ in inputs)
        strides = tuple((value.stride(0), value.stride(1)) for value in carries)
        if len(metadata.pool_slots):
            pool_rows[(len(metadata.pool_slots), triton.cdiv(width, 256))](
                inputs, carries, outputs, metadata.pool_rows, metadata.pool_slots, width, strides, 256)
        if len(metadata.carry_slots):
            update_carry[(len(metadata.carry_slots), 3, triton.cdiv(width, 256))](
                inputs, carries, metadata.carry_rows, metadata.carry_slots, width, strides, 256)
        return outputs[0], outputs[1:]

    def align(self, concepts: Tensor, sources: tuple[Tensor, ...], state: ConceptState,
              metadata: ConceptStateMetadata) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Read old latest and new concept positions, then publish the new
        latest."""
        inputs = tuple(value.contiguous() for value in (concepts, *sources))
        bank = state.latest_predictor_bank
        latest = (state.latest_concept, *(bank.select(1, i) for i in range(len(sources))))
        width = concepts.shape[-1]
        outputs = tuple(concepts.new_empty((len(metadata.aligned_rows), width)) for _ in inputs)
        strides = tuple(value.stride(0) for value in latest)
        if len(metadata.aligned_rows):
            align_rows[(len(metadata.aligned_rows), triton.cdiv(width, 256))](
                inputs, latest, outputs, metadata.aligned_rows, width, strides, 256)
        if len(metadata.latest_slots):
            update_latest[(len(metadata.latest_slots), triton.cdiv(width, 256))](
                inputs, latest, metadata.last_rows, metadata.latest_slots, width, strides, 256)
        return outputs[0], outputs[1:]
