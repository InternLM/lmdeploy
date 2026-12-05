# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA pooling and publication of per-request concept state."""
from torch import Tensor

from ..concept_state import ConceptState, ConceptStateImpl, ConceptStateMetadata


class CudaConceptStateImpl(ConceptStateImpl):
    def add_rows(self, streams, delta, indices):
        if indices is None or not delta.is_cuda:
            return super().add_rows(streams, delta, indices)
        from lmdeploy.pytorch.kernels.cuda import concept_state as _concept_state
        return _concept_state.add_indexed_rows(streams, delta, indices)

    def project_heads(self, hidden: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
        if not hidden.is_cuda:
            return super().project_heads(hidden, weight, bias)
        from lmdeploy.pytorch.kernels.cuda import packed_linear as _packed_linear
        return _packed_linear.packed_linear(hidden, weight, bias)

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
        if len(metadata.pool_slots) or len(metadata.carry_slots):
            import triton

            from lmdeploy.pytorch.kernels.cuda import concept_state as _concept_state
            if len(metadata.pool_slots):
                _concept_state.pool_rows[(len(metadata.pool_slots), triton.cdiv(width, 256))](
                    inputs, carries, outputs, metadata.pool_rows, metadata.pool_slots, width, strides, 256)
            if len(metadata.carry_slots):
                _concept_state.update_carry[(len(metadata.carry_slots), 3, triton.cdiv(width, 256))](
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
        if len(metadata.aligned_rows) or len(metadata.latest_slots):
            import triton

            from lmdeploy.pytorch.kernels.cuda import concept_state as _concept_state
            if len(metadata.aligned_rows):
                _concept_state.align_rows[(len(metadata.aligned_rows), triton.cdiv(width, 256))](
                    inputs, latest, outputs, metadata.aligned_rows, width, strides, 256)
            if len(metadata.latest_slots):
                _concept_state.update_latest[(len(metadata.latest_slots), triton.cdiv(width, 256))](
                    inputs, latest, metadata.last_rows, metadata.latest_slots, width, strides, 256)
        return outputs[0], outputs[1:]
