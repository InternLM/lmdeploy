# Copyright (c) OpenMMLab. All rights reserved.
"""Pooling and causal alignment over framework-owned request state."""
from abc import ABC, abstractmethod
from dataclasses import dataclass

from torch import Tensor
from torch.nn import functional as F

from .base import BuildSpec


@dataclass(frozen=True)
class ConceptStateMetadata:
    """Contiguous int64 indices on the same device as the state and rows.

    Let T be new text rows, C complete concept groups, R text requests and U requests with a new concept. pool_rows [C,
    4] selects new text rows (>=0) or carry rows (-1/-2/-3); pool_slots [C] supplies their request slots. carry_rows [R,
    3] and carry_slots [R] replace the unpooled tails: -4 clears an unused entry; other negative entries retain that
    same carry row. aligned_rows selects a new concept row (>=0), or old latest from slot s via -s-1. last_rows [U] and
    latest_slots [U] publish each new latest.

    Carry/latest destination slots must be distinct within each update, valid nonzero framework slots. The caller
    guarantees all row bounds and causal choices. Index values are not copied to CPU or validated in the hot path.
    """
    pool_rows: Tensor
    pool_slots: Tensor
    carry_rows: Tensor
    carry_slots: Tensor
    aligned_rows: Tensor
    last_rows: Tensor
    latest_slots: Tensor
    # For indexed prefill, aligned_rows describes each distinct source once;
    # text_to_concept maps each packed text row to that compact result.
    text_to_concept: Tensor | None = None


@dataclass(frozen=True)
class ConceptState:
    """Borrowed state views; the framework owns allocation, reset and release.

    For N slots, width D, E Encoder sources and P Predictor sources, shapes are [N, 3, D], [N, 3, E, D], [N, D] and [N,
    P, D], respectively. N includes reserved slot 0. CUDA NCP uses BF16; all views share the input device and have
    contiguous hidden dimensions. Selected bank views may be strided. Frozen fields prevent rebinding, not in-place
    tensor updates by the ops.
    """
    encoder_pool: Tensor
    encoder_bank_pool: Tensor
    latest_concept: Tensor
    latest_predictor_bank: Tensor


class ConceptStateImpl(ABC):
    """Pool four text rows, then align and publish completed concept rows."""

    def add_rows(self, streams, delta, indices):
        """Add a shared concept delta to each stream, preserving BF16
        addition."""
        if indices is not None:
            delta = delta.index_select(0, indices)
        return tuple(stream + delta for stream in streams)

    def project_heads(self, hidden: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
        """Project completed concept rows and add the head bias before BF16
        rounding."""
        return F.linear(hidden, weight, bias)

    @abstractmethod
    def pool(self, hidden: Tensor, sources: tuple[Tensor, ...], state: ConceptState,
             metadata: ConceptStateMetadata) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Read hidden [T, D] and E source tensors [T, D], returning [C, D].

        The result contains pooled hidden and E pooled sources, with matching dtype/device and storage independent of
        inputs/state. Reduce each ordered group of four in FP32, then cast to the input dtype. Read old carries before
        updating encoder_pool and encoder_bank_pool in place at carry_slots. All other state slots and both latest
        tensors stay untouched. C=0 is valid and may still update incomplete carries.
        """
        raise NotImplementedError

    @abstractmethod
    def align(self, concepts: Tensor, sources: tuple[Tensor, ...], state: ConceptState,
              metadata: ConceptStateMetadata) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Read concepts and P sources [C, D]. Return one row per entry in
        aligned_rows.

        Return aligned concepts and P aligned sources in the input dtype/device with independent storage. Read old
        latest values before publishing new ones in place at latest_slots; other slots and both carry tensors stay
        untouched. C=0 is valid: output then reads existing latest state only. Inputs must not alias writable state. The
        two operations follow the caller's CUDA stream; reuse or release state only after its consumers.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class ConceptStateBuildSpec(BuildSpec[ConceptStateImpl]):
    """Construct four-row pooling and causal concept-state operators."""
