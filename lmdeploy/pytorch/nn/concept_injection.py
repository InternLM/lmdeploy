# Copyright (c) OpenMMLab. All rights reserved.
from torch import Tensor

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.concept_injection import ConceptInjectionBuildSpec
from lmdeploy.pytorch.models.patch import get_build_model_context


class ConceptInjection:
    def __init__(self):
        self.impl = get_backend().build_op(
            ConceptInjectionBuildSpec(), enable_deterministic=get_build_model_context().enable_deterministic)

    def prepare_weights(self, weight: Tensor, diagonal: Tensor, *, prepared_scale: bool = False) -> None:
        self.impl.prepare_weights(weight, diagonal, prepared_scale=prepared_scale)

    def __call__(self, hidden: Tensor, weight: Tensor, diagonal: Tensor, *,
                 prepared_scale: bool = False) -> Tensor:
        return self.impl.forward(hidden, weight, diagonal, prepared_scale=prepared_scale)

    def add_into(self, streams: tuple[Tensor, ...], hidden: Tensor, weight: Tensor, diagonal: Tensor, *,
                 prepared_scale: bool = False) -> tuple[Tensor, ...]:
        return self.impl.forward_add(streams, hidden, weight, diagonal, prepared_scale=prepared_scale)
