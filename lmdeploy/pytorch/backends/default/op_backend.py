# Copyright (c) OpenMMLab. All rights reserved.

from typing import cast

import torch

from ..base import BuildSpec, ImplT, OpsBackend


class DefaultOpsBackend(OpsBackend):

    @staticmethod
    def get_name() -> str:
        return 'default'

    @classmethod
    def build_op(cls, spec: BuildSpec[ImplT], *, enable_deterministic: bool = False) -> ImplT:
        """Build a typed operator implementation."""
        from ..activation import GeluAndMulBuildSpec, SiluAndMulBuildSpec
        from ..apply_rotary_emb import ApplyRotaryEmbBuildSpec
        from ..awq_modules import LinearW4A16BuildSpec
        from ..concept_injection import ConceptInjectionBuildSpec
        from ..concept_state import ConceptStateBuildSpec
        from ..embedding import EmbeddingBuildSpec
        from ..gated_delta_chunk import GatedDeltaChunkBuildSpec
        from ..linear import LinearBuildSpec
        from ..mla_projection import MLAProjectionBuildSpec
        from ..moe import SoftmaxTopKBuildSpec
        from ..moe_router import RouterGemmBuildSpec, RouterNoauxTCBuildSpec
        from ..mudd import CrossMuddBuildSpec, SelfMuddBuildSpec
        from ..multinomial_sampling import MultinomialSamplingBuildSpec
        from ..ncp_sampling import NCPSamplingBuildSpec
        from ..norm import LayerNormBuildSpec, RMSNormBuildSpec, RMSNormGatedBuildSpec
        from ..rejection_sampling import RejectionSamplingBuildSpec
        from ..residual_mlp import ResidualMLPBuildSpec
        from ..rotary_embedding import RotaryEmbeddingBuildSpec
        if isinstance(spec, SiluAndMulBuildSpec):
            from .activation import DefaultSiluAndMulImpl
            return cast(ImplT, DefaultSiluAndMulImpl(spec.inplace))
        if isinstance(spec, GeluAndMulBuildSpec):
            from .activation import DefaultGeluAndMulImpl
            return cast(ImplT, DefaultGeluAndMulImpl(spec.approximate))
        if isinstance(spec, RotaryEmbeddingBuildSpec):
            from .rotary_embedding import _build_rotary_embedding
            return cast(ImplT, _build_rotary_embedding(spec))
        if isinstance(spec, ApplyRotaryEmbBuildSpec):
            from .apply_rotary_emb import DefaultApplyRotaryEmbImpl
            return cast(ImplT, DefaultApplyRotaryEmbImpl(enable_fp32_compute=spec.enable_fp32_compute))
        if isinstance(spec, RMSNormBuildSpec):
            from .norm import DefaultRMSNormImpl
            return cast(ImplT, DefaultRMSNormImpl(spec.hidden_size, spec.eps))
        if isinstance(spec, RMSNormGatedBuildSpec):
            from .norm import DefaultRMSNormGatedImpl
            return cast(ImplT, DefaultRMSNormGatedImpl(spec.hidden_size, spec.eps, spec.activation))
        if isinstance(spec, LayerNormBuildSpec):
            from .norm import DefaultLayerNormImpl
            return cast(ImplT, DefaultLayerNormImpl(spec.normalized_shape, spec.eps))
        if isinstance(spec, MultinomialSamplingBuildSpec):
            from .multinomial_sampling import DefaultMultinomialSamplingImpl
            return cast(ImplT, DefaultMultinomialSamplingImpl())
        if isinstance(spec, RejectionSamplingBuildSpec):
            from .rejection_sampling import DefaultRejectionSamplingImpl
            return cast(ImplT, DefaultRejectionSamplingImpl())
        if isinstance(spec, SoftmaxTopKBuildSpec):
            from .moe import DefaultSoftmaxTopKImpl
            return cast(ImplT, DefaultSoftmaxTopKImpl(spec.top_k, spec.dim, n_groups=spec.n_groups))
        if isinstance(spec, EmbeddingBuildSpec):
            from .embedding import DefaultEmbeddingImpl
            return cast(ImplT, DefaultEmbeddingImpl(spec.start_index, spec.end_index))
        if isinstance(spec, RouterGemmBuildSpec):
            from .moe_router import DefaultRouterGemmImpl
            return cast(ImplT, DefaultRouterGemmImpl(out_dtype=spec.output_dtype))
        if isinstance(spec, RouterNoauxTCBuildSpec):
            from .moe_router import DefaultRouterNoauxTCImpl
            return cast(
                ImplT,
                DefaultRouterNoauxTCImpl(
                    scoring_func=spec.scoring_func,
                    top_k=spec.top_k,
                    n_group=spec.n_group,
                    topk_group=spec.top_k_group,
                    n_routed_experts=spec.n_routed_experts,
                    routed_scaling_factor=spec.routed_scaling_factor,
                    renormalize=spec.renormalize,
                    router_n_groups=spec.router_n_groups,
                ),
            )
        if isinstance(spec, LinearW4A16BuildSpec):
            from .awq_modules import DefaultLinearW4A16Impl
            return cast(
                ImplT,
                DefaultLinearW4A16Impl(
                    spec.in_features,
                    spec.out_features,
                    spec.w_bit,
                    spec.group_size,
                ),
            )
        if isinstance(spec, LinearBuildSpec):
            from .linear import DefaultLinearImpl
            return cast(ImplT, DefaultLinearImpl())
        if isinstance(spec, ConceptInjectionBuildSpec):
            from .concept_injection import DefaultConceptInjectionImpl
            return cast(ImplT, DefaultConceptInjectionImpl())
        if isinstance(spec, ConceptStateBuildSpec):
            from .concept_state import DefaultConceptStateImpl
            return cast(ImplT, DefaultConceptStateImpl())
        if isinstance(spec, ResidualMLPBuildSpec):
            from .residual_mlp import DefaultResidualMLPImpl
            return cast(ImplT, DefaultResidualMLPImpl())
        if isinstance(spec, SelfMuddBuildSpec):
            from .mudd import DefaultSelfMuddImpl
            return cast(ImplT, DefaultSelfMuddImpl(spec))
        if isinstance(spec, CrossMuddBuildSpec):
            from .mudd import DefaultCrossMuddImpl
            return cast(ImplT, DefaultCrossMuddImpl(spec))
        if isinstance(spec, MLAProjectionBuildSpec):
            from .mla_projection import DefaultMLAProjectionImpl
            return cast(ImplT, DefaultMLAProjectionImpl())
        if isinstance(spec, GatedDeltaChunkBuildSpec):
            from .gated_delta_chunk import DefaultGatedDeltaChunkImpl
            return cast(ImplT, DefaultGatedDeltaChunkImpl(spec))
        if isinstance(spec, NCPSamplingBuildSpec):
            from .ncp_sampling import DefaultNCPSamplingImpl
            return cast(ImplT, DefaultNCPSamplingImpl())
        spec_name = type(spec).__name__
        raise RuntimeError(f'Build spec {spec_name} is not supported by {cls.get_name()} backend.')

    @staticmethod
    def get_k_block_shape(
        block_size: int,
        num_heads: int,
        head_size: int,
        dtype: torch.dtype,
    ) -> tuple[int, ...]:
        """Get block shape of k."""
        return (
            block_size,
            num_heads,
            head_size,
        )

    @staticmethod
    def get_v_block_shape(
        block_size: int,
        num_heads: int,
        head_size: int,
        dtype: torch.dtype,
    ) -> tuple[int, ...]:
        """Get block shape of v."""
        return (
            block_size,
            num_heads,
            head_size,
        )

    @classmethod
    def get_cache_backend(cls):
        """Get the default cache backend provider."""
        from .cache import DefaultCacheBackend
        return DefaultCacheBackend

    @staticmethod
    def init():
        pass

    @staticmethod
    def ccl_backend() -> str:
        return 'nccl'
