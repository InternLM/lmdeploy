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
        from ..attention import V41AttentionBuildSpec
        from ..awq_modules import LinearW4A16BuildSpec
        from ..blockedf8_modules import V41GroupedWoABuildSpec
        from ..compressor import V41CompressorBuildSpec
        from ..dspark import DSparkOpsBuildSpec
        from ..embedding import EmbeddingBuildSpec
        from ..hc_prepost import HCPrePostBuildSpec
        from ..indexer import V41IndexerBuildSpec
        from ..linear import LinearBuildSpec
        from ..moe import SoftmaxTopKBuildSpec
        from ..moe_router import RouterGemmBuildSpec, RouterNoauxTCBuildSpec
        from ..multinomial_sampling import MultinomialSamplingBuildSpec
        from ..norm import LayerNormBuildSpec, RMSNormBuildSpec, RMSNormGatedBuildSpec
        from ..rejection_sampling import RejectionSamplingBuildSpec
        from ..rotary_embedding import RotaryEmbeddingBuildSpec
        from ..v41_engram import V41EngramOpsBuildSpec

        if isinstance(spec, V41AttentionBuildSpec):
            from .v41_attention import DefaultV41AttentionImpl
            return cast(ImplT, DefaultV41AttentionImpl(spec, deterministic=enable_deterministic))
        if isinstance(spec, V41CompressorBuildSpec):
            from .v41_compressor import DefaultV41CompressorImpl
            return cast(ImplT, DefaultV41CompressorImpl())
        if isinstance(spec, V41IndexerBuildSpec):
            from .v41_indexer import DefaultV41IndexerImpl
            return cast(ImplT, DefaultV41IndexerImpl(spec))
        if isinstance(spec, V41GroupedWoABuildSpec):
            from .blockedf8_modules import DefaultV41GroupedWoAImpl
            return cast(ImplT, DefaultV41GroupedWoAImpl())
        if isinstance(spec, V41EngramOpsBuildSpec):
            from .v41_engram import DefaultV41EngramOpsImpl
            return cast(ImplT, DefaultV41EngramOpsImpl())
        if isinstance(spec, DSparkOpsBuildSpec):
            from .dspark import DefaultDSparkOpsImpl
            return cast(ImplT, DefaultDSparkOpsImpl())
        if isinstance(spec, HCPrePostBuildSpec):
            from .hc_prepost import DefaultHCPrePostImpl
            return cast(ImplT, DefaultHCPrePostImpl(spec.hc_mult, spec.sinkhorn_iters, spec.eps))
        if isinstance(spec, SiluAndMulBuildSpec):
            from .activation import DefaultSiluAndMulImpl
            return cast(ImplT, DefaultSiluAndMulImpl(spec.inplace, spec.swiglu_limit))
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
