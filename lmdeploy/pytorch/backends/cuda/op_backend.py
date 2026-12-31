# Copyright (c) OpenMMLab. All rights reserved.

import contextlib
from typing import cast

import torch

from lmdeploy.pytorch.config import BackendConfig, CacheConfig, ModelConfig
from lmdeploy.pytorch.model_inputs import get_step_ctx_manager
from lmdeploy.utils import get_logger

from ..base import BuildSpec, ImplT
from ..default import DefaultOpsBackend

logger = get_logger('lmdeploy')


class CudaOpsBackend(DefaultOpsBackend):
    """Cuda layer backend."""

    @staticmethod
    def get_name() -> str:
        """Backend name."""
        return 'cuda'

    @classmethod
    def get_cache_backend(cls):
        """Get CUDA cache layouts and local primitives."""
        from .cache import CudaCacheBackend
        return CudaCacheBackend

    @classmethod
    def build_op(cls, spec: BuildSpec[ImplT], *, enable_deterministic: bool = False) -> ImplT:
        """Build a typed CUDA operator implementation."""
        from ..activation import SiluAndMulBuildSpec
        from ..apply_rotary_emb import ApplyRotaryEmbBuildSpec
        from ..attention import PagedAttentionBuildSpec, V4AttentionBuildSpec, V41AttentionBuildSpec
        from ..awq_modules import LinearW4A16BuildSpec
        from ..blockedf8_modules import LinearBlockedF8BuildSpec, V41GroupedWoABuildSpec
        from ..causal_conv1d import CausalConv1dBuildSpec
        from ..compressor import V4CompressorBuildSpec, V41CompressorBuildSpec
        from ..flash_attention import FlashAttentionBuildSpec
        from ..gated_delta_rule import GatedDeltaMetaBuildSpec, GatedDeltaRuleBuildSpec
        from ..gated_residual import GatedResidualBuildSpec
        from ..hc_prepost import HCPrePostBuildSpec
        from ..indexer import V4IndexerBuildSpec, V41IndexerBuildSpec
        from ..kda import KdaBuildSpec
        from ..linear import LinearBuildSpec
        from ..lora import LoRABuildSpec
        from ..moe import (
            FusedMoEBlockedF8BuildSpec,
            FusedMoEBuildSpec,
            FusedMoEStaticF8BuildSpec,
            FusedMoEV4FP4BuildSpec,
            FusedMoEW4A16BuildSpec,
            FusedMoEW8A8BuildSpec,
            SharedMoECombineBuildSpec,
            SoftmaxTopKBuildSpec,
        )
        from ..moe_router import RouterGemmBuildSpec, RouterNoauxTCBuildSpec
        from ..multinomial_sampling import MultinomialSamplingBuildSpec
        from ..norm import RMSNormBuildSpec, RMSNormGatedBuildSpec
        from ..nsa import NSAIndexFP8BuildSpec
        from ..ple import PLEBuildSpec
        from ..qmodules import LinearW8A8BuildSpec, RMSNormW8A8BuildSpec
        from ..qsa import QSAAttentionBuildSpec
        from ..rejection_sampling import RejectionSamplingBuildSpec
        from ..static_fp8_modules import LinearStaticF8BuildSpec
        from ..v41_engram import V41EngramOpsBuildSpec

        if isinstance(spec, V41AttentionBuildSpec):
            from .attention.v41 import CudaV41AttentionImpl
            return cast(
                ImplT,
                CudaV41AttentionImpl(
                    head_dim=spec.head_dim,
                    scale=spec.scale,
                    window_size=spec.window_size,
                    compress_ratio=spec.compress_ratio,
                    deterministic=bool(spec.deterministic or enable_deterministic),
                ),
            )
        if isinstance(spec, V41CompressorBuildSpec):
            from .v41_compressor import CudaV41CompressorImpl
            return cast(ImplT, CudaV41CompressorImpl())
        if isinstance(spec, V41IndexerBuildSpec):
            from .v41_indexer import CudaV41IndexerImpl
            return cast(ImplT, CudaV41IndexerImpl(spec))
        if isinstance(spec, V41GroupedWoABuildSpec):
            from .blockedf8_modules import CudaV41GroupedWoAImpl
            return cast(ImplT, CudaV41GroupedWoAImpl(spec.num_groups, enable_deterministic))
        if isinstance(spec, V41EngramOpsBuildSpec):
            from .v41_engram import CudaV41EngramOpsImpl
            return cast(ImplT, CudaV41EngramOpsImpl())
        if isinstance(spec, SiluAndMulBuildSpec):
            from .activation import TritonSiluAndMulImpl
            return cast(ImplT, TritonSiluAndMulImpl(spec.inplace, spec.swiglu_limit, enable_deterministic))
        if isinstance(spec, KdaBuildSpec):
            from .kda import CudaKdaImpl
            return cast(ImplT, CudaKdaImpl(indexed_state=spec.indexed_state))
        if isinstance(spec, ApplyRotaryEmbBuildSpec):
            from .apply_rotary_emb import TritonApplyRotaryEmbImpl
            return cast(ImplT, TritonApplyRotaryEmbImpl(enable_fp32_compute=spec.enable_fp32_compute))
        if isinstance(spec, RMSNormBuildSpec):
            from .norm import TritonRMSNormImpl
            return cast(
                ImplT,
                TritonRMSNormImpl(
                    spec.hidden_size,
                    spec.eps,
                    num_groups=spec.num_groups,
                    variant=spec.variant,
                    unfolded_offset=spec.unfolded_offset,
                ),
            )
        if isinstance(spec, RMSNormGatedBuildSpec):
            from .norm import CudaRMSNormGatedImpl
            return cast(ImplT, CudaRMSNormGatedImpl(spec.hidden_size, spec.eps, spec.activation))
        if isinstance(spec, RMSNormW8A8BuildSpec):
            from .qmodules import TritonRMSNormW8A8Impl
            return cast(ImplT, TritonRMSNormW8A8Impl(spec.hidden_size, spec.eps, spec.quant_dtype))
        if isinstance(spec, MultinomialSamplingBuildSpec):
            from .multinomial_sampling import TritonMultinomialSamplingImpl
            return cast(ImplT, TritonMultinomialSamplingImpl())
        if isinstance(spec, RejectionSamplingBuildSpec):
            from .rejection_sampling import CudaRejectionSamplingImpl
            return cast(ImplT, CudaRejectionSamplingImpl())
        if isinstance(spec, NSAIndexFP8BuildSpec):
            from .nsa import TritonNSAIndexFP8Impl
            return cast(
                ImplT,
                TritonNSAIndexFP8Impl(
                    spec.top_k,
                    spec.softmax_scale,
                    spec.block_size,
                    spec.fill,
                    allow_short_prefill_scoring_skip=spec.allow_short_prefill_scoring_skip,
                ),
            )
        if isinstance(spec, V4AttentionBuildSpec):
            from .attention.v4 import TritonV4AttentionImpl
            return cast(
                ImplT,
                TritonV4AttentionImpl(spec.head_dim, spec.scale, spec.window_size, spec.compress_ratio),
            )
        if isinstance(spec, V4IndexerBuildSpec):
            from .v4_indexer import TritonV4IndexerImpl
            return cast(
                ImplT,
                TritonV4IndexerImpl(
                    spec.index_top_k,
                    spec.compress_ratio,
                    spec.num_heads,
                    spec.head_dim,
                ),
            )
        if isinstance(spec, V4CompressorBuildSpec):
            from .v4_compressor import TritonV4CompressorImpl
            return cast(
                ImplT,
                TritonV4CompressorImpl(
                    spec.compress_ratio,
                    spec.overlap,
                    spec.head_dim,
                    spec.is_indexer,
                ),
            )
        if isinstance(spec, HCPrePostBuildSpec):
            from .hc_prepost import TritonHCPrePostImpl
            return cast(ImplT, TritonHCPrePostImpl(spec.hc_mult, spec.sinkhorn_iters, spec.eps, enable_deterministic))
        if isinstance(spec, RouterGemmBuildSpec):
            from .moe_router import CudaRouterGemmImpl
            return cast(ImplT, CudaRouterGemmImpl(out_dtype=spec.output_dtype))
        if isinstance(spec, RouterNoauxTCBuildSpec):
            from .moe_router import TritonRouterNoauxTCImpl
            return cast(
                ImplT,
                TritonRouterNoauxTCImpl(
                    scoring_func=spec.scoring_func,
                    top_k=spec.top_k,
                    n_group=spec.n_group,
                    topk_group=spec.top_k_group,
                    n_routed_experts=spec.n_routed_experts,
                    routed_scaling_factor=spec.routed_scaling_factor,
                    renormalize=spec.renormalize,
                    router_n_groups=spec.router_n_groups,
                    enable_deterministic=enable_deterministic,
                ),
            )
        if isinstance(spec, CausalConv1dBuildSpec):
            from .causal_conv1d import _build_causal_conv1d
            return cast(ImplT, _build_causal_conv1d(indexed_state=spec.indexed_state))
        if isinstance(spec, GatedDeltaMetaBuildSpec):
            from .gated_delta_rule import CudaGatedDeltaMetaImpl
            return cast(ImplT, CudaGatedDeltaMetaImpl(indexed_state=spec.indexed_state))
        if isinstance(spec, GatedDeltaRuleBuildSpec):
            from .gated_delta_rule import CudaGatedDeltaRuleImpl
            return cast(ImplT, CudaGatedDeltaRuleImpl(indexed_state=spec.indexed_state))
        if isinstance(spec, LinearW4A16BuildSpec):
            from .awq_modules import _build_linear_w4a16
            return cast(ImplT, _build_linear_w4a16(spec))
        if isinstance(spec, LinearW8A8BuildSpec):
            from .qmodules import TritonLinearW8A8Impl
            return cast(
                ImplT,
                TritonLinearW8A8Impl(
                    spec.in_features,
                    spec.out_features,
                    spec.output_dtype,
                    spec.quant_dtype,
                ),
            )
        if isinstance(spec, LinearBlockedF8BuildSpec):
            from .blockedf8_modules import _build_linear_blocked_f8
            return cast(ImplT, _build_linear_blocked_f8(spec, enable_deterministic=enable_deterministic))
        if isinstance(spec, LinearStaticF8BuildSpec):
            from .static_fp8_modules import TritonLinearStaticF8Impl
            return cast(
                ImplT,
                TritonLinearStaticF8Impl(
                    spec.in_features,
                    spec.out_features,
                    out_dtype=spec.output_dtype,
                ),
            )
        if isinstance(spec, LoRABuildSpec):
            from .lora import TritonLoRAImpl
            return cast(ImplT, TritonLoRAImpl())
        if isinstance(spec, LinearBuildSpec):
            if spec.small_m_fastpath and not enable_deterministic:
                from .linear import CudaLinearImpl
                return cast(ImplT, CudaLinearImpl())
            from ..default.linear import DefaultLinearImpl
            return cast(ImplT, DefaultLinearImpl())
        if isinstance(spec, SoftmaxTopKBuildSpec):
            from .moe.router import CudaSoftmaxTopKImpl
            return cast(
                ImplT,
                CudaSoftmaxTopKImpl(
                    spec.top_k,
                    spec.dim,
                    n_groups=spec.n_groups,
                    renormalize=spec.renormalize,
                    deterministic_tie_break=spec.deterministic_tie_break,
                ),
            )
        if isinstance(spec, SharedMoECombineBuildSpec):
            from .moe.router import CudaSharedMoECombineImpl
            return cast(
                ImplT,
                CudaSharedMoECombineImpl(
                    spec.num_experts,
                    spec.top_k,
                    spec.hidden_dim,
                    spec.shared_ffn_dim,
                ),
            )
        if isinstance(spec, GatedResidualBuildSpec):
            from .gated_residual import CudaGatedResidualImpl
            return cast(
                ImplT,
                CudaGatedResidualImpl(
                    spec.hidden_size,
                    spec.hc_count,
                    spec.hc_lowrank,
                    spec.eps,
                    use_combine=spec.use_combine,
                    tiled_norm=spec.tiled_norm,
                ),
            )
        if isinstance(spec, PLEBuildSpec):
            from .ple import CudaPLEImpl
            return cast(
                ImplT,
                CudaPLEImpl(
                    spec.hidden_size,
                    spec.hc_count,
                    spec.ple_embed_dim,
                    spec.ngram_size,
                    spec.heads_per_ngram,
                    spec.ple_conv_kernel_size,
                    spec.eos_token_id,
                    eps=spec.eps,
                ),
            )
        if isinstance(spec, QSAAttentionBuildSpec):
            from .attention.qsa import CudaQSAAttentionImpl
            return cast(ImplT, CudaQSAAttentionImpl(spec))
        if isinstance(spec, FusedMoEBuildSpec):
            from .moe.default import _build_fused_moe
            return cast(ImplT, _build_fused_moe(spec))
        if isinstance(spec, FusedMoEW4A16BuildSpec):
            from .moe.compressed_tensors import _build_fused_moe_w4a16
            return cast(ImplT, _build_fused_moe_w4a16(spec))
        if isinstance(spec, FusedMoEW8A8BuildSpec):
            from .moe.w8a8 import _build_fused_moe_w8a8
            return cast(ImplT, _build_fused_moe_w8a8(spec))
        if isinstance(spec, FusedMoEStaticF8BuildSpec):
            from .moe.static_fp8 import _build_fused_moe_static_f8
            return cast(ImplT, _build_fused_moe_static_f8(spec))
        if isinstance(spec, FusedMoEBlockedF8BuildSpec):
            from .moe.blocked_fp8 import _build_fused_moe_blocked_f8
            return cast(ImplT, _build_fused_moe_blocked_f8(spec))
        if isinstance(spec, FusedMoEV4FP4BuildSpec):
            from .moe.v4_fp4 import _build_fused_moe_v4_fp4
            return cast(ImplT, _build_fused_moe_v4_fp4(spec))
        if isinstance(spec, PagedAttentionBuildSpec):
            from .attention import _build_paged_attention
            return cast(ImplT, _build_paged_attention(spec))
        if isinstance(spec, FlashAttentionBuildSpec):
            from .flash_attention import TritonFlashAttentionImpl
            return cast(
                ImplT,
                TritonFlashAttentionImpl(
                    num_heads=spec.num_heads,
                    head_dim=spec.head_dim,
                    scale=spec.scale,
                    num_kv_heads=spec.num_kv_heads,
                    v_head_dim=spec.v_head_dim,
                    causal=spec.causal,
                    sliding_window=spec.sliding_window,
                    logit_softcapping=spec.logit_softcapping,
                ),
            )
        return super().build_op(spec, enable_deterministic=enable_deterministic)

    @staticmethod
    def get_attention_metadata_cls():
        """Get attention metadata class."""
        from .attention import TritonAttentionMetadata
        return TritonAttentionMetadata

    @staticmethod
    def get_v41_attention_metadata_cls():
        from .attention.v41 import V41AttentionMetadata
        return V41AttentionMetadata

    @staticmethod
    def get_v4_attention_metadata_cls():
        """Get V4 attention metadata class."""
        from .attention.v4 import CudaV4AttentionMetadata
        return CudaV4AttentionMetadata

    @classmethod
    def build_communicator(cls, cpu_group, device_group, dist_config, *, group_name='tp'):
        """Build a CUDA communicator."""
        from .comm.communicator import build_cuda_communicator
        communicator = build_cuda_communicator(
            cpu_group=cpu_group,
            device_group=device_group,
            dist_config=dist_config,
            group_name=group_name,
        )
        if communicator is not None:
            return communicator
        return super().build_communicator(
            cpu_group=cpu_group,
            device_group=device_group,
            dist_config=dist_config,
            group_name=group_name,
        )

    @staticmethod
    def get_k_block_shape(
        block_size: int,
        num_heads: int,
        head_size: int,
        dtype: torch.dtype,
    ) -> tuple[int, ...]:
        """Get k block shape."""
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
        """Get v block shape."""
        return (
            block_size,
            num_heads,
            head_size,
        )

    @classmethod
    def update_meta_flashmla(cls, attn_metadata, model_config: ModelConfig, decoding_query_len: int):
        """Update meta for flashmla."""
        from .attention.mla import needs_flash_mla_scheduler, update_flash_mla_metadata

        is_fp8_kvcache = model_config.use_mla_fp8_cache
        index_topk = model_config.mla_index_topk
        # FlashMLA block tables and BF16 sparse physical-slot indices are int32.
        if attn_metadata.block_offsets.dtype != torch.int32:
            attn_metadata.block_offsets = attn_metadata.block_offsets.to(torch.int32)
        if not needs_flash_mla_scheduler(is_fp8_kvcache, index_topk):
            return

        num_attention_heads, _ = model_config.get_num_qkv_head_by_tp()
        update_flash_mla_metadata(
            attn_metadata,
            num_attention_heads=num_attention_heads,
            decoding_query_len=decoding_query_len,
            is_fp8_kvcache=is_fp8_kvcache,
            index_topk=index_topk,
        )

    @classmethod
    def update_meta_flashattn(cls, attn_metadata, step_context):
        from .attention.fa3 import update_fa3_metadata

        num_attention_heads, num_key_value_heads = step_context.model_config.get_num_qkv_head_by_tp()
        update_fa3_metadata(
            attn_metadata,
            step_context,
            num_heads_q=num_attention_heads,
            num_heads_kv=num_key_value_heads,
            head_size=step_context.model_config.head_dim,
            sliding_window=step_context.model_config.sliding_window,
        )
        return attn_metadata

    @classmethod
    def update_chunked_gated_delta_rule_meta(cls, attn_metadata):
        from .gated_delta_rule import prepare_chunked_gated_delta_rule

        prepare_chunked_gated_delta_rule(attn_metadata.cu_seqlens_q)

    @classmethod
    def _legacy_update_step_context(cls, step_context, attn_metadata):
        """Preserve the previous model-config-driven CUDA preparation path."""
        q_seqlens = step_context.q_seqlens
        use_flash_mla = step_context.model_config.use_flash_mla
        use_flash_attn3_decoding = step_context.model_config.model_paradigm == 'ar_spec'

        if step_context.is_decoding:
            if use_flash_mla:
                model_config = step_context.model_config
                decode_query_len = step_context.input_ids.size(1) // q_seqlens.size(0)
                cls.update_meta_flashmla(attn_metadata, model_config, decode_query_len)
            elif use_flash_attn3_decoding:
                from .attention import require_fa3_for_speculative_decoding
                require_fa3_for_speculative_decoding()
                cls.update_meta_flashattn(attn_metadata, step_context)

        if (step_context.model_config.is_gated_delta and not step_context.is_decoding
                and step_context.ssm_state_meta is None):
            cls.update_chunked_gated_delta_rule_meta(attn_metadata)

        return attn_metadata

    supports_deferred_step_meta = True

    @staticmethod
    def _resolve_step_meta_plan():
        """Return the supported implementation-derived plan, if available."""
        from .step_metadata import CudaStepMetaPlan

        ctx_mgr = get_step_ctx_manager()
        plan = ctx_mgr.backend_step_meta_plan
        if isinstance(plan, CudaStepMetaPlan) and plan.is_supported:
            return plan
        return None

    @classmethod
    def update_step_context(cls, step_context, *, defer_prepare: bool = False):
        """Update step context."""
        from .attention.default import build_triton_attention_metadata
        from .step_metadata import CudaSequenceMetadata

        if defer_prepare:
            from lmdeploy.pytorch.backends.cp_utils import update_dcp_metadata
            block_offsets = step_context.block_offsets
            if block_offsets.dtype != torch.int32:
                block_offsets = block_offsets.to(torch.int32)
            attn_meta_cls = cls.get_attention_metadata_cls()
            attn_metadata = attn_meta_cls(
                is_decoding=step_context.is_decoding,
                block_offsets=block_offsets,
                q_start_loc=step_context.q_start_loc,
                q_seqlens=step_context.q_seqlens,
                kv_seqlens=step_context.kv_seqlens,
                quant_policy=step_context.kv_quant_policy,
                max_kv_seqlen=step_context.max_kv_seqlen,
                max_q_seqlen=step_context.max_q_seqlen,
            )
            update_dcp_metadata(attn_metadata, step_context)
            step_context.attn_metadata = attn_metadata
            step_context._deferred_meta = True
            return step_context

        sequence_metadata = CudaSequenceMetadata.from_step_context(step_context)
        attn_meta_cls = cls.get_attention_metadata_cls()
        attn_metadata = build_triton_attention_metadata(attn_meta_cls, step_context, sequence_metadata)

        plan = cls._resolve_step_meta_plan()
        if plan is not None:
            plan.prepare(step_context, sequence_metadata, attn_metadata)
        else:
            cls._legacy_update_step_context(step_context, attn_metadata)

        step_context.attn_metadata = attn_metadata
        step_context._deferred_meta = False
        return step_context

    @classmethod
    def finalize_deferred_step_context(cls, step_context):
        """Materialize eager/capture metadata when full graph replay is not
        taken."""
        if not getattr(step_context, '_deferred_meta', False):
            return step_context
        if step_context.attention_mask is None:
            step_context.attention_mask = torch.ones_like(step_context.q_seqlens)[:, None]
        return cls.update_step_context(step_context, defer_prepare=False)

    @staticmethod
    @contextlib.contextmanager
    def model_build_context(ctx_mgr):
        """Collect metadata contracts while constructing one CUDA model."""
        from .step_metadata import collect_step_metadata
        with collect_step_metadata(ctx_mgr):
            yield

        plan = ctx_mgr.backend_step_meta_plan
        if not plan.is_supported:
            logger.debug('Use legacy CUDA step metadata preparation: %s', plan.fallback_reason)

    @staticmethod
    def build_graph_runner(model: torch.nn.Module, model_config: ModelConfig, cache_config: CacheConfig,
                           backend_config: BackendConfig, device: torch.device):
        """Build graph runner."""
        from .graph_runner import CUDAGraphRunner
        from .warmup_manager import WarmupMeta, get_warmup_manager

        # warmup ops.
        warmup_meta = WarmupMeta(
            max_num_tokens=cache_config.max_prefill_token_num,
            max_batch_size=cache_config.max_batches,
            dtype=model_config.dtype,
            model_config=model_config,
            eager_mode=backend_config.eager_mode,
        )
        get_warmup_manager().warmup(warmup_meta)

        # make graph runner.
        return CUDAGraphRunner(model, model_config, cache_config, backend_config, device)

    @staticmethod
    def device_count():
        """Get num available devices."""
        return torch.cuda.device_count()

    @staticmethod
    def support_ray():
        """Support ray."""
        return True

    @classmethod
    def supports_native_chunk_gdn(cls) -> bool:
        from .gated_delta_rule import hopper_chunk_gdn
        return hopper_chunk_gdn() is not None

    @classmethod
    def supports_gdn_periodic_checkpoints(cls) -> bool:
        from .gated_delta_rule import supports_periodic_checkpoints
        return supports_periodic_checkpoints()

    @classmethod
    def has_cudagraph_headroom(cls, device: torch.device, extra_bytes: int = 0) -> tuple[bool, int]:
        from .graph_runner.qwen4_staging import has_cuda_cudagraph_headroom
        return has_cuda_cudagraph_headroom(device, extra_bytes=extra_bytes)

    @classmethod
    def pad_decode_cudagraph_buffers(
        cls,
        input_buffers: dict[str, torch.Tensor],
        real_batch: int,
        max_batches: int,
    ) -> None:
        from .graph_runner.qwen4_staging import pad_cuda_decode_graph_buffers
        pad_cuda_decode_graph_buffers(input_buffers, real_batch, max_batches)

    @classmethod
    def stage_compact_decode_cudagraph(
        cls,
        graph_meta,
        context,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        block_offsets: torch.Tensor,
        attn_metadata,
        inputs_embeds: torch.Tensor | None,
        past_key_values,
        mrope_position_ids: torch.Tensor | None,
    ) -> dict | None:
        from .graph_runner.qwen4_staging import stage_cuda_compact_decode_cudagraph
        return stage_cuda_compact_decode_cudagraph(
            graph_meta,
            context,
            input_ids,
            position_ids,
            block_offsets,
            attn_metadata,
            inputs_embeds,
            past_key_values,
            mrope_position_ids,
        )
