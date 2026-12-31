# Copyright (c) OpenMMLab. All rights reserved.
"""Native MetaX MACA operator backend for LMDeploy's PyTorch engine."""

from typing import cast

import torch
import torch.nn.functional as F

from lmdeploy.pytorch.config import BackendConfig, CacheConfig, ModelConfig
from lmdeploy.pytorch.model_inputs import get_step_ctx_manager

from ..base import BuildSpec, ImplT
from ..default import DefaultOpsBackend


class MacaOpsBackend(DefaultOpsBackend):
    """Native MetaX MACA operator backend (zero dlinfer dependency)."""

    @staticmethod
    def get_name() -> str:
        """Backend name."""
        return 'maca'

    @classmethod
    def get_cache_backend(cls):
        """Get MACA cache layouts and Triton block-copy primitives."""
        from .cache import MacaCacheBackend

        return MacaCacheBackend

    @classmethod
    def build_op(cls, spec: BuildSpec[ImplT], *, enable_deterministic: bool = False) -> ImplT:
        """Build a typed native MACA operator implementation."""
        from ..activation import SiluAndMulBuildSpec
        from ..apply_rotary_emb import ApplyRotaryEmbBuildSpec
        from ..attention import PagedAttentionBuildSpec
        from ..causal_conv1d import CausalConv1dBuildSpec
        from ..flash_attention import FlashAttentionBuildSpec
        from ..gated_delta_rule import GatedDeltaMetaBuildSpec, GatedDeltaRuleBuildSpec
        from ..linear import LinearBuildSpec
        from ..moe import FusedMoEBuildSpec, SoftmaxTopKBuildSpec
        from ..multinomial_sampling import MultinomialSamplingBuildSpec
        from ..norm import RMSNormBuildSpec, RMSNormGatedBuildSpec
        from ..rejection_sampling import RejectionSamplingBuildSpec

        if isinstance(spec, SiluAndMulBuildSpec):
            if spec.swiglu_limit is not None:
                return super().build_op(spec, enable_deterministic=enable_deterministic)
            from .activation import MacaSiluAndMulImpl

            return cast(ImplT, MacaSiluAndMulImpl(spec.inplace))
        if isinstance(spec, ApplyRotaryEmbBuildSpec):
            from .apply_rotary_emb import MacaApplyRotaryEmbImpl

            return cast(ImplT, MacaApplyRotaryEmbImpl(enable_fp32_compute=spec.enable_fp32_compute))
        if (isinstance(spec, RMSNormBuildSpec)
                and spec.num_groups == 1 and spec.variant == 'standard' and not spec.unfolded_offset):
            from .norm import MacaRMSNormImpl

            return cast(ImplT, MacaRMSNormImpl(spec.hidden_size, spec.eps))
        if isinstance(spec, RMSNormGatedBuildSpec) and spec.activation != 'sigmoid':
            from .norm import MacaRMSNormGatedImpl

            return cast(ImplT, MacaRMSNormGatedImpl(spec.hidden_size, spec.eps, spec.activation))
        if isinstance(spec, CausalConv1dBuildSpec):
            if spec.indexed_state:
                raise NotImplementedError('MacaOpsBackend does not support indexed CausalConv1dBuildSpec.')
            from .causal_conv1d import MacaCausalConv1dImpl

            return cast(ImplT, MacaCausalConv1dImpl())
        if isinstance(spec, GatedDeltaMetaBuildSpec):
            if spec.indexed_state:
                raise NotImplementedError('MacaOpsBackend does not support indexed GatedDeltaMetaBuildSpec.')
            from .gated_delta_rule import MacaGatedDeltaMetaImpl

            return cast(ImplT, MacaGatedDeltaMetaImpl())
        if isinstance(spec, GatedDeltaRuleBuildSpec):
            if spec.indexed_state:
                raise NotImplementedError('MacaOpsBackend does not support indexed GatedDeltaRuleBuildSpec.')
            from .gated_delta_rule import MacaGatedDeltaRuleImpl

            return cast(ImplT, MacaGatedDeltaRuleImpl())
        if isinstance(spec, PagedAttentionBuildSpec):
            from .attention import MacaAttentionImpl

            return cast(
                ImplT,
                MacaAttentionImpl(
                    num_heads=spec.num_heads,
                    head_size=spec.head_dim,
                    scale=spec.scale,
                    num_kv_heads=spec.num_kv_heads,
                    v_head_size=spec.v_head_dim,
                    alibi=spec.alibi,
                    sliding_window=spec.sliding_window,
                    logit_softcapping=spec.logit_softcapping,
                    causal=spec.causal,
                    use_flash_mla=spec.use_flash_mla,
                    mla_index_topk=spec.mla_index_topk,
                    learnable_sink=spec.learnable_sink,
                    block_sparse_size=spec.block_sparse_size,
                ),
            )
        if isinstance(spec, FlashAttentionBuildSpec):
            from .flash_attention import MacaFlashAttentionImpl

            return cast(
                ImplT,
                MacaFlashAttentionImpl(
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
        if isinstance(spec, FusedMoEBuildSpec):
            from .moe import _build_fused_moe

            return cast(ImplT, _build_fused_moe(spec))
        if (isinstance(spec, SoftmaxTopKBuildSpec)
                and not spec.renormalize and not spec.deterministic_tie_break):
            from .moe import MacaSoftmaxTopKImpl

            return cast(ImplT, MacaSoftmaxTopKImpl(spec.top_k, spec.dim, spec.n_groups))
        if isinstance(spec, LinearBuildSpec):
            from .linear import MacaLinearImpl

            return cast(ImplT, MacaLinearImpl())
        if isinstance(spec, MultinomialSamplingBuildSpec):
            from .multinomial_sampling import MacaMultinomialSamplingImpl

            return cast(ImplT, MacaMultinomialSamplingImpl())
        if isinstance(spec, RejectionSamplingBuildSpec):
            from .rejection_sampling import MacaRejectionSamplingImpl

            return cast(ImplT, MacaRejectionSamplingImpl())
        return super().build_op(spec, enable_deterministic=enable_deterministic)

    @staticmethod
    def get_k_block_shape(
        block_size: int,
        num_heads: int,
        head_size: int,
        dtype: torch.dtype,
    ) -> tuple[int, ...]:
        del dtype
        return (block_size, num_heads, head_size)

    @staticmethod
    def get_v_block_shape(
        block_size: int,
        num_heads: int,
        head_size: int,
        dtype: torch.dtype,
    ) -> tuple[int, ...]:
        del dtype
        return (block_size, num_heads, head_size)

    @staticmethod
    def get_attention_metadata_cls():
        from .attention import MacaAttentionMetadata

        return MacaAttentionMetadata

    @classmethod
    def update_step_context(cls, step_context):
        """Prepare MACA attention and GDN step metadata."""
        if step_context.block_offsets.dtype != torch.int32:
            step_context.block_offsets = step_context.block_offsets.to(torch.int32)
        if step_context.q_seqlens.dtype != torch.int32:
            step_context.q_seqlens = step_context.q_seqlens.to(torch.int32)
        if step_context.kv_seqlens.dtype != torch.int32:
            step_context.kv_seqlens = step_context.kv_seqlens.to(torch.int32)

        q_seqlens = step_context.q_seqlens
        kv_seqlens = step_context.kv_seqlens
        seqlens = torch.stack([q_seqlens, kv_seqlens], dim=0)
        cu_seqlens = F.pad(torch.cumsum(seqlens, dim=1, dtype=torch.int32), (1, 0))
        cu_seqlens_q = cu_seqlens[0]
        cu_seqlens_k = cu_seqlens[1]
        q_start_loc = cu_seqlens_q[:-1]

        is_decoding = bool(step_context.is_decoding)
        is_multi_token_decoding = is_decoding and step_context.max_q_seqlen > 1

        if not is_decoding:
            kv_start_loc = cu_seqlens_k[:-1]
            kv_flatten_size = step_context.sum_kv_seqlen
            is_prefill_no_cache = bool(torch.equal(q_seqlens, kv_seqlens))
        else:
            kv_start_loc = None
            kv_flatten_size = None
            is_prefill_no_cache = False

        has_initial_state = None
        spec_conv_offsets = None
        spec_state_offsets = None
        cache_seqlens = None
        if step_context.model_config.is_gated_delta:
            cache_seqlens = (kv_seqlens - q_seqlens).to(torch.int32).contiguous()
            num_spec_tokens = get_step_ctx_manager().build_ctx.num_spec_tokens
            states_shapes = step_context.model_config.states_shapes
            if not is_decoding and len(states_shapes) > 0:
                has_initial_state = kv_seqlens > q_seqlens
                if num_spec_tokens > 0:
                    conv_state_len = states_shapes[0][0][1]
                    conv_kernel_size = conv_state_len - num_spec_tokens
                    state_slots = 1 + num_spec_tokens
                    spec_state_offsets = (
                        torch.remainder(cache_seqlens, state_slots),
                        torch.remainder(kv_seqlens, state_slots),
                    )
                    range_idx = torch.arange(-conv_kernel_size, 0, device=cache_seqlens.device, dtype=torch.int32)
                    read_conv_offsets = torch.remainder(
                        cache_seqlens[:, None] + range_idx[1:][None],
                        conv_state_len,
                    ).to(torch.int64)
                    write_conv_offsets = torch.remainder(
                        kv_seqlens[:, None] + range_idx[None],
                        conv_state_len,
                    ).to(torch.int64)
                    spec_conv_offsets = (read_conv_offsets, write_conv_offsets)

        attn_meta_cls = cls.get_attention_metadata_cls()
        step_context.attn_metadata = attn_meta_cls(
            is_decoding=is_decoding,
            block_offsets=step_context.block_offsets,
            q_start_loc=q_start_loc,
            q_seqlens=q_seqlens,
            kv_start_loc=kv_start_loc,
            kv_seqlens=kv_seqlens,
            quant_policy=step_context.kv_quant_policy,
            kv_flatten_size=kv_flatten_size,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_kv_seqlen=step_context.max_kv_seqlen,
            max_q_seqlen=step_context.max_q_seqlen,
            is_prefill_no_cache=is_prefill_no_cache,
            is_multi_token_decoding=is_multi_token_decoding,
            has_initial_state=has_initial_state,
            spec_conv_offsets=spec_conv_offsets,
            spec_state_offsets=spec_state_offsets,
            cache_seqlens=cache_seqlens,
        )
        return step_context

    @staticmethod
    def build_graph_runner(
        model: torch.nn.Module,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        backend_config: BackendConfig,
        device: torch.device,
    ):
        """Build native MACA decode graph runner."""
        from .graph_runner import MacaGraphRunner

        return MacaGraphRunner(model, model_config, cache_config, backend_config, device)

    @staticmethod
    def init():
        """Initialize the native MACA runtime explicitly."""
        from .runtime import initialize

        initialize()

    @staticmethod
    def ccl_backend() -> str:
        """MACA uses MCCL exposed through PyTorch's NCCL backend."""
        return 'nccl'

    @staticmethod
    def device_count() -> int:
        """Get number of available MetaX GPUs."""
        return torch.cuda.device_count()

    @staticmethod
    def support_ray() -> bool:
        """Support Ray distributed execution on MetaX MACA."""
        return True

    @classmethod
    def build_communicator(cls, cpu_group, device_group, dist_config, *, group_name='tp'):
        """Build a MACA communicator guarding against CUDA-only collectives."""
        from lmdeploy.pytorch import envs

        cuda_communicator_enabled = envs.enable_flashinfer_allreduce or envs.enable_symm_mem_allreduce
        assert not cuda_communicator_enabled, 'CUDA-specific communicators are not supported by MACA.'
        return super().build_communicator(
            cpu_group=cpu_group,
            device_group=device_group,
            dist_config=dist_config,
            group_name=group_name,
        )
