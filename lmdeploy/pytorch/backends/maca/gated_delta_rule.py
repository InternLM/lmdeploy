# Copyright (c) OpenMMLab. All rights reserved.
"""Native MACA implementations for LMDeploy's gated-delta BuildSpecs."""

from typing import Any

import torch
import torch.nn.functional as F

from lmdeploy.pytorch.model_inputs import get_step_ctx_manager

from ..gated_delta_rule import (
    GatedDeltaMeta,
    GatedDeltaMetaImpl,
    GatedDeltaRuleImpl,
)


class MacaGatedDeltaMeta(GatedDeltaMeta):
    """Lightweight CUDAGraph-safe metadata for MACA GDN and CausalConv1d
    kernels."""

    def __init__(
        self,
        num_tokens: int,
        conv_kernel_size: int,
        state_ids: torch.Tensor,
        attn_metadata: Any,
    ) -> None:
        del num_tokens, conv_kernel_size
        self.is_decoding = attn_metadata.is_decoding
        self.is_multi_token_decoding = getattr(attn_metadata, 'is_multi_token_decoding', False)
        self.cu_seqlens = attn_metadata.cu_seqlens_q
        self.q_seqlens = attn_metadata.q_seqlens
        self.max_q_seq_len = getattr(attn_metadata, 'max_q_seqlen', None) or 1
        self.num_spec_tokens = get_step_ctx_manager().build_ctx.num_spec_tokens
        self.has_initial_state = getattr(attn_metadata, 'has_initial_state', None)
        self.spec_conv_offsets = getattr(attn_metadata, 'spec_conv_offsets', None)
        self.spec_state_offsets = getattr(attn_metadata, 'spec_state_offsets', None)
        self.cache_seqlens = (
            (attn_metadata.kv_seqlens - attn_metadata.q_seqlens).to(torch.int32)
            if self.num_spec_tokens > 0
            else None
        )
        # Keep -1 sentinels intact in conv_state_indices and origin_state_ids so
        # padded CUDAGraph rows never overwrite live slot 0.
        self.conv_state_indices = state_ids.to(torch.int32)
        self.origin_state_ids = state_ids
        self.valid_state = state_ids >= 0
        self.state_ids = state_ids.clamp(0)
        self.seq_idx = None
        self.conv_idx = None
        if self.is_decoding:
            self.is_init = None
        elif self.has_initial_state is not None:
            self.is_init = ~self.has_initial_state
        else:
            self.is_init = (attn_metadata.kv_seqlens - attn_metadata.q_seqlens) == 0
        self.is_init_token = None


class MacaGatedDeltaMetaImpl(GatedDeltaMetaImpl):
    """Build MACA GDN metadata without monkey-patching."""

    def forward(
        self,
        num_tokens: int,
        conv_kernel_size: int,
        state_ids: torch.Tensor,
        attn_metadata: Any,
    ) -> GatedDeltaMeta:
        return MacaGatedDeltaMeta(num_tokens, conv_kernel_size, state_ids, attn_metadata)


class MacaGatedDeltaRuleImpl(GatedDeltaRuleImpl):
    """Native MACA Gated Delta Rule using FLA prefill + Triton CUDAGraph
    decode."""

    @staticmethod
    def _prepare_g_beta(
        b: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        a_log_exp: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if b.dim() == 4:
            beta = b.float().sigmoid().flatten(-2, -1)
            a_f32 = a.float().flatten(-2, -1)
        else:
            beta = b.float().sigmoid()
            a_f32 = a.float()
        g = a_log_exp.float() * F.softplus(a_f32 + dt_bias.float())
        return g, beta

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        a_log_exp: torch.Tensor,
        recurrent_state: torch.Tensor,
        gated_delta_meta: GatedDeltaMeta,
        kv_ratio: int,
        use_qk_l2norm_in_kernel: bool,
    ) -> torch.Tensor:
        del kv_ratio
        from lmdeploy.pytorch.kernels.maca.gated_delta_rule import (
            chunk_gated_delta_rule,
            fused_sigmoid_gating_delta_rule_update,
        )

        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
        meta = gated_delta_meta

        if meta.is_decoding or getattr(meta, 'is_multi_token_decoding', False):
            a_in = a.flatten(-2, -1) if a.dim() == 4 else a
            b_in = b.flatten(-2, -1) if b.dim() == 4 else b
            state_pool = recurrent_state
            state_indices = meta.origin_state_ids
            if recurrent_state.dim() != 4:
                raise NotImplementedError('MACA speculative 5-D GDN ring decode is not enabled yet.')
            return fused_sigmoid_gating_delta_rule_update(
                A_log=None,
                a=a_in.contiguous(),
                dt_bias=dt_bias,
                softplus_beta=1.0,
                softplus_threshold=20.0,
                q=query,
                k=key,
                v=value,
                b=b_in.contiguous(),
                initial_state_source=state_pool,
                initial_state_indices=state_indices,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                cu_seqlens=meta.cu_seqlens,
                a_log_exp=a_log_exp.float(),
            )

        # Prefill path: preserve real first-token decay gate `g` (never clobber
        # with -1e6) and zero initial_state only for fresh sequences.
        g, beta = self._prepare_g_beta(b, a, dt_bias, a_log_exp)
        if meta.spec_state_offsets is not None:
            read_slots = meta.spec_state_offsets[0]
            initial_state = recurrent_state[meta.state_ids, read_slots].clone()
        else:
            initial_state = recurrent_state[meta.state_ids].clone()

        has_init = getattr(meta, 'has_initial_state', None)
        if has_init is not None:
            initial_state[~has_init] = 0.0
        elif meta.is_init is not None:
            initial_state[meta.is_init] = 0.0

        core_attn_out, last_recurrent_state = chunk_gated_delta_rule(
            q=query,
            k=key,
            v=value,
            g=g.contiguous(),
            beta=beta.contiguous(),
            initial_state=initial_state.to(torch.float32).contiguous(),
            output_final_state=True,
            cu_seqlens=meta.cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

        valid_mask = meta.valid_state
        if meta.spec_state_offsets is not None:
            write_slots = meta.spec_state_offsets[1]
            if bool(valid_mask.all()):
                recurrent_state[meta.state_ids, write_slots] = last_recurrent_state.to(recurrent_state.dtype)
            else:
                recurrent_state[meta.state_ids[valid_mask], write_slots[valid_mask]] = last_recurrent_state[
                    valid_mask
                ].to(recurrent_state.dtype)
        else:
            if bool(valid_mask.all()):
                recurrent_state[meta.state_ids] = last_recurrent_state.to(recurrent_state.dtype)
            else:
                recurrent_state[meta.state_ids[valid_mask]] = last_recurrent_state[valid_mask].to(
                    recurrent_state.dtype
                )
        return core_attn_out

    def chunk_gated_delta_rule(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        state_indices: torch.Tensor | None = None,
        scale: float | None = None,
        use_qk_l2norm_in_kernel: bool = False,
        cu_seqlens: torch.Tensor | None = None,
        output_final_state: bool = False,
        spec_state_offsets=None,
        transpose_state_layout: bool = False,
    ):
        del state_indices, spec_state_offsets, transpose_state_layout
        from lmdeploy.pytorch.kernels.maca.gated_delta_rule import chunk_gated_delta_rule

        return chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

    def fused_recurrent_gated_delta_rule(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        state_indices: torch.Tensor | None = None,
        scale: float | None = None,
        use_qk_l2norm_in_kernel: bool = False,
        output_final_state: bool = False,
        cache_seqlens: torch.Tensor | None = None,
        transpose_state_layout: bool = False,
        **kwargs,
    ):
        del state_indices, cache_seqlens, transpose_state_layout
        from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule

        return fused_recurrent_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            cu_seqlens=kwargs.get('cu_seqlens'),
        )
