# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA / Triton implementation of DeepSeek-V4.1 DSpark operators."""
from __future__ import annotations

import os
from typing import Any

import torch

from lmdeploy.pytorch.backends.cuda.attention.v41 import _pad_query_heads
from lmdeploy.pytorch.backends.multinomial_sampling import MultinomialSamplingBuildSpec
from lmdeploy.pytorch.backends.rejection_sampling import RejectionSamplingBuildSpec
from lmdeploy.pytorch.kernels.cuda.step_metadata.fill_graph_common_inputs import (
    fill_v41_dspark_decode_graph_inputs,
)

from ..default.dspark import DefaultDSparkOpsImpl

try:
    import triton
except ImportError:  # pragma: no cover - CPU-only fallback environments
    triton = None


class CudaDSparkOpsImpl(DefaultDSparkOpsImpl):
    """CUDA / Triton accelerated DSpark operators with CPU reference
    fallbacks."""

    supports_triton_kernels = triton is not None
    decode_graph_staging = staticmethod(fill_v41_dspark_decode_graph_inputs)

    def __init__(self):
        self._flash_mla = None
        self._cute_mla = None
        self._cute_checked = False

    def _get_flash_mla(self):
        """Lazily import and cache the flash_mla kernel module."""
        if self._flash_mla is None:
            import flash_mla

            self._flash_mla = flash_mla
        return self._flash_mla

    def _maybe_get_cute_mla(self, device: torch.device, num_local_heads: int, total_tokens: int):
        """Return CuTe unpadded sparse MLA when Stack-1 kernel is present &
        Pareto-optimal."""
        mode = os.environ.get('LMDEPLOY_V41_UNPADDED_MLA', '1').strip().lower()
        if mode in ('0', 'false', 'off', 'no'):
            return None
        if mode != 'force':
            if (
                num_local_heads >= 64
                or (num_local_heads > 16 and total_tokens > 16)
                or (num_local_heads > 8 and total_tokens > 64)
            ):
                return None
        if not self._cute_checked:
            self._cute_checked = True
            try:
                from lmdeploy.pytorch.kernels.cuda.v41_sparse_mla_cute import (
                    is_v41_sparse_mla_cute_available,
                    v41_sparse_mla_cute,
                )

                if is_v41_sparse_mla_cute_available(device):
                    self._cute_mla = v41_sparse_mla_cute
            except ImportError:
                self._cute_mla = None
        return self._cute_mla

    def pack_window_tokens_fp8(
        self,
        kv_tokens: torch.Tensor,
        window_state_fp8: torch.Tensor,
        slot: torch.Tensor,
        positions: torch.Tensor,
        *,
        dst2_cache: torch.Tensor | None = None,
        slot2: torch.Tensor | None = None,
        positions2: torch.Tensor | None = None,
    ) -> None:
        """Pack DSpark window KV tokens to FP8 using Triton on CUDA."""
        if kv_tokens.is_cuda and triton is not None:
            from lmdeploy.pytorch.kernels.cuda.v4_pack_window import pack_window_tokens_fp8

            pack_window_tokens_fp8(
                kv_tokens.contiguous(),
                window_state_fp8,
                slot.contiguous(),
                positions.contiguous(),
                dst2_cache=dst2_cache,
                slot2=slot2.contiguous() if slot2 is not None else None,
                positions2=positions2.contiguous() if positions2 is not None else None,
            )
            return
        super().pack_window_tokens_fp8(
            kv_tokens,
            window_state_fp8,
            slot,
            positions,
            dst2_cache=dst2_cache,
            slot2=slot2,
            positions2=positions2,
        )

    def get_draft_mla_metadata(self, device: torch.device) -> Any:
        """Compute FlashMLA tile scheduling metadata for DSpark draft
        attention."""
        if device.type != 'cuda':
            return None
        sched_meta, _ = self._get_flash_mla().get_mla_metadata()
        return sched_meta

    def warmup_draft_sparse_mla(self, device: torch.device, num_local_heads: int) -> None:
        """Warm up CuTe/FlashMLA draft sparse attention kernels on CUDA."""
        if device.type != 'cuda' or num_local_heads >= 64:
            return
        try:
            from lmdeploy.pytorch.kernels.cuda.v41_sparse_mla_cute import warmup_v41_sparse_mla_cute

            warmup_v41_sparse_mla_cute(device, heads=num_local_heads, has_compressed_options=(False,))
        except ImportError:
            pass

    def draft_sparse_attention(
        self,
        q_flat: torch.Tensor,
        window_state_fp8: torch.Tensor,
        indices: torch.Tensor,
        topk_len: torch.Tensor,
        attn_sink: torch.Tensor,
        softmax_scale: float,
        *,
        sched_meta: Any = None,
    ) -> torch.Tensor:
        """Execute CUDA sparse MLA attention for DSpark draft queries."""
        if not q_flat.is_cuda:
            return self.draft_sparse_attention_ref(
                q_flat, window_state_fp8, indices, topk_len, attn_sink, softmax_scale
            )
        total_tokens, num_local_heads, head_dim = q_flat.shape
        cute_fn = self._maybe_get_cute_mla(q_flat.device, num_local_heads, total_tokens)
        if cute_fn is not None and q_flat.dtype == torch.bfloat16:
            return cute_fn(
                q_flat,
                window_state_fp8,
                indices,
                topk_len,
                attn_sink=attn_sink,
                scale=softmax_scale,
            )
        q_4d = q_flat.unsqueeze(1)
        padded_q, padded_sink, orig_heads = _pad_query_heads(q_4d, attn_sink.contiguous())
        k_cache = window_state_fp8.unsqueeze(2) if window_state_fp8.dim() == 3 else window_state_fp8
        flash_mla = self._get_flash_mla()
        if sched_meta is None:
            sched_meta, _ = flash_mla.get_mla_metadata()
        output, _ = flash_mla.flash_mla_with_kvcache(
            padded_q,
            k_cache=k_cache,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=head_dim,
            tile_scheduler_metadata=sched_meta,
            softmax_scale=softmax_scale,
            causal=False,
            is_fp8_kvcache=True,
            indices=indices,
            attn_sink=padded_sink,
            topk_length=topk_len,
        )
        return output[:, 0, :orig_heads].reshape(total_tokens, orig_heads, head_dim)

    def build_draft_sparse_indices(
        self,
        history_lengths: torch.Tensor,
        slot: torch.Tensor,
        query_len: int,
        window_size: int,
        ring_capacity: int,
        *,
        flashmla_pad_len: int = 1,
        block: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build DSpark sparse window indices using Triton on CUDA."""
        if history_lengths.is_cuda and triton is not None:
            from lmdeploy.pytorch.kernels.cuda.dspark import build_dspark_draft_indices_triton

            return build_dspark_draft_indices_triton(
                history_lengths,
                slot,
                query_len,
                window_size,
                ring_capacity,
                flashmla_pad_len=flashmla_pad_len,
                block=block,
            )
        return super().build_draft_sparse_indices(
            history_lengths,
            slot,
            query_len,
            window_size,
            ring_capacity,
            flashmla_pad_len=flashmla_pad_len,
            block=block,
        )

    def prepare_ctx_meta(
        self,
        history_lengths: torch.Tensor,
        q_seqlens: torch.Tensor,
        accepted_lengths: torch.Tensor,
        state_ids: torch.Tensor,
        target_pos: torch.Tensor | None,
        total_tokens: int,
        cap_tokens: int,
        eff_max_q: int,
        window_size: int,
        out_pos: torch.Tensor,
        out_slot: torch.Tensor,
        out_ring: torch.Tensor,
    ) -> None:
        """Prepare DSpark context materialization metadata using Triton on
        CUDA."""
        bsz = int(q_seqlens.numel())
        if q_seqlens.is_cuda and triton is not None and 0 < bsz <= 512:
            from lmdeploy.pytorch.kernels.cuda.dspark import prepare_dspark_ctx_meta_triton

            prepare_dspark_ctx_meta_triton(
                history_lengths,
                q_seqlens,
                accepted_lengths,
                state_ids,
                target_pos,
                total_tokens,
                cap_tokens,
                eff_max_q,
                window_size,
                out_pos,
                out_slot,
                out_ring,
            )
            return
        super().prepare_ctx_meta(
            history_lengths,
            q_seqlens,
            accepted_lengths,
            state_ids,
            target_pos,
            total_tokens,
            cap_tokens,
            eff_max_q,
            window_size,
            out_pos,
            out_slot,
            out_ring,
        )

    def fused_add_argmax_vocab_i64(
        self,
        local_base: torch.Tensor,
        local_bias: torch.Tensor,
        vocab_start: int,
        valid_local_v: int,
    ) -> torch.Tensor:
        """Run fused CUDA addition and argmax over sharded Markov logits."""
        batch_size = int(local_base.size(0))
        if batch_size == 0 or valid_local_v <= 0:
            return torch.zeros((batch_size,), dtype=torch.int64, device=local_base.device)
        if (
            local_base.is_cuda
            and local_bias.is_cuda
            and triton is not None
            and local_base.stride(-1) == 1
            and local_bias.stride(-1) == 1
        ):
            from lmdeploy.pytorch.kernels.cuda.dspark import fused_add_argmax_vocab_triton

            return fused_add_argmax_vocab_triton(local_base, local_bias, vocab_start, valid_local_v)
        return super().fused_add_argmax_vocab_i64(local_base, local_bias, vocab_start, valid_local_v)

    def sharded_row_max(
        self,
        base: torch.Tensor,
        bias: torch.Tensor,
        out: torch.Tensor,
        valid: int,
    ) -> torch.Tensor:
        """Compute per-row FP32 max of sharded Markov logits with Triton on
        CUDA."""
        if base.is_cuda and bias.is_cuda and out.is_cuda and triton is not None:
            from lmdeploy.pytorch.kernels.cuda.dspark_sampling import sharded_row_max

            return sharded_row_max(base, bias, out, valid)
        return super().sharded_row_max(base, bias, out, valid)

    def sharded_gumbel_draw(
        self,
        base: torch.Tensor,
        bias: torch.Tensor,
        temp: torch.Tensor,
        greedy: torch.Tensor | None,
        packed: torch.Tensor,
        z: torch.Tensor | None,
        maximum: torch.Tensor | None,
        mass: torch.Tensor | None,
        seed: int,
        counter: int,
        step: int,
        start: int,
        valid: int,
        shard: int,
        steps: int,
        row_max: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run fused Triton Gumbel-max sampling on sharded Markov draft
        logits."""
        if base.is_cuda and triton is not None:
            from lmdeploy.pytorch.kernels.cuda.dspark_sampling import sharded_gumbel_draw

            return sharded_gumbel_draw(
                base, bias, temp, greedy, packed, z, maximum, mass,
                seed, counter, step, start, valid, shard, steps, row_max=row_max,
            )
        return super().sharded_gumbel_draw(
            base, bias, temp, greedy, packed, z, maximum, mass,
            seed, counter, step, start, valid, shard, steps, row_max=row_max,
        )

    def sharded_normalize(
        self,
        z: torch.Tensor,
        maximum: torch.Tensor,
        mass: torch.Tensor,
        shard: int,
        valid: int,
        total_rows: int,
    ) -> None:
        """Normalize sharded draft probabilities in place with Triton on
        CUDA."""
        if z.is_cuda and triton is not None:
            from lmdeploy.pytorch.kernels.cuda.dspark_sampling import sharded_normalize

            sharded_normalize(z, maximum, mass, shard, valid, total_rows)
            return
        super().sharded_normalize(z, maximum, mass, shard, valid, total_rows)

    def assign_draft_token_budget(
        self,
        confidence_probs: torch.Tensor,
        idx_mapping: torch.Tensor,
        capacities: torch.Tensor,
        draft_budget: int,
        survival_scratch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Assign per-request AV draft budgets on GPU using Triton."""
        num_reqs = int(idx_mapping.numel())
        if num_reqs == 0:
            return capacities
        if draft_budget <= 0:
            capacities.zero_()
            return capacities
        if confidence_probs.is_cuda and triton is not None:
            from lmdeploy.pytorch.kernels.cuda.dspark_av import assign_draft_token_budget_triton

            return assign_draft_token_budget_triton(
                confidence_probs, idx_mapping, capacities, draft_budget, survival_scratch
            )
        return super().assign_draft_token_budget(
            confidence_probs, idx_mapping, capacities, draft_budget, survival_scratch
        )

    def can_pack_layout(self, slot_ids: torch.Tensor) -> bool:
        """Return True when slot_ids are on CUDA and Triton is available."""
        return bool(slot_ids.is_cuda and triton is not None)

    def pack_layout(
        self,
        caps: torch.Tensor,
        width: int,
        total: int,
        dense: torch.Tensor | None = None,
        packed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack AV verification offsets, mappings, and token IDs with
        Triton."""
        if triton is not None:
            from lmdeploy.pytorch.kernels.cuda.dspark_av import pack_layout_triton

            return pack_layout_triton(caps, width, total, dense, packed)
        return super().pack_layout(caps, width, total, dense, packed)

    def warmup_av_kernels(self, device: torch.device | str, num_spec_tokens: int = 5) -> None:
        """Warm up Triton AV budget-assignment and layout-packing kernels."""
        dev = torch.device(device)
        if dev.type != 'cuda' or triton is None or not torch.cuda.is_available():
            return
        num_steps = max(1, int(num_spec_tokens))
        max_width = num_steps + 1
        conf = torch.full((2, num_steps), 0.9, dtype=torch.float32, device=dev)
        idx_map = torch.arange(2, dtype=torch.long, device=dev)
        caps = torch.full((2,), num_steps, dtype=torch.int32, device=dev)
        scratch = torch.empty((2 * num_steps,), dtype=torch.int32, device=dev)
        self.assign_draft_token_budget(conf, idx_map, caps, num_steps, scratch)
        for dtype in (torch.long, torch.int32):
            dense = torch.zeros((2, max_width), device=dev, dtype=dtype)
            self.pack_layout(caps, max_width, 2 + num_steps, dense, dense.new_empty(2 + num_steps))

    def warmup_rejection(
        self,
        device: torch.device | str,
        steps: int,
        vocab: int,
        probabilistic: bool,
    ) -> None:
        """Warm up CUDA greedy and probabilistic rejection-sampling kernels."""
        from .op_backend import CudaOpsBackend

        impl = CudaOpsBackend.build_op(RejectionSamplingBuildSpec())
        multinomial_impl = CudaOpsBackend.build_op(MultinomialSamplingBuildSpec())
        ids = torch.zeros((2, steps), device=device, dtype=torch.long)
        bonus = ids.new_zeros(2)
        greedy = torch.zeros(2, dtype=torch.bool, device=device)
        logits = torch.zeros((2, steps, vocab), device=device, dtype=torch.float32)
        draft = torch.full_like(logits, 1. / vocab) if probabilistic else None
        rows = torch.arange(2 * (steps + 1), device=device).view(2, -1)
        seeds = rows[:, 0]
        packed = logits.flatten(0, 1)
        probs = packed.softmax(-1)
        # restore[:, :-1] has a non-unit batch stride, even for truncated rows.
        row_map = rows[:, :-1]
        row_map[1].sub_(1)
        impl.forward_greedy(rows, ids)
        for stride_seeds, mapping in ((bonus, row_map), (seeds, None)):
            multinomial_impl.forward(probs[:2], stride_seeds, stride_seeds)
            for mask in (None, greedy):
                impl.forward(
                    packed if mapping is not None else logits,
                    ids,
                    bonus,
                    is_greedy=mask,
                    random_seeds=stride_seeds,
                    random_offsets=stride_seeds,
                    draft_probs=draft,
                    target_probs_precomputed=probs if mapping is not None else None,
                    target_row_map=mapping,
                )
