# Copyright (c) OpenMMLab. All rights reserved.
"""Backend interface for DeepSeek-V4.1 DSpark draft, AV, and sampling
operators."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch

from .base import BuildSpec


class DSparkOpsImpl(ABC):
    """Device-agnostic operator contract for DeepSeek-V4.1 DSpark."""

    supports_triton_kernels: bool = False
    decode_graph_staging: Any = None

    @abstractmethod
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
        """Pack DSpark sliding-window KV tokens into FP8 ring-buffer slots."""
        raise NotImplementedError

    @abstractmethod
    def unpack_window_tokens_fp8_ref(self, window_state_fp8: torch.Tensor) -> torch.Tensor:
        """Dequantize packed FP8 DSpark sliding-window KV slots to float32."""
        raise NotImplementedError

    @abstractmethod
    def draft_sparse_attention_ref(
        self,
        q_flat: torch.Tensor,
        window_state_fp8: torch.Tensor,
        indices: torch.Tensor,
        topk_len: torch.Tensor,
        attn_sink: torch.Tensor,
        softmax_scale: float,
    ) -> torch.Tensor:
        """Run reference DSpark sliding-window sparse attention over FP8
        cache."""
        raise NotImplementedError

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
        """Run backend DSpark sliding-window sparse attention over FP8
        cache."""
        del sched_meta
        return self.draft_sparse_attention_ref(
            q_flat, window_state_fp8, indices, topk_len, attn_sink, softmax_scale
        )

    def get_draft_mla_metadata(self, device: torch.device) -> Any:
        """Build optional backend scheduling metadata for draft sparse MLA."""
        del device
        return None

    def warmup_draft_sparse_mla(self, device: torch.device, num_local_heads: int) -> None:
        """Warm up draft sparse MLA kernels for the given local head count."""
        del device, num_local_heads

    @abstractmethod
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
        """Build sparse ring-buffer lookup indices for DSpark draft queries."""
        raise NotImplementedError

    @abstractmethod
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
        """Compute target-position and slot metadata for context
        materialization."""
        raise NotImplementedError

    @abstractmethod
    def fused_add_argmax_vocab_i64(
        self,
        local_base: torch.Tensor,
        local_bias: torch.Tensor,
        vocab_start: int,
        valid_local_v: int,
    ) -> torch.Tensor:
        """Fuse Markov base/bias logits addition and vocab argmax over a TP
        shard."""
        raise NotImplementedError

    @abstractmethod
    def sharded_row_max(
        self,
        base: torch.Tensor,
        bias: torch.Tensor,
        out: torch.Tensor,
        valid: int,
    ) -> torch.Tensor:
        """Compute per-row FP32 max of sharded Markov logits over ``[0,
        valid)``."""
        raise NotImplementedError

    @abstractmethod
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
        """Draw a Gumbel-max token and shard statistics from sharded Markov
        logits."""
        raise NotImplementedError

    @abstractmethod
    def sharded_normalize(
        self,
        z: torch.Tensor,
        maximum: torch.Tensor,
        mass: torch.Tensor,
        shard: int,
        valid: int,
        total_rows: int,
    ) -> None:
        """Normalize sharded draft log-probabilities using global max and
        mass."""
        raise NotImplementedError

    @abstractmethod
    def assign_draft_token_budget(
        self,
        confidence_probs: torch.Tensor,
        idx_mapping: torch.Tensor,
        capacities: torch.Tensor,
        draft_budget: int,
        survival_scratch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Assign per-request verified draft budgets from Markov
        confidences."""
        raise NotImplementedError

    def can_pack_layout(self, slot_ids: torch.Tensor) -> bool:
        """Return whether fused GPU AV layout packing is supported for
        slot_ids."""
        del slot_ids
        return False

    @abstractmethod
    def pack_layout(
        self,
        caps: torch.Tensor,
        width: int,
        total: int,
        dense: torch.Tensor | None = None,
        packed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build packed verification geometry and gather live decode token
        IDs."""
        raise NotImplementedError

    def warmup_av_kernels(self, device: torch.device | str, num_spec_tokens: int = 5) -> None:
        """Warm up adaptive-verification budget and packing kernels on
        device."""
        del device, num_spec_tokens

    def warmup_rejection(
        self,
        device: torch.device | str,
        steps: int,
        vocab: int,
        probabilistic: bool,
    ) -> None:
        """Warm up rejection-sampling kernels for the given step and vocab
        size."""
        del device, steps, vocab, probabilistic


@dataclass(frozen=True)
class DSparkOpsBuildSpec(BuildSpec[DSparkOpsImpl]):
    """Build specification for DeepSeek-V4.1 DSpark operators."""


_CACHED_DSPARK_OPS: dict[type, DSparkOpsImpl] = {}


def default_dspark_ops() -> DSparkOpsImpl:
    """Return a cached DSparkOpsImpl for standalone helpers and ``__new__``
    test stubs."""
    from .selector import get_backend

    backend = get_backend()
    ops = _CACHED_DSPARK_OPS.get(backend)
    if ops is None:
        ops = backend.build_op(DSparkOpsBuildSpec())
        _CACHED_DSPARK_OPS[backend] = ops
    return ops
