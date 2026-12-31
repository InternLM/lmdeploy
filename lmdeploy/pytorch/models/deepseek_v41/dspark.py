# Copyright (c) OpenMMLab. All rights reserved.
"""Bundled DeepSeek-V4.1-Flash DSpark (``mtp.0..2``) draft model and helpers.

Implements:
- Two-region compact SWA draft ring (``128`` persistent Region A + ``8`` scratch
  Region B + ``8`` alignment rows = ``144`` rows per slot, zero paged blocks,
  zero anchor aliasing, zero rejected rows persisted in Region A).
- Exact ``mtp.2.confidence_head`` (``[1, 5376]`` FP32 over pre-norm hc-collapsed
  hidden ``5120`` + input-token ``markov_embed`` ``256``, ``sigmoid`` probs).
- Greedy (single-graph capturable) and probabilistic (Gumbel-max) sequential
  Markov drafting with optional dense ``draft_probs``.
- Zero-restream 3-shard S3/local loading (``00044..00046``, exact ``2,401`` keys)
  and coupled target+draft prefix-cache state checkpoint compatibility.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from contextlib import contextmanager
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.profiler import record_function

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.dspark import DSparkOpsBuildSpec, default_dspark_ops
from lmdeploy.pytorch.backends.rotary_embedding import RopeType
from lmdeploy.pytorch.consts import (
    V4_FLASHMLA_D_NOPE,
    V4_FLASHMLA_D_ROPE,
    V4_FLASHMLA_NUM_TILES,
    V4_FLASHMLA_TILE_SIZE,
    V4_PACKED_TOKEN_DIM,
)
from lmdeploy.pytorch.distributed import get_dist_group, get_tp_world_rank
from lmdeploy.pytorch.model_inputs import StepContext, StepContextManager
from lmdeploy.pytorch.models.deepseek_v4 import DeepseekV4BMM, V4Caches, _load_vector_shard
from lmdeploy.pytorch.models.dspark_heads import build_dspark_head
from lmdeploy.pytorch.models.patch import get_build_model_context
from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMeta, CudaGraphMixin
from lmdeploy.pytorch.nn import ApplyRotaryEmb, HcPrePost, RMSNorm
from lmdeploy.pytorch.nn.embedding import DEFAULT_VOCAB_PADDING_SIZE, ParallelLMHead, pad_vocab_size
from lmdeploy.pytorch.nn.linear import (
    build_colwise_linear,
    build_merged_colwise_linear,
    build_o_proj,
)
from lmdeploy.pytorch.nn.moe import FusedMoEV4FP4
from lmdeploy.pytorch.nn.rotary_embedding import build_rotary_embedding
from lmdeploy.utils import get_logger

from .dspark_config import (
    V41_DSPARK_DEFAULT_WINDOW_SIZE as V41_DSPARK_DEFAULT_WINDOW_SIZE,
)
from .dspark_config import (
    V41_DSPARK_MIN_SCRATCH_ROWS as V41_DSPARK_MIN_SCRATCH_ROWS,
)
from .dspark_config import (
    V41_DSPARK_RING_ALIGNMENT as V41_DSPARK_RING_ALIGNMENT,
)
from .dspark_config import (
    V41_DSPARK_WINDOW_KV_CACHE_NAME as V41_DSPARK_WINDOW_KV_CACHE_NAME,
)
from .dspark_config import (
    DeepseekV41DSparkModelConfigBuilder as DeepseekV41DSparkModelConfigBuilder,
)
from .dspark_config import (
    _cfg_get as _cfg_get,
)
from .dspark_config import (
    _cfg_set as _cfg_set,
)
from .dspark_config import (
    _cfg_to_dict as _cfg_to_dict,
)
from .dspark_config import (
    build_v41_dspark_model_config as build_v41_dspark_model_config,
)
from .dspark_config import (
    compute_v41_dspark_ring_capacity as compute_v41_dspark_ring_capacity,
)
from .dspark_config import (
    has_bundled_v41_dspark_config as has_bundled_v41_dspark_config,
)
from .dspark_config import (
    is_deepseek_v41_bundled_dspark as is_deepseek_v41_bundled_dspark,
)
from .dspark_config import (
    prepare_v41_dspark_hf_config as prepare_v41_dspark_hf_config,
)
from .dspark_config import (
    validate_v41_dspark_prefix_config as validate_v41_dspark_prefix_config,
)
from .model import (
    V41Args,
    V41CheckpointMixin,
    V41MoE,
    _apply_rotary_single_inplace,
    _local_expert_id,
    _local_update_key,
    _plain_head_dtype,
    _set_default_dtype,
)

try:
    from .model import V41GroupedWoA as _V41GroupedWoA
except ImportError:  # Base commits before Stack-1 V41GroupedWoA landed
    _V41GroupedWoA = DeepseekV4BMM

logger = get_logger('lmdeploy')

_MTP_KEY_RE = re.compile(r'\Amtp\.(\d+)\.([^\r\n]+)\Z')
_VOCAB_ID_BITS = 24
_VOCAB_ID_MASK = (1 << _VOCAB_ID_BITS) - 1
_CTX_MAT_GRAPH_BUCKETS = (8, 16, 32, 64, 128, 256, 384, 512, 768)
_CTX_MAT_MAX_TOKENS = _CTX_MAT_GRAPH_BUCKETS[-1]


def _init_proposal_seed(deterministic: bool) -> int:
    """Share one unsigned Philox seed across the attention TP vocabulary
    shards."""
    seed = 0xD5A4C0DE if deterministic else torch.initial_seed()
    tp, _ = get_tp_world_rank('attn')
    if tp <= 1 or not dist.is_initialized():
        return seed
    tp_group = get_dist_group('attn')
    group = getattr(tp_group, 'cpu_group', None)
    device = 'cpu'
    if group is None:
        group = getattr(tp_group, 'gpu_group', None)
        if group is None and dist.get_world_size() == tp:
            group = dist.group.WORLD
        if group is not None and dist.get_backend(group) == 'nccl':
            device = 'cuda'
    if group is None or dist.get_world_size(group) != tp:
        raise RuntimeError('DSpark requires a matching attention TP group to share proposal seeds.')
    # Gloo supports signed int64. Split the seed to preserve the high bit.
    bits = torch.tensor([seed >> 32, seed & 0xFFFFFFFF], dtype=torch.int64, device=device)
    dist.broadcast(bits, src=dist.get_global_rank(group, 0), group=group)
    high, low = bits.tolist()
    return (high << 32) | low


def _pack_window_tokens_fp8_ref(
    kv_tokens: torch.Tensor,
    window_state_fp8: torch.Tensor,
    slot: torch.Tensor,
    positions: torch.Tensor,
    *,
    dst2_cache: torch.Tensor | None = None,
    slot2: torch.Tensor | None = None,
    positions2: torch.Tensor | None = None,
) -> None:
    """Exact pure-PyTorch reference matching ``v4_pack_window.py`` split
    584-byte layout."""
    num_tokens = kv_tokens.size(0)
    if num_tokens == 0:
        return

    def _pack_one(cache_t: torch.Tensor, slot_t: torch.Tensor, pos_t: torch.Tensor) -> None:
        num_slots, ring_cap, _ = cache_t.shape
        nope_rope_stride = V4_FLASHMLA_D_NOPE + 2 * V4_FLASHMLA_D_ROPE  # 576
        flat = cache_t.view(torch.uint8).view(num_slots, ring_cap * V4_PACKED_TOKEN_DIM)
        nope_rope = flat[:, : ring_cap * nope_rope_stride].view(num_slots, ring_cap, nope_rope_stride)
        nope_view = nope_rope[:, :, :V4_FLASHMLA_D_NOPE].view(torch.float8_e4m3fn)
        rope_view = nope_rope[:, :, V4_FLASHMLA_D_NOPE:].view(torch.bfloat16)
        scale_view = flat[:, ring_cap * nope_rope_stride :].view(num_slots, ring_cap, 8)

        valid = (slot_t >= 0) & (pos_t >= 0)
        if not bool(valid.any().item()):
            return
        v_slot = slot_t[valid].long()
        v_pos = pos_t[valid].long()
        v_kv = kv_tokens[valid]

        rope_view[v_slot, v_pos] = v_kv[:, V4_FLASHMLA_D_NOPE:].to(torch.bfloat16)
        nope = v_kv[:, :V4_FLASHMLA_D_NOPE].float().view(-1, V4_FLASHMLA_NUM_TILES, V4_FLASHMLA_TILE_SIZE)
        amax = nope.abs().amax(dim=-1)
        scale_inv = (amax / 448.0).clamp_min(1e-4)
        ceil_log2 = torch.ceil(torch.log2(scale_inv))
        scale_inv = torch.exp2(ceil_log2)
        scale_bytes = (ceil_log2.to(torch.int32) + 127).clamp(0, 255).to(torch.uint8)
        quantized = (nope / scale_inv.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape(-1, V4_FLASHMLA_D_NOPE)
        nope_view[v_slot, v_pos] = quantized
        scale_view[v_slot, v_pos, :V4_FLASHMLA_NUM_TILES] = scale_bytes
        scale_view[v_slot, v_pos, V4_FLASHMLA_NUM_TILES] = 0

    _pack_one(window_state_fp8, slot, positions)
    if dst2_cache is not None and slot2 is not None and positions2 is not None:
        _pack_one(dst2_cache, slot2, positions2)


def _unpack_window_tokens_fp8_ref(window_state_fp8: torch.Tensor) -> torch.Tensor:
    """Dequantize split 584-byte FP8 window cache ``[S, R, 584]`` to ``[S, R,
    512]`` FP32."""
    return default_dspark_ops().unpack_window_tokens_fp8_ref(window_state_fp8)


def _pack_window_tokens_fp8(
    kv_tokens: torch.Tensor,
    window_state_fp8: torch.Tensor,
    slot: torch.Tensor,
    positions: torch.Tensor,
    *,
    dst2_cache: torch.Tensor | None = None,
    slot2: torch.Tensor | None = None,
    positions2: torch.Tensor | None = None,
) -> None:
    """Pack DSpark sliding-window KV tokens via the active DSpark ops
    backend."""
    default_dspark_ops().pack_window_tokens_fp8(
        kv_tokens,
        window_state_fp8,
        slot,
        positions,
        dst2_cache=dst2_cache,
        slot2=slot2,
        positions2=positions2,
    )


def _pack_local_argmax_i64_ref(
    local_base: torch.Tensor,
    local_bias: torch.Tensor,
    vocab_start: int,
    valid_local_v: int,
) -> torch.Tensor:
    """Pure PyTorch reference matching the fused TP vocab argmax kernel bit-
    for-bit."""
    from lmdeploy.pytorch.backends.default.dspark import DefaultDSparkOpsImpl

    return DefaultDSparkOpsImpl().fused_add_argmax_vocab_i64(local_base, local_bias, vocab_start, valid_local_v)


def fused_add_argmax_vocab_i64(
    local_base: torch.Tensor,
    local_bias: torch.Tensor,
    vocab_start: int,
    valid_local_v: int,
) -> torch.Tensor:
    """Compute bit-packed ``(max_val, left_argmax_global_id)`` over ``[B,
    valid_local_v]``."""
    return default_dspark_ops().fused_add_argmax_vocab_i64(local_base, local_bias, vocab_start, valid_local_v)


def build_dspark_draft_sparse_indices(
    history_lengths: torch.Tensor,
    slot: torch.Tensor,
    query_len: int,
    window_size: int,
    ring_capacity: int,
    *,
    flashmla_pad_len: int = 1,
    block: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build bidirectional two-region indices ``[B*Q, 1, padded_topk]`` &
    ``topk_len [B*Q]``."""
    return default_dspark_ops().build_draft_sparse_indices(
        history_lengths,
        slot,
        query_len,
        window_size,
        ring_capacity,
        flashmla_pad_len=flashmla_pad_len,
        block=block,
    )


class DSparkConfidenceHead(nn.Module):
    """FP32 acceptance-probability logit head (``mtp.2.confidence_head``).

    Checkpoint stores ``proj.weight`` in BF16 (``[1, 5376]`` when ``with_markov``
    is True, or ``[1, 5120]`` otherwise); this module keeps the parameter in FP32
    and computes ``F.linear(cat([x, markov_embed]).float(), proj.weight)`` matching
    ``meta/inference/model.py:1092-1100``.
    """

    def __init__(
        self,
        hidden_size: int,
        markov_rank: int,
        *,
        with_markov: bool = True,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.with_markov = bool(with_markov)
        self.input_dim = int(hidden_size) + (int(markov_rank) if self.with_markov else 0)
        self.proj = nn.Linear(self.input_dim, 1, bias=False, dtype=torch.float32, device=device)
        self.proj.weight.requires_grad_(False)

    def forward(self, hidden: torch.Tensor, markov_embed: torch.Tensor | None = None) -> torch.Tensor:
        """Return FP32 confidence logits from PRE-NORM collapsed hidden + input
        Markov embed."""
        feat = hidden.float()
        if self.with_markov:
            if markov_embed is None:
                raise ValueError('DSparkConfidenceHead(with_markov=True) requires markov_embed.')
            feat = torch.cat([feat, markov_embed.float()], dim=-1)
        return F.linear(feat, self.proj.weight).squeeze(-1)


class DeepseekV41DSparkAttention(nn.Module):
    """Bidirectional two-region SWA latent attention for DeepSeek-V4.1 DSpark
    stages."""

    def __init__(
        self,
        config: Any,
        stage_id: int,
        args: V41Args,
        ring_capacity: int,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ):
        super().__init__()
        quant_config = getattr(config, 'quantization_config', None)
        world_size, _ = get_tp_world_rank('attn')
        if args.o_groups % world_size != 0:
            raise ValueError(f'o_groups={args.o_groups} must be divisible by attn_tp={world_size}.')
        if args.n_heads % world_size != 0:
            raise ValueError(f'n_heads={args.n_heads} must be divisible by attn_tp={world_size}.')

        self.stage_id = stage_id
        self.n_heads = args.n_heads
        self.n_local_heads = args.n_heads // world_size
        self.head_dim = args.head_dim
        self.q_lora_rank = args.q_lora_rank
        self.rope_head_dim = args.rope_head_dim
        self.n_groups = args.o_groups
        self.n_local_groups = args.o_groups // world_size
        self.o_lora_rank = args.o_lora_rank
        self.window_size = args.window_size
        self.ring_capacity = int(ring_capacity)
        self.softmax_scale = self.head_dim**-0.5

        self.attn_sink = nn.Parameter(
            torch.empty(self.n_local_heads, dtype=torch.float32, device=device), requires_grad=False
        )
        self.attn_sink.weight_loader = _load_vector_shard

        self.wq_a_wkv = build_merged_colwise_linear(
            args.dim,
            [args.q_lora_rank, args.head_dim],
            bias=args.attention_bias,
            dtype=dtype,
            device=device,
            is_tp=False,
            check_dist=False,
            quant_config=quant_config,
            layer_type='attn',
            prefix=f'mtp.{stage_id}.attn.wq_a_wkv',
        )
        self.q_norm = RMSNorm(args.q_lora_rank, args.norm_eps, dtype=dtype, device=device)
        self.wq_b = build_colwise_linear(
            args.q_lora_rank,
            args.n_heads * args.head_dim,
            bias=args.attention_bias,
            dtype=dtype,
            device=device,
            is_tp=True,
            quant_config=quant_config,
            prefix=f'mtp.{stage_id}.attn.wq_b',
        )
        self.kv_norm = RMSNorm(args.head_dim, args.norm_eps, dtype=dtype, device=device)
        self.wo_a = _V41GroupedWoA(
            self.n_groups,
            args.n_heads * args.head_dim // self.n_groups,
            args.o_lora_rank,
            dtype=dtype,
            device=device,
        )
        self.wo_b = build_o_proj(
            args.o_groups * args.o_lora_rank,
            args.dim,
            bias=args.attention_bias,
            dtype=dtype,
            device=device,
            is_tp=True,
            quant_config=quant_config,
            prefix=f'mtp.{stage_id}.attn.wo_b',
        )
        self.apply_rotary = ApplyRotaryEmb(enable_fp32_compute=True)
        self._dspark_ops = get_backend().build_op(DSparkOpsBuildSpec())

    def _sparse_attn_ref(
        self,
        q: torch.Tensor,
        window_state_fp8: torch.Tensor,
        indices: torch.Tensor,
        topk_len: torch.Tensor,
        sched_meta: Any = None,
    ) -> torch.Tensor:
        """Reference FP32 sparse attention with ``attn_sink`` matching
        ``meta/inference/model.py``."""
        del sched_meta
        return self._dspark_ops.draft_sparse_attention_ref(
            q, window_state_fp8, indices, topk_len, self.attn_sink, self.softmax_scale
        )

    def forward(
        self,
        x: torch.Tensor,
        window_state_fp8: torch.Tensor,
        write_slot: torch.Tensor,
        write_pos: torch.Tensor,
        indices: torch.Tensor,
        topk_len: torch.Tensor,
        rotary_pos_emb: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        sched_meta: Any = None,
    ) -> torch.Tensor:
        """Run bidirectional draft attention over Region A (history) + Region B
        (draft)."""
        rd = self.rope_head_dim
        cos, sin, neg_sin = rotary_pos_emb
        total_tokens = x.size(0) * x.size(1)
        if total_tokens == 0:
            return x.new_empty(x.shape)

        q_a, kv_in = self.wq_a_wkv(x).split((self.q_lora_rank, self.head_dim), dim=-1)
        qr = self.q_norm(q_a)
        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
        kv = self.kv_norm(kv_in)

        if q.is_cuda and q.size(0) == 1:
            self.apply_rotary(
                q[0, :, :, -rd:],
                kv[0, :, None, -rd:],
                cos,
                sin,
                inplace=True,
                complex_mode=True,
            )
        else:
            q_rope = q[..., -rd:]
            kv_rope = kv[..., -rd:]
            q_3d, kv_3d = self.apply_rotary(
                q_rope.reshape(total_tokens, self.n_local_heads, rd),
                kv_rope.reshape(total_tokens, 1, rd),
                cos,
                sin,
                inplace=False,
                complex_mode=True,
            )
            q[..., -rd:] = q_3d.reshape_as(q_rope)
            kv[..., -rd:] = kv_3d.reshape_as(kv_rope)

        # Write ephemeral draft query KV ONLY to Region B (rows >= window_size),
        # leaving persistent Region A (rows 0..window_size-1) untouched.
        self._dspark_ops.pack_window_tokens_fp8(
            kv.reshape(total_tokens, self.head_dim), window_state_fp8, write_slot, write_pos
        )

        q_flat = q.reshape(total_tokens, self.n_local_heads, self.head_dim).contiguous()
        if q.is_cuda:
            out_3d = self._run_cuda_sparse_attn(q_flat, window_state_fp8, indices, topk_len, sched_meta=sched_meta)
        else:
            out_3d = self._sparse_attn_ref(q_flat, window_state_fp8, indices, topk_len)
        out = out_3d.view(x.size(0), x.size(1), self.n_local_heads, self.head_dim)

        # Apply inverse RoPE exactly once before grouped wo_a BMM.
        _apply_rotary_single_inplace(self.apply_rotary, out[..., -rd:], cos, neg_sin)
        proj_in = out.view(total_tokens, self.n_local_groups, -1)
        proj_out = proj_in.new_empty(*proj_in.shape[:-1], self.o_lora_rank)
        self.wo_a(proj_in, proj_out)
        return self.wo_b(proj_out.flatten(-2, -1).view(x.size(0), x.size(1), -1))

    def _run_cuda_sparse_attn(
        self,
        q_flat: torch.Tensor,
        window_state_fp8: torch.Tensor,
        indices: torch.Tensor,
        topk_len: torch.Tensor,
        sched_meta: Any = None,
    ) -> torch.Tensor:
        """Dispatch draft sparse attention to the DSpark ops backend."""
        return self._dspark_ops.draft_sparse_attention(
            q_flat,
            window_state_fp8,
            indices,
            topk_len,
            self.attn_sink,
            self.softmax_scale,
            sched_meta=sched_meta,
        )


class DeepseekV41DSparkBlock(nn.Module):
    """Single ``mtp.{i}`` DSpark decoder block (SWA attention + 128-expert
    top-3 MoE + mHC)."""

    def __init__(
        self,
        config: Any,
        stage_id: int,
        args: V41Args,
        ring_capacity: int,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ):
        super().__init__()
        self.stage_id = stage_id
        self.norm_eps = args.norm_eps
        self.hc_mult = args.hc_mult
        self.hc_eps = args.hc_eps
        self.hc_sinkhorn_iters = args.hc_sinkhorn_iters
        self.enable_deterministic = get_build_model_context().enable_deterministic

        self.attn = DeepseekV41DSparkAttention(config, stage_id, args, ring_capacity, dtype=dtype, device=device)
        self.ffn = V41MoE(config, stage_id, args, dtype=dtype, device=device)
        self.attn_norm = RMSNorm(args.dim, args.norm_eps, dtype=dtype, device=device)
        self.ffn_norm = RMSNorm(args.dim, args.norm_eps, dtype=dtype, device=device)
        self.hc_prepost = HcPrePost(args.hc_mult, args.hc_sinkhorn_iters, args.hc_eps)

        mix_hc = (2 + args.hc_mult) * args.hc_mult
        hc_dim = args.hc_mult * args.dim
        with _set_default_dtype(torch.float32):
            self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, device=device), requires_grad=False)
            self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, device=device), requires_grad=False)
            self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, device=device), requires_grad=False)
            self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, device=device), requires_grad=False)
            self.hc_attn_scale = nn.Parameter(torch.empty(3, device=device), requires_grad=False)
            self.hc_ffn_scale = nn.Parameter(torch.empty(3, device=device), requires_grad=False)
        self.register_buffer('_hc_attn_fn_hi', None, persistent=False)
        self.register_buffer('_hc_attn_fn_lo', None, persistent=False)
        self.register_buffer('_hc_ffn_fn_hi', None, persistent=False)
        self.register_buffer('_hc_ffn_fn_lo', None, persistent=False)

    def update_weights(self) -> None:
        """Refresh shifted-mHC split weight views after draft weights load."""
        hc_impl = self.hc_prepost.impl
        if self.enable_deterministic or self.hc_attn_fn.device.type != 'cuda':
            self._hc_attn_fn_hi = self._hc_attn_fn_lo = None
            self._hc_ffn_fn_hi = self._hc_ffn_fn_lo = None
            return
        attn_split = hc_impl.split_hc_fn_bf16x2(self.hc_attn_fn.detach())
        ffn_split = hc_impl.split_hc_fn_bf16x2(self.hc_ffn_fn.detach())
        if attn_split is None or ffn_split is None:
            self._hc_attn_fn_hi = self._hc_attn_fn_lo = None
            self._hc_ffn_fn_hi = self._hc_ffn_fn_lo = None
            return
        self._hc_attn_fn_hi, self._hc_attn_fn_lo = attn_split
        self._hc_ffn_fn_hi, self._hc_ffn_fn_lo = ffn_split

    def compute_hc_mixes(
        self,
        x: torch.Tensor,
        fn: torch.Tensor,
        fn_hi: torch.Tensor | None,
        fn_lo: torch.Tensor | None,
        scale: torch.Tensor,
        base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute hyper-connection mixes for a DSpark draft transformer
        block."""
        hc_impl = self.hc_prepost.impl
        num_tokens = x.numel() // (x.size(-2) * x.size(-1))
        if (
            not self.enable_deterministic
            and fn_hi is not None
            and fn_lo is not None
            and num_tokens > hc_impl.shifted_mhc_max_tokens
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and fn_hi.device == x.device
        ):
            fused = hc_impl.hc_mixes_prefill(
                x,
                fn_hi,
                fn_lo,
                scale,
                base,
                rms_norm_eps=self.norm_eps,
                hc_eps=self.hc_eps,
                hc_mult=self.hc_mult,
                sinkhorn_iters=self.hc_sinkhorn_iters,
            )
            if fused is not None:
                return fused
        return self.hc_prepost.hc_mixes(x, fn, scale, base, self.norm_eps)


@torch.no_grad()
def _sample_gumbel_max(
    logits: torch.Tensor,
    temperature: torch.Tensor | float | None,
    is_greedy: torch.Tensor | None,
    *,
    probs_out: torch.Tensor | None = None,
    work_f32: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sample next token IDs supporting mixed greedy/probabilistic rows (zero
    host sync)."""
    if temperature is None:
        return logits.argmax(dim=-1), None
    bsz, vocab = logits.shape
    if work_f32 is not None and work_f32.shape[0] >= bsz and work_f32.shape[1] >= vocab:
        buf = work_f32[:bsz, :vocab]
    else:
        buf = torch.empty((bsz, vocab), dtype=torch.float32, device=logits.device)
    buf.copy_(logits)
    row_max = buf.amax(dim=-1, keepdim=True)
    row_max = torch.where(torch.isinf(row_max), torch.zeros_like(row_max), row_max)
    buf.sub_(row_max)
    if isinstance(temperature, torch.Tensor):
        temp = temperature.float().clamp_min(1e-5).unsqueeze(-1)
        buf.div_(temp)
    else:
        t_val = max(float(temperature), 1e-5)
        if t_val != 1.0:
            buf.div_(t_val)
    if probs_out is not None:
        probs = probs_out
        torch.softmax(buf, dim=-1, out=probs)
    else:
        probs = torch.softmax(buf, dim=-1)
    buf.exponential_(1.0, generator=generator)
    torch.div(probs, buf, out=buf)
    sampled_ids = buf.argmax(dim=-1)
    if is_greedy is not None:
        greedy_ids = logits.argmax(dim=-1)
        sampled_ids = torch.where(is_greedy, greedy_ids, sampled_ids)
    return sampled_ids, probs


class DeepseekV41DSparkModel(V41CheckpointMixin, nn.Module, CudaGraphMixin):
    """Bundled DeepSeek-V4.1-Flash DSpark (``mtp.0..2``) draft model."""

    supports_deferred_step_meta = True
    # Validate the whole checkpoint before touching any packed child weights.
    owns_weight_finalization = True
    has_own_output_head = False
    supports_full_context_materialization = True
    prefer_pageable_cpu_offload = True
    adaptive_verification_uses_draft_logits = False
    _defer_context_graph_reset = False

    def __init__(
        self,
        config: Any,
        ctx_mgr: StepContextManager,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ):
        """Build the draft stages and initialize a shared attention TP sampling
        stream."""
        super().__init__()
        self.config = config
        self.ctx_mgr = ctx_mgr
        self.dtype = dtype or torch.bfloat16
        self.device = torch.device(device) if isinstance(device, str) else device
        self.quantization_config = getattr(config, 'quantization_config', None)
        build_ctx = get_build_model_context()
        self.enable_deterministic = bool(getattr(build_ctx, 'enable_deterministic', False))

        ctx_layers = tuple(getattr(build_ctx.spec_model_ctx, 'target_aux_hidden_state_layers', ()) or ())
        cfg_layers = tuple(getattr(config, 'target_layer_ids', None) or getattr(config, 'dspark_target_layer_ids', ()))
        target_layer_ids = ctx_layers or cfg_layers
        if not target_layer_ids:
            raise ValueError('DeepseekV41DSparkModel requires target_layer_ids (e.g. (37, 38, 39)).')
        self.target_layer_ids: tuple[int, ...] = tuple(int(i) for i in target_layer_ids)

        num_stages = int(getattr(config, 'num_nextn_predict_layers', getattr(config, 'num_hidden_layers', 3)))
        self.num_stages = num_stages
        self.dspark_sample_from_anchor = bool(getattr(config, 'dspark_sample_from_anchor',
                                                      getattr(config, 'sample_from_anchor', True)))
        block_size = int(getattr(config, 'block_size', getattr(config, 'dspark_block_size', 5)))
        self.dspark_num_speculative_tokens = int(getattr(config, 'dspark_num_speculative_tokens', block_size))
        default_q_len = (
            self.dspark_num_speculative_tokens
            if self.dspark_sample_from_anchor
            else self.dspark_num_speculative_tokens + 1
        )
        self.dspark_draft_query_len = int(getattr(config, 'dspark_draft_query_len', default_q_len))
        self.draft_sample_method = str(getattr(config, 'dspark_draft_sample_method', None) or 'probabilistic').lower()

        sliding_window = int(getattr(config, 'sliding_window', V41_DSPARK_DEFAULT_WINDOW_SIZE))
        ring_cap = int(
            getattr(config, 'v41_dspark_ring_capacity', None)
            or getattr(config, 'v4_ring_storage_capacity', None)
            or compute_v41_dspark_ring_capacity(sliding_window, max(block_size, self.dspark_draft_query_len))
        )
        min_cap = compute_v41_dspark_ring_capacity(sliding_window, max(block_size, self.dspark_draft_query_len))
        if ring_cap < min_cap:
            raise ValueError(
                f'DeepseekV41DSparkModel requires two-region ring_capacity >= {min_cap}, got {ring_cap}.'
            )
        self.ring_storage_capacity = ring_cap

        # Draft MoE dimensions come strictly from dspark_* fields (128/3), not target (384/6).
        n_routed_experts = int(getattr(config, 'dspark_n_routed_experts', None) or getattr(config, 'n_routed_experts'))
        n_activated = int(
            getattr(config, 'dspark_num_experts_per_tok', None)
            or getattr(config, 'dspark_n_activated_experts', None)
            or getattr(config, 'num_experts_per_tok')
        )
        self.args = V41Args(
            dim=int(config.hidden_size),
            n_heads=int(config.num_attention_heads),
            vocab_size=int(config.vocab_size),
            moe_inter_dim=int(config.moe_intermediate_size),
            n_layers=num_stages,
            n_routed_experts=n_routed_experts,
            n_shared_experts=int(getattr(config, 'n_shared_experts', 1)),
            n_activated_experts=n_activated,
            score_func=str(getattr(config, 'scoring_func', 'sqrtsoftplus')),
            norm_topk_prob=bool(getattr(config, 'norm_topk_prob', True)),
            route_scale=float(getattr(config, 'routed_scaling_factor', 1.5)),
            swiglu_limit=float(getattr(config, 'swiglu_limit', 10.0)),
            q_lora_rank=int(config.q_lora_rank),
            head_dim=int(config.head_dim),
            rope_head_dim=int(config.qk_rope_head_dim),
            norm_eps=float(getattr(config, 'rms_norm_eps', 1e-20)),
            o_groups=int(config.o_groups),
            o_lora_rank=int(config.o_lora_rank),
            window_size=sliding_window,
            compress_ratios=tuple(0 for _ in range(num_stages)),
            kv_source_layer_ids=(),
            index_source_layer_ids=(),
            compress_rope_theta=float(getattr(config, 'compress_rope_theta', 160000.0)),
            original_seq_len=int(getattr(config, 'max_position_embeddings', 1048576)),
            max_position_embeddings=int(getattr(config, 'max_position_embeddings', 1048576)),
            rope_theta=float(getattr(config, 'rope_theta', 10000.0)),
            rope_factor=1.0,
            beta_fast=32,
            beta_slow=1,
            index_n_heads=int(getattr(config, 'index_n_heads', 32)),
            index_head_dim=int(getattr(config, 'index_head_dim', 128)),
            index_topk=int(getattr(config, 'index_topk', 512)),
            candidate_source_layer_id=-1,
            candidate_topk_blocks=0,
            candidate_block_size=8,
            hc_mult=int(getattr(config, 'hc_mult', 4)),
            hc_sinkhorn_iters=int(getattr(config, 'hc_sinkhorn_iters', 20)),
            hc_eps=float(getattr(config, 'hc_eps', 1e-6)),
            attention_bias=bool(getattr(config, 'attention_bias', False)),
            engram_compressed_vocab_size=int(getattr(config, 'engram_compressed_vocab_size', 99092)),
            engram_pad_token_id=int(getattr(config, 'engram_pad_token_id', 2)),
        )

        self.main_proj = build_colwise_linear(
            self.args.dim * len(self.target_layer_ids),
            self.args.dim,
            bias=False,
            dtype=self.dtype,
            device=self.device,
            is_tp=False,
            check_dist=False,
            quant_config=self.quantization_config,
            prefix='mtp.0.main_proj',
        )
        self.main_norm = RMSNorm(self.args.dim, self.args.norm_eps, dtype=self.dtype, device=self.device)
        # Fuse all stages' context wkv projections into one GEMM (5120 -> 3 * 512).
        self.context_wkv_proj = build_merged_colwise_linear(
            self.args.dim,
            [self.args.head_dim] * self.num_stages,
            bias=self.args.attention_bias,
            dtype=self.dtype,
            device=self.device,
            is_tp=False,
            check_dist=False,
            quant_config=self.quantization_config,
            prefix='context_wkv_proj',
        )
        self.layers = nn.ModuleList([
            DeepseekV41DSparkBlock(config, idx, self.args, self.ring_storage_capacity, dtype=self.dtype,
                                   device=self.device)
            for idx in range(self.num_stages)
        ])
        self.norm = RMSNorm(self.args.dim, self.args.norm_eps, dtype=self.dtype, device=self.device)
        self.markov_head = build_dspark_head(config, dtype=self.dtype, device=self.device)
        # Shard markov_w2 across attn_tp so greedy drafting avoids the 66 MB
        # unsharded weight read & 83 MB full-vocab all-gather per step.
        attn_tp_ws, _ = get_tp_world_rank('attn')
        draft_vocab = int(getattr(config, 'draft_vocab_size', self.args.vocab_size) or self.args.vocab_size)
        if (
            self.markov_head.head_type == 'vanilla'
            and draft_vocab == self.args.vocab_size
            and pad_vocab_size(draft_vocab, DEFAULT_VOCAB_PADDING_SIZE) % max(attn_tp_ws, 1) == 0
        ):
            self.markov_head.markov_w2 = ParallelLMHead(
                draft_vocab,
                int(config.markov_rank),
                bias=False,
                dtype=self.dtype,
                device=self.device,
                is_tp=True,
            )

        enable_conf = bool(getattr(config, 'enable_confidence_head', True))
        with_markov = bool(getattr(config, 'confidence_head_with_markov', True))
        self.confidence_head: DSparkConfidenceHead | None = (
            DSparkConfidenceHead(
                self.args.dim,
                int(config.markov_rank),
                with_markov=with_markov,
                device=self.device,
            )
            if enable_conf
            else None
        )
        self.rotary_emb_plain = build_rotary_embedding(
            dim=self.args.rope_head_dim,
            max_position_embeddings=self.args.max_position_embeddings,
            base=self.args.rope_theta,
            emb_type=RopeType.Default,
            device=self.device,
        )

        # Shared target modules stored OUTSIDE nn.Module._modules so named_parameters()
        # and sleep()/to(cpu) never duplicate or double-offload target embed/head.
        object.__setattr__(self, '_shared_embed', None)
        object.__setattr__(self, '_shared_head', None)
        object.__setattr__(self, '_draft_probs_scratch', None)
        self._sample_work_f32 = None
        self._sample_probs_f32 = None
        self._proposal_z = None
        self._proposal_gather = None
        self._proposal_row_max = None
        self._proposal_seed = _init_proposal_seed(self.enable_deterministic)
        # Reserve a Philox namespace above the AR/acceptance/recovery streams.
        self._proposal_counter = 1 << 48

        self._load_buffers: dict[str, torch.Tensor] = {}
        self._loaded_checkpoint_keys: set[str] = set()
        self._auto_quantized_scale_keys: set[str] = set()
        self._confidence_head_loaded: bool = False
        self._has_completed_initial_load: bool = False
        self._weights_materialized: bool = False
        self._initial_load_completed_this_update: bool = False
        self._in_online_weight_update: bool = False
        self._wrote_weights_in_update = False
        self._online_write_generation: int = 0
        self._pre_update_materialized: bool = False
        self._clear_online_fp8_pairs()
        self._shifted_mhc_warmed: bool = False
        self._ctx_mat_graphs: dict[tuple[Any, ...], torch.cuda.CUDAGraph] = {}
        self._ctx_mat_graph_pool: Any = None
        self._ctx_mat_bufs: dict[str, torch.Tensor] | None = None
        self._dspark_ops = get_backend().build_op(DSparkOpsBuildSpec())

    def _iter_unique_moe_workspace_owners(self):
        """Yield deduplicated MegaMoE runners/impls owning shared symmetric
        workspaces."""
        seen: set[int] = set()
        for layer in self.layers:
            ffn = getattr(layer, 'ffn', None)
            experts = getattr(ffn, 'experts', None)
            impl = getattr(experts, 'impl', None)
            if impl is None:
                continue
            owner = getattr(impl, 'runner', None)
            target = owner if owner is not None else impl
            tid = id(target)
            if tid not in seen:
                seen.add(tid)
                yield target

    def _are_weights_materialized(self) -> bool:
        """Return whether draft weights are materialized on a non-meta device
        and repacked."""
        if not self._weights_materialized:
            return False
        for layer in self.layers:
            if layer.hc_attn_fn.device.type == 'meta':
                return False
            impl = getattr(layer.ffn.experts, 'impl', None)
            gate_up_w = getattr(getattr(layer.ffn.experts, 'gate_up', None), 'weight', None)
            if (
                gate_up_w is not None
                and gate_up_w.device.type == 'cuda'
                and bool(getattr(impl, 'requires_weight_repack', False))
                and not bool(getattr(impl, '_repacked', False))
            ):
                return False
        return True

    def support_cuda_graph(self, *args, **kwargs) -> bool:
        """Disable draft CUDA graphs before weights are
        materialized/repacked."""
        if not self._are_weights_materialized():
            return False
        return super().support_cuda_graph(*args, **kwargs)

    def graph_capture_signature(self) -> tuple | None:
        """Include private context graphs and their static inputs in the
        storage vote."""
        derived = super().graph_capture_signature()
        graphs = getattr(self, '_ctx_mat_graphs', None) or {}
        buffers = getattr(self, '_ctx_mat_bufs', None) or {}
        if derived is None or (graphs and not buffers) or any(t.is_meta for t in buffers.values()):
            return None
        inputs = tuple((key, t.data_ptr(), t.shape, t.stride(), t.dtype, t.device)
                       for key, t in buffers.items())
        return derived, tuple((key, id(graph)) for key, graph in graphs.items()), inputs

    @contextmanager
    def defer_context_graph_reset(self):
        """Let the agent invalidate private and full graphs together after the
        storage vote."""
        previous = self._defer_context_graph_reset
        self._defer_context_graph_reset = True
        try:
            yield
        finally:
            self._defer_context_graph_reset = previous

    def clear_context_materialize_graphs(self) -> None:
        """Synchronize and release rank-local context-materialization CUDA
        graphs."""
        graphs = getattr(self, '_ctx_mat_graphs', None)
        if graphs:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            graphs.clear()
        self._ctx_mat_graph_pool = None
        self._ctx_mat_bufs = None

    def sync_shared_target_weights(self, target_model: nn.Module) -> None:
        """Rebind the complete modules, including scales and finalized kernel
        state."""
        embed = target_model.get_input_embeddings()
        head = getattr(target_model, 'head', None)
        if head is None:
            head = getattr(target_model, 'lm_head', None)
        if embed is None or head is None:
            raise RuntimeError('Bundled DSpark requires both target embedding and output head.')
        if not self._defer_context_graph_reset:
            self.clear_context_materialize_graphs()
        self.set_input_embeddings(embed)
        self.set_output_head(head)

    def detach_shared_target_weights(self) -> None:
        """The target owns these modules and may replace them on level-2
        wakeup."""
        object.__setattr__(self, '_shared_embed', None)
        object.__setattr__(self, '_shared_head', None)

    def _apply(self, fn, recurse=True):
        # Module.to may replace Parameter objects on device transitions.
        # Preserve shard loaders for a subsequent explicit MTP update.
        """Preserve custom weight_loader hooks across nn.Module._apply
        transforms."""
        loaders = {name: param.weight_loader for name, param in self.named_parameters()
                   if hasattr(param, 'weight_loader')}
        result = super()._apply(fn, recurse=recurse)
        for name, param in self.named_parameters():
            if name in loaders and not hasattr(param, 'weight_loader'):
                param.weight_loader = loaders[name]
        return result

    def set_input_embeddings(self, embed_tokens: nn.Module) -> None:
        """Bind the shared target model token embedding module onto the
        draft."""
        object.__setattr__(self, '_shared_embed', embed_tokens)

    def get_input_embeddings(self) -> nn.Module | None:
        """Return the shared target token embedding module bound to the
        draft."""
        return getattr(self, '_shared_embed', None)

    def set_output_head(self, output_head: nn.Module) -> None:
        """Bind the shared target model LM head module onto the draft."""
        if output_head is None:
            raise RuntimeError('DeepseekV41DSparkModel requires the target output head.')
        object.__setattr__(self, '_shared_head', output_head)

    def get_output_head(self) -> nn.Module | None:
        """Return the shared target LM head module bound to the draft."""
        return getattr(self, '_shared_head', None)

    @property
    def has_confidence_head(self) -> bool:
        """Return whether the draft model includes a Markov confidence head."""
        return self.confidence_head is not None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed input token IDs using the shared target embedding table."""
        embed = self.get_input_embeddings()
        if embed is None:
            raise RuntimeError('DeepseekV41DSparkModel requires target-shared embeddings.')
        return embed(input_ids)

    def _compute_rotary_pair(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute cosine, sine, and negated sine rotary embeddings for
        positions."""
        half = self.args.rope_head_dim // 2
        rope_ref = torch.empty(0, dtype=torch.float32, device=position_ids.device)
        pos_2d = position_ids.reshape(1, -1)
        cos, sin = self.rotary_emb_plain(rope_ref, pos_2d)
        return cos[0, :, :half].contiguous(), sin[0, :, :half].contiguous()

    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        """Compute ``main_x = main_norm(main_proj(target_hidden))``."""
        expected = self.args.dim * len(self.target_layer_ids)
        if target_hidden.ndim != 2 or target_hidden.size(-1) != expected:
            raise ValueError(
                f'DeepseekV41DSparkModel target_hidden width mismatch: expected {expected}, '
                f'got {tuple(target_hidden.shape)}.'
            )
        return self.main_norm(self.main_proj(target_hidden))

    def _run_context_kv_proj_and_pack(
        self,
        target_hidden: torch.Tensor,
        pos_1d: torch.Tensor,
        tok_slot: torch.Tensor,
        tok_ring_pos: torch.Tensor,
        window_states: tuple[torch.Tensor, ...],
        *,
        tok_slot2: torch.Tensor | None = None,
        tok_ring_pos2: torch.Tensor | None = None,
    ) -> None:
        """Project ``target_hidden`` to 3-stage KV, apply RoPE, and pack into
        Region A."""
        main_x = self.project_target_hidden(target_hidden)
        all_kv = self.context_wkv_proj(main_x).split(self.args.head_dim, dim=-1)
        cos, sin = self._compute_rotary_pair(pos_1d)
        rd = self.args.rope_head_dim
        has_dst2 = tok_slot2 is not None and tok_ring_pos2 is not None
        ops = getattr(self, '_dspark_ops', None)
        if ops is None:
            ops = default_dspark_ops()
        for layer, raw_kv, window_state in zip(self.layers, all_kv, window_states):
            kv = layer.attn.kv_norm(raw_kv.contiguous())
            _apply_rotary_single_inplace(layer.attn.apply_rotary, kv[:, None, -rd:], cos, sin)
            ops.pack_window_tokens_fp8(
                kv,
                window_state,
                tok_slot,
                tok_ring_pos,
                dst2_cache=window_state if has_dst2 else None,
                slot2=tok_slot2 if has_dst2 else None,
                positions2=tok_ring_pos2 if has_dst2 else None,
            )

    def _slice_prefill_context_with_internal_save(
        self,
        target_hidden: torch.Tensor,
        q_seqlens: torch.Tensor,
        acc_lens: torch.Tensor,
        state_ids: torch.Tensor,
        *,
        history_lengths: torch.Tensor | None = None,
        target_pos: torch.Tensor | None = None,
        save_dst_slots: torch.Tensor | None = None,
        save_offsets: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ] | None:
        """Slice prefill context rows covering both ``live_slot`` and internal-
        checkpoint ``dst_slot``."""
        device = target_hidden.device
        win = self.args.window_size
        q_host = [int(v) for v in q_seqlens.tolist()]
        acc_host = [max(0, int(v)) for v in acc_lens.tolist()]
        slot_host = [int(v) for v in state_ids.tolist()]
        hist_host = (
            [int(v) for v in history_lengths.tolist()]
            if (target_pos is None and history_lengths is not None)
            else None
        )
        save_dst_host = [int(v) for v in save_dst_slots.tolist()] if save_dst_slots is not None else None
        save_off_host = [int(v) for v in save_offsets.tolist()] if save_offsets is not None else None

        keep_chunks: list[torch.Tensor] = []
        pos_chunks: list[torch.Tensor] = []
        slot_chunks: list[torch.Tensor] = []
        slot2_chunks: list[torch.Tensor] = []
        any_dst2 = False
        offset = 0

        for idx_b, (q_b, a_b, s_b) in enumerate(zip(q_host, acc_host, slot_host)):
            valid_b = min(q_b, a_b)
            live_lo = max(0, valid_b - win)
            live_hi = valid_b
            has_live = s_b >= 0 and live_hi > live_lo

            dst_b = -1
            save_lo = 0
            save_hi = 0
            has_save = False
            if save_dst_host is not None and save_off_host is not None and idx_b < len(save_dst_host):
                dst_b = save_dst_host[idx_b]
                soff_b = save_off_host[idx_b]
                if dst_b >= 0 and 0 < soff_b < q_b:
                    save_end_b = min(soff_b, valid_b)
                    save_lo = max(0, save_end_b - win)
                    save_hi = save_end_b
                    has_save = save_hi > save_lo

            if has_live and has_save:
                any_dst2 = True
                if save_hi >= live_lo:
                    lo = min(save_lo, live_lo)
                    hi = max(save_hi, live_hi)
                    loc = torch.arange(lo, hi, dtype=torch.long, device=device)
                    keep_chunks.append(offset + loc)
                    in_live = (loc >= live_lo) & (loc < live_hi)
                    in_save = (loc >= save_lo) & (loc < save_hi)
                    neg = torch.full_like(loc, -1)
                    slot_chunks.append(torch.where(in_live, torch.full_like(loc, s_b), neg))
                    slot2_chunks.append(torch.where(in_save, torch.full_like(loc, dst_b), neg))
                    if hist_host is not None:
                        pos_chunks.append(hist_host[idx_b] + loc)
                else:
                    for lo_i, hi_i, s1_i, s2_i in (
                        (save_lo, save_hi, -1, dst_b),
                        (live_lo, live_hi, s_b, -1),
                    ):
                        cnt = hi_i - lo_i
                        keep_chunks.append(torch.arange(offset + lo_i, offset + hi_i, dtype=torch.long, device=device))
                        slot_chunks.append(torch.full((cnt,), s1_i, dtype=torch.long, device=device))
                        slot2_chunks.append(torch.full((cnt,), s2_i, dtype=torch.long, device=device))
                        if hist_host is not None:
                            p0 = hist_host[idx_b] + lo_i
                            pos_chunks.append(torch.arange(p0, p0 + cnt, dtype=torch.long, device=device))
            elif has_live:
                cnt = live_hi - live_lo
                keep_chunks.append(torch.arange(offset + live_lo, offset + live_hi, dtype=torch.long, device=device))
                slot_chunks.append(torch.full((cnt,), s_b, dtype=torch.long, device=device))
                slot2_chunks.append(torch.full((cnt,), -1, dtype=torch.long, device=device))
                if hist_host is not None:
                    p0 = hist_host[idx_b] + live_lo
                    pos_chunks.append(torch.arange(p0, p0 + cnt, dtype=torch.long, device=device))
            elif has_save:
                any_dst2 = True
                cnt = save_hi - save_lo
                keep_chunks.append(torch.arange(offset + save_lo, offset + save_hi, dtype=torch.long, device=device))
                slot_chunks.append(torch.full((cnt,), -1, dtype=torch.long, device=device))
                slot2_chunks.append(torch.full((cnt,), dst_b, dtype=torch.long, device=device))
                if hist_host is not None:
                    p0 = hist_host[idx_b] + save_lo
                    pos_chunks.append(torch.arange(p0, p0 + cnt, dtype=torch.long, device=device))
            offset += q_b

        if not keep_chunks:
            return None
        keep_idx = torch.cat(keep_chunks, dim=0)
        sliced_hidden = target_hidden.index_select(0, keep_idx)
        if target_pos is not None:
            pos_1d = target_pos.reshape(-1).to(dtype=torch.long, device=device).index_select(0, keep_idx)
        else:
            pos_1d = torch.cat(pos_chunks, dim=0)
        ring_all = torch.remainder(pos_1d, win)
        neg_all = torch.full_like(ring_all, -1)
        tok_slot = torch.cat(slot_chunks, dim=0)
        tok_ring_pos = torch.where(tok_slot >= 0, ring_all, neg_all)
        if any_dst2:
            tok_slot2 = torch.cat(slot2_chunks, dim=0)
            tok_ring_pos2 = torch.where(tok_slot2 >= 0, ring_all, neg_all)
        else:
            tok_slot2 = None
            tok_ring_pos2 = None
        return sliced_hidden, pos_1d, tok_slot, tok_ring_pos, tok_slot2, tok_ring_pos2

    def _ensure_ctx_mat_bufs(self, device: torch.device, hidden_dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """Allocate or resize static buffers for context-materialization
        graphs."""
        bufs = self._ctx_mat_bufs
        if bufs is not None and (bufs['hidden'].device != device or bufs['hidden'].dtype != hidden_dtype):
            self.clear_context_materialize_graphs()
            bufs = None
        if bufs is None:
            expected_w = self.args.dim * len(self.target_layer_ids)
            with torch.inference_mode(False), torch.no_grad():
                bufs = {
                    'hidden': torch.zeros((_CTX_MAT_MAX_TOKENS, expected_w), dtype=hidden_dtype, device=device),
                    'pos': torch.zeros((_CTX_MAT_MAX_TOKENS,), dtype=torch.int64, device=device),
                    'slot': torch.full((_CTX_MAT_MAX_TOKENS,), -1, dtype=torch.int64, device=device),
                    'ring': torch.full((_CTX_MAT_MAX_TOKENS,), -1, dtype=torch.int64, device=device),
                }
            self._ctx_mat_bufs = bufs
        return bufs

    @staticmethod
    def _ctx_mat_bucket(total_tokens: int) -> int:
        """Select the smallest CUDA graph bucket covering total context
        tokens."""
        for cap in _CTX_MAT_GRAPH_BUCKETS:
            if cap >= total_tokens:
                return cap
        return total_tokens

    def _fill_ctx_meta(
        self,
        history_lengths: torch.Tensor,
        q_seqlens: torch.Tensor,
        accepted_lengths: torch.Tensor,
        state_ids: torch.Tensor,
        target_pos: torch.Tensor | None,
        total_tokens: int,
        cap_tokens: int,
        eff_max_q: int,
        out_pos: torch.Tensor,
        out_slot: torch.Tensor,
        out_ring: torch.Tensor,
    ) -> None:
        """Populate static context-materialization metadata tensors on
        device."""
        ops = getattr(self, '_dspark_ops', None)
        if ops is None:
            ops = default_dspark_ops()
        ops.prepare_ctx_meta(
            history_lengths,
            q_seqlens,
            accepted_lengths,
            state_ids,
            target_pos,
            total_tokens,
            cap_tokens,
            eff_max_q,
            self.args.window_size,
            out_pos,
            out_slot,
            out_ring,
        )

    @record_function('dflash_context_materialize')
    @torch.inference_mode()
    def _context_window_states(self, cache_engine):
        """Resolve per-stage DSpark FP8 sliding-window state cache tensors."""
        state_engine = getattr(cache_engine, 'state_cache_engine', None)
        named_state_caches = None if state_engine is None else state_engine.named_state_caches
        caches = V4Caches(named_state_caches, getattr(cache_engine, 'block_caches', None))
        return tuple(
            caches.state_cache(V41_DSPARK_WINDOW_KV_CACHE_NAME, sid) for sid in range(self.num_stages)
        )

    def _replay_context_graph(self, cap, bufs, window_states):
        """Capture or replay a CUDA graph for DSpark context KV
        materialization."""
        device = bufs['hidden'].device
        key = (cap, tuple(int(w.data_ptr()) for w in window_states), bufs['hidden'].dtype)
        graph = self._ctx_mat_graphs.get(key)
        if graph is not None:
            graph.replay()
            return

        h_view = bufs['hidden'][:cap]
        pos_view = bufs['pos'][:cap]
        slot_view = bufs['slot'][:cap]
        ring_view = bufs['ring'][:cap]
        # Workspace initialization must precede capture.
        with torch.inference_mode(False), torch.no_grad():
            self._run_context_kv_proj_and_pack(h_view, pos_view, slot_view, ring_view, window_states)
            if self._ctx_mat_graph_pool is None:
                self._ctx_mat_graph_pool = torch.cuda.graph_pool_handle()
            cur_stream = torch.cuda.current_stream(device)
            cap_stream = cur_stream if cur_stream != torch.cuda.default_stream(device) else None
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph,
                pool=self._ctx_mat_graph_pool,
                stream=cap_stream,
                capture_error_mode='thread_local',
            ):
                self._run_context_kv_proj_and_pack(h_view, pos_view, slot_view, ring_view, window_states)
        self._ctx_mat_graphs[key] = graph
        graph.replay()

    @torch.no_grad()
    def warmup_decode(self, cache_engine, device, *, eager_mode=False):
        """Cover context sizes independent of the fixed draft query graph."""
        ops = getattr(self, '_dspark_ops', None)
        if ops is None:
            ops = default_dspark_ops()
        if device.type != 'cuda' or not ops.supports_triton_kernels or not self._are_weights_materialized():
            return
        if not eager_mode and not self.enable_deterministic:
            states = self._context_window_states(cache_engine)
            bufs = self._ensure_ctx_mat_bufs(device, self.dtype)
            # Use the actual cache addresses in the replay key, but mask every
            # destination. Re-warmup must never overwrite a live cache slot.
            bufs['slot'].fill_(-1)
            bufs['ring'].fill_(-1)
            bufs['pos'].zero_()
            bufs['hidden'].zero_()
            for cap in reversed(_CTX_MAT_GRAPH_BUCKETS):
                self._replay_context_graph(cap, bufs, states)

        # Probabilistic sampling lives outside the captured draft forward.
        # Run both Philox specializations, including the final TP gather.
        batch = 2
        width = self.dspark_draft_query_len
        hidden = torch.zeros((batch * width, self.args.dim), dtype=self.dtype, device=device)
        tokens = torch.zeros((batch, width), dtype=torch.long, device=device)
        if self.draft_sample_method == 'probabilistic':
            for greedy in (None, torch.zeros(batch, dtype=torch.bool, device=device)):
                self.sample_proposal(hidden, tokens, temperature=1., is_greedy=greedy, return_draft_probs=True)
            # All-greedy policies still use the deterministic Markov route.
            self.sample_proposal(hidden, tokens)
        if get_tp_world_rank('attn')[1] == 0:
            from .dspark_av import warmup_dspark_rejection
            warmup_dspark_rejection(device, self.dspark_num_speculative_tokens, self.args.vocab_size,
                                    self.draft_sample_method == 'probabilistic')

    def materialize_context_direct(
        self,
        context_inputs: Any,
        target_hidden: torch.Tensor,
        cache_engine: Any,
        *,
        accepted_lengths: torch.Tensor | None = None,
        eager_mode: bool = False,
    ) -> None:
        """Fast bundled-DSpark context materialization bypassing
        ``StepContext`` build.

        Eliminates redundant FA3 metadata construction and Python/Triton launch
        overhead via a single-CTA metadata kernel and rank-local (zero-collective)
        CUDA graphs for decode/small-M batches (``T <= 768``).
        """
        if target_hidden.numel() == 0:
            return
        if getattr(context_inputs, 'is_dummy', False) and getattr(context_inputs, 'dp_meta', None) is not None:
            return
        state_ids = getattr(context_inputs, 'state_offsets', None)
        if state_ids is None:
            raise RuntimeError('DeepseekV41DSparkModel context materialization requires state_offsets.')
        window_states = self._context_window_states(cache_engine)

        q_seqlens = context_inputs.seq_length
        history_lengths = context_inputs.history_lengths
        if history_lengths is None:
            history_lengths = torch.zeros_like(q_seqlens)
        acc_lens = q_seqlens if accepted_lengths is None else accepted_lengths
        target_pos = getattr(context_inputs, 'target_position_ids', None)
        max_q_seqlen = getattr(context_inputs, 'max_q_seqlen', None)

        device = target_hidden.device
        bsz = int(q_seqlens.numel())
        total_tokens = int(target_hidden.size(0))
        win = self.args.window_size
        eff_max_q = int(max_q_seqlen) if max_q_seqlen is not None else total_tokens

        # Path A: Long prefill or single-forward internal checkpoint export -> exact O(128..192) tail slicing.
        save_dst_slots = getattr(context_inputs, 'state_save_dst_slots', None)
        save_offsets = getattr(context_inputs, 'state_save_offsets', None)
        has_internal_save = (
            save_dst_slots is not None
            and save_offsets is not None
            and not getattr(context_inputs, 'is_decoding', False)
            and not getattr(context_inputs, 'is_dummy', False)
        )
        is_capturing = target_hidden.is_cuda and torch.cuda.is_current_stream_capturing()
        if (not getattr(context_inputs, 'is_decoding', False) and (eff_max_q > win or has_internal_save)
                and bsz > 0 and not is_capturing):
            sliced = self._slice_prefill_context_with_internal_save(
                target_hidden,
                q_seqlens,
                acc_lens,
                state_ids,
                history_lengths=history_lengths,
                target_pos=target_pos,
                save_dst_slots=save_dst_slots if has_internal_save else None,
                save_offsets=save_offsets if has_internal_save else None,
            )
            if sliced is None:
                return
            sliced_hidden, pos_1d, tok_slot, tok_ring_pos, tok_slot2, tok_ring_pos2 = sliced
            self._run_context_kv_proj_and_pack(
                sliced_hidden,
                pos_1d,
                tok_slot,
                tok_ring_pos,
                window_states,
                tok_slot2=tok_slot2,
                tok_ring_pos2=tok_ring_pos2,
            )
            return

        # Path B: Decode / small-M hot path -> rank-local CUDA graph when eligible.
        ops = getattr(self, '_dspark_ops', None)
        if ops is None:
            ops = default_dspark_ops()
        use_graph = (
            target_hidden.is_cuda
            and not eager_mode
            and not self.enable_deterministic
            and ops.supports_triton_kernels
            and 0 < total_tokens <= _CTX_MAT_MAX_TOKENS
            and 0 < bsz <= 512
            and target_hidden.dtype == self.dtype
            and not torch.cuda.is_current_stream_capturing()
        )
        if use_graph:
            cap = self._ctx_mat_bucket(total_tokens)
            bufs = self._ensure_ctx_mat_bufs(device, target_hidden.dtype)
            bufs['hidden'][:total_tokens].copy_(target_hidden)
            self._fill_ctx_meta(
                history_lengths,
                q_seqlens,
                acc_lens,
                state_ids,
                target_pos,
                total_tokens,
                cap,
                min(eff_max_q, total_tokens),
                bufs['pos'],
                bufs['slot'],
                bufs['ring'],
            )
            self._replay_context_graph(cap, bufs, window_states)
            return

        # Eager / CPU / large-batch fallback (still bypasses StepContext build).
        pos_1d = torch.empty((total_tokens,), dtype=torch.int64, device=device)
        tok_slot = torch.empty((total_tokens,), dtype=torch.int64, device=device)
        tok_ring_pos = torch.empty((total_tokens,), dtype=torch.int64, device=device)
        self._fill_ctx_meta(
            history_lengths,
            q_seqlens,
            acc_lens,
            state_ids,
            target_pos,
            total_tokens,
            total_tokens,
            min(eff_max_q, total_tokens),
            pos_1d,
            tok_slot,
            tok_ring_pos,
        )
        self._run_context_kv_proj_and_pack(target_hidden, pos_1d, tok_slot, tok_ring_pos, window_states)

    @torch.inference_mode()
    def precompute_and_store_context_kv(
        self,
        target_hidden: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values=None,
        attn_metadata=None,
        max_q_seqlen: int | None = None,
        accepted_lengths: torch.Tensor | None = None,
    ) -> None:
        """Materialize committed target context KV into Region A
        (``0..window_size-1``).

        - Prefill optimization: slices only the trailing ``min(accepted_b, window_size)``
          tokens per sequence before ``main_proj`` + ``context_wkv_proj`` (O(128) not O(S)).
        - Decode verify: masks ``local_pos >= accepted_b`` to ``ring_pos = -1`` so rejected
          verify tokens are NEVER written into Region A (zero draft rollback needed).
        """
        del past_key_values
        if target_hidden.numel() == 0:
            return
        context = self.ctx_mgr.current_context()
        state_ids = getattr(context, 'state_offsets', None)
        if state_ids is None:
            raise RuntimeError('DeepseekV41DSparkModel context materialization requires state_offsets.')
        caches = V4Caches(context.named_state_caches, context.block_caches)
        window_states = tuple(
            caches.state_cache(V41_DSPARK_WINDOW_KV_CACHE_NAME, sid) for sid in range(self.num_stages)
        )

        q_seqlens = getattr(attn_metadata, 'q_seqlens', None)
        if q_seqlens is None:
            q_seqlens = getattr(context, 'q_seqlens', None)
        if q_seqlens is None:
            raise RuntimeError('DeepseekV41DSparkModel context materialization requires q_seqlens.')

        if accepted_lengths is None:
            accepted_lengths = getattr(context, 'accepted_lengths', None)
        if accepted_lengths is None:
            accepted_lengths = q_seqlens

        device = target_hidden.device
        pos_1d = position_ids.reshape(-1).to(dtype=torch.long, device=device)
        q_lens_l = q_seqlens.to(dtype=torch.long, device=device)
        acc_lens_l = accepted_lengths.to(dtype=torch.long, device=device).clamp_min(0)
        slots_l = state_ids.to(dtype=torch.long, device=device)
        bsz = int(q_lens_l.numel())
        total_tokens = int(target_hidden.size(0))
        win = self.args.window_size

        # Determine whether to apply exact tail-128 prefill slicing or internal checkpoint save.
        save_dst_slots = getattr(context, 'state_save_dst_slots', None)
        save_offsets = getattr(context, 'state_save_offsets', None)
        has_internal_save = (
            save_dst_slots is not None
            and save_offsets is not None
            and not getattr(context, 'is_decoding', False)
            and not getattr(context, 'is_dummy', False)
        )
        eff_max_q = int(max_q_seqlen) if max_q_seqlen is not None else total_tokens
        is_capturing = target_hidden.is_cuda and torch.cuda.is_current_stream_capturing()
        tok_slot2: torch.Tensor | None = None
        tok_ring_pos2: torch.Tensor | None = None
        if (not getattr(context, 'is_decoding', False) and (eff_max_q > win or has_internal_save)
                and bsz > 0 and not is_capturing):
            sliced = self._slice_prefill_context_with_internal_save(
                target_hidden,
                q_lens_l,
                acc_lens_l,
                slots_l,
                target_pos=pos_1d,
                save_dst_slots=save_dst_slots if has_internal_save else None,
                save_offsets=save_offsets if has_internal_save else None,
            )
            if sliced is None:
                return
            target_hidden, pos_1d, tok_slot, tok_ring_pos, tok_slot2, tok_ring_pos2 = sliced
        else:
            # Graph-safe fixed/small-M path (zero host sync).
            cu_q = torch.zeros((bsz + 1,), dtype=torch.long, device=device)
            if bsz > 0:
                torch.cumsum(q_lens_l, dim=0, out=cu_q[1:])
            tok_seq = torch.repeat_interleave(
                torch.arange(bsz, dtype=torch.long, device=device), q_lens_l, output_size=total_tokens
            )
            local_pos = torch.arange(total_tokens, dtype=torch.long, device=device) - cu_q.index_select(0, tok_seq)
            tok_slot = slots_l.index_select(0, tok_seq)
            tok_acc = acc_lens_l.index_select(0, tok_seq)
            valid_tok = (tok_slot >= 0) & (local_pos < tok_acc)
            tok_ring_pos = torch.where(valid_tok, torch.remainder(pos_1d, win), torch.full_like(pos_1d, -1))

        self._run_context_kv_proj_and_pack(
            target_hidden,
            pos_1d,
            tok_slot,
            tok_ring_pos,
            window_states,
            tok_slot2=tok_slot2,
            tok_ring_pos2=tok_ring_pos2,
        )

    def compute_base_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply final draft RMSNorm and target-shared output head."""
        head = self.get_output_head()
        if head is None:
            raise RuntimeError('DeepseekV41DSparkModel requires the target output head.')
        normed = self.norm(hidden_states)
        head_dtype = _plain_head_dtype(head)
        if head_dtype is not None and normed.dtype != head_dtype:
            normed = normed.to(dtype=head_dtype)
        return head(normed)

    def compute_confidence(
        self,
        pre_norm_hidden: torch.Tensor,
        markov_embeds: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Return FP32 acceptance probabilities ``sigmoid(confidence_head(x,
        markov_embed))``."""
        if self.confidence_head is None:
            return None
        return torch.sigmoid(self.confidence_head(pre_norm_hidden, markov_embeds))

    def _compute_sharded_local_base_logits(
        self,
        sample_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor | None, int, int, Any, bool] | None:
        """Compute TP-local base logits ``[B, K, valid_local_v]`` for
        compatible plain heads."""
        if self.markov_head.head_type != 'vanilla':
            return None
        w2 = self.markov_head.markov_w2
        if not isinstance(w2, ParallelLMHead):
            return None
        if w2.tp > 1 and not w2.all_reduce:
            return None
        vocab_size = int(w2.vocab_size)
        if vocab_size <= 0 or vocab_size >= (1 << _VOCAB_ID_BITS):
            return None
        head = self.get_output_head()
        if head is None or _plain_head_dtype(head) is None:
            return None

        start_idx = int(w2.start_index)
        end_idx = int(w2.end_index)
        valid_local_v = max(0, min(vocab_size, end_idx) - start_idx)
        tp_group = w2.tp_group
        needs_all_reduce = bool(w2.all_reduce)

        # Case 1: Target head is itself a matching TP-sharded ParallelLMHead.
        if (
            isinstance(head, ParallelLMHead)
            and int(head.start_index) == start_idx
            and int(head.end_index) == end_idx
            and int(head.vocab_size) == vocab_size
        ):
            normed = self.norm(sample_hidden)
            local_base = head.get_local_logits(normed)[..., :valid_local_v] if valid_local_v > 0 else None
            return local_base, start_idx, valid_local_v, tp_group, needs_all_reduce

        # Case 2: A dense weight slice is valid only if no adapter
        # contributes to the projection. Otherwise use the module forward.
        head_w = getattr(head, 'weight', None)
        if (
            isinstance(head_w, torch.Tensor)
            and head_w.ndim == 2
            and head_w.size(0) == vocab_size
            and head_w.size(1) == self.args.dim
            and head_w.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and not getattr(head, 'is_tp', False)
            and not getattr(head, 'lora_adapters', None)
        ):
            normed = self.norm(sample_hidden)
            if valid_local_v <= 0:
                return None, start_idx, 0, tp_group, needs_all_reduce
            if normed.dtype != head_w.dtype:
                normed = normed.to(dtype=head_w.dtype)
            w_shard = head_w[start_idx : start_idx + valid_local_v]
            head_b = getattr(head, 'bias', None)
            b_shard = head_b[start_idx : start_idx + valid_local_v] if isinstance(head_b, torch.Tensor) else None
            local_base = F.linear(normed, w_shard, b_shard)
            return local_base, start_idx, valid_local_v, tp_group, needs_all_reduce

        return None

    def _sampling_buffer(self, name: str, batch: int, vocab: int, device: torch.device) -> torch.Tensor:
        """Allocate or fetch a reusable scratch buffer for sharded draft
        sampling."""
        buf = getattr(self, name, None)
        if buf is None or buf.device != device or buf.size(0) < batch or buf.size(1) != vocab:
            buf = torch.empty((batch, vocab), dtype=torch.float32, device=device)
            setattr(self, name, buf)
        return buf[:batch]

    @torch.no_grad()
    def sample_proposal(
        self,
        collapsed_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        temperature: torch.Tensor | float | None = None,
        is_greedy: torch.Tensor | None = None,
        return_draft_probs: bool = False,
        draft_probs_out: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        sync_output: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run sequential Markov sampling + FP32 confidence head on pre-norm
        collapsed hidden.

        All TP participants must agree on ``return_draft_probs``. Only the
        owner receives the full distribution after normalization. When supplied,
        ``sync_output`` records whether this path synchronized every sampled ID
        on the draft attention group, including during graph capture.

        Matches ``meta/inference/model.py:1140-1159``:
        - Base logits use ``head(norm(x))``.
        - Position ``i`` feeds INPUT token ``i`` (anchor for ``i=0``, previously
          sampled draft token ``i-1`` for ``i>0``) into ``markov_head``.
        - ``confidence_head`` consumes PRE-NORM ``x`` concatenated with
          ``markov_embed`` (for input token ``i``) in FP32, then ``sigmoid``.
        """
        query_len = self.dspark_draft_query_len
        num_spec = self.dspark_num_speculative_tokens
        if collapsed_hidden.dim() == 3 and collapsed_hidden.size(0) == 1:
            collapsed_hidden = collapsed_hidden[0]
        batch_size = input_ids.numel() // query_len
        hidden_3d = collapsed_hidden.reshape(batch_size, query_len, self.args.dim)
        sample_hidden = hidden_3d if self.dspark_sample_from_anchor else hidden_3d[:, 1:]
        if sample_hidden.size(1) != num_spec:
            raise RuntimeError(
                f'DSpark sample_hidden width mismatch: {sample_hidden.size(1)} vs {num_spec}.'
            )

        prev = input_ids.reshape(batch_size, query_len)[:, 0]
        proposal_ids = torch.empty((batch_size, num_spec), dtype=torch.long, device=sample_hidden.device)
        markov_embeds: list[torch.Tensor] = []
        use_probabilistic = temperature is not None

        ops = getattr(self, '_dspark_ops', None)
        if ops is None:
            ops = default_dspark_ops()
        can_shard = (generator is None and sample_hidden.is_cuda and ops.supports_triton_kernels and batch_size > 0
                     if use_probabilistic else not return_draft_probs)
        sharded = self._compute_sharded_local_base_logits(sample_hidden) if can_shard else None
        if sharded is not None:
            local_base, vocab_start, valid_local_v, tp_group, needs_all_reduce = sharded
            w2 = self.markov_head.markov_w2
            sampler = None
            if use_probabilistic:
                from .dspark_sampling import ShardedProposal
                sampler = ShardedProposal(self, w2, proposal_ids, temperature, is_greedy, return_draft_probs)
            for idx in range(num_spec):
                m_embed = self.markov_head.markov_w1(prev.long())
                if self.confidence_head is not None and self.confidence_head.with_markov:
                    markov_embeds.append(m_embed)
                local_bias = w2.get_local_logits(m_embed)[..., :valid_local_v] if valid_local_v else None
                base = local_base[:, idx] if valid_local_v else None
                if sampler is not None:
                    packed_i64 = sampler.draw(base, local_bias, idx, vocab_start, valid_local_v)
                elif valid_local_v:
                    packed_i64 = ops.fused_add_argmax_vocab_i64(base, local_bias, vocab_start, valid_local_v)
                else:
                    packed_i64 = torch.zeros((batch_size,), dtype=torch.int64, device=sample_hidden.device)
                if needs_all_reduce:
                    dist.all_reduce(packed_i64, op=dist.ReduceOp.MAX, group=tp_group)
                sampled_i = _VOCAB_ID_MASK - (packed_i64 & _VOCAB_ID_MASK)
                proposal_ids[:, idx].copy_(sampled_i)
                prev = sampled_i
            stacked_markov = torch.stack(markov_embeds, dim=1) if markov_embeds else None
            confidences = self.compute_confidence(sample_hidden, stacked_markov)
            probs = sampler.probabilities(valid_local_v, draft_probs_out) if sampler is not None else None
            if sync_output is not None:
                sync_output['draft_tokens_tp_synced'] = (
                    needs_all_reduce and tp_group is not None and tp_group is get_dist_group('attn').gpu_group)
            return proposal_ids, confidences, probs

        tp_world, tp_rank = get_tp_world_rank('attn')
        tp_group = None
        tp_src_rank = 0
        if use_probabilistic and tp_world > 1 and dist.is_initialized():
            attn_grp = get_dist_group(layer_type='attn')
            tp_group = (
                getattr(attn_grp, 'gpu_group', None)
                if sample_hidden.is_cuda
                else getattr(attn_grp, 'cpu_group', None)
            )
            if tp_group is not None:
                tp_src_rank = dist.get_global_rank(tp_group, 0)

        is_owner = tp_group is None or tp_rank == 0
        head_is_tp = bool(getattr(self.get_output_head(), 'is_tp', False))
        base_logits = self.compute_base_logits(sample_hidden) if (is_owner or head_is_tp) else None
        vocab_size = int(base_logits.size(-1)) if base_logits is not None else int(self.args.vocab_size)
        state = self.markov_head.init_state(batch_size, sample_hidden.dtype, sample_hidden.device)

        want_probs = bool(return_draft_probs and is_owner)
        draft_probs: torch.Tensor | None = None
        if want_probs:
            if (
                draft_probs_out is not None
                and draft_probs_out.shape[0] >= batch_size
                and draft_probs_out.shape[1] >= num_spec
                and draft_probs_out.shape[2] >= vocab_size
            ):
                draft_probs = draft_probs_out[:batch_size, :num_spec, :vocab_size]
            else:
                draft_probs = torch.empty(
                    (batch_size, num_spec, vocab_size), dtype=torch.float32, device=sample_hidden.device
                )

        work_f32 = probs_tmp = None
        if use_probabilistic and is_owner and batch_size > 0:
            work_f32 = self._sampling_buffer('_sample_work_f32', batch_size, vocab_size, sample_hidden.device)
            if not want_probs:
                # Standalone sampling has no caller-owned verification tensor.
                # Reuse a single softmax destination across all Markov steps.
                probs_tmp = self._sampling_buffer('_sample_probs_f32', batch_size, vocab_size, sample_hidden.device)

        for idx in range(num_spec):
            # Capture markov_embed for INPUT token idx (exact match to forward_head).
            m_embed = self.markov_head.markov_w1(prev.long())
            if self.confidence_head is not None and self.confidence_head.with_markov:
                markov_embeds.append(m_embed)
            if self.markov_head.head_type == 'vanilla':
                bias = self.markov_head.markov_w2(m_embed)
            else:
                bias, state = self.markov_head.step(prev, sample_hidden[:, idx], state)
            if is_owner:
                assert base_logits is not None
                logits_i = base_logits[:, idx] + bias
                probs_slot = draft_probs[:, idx] if draft_probs is not None else probs_tmp
                if use_probabilistic:
                    sampled_i, _ = _sample_gumbel_max(
                        logits_i,
                        temperature,
                        is_greedy,
                        probs_out=probs_slot,
                        work_f32=work_f32,
                        generator=generator,
                    )
                else:
                    sampled_i = logits_i.argmax(dim=-1)
                    if probs_slot is not None:
                        probs_slot.zero_()
                        probs_slot.scatter_(1, sampled_i.unsqueeze(-1), 1.0)
            else:
                sampled_i = torch.empty((batch_size,), dtype=torch.long, device=sample_hidden.device)
            if tp_group is not None:
                dist.broadcast(sampled_i, src=tp_src_rank, group=tp_group)
            proposal_ids[:, idx].copy_(sampled_i)
            prev = sampled_i

        stacked_markov = torch.stack(markov_embeds, dim=1) if markov_embeds else None
        confidences = self.compute_confidence(sample_hidden, stacked_markov)
        # Dense greedy fallback has no collective on the selected IDs.
        if sync_output is not None:
            sync_output['draft_tokens_tp_synced'] = (
                tp_group is not None and tp_group is get_dist_group('attn').gpu_group)
        return proposal_ids, confidences, draft_probs

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: list | None = None,
        attn_metadata: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        state_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> dict[str, Any] | torch.Tensor:
        """Run 3-stage shifted-mHC DSpark backbone and proposal + confidence
        epilogue."""
        del past_key_values, kwargs
        if state_ids is None:
            raise RuntimeError('DeepseekV41DSparkModel requires state_ids.')
        context = self.ctx_mgr.current_context()
        if not self._are_weights_materialized() and not (context is not None and getattr(context, 'is_dummy', False)):
            raise RuntimeError(
                'DeepSeek-V4.1 DSpark weights are not materialized/finalized; complete weight loading '
                'and call process_weights_after_loading() before non-dummy forward().'
            )
        caches = V4Caches(context.named_state_caches, context.block_caches)

        h_emb = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        if h_emb.dim() == 2:
            h_emb = h_emb.unsqueeze(0)
        num_tokens = h_emb.size(0) * h_emb.size(1)

        query_len = self.dspark_draft_query_len
        safe_slots = state_ids.to(dtype=torch.long)
        bsz = int(safe_slots.numel())
        kv_seqlens = getattr(attn_metadata, 'kv_seqlens', None)
        if kv_seqlens is None:
            kv_seqlens = context.kv_seqlens
        q_seqlens = getattr(attn_metadata, 'q_seqlens', None)
        if q_seqlens is None:
            q_seqlens = context.q_seqlens
        history_lengths = (kv_seqlens.to(torch.long) - q_seqlens.to(torch.long)).clamp_min(0)

        # Region B write slots/positions: [window_size .. window_size + query_len - 1].
        write_slot = safe_slots.repeat_interleave(query_len)
        write_pos = (self.args.window_size + torch.arange(query_len, dtype=torch.long, device=h_emb.device)).repeat(
            bsz
        )
        write_pos = torch.where(write_slot >= 0, write_pos, torch.full_like(write_pos, -1))
        indices, topk_len = self._dspark_ops.build_draft_sparse_indices(
            history_lengths,
            safe_slots,
            query_len,
            self.args.window_size,
            self.ring_storage_capacity,
            flashmla_pad_len=1 if h_emb.is_cuda else 0,
        )

        cos, sin = self._compute_rotary_pair(position_ids)
        rotary_pos_emb = (cos, sin, -sin)
        sched_meta = (
            self._dspark_ops.get_draft_mla_metadata(h_emb.device)
            if h_emb.is_cuda and len(self.layers) > 0
            else None
        )

        args = self.args
        hc_impl = self.layers[0].hc_prepost.impl if len(self.layers) > 0 else None
        use_fused_mhc = (
            hc_impl is not None
            and not self.enable_deterministic
            and self.dtype == torch.bfloat16
            and hc_impl.can_use_shifted_mhc(
                num_tokens, args.hc_mult, args.dim, args.hc_sinkhorn_iters, h_emb.dtype, h_emb.device
            )
        )
        h = h_emb.unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
        pre_mix = h.new_zeros(h.size(0), h.size(1), args.hc_mult, dtype=torch.float32)
        pre_mix[..., 0] = 1.0
        pending_post: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        for stage_id, layer in enumerate(self.layers):
            if pending_post is not None:
                sub_out, prev_res, prev_pre, prev_post, prev_comb = pending_post
                h, attn_in, attn_pre, attn_post, attn_comb = layer.hc_prepost.impl.shifted_post_proj_norm(
                    sub_out,
                    prev_res,
                    prev_pre,
                    prev_post,
                    prev_comb,
                    layer.hc_attn_fn,
                    layer.hc_attn_scale,
                    layer.hc_attn_base,
                    layer.attn_norm.weight,
                    rms_norm_eps=args.norm_eps,
                    hc_eps=args.hc_eps,
                )
                pending_post = None
            else:
                attn_pre, attn_post, attn_comb = layer.compute_hc_mixes(
                    h,
                    layer.hc_attn_fn,
                    layer._hc_attn_fn_hi,
                    layer._hc_attn_fn_lo,
                    layer.hc_attn_scale,
                    layer.hc_attn_base,
                )
                attn_in = layer.attn_norm(layer.hc_prepost.pre_reduce(h, pre_mix, h.dtype))

            window_state = caches.state_cache(V41_DSPARK_WINDOW_KV_CACHE_NAME, stage_id)
            attn_out = layer.attn(
                attn_in,
                window_state,
                write_slot,
                write_pos,
                indices,
                topk_len,
                rotary_pos_emb,
                sched_meta=sched_meta,
            )

            if use_fused_mhc:
                h, ffn_in, ffn_pre, ffn_post, ffn_comb = layer.hc_prepost.impl.shifted_post_proj_norm(
                    attn_out,
                    h,
                    attn_pre,
                    attn_post,
                    attn_comb,
                    layer.hc_ffn_fn,
                    layer.hc_ffn_scale,
                    layer.hc_ffn_base,
                    layer.ffn_norm.weight,
                    rms_norm_eps=args.norm_eps,
                    hc_eps=args.hc_eps,
                )
                ffn_out = layer.ffn(ffn_in, image_mask=None)
                pending_post = (ffn_out, h, ffn_pre, ffn_post, ffn_comb)
            else:
                h = layer.hc_prepost.post_expand(attn_out, h, attn_post, attn_comb)
                ffn_pre, ffn_post, ffn_comb = layer.compute_hc_mixes(
                    h,
                    layer.hc_ffn_fn,
                    layer._hc_ffn_fn_hi,
                    layer._hc_ffn_fn_lo,
                    layer.hc_ffn_scale,
                    layer.hc_ffn_base,
                )
                ffn_in = layer.ffn_norm(layer.hc_prepost.pre_reduce(h, attn_pre, h.dtype))
                ffn_out = layer.ffn(ffn_in, image_mask=None)
                h = layer.hc_prepost.post_expand(ffn_out, h, ffn_post, ffn_comb)
                pre_mix = ffn_pre

        if pending_post is not None:
            sub_out, prev_res, prev_pre, prev_post, prev_comb = pending_post
            h = self.layers[-1].hc_prepost.post_expand(sub_out, prev_res, prev_post, prev_comb)
            pre_mix = prev_pre

        # Pre-norm hc-collapsed hidden: used directly by confidence_head (NOT norm(x)!).
        collapsed_h = self.layers[-1].hc_prepost.pre_reduce(h, pre_mix, h.dtype)
        is_decoding = getattr(attn_metadata, 'is_decoding', True)
        if not is_decoding:
            return collapsed_h
        if self.draft_sample_method == 'probabilistic':
            # Proposer invokes sample_proposal() with per-request sampling_inputs.
            return dict(hidden_states=collapsed_h)

        out: dict[str, Any] = dict(hidden_states=collapsed_h)
        proposal_ids, confidences, _ = self.sample_proposal(collapsed_h, input_ids, sync_output=out)
        out['draft_token_ids'] = proposal_ids
        if confidences is not None:
            out['draft_confidences'] = confidences
        return out

    def fill_buffers_cudagraph(self, graph_meta: CudaGraphMeta, input_ids: torch.Tensor, position_ids: torch.Tensor,
                               past_key_values: list, attn_metadata: Any, inputs_embeds: torch.Tensor | None = None,
                               **kwargs):
        """DSpark addresses flat SWA rings by state ID and never reads the
        target page table."""
        ops = getattr(self, '_dspark_ops', None)
        if ops is None:
            ops = default_dspark_ops()
        return super().fill_buffers_cudagraph(
            graph_meta, input_ids, position_ids, past_key_values, attn_metadata, inputs_embeds,
            decode_staging=ops.decode_graph_staging, paged_blocks=False, **kwargs)

    def get_outputs_cudagraph(
        self,
        output_buffers: dict[str, Any],
        input_ids: torch.Tensor,
        **kwargs,
    ) -> dict[str, Any]:
        """Slice captured batch bucket outputs back to live batch size."""
        outputs = super().get_outputs_cudagraph(output_buffers, input_ids, **kwargs)
        outputs.pop('all_routed_experts', None)
        batch_size = input_ids.numel() // self.dspark_draft_query_len
        if 'draft_token_ids' in output_buffers and output_buffers['draft_token_ids'] is not None:
            outputs['draft_token_ids'] = output_buffers['draft_token_ids'][:batch_size]
            # A captured collective is replayed with the graph. This is static
            # host metadata, never a device flag or mutable model attribute.
            outputs['draft_tokens_tp_synced'] = output_buffers.get('draft_tokens_tp_synced', False)
        if 'draft_confidences' in output_buffers and output_buffers['draft_confidences'] is not None:
            outputs['draft_confidences'] = output_buffers['draft_confidences'][:batch_size]
        return outputs

    def prepare_inputs_for_generation(
        self,
        past_key_values,
        inputs_embeds=None,
        context: StepContext = None,
    ):
        """Assemble step inputs and state IDs for DSpark draft forward."""
        return dict(
            input_ids=context.input_ids,
            position_ids=context.position_ids,
            past_key_values=past_key_values,
            attn_metadata=context.attn_metadata,
            inputs_embeds=inputs_embeds,
            state_ids=context.state_offsets,
        )

    def update_model_metas(self, past_key_values, inputs_embeds=None, context: StepContext = None):
        """Return updated model metadata (no-op for stateless DSpark steps)."""
        del past_key_values, inputs_embeds, context
        return None

    # ---- Weight loading & online RL lifecycle ----

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Stream ONLY ``mtp.*`` shards (00044..00046, 2,401 keys, zero re-
        streaming)."""
        return not name.startswith('mtp.')

    def _is_quantized(self) -> bool:
        """Return whether the draft model configuration uses quantized
        weights."""
        return self.quantization_config is not None

    def expected_checkpoint_weight_names(self) -> set[str]:
        """Return the draft checkpoint keys owned by this rank across all
        stages."""
        args = self.args
        quantized = self._is_quantized()
        expected: set[str] = {
            'mtp.0.main_norm.weight',
            'mtp.0.main_proj.weight',
            f'mtp.{self.num_stages - 1}.norm.weight',
            f'mtp.{self.num_stages - 1}.markov_head.embed.weight',
            f'mtp.{self.num_stages - 1}.markov_head.head.weight',
        }
        if quantized:
            expected.add('mtp.0.main_proj.scale')
        if self.confidence_head is not None:
            expected.add(f'mtp.{self.num_stages - 1}.confidence_head.proj.weight')
        for sid in range(self.num_stages):
            prefix = f'mtp.{sid}'
            expected.update((
                f'{prefix}.attn_norm.weight',
                f'{prefix}.ffn_norm.weight',
                f'{prefix}.hc_attn_base',
                f'{prefix}.hc_attn_fn',
                f'{prefix}.hc_attn_scale',
                f'{prefix}.hc_ffn_base',
                f'{prefix}.hc_ffn_fn',
                f'{prefix}.hc_ffn_scale',
                f'{prefix}.attn.attn_sink',
                f'{prefix}.attn.q_norm.weight',
                f'{prefix}.attn.kv_norm.weight',
                f'{prefix}.ffn.gate.weight',
                f'{prefix}.ffn.gate.bias',
                f'{prefix}.ffn.gate.bias_vl',
            ))
            for proj in ('wq_a', 'wq_b', 'wkv', 'wo_a', 'wo_b'):
                expected.add(f'{prefix}.attn.{proj}.weight')
                if quantized:
                    expected.add(f'{prefix}.attn.{proj}.scale')
            for proj in ('w1', 'w2', 'w3'):
                expected.add(f'{prefix}.ffn.shared_experts.{proj}.weight')
                if quantized:
                    expected.add(f'{prefix}.ffn.shared_experts.{proj}.scale')
            experts = self.layers[sid].ffn.experts
            for eid in range(args.n_routed_experts):
                if _local_expert_id(experts, eid) is None:
                    continue
                for proj in ('w1', 'w2', 'w3'):
                    expected.add(f'{prefix}.ffn.experts.{eid}.{proj}.weight')
                    expected.add(f'{prefix}.ffn.experts.{eid}.{proj}.scale')
        return expected

    _checkpoint_label = 'DSpark'

    def commit_weight_update(self):
        """Mark an active online draft weight-update transaction committed."""
        self._wrote_weights_in_update = False
        self._initial_load_completed_this_update = False

    local_weight_update_key = _local_update_key

    def begin_weight_update(self) -> None:
        """Begin an online weight-update transaction for bundled DSpark
        stages."""
        if not self._in_online_weight_update:
            self._in_online_weight_update = True
            self._wrote_weights_in_update = False
            self._pre_update_materialized = self._weights_materialized
            self._clear_online_fp8_pairs()
            self._initial_load_completed_this_update = False
            self._load_buffers.clear()
            if not self._has_completed_initial_load:
                self._loaded_checkpoint_keys.clear()
                self._auto_quantized_scale_keys.clear()
                self._confidence_head_loaded = False

    def abort_weight_update(self, *, force: bool = True) -> None:
        """Abort an incomplete online weight update and flag dirty experts."""
        has_dirty_experts = any(
            getattr(layer.ffn.experts, 'has_pending_weight_update', False)
            for layer in self.layers
        )
        mutated = (
            force
            or self._wrote_weights_in_update
            or self._initial_load_completed_this_update
            or has_dirty_experts
        )
        self._in_online_weight_update = False
        self._wrote_weights_in_update = False
        self._clear_online_fp8_pairs()
        self._load_buffers.clear()
        if not mutated:
            # Pure pre-write rejection: preserve a healthy, already-materialized draft.
            self._weights_materialized = getattr(self, '_pre_update_materialized', self._weights_materialized)
            return
        self.clear_context_materialize_graphs()
        self._weights_materialized = False
        # Buckets write in place. A failed transaction cannot be repaired
        # by a later partial patch, even if the previous manifest was complete.
        self._has_completed_initial_load = False
        self._initial_load_completed_this_update = False
        self._loaded_checkpoint_keys.clear()
        self._auto_quantized_scale_keys.clear()
        self._confidence_head_loaded = False
        for layer in self.layers:
            abort_fn = getattr(layer.ffn.experts, 'abort_weight_update', None)
            if callable(abort_fn):
                abort_fn()

    def _refresh_derived_weights(self) -> None:
        """Refresh derived weights, invalidating context graphs outside a voted
        update."""
        if not self._defer_context_graph_reset:
            self.clear_context_materialize_graphs()
        # Mirror the loader's two passes once, after pairing and completeness
        # validation. Shared target modules are deliberately unregistered.
        children = list(self.modules())[1:]
        for module in children:
            update = getattr(module, 'update_weights', None)
            if update is None:
                continue
            if isinstance(module, FusedMoEV4FP4):
                if module.gate_up.weight.device.type == 'meta':
                    continue
                if (self._in_online_weight_update and not self._initial_load_completed_this_update
                        and not module.has_pending_weight_update):
                    continue
                # FusedMoEV4FP4 validates paired shards and dispatches dirty
                # local expert IDs only when the backend supports that layout.
            update()
        for module in children:
            post = getattr(module, 'process_weights_after_loading', None)
            if post is not None:
                post()

    def update_weights(self) -> None:
        """Finalize updated draft weights and repack quantized kernels."""
        self._refresh_derived_weights()
        pending_initial_check = bool(self._loaded_checkpoint_keys) and not self._has_completed_initial_load
        if (
            not self._in_online_weight_update
            and not self._load_buffers
            and not pending_initial_check
            and (len(self.layers) == 0 or self.layers[0].hc_attn_fn.device.type != 'meta')
        ):
            self._weights_materialized = True

    def on_sleep(self, level: int = 1) -> None:
        """Clear context graphs and validate clean weight state before
        sleep."""
        self.clear_context_materialize_graphs()
        if level >= 1 and (self._in_online_weight_update or self._load_buffers):
            # Drop transient pre-write staging (e.g. half wo_a) across sleep boundaries
            # without invalidating a preserved frozen draft.
            self.abort_weight_update(force=False)
        if level >= 1:
            object.__setattr__(self, '_draft_probs_scratch', None)
            self._sample_work_f32 = None
            self._sample_probs_f32 = None
            self._proposal_z = None
            self._proposal_gather = None
            self._proposal_row_max = None
        for layer in self.layers:
            fn = getattr(layer.attn.wo_a, 'on_sleep', None)
            if fn is not None:
                fn(level)
        if level >= 1:
            for owner in self._iter_unique_moe_workspace_owners():
                release_ws = getattr(owner, 'release_workspaces', None)
                if callable(release_ws):
                    release_ws()
                if hasattr(owner, 'restore_workspaces'):
                    owner._defer_workspace_restore = True
        if level >= 2:
            self.detach_shared_target_weights()
            self._weights_materialized = False
            self._has_completed_initial_load = False
            if hasattr(self, '_loaded_checkpoint_keys'):
                self._loaded_checkpoint_keys.clear()
            self._auto_quantized_scale_keys = set()
            self._confidence_head_loaded = False
            if hasattr(self, '_load_buffers'):
                self._load_buffers.clear()
            self._in_online_weight_update = False
            self._wrote_weights_in_update = False
            self._clear_online_fp8_pairs()
            self._initial_load_completed_this_update = False

    def on_wakeup_local(self) -> None:
        """Restore pure-local offloaded draft state without collectives."""
        self.clear_context_materialize_graphs()
        for layer in self.layers:
            fn = getattr(layer.attn.wo_a, 'on_wakeup', None)
            if fn is not None:
                fn()

    def on_wakeup_sync(self) -> None:
        """Restore collective-dependent draft MoE workspaces after Phase-1
        wakeup vote."""
        for owner in self._iter_unique_moe_workspace_owners():
            if hasattr(owner, '_defer_workspace_restore'):
                owner._defer_workspace_restore = False
            restore_ws = getattr(owner, 'restore_workspaces', None)
            if callable(restore_ws):
                restore_ws()

    def on_wakeup(self) -> None:
        """Clear stale context graphs and notify layers after engine wakeup."""
        self.on_wakeup_local()
        self.on_wakeup_sync()

    def on_release(self) -> None:
        """Detach shared target weights and release cached context graphs."""
        self.detach_shared_target_weights()
        self.clear_context_materialize_graphs()
        object.__setattr__(self, '_draft_probs_scratch', None)
        self._sample_work_f32 = None
        self._sample_probs_f32 = None
        self._proposal_z = None
        self._proposal_gather = None
        self._proposal_row_max = None
        self._weights_materialized = False
        self._has_completed_initial_load = False
        if hasattr(self, '_loaded_checkpoint_keys'):
            self._loaded_checkpoint_keys.clear()
        self._auto_quantized_scale_keys = set()
        self._confidence_head_loaded = False
        if hasattr(self, '_load_buffers'):
            self._load_buffers.clear()
        self._in_online_weight_update = False
        self._wrote_weights_in_update = False
        self._clear_online_fp8_pairs()
        self._initial_load_completed_this_update = False
        for layer in self.layers:
            fn = getattr(layer.attn.wo_a, 'on_release', None)
            if fn is not None:
                fn()
        for owner in self._iter_unique_moe_workspace_owners():
            release_ws = getattr(owner, 'release_workspaces', None)
            if callable(release_ws):
                release_ws()
            if hasattr(owner, '_defer_workspace_restore'):
                owner._defer_workspace_restore = False

    def _warmup_draft_triton_kernels(self, dev: torch.device) -> None:
        """Pre-compile DSpark draft & AV backend kernels before live
        serving."""
        ops = getattr(self, '_dspark_ops', None)
        if ops is None:
            ops = default_dspark_ops()
        if dev.type != 'cuda' or not ops.supports_triton_kernels:
            return
        hist = torch.zeros((2,), dtype=torch.int32, device=dev)
        slot = torch.zeros((2,), dtype=torch.int32, device=dev)
        ops.build_draft_sparse_indices(
            hist, slot, self.dspark_draft_query_len, self.args.window_size, self.ring_storage_capacity
        )
        out_p = torch.zeros((16,), dtype=torch.int64, device=dev)
        out_s = torch.full((16,), -1, dtype=torch.int64, device=dev)
        out_r = torch.full((16,), -1, dtype=torch.int64, device=dev)
        for wb in (16, 32, 64, 128, 256, 512):
            h_w = torch.zeros((wb,), dtype=torch.int64, device=dev)
            q_w = torch.ones((wb,), dtype=torch.int64, device=dev)
            s_w = torch.full((wb,), -1, dtype=torch.int64, device=dev)
            out_p_w = torch.zeros((wb,), dtype=torch.int64, device=dev) if wb > 16 else out_p
            out_s_w = torch.full((wb,), -1, dtype=torch.int64, device=dev) if wb > 16 else out_s
            out_r_w = torch.full((wb,), -1, dtype=torch.int64, device=dev) if wb > 16 else out_r
            for override in (None, h_w):
                self._fill_ctx_meta(h_w, q_w, q_w, s_w, override, wb, wb, 1, out_p_w, out_s_w, out_r_w)
        w2 = getattr(self.markov_head, 'markov_w2', None)
        local_v = int(getattr(w2, 'vocab_size_padded', 256) or 256)
        local_v = max(1, min(local_v, int(self.args.vocab_size)))
        for batch in (1, 32, 64, 128):
            dummy = torch.zeros((batch, local_v), dtype=self.dtype, device=dev)
            ops.fused_add_argmax_vocab_i64(dummy, dummy, 0, local_v)
        ops.warmup_av_kernels(dev, self.dspark_num_speculative_tokens)

    def process_weights_after_loading(self) -> None:
        """Validate and finalize draft weights after checkpoint loading."""
        try:
            self.validate_weight_update()
            if not self._has_completed_initial_load:
                if (
                    self.confidence_head is not None
                    and not self._confidence_head_loaded
                    and not self._in_online_weight_update
                    and self._loaded_checkpoint_keys
                ):
                    logger.warning(
                        'DeepSeek-V4.1 DSpark checkpoint did not contain confidence_head.proj.weight; '
                        'disabling confidence head and falling back to fixed-width verification.'
                    )
                    self.confidence_head = None
                missing = self.expected_checkpoint_weight_names() - self._loaded_checkpoint_keys
                if missing:
                    sample = sorted(missing)[:10]
                    raise RuntimeError(
                        f'Missing {len(missing)} DeepSeek-V4.1 DSpark weights (first {len(sample)}: {sample}).'
                    )
                self._has_completed_initial_load = True
                if self._in_online_weight_update:
                    self._initial_load_completed_this_update = True
            self._refresh_derived_weights()
            if len(self.layers) == 0 or self.layers[0].hc_attn_fn.device.type != 'meta':
                self._weights_materialized = True
            if len(self.layers) > 0:
                dev = self.layers[0].hc_attn_fn.device
                if dev.type == 'cuda':
                    self._warmup_draft_triton_kernels(dev)
                    self._dspark_ops.warmup_draft_sparse_mla(dev, self.layers[0].attn.n_local_heads)
                hc_impl = self.layers[0].hc_prepost.impl
                if (
                    dev.type == 'cuda'
                    and not self.enable_deterministic
                    and not self._shifted_mhc_warmed
                    and hc_impl.can_use_shifted_mhc(
                        1, self.args.hc_mult, self.args.dim, self.args.hc_sinkhorn_iters, self.dtype, dev
                    )
                ):
                    hc_impl.warmup_shifted_mhc_5120(dev, rms_norm_eps=self.args.norm_eps)
                    self._shifted_mhc_warmed = True
        except Exception:
            self.abort_weight_update(force=not self._in_online_weight_update)
            raise
        finally:
            self._in_online_weight_update = False
            self._clear_online_fp8_pairs()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Load ``mtp.0..2.*`` weights with exact 2,401-key accounting and FP32
        confidence head."""
        try:
            self._load_checkpoint_bucket(weights)
        except Exception:
            self.abort_weight_update(force=False)
            raise

    def _load_checkpoint_bucket(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Load one bucket of bundled mtp.* checkpoint tensors into draft
        params."""
        params_dict = dict(self.named_parameters())
        last_stage = self.num_stages - 1

        for raw_name, loaded_weight in weights:
            if self.is_unused_checkpoint_weight(raw_name):
                continue
            if raw_name.endswith('.weight_scale_inv'):
                raise ValueError('Unexpected DeepSeek-V4.1 DSpark checkpoint weight '
                                 f'(use .scale, not .weight_scale_inv): {raw_name}')
            match = _MTP_KEY_RE.fullmatch(raw_name)
            stage_id = int(match.group(1)) if match is not None else None
            if match is not None and match.group(1) != str(stage_id):
                raise ValueError(f'Non-canonical DSpark stage index in checkpoint weight: {raw_name}')
            if stage_id is None or stage_id >= self.num_stages:
                if self._in_online_weight_update:
                    raise ValueError(f'Unexpected DSpark update key: {raw_name}')
                continue
            rest = match.group(2)
            mapped = f'layers.{stage_id}.{rest}'
            if stage_id == 0 and rest.startswith(('main_proj.', 'main_norm.')):
                mapped = rest
            elif stage_id == last_stage and rest == 'norm.weight':
                mapped = rest
            elif stage_id == last_stage and rest.startswith('markov_head.'):
                mapped = {
                    'markov_head.embed.weight': 'markov_head.markov_w1.weight',
                    'markov_head.head.weight': 'markov_head.markov_w2.weight',
                }.get(rest, rest)
            elif rest.startswith('confidence_head.'):
                if stage_id != last_stage or rest != 'confidence_head.proj.weight' or self.confidence_head is None:
                    raise ValueError(f'Unexpected DSpark confidence head key: {raw_name}')
                mapped = rest
            self._load_checkpoint_tensor(raw_name, mapped, loaded_weight, params_dict,
                                         context_stage=stage_id if rest.startswith('attn.wkv.') else None)
            if rest == 'confidence_head.proj.weight':
                self._confidence_head_loaded = True
            self._record_checkpoint_field(raw_name, mapped)


def alloc_dspark_draft_probs_scratch(agent: Any) -> None:
    """Reserve local sampling and owner-only gather buffers before KV
    profiling."""
    dspark_cfg = getattr(getattr(agent, 'specdecode_config', None), 'dspark', None)
    proposer = getattr(agent, 'proposer', None)
    if proposer is None:
        return
    draft_model = proposer._draft_model() if hasattr(proposer, '_draft_model') else getattr(proposer, 'model', None)
    if (
        dspark_cfg is None
        or dspark_cfg.draft_sample_method != 'probabilistic'
        or not hasattr(draft_model, 'sample_proposal')
    ):
        return
    _, tp_rank = get_tp_world_rank('attn')
    if isinstance(draft_model, DeepseekV41DSparkModel) and torch.device(agent.device).type == 'cuda':
        w2 = draft_model.markov_head.markov_w2
        ops = getattr(draft_model, '_dspark_ops', None)
        if ops is None:
            ops = default_dspark_ops()
        if isinstance(w2, ParallelLMHead) and ops.supports_triton_kernels:
            rows = agent.cache_config.max_batches * agent.num_spec_tokens
            device = torch.device(agent.device)
            draft_model._sampling_buffer('_proposal_z', rows, w2.vocab_size_padded, device)
            draft_model._sampling_buffer('_proposal_row_max', agent.cache_config.max_batches, 1, device)
            if w2.all_reduce and w2.rank == tp_rank == 0:
                draft_model._sampling_buffer('_proposal_gather', w2.tp * rows,
                                             w2.vocab_size_padded, device)
    if tp_rank == 0:
        if agent._draft_probs_scratch is None:
            agent._draft_probs_scratch = torch.zeros(
                agent.cache_config.max_batches,
                agent.num_spec_tokens,
                agent.model_config.vocab_size,
                dtype=torch.float32,
                device=agent.device,
            )
        object.__setattr__(draft_model, '_draft_probs_scratch', agent._draft_probs_scratch)
        if isinstance(draft_model, DeepseekV41DSparkModel):
            draft_model._sampling_buffer('_sample_work_f32', agent._draft_probs_scratch.size(0),
                                         agent.model_config.vocab_size, agent._draft_probs_scratch.device)


def run_dspark_propose_epilogue(
    proposer: Any,
    model_inputs: Any,
    extra_inputs: Any,
    query_inputs: Any,
    outputs: dict[str, Any],
    sampling_inputs: Any,
) -> torch.Tensor:
    """Extract or sample DSpark proposals after draft forward with DP-padding &
    scratch awareness."""
    local_batch = int(model_inputs.seq_length.numel())
    query_batch = int(query_inputs.seq_length.numel())
    active = not model_inputs.is_dummy and not (model_inputs.is_chunk and not model_inputs.is_last_chunk)
    if not active:
        extra_inputs.draft_confidences = None
        extra_inputs.draft_probs = None
        return extra_inputs.next_token_ids.new_zeros(local_batch, proposer.num_speculative_tokens)
    sampled, confidences = outputs.get('draft_token_ids'), outputs.get('draft_confidences')
    draft_probs = None
    probs_base = None
    expected_batch = query_batch
    if sampled is None:
        draft_model = proposer._draft_model()
        if hasattr(draft_model, 'sample_proposal'):
            sampled, confidences, draft_probs = sample_dspark_from_inputs(
                draft_model,
                outputs,
                query_inputs,
                sampling_inputs,
                local_batch,
                is_decoding_step=model_inputs.is_decoding or bool(getattr(model_inputs, 'num_decode_seqs', 0)),
            )
            probs_base = getattr(draft_model, '_draft_probs_scratch', None)
            expected_batch = local_batch
    if sampled is None:
        raise RuntimeError(
            'DSpark draft model must return graph-capturable '
            'draft_token_ids during decode.'
        )
    expected_shape = (expected_batch, int(proposer.num_speculative_tokens))
    if tuple(sampled.shape) != expected_shape:
        raise RuntimeError(
            f'DSpark draft_token_ids shape mismatch: {tuple(sampled.shape)} vs {expected_shape}.'
        )
    extra_inputs.draft_confidences = confidences[:local_batch].clone() if confidences is not None else None
    extra_inputs.draft_probs = draft_probs
    extra_inputs.draft_tokens_tp_synced = outputs.get('draft_tokens_tp_synced') is True
    if draft_probs is not None:
        extra_inputs._draft_probs_base = probs_base
    return sampled[:local_batch].clone()


def sample_dspark_from_inputs(
    draft_model: DeepseekV41DSparkModel,
    outputs: dict[str, Any],
    query_inputs: Any,
    sampling_inputs: Any,
    local_batch: int,
    *,
    is_decoding_step: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run ``draft_model.sample_proposal`` using per-request
    ``sampling_inputs`` (DP-slice aware)."""
    query_len = draft_model.dspark_draft_query_len
    local_tokens = max(0, int(local_batch)) * query_len
    hidden = outputs['hidden_states']
    if hidden.dim() == 3:
        hidden_local = hidden[:, :local_tokens]
    else:
        hidden_local = hidden[:local_tokens]
    ids_local = query_inputs.input_ids.reshape(-1)[:local_tokens].unsqueeze(0)

    accepts_si = bool(getattr(draft_model, '_accepts_sampling_inputs', False))
    _, tp_rank = get_tp_world_rank('attn')
    extra_kw = dict(sampling_inputs=sampling_inputs) if accepts_si else {}

    if (
        getattr(draft_model, 'draft_sample_method', 'probabilistic') != 'probabilistic'
        or (sampling_inputs is None and (tp_rank != 0 or not accepts_si))
        or (sampling_inputs is not None and sampling_inputs.max_top_k == 1)
    ):
        sampled, confidences, _ = draft_model.sample_proposal(
            hidden_local, ids_local, sync_output=outputs, **extra_kw
        )
        return sampled, confidences, None

    if sampling_inputs is None:
        temp: torch.Tensor | float = 1.0
        greedy = None
    else:
        temp = sampling_inputs.temperature if sampling_inputs.temperature is not None else 1.0
        greedy = (
            sampling_inputs.top_k == 1
            if (sampling_inputs.has_greedy and sampling_inputs.top_k is not None)
            else None
        )
    want_probs = tp_rank == 0
    scratch = getattr(draft_model, '_draft_probs_scratch', None)
    probs_out: torch.Tensor | None = None
    if (
        want_probs
        and scratch is not None
        and 0 < local_batch <= scratch.size(0)
        and scratch.device == hidden_local.device
    ):
        if is_decoding_step:
            probs_out = scratch[:local_batch]
        else:
            probs_out = scratch[scratch.size(0) - local_batch : scratch.size(0)]

    sampled, confidences, draft_probs = draft_model.sample_proposal(
        hidden_local,
        ids_local,
        temperature=temp,
        is_greedy=greedy,
        # Normalization is collective. Only the group owner retains the result.
        return_draft_probs=True,
        draft_probs_out=probs_out,
        sync_output=outputs,
        **extra_kw,
    )
    return sampled, confidences, draft_probs
