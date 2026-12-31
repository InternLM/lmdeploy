# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

import math
import os
import re
from collections.abc import Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.distributed as torch_dist
import torch.nn.functional as F
from torch import nn

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.attention import V41AttentionBuildSpec, V41AttentionMetadata
from lmdeploy.pytorch.backends.blockedf8_modules import V41GroupedWoABuildSpec
from lmdeploy.pytorch.backends.compressor import V41CompressorBuildSpec
from lmdeploy.pytorch.backends.dspark import DSparkOpsBuildSpec, default_dspark_ops
from lmdeploy.pytorch.backends.hc_prepost import HCPrePostBuildSpec, HCPrePostImpl
from lmdeploy.pytorch.backends.indexer import V41IndexerBuildSpec
from lmdeploy.pytorch.backends.moe_router import RouterNoauxTCBuildSpec
from lmdeploy.pytorch.backends.rotary_embedding import RopeType, YarnParameters
from lmdeploy.pytorch.backends.v41_engram import V41EngramOpsBuildSpec
from lmdeploy.pytorch.config import TPMode
from lmdeploy.pytorch.configurations.deepseek_v41 import (
    exact_swa_on_logprobs,
    get_v41_compress_ratios,
    get_v41_index_source_layer_ids,
    get_v41_kv_source_layer_ids,
)
from lmdeploy.pytorch.consts import (
    V4_FLASHMLA_D_NOPE,
    V4_FLASHMLA_D_ROPE,
    V4_PACKED_TOKEN_DIM,
    V41_BLOCK_SIZE,
    V41_COMPRESS_STATE_R2_CACHE_NAME,
    V41_COMPRESSED_KV_R1_CACHE_NAME,
    V41_COMPRESSED_KV_R2_CACHE_NAME,
    V41_ENGRAM_HISTORY_CACHE_NAME,
    V41_INDEX_KV_R1_CACHE_NAME,
    V41_INDEX_KV_R2_CACHE_NAME,
    V41_PAD_SLOT_ID,
    V41_REPLICA_ROWS,
    V41_WINDOW_KV_CACHE_NAME,
    v4_packed_index_cache_shape,
)
from lmdeploy.pytorch.distributed import get_dcp_world_rank, get_dist_manager, get_ep_world_rank, get_tp_world_rank
from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheBinding, BlockCacheRequest, BlockCacheRequestContext
from lmdeploy.pytorch.engine.input_process import BaseModelInputProcessor, PreprocessInputResult
from lmdeploy.pytorch.model_inputs import DPMeta, ModelInputs, StepContext, StepContextManager
from lmdeploy.pytorch.models.deepseek_v4 import DeepseekV4BMM, V4Caches, _load_vector_shard
from lmdeploy.pytorch.models.patch import get_build_model_context
from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMeta, CudaGraphMixin
from lmdeploy.pytorch.models.utils.model import DeployModelMixinV1
from lmdeploy.pytorch.multimodal.data_type import MultiModalData
from lmdeploy.pytorch.nn import ApplyRotaryEmb, HcPrePost, RMSNorm, SiluAndMul
from lmdeploy.pytorch.nn.embedding import DEFAULT_VOCAB_PADDING_SIZE, ParallelEmbedding, ParallelLMHead, pad_vocab_size
from lmdeploy.pytorch.nn.linear import (
    build_colwise_linear,
    build_merged_colwise_linear,
    build_o_proj,
    build_rowwise_linear,
)
from lmdeploy.pytorch.nn.moe import FusedMoEV4FP4
from lmdeploy.pytorch.nn.moe.route import RouterGemm
from lmdeploy.pytorch.nn.rotary_embedding import build_rotary_embedding
from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight
from lmdeploy.utils import get_logger
from lmdeploy.vl.constants import Modality

from .engram import _ENGRAM_UVA_MAX_TOKENS, EngramHasher, EngramLayout, V41Engram
from .engram_loader import (
    check_intra_node_nvlink_p2p,
    clear_persistent_engram_shm_cache,
    get_local_host_cpu_group,
    get_local_host_gpu_group,
)
from .image_processor import image_token_types, llm_grid
from .vision import (
    VL_DELIMITER_KEYS,
    V41Aligner,
    V41VisionArgs,
    V41VisionModel,
    build_image_span_embeddings,
    expected_vl_weight_names,
)

if TYPE_CHECKING:
    from lmdeploy.pytorch.engine.model_agent.dp_utils import DPForwardMeta

logger = get_logger('lmdeploy')

_LAYER_PREFIX_RE = re.compile(r'^layers\.(\d+)\.')
_EXPERT_PARAM_RE = re.compile(r'\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$')
_IMAGE_EXACT_KEYS = frozenset(VL_DELIMITER_KEYS)
_VISION_PREFIXES = ('vision.', 'aligner.')
_UNUSED_PREFIXES = ('mtp.',)
_STACKED_ATTN_MAPPING = (
    ('.attn.wq_a_wkv.', '.attn.wq_a.', 0),
    ('.attn.wq_a_wkv.', '.attn.wkv.', 1),
)
_STACKED_SHARED_EXPERT_MAPPING = (
    ('.w13', '.w1', 0),
    ('.w13', '.w3', 1),
)
# Minimum paged block-table bucket for decode CUDA graphs (256 * 64 = 16,384 tokens,
# matching the default candidate window) so graphs never size index buffers to
# num_gpu_blocks (~320K blocks on 4x H200 due to V4.1's 1,790 B/tok KV footprint).
_V41_CUDAGRAPH_MIN_BLOCK_BUCKET = 256
_DENSE_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_V41_WO_A_FP8_DEFAULT_MAX_TOKENS = 24
_V41_REPLAY_TAIL_GRAPH_MAX_ENTRIES = 48
_V41_REPLAY_TAIL_GRAPH_MAX_KV_SEQLEN = 262144
# Candidate-only WGMMA is selected at >=32768, not >32768.
_V41_LONG_PREFILL_WARMUP = 8192
_V41_REPLAY_KV_BUCKETS = (512, 2048, 4096, 8704, 16384, 32767, 33280, 65536, 131072, 262144)
_V41_FLASHINFER_MAX_TOKEN_NUM = 2048
_V41_WINDOW_VAL_BYTES = V4_FLASHMLA_D_NOPE + 2 * V4_FLASHMLA_D_ROPE  # 576 bytes/token
_V41_WINDOW_SCALE_BYTES = V4_PACKED_TOKEN_DIM - _V41_WINDOW_VAL_BYTES  # 8 bytes/token


def _build_internal_window_save(
    v41_meta: V41AttentionMetadata,
    save_dst_slots: torch.Tensor,
    save_abs_steps: torch.Tensor,
    window_size: int,
    *,
    replica: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Precompute per-token ``(slot2, ring_pos2)`` for fused dual-destination
    window packing."""
    ps = v41_meta.prefill_shared
    if ps is None or ps.token_seq.numel() == 0:
        return None
    token_seq = ps.token_seq
    token_pos = ps.token_pos
    ring_cap = V41_REPLICA_ROWS if replica else (v41_meta.ring_storage_capacity or window_size)
    tok_dst = save_dst_slots.index_select(0, token_seq)
    tok_save_step = save_abs_steps.index_select(0, token_seq)
    tok_abs_pos = v41_meta.start_pos.index_select(0, token_seq) + token_pos
    cutoff = (tok_save_step - window_size).clamp_min(0)
    valid = (tok_dst >= 0) & (tok_save_step > 0) & (tok_abs_pos >= cutoff) & (tok_abs_pos < tok_save_step)
    ring_pos2 = torch.where(valid, torch.remainder(tok_abs_pos, ring_cap), -1)
    if replica:
        tok_dst = torch.where(valid, tok_dst, V41_PAD_SLOT_ID)
    return tok_dst, ring_pos2


@contextmanager
def _set_default_dtype(dtype: torch.dtype):
    """Context manager temporarily overriding PyTorch default floating
    dtype."""
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _apply_rotary_single_inplace(
    apply_rotary: ApplyRotaryEmb,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> None:
    """Apply complex RoPE in place without ``forward_single``'s copy-back."""
    if x.numel() == 0:
        return
    if x.is_cuda:
        x_3d: torch.Tensor | None = None
        if x.dim() == 3:
            x_3d = x
        elif x.dim() == 4 and x.size(0) == 1:
            x_3d = x[0]
        elif x.dim() == 4 and x.stride(0) == x.size(1) * x.stride(1):
            x_3d = x.view(x.size(0) * x.size(1), x.size(2), x.size(3))
        if x_3d is not None:
            dummy_k = x_3d.new_empty(x_3d.size(0), 0, x_3d.size(-1))
            apply_rotary(x_3d, dummy_k, cos, sin, inplace=True, complex_mode=True)
            return
    apply_rotary.forward_single(x, cos, sin, inplace=True, complex_mode=True)


def _has_lora(context, *modules):
    """Return whether LoRA adapters are active on the step context or
    modules."""
    return (getattr(context, 'local_adapter_ids', None) is not None
            or any(getattr(module, 'lora_adapters', None) for module in modules))


def _layer_has_lora(layer):
    """Return whether any linear sub-module inside a V4.1 block has LoRA."""
    attn = layer.attn
    indexer = getattr(attn, 'indexer', None)
    shared = getattr(layer.ffn, 'shared_experts', None)
    return _has_lora(None, getattr(attn, 'wq_a_wkv', None), getattr(attn, 'wq_b', None), attn.wo_b,
                     getattr(indexer, 'wq_b', None), getattr(indexer, 'weights_proj', None),
                     getattr(layer.engram, 'wkv', None), getattr(shared, 'w13', None), getattr(shared, 'w2', None))


def _sp_layer_supported(layer, group):
    """Return whether sequence-parallel prefill is supported for a V4.1
    block."""
    eng = layer.engram
    if eng is not None and eng.placement != 'cpu' and not eng.store.has_peer:
        return False
    wo = layer.attn.wo_b
    return (layer.ffn._fuse_shared_ar and layer.ffn.experts.tp_group is group
            and wo.all_reduce and wo.tp_group is group and wo.tp_mode == TPMode.DEFAULT
            and wo.tp_reduce_dtype is None and not _layer_has_lora(layer))


def _host_lengths(values):
    """Extract host-side sequence lengths without triggering GPU
    synchronization."""
    if isinstance(values, torch.Tensor):
        if values.device.type != 'cpu':
            return None
        values = values.reshape(-1).tolist()
    return None if values is None else [int(v) for v in values]


def _can_fuse_shared_all_reduce(experts: FusedMoEV4FP4, attn_tp: int, dist_cfg: Any) -> bool:
    """Return whether ``shared_experts`` partial output can piggyback on
    ``experts``'s single AR."""
    if attn_tp <= 1 or not experts.needs_post_all_reduce or dist_cfg.dp != 1:
        return False
    attn_group = getattr(experts, 'attn_tp_group', None)
    attn_gpu_group = None if attn_group is None else attn_group.gpu_group
    if experts.ep_size > 1:
        return experts.ep_size == attn_tp and attn_gpu_group is not None
    return experts.tp == attn_tp and experts.tp_mode == TPMode.DEFAULT and experts.tp_group is attn_gpu_group


def _decode_ue8m0_to_float32(scale: torch.Tensor) -> torch.Tensor:
    """Decode OCP MX UE8M0 exponent bytes to exact IEEE-754 float32 powers of
    two."""
    codes = scale.view(torch.uint8).to(torch.int32)
    # E8M0: 0 -> 2^-127 (fp32 subnormal 0x00400000), 1..254 -> 2^(code-127), 255 -> NaN.
    bits = torch.where(
        codes == 255,
        torch.full_like(codes, 0x7FC00000),
        torch.where(codes == 0, torch.full_like(codes, 0x00400000), codes << 23),
    )
    return bits.view(torch.float32)


def _dequantize_wo_a_shard(
    weight: torch.Tensor,
    scale: torch.Tensor,
    world_size: int = 1,
    rank: int = 0,
) -> torch.Tensor:
    """Dequantize block-FP8 ``wo_a`` weight+scale into BF16, inferring block
    size."""
    if weight.ndim != 2 or scale.ndim != 2:
        raise ValueError(f'Expected 2D wo_a weight and scale, got {tuple(weight.shape)} and {tuple(scale.shape)}.')
    if weight.size(0) % scale.size(0) != 0 or weight.size(1) % scale.size(1) != 0:
        raise ValueError(f'Incompatible wo_a weight {tuple(weight.shape)} and scale {tuple(scale.shape)} shapes.')
    block_m = weight.size(0) // scale.size(0)
    block_n = weight.size(1) // scale.size(1)
    if world_size > 1:
        weight = weight.chunk(world_size, dim=0)[rank].contiguous()
        scale = scale.chunk(world_size, dim=0)[rank].contiguous()
    e8m0_dtype = getattr(torch, 'float8_e8m0fnu', None)
    if scale.dtype == torch.uint8 or (e8m0_dtype is not None and scale.dtype == e8m0_dtype):
        scale_f32 = _decode_ue8m0_to_float32(scale)
    else:
        scale_f32 = scale.float()
    dequant = weight.unflatten(0, (-1, block_m)).unflatten(-1, (-1, block_n)).float()
    dequant = dequant * scale_f32[:, None, :, None]
    return dequant.flatten(2, 3).flatten(0, 1).bfloat16()


def _resolve_engram_placement(device: torch.device | str | None = None) -> str:
    """Resolve Engram placement from ``LMDEPLOY_ENGRAM_PLACEMENT``
    (auto|cpu|gpu)."""
    raw = os.environ.get('LMDEPLOY_ENGRAM_PLACEMENT', envs.engram_placement).strip().lower()
    if raw not in ('auto', 'cpu', 'gpu'):
        raise ValueError(f'Invalid LMDEPLOY_ENGRAM_PLACEMENT={raw!r}; expected auto, cpu, or gpu.')
    if raw == 'auto':
        tp_world_size, _ = get_tp_world_rank('attn')
        if tp_world_size >= 8:
            return 'gpu'
        peer_ok, local_ws = check_intra_node_nvlink_p2p(device=device)
        if peer_ok and local_ws >= 8:
            return 'gpu'
        return 'cpu'
    return raw


def _has_tokenizer_json(model_path: str | None) -> bool:
    """Return whether a local model directory contains tokenizer.json."""
    if not model_path:
        return False
    return os.path.isfile(os.path.join(model_path, 'tokenizer.json'))


def _local_expert_id(experts, eid: int) -> int | None:
    """Use the same contiguous EP interval as the packed weight loader."""
    owns = getattr(experts, 'owns_expert', None)
    if callable(owns):
        if not owns(eid):
            return None
    elif getattr(experts, 'ep_size', 1) > 1:
        if not 0 <= eid - experts.expert_offset < experts.gate_up.num_local_experts:
            return None
    return eid - getattr(experts, 'expert_offset', 0)


def _local_update_key(model, name: str) -> str | None:
    """Normalize a rank-local EP shard for manifest comparison.

    A full HF stream is compared verbatim on every rank. For local streams, accept a different global expert ID only
    within this rank's owned range. TP splits the tensor, so its checkpoint key remains unchanged.
    """
    match = _EXPERT_PARAM_RE.search(name)
    if match is None:
        return name
    layer = model.layers[int(name.split('.')[1])]
    experts = layer.ffn.experts
    if getattr(experts, 'ep_size', 1) <= 1:
        return name
    local_id = _local_expert_id(experts, int(match.group(1)))
    if local_id is None:
        return None
    return name[:match.start(1)] + str(local_id) + name[match.end(1):]


def _map_v41_expert_param_name(name: str) -> tuple[str, int, str] | None:
    """Map checkpoint ``layers.L.ffn.experts.E.w{1,2,3}.{weight,scale}`` to
    FusedMoEV4FP4."""
    match = _EXPERT_PARAM_RE.search(name)
    if match is None:
        return None
    expert_id = int(match.group(1))
    proj = match.group(2)
    suffix = match.group(3)
    prefix = name[:match.start()]
    if proj == 'w1':
        return f'{prefix}.ffn.experts.gate_up.{suffix}', expert_id, 'gate'
    if proj == 'w3':
        return f'{prefix}.ffn.experts.gate_up.{suffix}', expert_id, 'up'
    return f'{prefix}.ffn.experts.down.{suffix}', expert_id, 'down'


@dataclass
class V41Args:
    """Resolved architectural hyperparameters for DeepSeek-V4.1-Flash."""
    dim: int
    n_heads: int
    vocab_size: int
    moe_inter_dim: int
    n_layers: int
    n_routed_experts: int
    n_shared_experts: int
    n_activated_experts: int
    score_func: str
    norm_topk_prob: bool
    route_scale: float
    swiglu_limit: float
    q_lora_rank: int
    head_dim: int
    rope_head_dim: int
    norm_eps: float
    o_groups: int
    o_lora_rank: int
    window_size: int
    compress_ratios: tuple[int, ...]
    kv_source_layer_ids: tuple[int, ...]
    index_source_layer_ids: tuple[int, ...]
    compress_rope_theta: float
    original_seq_len: int
    max_position_embeddings: int
    rope_theta: float
    rope_factor: float
    beta_fast: int
    beta_slow: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    candidate_source_layer_id: int
    candidate_topk_blocks: int
    candidate_block_size: int
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    attention_bias: bool
    engram_compressed_vocab_size: int
    engram_pad_token_id: int

    @classmethod
    def from_config(cls, config: Any) -> V41Args:
        """Parse V41Args from a HuggingFace DeepSeek-V4.1 configuration
        object."""
        text_cfg = getattr(config, 'text_config', config)
        rope_scaling = getattr(text_cfg, 'rope_scaling', None) or getattr(text_cfg, 'rope_parameters', None) or {}
        if not isinstance(rope_scaling, Mapping):
            rope_scaling = {}
        original_seq_len = int(rope_scaling.get('original_max_position_embeddings', 0) or 0)
        rope_factor = float(rope_scaling.get('factor', 1.0))
        beta_fast = int(rope_scaling.get('beta_fast', 32))
        beta_slow = int(rope_scaling.get('beta_slow', 1))
        return cls(
            dim=text_cfg.hidden_size,
            n_heads=text_cfg.num_attention_heads,
            vocab_size=text_cfg.vocab_size,
            moe_inter_dim=text_cfg.moe_intermediate_size,
            n_layers=text_cfg.num_hidden_layers,
            n_routed_experts=text_cfg.n_routed_experts,
            n_shared_experts=getattr(text_cfg, 'n_shared_experts', 1),
            n_activated_experts=text_cfg.num_experts_per_tok,
            score_func=getattr(text_cfg, 'scoring_func', 'sqrtsoftplus'),
            norm_topk_prob=getattr(text_cfg, 'norm_topk_prob', True),
            route_scale=float(getattr(text_cfg, 'routed_scaling_factor', 1.5)),
            swiglu_limit=float(getattr(text_cfg, 'swiglu_limit', 10.0)),
            q_lora_rank=text_cfg.q_lora_rank,
            head_dim=text_cfg.head_dim,
            rope_head_dim=text_cfg.qk_rope_head_dim,
            norm_eps=float(getattr(text_cfg, 'rms_norm_eps', 1e-20)),
            o_groups=text_cfg.o_groups,
            o_lora_rank=text_cfg.o_lora_rank,
            window_size=text_cfg.sliding_window,
            compress_ratios=tuple(get_v41_compress_ratios(config)),
            kv_source_layer_ids=tuple(get_v41_kv_source_layer_ids(config)),
            index_source_layer_ids=tuple(get_v41_index_source_layer_ids(config)),
            compress_rope_theta=float(getattr(text_cfg, 'compress_rope_theta', 160000.0)),
            original_seq_len=original_seq_len,
            max_position_embeddings=int(getattr(text_cfg, 'max_position_embeddings', 1048576)),
            rope_theta=float(getattr(text_cfg, 'rope_theta', 10000.0)),
            rope_factor=rope_factor,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            index_n_heads=text_cfg.index_n_heads,
            index_head_dim=text_cfg.index_head_dim,
            index_topk=text_cfg.index_topk,
            candidate_source_layer_id=int(getattr(text_cfg, 'candidate_source_layer_id', -1)),
            candidate_topk_blocks=int(getattr(text_cfg, 'candidate_topk_blocks', 2048)),
            candidate_block_size=int(getattr(text_cfg, 'candidate_block_size', 8)),
            hc_mult=text_cfg.hc_mult,
            hc_sinkhorn_iters=text_cfg.hc_sinkhorn_iters,
            hc_eps=float(text_cfg.hc_eps),
            attention_bias=bool(getattr(text_cfg, 'attention_bias', False)),
            engram_compressed_vocab_size=int(getattr(text_cfg, 'engram_compressed_vocab_size', 99092)),
            engram_pad_token_id=int(getattr(text_cfg, 'engram_pad_token_id', 2)),
        )


@dataclass
class V41SharedStepState:
    """Per-forward cross-layer attention sharing state (never persisted on
    ``self``)."""

    main_kv: torch.Tensor | None = None
    index_k: torch.Tensor | None = None
    index_out: Any = None
    candidate_blocks: torch.Tensor | None = None
    internal_save_dst_slots: torch.Tensor | None = None
    internal_save_offsets: torch.Tensor | None = None
    internal_win_save: tuple[torch.Tensor, torch.Tensor] | None = None
    allow_tp_shard: bool = True
    replica_buf: torch.Tensor | None = None
    replica_save: tuple[torch.Tensor, torch.Tensor] | None = None
    decode_state: V41SharedStepState | None = None
    prefill_state: V41SharedStepState | None = None

    def partitions(self, meta, slots):
        """Keep YOCO cache references and sparse candidate lists
        independent."""
        if self.decode_state is None:
            self.decode_state = V41SharedStepState(allow_tp_shard=self.allow_tp_shard)
            self.prefill_state = V41SharedStepState(allow_tp_shard=self.allow_tp_shard,
                                                    replica_buf=self.replica_buf, replica_save=self.replica_save)
        k, n = meta.num_decode_seqs, meta.decode_part.sum_q_seqlen
        yield slice(n), meta.decode_part, slots[:k], self.decode_state
        if meta.prefill_part is not None:
            yield slice(n, None), meta.prefill_part, slots[k:], self.prefill_state


class V41CacheOwner(nn.Module):
    """Block-cache owner attached solely to ``kv_source_layer_ids``."""

    def __init__(self, compress_ratio: int, head_dim: int, index_head_dim: int):
        super().__init__()
        if compress_ratio not in (1, 2):
            raise ValueError(f'V41CacheOwner requires compress_ratio in (1, 2), got {compress_ratio}.')
        self.compress_ratio = compress_ratio
        self.head_dim = head_dim
        self.index_head_dim = index_head_dim
        self.kv_cache_name = (
            V41_COMPRESSED_KV_R1_CACHE_NAME if compress_ratio == 1 else V41_COMPRESSED_KV_R2_CACHE_NAME
        )
        self.index_cache_name = (
            V41_INDEX_KV_R1_CACHE_NAME if compress_ratio == 1 else V41_INDEX_KV_R2_CACHE_NAME
        )
        self._bindings: dict[str, BlockCacheBinding] = {}

    def get_block_cache_requests(self, context: BlockCacheRequestContext) -> tuple[BlockCacheRequest, ...]:
        """Request one compressed-KV row and one packed index-K row."""
        kernel_block_size = context.geometry.kernel_block_size
        if kernel_block_size % self.compress_ratio != 0:
            raise ValueError(
                f'kernel_block_size={kernel_block_size} must be divisible by compress_ratio={self.compress_ratio}.'
            )
        entries_per_block = kernel_block_size // self.compress_ratio
        return (
            BlockCacheRequest(
                name=self.kv_cache_name,
                shape=(entries_per_block, V4_PACKED_TOKEN_DIM),
                dtype=torch.float8_e4m3fn,
                per_row_contiguous=True,
            ),
            BlockCacheRequest(
                name=self.index_cache_name,
                shape=v4_packed_index_cache_shape(entries_per_block, self.index_head_dim),
                dtype=torch.uint8,
                per_row_contiguous=True,
            ),
        )

    def bind_block_cache(self, binding: BlockCacheBinding) -> None:
        """Retain the consumer-row binding assigned by the cache collector."""
        self._bindings[binding.cache_name] = binding

    def resolve(self, block_caches: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve owned compressed-KV and index-K physical tensors."""
        if self.kv_cache_name not in self._bindings or self.index_cache_name not in self._bindings:
            raise RuntimeError('V41CacheOwner block caches have not been bound.')
        kv_binding = self._bindings[self.kv_cache_name]
        idx_binding = self._bindings[self.index_cache_name]
        get_row = getattr(block_caches, 'row', None)
        if get_row is not None:
            return (
                get_row(kv_binding.cache_name, kv_binding.consumer_row),
                get_row(idx_binding.cache_name, idx_binding.consumer_row),
            )
        return (
            block_caches[kv_binding.cache_name][kv_binding.consumer_row],
            block_caches[idx_binding.cache_name][idx_binding.consumer_row],
        )


class V41Compressor(nn.Module):
    """DeepSeek-V4.1 ratio-1 or ratio-2 KV compressor returning pre-RoPE
    latents."""

    def __init__(
        self,
        args: V41Args,
        layer_id: int,
        compress_ratio: int,
        dtype: torch.dtype,
        device: torch.device | str | None,
        hc_impl: HCPrePostImpl | None = None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.compress_ratio = compress_ratio
        self.head_dim = args.head_dim
        r2_sources = tuple(lid for lid in args.kv_source_layer_ids if args.compress_ratios[lid] == 2)
        self._r2_layer_idx: int = r2_sources.index(layer_id) if layer_id in r2_sources else -1
        self.enable_deterministic = get_build_model_context().enable_deterministic
        self._hc_impl = hc_impl or get_backend().build_op(
            HCPrePostBuildSpec(args.hc_mult, args.hc_sinkhorn_iters, args.hc_eps),
            enable_deterministic=self.enable_deterministic)
        self.impl = get_backend().build_op(
            V41CompressorBuildSpec(compress_ratio, args.head_dim), enable_deterministic=self.enable_deterministic)
        self.norm = RMSNorm(args.head_dim, args.norm_eps, dtype=dtype, device=device)
        self.register_buffer('_wkv_hi', None, persistent=False)
        self.register_buffer('_wkv_lo', None, persistent=False)
        self.register_buffer('_wgate_hi', None, persistent=False)
        self.register_buffer('_wgate_lo', None, persistent=False)
        self.router_gemm: RouterGemm | None = None
        self._can_use_router_gemm = False
        if compress_ratio == 1:
            self.wkv = build_colwise_linear(args.dim, args.head_dim, False, dtype=dtype, device=device, is_tp=False)
            self.wgate = None
        elif compress_ratio == 2:
            # Ratio-2 pair softmax pooling runs in FP32; cast pooled KV back to BF16 before RMSNorm.
            self.wkv = build_colwise_linear(
                args.dim, args.head_dim, False, dtype=torch.float32, device=device, is_tp=False
            )
            self.wgate = build_colwise_linear(
                args.dim, args.head_dim, False, dtype=torch.float32, device=device, is_tp=False
            )
            self._ensure_router_gemm(device)
        else:
            raise ValueError(f'V41Compressor requires compress_ratio in (1, 2), got {compress_ratio}.')

    def _ensure_router_gemm(self, device: torch.device | str | None) -> bool:
        """Lazily initialize the optional low-latency GEMV kernel for
        compressor scoring."""
        if self.compress_ratio != 2 or self.enable_deterministic:
            return False
        if self.router_gemm is None:
            if not torch.cuda.is_available() or device is None or torch.device(device).type != 'cuda':
                return False
            self.router_gemm = RouterGemm(out_dtype=torch.float32)
            self._can_use_router_gemm = bool(getattr(self.router_gemm.impl, 'allow_cublas_router_gemm', False))
        return self._can_use_router_gemm

    def update_weights(self) -> None:
        """Cache BF16x2 splits of ratio-2 FP32 weights for Hopper/Blackwell
        BF16->FP32 GEMM."""
        if (
            self.compress_ratio != 2
            or self.enable_deterministic
            or not self._hc_impl.supports_shifted_mhc_prefill_fusion()
            or self.wkv.weight.device.type != 'cuda'
            or not self._ensure_router_gemm(self.wkv.weight.device)
        ):
            self._wkv_hi = self._wkv_lo = self._wgate_hi = self._wgate_lo = None
            return
        assert self.wgate is not None
        wkv_hi, wkv_lo = self._hc_impl.split_hc_fn_bf16x2(self.wkv.weight.detach())
        wgate_hi, wgate_lo = self._hc_impl.split_hc_fn_bf16x2(self.wgate.weight.detach())
        self._wkv_hi = wkv_hi
        self._wkv_lo = wkv_lo if bool(wkv_lo.any().item()) else None
        self._wgate_hi = wgate_hi
        self._wgate_lo = wgate_lo if bool(wgate_lo.any().item()) else None

    def forward(
        self,
        x: torch.Tensor,
        slot: torch.Tensor,
        caches: V4Caches,
        v41_meta: V41AttentionMetadata,
        *,
        shared_state: V41SharedStepState | None = None,
    ) -> torch.Tensor:
        """Project and optionally compress KV latents according to
        compress_ratio."""
        if self.compress_ratio == 1:
            return self.norm(self.wkv(x)).view(-1, self.head_dim)

        if (
            not self.enable_deterministic
            and self._wkv_hi is not None
            and self._wgate_hi is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.numel() > 0
            and self._wkv_hi.device == x.device
            and self._can_use_router_gemm
            and self.router_gemm is not None
        ):
            x_2d = x.reshape(-1, x.size(-1))
            kv = self.router_gemm(x_2d, self._wkv_hi)
            if self._wkv_lo is not None:
                kv = kv + self.router_gemm(x_2d, self._wkv_lo)
            score = self.router_gemm(x_2d, self._wgate_hi)
            if self._wgate_lo is not None:
                score = score + self.router_gemm(x_2d, self._wgate_lo)
        else:
            x_f32 = x.float()
            kv = self.wkv(x_f32).view(-1, self.head_dim)
            score = self.wgate(x_f32).view(-1, self.head_dim)
        state = caches.state_cache(V41_COMPRESS_STATE_R2_CACHE_NAME, self.layer_id)
        spec_tx = getattr(v41_meta, 'spec_tx', None)
        rollback_cap = (
            spec_tx.r2_layer_capture(self._r2_layer_idx)
            if spec_tx is not None and self._r2_layer_idx >= 0 and hasattr(spec_tx, 'r2_layer_capture')
            else None
        )
        if rollback_cap is not None:
            pooled = self.impl.compress_r2(kv, score, state, slot, v41_meta, rollback_capture=rollback_cap)
        else:
            pooled = self.impl.compress_r2(kv, score, state, slot, v41_meta)
        if (
            shared_state is not None
            and shared_state.internal_save_dst_slots is not None
            and shared_state.internal_save_offsets is not None
            and not v41_meta.is_decoding
        ):
            self.impl.save_c2_internal_state(
                kv,
                score,
                state,
                shared_state.internal_save_dst_slots,
                shared_state.internal_save_offsets,
                v41_meta.cu_q_seqlens,
                v41_meta.start_pos,
            )
        return self.norm(pooled.to(x.dtype))


class V41Indexer(nn.Module):
    """DeepSeek-V4.1 sparse indexer (no Hadamard transform, no separate
    compressor)."""

    def __init__(
        self,
        config: Any,
        args: V41Args,
        layer_id: int,
        compress_ratio: int,
        owns_k: bool,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.compress_ratio = compress_ratio
        self.owns_k = owns_k
        self.is_candidate_source = layer_id == args.candidate_source_layer_id
        self.uses_candidates = 0 <= args.candidate_source_layer_id < layer_id
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.rope_head_dim = args.rope_head_dim

        quant_config = getattr(config, 'quantization_config', None)
        self.wq_b = build_colwise_linear(
            args.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=args.attention_bias,
            dtype=dtype,
            device=device,
            is_tp=False,
            quant_config=quant_config,
            prefix=f'layers.{layer_id}.attn.indexer.wq_b',
        )
        self.weights_proj = build_colwise_linear(
            args.dim,
            self.n_heads,
            bias=args.attention_bias,
            dtype=dtype,
            device=device,
            is_tp=False,
        )
        if owns_k:
            self.wk = build_colwise_linear(
                args.head_dim,
                self.head_dim,
                bias=False,
                dtype=dtype,
                device=device,
                is_tp=False,
            )
            self.k_norm = RMSNorm(self.head_dim, args.norm_eps, dtype=dtype, device=device)
        else:
            self.wk = None
            self.k_norm = None

        backend = get_backend()
        self._compressor_impl = backend.build_op(V41CompressorBuildSpec(compress_ratio, self.head_dim))
        self.runner = backend.build_op(V41IndexerBuildSpec(
            index_topk=args.index_topk,
            compress_ratio=compress_ratio,
            num_heads=self.n_heads,
            head_dim=self.head_dim,
            is_candidate_source=self.is_candidate_source,
            uses_candidates=self.uses_candidates,
            candidate_topk_blocks=args.candidate_topk_blocks,
            candidate_block_size=args.candidate_block_size,
            deterministic=get_build_model_context().enable_deterministic,
        ))
        self.apply_rotary = ApplyRotaryEmb(enable_fp32_compute=True)

    def write_k(
        self,
        latent: torch.Tensor,
        index_k_cache: torch.Tensor,
        v41_meta: V41AttentionMetadata,
        compress_pos_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """Project, rotate, and scatter pre-RoPE latent keys into
        ``index_k_cache``."""
        assert self.wk is not None and self.k_norm is not None
        rd = self.rope_head_dim
        cos_c, sin_c = compress_pos_emb
        k = self.k_norm(self.wk(latent))
        k_rope = k[..., -rd:].unsqueeze(1)
        _apply_rotary_single_inplace(self.apply_rotary, k_rope, cos_c, sin_c)
        k_values, k_scales = self._compressor_impl.get_packed_index_cache_views(index_k_cache, self.head_dim)
        cache = getattr(v41_meta, 'prefill_index_k_cache', None)
        if cache is not None:
            cache.pop((id(index_k_cache), self.compress_ratio), None)
        self._compressor_impl.fill_compressed_kv(
            k,
            k_values,
            v41_meta.cu_q_seqlens,
            v41_meta.kv_seqlens,
            v41_meta.block_offsets,
            self.compress_ratio,
            v41_meta.block_size,
            v41_meta.max_q_seqlen,
            kv_scale_cache=k_scales,
            is_decoding=getattr(v41_meta, 'is_single_decode', v41_meta.is_decoding),
            write_floor=v41_meta.write_floor,
        )

    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        latent: torch.Tensor | None,
        index_k_cache: torch.Tensor,
        v41_meta: V41AttentionMetadata,
        rotary_pos_emb: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        compress_pos_emb: tuple[torch.Tensor, torch.Tensor],
        shared_state: V41SharedStepState,
        skip_k_write: bool = False,
        allow_tp_shard: bool = True,
    ):
        """Project indexer queries/keys, update index cache, and select sparse
        blocks."""
        rd = self.rope_head_dim
        if self.owns_k and not skip_k_write:
            assert latent is not None
            self.write_k(latent, index_k_cache, v41_meta, compress_pos_emb)

        cos, sin, _ = rotary_pos_emb
        candidates = shared_state.candidate_blocks if self.uses_candidates else None
        spec = (self.runner.get_prefill_tp_shard_spec(x.size(1), v41_meta, x.device, candidates)
                if x.size(0) == 1 and allow_tp_shard and not _has_lora(v41_meta, self.wq_b, self.weights_proj)
                else None)
        if spec is not None:
            world, rank, _ = spec
            x, qr = x[:, rank::world].contiguous(), qr[:, rank::world].contiguous()
            cos, sin = cos[rank::world].contiguous(), sin[rank::world].contiguous()
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        _apply_rotary_single_inplace(self.apply_rotary, q[..., -rd:], cos, sin)
        weights = self.weights_proj(x) * (self.head_dim**-0.5 * self.n_heads**-0.5)

        index_out, new_candidates = self.runner(
            q, weights, index_k_cache, v41_meta, candidate_blocks=candidates, pre_sharded=spec is not None)
        if self.is_candidate_source:
            shared_state.candidate_blocks = new_candidates
        return index_out


def _refresh_hc_buffer(buffer: torch.Tensor | None, value: torch.Tensor) -> torch.Tensor:
    """Reuse compatible storage at weight finalization, including graph-
    captured addresses."""
    if (buffer is not None and not buffer.is_inference() and buffer.shape == value.shape
            and buffer.dtype == value.dtype and buffer.device == value.device):
        buffer.copy_(value)
        return buffer
    return value


class V41GroupedWoA(DeepseekV4BMM):
    """Grouped ``wo_a`` projection retaining canonical FP8+scale with pointer-
    stable packed refresh."""

    def __init__(
        self,
        batch: int,
        in_features: int,
        out_features: int,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ):
        super().__init__(batch, in_features, out_features, dtype=dtype, device=device)
        self.enable_deterministic: bool = get_build_model_context().enable_deterministic
        self._mxfp8_impl = get_backend().build_op(
            V41GroupedWoABuildSpec(self.batch, in_features, out_features, dtype),
            enable_deterministic=self.enable_deterministic)
        self.register_buffer('_fp8_weight', None, persistent=False)
        self.register_buffer('_fp8_scale', None, persistent=False)
        self._fp8_block_size: tuple[int, int] | None = None
        self._packed_fp8_weight: torch.Tensor | None = None
        self._packed_fp8_scale: torch.Tensor | None = None
        self._packed_fp8_meta: Any = None
        self._fp8_counters: torch.Tensor | None = None
        self._offloaded_fp8_weight: torch.Tensor | None = None
        self._offloaded_fp8_scale: torch.Tensor | None = None
        self._fp8_kernel_fn: Any = None
        self._fp8_max_tokens: int = _V41_WO_A_FP8_DEFAULT_MAX_TOKENS

    @staticmethod
    def _copy_or_replace(
        dst: torch.Tensor | None,
        src: torch.Tensor,
        target_device: torch.device,
    ) -> torch.Tensor:
        """Copy or allocate a canonical weight/scale tensor on the target
        device."""
        with torch.inference_mode(False), torch.no_grad():
            src_dev = src if src.device == target_device else src.to(target_device)
            if not src_dev.is_contiguous():
                src_dev = src_dev.contiguous()
            if (
                dst is not None
                and not dst.is_inference()
                and dst.shape == src_dev.shape
                and dst.dtype == src_dev.dtype
                and dst.device == target_device
            ):
                e8m0_dtype = getattr(torch, 'float8_e8m0fnu', None)
                if e8m0_dtype is not None and dst.dtype == e8m0_dtype:
                    dst.view(torch.uint8).copy_(src_dev.view(torch.uint8))
                else:
                    dst.copy_(src_dev)
                return dst
            return src_dev.detach().clone()

    @property
    def has_canonical_fp8(self) -> bool:
        """Return whether canonical FP8 weights and scales are currently
        resident."""
        return self._fp8_weight is not None and self._fp8_scale is not None

    def set_canonical_fp8(
        self,
        weight_shard: torch.Tensor,
        scale_shard: torch.Tensor,
        *,
        block_size: tuple[int, int],
    ) -> None:
        """Retain TP-sharded canonical E4M3 FP8 ``[local_groups, R, K]`` and
        scale ``[local_groups, R//bm, K//bn]``."""
        target_device = self.weight.device
        if target_device.type == 'meta':
            return
        if weight_shard.dtype != torch.float8_e4m3fn:
            # CuTe MXFP8 GEMV expects E4M3; keep E5M2 or other formats on exact BF16 dequant path.
            self.clear_canonical_fp8()
            return
        bm, bn = int(block_size[0]), int(block_size[1])
        w_view = weight_shard.detach().reshape(self.batch, self.out_features, self.in_features)
        s_view = scale_shard.detach().reshape(self.batch, self.out_features // bm, self.in_features // bn)
        self._fp8_weight = self._copy_or_replace(self._fp8_weight, w_view, target_device)
        self._fp8_scale = self._copy_or_replace(self._fp8_scale, s_view, target_device)
        self._fp8_block_size = (bm, bn)
        self._offloaded_fp8_weight = None
        self._offloaded_fp8_scale = None

    def clear_canonical_fp8(self) -> None:
        """Drop canonical and packed FP8 state (e.g. when dense BF16 weights
        override FP8)."""
        self._fp8_weight = None
        self._fp8_scale = None
        self._fp8_block_size = None
        self._offloaded_fp8_weight = None
        self._offloaded_fp8_scale = None
        self._clear_packed_fp8()

    def _clear_packed_fp8(self) -> None:
        """Drop cached backend-packed FP8 wo_a tensors."""
        self._packed_fp8_weight = None
        self._packed_fp8_scale = None
        self._packed_fp8_meta = None
        self._fp8_counters = None
        self._fp8_kernel_fn = None

    def update_weights(self) -> None:
        """Refresh pointer-stable packed FP8 ``wo_a`` buffers when
        ``v41_mxfp8_gemv`` is installed."""
        if (
            self.enable_deterministic
            or self._fp8_weight is None
            or self._fp8_scale is None
            or self._fp8_weight.dtype != torch.float8_e4m3fn
            or self._fp8_weight.device.type == 'meta'
        ):
            self._clear_packed_fp8()
            return
        impl = self._mxfp8_impl
        if not impl.is_available(self._fp8_weight.device):
            self._clear_packed_fp8()
            return
        packed = impl.pack_weights(self._fp8_weight, self._fp8_scale)
        if packed is None:
            self._clear_packed_fp8()
            return
        if len(packed) not in (2, 3):
            raise ValueError(f'pack_wo_a_mxfp8 must return 2 or 3 items, got {len(packed)}.')
        pw, ps = packed[:2]
        meta = packed[2] if len(packed) == 3 else None

        target_dev = self._fp8_weight.device
        self._packed_fp8_weight = self._copy_or_replace(self._packed_fp8_weight, pw, target_dev)
        self._packed_fp8_scale = self._copy_or_replace(self._packed_fp8_scale, ps, target_dev)
        self._packed_fp8_meta = meta
        self._fp8_kernel_fn = impl.forward_bmm
        self._fp8_max_tokens = impl.get_max_tokens()
        packed_w = self._packed_fp8_weight
        if packed_w.is_cuda:
            # One ticket per packed output tile across the local groups.
            size = packed_w.size(0) * packed_w.size(1) if packed_w.ndim == 4 else packed_w.size(0)
            shape = (size,)
            counters = self._fp8_counters
            with torch.inference_mode(False), torch.no_grad():
                if (counters is not None and counters.shape == shape and counters.dtype == torch.int32
                        and counters.device == packed_w.device and not counters.is_inference()):
                    counters.zero_()
                else:
                    self._fp8_counters = impl.alloc_counters(packed_w)
        else:
            self._fp8_counters = None

    def on_sleep(self, level: int = 1) -> None:
        """Clear packed FP8 buffers and offload canonical FP8 tensors during
        sleep."""
        self._clear_packed_fp8()
        if level == 1:
            if self._fp8_weight is not None and self._fp8_scale is not None and self._fp8_weight.is_cuda:
                self._offloaded_fp8_weight = self._fp8_weight.to('cpu', copy=True)
                self._offloaded_fp8_scale = self._fp8_scale.to('cpu', copy=True)
                self._fp8_weight = None
                self._fp8_scale = None
        else:
            self.clear_canonical_fp8()

    def on_wakeup(self) -> None:
        """Restore offloaded canonical FP8 wo_a tensors on engine wakeup."""
        if self._offloaded_fp8_weight is not None and self._offloaded_fp8_scale is not None:
            target_dev = self.weight.device
            if target_dev.type != 'meta':
                fp8_w = self._offloaded_fp8_weight.to(target_dev)
                fp8_s = self._offloaded_fp8_scale.to(target_dev)
                self._fp8_weight = fp8_w
                self._fp8_scale = fp8_s
            self._offloaded_fp8_weight = None
            self._offloaded_fp8_scale = None
        self.update_weights()

    def on_release(self) -> None:
        """Release canonical and packed FP8 wo_a weights."""
        self.clear_canonical_fp8()

    def forward(self, x: torch.Tensor, output: torch.Tensor):
        """Apply grouped wo_a output projection using FP8 or BF16 fallback."""
        if (
            not self.enable_deterministic
            and self._fp8_kernel_fn is not None
            and self._packed_fp8_weight is not None
            and self._packed_fp8_scale is not None
            and x.dtype == torch.bfloat16
            and 0 < x.size(0) <= self._fp8_max_tokens
            and self._packed_fp8_weight.device == x.device
        ):
            res = self._fp8_kernel_fn(x, self._packed_fp8_weight, self._packed_fp8_scale, output,
                                      counters=self._fp8_counters)
            if res is not None:
                if res is not output:
                    output.copy_(res)
                return
        super().forward(x, output)


@dataclass(frozen=True)
class _V41DPReplayUpdates:
    """Temporarily installed ``DPMeta`` token counts across layers
    ``cut..n_layers-1``."""

    dp_meta: Any
    tp_sizes: list[int] | None
    moe_tp_sizes: list[int] | None
    dp_token_counts: tuple[int, ...]
    replay_max_tokens: int


class _V41DecoderReplayPlan(NamedTuple):
    """Per-rank decoder replay plan (3-prefix tuple-compatible with ``(cut,
    rows, replay_meta)``)."""

    cut: int
    rows: torch.Tensor | None
    replay_meta: V41AttentionMetadata | None
    dp_updates: _V41DPReplayUpdates | None = None


@dataclass
class _V41ReplayTailGraphEntry:
    """Captured CUDA graph and static I/O buffers for layers
    ``cut..n_layers-1``."""

    graph: torch.cuda.CUDAGraph
    inputs: dict[str, torch.Tensor]
    outputs: dict[str, torch.Tensor]
    keepalive: tuple[Any, ...] = ()


class _V41ReplayBuffers:
    """Static I/O shared by the serial graphs primed in one warmup.

    The same stream stages inputs, replays one graph and consumes its outputs before staging another. Entries retain
    their own contiguous views, so retiring a graph pool also retains the underlying storage until the fence.
    """

    def __init__(self, max_kv: int):
        self.pages = (max_kv + V41_BLOCK_SIZE - 1) // V41_BLOCK_SIZE
        self.storage: dict[str, torch.Tensor] = {}

    def view(self, name, src, shape):
        if name == 'r1_idx_block_offsets':
            capacity = 192 * self.pages
        elif name in ('h', 'pre_mix', 'pre_attn_in', 'out_h', 'out_aux'):
            capacity = 192 * math.prod(shape[2:])
        elif name in ('cos_c', 'sin_c', 'neg_sin_c'):
            capacity = 192 * math.prod(shape[1:])
        else:
            # Small metadata stays private to each graph.
            return src.new_empty(shape)
        if name not in self.storage:
            self.storage[name] = src.new_empty(capacity)
        buf = self.storage[name]
        if buf.dtype != src.dtype or buf.device != src.device or buf.numel() < math.prod(shape):
            raise ValueError(f'Incompatible replay buffer for {name}')
        return buf[:math.prod(shape)].view(shape)


class _V41ReplayBucket(NamedTuple):
    """Host-only graph capacities.

    A short final sequence absorbs unused checkpoint rows.
    """

    kv: int
    q: int
    dummy: bool

    @classmethod
    def select(cls, args, meta, target=None):
        """Select a captured replay-tail CUDA graph bucket for single-seq
        replay."""
        if (not isinstance(meta, V41AttentionMetadata) or meta.kv_seqlens.numel() != 1
                or meta.block_size != V41_BLOCK_SIZE or args.index_topk != 512 or args.window_size != 128
                or args.candidate_topk_blocks * args.candidate_block_size != 16384):
            return None
        length = int(meta.max_kv_seqlen or 0)
        q = int(meta.max_q_seqlen or 0)
        ratio = meta.get_ratio_meta(1)
        if ratio is None:
            return None
        idx = ratio.index_score_meta
        if (not 0 < length <= _V41_REPLAY_TAIL_GRAPH_MAX_KV_SEQLEN or meta.sum_kv_seqlen != length
                or not (q == 1 or 128 <= q <= 192) or meta.kv_floor is None
                or ratio.prefill is None or ratio.prefill.total_flat_kv_tokens != length + q
                or meta.prefill_shared is None or meta.prefill_shared.token_seq.numel() != q
                or idx is None or idx.max_k_seqlen != length or idx.schedule_metadata is not None
                or idx.chunk_schedule_metadata is not None):
            return None
        kv = target or next(cap for cap in _V41_REPLAY_KV_BUCKETS if length <= cap)
        if kv < length:
            raise ValueError('Replay KV capacity is smaller than the live prompt')
        if kv > _V41_REPLAY_TAIL_GRAPH_MAX_KV_SEQLEN:
            raise ValueError('Replay KV capacity exceeds the maximum bucket')
        # An exactly aligned prompt may save the preceding block (delta=64).
        # Keep the same second sequence with zero rows in that case.
        dummy = q > 128
        return cls(kv, 192 if dummy else q, dummy)

    def copy_inputs(self, live, length, buffers=None, *, shared: _V41ReplayBuffers | None = None):
        """Create buffers once, then only update slices in-place on the caller
        stream."""
        q = live['ps_token_seq'].numel()
        pad = self.q - q
        bsz = 2 if self.dummy else 1
        pages = (self.kv + V41_BLOCK_SIZE - 1) // V41_BLOCK_SIZE
        live_pages = (length + V41_BLOCK_SIZE - 1) // V41_BLOCK_SIZE
        if not 0 < length <= self.kv or not 0 <= pad < V41_BLOCK_SIZE or (pad and not self.dummy):
            raise ValueError('Invalid replay length or query padding')
        allocate = buffers is None
        if allocate:
            buffers = {}

        def buffer(name, src, shape):
            if allocate:
                buffers[name] = src.new_empty(shape) if shared is None else shared.view(name, src, shape)
            return buffers[name]

        for name, src in live.items():
            if name in ('block_offsets', 'r1_idx_block_offsets'):
                n = bsz if name == 'block_offsets' else self.q
                dst = buffer(name, src, (n, pages))
                if src.size(1) < live_pages or src.size(0) != (1 if name == 'block_offsets' else q):
                    raise ValueError(f'Incomplete replay page table for {name}')
                dst[:src.size(0), :live_pages].copy_(src[:, :live_pages])
                if live_pages < pages:
                    dst[:, live_pages:].fill_(-1)
                if self.dummy:
                    # Flatten loads compressed KV even for a negative slot. Only
                    # the first page is used (pad <= 63). Read an initialized
                    # page of the live sequence, never arbitrary physical page 0.
                    dst[src.size(0):].fill_(-1)
                    dst[src.size(0):, :1].copy_(src[:1, :1])
            elif name in ('cu_q_seqlens', 'r1_cu_k'):
                dst = buffer(name, src, (bsz + 1,))
                dst[:2].copy_(src[:2])
                if self.dummy:
                    if name == 'cu_q_seqlens':
                        dst[2:].fill_(self.q)
                    else:
                        torch.add(src[1:2], 2 * pad, out=dst[2:3])
            elif name == 'cu_seqlens_k':
                # The engine may omit this prefix sum on the startup dummy.
                continue
            elif name in ('safe_state_ids', 'q_seqlens', 'kv_seqlens', 'ps_uncomp_lens', 'r1_flat_lens',
                          'start_pos', 'kv_floor'):
                dst = buffer(name, src, (bsz,))
                dst[:1].copy_(src.reshape(-1))
                if self.dummy:
                    value = pad
                    if name == 'safe_state_ids':
                        value = -1
                    elif name == 'r1_flat_lens':
                        value = 2 * pad
                    elif name in ('start_pos', 'kv_floor'):
                        value = 0
                    dst[1:].fill_(value)
            else:
                axis = 1 if name in ('h', 'pre_mix', 'pre_attn_in') else 0
                shape = list(src.shape)
                shape[axis] = self.q
                dst = buffer(name, src, shape)
                dst.narrow(axis, 0, q).copy_(src)
                if self.dummy:
                    tail = dst.narrow(axis, q, pad)
                    if name == 'ps_token_pos':
                        tail.copy_(src[:pad])
                    elif name in ('pw_slot', 'pw_ring_pos', 'int_save_slot', 'int_save_pos'):
                        tail.fill_(-1)
                    elif name in ('ps_token_seq', 'r1_idx_context_lens'):
                        tail.fill_(1)
                    else:
                        # Padded query, rotary inputs and topk_seqlens are all zero.
                        tail.zero_()
        cu_k = buffer('cu_seqlens_k', live['cu_q_seqlens'], (bsz + 1,))
        cu_k[:1].zero_()
        cu_k[1:2].copy_(live['kv_seqlens'])
        if self.dummy:
            torch.add(cu_k[1:2], pad, out=cu_k[2:3])
        return buffers


def _replay_meta_inputs(meta):
    """Extract ratio-1 index and prefill SWA tensors needed for replay-tail
    graphs."""
    ratio = meta.get_ratio_meta(1)
    idx = ratio.index_score_meta
    pw, ps = meta.prefill_window, meta.prefill_shared
    inputs = dict(
        block_offsets=meta.block_offsets, cu_q_seqlens=meta.cu_q_seqlens,
        kv_seqlens=meta.kv_seqlens, q_seqlens=meta.q_seqlens, start_pos=meta.start_pos,
        pw_slot=pw.slot, pw_ring_pos=pw.ring_pos, ps_token_seq=ps.token_seq,
        ps_token_pos=ps.token_pos, ps_uncomp_lens=ps.uncompressed_kv_lens,
        r1_cu_k=ratio.prefill.cu_seqlens_k, r1_flat_lens=ratio.prefill.flat_kv_lens)
    if meta.cu_seqlens_k is not None:
        inputs['cu_seqlens_k'] = meta.cu_seqlens_k
    if meta.kv_floor is not None:
        inputs['kv_floor'] = meta.kv_floor
    if idx is not None:
        inputs.update(r1_idx_context_lens=idx.context_lens, r1_idx_topk_seqlens=idx.topk_seqlens,
                      r1_idx_block_offsets=idx.block_offsets)
        if idx.schedule_metadata is not None:
            inputs['r1_idx_schedule_metadata'] = idx.schedule_metadata
        if idx.chunk_schedule_metadata is not None:
            for ci, ct in enumerate(idx.chunk_schedule_metadata):
                inputs[f'r1_idx_chunk_{ci}'] = ct
    return inputs


def _static_replay_meta(meta, inputs, bucket: _V41ReplayBucket | None):
    """Rebind every captured tensor, including per-row score metadata, to
    graph-owned storage."""
    ratio = meta.get_ratio_meta(1)
    pw = replace(meta.prefill_window, slot=inputs['pw_slot'], ring_pos=inputs['pw_ring_pos'])
    ps = replace(meta.prefill_shared, token_seq=inputs['ps_token_seq'], token_pos=inputs['ps_token_pos'],
                 uncompressed_kv_lens=inputs['ps_uncomp_lens'])
    flat = replace(ratio.prefill, cu_seqlens_k=inputs['r1_cu_k'], flat_kv_lens=inputs['r1_flat_lens'])
    idx = ratio.index_score_meta
    if idx is not None:
        chunks = idx.chunk_schedule_metadata
        idx_extra = (
            dict(seq_block_offsets=inputs['block_offsets'], token_seq=inputs['ps_token_seq'])
            if hasattr(idx, 'seq_block_offsets')
            else {}
        )
        idx = replace(idx, context_lens=inputs['r1_idx_context_lens'], topk_seqlens=inputs['r1_idx_topk_seqlens'],
                      block_offsets=inputs['r1_idx_block_offsets'],
                      schedule_metadata=inputs.get('r1_idx_schedule_metadata'),
                      chunk_schedule_metadata=([inputs[f'r1_idx_chunk_{i}'] for i in range(len(chunks))]
                                               if chunks is not None else None),
                      **idx_extra)
    max_q, max_kv = meta.max_q_seqlen, meta.max_kv_seqlen
    sum_q, sum_kv = meta.sum_q_seqlen, meta.sum_kv_seqlen
    if bucket is not None:
        max_q = sum_q = bucket.q
        max_kv = bucket.kv
        sum_kv = max_kv + (V41_BLOCK_SIZE if bucket.dummy else 0)
        # One real sequence plus at most 63 dummy KV entries. The flattened
        # buffer also contains the uncompressed Q rows, exactly 192 with padding.
        flat = replace(flat, max_flat_kv_len=max_kv + max_q, total_flat_kv_tokens=sum_kv + sum_q,
                       compress_width=max_kv)
        idx = replace(idx, max_k_seqlen=max_kv)
    r1 = replace(ratio, prefill=flat, index_score_meta=idx, decode=None, flash_mla_sched_meta=None)
    return type(meta)(
        is_decoding=False, block_offsets=inputs['block_offsets'], cu_q_seqlens=inputs['cu_q_seqlens'],
        kv_seqlens=inputs['kv_seqlens'], q_seqlens=inputs['q_seqlens'], start_pos=inputs['start_pos'],
        max_kv_seqlen=max_kv, max_q_seqlen=max_q, block_size=meta.block_size,
        sum_kv_seqlen=sum_kv, sum_q_seqlen=sum_q, cu_seqlens_k=inputs.get('cu_seqlens_k'),
        prefill_window=pw, prefill_shared=ps, ratio_meta={1: r1}, kv_floor=inputs.get('kv_floor'),
        ring_storage_capacity=meta.ring_storage_capacity)


@dataclass(frozen=True)
class _V41PrefillSP:
    """Contiguous token partitions over a single common attention / FFN TP
    group."""

    tokens: int
    world: int
    rank: int
    group: torch_dist.ProcessGroup

    @property
    def rows(self) -> int:
        """Return the padded per-rank token count for sequence-parallel
        prefill."""
        return (self.tokens + self.world - 1) // self.world

    def shard(self, x: torch.Tensor) -> torch.Tensor:
        """Slice dimension zero.

        Only the last incomplete partition needs padding.
        """
        start = self.rank * self.rows
        local = x[start:start + self.rows]
        if local.size(0) == self.rows:
            return local
        padded = x.new_zeros((self.rows, *x.shape[1:]))
        padded[:local.size(0)].copy_(local)
        return padded

    def gather(self, local: torch.Tensor) -> torch.Tensor:
        """All-gather sequence-parallel token slices across attention TP
        ranks."""
        full = local.new_empty((self.rows * self.world, *local.shape[1:]))
        torch_dist.all_gather_into_tensor(full, local.contiguous(), group=self.group)
        return full[:self.tokens]

    def reduce_scatter(self, partial: torch.Tensor) -> torch.Tensor:
        """Reduce-scatter partial outputs across attention TP ranks."""
        x = partial.reshape(self.tokens, -1)
        pad = self.rows * self.world - self.tokens
        if pad:
            # Avoid a full-buffer zero fill on both reductions of every layer.
            padded = x.new_empty((self.rows * self.world, x.size(1)))
            padded[:self.tokens].copy_(x)
            padded[self.tokens:].zero_()
            x = padded
        local = x.new_empty((self.rows, x.size(1)))
        torch_dist.reduce_scatter_tensor(local, x.contiguous(), group=self.group)
        return local

    def replay_rows(self, x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """Every requested row has one owner.

        Avoid a dynamic-size nonzero or a full HC gather.
        """
        local = rows - self.rank * self.rows
        valid = (local >= 0) & (local < self.rows)
        out = x.index_select(1, local.clamp(0, self.rows - 1))
        out.masked_fill_(~valid.view(1, -1, *([1] * (x.ndim - 2))), 0)
        torch_dist.all_reduce(out, group=self.group)
        return out

    def project_attention(self, attn, x: torch.Tensor):
        """Non-source layers only consume Q-A and KV, not the wide input
        residual."""
        projected = attn.wq_a_wkv(x)[0]
        if attn.is_kv_source or attn.is_index_source:
            full = self.gather(torch.cat((x[0], projected), dim=-1))
            full_x, qkv = full.split((x.size(-1), projected.size(-1)), dim=-1)
            return full_x.unsqueeze(0), qkv.unsqueeze(0)
        return x, self.gather(projected).unsqueeze(0)

    def gather_routes(self, weights, indices):
        # Bitcast to preserve FP32 weights exactly in a single metadata collective.
        """All-gather packed MoE routing weights and expert IDs across TP
        ranks."""
        packed = torch.cat((weights.view(torch.int32), indices.to(torch.int32)), dim=-1)
        w, ids = self.gather(packed).chunk(2, dim=-1)
        return w.contiguous().view(torch.float32), ids.to(indices.dtype).contiguous()


class V41Attention(nn.Module):
    """DeepSeek-V4.1 latent attention with sliding window and shared compressed
    KV."""

    def __init__(
        self,
        config: Any,
        layer_id: int,
        args: V41Args,
        dtype: torch.dtype,
        device: torch.device | str | None,
        hc_impl: HCPrePostImpl | None = None,
    ):
        super().__init__()
        quant_config = getattr(config, 'quantization_config', None)
        world_size, self.attn_rank = get_tp_world_rank('attn')
        self.attn_tp = world_size
        self.enable_deterministic = get_build_model_context().enable_deterministic
        self.wqa_sp_min_tokens = int(os.environ.get('LMDEPLOY_V41_WQA_SP_MIN_TOKENS', '2048'))
        if args.o_groups % world_size != 0:
            raise ValueError(f'o_groups={args.o_groups} must be divisible by attn_tp={world_size}.')
        if args.n_heads % world_size != 0:
            raise ValueError(f'n_heads={args.n_heads} must be divisible by attn_tp={world_size}.')

        self.layer_id = layer_id
        self.n_heads = args.n_heads
        self.n_local_heads = args.n_heads // world_size
        self.head_dim = args.head_dim
        self.q_lora_rank = args.q_lora_rank
        self.rope_head_dim = args.rope_head_dim
        self.n_groups = args.o_groups
        self.n_local_groups = args.o_groups // world_size
        self.o_lora_rank = args.o_lora_rank
        self.window_size = args.window_size
        self.compress_ratio = args.compress_ratios[layer_id]
        self.softmax_scale = self.head_dim**-0.5
        self.is_kv_source = layer_id in args.kv_source_layer_ids
        self.is_index_source = layer_id in args.index_source_layer_ids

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
            prefix=f'layers.{layer_id}.attn.wq_a_wkv',
        )
        block_size = getattr(self.wq_a_wkv, 'block_size', 1)
        if block_size > 1 and args.q_lora_rank % block_size != 0:
            raise ValueError(
                f'q_lora_rank={args.q_lora_rank} must be divisible by block_size={block_size} for fused wq_a_wkv.'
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
            prefix=f'layers.{layer_id}.attn.wq_b',
        )
        self.kv_norm = RMSNorm(args.head_dim, args.norm_eps, dtype=dtype, device=device)
        self.wo_a = V41GroupedWoA(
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
            prefix=f'layers.{layer_id}.attn.wo_b',
        )

        self.cache_owner: V41CacheOwner | None = None
        self.compressor: V41Compressor | None = None
        self.indexer: V41Indexer | None = None
        if self.is_kv_source:
            self.cache_owner = V41CacheOwner(self.compress_ratio, self.head_dim, args.index_head_dim)
            self.compressor = V41Compressor(args, layer_id, self.compress_ratio, dtype, device, hc_impl)
        if self.is_index_source:
            self.indexer = V41Indexer(
                config, args, layer_id, self.compress_ratio, owns_k=self.is_kv_source, dtype=dtype, device=device
            )

        self.attn_runner = get_backend().build_op(V41AttentionBuildSpec(
            head_dim=self.head_dim,
            scale=self.softmax_scale,
            window_size=self.window_size,
            compress_ratio=self.compress_ratio,
            deterministic=self.enable_deterministic,
        ))
        self.apply_rotary = ApplyRotaryEmb(enable_fp32_compute=True)

    def _project_q_kv(self, x: torch.Tensor, meta: V41AttentionMetadata,
                      allow_wqa_sp: bool = True) -> torch.Tensor:
        """Project query and KV latents with optional TP sequence-parallel
        overlap."""
        total = x.size(0) * x.size(1)
        if (self.attn_tp <= 1 or self.enable_deterministic or meta.is_decoding or not x.is_cuda
                or not allow_wqa_sp or _has_lora(meta, self.wq_a_wkv)
                or self.wqa_sp_min_tokens <= 0 or total < self.wqa_sp_min_tokens
                or torch.cuda.is_current_stream_capturing()):
            return self.wq_a_wkv(x)
        group = get_dist_manager().current_context().attn_tp_group.gpu_group
        if group is None:
            return self.wq_a_wkv(x)
        rows = (total + self.attn_tp - 1) // self.attn_tp
        start = self.attn_rank * rows
        local = x.reshape(total, -1)[start:start + rows]
        if local.size(0) != rows:
            local = F.pad(local, (0, 0, 0, rows - local.size(0)))
        projected = self.wq_a_wkv(local).contiguous()
        gathered = projected.new_empty((rows * self.attn_tp, projected.size(-1)))
        torch_dist.all_gather_into_tensor(gathered, projected, group=group)
        return gathered[:total].view(*x.shape[:-1], -1)

    def forward_kv(
        self,
        x: torch.Tensor,
        caches: V4Caches,
        v41_meta: V41AttentionMetadata,
        compress_pos_emb: tuple[torch.Tensor, torch.Tensor],
        shared_state: V41SharedStepState,
        slot: torch.Tensor | None = None,
    ) -> None:
        """Write full-sequence ratio-1 compressed KV and index K prior to
        decoder replay trim."""
        if not self.is_kv_source or self.compress_ratio != 1:
            raise ValueError(
                f'forward_kv requires a ratio-1 KV source layer, got layer {self.layer_id} '
                f'(is_kv_source={self.is_kv_source}, compress_ratio={self.compress_ratio}).'
            )
        assert self.cache_owner is not None and self.compressor is not None
        main_kv_cache, index_k_cache = self.cache_owner.resolve(caches.block_caches)
        shared_state.main_kv = main_kv_cache
        shared_state.index_k = index_k_cache
        if x.numel() == 0:
            return  # The entire chunk belongs to immutable owner pages.
        latent = self.compressor(x, slot, caches, v41_meta)
        if self.is_index_source and self.indexer is not None and self.indexer.owns_k:
            self.indexer.write_k(latent, index_k_cache, v41_meta, compress_pos_emb)
        rd = self.rope_head_dim
        cos_c, sin_c = compress_pos_emb
        latent_rope = latent[..., -rd:].unsqueeze(1)
        _apply_rotary_single_inplace(self.apply_rotary, latent_rope, cos_c, sin_c)
        self.compressor.impl.fill_compressed_kv(
            latent,
            None,
            v41_meta.cu_q_seqlens,
            v41_meta.kv_seqlens,
            v41_meta.block_offsets,
            self.compress_ratio,
            v41_meta.block_size,
            v41_meta.max_q_seqlen,
            fp8_cache=main_kv_cache,
            is_decoding=getattr(v41_meta, 'is_single_decode', v41_meta.is_decoding),
            write_floor=v41_meta.write_floor,
        )

    def forward(
        self,
        x: torch.Tensor,
        v41_meta: V41AttentionMetadata,
        slot: torch.Tensor,
        caches: V4Caches,
        shared_state: V41SharedStepState,
        rotary_pos_emb: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        compress_pos_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        skip_kv_write: bool = False,
        write_window: bool = True,
        sp: _V41PrefillSP | None = None,
    ) -> torch.Tensor:
        """Run V4.1 Sparse MLA and SWA attention, compression, and output
        projection."""
        rd = self.rope_head_dim
        cos, sin, neg_sin = rotary_pos_emb

        if sp is None:
            q_a_kv = self._project_q_kv(x, v41_meta, allow_wqa_sp=shared_state.allow_tp_shard)
        else:
            x, q_a_kv = sp.project_attention(self, x)
        q_a, kv_in = q_a_kv.split((self.q_lora_rank, self.head_dim), dim=-1)
        qr = self.q_norm(q_a)
        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
        kv = self.kv_norm(kv_in)

        if q.numel() > 0:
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
                n_tokens = q_rope.shape[0] * q_rope.shape[1]
                q_rope_3d, kv_rope_3d = self.apply_rotary(
                    q_rope.reshape(n_tokens, self.n_local_heads, rd),
                    kv_rope.reshape(n_tokens, 1, rd),
                    cos,
                    sin,
                    inplace=False,
                    complex_mode=True,
                )
                q[..., -rd:] = q_rope_3d.reshape_as(q_rope)
                kv[..., -rd:] = kv_rope_3d.reshape_as(kv_rope)

        if v41_meta.decode_part is None:
            out = self._attend(x, q, kv, qr, v41_meta, slot, caches, shared_state, rotary_pos_emb,
                               compress_pos_emb, skip_kv_write, write_window)
        else:
            parts = []
            for span, meta, slots, state in shared_state.partitions(v41_meta, slot):
                rope = tuple(t[span] for t in rotary_pos_emb)
                comp = tuple(t[span] for t in compress_pos_emb) if compress_pos_emb else None
                # Only source layers gather the full input residual under sequence parallelism.
                part_x = x[:, span] if self.is_kv_source or self.is_index_source else None
                parts.append(self._attend(part_x, q[:, span], kv[:, span], qr[:, span],
                                          meta, slots, caches, state, rope, comp, skip_kv_write, write_window))
            out = torch.cat(parts, dim=1) if len(parts) == 2 else parts[0]

        # Inverse RoPE (conjugate) on the rotary tail prior to grouped wo_a BMM.
        _apply_rotary_single_inplace(self.apply_rotary, out[..., -rd:], cos, neg_sin)
        total_tokens = out.size(0) * out.size(1)
        proj_in = out.view(total_tokens, self.n_local_groups, -1)
        proj_out = proj_in.new_empty(*proj_in.shape[:-1], self.o_lora_rank)
        self.wo_a(proj_in, proj_out)
        wo_in = proj_out.flatten(-2, -1).view(out.size(0), out.size(1), -1)
        if sp is not None:
            partial = self.wo_b._forward_default(wo_in, all_reduce=False, tp_sizes=None)
            return sp.reduce_scatter(partial).unsqueeze(0)
        return self.wo_b(wo_in)

    def _attend(self, x, q, kv, qr, v41_meta, slot, caches, shared_state, rotary_pos_emb,
                compress_pos_emb, skip_kv_write, write_window):
        """Run one paged or varlen domain after joint projection and RoPE."""
        rd = self.rope_head_dim
        main_kv_cache = None
        index_out = None
        if self.compress_ratio > 0:
            assert compress_pos_emb is not None
            latent = None
            if self.is_kv_source and not skip_kv_write:
                assert self.cache_owner is not None and self.compressor is not None
                main_kv_cache, index_k_cache = self.cache_owner.resolve(caches.block_caches)
                shared_state.main_kv = main_kv_cache
                shared_state.index_k = index_k_cache
                latent = self.compressor(x, slot, caches, v41_meta, shared_state=shared_state)
            else:
                main_kv_cache = shared_state.main_kv
                index_k_cache = shared_state.index_k

            # Indexer must consume pre-RoPE latent before Attention rotates and writes main KV.
            if self.is_index_source:
                assert self.indexer is not None and index_k_cache is not None
                index_out = self.indexer(
                    x,
                    qr,
                    latent,
                    index_k_cache,
                    v41_meta,
                    rotary_pos_emb,
                    compress_pos_emb,
                    shared_state,
                    skip_k_write=skip_kv_write,
                    allow_tp_shard=shared_state.allow_tp_shard,
                )
                shared_state.index_out = index_out
            else:
                index_out = shared_state.index_out

            if self.is_kv_source and not skip_kv_write and latent is not None:
                cos_c, sin_c = compress_pos_emb
                latent_rope = latent[..., -rd:].unsqueeze(1)
                _apply_rotary_single_inplace(self.apply_rotary, latent_rope, cos_c, sin_c)
                self.compressor.impl.fill_compressed_kv(
                    latent,
                    None,
                    v41_meta.cu_q_seqlens,
                    v41_meta.kv_seqlens,
                    v41_meta.block_offsets,
                    self.compress_ratio,
                    v41_meta.block_size,
                    v41_meta.max_q_seqlen,
                    fp8_cache=main_kv_cache,
                    is_decoding=getattr(v41_meta, 'is_single_decode', v41_meta.is_decoding),
                    write_floor=v41_meta.write_floor,
                )

        window_state_fp8 = caches.state_cache(V41_WINDOW_KV_CACHE_NAME, self.layer_id)
        internal_win_save = shared_state.internal_win_save
        dst2_cache = window_state_fp8
        if shared_state.replica_buf is not None and self.layer_id < shared_state.replica_buf.size(1):
            dst2_cache = shared_state.replica_buf[:, self.layer_id]
            internal_win_save = shared_state.replica_save
        if write_window and internal_win_save is not None and not v41_meta.is_decoding and kv.is_cuda:
            out = self.attn_runner(
                q,
                kv,
                self.attn_sink,
                v41_meta,
                window_state_fp8,
                main_kv_cache,
                slot,
                index_out=index_out,
                write_window=False,
            )
            prefill_window = v41_meta.prefill_window
            if prefill_window is not None and kv.numel() > 0:
                slot2, ring_pos2 = internal_win_save
                self.attn_runner.pack_window_tokens_fp8(
                    kv.reshape(-1, self.head_dim),
                    window_state_fp8,
                    prefill_window.slot,
                    prefill_window.ring_pos,
                    dst2_cache=dst2_cache,
                    slot2=slot2,
                    positions2=ring_pos2,
                )
        else:
            out = self.attn_runner(
                q, kv, self.attn_sink, v41_meta, window_state_fp8, main_kv_cache, slot, index_out=index_out,
                write_window=write_window,
            )
        return out


class V41Gate(nn.Module):
    """Ungrouped MoE router (``sqrtsoftplus`` + ``noaux_tc`` with text/VL
    bias)."""

    def __init__(self, args: V41Args, dtype: torch.dtype, device: torch.device | str | None,
                 hc_impl: HCPrePostImpl | None = None):
        super().__init__()
        self.topk = args.n_activated_experts
        self.score_func = args.score_func
        self.norm_topk_prob = args.norm_topk_prob
        self.route_scale = args.route_scale
        self._enable_deterministic = get_build_model_context().enable_deterministic
        self._hc_impl = hc_impl or get_backend().build_op(
            HCPrePostBuildSpec(args.hc_mult, args.hc_sinkhorn_iters, args.hc_eps),
            enable_deterministic=self.enable_deterministic)
        self.router_impl = get_backend().build_op(
            RouterNoauxTCBuildSpec(scoring_func=self.score_func, top_k=self.topk, n_group=1, top_k_group=1,
                                   n_routed_experts=args.n_routed_experts, routed_scaling_factor=self.route_scale,
                                   renormalize=self.norm_topk_prob),
            enable_deterministic=self.enable_deterministic)
        self.weight = nn.Parameter(
            torch.empty(args.n_routed_experts, args.dim, dtype=dtype, device=device), requires_grad=False
        )
        self.bias = nn.Parameter(
            torch.empty(args.n_routed_experts, dtype=torch.float32, device=device), requires_grad=False
        )
        # Always allocate bias_vl even in text-only mode for strict weight accounting.
        self.bias_vl = nn.Parameter(
            torch.empty(args.n_routed_experts, dtype=torch.float32, device=device), requires_grad=False
        )
        self.router_gemm: RouterGemm | None = None
        self._can_use_router_gemm = False
        self._ensure_router_gemm(device)
        self.register_buffer('_weight_hi', None, persistent=False)
        self.register_buffer('_weight_lo', None, persistent=False)

    def _ensure_router_gemm(self, device: torch.device | str | None) -> bool:
        """Lazily attach a fast GEMV kernel for MoE router logits."""
        if self.enable_deterministic:
            return False
        if self.router_gemm is None:
            if not torch.cuda.is_available() or device is None or torch.device(device).type != 'cuda':
                return False
            self.router_gemm = RouterGemm(out_dtype=torch.float32)
            self._can_use_router_gemm = bool(getattr(self.router_gemm.impl, 'allow_cublas_router_gemm', False))
        return self._can_use_router_gemm

    def update_weights(self) -> None:
        """Cache BF16x2 split only when ``weight`` is non-BF16 (BF16 runs
        ``RouterGemm`` directly)."""
        if not self.enable_deterministic and self.weight.device.type == 'cuda':
            self.router_impl.warmup(self.weight.device)
        if (
            self.enable_deterministic
            or not self._hc_impl.supports_shifted_mhc_prefill_fusion()
            or self.weight.device.type != 'cuda'
            or not self._ensure_router_gemm(self.weight.device)
            or self.weight.dtype == torch.bfloat16
        ):
            self._weight_hi = None
            self._weight_lo = None
            return
        w_hi, w_lo = self._hc_impl.split_hc_fn_bf16x2(self.weight.detach())
        self._weight_hi = w_hi
        self._weight_lo = w_lo if bool(w_lo.any().item()) else None

    @property
    def enable_deterministic(self):
        """Get or set deterministic routing mode on the MoE gate."""
        return self._enable_deterministic

    @enable_deterministic.setter
    def enable_deterministic(self, value):
        """Get or set deterministic routing mode on the MoE gate."""
        self._enable_deterministic = value
        self.router_impl.enable_deterministic = value

    def forward(
        self,
        x: torch.Tensor,
        image_mask: torch.Tensor | None = None,
        out_routed_experts: torch.Tensor | None = None,
        layer_id: int = 0,
        ids_dtype: torch.dtype = torch.int64,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute top-k routed expert weights, expert IDs, and optional R3
        traces."""
        if (
            not self.enable_deterministic
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and self.weight.dtype == torch.bfloat16
            and x.dim() == 2
            and 1 <= x.size(0) <= 8
            and self.score_func == 'sqrtsoftplus'
        ):
            fused_out = self.router_impl.try_fused_gate_router(
                x, self.weight, self.bias, bias_vl=self.bias_vl, image_mask=image_mask,
                out_routed_experts=out_routed_experts, layer_id=layer_id, ids_dtype=ids_dtype)
            if fused_out is not None:
                return fused_out
        if (
            not self.enable_deterministic
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and x.numel() > 0
            and self._can_use_router_gemm
            and self.router_gemm is not None
        ):
            if self.weight.dtype == torch.bfloat16:
                logits = self.router_gemm(x, self.weight)
            elif self._weight_hi is not None and self._weight_hi.device == x.device:
                logits = self.router_gemm(x, self._weight_hi)
                if self._weight_lo is not None:
                    logits = logits + self.router_gemm(x, self._weight_lo)
            else:
                logits = F.linear(x.float(), self.weight.float())
        else:
            logits = F.linear(x.float(), self.weight.float())

        return self.router_impl.forward(
            logits, self.bias, bias_vl=self.bias_vl, image_mask=image_mask,
            out_routed_experts=out_routed_experts, layer_id=layer_id, ids_dtype=ids_dtype)


class V41SharedExpert(nn.Module):
    """DeepSeek-V4.1 shared SwiGLU expert sharded across ``attn_tp``."""

    def __init__(
        self,
        config: Any,
        layer_id: int,
        dim: int,
        inter_dim: int,
        swiglu_limit: float | None = None,
        all_reduce: bool = True,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        attn_tp, _ = get_tp_world_rank('attn')
        is_tp = attn_tp > 1
        if is_tp and inter_dim % attn_tp != 0:
            raise ValueError(f'shared_experts inter_dim={inter_dim} must be divisible by attn_tp={attn_tp}.')
        quant_config = getattr(config, 'quantization_config', None)
        self.is_tp = is_tp
        self.swiglu_limit = swiglu_limit
        self._enable_deterministic = get_build_model_context().enable_deterministic
        self.w13 = build_merged_colwise_linear(
            dim,
            [inter_dim, inter_dim],
            bias=False,
            dtype=dtype,
            device=device,
            quant_config=quant_config,
            is_tp=is_tp,
            dp_gather=False,
            check_dist=False,
            layer_type='attn',
            prefix=f'layers.{layer_id}.ffn.shared_experts.w13',
        )
        block_size = getattr(self.w13, 'block_size', 1)
        if is_tp and block_size > 1 and (inter_dim // attn_tp) % block_size != 0:
            raise ValueError(
                f'shared_experts inter_dim={inter_dim} must be divisible by attn_tp * block_size '
                f'({attn_tp} * {block_size}).'
            )
        self.w2 = build_rowwise_linear(
            inter_dim,
            dim,
            bias=False,
            dtype=dtype,
            device=device,
            is_tp=is_tp,
            quant_config=quant_config,
            all_reduce=all_reduce and is_tp,
            check_dist=False,
            layer_type='attn',
            prefix=f'layers.{layer_id}.ffn.shared_experts.w2',
        )
        self.act_fn = SiluAndMul(inplace=False, swiglu_limit=swiglu_limit)

    @property
    def enable_deterministic(self):
        """Get or set deterministic activation mode on the shared expert."""
        return self._enable_deterministic

    @enable_deterministic.setter
    def enable_deterministic(self, value):
        """Get or set deterministic activation mode on the shared expert."""
        self._enable_deterministic = value
        self.act_fn.impl.enable_deterministic = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the SwiGLU shared-expert MLP branch."""
        return self.w2(self.act_fn(self.w13(x)))


class V41MoE(nn.Module):
    """DeepSeek-V4.1 MoE with MXFP4 routed experts, shared expert, and R3
    capture."""

    def __init__(
        self,
        config: Any,
        layer_id: int,
        args: V41Args,
        dtype: torch.dtype,
        device: torch.device | str | None,
        hc_impl: HCPrePostImpl | None = None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.dim = args.dim
        self.gate = V41Gate(args, dtype, device, hc_impl)
        self.experts = FusedMoEV4FP4(
            args.dim,
            args.moe_inter_dim,
            args.n_routed_experts,
            args.n_activated_experts,
            swiglu_limit=args.swiglu_limit,
            enable_v41_mxfp4=True,
            device=device,
        )
        dist_cfg = get_dist_manager().current_config()
        attn_tp, _ = get_tp_world_rank('attn')
        impl = getattr(self.experts, 'impl', None)
        self._pad_dp_experts = (getattr(dist_cfg, 'dp', 1) > 1 and getattr(dist_cfg, 'ep', 1) > 1
                                and attn_tp == 1 and dist_cfg.moe_tp == 1
                                and getattr(impl, 'requires_dp_equal_rows', True))
        self._fuse_shared_ar = _can_fuse_shared_all_reduce(self.experts, attn_tp, dist_cfg)
        self._gate_ids_dtype = (
            torch.int32 if getattr(impl, 'prefers_int32_topk_ids', False)
            else torch.int64
        )
        self.shared_experts = V41SharedExpert(
            config,
            layer_id,
            args.dim,
            args.moe_inter_dim,
            swiglu_limit=args.swiglu_limit,
            all_reduce=not self._fuse_shared_ar,
            dtype=dtype,
            device=device,
        )

    def forward(
        self,
        x: torch.Tensor,
        image_mask: torch.Tensor | None = None,
        all_routed_experts: torch.Tensor | None = None,
        sp: _V41PrefillSP | None = None,
    ) -> torch.Tensor:
        """Run routed experts and shared expert and combine their outputs."""
        shape = x.shape
        x_flat = x.view(-1, self.dim)
        flat_image_mask = None if image_mask is None else image_mask.flatten()
        weights, indices = self.gate(
            x_flat,
            flat_image_mask,
            out_routed_experts=all_routed_experts,
            layer_id=self.layer_id,
            ids_dtype=self._gate_ids_dtype,
        )
        if sp is not None:
            x_flat = sp.gather(x_flat)
            weights, indices = sp.gather_routes(weights, indices)
            shared_out = self.shared_experts(x_flat)
            partial = self.experts(x_flat, weights, indices, shared_out=shared_out, all_reduce=False)
            return sp.reduce_scatter(partial).view(shape)
        if self._fuse_shared_ar:
            shared_out = self.shared_experts(x_flat)
            y = self.experts(x_flat, weights, indices, shared_out=shared_out)
        else:
            # Only EP dispatch needs the global bound. Dense and shared
            # projections keep their phase-local TP sizes and real rows.
            padding = 0
            if self._pad_dp_experts:
                from lmdeploy.pytorch.model_inputs import get_step_ctx_manager
                manager = get_step_ctx_manager()
                context = manager.current_context() if manager is not None else None
                dp = getattr(context, 'dp_meta', None)
                if getattr(dp, 'dp_post_cut_num_tokens', None) is not None:
                    padding = max(0, getattr(dp, 'replay_max_tokens', 0) - x_flat.size(0))
            if padding:
                pad = torch.nn.functional.pad
                padded = pad(x_flat, (0, 0, 0, padding))
                y = self.experts(padded, pad(weights, (0, 0, 0, padding)),
                                 pad(indices, (0, 0, 0, padding), value=-1))[:x_flat.size(0)]
            else:
                y = self.experts(x_flat, weights, indices)
            y = y + self.shared_experts(x_flat)
        return y.view(shape)


# One dispatcher preserves layer order. Host row gathers use a separate pool.
_ENGRAM_DISPATCH = ThreadPoolExecutor(max_workers=1, thread_name_prefix='engram-prefetch')


class _EngramPrefetch(NamedTuple):
    """Handle pairing an async Engram prefetch task with its CUDA completion
    event."""
    work: torch.Tensor | Future
    done: torch.cuda.Event
    is_kv: bool

    def consume(self, main):
        """Wait for the prefetched Engram result on the main stream and return
        it."""
        try:
            return self.work.result() if isinstance(self.work, Future) else self.work
        finally:
            main.wait_event(self.done)


def _enqueue_engram(engram, ids, side, done, dtype, project):
    """Launch an asynchronous local Engram lookup on a side CUDA stream."""
    try:
        return engram.prefetch_local(ids, side, out_dtype=dtype, include_wkv=project)
    finally:
        done.record(side)


def _enqueue_engram_dma(main, engram, ids, side, done, dtype, project):
    # CUDA device, current stream and inference mode are thread-local.
    """Launch an asynchronous host-DMA Engram lookup overlapping with
    compute."""
    with torch.cuda.device(ids.device), torch.cuda.stream(main), torch.inference_mode():
        return _enqueue_engram(engram, ids, side, done, dtype, project)


class V41Block(nn.Module):
    """DeepSeek-V4.1 transformer block with shifted mHC and optional Engram."""

    def __init__(
        self,
        config: Any,
        layer_id: int,
        args: V41Args,
        engram_layout: EngramLayout | None,
        engram_placement: str,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.norm_eps = args.norm_eps
        self.hc_mult = args.hc_mult
        self.hc_eps = args.hc_eps
        self.hc_sinkhorn_iters = args.hc_sinkhorn_iters
        self.enable_deterministic = get_build_model_context().enable_deterministic
        hc_prepost = HcPrePost(args.hc_mult, args.hc_sinkhorn_iters, args.hc_eps)
        self.attn = V41Attention(config, layer_id, args, dtype=dtype, device=device, hc_impl=hc_prepost.impl)
        self.ffn = V41MoE(config, layer_id, args, dtype=dtype, device=device, hc_impl=hc_prepost.impl)
        self.engram: V41Engram | None = None
        if engram_layout is not None and layer_id in engram_layout.layer_ids:
            self.engram = V41Engram(
                layer_id=layer_id,
                layer_hash_index=engram_layout.layer_ids.index(layer_id),
                layout=engram_layout,
                hidden_size=args.dim,
                hc_mult=args.hc_mult,
                norm_eps=args.norm_eps,
                quant_config=getattr(config, 'quantization_config', None),
                dtype=dtype,
                device=device,
                placement=engram_placement,
            )
            self.engram.enable_deterministic = self.enable_deterministic

        self.attn_norm = RMSNorm(args.dim, args.norm_eps, dtype=dtype, device=device)
        self.ffn_norm = RMSNorm(args.dim, args.norm_eps, dtype=dtype, device=device)

        self.hc_prepost = hc_prepost
        mix_hc = (2 + args.hc_mult) * args.hc_mult
        hc_dim = args.hc_mult * args.dim
        with _set_default_dtype(torch.float32):
            self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, device=device), requires_grad=False)
            self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, device=device), requires_grad=False)
            self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, device=device), requires_grad=False)
            self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, device=device), requires_grad=False)
            self.hc_attn_scale = nn.Parameter(torch.empty(3, device=device), requires_grad=False)
            self.hc_ffn_scale = nn.Parameter(torch.empty(3, device=device), requires_grad=False)
        self.register_buffer('_hc_attn_fn_hilo', None, persistent=False)
        self.register_buffer('_hc_ffn_fn_hilo', None, persistent=False)
        self._bind_hc_views()
        self._updated_since_load = False
        self._hc_hilo_needs_refresh = False

    def _bind_hc_views(self):
        # Register only the owners so Module.to() never materializes separate copies.
        """Bind high/low split views of hyper-connection projection weights."""
        for kind in ('attn', 'ffn'):
            buf = getattr(self, f'_hc_{kind}_fn_hilo')
            hi, lo = (None, None) if buf is None else buf.chunk(2)
            setattr(self, f'_hc_{kind}_fn_hi', hi)
            setattr(self, f'_hc_{kind}_fn_lo', lo)

    def _apply(self, fn, recurse=True):
        """Override Module._apply to flag hyper-connection weight views for
        refresh."""
        result = super()._apply(fn, recurse=recurse)
        if self.hc_attn_fn.is_cuda and self._hc_hilo_needs_refresh:
            self._refresh_hc_hilo()
        else:
            self._bind_hc_views()
        return result

    def update_weights(self) -> None:
        """Materialize both halves of each BF16x2 projection once per weight
        update."""
        self._updated_since_load = True
        self._refresh_hc_hilo()

    def _refresh_hc_hilo(self):
        """Refresh split high/low hyper-connection projection tensors on
        CUDA."""
        self._hc_hilo_needs_refresh = not self.hc_attn_fn.is_cuda
        impl = self.hc_prepost.impl
        if self.enable_deterministic or not self.hc_attn_fn.is_cuda or not impl.supports_shifted_mhc_prefill_fusion():
            self._hc_attn_fn_hilo = self._hc_ffn_fn_hilo = None
        else:
            with torch.inference_mode(False), torch.no_grad():
                attn_hilo = torch.cat(impl.split_hc_fn_bf16x2(self.hc_attn_fn.detach()))
                self._hc_attn_fn_hilo = _refresh_hc_buffer(self._hc_attn_fn_hilo, attn_hilo)
                ffn_hilo = torch.cat(impl.split_hc_fn_bf16x2(self.hc_ffn_fn.detach()))
                self._hc_ffn_fn_hilo = _refresh_hc_buffer(self._hc_ffn_fn_hilo, ffn_hilo)
        self._bind_hc_views()

    def use_prefill_fusion(self, x, meta):
        """Use BF16x2 boundary fusion above the small-M cutoff, including
        verify."""
        return (not self.enable_deterministic and x.is_cuda
                and x.dtype == torch.bfloat16 and self.hc_mult == 4 and x.size(-1) == 5120
                and self._hc_attn_fn_hi is not None and self._hc_ffn_fn_hi is not None
                and x.size(1) > self.hc_prepost.impl.shifted_mhc_max_tokens
                and self.hc_prepost.impl.supports_shifted_mhc_prefill_fusion())

    def compute_hc_mixes(
        self,
        x: torch.Tensor,
        fn: torch.Tensor,
        fn_hi: torch.Tensor | None,
        fn_lo: torch.Tensor | None,
        scale: torch.Tensor,
        base: torch.Tensor,
        inv_rms: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Use the BF16x2 projection above the small-M cutoff when splits are
        cached."""
        num_tokens = x.numel() // (x.size(-2) * x.size(-1))
        if (
            not self.enable_deterministic
            and self.hc_prepost.impl.supports_shifted_mhc_prefill_fusion()
            and fn_hi is not None
            and fn_lo is not None
            and num_tokens > self.hc_prepost.impl.shifted_mhc_max_tokens
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and fn_hi.device == x.device
        ):
            hilo = None
            if fn_hi is self._hc_attn_fn_hi and fn_lo is self._hc_attn_fn_lo:
                hilo = self._hc_attn_fn_hilo
            elif fn_hi is self._hc_ffn_fn_hi and fn_lo is self._hc_ffn_fn_lo:
                hilo = self._hc_ffn_fn_hilo
            return self.hc_prepost.impl.hc_mixes_prefill(
                x,
                fn_hi,
                fn_lo,
                scale,
                base,
                rms_norm_eps=self.norm_eps,
                hc_eps=self.hc_eps,
                hc_mult=self.hc_mult,
                sinkhorn_iters=self.hc_sinkhorn_iters,
                hc_fn_f32=fn,
                hc_fn_hilo=hilo,
                inv_rms=inv_rms,
            )
        return self.hc_prepost.hc_mixes(x, fn, scale, base, self.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        v41_meta: V41AttentionMetadata,
        slot: torch.Tensor,
        caches: V4Caches,
        shared_state: V41SharedStepState,
        pre_mix: torch.Tensor,
        rotary_pos_emb: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        compress_pos_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        image_mask: torch.Tensor | None = None,
        all_routed_experts: torch.Tensor | None = None,
        skip_kv_write: bool = False,
        pre_attn_in: torch.Tensor | None = None,
        write_window: bool = True,
        sp: _V41PrefillSP | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute one DeepSeek-V4.1 transformer block with mHC, attention, and
        FFN."""
        residual = x
        attn_pre, attn_post, attn_comb = self.compute_hc_mixes(
            x, self.hc_attn_fn, self._hc_attn_fn_hi, self._hc_attn_fn_lo, self.hc_attn_scale, self.hc_attn_base
        )
        attn_in = pre_attn_in if pre_attn_in is not None else self.attn_norm(
            self.hc_prepost.pre_reduce(x, pre_mix, x.dtype)
        )
        x = self.attn(
            attn_in,
            v41_meta,
            slot,
            caches,
            shared_state,
            rotary_pos_emb=rotary_pos_emb,
            compress_pos_emb=compress_pos_emb,
            skip_kv_write=skip_kv_write,
            write_window=write_window,
            sp=sp,
        )
        ffn_in = inv_ffn = None
        if self.use_prefill_fusion(x, v41_meta):
            x, ffn_in, inv_ffn = self.hc_prepost.impl.hc_post_expand_rms_norm(
                x, residual, attn_post, attn_comb, attn_pre, self.ffn_norm.weight, self.norm_eps, return_inv_rms=True)
        else:
            x = self.hc_prepost.post_expand(x, residual, attn_post, attn_comb)
        residual = x
        ffn_pre, ffn_post, ffn_comb = self.compute_hc_mixes(
            x, self.hc_ffn_fn, self._hc_ffn_fn_hi, self._hc_ffn_fn_lo, self.hc_ffn_scale, self.hc_ffn_base, inv_ffn
        )
        x = ffn_in if ffn_in is not None else self.ffn_norm(self.hc_prepost.pre_reduce(x, attn_pre, x.dtype))
        x = self.ffn(x, image_mask=image_mask, all_routed_experts=all_routed_experts, sp=sp)
        x = self.hc_prepost.post_expand(x, residual, ffn_post, ffn_comb)
        return x, ffn_pre


@dataclass(frozen=True)
class _V41VisionSpan:
    """One image (or mid-image chunk slice) overlapping the current packed
    prefill batch."""

    pixel_values: torch.Tensor
    n_h: int
    n_w: int
    token_types: torch.Tensor
    span_lo: int
    span_hi: int
    dst_lo: int
    dst_hi: int


class V41InputProcessor(BaseModelInputProcessor):
    """Validate DeepSeek-V4.1 image payloads and wrap each image into
    ``MultiModalData``."""

    def __init__(self, config: Any, dtype: torch.dtype | None = None):
        self.image_token_id = int(getattr(config, 'image_token_id', 129264))
        vcfg = getattr(config, 'vision_config', None)
        if isinstance(vcfg, Mapping):
            self.downsample_ratio = int(vcfg.get('downsample_ratio', 3))
        else:
            self.downsample_ratio = int(getattr(vcfg, 'downsample_ratio', 3))
        self.dtype = dtype

    @staticmethod
    def _normalize_offset(offset: Any, image_tokens: int) -> tuple[int, int]:
        """Normalize a multimodal image token offset specification into (start,
        end)."""
        if isinstance(offset, torch.Tensor):
            offset = offset.tolist()
        if isinstance(offset, (tuple, list)):
            if len(offset) != 2:
                raise ValueError(f'DeepSeek-V4.1 image offset must be a (start, end) pair, got {offset!r}.')
            start, end = int(offset[0]), int(offset[1])
        else:
            start = int(offset)
            end = start + image_tokens
        if start < 0 or end < start:
            raise ValueError(f'Invalid DeepSeek-V4.1 image token span: ({start}, {end}).')
        return start, end

    def preprocess_input(
        self,
        input_ids: list[int],
        input_multimodals: list[dict[str, Any]] | None = None,
        **kwargs,
    ) -> PreprocessInputResult:
        """Expand multimodal placeholders and attach vision span metadata to
        inputs."""
        del kwargs
        if not input_multimodals:
            return PreprocessInputResult(input_ids=input_ids, input_multimodals=input_multimodals)

        image_inputs: list[MultiModalData] = []
        ids_tensor = torch.as_tensor(input_ids, dtype=torch.long)
        previous_end = 0
        for idx, input_mm in enumerate(input_multimodals):
            modality = input_mm.get('modality', Modality.IMAGE)
            if modality not in (Modality.IMAGE, Modality.IMAGE.value):
                raise NotImplementedError(
                    f'DeepSeek-V4.1 supports static images only, got modality {modality!r} at index {idx}.'
                )
            try:
                pixel_values = input_mm['pixel_values']
                grid_raw = input_mm['image_grid_thw']
                image_token_id = int(input_mm['image_token_id'])
                offset = input_mm['offset']
            except KeyError as exc:
                raise ValueError(
                    f'Missing DeepSeek-V4.1 image field {exc.args[0]!r} at index {idx}.'
                ) from exc

            if image_token_id != self.image_token_id:
                raise ValueError(
                    f'DeepSeek-V4.1 image token id {image_token_id} does not match '
                    f'config image_token_id={self.image_token_id}.'
                )
            if not isinstance(pixel_values, torch.Tensor) or pixel_values.ndim != 4 or pixel_values.shape[1] != 3:
                raise ValueError(
                    f'DeepSeek-V4.1 pixel_values must have shape [patches, 3, P, P], '
                    f'got {getattr(pixel_values, "shape", None)}.'
                )
            grid_thw = torch.as_tensor(grid_raw, dtype=torch.int64)
            if grid_thw.numel() != 3:
                raise ValueError(
                    f'Each DeepSeek-V4.1 image requires one [t, h, w] grid, got {tuple(grid_thw.shape)}.'
                )
            grid_thw = grid_thw.reshape(1, 3)
            t, n_h, n_w = (int(v) for v in grid_thw[0].tolist())
            if t != 1 or n_h <= 0 or n_w <= 0:
                raise ValueError(f'Invalid DeepSeek-V4.1 image grid {(t, n_h, n_w)}.')
            if pixel_values.shape[0] != n_h * n_w:
                raise ValueError(
                    f'DeepSeek-V4.1 pixel patch count mismatch: grid {(n_h, n_w)} expects {n_h * n_w}, '
                    f'got {pixel_values.shape[0]}.'
                )

            raw_types = input_mm.get('token_types')
            if raw_types is None:
                n_llm_h, n_llm_w = llm_grid(n_h, n_w, 1, self.downsample_ratio)
                token_types = image_token_types(n_llm_h, n_llm_w).to(dtype=torch.int64)
            else:
                token_types = torch.as_tensor(raw_types, dtype=torch.int64).reshape(-1)

            raw_count = input_mm.get('image_tokens', token_types.numel())
            image_tokens = int(raw_count.item() if isinstance(raw_count, torch.Tensor) else raw_count)
            if token_types.numel() != image_tokens:
                raise ValueError(
                    f'DeepSeek-V4.1 token_types length {token_types.numel()} != image_tokens={image_tokens}.'
                )
            start, end = self._normalize_offset(offset, image_tokens)
            if start < previous_end:
                raise ValueError(
                    f'DeepSeek-V4.1 image spans must be non-overlapping and ordered; '
                    f'image {idx} starts at {start} before {previous_end}.'
                )
            if end - start != image_tokens:
                raise ValueError(
                    f'DeepSeek-V4.1 image span length {end - start} != image_tokens={image_tokens}.'
                )
            if end > ids_tensor.numel():
                raise ValueError(
                    f'DeepSeek-V4.1 image span ({start}, {end}) exceeds {ids_tensor.numel()} input tokens.'
                )
            if not torch.all(ids_tensor[start:end] == image_token_id):
                raise ValueError(
                    f'DeepSeek-V4.1 image span ({start}, {end}) must contain only image token id {image_token_id}.'
                )
            previous_end = end

            if self.dtype is not None and pixel_values.is_floating_point():
                pixel_values = pixel_values.to(dtype=self.dtype)
            image_inputs.append(
                MultiModalData(
                    data=pixel_values,
                    start=start,
                    end=end,
                    content_hash=input_mm.get('content_hash'),
                    meta={
                        'image_grid_thw': grid_thw,
                        'token_types': token_types,
                        'image_token_id': image_token_id,
                    },
                )
            )
        return PreprocessInputResult(input_ids=input_ids, input_multimodals={'image': image_inputs})


def _plain_head_dtype(head: nn.Module) -> torch.dtype | None:
    """Only an ordinary floating-point head accepts a weight-dtype activation
    cast."""
    dtype = getattr(getattr(head, 'weight', None), 'dtype', None)
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    scales = ('weight_scale_inv', 'weight_scale', 'scale', 'input_scale')
    if any(getattr(head, attr, None) is not None for attr in scales):
        return None
    return dtype


class V41CheckpointMixin:
    """Common projection, expert and grouped-output loading for target and
    draft."""

    _checkpoint_label = 'DeepSeek-V4.1'

    def graph_capture_signature(self) -> tuple | None:
        """Describe unregistered graph inputs shared by the target and DSpark
        loaders."""
        # Shared draft aliases bypass Module registration. Their weights and buffers
        # are already covered by the target, but sync can change the bindings.
        aliases = tuple(id(getattr(self, key, None)) for key in ('_shared_embed', '_shared_head'))
        tensors = []
        for path, module in self.named_modules():
            impl = getattr(module, 'impl', None)
            runner = getattr(impl, 'runner', None)
            prefill = getattr(runner, 'prefill_runner', None)
            store = getattr(module, 'store', None)
            gather = getattr(module, '_logits_gather_workspace', None)
            # Includes HC views, grouped wo_a packs, block-32 dequant/GEMV caches,
            # MoE residuals/locks, symmetric workspaces and Engram CPU/UVA aliases.
            owners = (module, impl, getattr(impl, '_humming', None), store,
                      getattr(store, '_peer_handle', None), runner,
                      getattr(runner, 'workspace', None),
                      getattr(prefill, 'workspace', None), getattr(gather, '_state', None),
                      getattr(module, '_mxfp8_impl', None), getattr(module, 'router_impl', None))
            for index, owner in enumerate(owners):
                for name, value in getattr(owner, '__dict__', {}).items():
                    if isinstance(value, torch.Tensor):
                        if value.is_meta:
                            return None
                        tensors.append((path, index, name, value.data_ptr(), value.shape,
                                        value.stride(), value.dtype, value.device))
        return aliases, tuple(tensors)

    def _clear_online_fp8_pairs(self):
        """Reset per-transaction duplicate and FP8 weight/scale pairing
        trackers."""
        self._online_projection_keys = set()
        self._online_fp8_weight_keys: set[str] = set()
        self._online_fp8_scale_keys: set[str] = set()

    def _mark_online_write(self):
        """Record that at least one live parameter or table write has
        occurred."""
        if self._in_online_weight_update:
            self._wrote_weights_in_update = True
            self._weights_materialized = False
            self._online_write_generation = getattr(self, '_online_write_generation', 0) + 1

    def _claim_field(self, key, kind='projection'):
        """Reject duplicate logical fields within a single online weight
        update."""
        if not self._in_online_weight_update:
            return
        keys = getattr(self, '_online_projection_keys', None)
        if keys is None:
            keys = set()
            self._online_projection_keys = keys
        if key in keys:
            raise ValueError(f'Duplicate {self._checkpoint_label} {kind} field in weight update: {key}')
        keys.add(key)

    def validate_weight_update(self):
        """Check logical checkpoint pairs before updating derived buffers."""
        if self._load_buffers:
            raise RuntimeError(f'Unpaired wo_a weight/scale buffers remaining: {sorted(self._load_buffers)}.')
        fp8_weights = getattr(self, '_online_fp8_weight_keys', set())
        fp8_scales = getattr(self, '_online_fp8_scale_keys', set())
        if self._in_online_weight_update and fp8_weights != fp8_scales:
            missing_scales = sorted(fp8_weights - fp8_scales)
            missing_weights = sorted(fp8_scales - fp8_weights)
            raise RuntimeError(f'Unpaired {self._checkpoint_label} FP8 projections: missing scales {missing_scales}, '
                               f'missing weights {missing_weights}.')

    def _validate_destination(self, name, param, weight, shard_id):
        """Resolve the global checkpoint shape, including TP and vocabulary
        padding."""
        loader = getattr(param, 'weight_loader', None)
        module = getattr(loader, '__self__', None)
        if hasattr(module, 'out_names_map') and shard_id not in module.out_names_map:
            raise ValueError(f'Expected a logical projection shard for {name}')
        if hasattr(module, 'validate_checkpoint_shape'):
            module.validate_checkpoint_shape(param, weight, shard_id)
            return
        shape = tuple(param.shape)
        if shard_id is not None:
            index = module.out_names_map[shard_id]
            shape = (module.split_section[index], *shape[1:])
            world, rank = module.get_tp_world_rank()
            if weight.shape == shape and weight.chunk(world, 0)[rank].size(0) != module.all_out_features[index]:
                raise ValueError(f'Invalid local shard shape for {name}')
        elif hasattr(module, 'vocab_size_padded'):
            shape = (module.vocab_size, *shape[1:])
        elif hasattr(module, 'checkpoint_shape'):
            shape = module.checkpoint_shape[:param.ndim]
        elif name.endswith('.attn.attn_sink'):
            shape = (self.args.n_heads,)
        if weight.shape != shape:
            raise ValueError(f'Shape mismatch for {name}: expected {shape}, got {tuple(weight.shape)}')

    def _load_checkpoint_tensor(self, raw_name, mapped, weight, params, *, context_stage=None):
        """Validate all destinations of one logical field before the first
        write."""
        if mapped.endswith('.weight_scale_inv') or '\n' in mapped or '\r' in mapped:
            raise ValueError(f'Unexpected {self._checkpoint_label} checkpoint weight: {raw_name}')
        if '.attn.wo_a.' in mapped:
            self._load_wo_a(mapped, weight, params, raw_name=raw_name)
            return
        expert = _map_v41_expert_param_name(mapped)
        if expert is not None:
            param_name, eid, shard = expert
            if param_name not in params:
                raise ValueError(f'Unexpected expert weight: {raw_name}')
            lid = int(mapped.split('.')[1])
            experts = self.layers[lid].ffn.experts
            scale = param_name.endswith('.scale')
            experts.validate_checkpoint_shard(weight, eid, shard, is_scale=scale)
            self._claim_field((lid, eid, shard, scale), 'routed expert')
            if experts.owns_expert(eid):
                self._mark_online_write()
                if self._in_online_weight_update and hasattr(self, '_online_update_touched_moe_layers'):
                    self._online_update_touched_moe_layers.add(lid)
                load_weight(params[param_name], weight, expert_id=eid, shard_id=shard)
            return
        if '.ffn.experts.' in mapped:
            raise ValueError(f'Unexpected expert weight: {raw_name}')

        is_scale = mapped.endswith('.scale')
        dest = mapped[:-6] + '.weight_scale_inv' if is_scale else mapped
        shard = None
        mappings = _STACKED_SHARED_EXPERT_MAPPING if '.ffn.shared_experts.' in dest else _STACKED_ATTN_MAPPING
        for merged, field, index in mappings:
            if field in dest:
                dest, shard = dest.replace(field, merged), index
                break
        if dest not in params:
            raise ValueError(f'Unexpected {self._checkpoint_label} projection parameter {dest!r} for {raw_name}')
        param = params[dest]
        targets = [(param, shard)]
        if context_stage is not None:
            ctx_name = 'context_wkv_proj.' + dest.rsplit('.', 1)[1]
            ctx_param = params.get(ctx_name)
            if ctx_param is None or ctx_param.dtype != param.dtype:
                raise ValueError(f'Mismatched DSpark context_wkv_proj dtype for {raw_name}')
            targets.append((ctx_param, context_stage))

        if self._in_online_weight_update:
            for target, index in targets:
                self._validate_destination(raw_name, target, weight, index)
            prefix = raw_name.rsplit('.', 1)[0]
            fp8 = (torch.float8_e4m3fn, torch.float8_e5m2)
            if is_scale:
                e8m0_dtype = getattr(torch, 'float8_e8m0fnu', None)
                allowed_scale_dtypes = {param.dtype}
                if e8m0_dtype is not None:
                    allowed_scale_dtypes.add(e8m0_dtype)
                if any(
                    getattr(getattr(getattr(t, 'weight_loader', None), '__self__', None), 'scale_fmt', None) == 'ue8m0'
                    for t, _ in targets
                ):
                    allowed_scale_dtypes.add(torch.uint8)
                if weight.dtype not in allowed_scale_dtypes:
                    raise ValueError(f'Unsupported scale dtype {weight.dtype} for {raw_name}')
                if params[dest[:-len('weight_scale_inv')] + 'weight'].dtype not in fp8:
                    raise ValueError(f'Unexpected scale for {raw_name}')
                self._online_fp8_scale_keys.add(prefix)
            elif param.dtype in fp8 and weight.dtype == param.dtype:
                self._online_fp8_weight_keys.add(prefix)
            elif weight.dtype != param.dtype and not (
                    weight.dtype in _DENSE_FLOAT_DTYPES and param.dtype in (*fp8, *_DENSE_FLOAT_DTYPES)):
                raise ValueError(f'Unsupported {self._checkpoint_label} projection weight dtype {weight.dtype} '
                                 f'for {raw_name} (expected {param.dtype})')
            self._claim_field(raw_name)
            self._mark_online_write()
        for target, index in targets:
            if index is None:
                load_weight(target, weight)
            else:
                load_weight(target, weight, shard_id=index)
        self._maybe_mark_auto_quantized_scale(raw_name, weight, param)

    def _record_checkpoint_field(self, raw_name: str, mapped: str):
        """Only publish paired wo_a fields after writing the grouped
        parameter."""
        if '.attn.wo_a.' in mapped and self._is_quantized():
            if mapped in self._load_buffers:
                return
            prefix = raw_name.rsplit('.', 1)[0]
            self._loaded_checkpoint_keys.update((prefix + '.weight', prefix + '.scale'))
        else:
            self._loaded_checkpoint_keys.add(raw_name)
        self._auto_quantized_scale_keys.discard(raw_name)

    def _maybe_mark_auto_quantized_scale(self, name: str, weight: torch.Tensor, param: nn.Parameter) -> None:
        """Track synthesized ``.scale`` keys for BF16 auto-quant and invalidate
        them if overwritten by raw FP8."""
        if not self._is_quantized() or not name.endswith('.weight') or weight.device.type == 'meta':
            return
        if param.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            return
        scale_name = name[:-7] + '.scale'
        if weight.dtype in _DENSE_FLOAT_DTYPES:
            self._loaded_checkpoint_keys.add(scale_name)
            self._auto_quantized_scale_keys.add(scale_name)
        elif weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and scale_name in self._auto_quantized_scale_keys:
            self._auto_quantized_scale_keys.discard(scale_name)
            self._loaded_checkpoint_keys.discard(scale_name)

    def _load_wo_a(self, name: str, weight: torch.Tensor, params_dict: dict[str, nn.Parameter],
                   *, raw_name=None) -> None:
        """Load and shard grouped wo_a attention output projection weights."""
        raw_name = raw_name or name
        o_groups = self.args.o_groups
        self._claim_field(raw_name, 'wo_a')
        if self._in_online_weight_update:
            prefix, field = name.rsplit('.', 1)
            param = params_dict.get(prefix + '.weight')
            if param is None or field not in ('weight', 'scale'):
                raise ValueError(f'Unexpected wo_a parameter: {raw_name}')
            expected = (o_groups * param.size(2), param.size(1))
            attn = self.layers[int(name.split('.')[1])].attn
            if field == 'scale':
                if not self._is_quantized() or weight.dtype not in (torch.float32, torch.float8_e8m0fnu, torch.uint8):
                    raise ValueError(f'Unsupported wo_a scale dtype {weight.dtype} for {raw_name}')
                block = attn.wq_a_wkv.block_size
                expected = tuple(n // block for n in expected)
            elif weight.dtype not in _DENSE_FLOAT_DTYPES:
                native = getattr(attn.wq_a_wkv, 'fp8_dtype', torch.float8_e4m3fn)
                if not self._is_quantized() or weight.dtype != native:
                    raise ValueError(f'Unsupported wo_a weight dtype {weight.dtype} for {raw_name}')
            if weight.shape != expected:
                raise ValueError(f'Shape mismatch for {raw_name}: expected {expected}, got {tuple(weight.shape)}')

        direct_dense = (
            not self._is_quantized()
            or (
                name.endswith('.weight')
                and weight.dtype in _DENSE_FLOAT_DTYPES
                and weight.device.type != 'meta'
                and weight.ndim == 2
            )
        )
        if direct_dense:
            if not name.endswith('.weight') or name not in params_dict:
                raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')
            param = params_dict[name]
            expected_shape = (o_groups * param.size(2), param.size(1))
            if weight.device.type != 'meta' and tuple(weight.shape) != expected_shape:
                raise ValueError(
                    f'Invalid dense wo_a weight shape for {name}: '
                    f'expected {expected_shape}, got {tuple(weight.shape)}.'
                )
            if self._is_quantized():
                scale_name = name[:-7] + '.scale'
                if scale_name in self._load_buffers:
                    raise ValueError(
                        f'Conflicting dense wo_a weight {name} received after pending scale {scale_name}.'
                    )
                synthetic_scale = raw_name[:-7] + '.scale'
                self._loaded_checkpoint_keys.add(synthetic_scale)
                self._auto_quantized_scale_keys.add(synthetic_scale)
            grouped = weight.view(o_groups, param.size(2), param.size(1)).transpose(-1, -2)
            self._mark_online_write()
            load_weight(param, grouped)
            layer_match = _LAYER_PREFIX_RE.match(name)
            if layer_match is not None:
                wo_a_mod = self.layers[int(layer_match.group(1))].attn.wo_a
                if isinstance(wo_a_mod, V41GroupedWoA) and param is wo_a_mod.weight:
                    wo_a_mod.clear_canonical_fp8()
            return

        if name.endswith('.weight'):
            if weight.device.type != 'meta' and weight.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
                raise ValueError(f'Unsupported quantized wo_a weight dtype {weight.dtype} for {name}.')
            weight_name = name
            scale_name = name[:-7] + '.scale'
        elif name.endswith('.scale'):
            scale_name = name
            weight_name = name[:-6] + '.weight'
        else:
            raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')

        if weight_name not in params_dict:
            raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')

        partner_name = scale_name if name == weight_name else weight_name
        if partner_name not in self._load_buffers:
            # Clone so a cross-bucket slice never pins an entire FlattenedTensorBucket.
            self._load_buffers[name] = weight.clone()
            return
        partner = self._load_buffers.pop(partner_name)
        w_tensor, s_tensor = (weight, partner) if name == weight_name else (partner, weight)
        world_size, rank = get_tp_world_rank('attn')
        dequantized = _dequantize_wo_a_shard(w_tensor, s_tensor, world_size=world_size, rank=rank)
        local_groups = o_groups // world_size
        grouped = dequantized.view(local_groups, -1, dequantized.size(-1)).transpose(-1, -2)
        if grouped.shape != params_dict[weight_name].shape:
            raise ValueError(f'Invalid wo_a output shape for {name}: {tuple(grouped.shape)}')
        self._mark_online_write()
        if world_size == 1:
            load_weight(params_dict[weight_name], grouped)
        else:
            params_dict[weight_name].data.copy_(grouped)
        self._auto_quantized_scale_keys.discard(raw_name.rsplit('.', 1)[0] + '.scale')
        layer_match = _LAYER_PREFIX_RE.match(weight_name)
        if layer_match is not None and w_tensor.device.type != 'meta':
            wo_a_mod = self.layers[int(layer_match.group(1))].attn.wo_a
            if (
                isinstance(wo_a_mod, V41GroupedWoA)
                and params_dict[weight_name] is wo_a_mod.weight
                and local_groups == wo_a_mod.batch
            ):
                if w_tensor.dtype == torch.float8_e4m3fn:
                    block_m = w_tensor.size(0) // s_tensor.size(0)
                    block_n = w_tensor.size(1) // s_tensor.size(1)
                    if world_size > 1:
                        w_shard = w_tensor.chunk(world_size, dim=0)[rank].contiguous()
                        s_shard = s_tensor.chunk(world_size, dim=0)[rank].contiguous()
                    else:
                        w_shard = w_tensor
                        s_shard = s_tensor
                    wo_a_mod.set_canonical_fp8(w_shard, s_shard, block_size=(block_m, block_n))
                else:
                    wo_a_mod.clear_canonical_fp8()


class DeepseekV41ForCausalLM(V41CheckpointMixin, nn.Module, DeployModelMixinV1, CudaGraphMixin):
    """DeepSeek-V4.1-Flash causal language model."""

    supports_deferred_step_meta = True
    prefer_pageable_cpu_offload: bool = True

    def __init__(
        self,
        config: Any,
        ctx_mgr: StepContextManager,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.config = config
        self.ctx_mgr = ctx_mgr
        self.dtype = dtype or torch.bfloat16
        if isinstance(device, str):
            device = torch.device(device)
        self.device = device
        self.args = V41Args.from_config(config)
        args = self.args

        build_ctx = get_build_model_context()
        self.language_model_only = bool(build_ctx.language_model_only)
        self.image_token_id = int(getattr(config, 'image_token_id', 129264))
        self.routed_experts_shape = (args.n_layers, args.n_activated_experts)
        self.enable_return_routed_experts = build_ctx.enable_return_routed_experts
        self.enable_deterministic = build_ctx.enable_deterministic
        aux_layers = tuple(int(lid) for lid in build_ctx.spec_model_ctx.target_aux_hidden_state_layers)
        if any(lid < 0 or lid >= args.n_layers for lid in aux_layers):
            raise ValueError(
                f'target_aux_hidden_state_layers={aux_layers} out of range for n_layers={args.n_layers}.'
            )
        self.target_aux_hidden_state_layers: tuple[int, ...] = aux_layers
        self._has_target_aux_hidden_states: bool = bool(aux_layers)
        self._decoder_replay_cut: int | None = max(args.kv_source_layer_ids) if args.kv_source_layer_ids else None

        raw_vcfg = getattr(config, 'vision_config', None)
        self.vision_args: V41VisionArgs | None = None
        if not self.language_model_only and raw_vcfg is not None:
            vargs = V41VisionArgs.from_config(config, text_hidden_size=args.dim)
            if vargs.vision_enabled:
                self.vision_args = vargs
        self.has_vision: bool = self.vision_args is not None

        text_cfg = getattr(config, 'text_config', config)
        engram_layout = EngramLayout.from_config(text_cfg)
        if engram_layout is not None and not any(lid < args.n_layers for lid in engram_layout.layer_ids):
            engram_layout = None
        self.engram_layout = engram_layout
        self.engram_placement = _resolve_engram_placement(device=self.device)
        self._engram_embed_names: frozenset[str] = frozenset(
            name
            for lid in (self.engram_layout.layer_ids if self.engram_layout is not None else ())
            if lid < args.n_layers
            for name in V41Engram.embed_tensor_names(lid)
        )
        # The tokenizer may become available only after a meta model is materialized.
        # Resolve its operations now so even a lazy hasher needs no backend lookup.
        backend = get_backend()
        self._engram_ops = backend.build_op(V41EngramOpsBuildSpec()) if self.engram_layout is not None else None
        self.engram_hasher: EngramHasher | None = None
        if self.engram_layout is not None and (self.device is None or self.device.type != 'meta'):
            model_path = self._resolve_model_path()
            if _has_tokenizer_json(model_path):
                self._init_engram_hasher(model_path)

        # Plain RoPE for cr == 0 (no YaRN scaling).
        self.rotary_emb_plain = build_rotary_embedding(
            dim=args.rope_head_dim,
            max_position_embeddings=args.max_position_embeddings,
            base=args.rope_theta,
            emb_type=RopeType.Default,
            device=self.device,
        )
        # Compressed RoPE for cr > 0 (YaRN with attention_factor=1.0, no mscale).
        if args.original_seq_len > 0:
            yarn_params = YarnParameters(
                beta_fast=args.beta_fast,
                beta_slow=args.beta_slow,
                attention_factor=1.0,
                truncate=True,
            )
            self.rotary_emb_compress = build_rotary_embedding(
                dim=args.rope_head_dim,
                max_position_embeddings=args.original_seq_len,
                base=args.compress_rope_theta,
                scaling_factor=args.rope_factor,
                emb_type=RopeType.Yarn,
                yarn_params=yarn_params,
                device=self.device,
            )
        else:
            self.rotary_emb_compress = build_rotary_embedding(
                dim=args.rope_head_dim,
                max_position_embeddings=args.max_position_embeddings,
                base=args.compress_rope_theta,
                emb_type=RopeType.Default,
                device=self.device,
            )

        tie_word_embeddings = bool(getattr(self.config, 'tie_word_embeddings', False))
        cfg_fp32_lm_head = getattr(
            config, 'fp32_lm_head', getattr(getattr(config, 'text_config', config), 'fp32_lm_head', False)
        )
        use_fp32_lm_head = bool(getattr(build_ctx, 'fp32_lm_head', False) or cfg_fp32_lm_head)
        head_dtype = torch.float32 if use_fp32_lm_head else self.dtype
        # Quantization applies to the backbone. The checkpoint head is dense,
        # and its partition must match both tied embeddings and Markov logits.
        tp, _ = get_tp_world_rank('attn')
        can_partition = (not build_ctx.has_adapters and head_dtype in _DENSE_FLOAT_DTYPES
                         and pad_vocab_size(args.vocab_size, DEFAULT_VOCAB_PADDING_SIZE) % tp == 0)
        self.embed = ParallelEmbedding(args.vocab_size, args.dim, None, device=self.device, dtype=self.dtype,
                                       is_tp=tie_word_embeddings and can_partition,
                                       force_dtype=head_dtype if tie_word_embeddings else None)
        self.layers = nn.ModuleList([
            V41Block(
                config,
                layer_idx,
                args,
                engram_layout=self.engram_layout,
                engram_placement=self.engram_placement,
                dtype=self.dtype,
                device=self.device,
            )
            for layer_idx in range(args.n_layers)
        ])
        self.norm = RMSNorm(args.dim, args.norm_eps, dtype=self.dtype, device=self.device)
        if tp > 1 and can_partition:
            self.head = ParallelLMHead(args.vocab_size, args.dim, bias=False, dtype=head_dtype,
                                       device=self.device, is_tp=True, layer_type='attn')
        else:
            self.head = self.build_lm_head(args.dim, args.vocab_size, bias=False, dtype=head_dtype, device=self.device)
        if self.has_vision:
            assert self.vision_args is not None
            self.vision: V41VisionModel | None = V41VisionModel(
                self.vision_args, dtype=self.dtype, device=self.device
            )
            self.aligner: V41Aligner | None = V41Aligner(
                self.vision_args, text_hidden_size=args.dim, dtype=self.dtype, device=self.device
            )
            self.image_start: nn.Parameter | None = nn.Parameter(
                torch.empty(args.dim, dtype=self.dtype, device=self.device), requires_grad=False
            )
            self.image_end: nn.Parameter | None = nn.Parameter(
                torch.empty(args.dim, dtype=self.dtype, device=self.device), requires_grad=False
            )
            self.image_newline: nn.Parameter | None = nn.Parameter(
                torch.empty(args.dim, dtype=self.dtype, device=self.device), requires_grad=False
            )
        else:
            self.vision = None
            self.aligner = None
            self.image_start = None
            self.image_end = None
            self.image_newline = None
        self.input_processor = V41InputProcessor(config, dtype=self.dtype)

        self._attn_metadata_cls = backend.get_v41_attention_metadata_cls()
        self._attn_impl = backend.build_op(
            V41AttentionBuildSpec(args.head_dim, args.head_dim**-0.5, args.window_size, 0, self.enable_deterministic))
        self._dspark_ops = backend.build_op(DSparkOpsBuildSpec())
        self._hc_impl = self.layers[0].hc_prepost.impl if self.layers else backend.build_op(
            HCPrePostBuildSpec(args.hc_mult, args.hc_sinkhorn_iters, args.hc_eps),
            enable_deterministic=self.enable_deterministic)
        self._indexer_impl = next((layer.attn.indexer.runner for layer in self.layers
                                   if layer.attn.indexer is not None), None)
        self._compressor_impl = next((layer.attn.compressor.impl for layer in self.layers
                                      if layer.attn.compress_ratio == 2 and layer.attn.compressor is not None), None)
        self._has_r2_layers = any(r == 2 for r in args.compress_ratios)
        self._load_buffers: dict[str, torch.Tensor] = {}
        self._loaded_checkpoint_keys: set[str] = set()
        self._auto_quantized_scale_keys: set[str] = set()
        self._loaded_external_keys: set[str] = set()
        self._online_engram_touched_layers: set[int] = set()
        self._online_engram_invalidated_layers: set[int] = set()
        self._online_engram_keys: set[str] = set()
        self._has_completed_initial_load: bool = False
        self._weights_materialized: bool = False
        self._initial_load_completed_this_update: bool = False
        self._wrote_weights_in_update = False
        self._online_write_generation = 0
        self._pre_update_materialized = False
        self._clear_online_fp8_pairs()
        self._requires_full_reload = False
        self._in_online_weight_update: bool = False
        self._online_update_touched_moe_layers: set[int] = set()
        self._last_update_touched_moe_layers: set[int] = set()
        self._online_update_touched_engram_layers: set[int] = set()
        self._last_update_touched_engram_layers: set[int] = set()
        self._uncommitted_online_update: bool = False
        self._online_update_aborted = False
        self._online_update_tx_id = 0
        self._committed_online_tx_id = 0
        self._decoder_swa_valid_floor: torch.Tensor | None = None
        self._has_any_skipped_decoder_swa = False
        self._external_weights_ctx: dict[str, Any] | None = None
        self._cache_config: Any = None
        self._session_len: int | None = None
        self._replay_tail_graphs: dict[tuple[Any, ...], _V41ReplayTailGraphEntry] = {}
        self._replay_tail_graph_seen: set[tuple[Any, ...]] = set()
        self._replay_tail_graph_blacklist: set[tuple[Any, ...]] = set()
        # Tiny/alternate architectures still rely on eager warmup for their own kernels.
        self._replay_tail_graph_warmup = 0 if args.dim == 5120 and args.index_topk == 512 else 1
        self._replay_tail_warmed = False
        self._prepare_replay_graphs = False
        self._replay_tail_graph_pool: Any = None
        self._replay_tail_cache_ptrs: tuple[int, ...] | None = None
        self._pending_spec_tx: Any = None
        self._pending_spec_verify_input_ids: torch.Tensor | None = None
        self._graph_spec_txs: dict[int, tuple[Any, torch.Tensor | None]] = {}
        self._any_rank_return_routed_experts: bool = bool(self.enable_return_routed_experts)
        self.register_buffer('_l0_hc_attn_fn_sum', None, persistent=False)
        self.register_buffer('_l0_hc_attn_fn_sum_hilo', None, persistent=False)
        self._shifted_mhc_warmed = False
        self._engram_stream: torch.cuda.Stream | None = None
        self._engram_stream_device: torch.device | None = None
        self._engram_fork_ev: torch.cuda.Event | None = None
        self._engram_done_events: dict[int, torch.cuda.Event] = {}
        self._synced_sp_min_tokens: int | None = None
        self._synced_wqa_sp_min_tokens: int | None = None
        self._synced_indexer_tp_shard_enabled: bool | None = None
        self._synced_replay_cg_enabled: bool | None = None
        self._synced_tail_has_lora = False
        self._synced_live_capture: bool | None = None
        self._synced_placeholder_enabled: bool | None = None
        self._synced_replay_min_dropped: int | None = None
        self._retired_replay_pools = []
        self._online_capabilities_synced = False
        if torch_dist.is_initialized():
            self._sync_distributed_capabilities()

    @property
    def enable_deterministic(self) -> bool:
        """Get or set deterministic execution across all V4.1 submodules."""
        return self._enable_deterministic

    @enable_deterministic.setter
    def enable_deterministic(self, value: bool) -> None:
        """Get or set deterministic execution across all V4.1 submodules."""
        flag = bool(value)
        self._enable_deterministic = flag
        if getattr(self, 'engram_hasher', None) is not None:
            self.engram_hasher.enable_deterministic = flag
        layers = self._modules.get('layers')
        if layers is None:
            return
        for layer in layers:
            layer.enable_deterministic = flag
            layer.attn.enable_deterministic = flag
            layer.attn.attn_runner.deterministic = flag
            layer.hc_prepost.impl.enable_deterministic = flag
            layer.attn.wo_a._mxfp8_impl.enable_deterministic = flag
            if layer.engram is not None:
                layer.engram.enable_deterministic = flag
            layer.attn.wo_a.enable_deterministic = flag
            layer.ffn.gate.enable_deterministic = flag
            layer.ffn.shared_experts.enable_deterministic = flag
            if layer.attn.compressor is not None:
                layer.attn.compressor.enable_deterministic = flag
            if layer.attn.indexer is not None:
                layer.attn.indexer.runner.deterministic = flag

    def set_external_weights_context(self, ctx: dict[str, Any] | None) -> None:
        """Store external checkpoint source metadata (used for ``empty_init`` /
        level-2 Engram loads)."""
        self._external_weights_ctx = dict(ctx) if ctx is not None else None
        if ctx and ctx.get('model_path') and not getattr(self.config, '_model_path', None):
            self.config._model_path = ctx['model_path']

    def set_global_return_routed_experts(self, enabled: bool) -> None:
        """Record whether ANY TP/EP rank collects routed experts (keeps replay
        collective-consistent)."""
        self._any_rank_return_routed_experts = bool(enabled) or bool(self.enable_return_routed_experts)

    def set_cache_config(self, cache_config: Any) -> None:
        """Store active cache configuration so warmup variants see
        ``num_gpu_blocks`` before ``StepContext``."""
        self._cache_config = cache_config

    def set_session_len(self, session_len: int | None) -> None:
        """Store active session length cap for decode CUDA graph bucket
        generation."""
        self._session_len = int(session_len) if session_len is not None and int(session_len) > 0 else None

    def _clear_replay_tail_graphs(self, *, retire=False, synchronized=False) -> None:
        """Clear or retire cached replay-tail CUDA graphs."""
        if retire:
            # No device barrier in serving. Keep in-flight static inputs alive until the next lifecycle fence.
            if self._replay_tail_graphs:
                self._retired_replay_pools.append((self._replay_tail_graph_pool, self._replay_tail_graphs))
                self._replay_tail_graphs = {}
        else:
            if (not synchronized and (self._replay_tail_graphs or self._retired_replay_pools)
                    and torch.cuda.is_available()):
                torch.cuda.synchronize()
            self._retired_replay_pools.clear()
        if getattr(self, '_replay_tail_warmed', False):
            self._prepare_replay_graphs = True
        self._replay_tail_warmed = False
        self._replay_tail_graphs.clear()
        self._replay_tail_graph_seen.clear()
        self._replay_tail_graph_blacklist.clear()
        self._replay_tail_graph_pool = None
        self._replay_tail_cache_ptrs = None

    def clear_spec_cudagraph_state(self) -> None:
        """Release captured speculative rollback snapshots paired with decode
        CUDA graphs."""
        self._pending_spec_tx = None
        self._pending_spec_verify_input_ids = None
        self._expect_spec_tx = False
        graph_txs = getattr(self, '_graph_spec_txs', None)
        if graph_txs is not None:
            graph_txs.clear()

    def _iter_unique_moe_workspace_owners(self):
        """Yield deduplicated MegaMoE runners/impls owning shared symmetric
        workspaces."""
        seen: set[int] = set()
        for layer in self.layers:
            impl = getattr(layer.ffn.experts, 'impl', None)
            if impl is None:
                continue
            owner = getattr(impl, 'runner', None)
            target = owner if owner is not None else impl
            tid = id(target)
            if tid not in seen:
                seen.add(tid)
                yield target

    @staticmethod
    def _expert_update_pending(experts):
        """Return whether an MoE layer has uncommitted or aborted weight
        updates."""
        return (getattr(experts, '_aborted_dirty', False)
                or any(getattr(pair, '_repacked', False) and pair._has_dirty
                       for pair in (getattr(experts, 'gate_up', None), getattr(experts, 'down', None))))

    def _assert_weights_ready_for_inference(self):
        """Raise if online weight updates are in progress or left aborted."""
        if self._in_online_weight_update or self._online_update_aborted:
            raise RuntimeError('V4.1 online weight update is in progress or aborted. Finalize before inference.')
        for layer in self.layers:
            if self._expert_update_pending(layer.ffn.experts):
                raise RuntimeError('V4.1 experts have an aborted or uncommitted weight update.')

    def has_deferred_weight_repack(self) -> bool:
        """Check for CPU-staged expert weights still waiting for a CUDA
        repack."""
        return any(getattr(layer.ffn.experts.impl, '_needs_repack', False) for layer in self.layers)

    def _are_weights_materialized(self) -> bool:
        """Return whether model weights are materialized on a non-meta device
        and repacked."""
        if self._in_online_weight_update or self._online_update_aborted or not self._weights_materialized:
            return False
        for layer in self.layers:
            if layer.hc_attn_fn.device.type == 'meta':
                return False
            experts = getattr(getattr(layer, 'ffn', None), 'experts', None)
            if self._expert_update_pending(experts):
                return False
            impl = getattr(experts, 'impl', None)
            gate_up_w = getattr(getattr(experts, 'gate_up', None), 'weight', None)
            down_w = getattr(getattr(experts, 'down', None), 'weight', None)
            expert_on_cuda = (
                (gate_up_w is not None and gate_up_w.device.type == 'cuda')
                or (down_w is not None and down_w.device.type == 'cuda')
            )
            if (
                expert_on_cuda
                and bool(getattr(impl, 'requires_weight_repack', False))
                and not bool(getattr(impl, '_repacked', False))
            ):
                return False
        return True

    def warmup_kernels(self, device: torch.device | str | None = None) -> None:
        """Pre-warm optional V4.1 CUDA/Triton/CuTe kernels ahead of serving."""
        if self.enable_deterministic:
            return
        dev = torch.device(device) if device is not None else self.device
        if dev.type != 'cuda' or not torch.cuda.is_available():
            return
        # Only engine startup dummy batches may populate the replay graph pool.
        self._prepare_replay_graphs = (self._can_capture_replay_tail_cudagraph(num_tokens=192)
                                       and self.args.window_size == 128
                                       and self._are_weights_materialized())
        local_heads = self.layers[0].attn.n_local_heads if len(self.layers) > 0 else self.args.n_heads
        self._attn_impl.warmup_attention(dev, self.args.head_dim, local_heads)
        if not self._shifted_mhc_warmed:
            self._hc_impl.warmup_shifted_mhc(dev, self.args.norm_eps, self.args.dim)
        if self._indexer_impl is not None:
            self._indexer_impl.warmup_prefill(dev)
        if self.layers:
            self.layers[0].ffn.gate.router_impl.warmup(dev)
        if self._has_r2_layers and self._compressor_impl is not None:
            _kv = torch.zeros((2, self.args.head_dim), dtype=torch.float32, device=dev)
            _st = torch.zeros((1, 2, 2, self.args.head_dim), dtype=torch.float32, device=dev)
            self._compressor_impl.save_c2_internal_state(
                _kv,
                _kv,
                _st,
                torch.tensor([-1], dtype=torch.int64, device=dev),
                torch.tensor([0], dtype=torch.int64, device=dev),
                torch.tensor([0, 2], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int64, device=dev),
            )

    def get_replay_tail_warmup_shape(self, cache_config):
        """Request one dummy prefill after invalidating an active private graph
        pool."""
        if (not self._prepare_replay_graphs or self._replay_tail_warmed or not self._are_weights_materialized()
                or not self._can_capture_replay_tail_cudagraph(num_tokens=192)):
            return None
        length = min(1536, self.args.max_position_embeddings, cache_config.max_prefill_token_num)
        return (1, length) if length >= 1024 else None

    def get_extra_prefill_warmup_shapes(self, cache_config: Any = None) -> tuple[tuple[int, int], ...]:
        """Return ``(batch_size, max_q_seqlen)`` dummy prefill shapes to
        eliminate cold-start JIT."""
        cap = self.args.max_position_embeddings
        if cache_config is not None:
            max_pf = int(getattr(cache_config, 'max_prefill_token_num', 0) or 0)
            if max_pf > 0:
                cap = min(cap, max_pf)
        shapes: list[tuple[int, int]] = []
        # Exercise long-prefill dispatch only when a full 8K chunk is admitted.
        if cap >= _V41_LONG_PREFILL_WARMUP:
            shapes.append((1, _V41_LONG_PREFILL_WARMUP))
        # 1536 (>512 even after r=2 compression) warms sparse topk/MQA/FlashMLA/Humming/BF16 GEMM;
        # 32/24/16/8/4 warm CuTe MXFP8 GEMV, Humming small-M tiles, router/r=2 compressor/engram
        # across unaligned tail chunks (e.g. T=4 on 8K/32K prompts, T=8..32 on multi-turn prefill).
        for target_len in (1536, 32, 24, 16, 8, 4):
            q_len = min(target_len, cap)
            if q_len > 1 and (1, q_len) not in shapes:
                shapes.append((1, q_len))
        return tuple(shapes)

    local_weight_update_key = _local_update_key

    @property
    def _online_weights_mutated(self):
        """Alias for whether any tensor was written in the active online
        update."""
        return self._wrote_weights_in_update

    @_online_weights_mutated.setter
    def _online_weights_mutated(self, value):
        self._wrote_weights_in_update = value

    def begin_weight_update(self) -> None:
        """Enter online weight-update mode (idempotent across buckets until
        finalized)."""
        if not self._in_online_weight_update:
            self._in_online_weight_update = True
            self._pre_update_materialized = self._weights_materialized
            self._pre_update_uncommitted = self._uncommitted_online_update
            self._pre_update_last_touched_moe_layers = self._last_update_touched_moe_layers.copy()
            self._pre_update_last_touched_engram_layers = getattr(
                self, '_last_update_touched_engram_layers', set()
            ).copy()
            self._pre_update_online_engram_touched_layers = getattr(
                self, '_online_engram_touched_layers', set()
            ).copy()
            self._clear_online_fp8_pairs()
            getattr(self, '_online_engram_keys', set()).clear()
            getattr(self, '_online_engram_touched_layers', set()).clear()
            self._wrote_weights_in_update = False
            self._uncommitted_online_update = True
            self._online_update_tx_id = getattr(self, '_committed_online_tx_id', 0) + 1
            self._online_capabilities_synced = False
            if not self._online_update_aborted:
                self._online_update_touched_moe_layers.clear()
                self._last_update_touched_moe_layers.clear()
                getattr(self, '_online_update_touched_engram_layers', set()).clear()
                getattr(self, '_last_update_touched_engram_layers', set()).clear()
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.synchronize()
            self._clear_replay_tail_graphs(synchronized=True)
            self._initial_load_completed_this_update = False
            self._load_buffers.clear()
            if not self._has_completed_initial_load:
                self._loaded_checkpoint_keys.clear()
                self._auto_quantized_scale_keys.clear()

    def commit_weight_update(self) -> None:
        """A global commit makes the current manifest authoritative."""
        self._committed_online_tx_id = getattr(self, '_committed_online_tx_id', 0) + 1
        self._online_update_tx_id = self._committed_online_tx_id
        self._in_online_weight_update = False
        self._last_update_touched_moe_layers.clear()
        getattr(self, '_last_update_touched_engram_layers', set()).clear()
        self._uncommitted_online_update = False
        touched_engram = getattr(self, '_online_engram_touched_layers', None)
        if touched_engram is not None:
            getattr(self, '_online_engram_invalidated_layers', set()).difference_update(touched_engram)
            touched_engram.clear()
        getattr(self, '_online_engram_keys', set()).clear()
        self._wrote_weights_in_update = False
        self._initial_load_completed_this_update = False

    def abort_weight_update(self, *, force: bool | None = None) -> None:
        """Preserve an untouched model on validation errors, invalidate in-
        place writes."""
        committed_tx = getattr(self, '_committed_online_tx_id', None)
        if committed_tx is not None:
            self._online_update_tx_id = committed_tx
        self._clear_online_fp8_pairs()
        self._load_buffers.clear()
        online_engram = getattr(self, '_online_update_touched_engram_layers', None)
        last_engram = getattr(self, '_last_update_touched_engram_layers', None)
        if force is not True and not self._uncommitted_online_update and not self._in_online_weight_update:
            return
        self._uncommitted_online_update = False
        if force is False and not self._wrote_weights_in_update and not self._initial_load_completed_this_update:
            self._in_online_weight_update = False
            self._weights_materialized = getattr(self, '_pre_update_materialized', self._weights_materialized)
            self._uncommitted_online_update = getattr(self, '_pre_update_uncommitted', False)
            pre_moe = getattr(self, '_pre_update_last_touched_moe_layers', None)
            if pre_moe is not None:
                self._last_update_touched_moe_layers = pre_moe.copy()
            pre_engram = getattr(self, '_pre_update_last_touched_engram_layers', None)
            if pre_engram is not None and hasattr(self, '_last_update_touched_engram_layers'):
                self._last_update_touched_engram_layers = pre_engram.copy()
            pre_online_engram = getattr(self, '_pre_update_online_engram_touched_layers', None)
            if pre_online_engram is not None and hasattr(self, '_online_engram_touched_layers'):
                self._online_engram_touched_layers = pre_online_engram.copy()
            return
        self._clear_replay_tail_graphs()
        self.clear_spec_cudagraph_state()
        self._in_online_weight_update = False
        self._weights_materialized = False
        self._online_update_aborted = True
        self._invalidate_online_engram()
        if force or self._wrote_weights_in_update or self._initial_load_completed_this_update:
            self._requires_full_reload = True
            self._wrote_weights_in_update = False
            self._has_completed_initial_load = False
            self._initial_load_completed_this_update = False
        if not self._has_completed_initial_load:
            self._loaded_checkpoint_keys.clear()
            self._auto_quantized_scale_keys.clear()
        touched = self._online_update_touched_moe_layers | self._last_update_touched_moe_layers
        for lid, layer in enumerate(self.layers):
            layer.ffn.experts.abort_weight_update(force_poison=lid in touched)
        self._online_update_touched_moe_layers.clear()
        self._last_update_touched_moe_layers.clear()
        touched_engram = (online_engram or set()) | (last_engram or set())
        for lid in touched_engram:
            engram = self.layers[lid].engram
            if engram is not None:
                engram.store._weight_populated = False
                engram.store._scale_populated = False
            for key in V41Engram.embed_tensor_names(lid):
                self._loaded_external_keys.discard(key)
        if online_engram is not None:
            online_engram.clear()
        if last_engram is not None:
            last_engram.clear()

    def _invalidate_online_engram(self):
        """Record online-mutated Engram layers that require a fresh full pair
        before serving."""
        touched = getattr(self, '_online_engram_touched_layers', None)
        if not touched:
            getattr(self, '_online_engram_keys', set()).clear()
            return
        invalidated = getattr(self, '_online_engram_invalidated_layers', None)
        if invalidated is None:
            invalidated = set()
            self._online_engram_invalidated_layers = invalidated
        invalidated.update(touched)
        for lid in touched:
            self.layers[lid].engram.store.invalidate_online_pair()
            self._loaded_external_keys.difference_update(V41Engram.embed_tensor_names(lid))
        touched.clear()
        getattr(self, '_online_engram_keys', set()).clear()

    def _record_dirty_experts(self):
        """Track MoE layers modified during an active online weight update."""
        if self._in_online_weight_update:
            for lid, layer in enumerate(self.layers):
                experts = layer.ffn.experts
                if experts.gate_up._has_dirty or experts.down._has_dirty:
                    self._online_update_touched_moe_layers.add(lid)

    def _reset_online_update(self):
        """Reset online weight-update transaction tracking state."""
        self._online_update_touched_moe_layers.clear()
        self._last_update_touched_moe_layers.clear()
        getattr(self, '_online_update_touched_engram_layers', set()).clear()
        getattr(self, '_last_update_touched_engram_layers', set()).clear()
        self._uncommitted_online_update = False
        self._online_update_aborted = False
        self._in_online_weight_update = False

    def _resolve_model_path(self, model_path: str | None = None) -> str | None:
        """Resolve the local checkpoint directory path from args or config."""
        if model_path:
            return model_path
        cfg_path = getattr(self.config, '_model_path', None)
        if cfg_path:
            return cfg_path
        name_or_path = getattr(self.config, '_name_or_path', None)
        return name_or_path or None

    def _init_engram_hasher(self, model_path: str, device: torch.device | str | None = None) -> None:
        """Initialize the Engram tokenizer and hash tables for the model
        path."""
        if self.engram_layout is None:
            return
        target_device = device if device is not None else self.device
        if target_device is not None and torch.device(target_device).type == 'meta':
            return
        self.engram_hasher = EngramHasher(
            layout=self.engram_layout,
            model_path=model_path,
            compressed_vocab_size=self.args.engram_compressed_vocab_size,
            pad_token_id=self.args.engram_pad_token_id,
            device=target_device,
            ops=self._engram_ops,
        )
        self.engram_hasher.enable_deterministic = self.enable_deterministic

    def get_input_embeddings(self):
        """Return the input token embedding module."""
        return self.embed

    def get_input_processor(self) -> BaseModelInputProcessor:
        """Return the multimodal input processor for DeepSeek-V4.1."""
        return self.input_processor

    def get_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply final RMSNorm and project hidden states to vocabulary
        logits."""
        self._assert_weights_ready_for_inference()
        hidden_states = self.norm(hidden_states)
        head_dtype = _plain_head_dtype(self.head)
        if head_dtype is not None and hidden_states.dtype != head_dtype:
            hidden_states = hidden_states.to(dtype=head_dtype)
        return self.head(hidden_states)

    def _refresh_l0_hc_presum(self) -> None:
        """Cache ``presum_hc_fn(layers[0].hc_attn_fn)`` for identical L0 input
        streams."""
        if (
            self.enable_deterministic
            or not self._hc_impl.supports_shifted_mhc_prefill_fusion()
            or len(self.layers) == 0
            or self.layers[0].engram is not None
        ):
            self._l0_hc_attn_fn_sum = self._l0_hc_attn_fn_sum_hilo = None
            return
        hc_fn = self.layers[0].hc_attn_fn
        if hc_fn.device.type == 'meta':
            self._l0_hc_attn_fn_sum = self._l0_hc_attn_fn_sum_hilo = None
            return
        with torch.inference_mode(False), torch.no_grad():
            fn_sum = self._hc_impl.presum_hc_fn(hc_fn.detach(), self.args.hc_mult)
            if fn_sum is None:
                self._l0_hc_attn_fn_sum = self._l0_hc_attn_fn_sum_hilo = None
                return
            self._l0_hc_attn_fn_sum = _refresh_hc_buffer(self._l0_hc_attn_fn_sum, fn_sum)
            split = self._hc_impl.split_hc_fn_bf16x2(fn_sum)
            if split is None:
                self._l0_hc_attn_fn_sum_hilo = None
            else:
                hilo = torch.cat(split)
                self._l0_hc_attn_fn_sum_hilo = _refresh_hc_buffer(self._l0_hc_attn_fn_sum_hilo, hilo)

    def _ensure_engram_stream(self, device: torch.device) -> None:
        """Lazily allocate per-device side stream and reusable fork/join
        events."""
        if device.type != 'cuda':
            return
        dev_idx = torch.cuda.current_device() if device.index is None else device.index
        norm_device = torch.device('cuda', dev_idx)
        if self._engram_stream is not None and self._engram_stream_device == norm_device:
            return
        self._engram_stream = torch.cuda.Stream(device=norm_device)
        self._engram_fork_ev = torch.cuda.Event()
        self._engram_done_events = {
            layer.layer_id: torch.cuda.Event()
            for layer in self.layers
            if layer.engram is not None
        }
        # Sentinel event used only if a forked stream produces zero prefetches.
        self._engram_done_events[-1] = torch.cuda.Event()
        self._engram_stream_device = norm_device

    @staticmethod
    def _can_prefetch_engram(layer: V41Block, num_tokens: int, is_decoding: bool, is_capturing: bool) -> bool:
        """Return whether async Engram prefetching can be scheduled for a
        layer."""
        engram = layer.engram
        if engram is None or not engram.store.is_loaded:
            return False
        return (engram.store.placement == 'gpu' or engram.store.has_uva
                or (not is_decoding and not is_capturing and num_tokens > _ENGRAM_UVA_MAX_TOKENS))

    def _launch_engram_prefetch(
        self,
        engram_hashes: torch.Tensor,
        out_dtype: torch.dtype,
        num_tokens: int,
        is_decoding: bool,
    ) -> dict[int, _EngramPrefetch]:
        """Queue L1 before L14, recording each event immediately after its own
        projection."""
        device = engram_hashes.device
        if self.enable_deterministic or device.type != 'cuda' or num_tokens == 0:
            return {}
        is_capturing = torch.cuda.is_current_stream_capturing()
        eligible = [
            layer
            for layer in self.layers
            if self._can_prefetch_engram(layer, num_tokens, is_decoding, is_capturing)
        ]
        if not eligible:
            return {}
        if self._engram_stream is None or self._engram_stream_device != device:
            if is_capturing:
                return {}
            self._ensure_engram_stream(device)

        side = self._engram_stream
        fork_ev = self._engram_fork_ev
        assert side is not None and fork_ev is not None
        main = torch.cuda.current_stream(device)
        fork_ev.record(main)
        side.wait_event(fork_ev)

        prefetched: dict[int, _EngramPrefetch] = {}
        try:
            # If one layer needs blocking D2H, submit the entire ordered sequence to the
            # dispatcher. The main thread can launch L0 without waiting for either copy.
            use_worker = (not is_capturing and num_tokens > _ENGRAM_UVA_MAX_TOKENS and any(
                layer.engram.placement == 'cpu' and layer.engram.store.prefill_mode(True) == 'dma_dedup'
                for layer in eligible))
            for layer in eligible:
                eng = layer.engram
                project = eng.placement == 'cpu' or eng.store.has_peer
                done = self._engram_done_events[layer.layer_id]
                ids = engram_hashes[:, eng.layer_hash_index, :]
                args = (eng, ids, side, done, out_dtype, project)
                work = (_ENGRAM_DISPATCH.submit(_enqueue_engram_dma, main, *args) if use_worker
                        else _enqueue_engram(*args))
                if work is not None:
                    prefetched[layer.layer_id] = _EngramPrefetch(work, done, project)
        except BaseException:
            wait([p.work for p in prefetched.values() if isinstance(p.work, Future)])
            main.wait_stream(side)
            raise
        if not prefetched:
            join_ev = self._engram_done_events[-1]
            join_ev.record(side)
            main.wait_event(join_ev)
        return prefetched

    def _cudagraph_block_bucket(
        self,
        context: StepContext | None,
        *,
        attn_metadata: Any = None,
        max_gpu_blocks: int | None = None,
        block_size: int | None = None,
        cudagraph_block_bucket: int | None = None,
    ) -> int:
        """Compute a power-of-two paged block-table width bucket for decode
        CUDA graphs."""
        cache_cfg = (None if context is None else getattr(context, 'cache_config', None)) or self._cache_config
        bs = block_size if block_size is not None else getattr(cache_cfg, 'block_size', None)
        bs = int(bs) if bs is not None and int(bs) > 0 else V41_BLOCK_SIZE

        max_pos_blocks = max(1, (self.args.max_position_embeddings + bs - 1) // bs)
        model_cfg = None if context is None else getattr(context, 'model_config', None)
        session_len = (
            getattr(cache_cfg, 'session_len', None)
            or getattr(cache_cfg, 'max_session_len', None)
            or getattr(model_cfg, 'session_len', None)
            or self._session_len
        )
        if session_len is not None and int(session_len) > 0:
            max_pos_blocks = min(max_pos_blocks, max(1, (int(session_len) + bs - 1) // bs))
        gpu_blocks = max_gpu_blocks if max_gpu_blocks is not None else getattr(cache_cfg, 'num_gpu_blocks', None)
        cap = min(max_pos_blocks, int(gpu_blocks)) if gpu_blocks is not None and int(gpu_blocks) > 0 else max_pos_blocks

        if cudagraph_block_bucket is not None:
            cur_blocks = max(1, int(cudagraph_block_bucket))
            target = max(_V41_CUDAGRAPH_MIN_BLOCK_BUCKET, cur_blocks)
            bucket = 1 << (target - 1).bit_length()
            return max(1, min(bucket, cap))

        dp_meta = None if context is None else getattr(context, 'dp_meta', None)
        if dp_meta is not None:
            # All DP ranks must select the same graph key (including dummy ranks).
            # Warmup leaves dp_meta.max_kv_seqlen unset -> default to the base bucket instead of full cap.
            dp_max_kv = getattr(dp_meta, 'max_kv_seqlen', None)
            cur_blocks = (
                (int(dp_max_kv) + bs - 1) // bs
                if dp_max_kv is not None and int(dp_max_kv) > 0
                else _V41_CUDAGRAPH_MIN_BLOCK_BUCKET
            )
        else:
            bo = getattr(attn_metadata, 'block_offsets', None)
            if bo is None and context is not None:
                bo = getattr(context, 'block_offsets', None)
                if bo is None:
                    bo = getattr(getattr(context, 'attn_metadata', None), 'block_offsets', None)
            cur_blocks = int(bo.size(1)) if bo is not None and bo.ndim >= 2 else 1

        cur_blocks = max(1, cur_blocks)
        target = max(_V41_CUDAGRAPH_MIN_BLOCK_BUCKET, cur_blocks)
        bucket = 1 << (target - 1).bit_length()
        return max(cur_blocks, min(bucket, cap))

    @staticmethod
    def _graph_warmup_max_len() -> int:
        return (
            max(0, envs.env_to_int('LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN', 262144))
            if 'LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN' in os.environ
            else int(envs.v41_cudagraph_warmup_max_len)
        )

    def _replay_tail_warmup_targets(self) -> tuple[int, ...]:
        """Include the bucket containing the last permitted live KV length."""
        cap = min(_V41_REPLAY_TAIL_GRAPH_MAX_KV_SEQLEN, self.args.max_position_embeddings)
        limit = min(cap, self._graph_warmup_max_len())
        ctx = self.ctx_mgr.current_context()
        cache = getattr(ctx, 'cache_config', None) or self._cache_config
        for value in (self._session_len, getattr(cache, 'session_len', None), getattr(cache, 'max_session_len', None),
                      getattr(getattr(ctx, 'model_config', None), 'session_len', None)):
            if value is not None and int(value) > 0:
                limit = min(limit, int(value))
        if limit <= 0:
            return ()
        # 512 is below the startup dummy length. Round a non-aligned session
        # limit up, e.g. 91K needs the 128K graph even on a 91K server.
        last = next(kv for kv in _V41_REPLAY_KV_BUCKETS if kv >= limit)
        return tuple(kv for kv in _V41_REPLAY_KV_BUCKETS[1:] if kv <= min(cap, last))

    def get_decode_warmup_variants(self) -> tuple[dict[str, int], ...]:
        """Pre-capture decode CUDA graph block-table buckets up to
        ``v41_cudagraph_warmup_max_len``."""
        context = self.ctx_mgr.current_context()
        cache_cfg = (None if context is None else getattr(context, 'cache_config', None)) or self._cache_config
        bs_raw = getattr(cache_cfg, 'block_size', None)
        bs = int(bs_raw) if bs_raw is not None and int(bs_raw) > 0 else V41_BLOCK_SIZE
        warmup_max_len = self._graph_warmup_max_len()
        max_pos_blocks = max(1, (self.args.max_position_embeddings + bs - 1) // bs)
        model_cfg = None if context is None else getattr(context, 'model_config', None)
        session_len = (
            getattr(cache_cfg, 'session_len', None)
            or getattr(cache_cfg, 'max_session_len', None)
            or getattr(model_cfg, 'session_len', None)
            or self._session_len
        )
        if session_len is not None and int(session_len) > 0:
            max_pos_blocks = min(max_pos_blocks, max(1, (int(session_len) + bs - 1) // bs))
        if cache_cfg is not None:
            gpu_blocks = getattr(cache_cfg, 'num_gpu_blocks', None)
            if gpu_blocks is not None and int(gpu_blocks) > 0:
                max_pos_blocks = min(max_pos_blocks, int(gpu_blocks))
        if warmup_max_len <= 0:
            return ({},)
        target_cap = min(max_pos_blocks, max(1, (warmup_max_len + bs - 1) // bs))
        min_bucket = min(_V41_CUDAGRAPH_MIN_BLOCK_BUCKET, max_pos_blocks)
        buckets: list[int] = [min_bucket]
        cur = _V41_CUDAGRAPH_MIN_BLOCK_BUCKET
        while cur < target_cap:
            cur *= 2
            b = min(cur, max_pos_blocks)
            if b > buckets[-1]:
                buckets.append(b)
        return tuple({'cudagraph_block_bucket': b} for b in buckets)

    def can_use_decode_cuda_graph(self, inputs: Any = None) -> bool:
        """Check graph eligibility before the runner synchronizes padded TP
        sizes."""
        if not self._are_weights_materialized():
            return False
        for layer in self.layers:
            engram = layer.engram
            if engram is not None and engram.store.placement == 'cpu' and not engram.store.has_uva:
                return False
        return True

    def support_cuda_graph(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: list[list[torch.Tensor]],
        attn_metadata: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> bool:
        """Only graph text decode with materialized, graph-compatible
        weights."""
        if (
            inputs_embeds is not None
            or kwargs.get('vision_items') is not None
            or kwargs.get('image_mask') is not None
        ):
            return False
        context = self.ctx_mgr.current_context()
        return context is not None and context.global_is_decoding() and self.can_use_decode_cuda_graph()

    def get_cudagraph_extra_key(self, **kwargs) -> tuple:
        """Key decode CUDA graphs by paged block-table bucket width."""
        context = self.ctx_mgr.current_context()
        return (
            self._cudagraph_block_bucket(
                context,
                attn_metadata=kwargs.get('attn_metadata'),
                cudagraph_block_bucket=kwargs.get('cudagraph_block_bucket'),
            ),
        )

    def make_buffers_cudagraph(
        self,
        graph_meta: CudaGraphMeta,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: list[list[torch.Tensor]],
        attn_metadata: Any,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ):
        """Cap ``graph_meta.num_blocks`` to the active bucket before allocating
        graph buffers."""
        context = self.ctx_mgr.current_context()
        bucket = self._cudagraph_block_bucket(
            context,
            attn_metadata=attn_metadata,
            max_gpu_blocks=graph_meta.num_blocks,
            block_size=graph_meta.block_size,
            cudagraph_block_bucket=kwargs.get('cudagraph_block_bucket'),
        )
        if bucket < graph_meta.num_blocks:
            graph_meta.num_blocks = bucket
        dev = torch.device(graph_meta.device)
        if self.engram_layout is not None and dev.type == 'cuda':
            self._ensure_engram_stream(dev)
        return super().make_buffers_cudagraph(
            graph_meta,
            input_ids,
            position_ids,
            past_key_values,
            attn_metadata,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

    def fill_buffers_cudagraph(
        self,
        graph_meta: CudaGraphMeta,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: list[list[torch.Tensor]],
        attn_metadata: Any,
        inputs_embeds: torch.Tensor,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Fill decode CUDA graph buffers, guarding trailing DP padding
        columns."""
        self._assert_weights_ready_for_inference()
        graph_cols = graph_meta.input_buffers['block_offsets'].size(1)
        bo = attn_metadata.block_offsets
        if bo.size(1) > graph_cols:
            context = self.ctx_mgr.current_context()
            dp_meta = None if context is None else getattr(context, 'dp_meta', None)
            dp_max_kv = None if dp_meta is None else getattr(dp_meta, 'max_kv_seqlen', None)
            if dp_max_kv is not None and int(dp_max_kv) <= graph_cols * graph_meta.block_size:
                attn_metadata.block_offsets = bo[:, :graph_cols]
            else:
                raise ValueError(
                    f'block_offsets width {bo.size(1)} exceeds CUDA graph bucket capacity {graph_cols}.'
                )
        dspark_ops = getattr(self, '_dspark_ops', None)
        if dspark_ops is None:
            dspark_ops = default_dspark_ops()
        new_inputs = super().fill_buffers_cudagraph(
            graph_meta, input_ids, position_ids, past_key_values, attn_metadata, inputs_embeds,
            decode_staging=dspark_ops.decode_graph_staging, **kwargs
        )
        in_ids_buf = new_inputs.get('input_ids')
        if in_ids_buf is not None:
            saved_tx = self._graph_spec_txs.get(int(in_ids_buf.data_ptr()))
            if saved_tx is not None:
                self._pending_spec_tx, self._pending_spec_verify_input_ids = saved_tx
                self._expect_spec_tx = True
            else:
                self._pending_spec_tx = None
                self._pending_spec_verify_input_ids = None
                self._expect_spec_tx = False
                context = self.ctx_mgr.current_context()
                default_replay = bool(graph_meta.output_buffers)
                is_replay = (
                    bool(getattr(context, '_cudagraph_is_replay', default_replay))
                    if context is not None
                    else default_replay
                )
                if (
                    is_replay
                    and in_ids_buf.numel() > graph_meta.max_batchs
                    and (self.args.window_size > 0 or self._has_r2_layers or self.engram_layout is not None)
                ):
                    raise RuntimeError(
                        'DeepSeek-V4.1 multi-token decode CUDA graph is missing its speculative rollback snapshot.'
                    )
        return new_inputs

    def get_outputs_cudagraph(
        self,
        output_buffers: dict[str, torch.Tensor],
        input_ids: torch.Tensor,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Slice live ``hidden_states``, ``all_routed_experts``, and
        ``aux_hidden_states`` from graph buffers."""
        outputs = super().get_outputs_cudagraph(output_buffers, input_ids, **kwargs)
        aux = output_buffers.get('aux_hidden_states')
        if aux is not None:
            outputs['aux_hidden_states'] = aux[:, : input_ids.size(-1)]
        return outputs

    def _get_target_aux_layers(self) -> tuple[int, ...]:
        """Return target layer indices whose hidden states are exported for
        draft models."""
        raw = getattr(self, 'target_aux_hidden_state_layers', ())
        return tuple(int(lid) for lid in raw) if raw else ()

    def _has_early_aux_hidden_states(self, cut: int) -> bool:
        """Return True if aux hidden states are needed before ``cut`` (or
        unknown layers are requested)."""
        aux_layers = self._get_target_aux_layers()
        if aux_layers:
            return any(lid < cut for lid in aux_layers)
        return bool(self._has_target_aux_hidden_states)

    @staticmethod
    def _resolve_dp_replay_group() -> tuple[Any, int, int]:
        """Resolve the distributed group used to align DP replay token
        counts."""
        if not torch_dist.is_initialized():
            return None, 1, 0
        global_ws = torch_dist.get_world_size()
        if global_ws <= 1:
            return None, 1, 0
        try:
            dist_ctx = get_dist_manager().current_context()
            cpu_pg = getattr(dist_ctx, 'cpu_group', None)
            if cpu_pg is not None and torch_dist.get_world_size(group=cpu_pg) == global_ws:
                return cpu_pg, global_ws, torch_dist.get_rank(group=cpu_pg)
        except Exception:
            pass
        return torch_dist.group.WORLD, global_ws, torch_dist.get_rank()

    @staticmethod
    def _build_dp_replay_updates(
        dp_meta: Any,
        local_kept: int,
        all_kept: list[int],
    ) -> _V41DPReplayUpdates:
        """Compute temporary DP metadata overrides for compacted decoder
        replay."""
        replay_max = max(all_kept) if all_kept else local_kept
        new_tp_sizes: list[int] | None = None
        new_moe_tp_sizes: list[int] | None = None
        try:
            dist_ctx = get_dist_manager().current_context()
            dist_cfg = getattr(dist_ctx, 'dist_config', None)
            if dist_cfg is not None and torch_dist.is_initialized() and len(all_kept) == torch_dist.get_world_size():
                mlp_tp = dist_cfg.mlp_tp
                moe_tp = dist_cfg.moe_tp
                new_tp_sizes = DPMeta._gather_tp_sizes(mlp_tp, local_kept, all_kept, dist_ctx, layer_type='mlp')
                if moe_tp == mlp_tp:
                    new_moe_tp_sizes = list(new_tp_sizes)
                else:
                    new_moe_tp_sizes = DPMeta._gather_tp_sizes(
                        moe_tp, local_kept, all_kept, dist_ctx, layer_type='moe'
                    )
            else:
                if getattr(dp_meta, 'tp_sizes', None) is not None:
                    new_tp_sizes = [local_kept]
                if getattr(dp_meta, 'moe_tp_sizes', None) is not None:
                    new_moe_tp_sizes = [local_kept]
        except Exception:
            if getattr(dp_meta, 'tp_sizes', None) is not None:
                new_tp_sizes = [local_kept]
            if getattr(dp_meta, 'moe_tp_sizes', None) is not None:
                new_moe_tp_sizes = [local_kept]
        return _V41DPReplayUpdates(
            dp_meta=dp_meta,
            tp_sizes=new_tp_sizes,
            moe_tp_sizes=new_moe_tp_sizes,
            dp_token_counts=tuple(all_kept),
            replay_max_tokens=replay_max,
        )

    @staticmethod
    def _apply_dp_replay_updates(updates: _V41DPReplayUpdates) -> dict[str, Any]:
        """Apply temporary DP metadata overrides and return saved originals."""
        dp_meta = updates.dp_meta
        sentinel = object()
        saved = {
            'tp_sizes': getattr(dp_meta, 'tp_sizes', sentinel),
            'moe_tp_sizes': getattr(dp_meta, 'moe_tp_sizes', sentinel),
            'dp_token_counts': getattr(dp_meta, 'dp_token_counts', sentinel),
            'replay_max_tokens': getattr(dp_meta, 'replay_max_tokens', sentinel),
        }
        if updates.tp_sizes is not None:
            dp_meta.tp_sizes = list(updates.tp_sizes)
        if updates.moe_tp_sizes is not None:
            dp_meta.moe_tp_sizes = list(updates.moe_tp_sizes)
        dp_meta.dp_token_counts = updates.dp_token_counts
        dp_meta.replay_max_tokens = updates.replay_max_tokens
        return saved

    @staticmethod
    def _restore_dp_replay_updates(updates: _V41DPReplayUpdates, saved: dict[str, Any]) -> None:
        """Restore original DP metadata after compacted decoder replay
        completes."""
        dp_meta = updates.dp_meta
        for key, val in saved.items():
            if val is not None and type(val) is object:
                if hasattr(dp_meta, key):
                    delattr(dp_meta, key)
            else:
                setattr(dp_meta, key, val)

    def _sync_distributed_capabilities(self):
        """Freeze a single TP plan before any child can fail an online
        repack."""
        if self._in_online_weight_update and self._online_capabilities_synced:
            return
        ctx = get_dist_manager().current_context()
        cfg = ctx.dist_config
        world = cfg.attn_tp
        if world <= 1 or not torch_dist.is_initialized():
            return
        cpu_group = ctx.attn_tp_group.cpu_group
        if cpu_group is None or torch_dist.get_world_size(cpu_group) != world:
            raise RuntimeError('V4.1 requires the attention TP CPU group for capability agreement')
        group = ctx.attn_tp_group.gpu_group
        group_ok = isinstance(group, torch_dist.ProcessGroup) and group.size() == world
        cut = self._decoder_replay_cut or 0
        tail_lora = any(_layer_has_lora(self.layers[i]) for i in range(cut, len(self.layers)))
        lora = tail_lora or any(_layer_has_lora(self.layers[i]) for i in range(cut))
        eligible = group_ok and not lora and not self.enable_deterministic
        sp_ok = (eligible and cfg.dp == cfg.ep == cfg.dcp == 1 and cfg.mlp_tp == cfg.moe_tp == world
                 and ctx.mlp_tp_group.gpu_group is group and ctx.moe_tp_group.gpu_group is group
                 and all(_sp_layer_supported(layer, group) for layer in self.layers))
        sp_min = int(os.getenv('LMDEPLOY_V41_PREFILL_SP_MIN_TOKENS', '2048')) if sp_ok else 0
        wqa_min = int(os.getenv('LMDEPLOY_V41_WQA_SP_MIN_TOKENS', '2048')) if eligible else 0
        index = (eligible and os.getenv('LMDEPLOY_V41_INDEX_TP_SHARD', '1').strip().lower()
                 not in ('0', 'false', 'off', 'no'))
        cg = (group_ok and not tail_lora and not self.enable_deterministic
              and self._local_replay_cg_capable(num_tokens=192))
        live = os.getenv('LMDEPLOY_V41_REPLAY_CG_LIVE_CAPTURE', '0') == '1'
        placeholder_ok = DeepseekV41ForCausalLM._placeholder_env_enabled()
        min_dropped = max(int(envs.v41_decoder_replay_min_dropped), 1)
        # A different MQA dispatch path can also imply a different gather sequence.
        device = self.layers[0].hc_attn_fn.device if self.layers else self.device
        use_indexer = device is not None and device.type == 'cuda' and self._indexer_impl is not None
        contig = use_indexer and self._indexer_impl.supports_prefill_contig_mqa(device)
        candidate = use_indexer and self._indexer_impl.supports_candidate_wgmma_mqa(device)
        local = (sp_min, wqa_min, index, cg, live, tail_lora, (contig, candidate),
                 bool(envs.v41_decoder_replay and not self.enable_deterministic),
                 placeholder_ok, min_dropped)
        choices = [None] * world
        with torch.inference_mode(False):
            torch_dist.all_gather_object(choices, local, group=cpu_group)
        sp, wqa, indexers, graphs, captures, adapters, paths, replay, placeholders, min_drops = zip(*choices)
        self._synced_sp_min_tokens = max(sp) if min(sp) > 0 else 0
        self._synced_wqa_sp_min_tokens = max(wqa) if min(wqa) > 0 else 0
        self._synced_indexer_tp_shard_enabled = all(indexers) and len(set(paths)) == 1
        self._synced_replay_cg_enabled = all(graphs) and len(set(paths)) == 1
        self._synced_live_capture = all(captures)
        self._synced_tail_has_lora = any(adapters)
        self._synced_replay_enabled = all(replay)
        self._synced_placeholder_enabled = all(placeholders)
        self._synced_replay_min_dropped = max(min_drops)
        for layer in self.layers:
            layer.attn.wqa_sp_min_tokens = self._synced_wqa_sp_min_tokens
            if layer.attn.indexer is not None:
                layer.attn.indexer.runner._tp_shard_allowed = self._synced_indexer_tp_shard_enabled
        self._online_capabilities_synced = self._in_online_weight_update

    def _prefill_sp(self, context, meta, h_emb, replay_cut, aux_layers, all_routed_experts,
                    reference_prefill, use_fused_mhc) -> _V41PrefillSP | None:
        """Build a sequence-parallel prefill helper when TP prefill SP is
        eligible."""
        if (meta.is_decoding or self.enable_deterministic or reference_prefill or use_fused_mhc or _has_lora(context)
                or not h_emb.is_cuda or h_emb.size(0) != 1 or getattr(context, 'dp_meta', None) is not None
                or all_routed_experts is not None or self._any_rank_return_routed_experts
                or torch.cuda.is_current_stream_capturing()):
            return None
        threshold = getattr(self, '_synced_sp_min_tokens', None)
        if threshold is None:
            threshold = int(os.environ.get('LMDEPLOY_V41_PREFILL_SP_MIN_TOKENS', '2048'))
        end = len(self.layers) if replay_cut is None else replay_cut
        if (threshold <= 0 or h_emb.size(1) < threshold or not end
                or (replay_cut is not None and any(lid < end for lid in aux_layers))):
            return None
        ctx = get_dist_manager().current_context()
        cfg = ctx.dist_config
        world = cfg.attn_tp
        if (world <= 1 or cfg.ep != 1 or cfg.dp != 1 or cfg.dcp != 1
                or world != cfg.mlp_tp or world != cfg.moe_tp):
            return None
        group = ctx.attn_tp_group.gpu_group
        if (not isinstance(group, torch_dist.ProcessGroup) or group.size() != world
                or ctx.moe_tp_group.gpu_group is not group or ctx.mlp_tp_group.gpu_group is not group):
            return None
        if not all(_sp_layer_supported(self.layers[i], group) for i in range(end)):
            return None
        return _V41PrefillSP(h_emb.size(1), world, group.rank(), group)

    def _can_use_decoder_replay(self) -> bool:
        """Return whether the model's static architecture allows SWA bounded
        replay at ``cut``."""
        cut = self._decoder_replay_cut
        if cut is None or cut <= 0 or self.args.n_layers <= cut + 1 or len(self.layers) != self.args.n_layers:
            return False
        if self.args.window_size <= 0:
            return False
        if self.engram_layout is not None and any(lid >= cut for lid in self.engram_layout.layer_ids):
            return False
        return all(
            self.layers[lid].attn.compress_ratio == 1 and self.layers[lid].engram is None
            for lid in range(cut, self.args.n_layers)
        )

    def _can_capture_replay_tail_cudagraph(self, **kwargs):
        """Return whether replay-tail CUDA graph capture is allowed on this
        step."""
        if self._synced_replay_cg_enabled is not None:
            return self._synced_replay_cg_enabled
        return self._local_replay_cg_capable(**kwargs)

    def _local_replay_cg_capable(
        self,
        *,
        num_tokens: int | None = None,
        hidden_dim: int | None = None,
        dtype: torch.dtype | None = None,
    ) -> bool:
        """Allow replay-tail CG on TP1 or when FlashInferAllReduce handles
        ``num_tokens`` without NCCL fallback."""
        if not envs.v41_decoder_replay_cudagraph:
            return False
        attn_tp_ws, _ = get_tp_world_rank('attn')
        if attn_tp_ws <= 1:
            return True
        ep_ws, _ = get_ep_world_rank()
        if ep_ws > 1:
            return False
        dist_ctx = get_dist_manager().current_context()
        if dist_ctx is None:
            return False
        check_dim = int(hidden_dim if hidden_dim is not None else self.args.dim)
        check_dtype = dtype if dtype is not None else self.dtype
        elem_bytes = check_dtype.itemsize if isinstance(check_dtype, torch.dtype) else 2
        row_bytes = max(check_dim * elem_bytes, 1)
        for grp in (dist_ctx.attn_tp_group, dist_ctx.mlp_tp_group, dist_ctx.moe_tp_group):
            if grp is None or getattr(grp, 'world_size', attn_tp_ws) <= 1:
                continue
            comm = getattr(grp, 'communicator', None)
            if comm is None or not comm.supports_fused_all_reduce_residual_rms_norm():
                return False
            fi = getattr(comm, '_flashinfer', None)
            if fi is not None:
                if getattr(fi, '_disabled', False):
                    return False
                supports_dtype = getattr(fi, 'supports', None)
                if callable(supports_dtype) and not supports_dtype(check_dtype):
                    return False
                if getattr(fi, '_workspace', None) is not None:
                    ws_dim = getattr(fi, '_hidden_dim', check_dim)
                    ws_dtype = getattr(fi, '_dtype', check_dtype)
                    if ws_dim != check_dim or ws_dtype != check_dtype:
                        return False
                if num_tokens is not None:
                    max_size = getattr(fi, '_max_size', None)
                    if max_size is not None:
                        if max_size <= 0 or num_tokens > min(_V41_FLASHINFER_MAX_TOKEN_NUM, int(max_size) // row_bytes):
                            return False
                    supports_input = getattr(fi, '_supports_input', None)
                    if callable(supports_input) and not supports_input(
                        torch.empty((num_tokens, check_dim), dtype=check_dtype, device='meta')
                    ):
                        return False
        return True

    @staticmethod
    def _placeholder_env_enabled():
        value = os.getenv('LMDEPLOY_V41_NONFINAL_CUT_PLACEHOLDER', '1')
        return value.strip().lower() not in ('0', 'off', 'false', 'no')

    def _allow_nonfinal_placeholder(self):
        enabled = getattr(self, '_synced_placeholder_enabled', None)
        return self._placeholder_env_enabled() if enabled is None else enabled

    @staticmethod
    def _nonfinal_placeholder(context, save_offsets, max_q, window_size, bsz, *, enabled_override: bool | None = None):
        """Decide whether a non-final prefill chunk can shrink decoder tail to
        1 row."""
        del max_q
        if enabled_override is None:
            enabled_override = DeepseekV41ForCausalLM._placeholder_env_enabled()
        if not enabled_override:
            return False
        save = getattr(context, 'has_state_save', None)
        exact = getattr(context, 'has_exact_end_state_save', None)
        cache_inputs = getattr(context, 'cache_inputs', None)
        if (save_offsets is not None or getattr(context, 'state_save_dst_slots', None) is not None
                or not getattr(context, 'is_chunk', False) or getattr(context, 'is_last_chunk', True)
                or getattr(context, 'is_mixed_batch', False) or save is True or exact is True
                or getattr(context, 'state_save_plan', None) is not None
                or getattr(cache_inputs, 'state_save_plan', None) is not None or bsz <= 0):
            return False
        cfg = getattr(context, 'cache_config', None)
        layout = getattr(context, 'prefill_layout', None)
        prefix_caching = bool(getattr(cfg, 'enable_prefix_caching', False))
        bounded_swa = (
            bool(getattr(cfg, 'bounded_swa', False))
            or getattr(cfg, 'swa_recovery_policy', None) in ('hot_swa_plus_bounded_replay', 'always_bounded_replay')
        )
        last_only = bool(getattr(cfg, 'prefill_save_last_only', False))
        align = int(getattr(cfg, 'prefill_save_alignment', 0) or 0)
        if prefix_caching:
            no_save = (save is False or exact is False
                       or (layout is not None and not getattr(layout, 'keys', ())))
            if not no_save:
                return False
            if not bounded_swa and getattr(context, 'is_chunk_multimodal', False):
                return False

        min_rem = window_size if (not prefix_caching or bounded_swa or last_only) else 2 * window_size

        def _rem_safe(r: int) -> bool:
            if r < min_rem:
                return False
            if prefix_caching and not bounded_swa and align > 0:
                return ((r - 1) // align) * align >= window_size
            return True

        if layout is not None:
            if getattr(layout, 'final_rows', ()):
                return False
            rem = _host_lengths(getattr(layout, 'remaining', None))
            return rem is not None and len(rem) == bsz and all(_rem_safe(r) for r in rem)
        remaining = getattr(context, 'remaining_prompt_tokens', None)
        if remaining is not None:
            if isinstance(remaining, (torch.Tensor, list, tuple)):
                rem = _host_lengths(remaining)
                return rem is not None and len(rem) == bsz and all(_rem_safe(r) for r in rem)
            return bsz == 1 and _rem_safe(int(remaining))
        if prefix_caching and not bounded_swa and align > 0:
            # Without concrete remainder counts, verify at least window_size + align to guarantee
            # next-chunk checkpoint offset >= window_size.
            req_floor = max(min_rem, window_size + align)
        else:
            req_floor = min_rem
        has_safe = getattr(context, 'has_safe_nonfinal_tail', None)
        if callable(has_safe):
            return bool(has_safe(req_floor))
        return req_floor <= 128 and bool(getattr(context, 'is_nonfinal_with_safe_tail', False))

    def _reset_decoder_floors(self):
        """Reset tracked decoder SWA valid-floor positions."""
        self._decoder_swa_valid_floor = None
        self._has_any_skipped_decoder_swa = False

    def _store_decoder_floors(self, slots, floors, capacity):
        # Negative pad IDs share a sink outside the live slot range. No masked
        # indexing/nonzero here: its dynamic output size synchronizes CUDA.
        """Record per-slot decoder SWA valid floors after skipped non-final
        chunks."""
        table = self._decoder_swa_valid_floor
        if table is None or table.device != slots.device or table.numel() != capacity + 1:
            with torch.inference_mode(False):
                table = torch.full((capacity + 1,), -1, dtype=torch.long, device=slots.device)
            self._decoder_swa_valid_floor = table
        valid = (slots >= 0) & (slots < capacity)
        table.index_copy_(0, torch.where(valid, slots, capacity), torch.where(valid, floors.long(), -1))

    def _active_decoder_floor(self, context, meta, slots):
        """Retrieve active decoder SWA valid floors for resuming prefill
        slots."""
        if not self._has_any_skipped_decoder_swa or meta.is_decoding:
            return None
        table = self._decoder_swa_valid_floor
        cap = table.numel() - 1
        cache_inputs = getattr(context, 'cache_inputs', None)
        restore_plan = getattr(cache_inputs, 'state_restore_plan', None)
        if restore_plan is not None and len(restore_plan) >= 2 and restore_plan[1]:
            dst = torch.tensor(restore_plan[1], dtype=torch.long, device=slots.device)
            self._store_decoder_floors(dst, torch.full_like(dst, -1), cap)
        if not getattr(context, 'is_chunk', False) or getattr(context, 'is_first_chunk', False):
            # These slots can belong to new requests even at nonzero prefix hits.
            starts = getattr(context, 'swa_decoder_start', None)
            if starts is None:
                self._store_decoder_floors(slots, torch.full_like(slots, -1), cap)
                return None
            valid = (slots >= 0) & (slots < cap) & (starts > 0) & (starts <= meta.start_pos)
            self._store_decoder_floors(slots, torch.where(valid, starts, -1), cap)
            return torch.where(valid, starts.long(), 0)
        fresh = meta.start_pos == 0
        # A hot hit starts a new decoder history even when a recycled
        # slot has a positive start position. Its encoder ring was restored.
        restored = getattr(context, 'swa_hot_restore', None)
        if restored is not None:
            fresh = fresh | restored
        clear_idx = torch.where(fresh & (slots >= 0) & (slots < cap), slots, cap)
        table.index_copy_(0, clear_idx, torch.full_like(clear_idx, -1))
        safe_idx = torch.where((slots >= 0) & (slots < cap), slots, cap)
        floor = table.index_select(0, safe_idx)
        return torch.where((slots >= 0) & (floor > 0) & (floor <= meta.start_pos), floor, 0)

    def _finish_decoder_floor(self, slots, kv_seqlens, active_floor):
        """Advance or clear decoder SWA valid floors once chunk coverage
        completes."""
        table = self._decoder_swa_valid_floor
        valid = (active_floor > 0) & (kv_seqlens - active_floor < self.args.window_size)
        self._store_decoder_floors(slots, torch.where(valid, active_floor, -1), table.numel() - 1)

    def _swa_modes(self, context, return_ce_loss=False):
        """Keep legacy contexts working while honoring the resolved engine
        policy."""
        cfg = getattr(context, 'cache_config', None) or getattr(self, '_cache_config', None)
        decoder = getattr(cfg, 'decoder_swa_bounded_replay', None)
        encoder = getattr(cfg, 'encoder_swa_bounded_replay', None)
        override = getattr(cfg, 'swa_allow_approx_in_exact', envs.v41_allow_approx_replay_in_exact)
        if getattr(cfg, 'swa_recovery_policy', None) == 'exact' or getattr(context, 'swa_force_exact', False):
            return 'off', 'off'
        sampling = getattr(context, 'sampling_inputs', None)
        count = getattr(sampling, 'max_num_logprobs', getattr(context, 'max_num_logprobs', -1))
        if (count >= 0 or getattr(context, 'num_logprobs', -1) >= 0) and (
                exact_swa_on_logprobs(cfg) or exact_swa_on_logprobs(context)):
            return 'off', 'off'
        # ModelInputs carries the actual indices. StepContext keeps their presence as a host flag.
        indexed = (getattr(context, 'has_logits_indices', False) or getattr(context, 'logits_indices', None) is not None
                   or getattr(context, 'seq_logit_length', None) is not None)
        if not override and (self.enable_return_routed_experts
                             or getattr(self, '_any_rank_return_routed_experts', False)
                             or self.enable_deterministic
                             or getattr(context, 'return_routed_experts', False)
                             or getattr(context, 'require_all_logits', False)
                             or (indexed and not getattr(context, 'is_mixed_batch', False))
                             or getattr(context, 'return_ce_loss', False) or return_ce_loss):
            return 'off', 'off'
        enabled = getattr(self, '_synced_replay_enabled', envs.v41_decoder_replay)
        return encoder or 'mask', decoder or ('compact' if enabled else 'off')

    @staticmethod
    def _write_cut_kv(attn, x, caches, meta, rope, shared_state, slots, compact, skip_lengths):
        """Drop only cached rows from the ratio-1 source projection.

        Scoring still sees the full KV table.
        """
        if getattr(meta, 'decode_part', None) is not None:
            for span, part, ids, state in shared_state.partitions(meta, slots):
                attn.forward_kv(x[:, span], caches, part, tuple(t[span] for t in rope), state, ids)
            return
        if compact and meta.write_floor is not None and skip_lengths and any(skip_lengths):
            skip = (meta.write_floor - meta.start_pos).clamp_min(0).minimum(meta.q_seqlens)
            lengths = (meta.q_seqlens - skip).to(meta.q_seqlens.dtype)
            cu = torch.zeros_like(meta.cu_q_seqlens)
            torch.cumsum(lengths, dim=0, out=cu[1:])
            # Serving supplies the host count, including for a wholly masked intermediate chunk.
            count = (meta.sum_q_seqlen if meta.sum_q_seqlen is not None else x.size(1)) - sum(skip_lengths)
            flat = torch.arange(count, dtype=cu.dtype, device=x.device)
            seq = torch.searchsorted(cu[1:], flat, right=True)
            rows = (flat + (meta.cu_q_seqlens[1:] - cu[1:]).index_select(0, seq)).long()
            x = x.index_select(1, rows)
            rope = tuple(t.index_select(0, rows) for t in rope)
            meta = replace(meta, q_seqlens=lengths, cu_q_seqlens=cu, sum_q_seqlen=count,
                           start_pos=meta.start_pos + skip, max_q_seqlen=min(count, meta.max_q_seqlen))
        attn.forward_kv(x, caches, meta, rope, shared_state, slots)

    def _build_tail_meta(self, meta, kept, floor, slots, window, max_q, total, uncompressed):
        """Build compacted attention metadata for the decoder replay tail
        (L20..L39)."""
        if getattr(meta, 'kv_floor', None) is not None:
            floor = torch.maximum(floor, meta.kv_floor)
        return self._attn_metadata_cls.build_replay(
            meta, kept, floor, slots, window_size=window, max_q_seqlen=max_q,
            sum_uncompressed_kv=uncompressed, sum_q_seqlen=total)

    def _with_prompt_floor(self, meta, slots, floor):
        """Rebuild only the full-width prompt domain, leaving paged
        verification intact."""
        part = meta.prefill_part or meta
        k = meta.num_decode_seqs
        prompt = self._build_tail_meta(
            part, part.q_seqlens, floor[k:], slots[k:], self.args.window_size,
            part.max_q_seqlen, part.sum_q_seqlen,
            part.sum_q_seqlen + part.q_seqlens.numel() * self.args.window_size)
        return replace(meta, prefill_part=prompt) if k else prompt

    def _decoder_replay_supported(self, context):
        """Rank-wide replay constraints, independent of which rows this rank
        can trim."""
        cfg = getattr(context, 'cache_config', None) or getattr(self, '_cache_config', None)
        configured = getattr(cfg, 'decoder_swa_bounded_replay', None)
        if configured in ('off', 'mask') or (
            not configured and not getattr(self, '_synced_replay_enabled', envs.v41_decoder_replay)
        ):
            return False
        transfer = getattr(cfg, 'kv_transfer_config', None)
        return (not getattr(context, 'enable_microbatch', False) and get_dcp_world_rank()[0] == 1
                and not (getattr(transfer, 'kv_connector', None) == 'MooncakeStoreConnector'
                         and getattr(cfg, 'has_store_checkpoints', False))
                and self._can_use_decoder_replay() and not self._has_early_aux_hidden_states(self._decoder_replay_cut))

    def _replay_has_lora(self, context):
        layers = getattr(self, 'layers', ())
        return (_has_lora(context) or getattr(self, '_synced_tail_has_lora', False)
                or any(_layer_has_lora(layers[i]) for i in range(self._decoder_replay_cut or 0, len(layers))))

    def _can_use_layout_replay(self, context, *, require_all_logits: bool = False):
        """Identical host-only eligibility for DP announcement and local
        execution."""
        cfg = getattr(context, 'cache_config', None) or getattr(self, '_cache_config', None)
        layout = getattr(context, 'prefill_layout', None)
        return (not require_all_logits and not getattr(context, 'require_all_logits', False)
                and not getattr(context, 'is_dummy', False) and not getattr(context, 'is_decoding', False)
                and bool(getattr(layout, 'remaining', ()))
                and (getattr(context, 'is_mixed_batch', False) or getattr(cfg, 'bounded_swa', False))
                and getattr(context, 'state_save_dst_slots', None) is None
                and self._swa_modes(context)[1] == 'compact'
                and self._decoder_replay_supported(context) and not self._replay_has_lora(context))

    @staticmethod
    def _tail_lengths(layout, window, *, allow_placeholder=True):
        """The same host-only plan drives the scalar exchange and the physical
        gather."""
        return tuple(min(q, window) if not allow_placeholder or j in layout.final_rows or left < window else 0
                     for j, (q, left) in enumerate(zip(layout.lengths, layout.remaining, strict=True)))

    def _layout_tail_lengths(self, layout):
        return self._tail_lengths(layout, self.args.window_size, allow_placeholder=self._allow_nonfinal_placeholder())

    def get_post_cut_num_tokens(self, inputs: ModelInputs, *, require_all_logits: bool = False) -> int:
        total = inputs.input_ids.numel()
        if not self._can_use_layout_replay(inputs, require_all_logits=require_all_logits):
            return total
        layout = inputs.prefill_layout
        keep = self._layout_tail_lengths(layout)
        return max(1, total - sum(layout.lengths) + sum(keep))

    def prepare_mixed_dp_meta(self, inputs: ModelInputs, meta: DPForwardMeta) -> None:
        # A pure decode peer may already have planned a shorter AV verifier.
        if inputs.is_decoding or inputs.is_dummy:
            meta.post_cut_num_tokens = meta.num_tokens
        elif meta.post_cut_num_tokens is None:
            meta.post_cut_num_tokens = self.get_post_cut_num_tokens(inputs)

    def _layout_replay(self, context, meta, slots, active_floor):
        """Compact whole prompt rows and ragged tails, preserving every
        physical verifier token."""
        layout = context.prefill_layout
        window = self.args.window_size
        lengths = self._layout_tail_lengths(layout)
        k = meta.num_decode_seqs
        n = meta.sum_q_seqlen - sum(layout.lengths)
        offset = n
        pieces = [torch.arange(n, device=slots.device)] if n else []
        live = []
        for i, (q, length) in enumerate(zip(layout.lengths, lengths)):
            offset += q
            if length:
                pieces.append(torch.arange(offset - length, offset, device=slots.device))
                live.append(i)
        placeholder = not pieces
        if placeholder:
            # A single masked row keeps all EP ranks on the same layer.
            pieces.append(torch.arange(1, device=slots.device))
            live = [0]
        rows = torch.cat(pieces)
        suffix = meta.prefill_part or meta
        tail = None
        kept_slots = slots[:k]
        if live:
            def take(tensor):
                if tensor is None or len(live) == len(lengths):
                    return tensor
                return torch.cat([tensor[i:i + 1] for i in live])

            q = take(suffix.q_seqlens).clamp_max(window)
            if placeholder:
                q = torch.ones_like(q)
            part = replace(suffix, q_seqlens=q, kv_seqlens=take(suffix.kv_seqlens),
                           block_offsets=take(suffix.block_offsets), kv_floor=take(suffix.kv_floor),
                           write_floor=take(suffix.write_floor), cu_seqlens_k=None)
            starts = getattr(context, 'swa_start_pos', None)
            if starts and len(starts) == len(layout.lengths):
                ends = [starts[i] + layout.lengths[i] for i in live]
                part.max_kv_seqlen = max(ends)
                part.sum_kv_seqlen = sum(ends)
            floor = (part.kv_seqlens.long() - window).clamp_min(0)
            for lower in (active_floor, getattr(context, 'swa_decoder_start', None)):
                if lower is not None:
                    floor = torch.maximum(floor, take(lower[k:]))
            prompt_slots = take(slots[k:])
            if placeholder:
                prompt_slots = torch.full_like(prompt_slots, -1)
                floor = part.kv_seqlens.long() - 1
            kept_slots = torch.cat((kept_slots, prompt_slots))
            bound = 1 if placeholder else max(lengths)
            untrimmed = sum(1 for i in live if layout.lengths[i] == lengths[i])
            uncompressed = (rows.numel() - n) + (0 if placeholder else untrimmed * window)
            tail = self._build_tail_meta(part, q, floor, prompt_slots, window, bound,
                                         rows.numel() - n, uncompressed)
        if k:
            replay = replace(meta, decode_part=meta.decode_part, prefill_part=tail, sum_q_seqlen=rows.numel(),
                             max_q_seqlen=max(meta.decode_part.max_q_seqlen, max(lengths)))
        else:
            replay = tail
        replay.replay_slots = kept_slots
        replay.replay_placeholder = placeholder
        return rows, replay, rows.numel()

    def _build_local_decoder_replay(
        self,
        context: StepContext,
        v41_meta: V41AttentionMetadata,
        safe_state_ids: torch.Tensor,
        batch_dim: int,
        *,
        num_tokens: int | None = None,
        save_offsets: torch.Tensor | None = None,
        save_offsets_host: list[int] | None = None,
        active_decoder_kv_floor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, V41AttentionMetadata, int] | None:
        """Compute local ``(rows, replay_meta, total_kept)`` for bounded
        128-token SWA tail replay.

        Keeps the final ``window_size`` (128) prompt tokens at ``cut=20`` so every decoder layer
        populates its SWA ring buffer without running full-prompt prefill on L20..39. Because 20
        stacked SWA layers have a theoretical multi-layer receptive field of up to
        ``1 + 20 * 127 = 2541`` tokens, callers requiring strict full-receptive-field prefill
        equivalence (e.g. RL logprob evaluation) should disable replay via
        ``LMDEPLOY_V41_DECODER_REPLAY=0`` or ``enable_deterministic=True``.
        """
        if v41_meta.is_decoding or batch_dim != 1:
            return None
        counts = getattr(getattr(context, 'dp_meta', None), 'dp_post_cut_num_tokens', None)
        layout = getattr(context, 'prefill_layout', None)
        if counts is not None or (save_offsets is None and getattr(layout, 'remaining', ())):
            if save_offsets is None and self._can_use_layout_replay(context):
                return self._layout_replay(context, v41_meta, safe_state_ids, active_decoder_kv_floor)
            # An exchanged full count cannot fall through to legacy trimming.
            if counts is not None:
                return None
        if self._replay_has_lora(context) or self._swa_modes(context)[1] != 'compact':
            return None
        if getattr(context, 'is_dummy', False) and not (
            getattr(self, '_prepare_replay_graphs', False) and getattr(context, 'dp_meta', None) is None
            and v41_meta.q_seqlens.numel() == 1 and (v41_meta.max_q_seqlen or 0) >= 1024
        ):
            return None

        cache_cfg = getattr(context, 'cache_config', None)
        if hasattr(cache_cfg, '_decoder_swa_replay_explicit'):
            configured = bool(cache_cfg._decoder_swa_replay_explicit)
        else:
            configured = bool(getattr(cache_cfg, 'decoder_swa_bounded_replay', None))
        window_size = self.args.window_size
        max_q = int(v41_meta.max_q_seqlen or 0)
        bsz = int(v41_meta.q_seqlens.numel())
        placeholder = (getattr(v41_meta, 'window_snapshot_fn', None) is None
                       and self._nonfinal_placeholder(
                           context, save_offsets, max_q, window_size, bsz,
                           enabled_override=getattr(self, '_synced_placeholder_enabled', None)))
        if placeholder:
            safe_state_ids = torch.full_like(safe_state_ids, -1)
        elif max_q <= window_size:
            return None
        keep = 1 if placeholder else window_size
        nonfinal = getattr(context, 'is_chunk', False) and not getattr(context, 'is_last_chunk', True)
        synced_min_dropped = getattr(self, '_synced_replay_min_dropped', None)
        cfg_min_dropped = (
            synced_min_dropped if synced_min_dropped is not None else max(envs.v41_decoder_replay_min_dropped, 1)
        )
        min_dropped = 1 if (configured or (nonfinal and save_offsets is None)) else cfg_min_dropped
        if bsz <= 0:
            return None
        device = v41_meta.q_seqlens.device

        sum_q = num_tokens if num_tokens is not None else v41_meta.sum_q_seqlen
        uniform = bsz == 1 or (sum_q is not None and int(sum_q) == bsz * max_q)
        if save_offsets_host is None:
            save_offsets_host = _host_lengths(save_offsets)
        is_uniform = uniform and save_offsets is None
        if save_offsets_host is not None and len(save_offsets_host) != bsz:
            return None
        if bsz == 1 and save_offsets is not None:
            if save_offsets_host is None:
                # Without a host save offset, a multimodal pullback can leave >stride tail tokens;
                # fall back to full prefill so the saved checkpoint covers a full SWA window.
                return None
            offset = save_offsets_host[0]
            keep = window_size + (max_q - offset if 0 < offset < max_q else 0)
            is_uniform = True
        if is_uniform:
            kept_len = min(max_q, keep)
            total_dropped = bsz * (max_q - kept_len)
            total_kept = bsz * kept_len
            if total_dropped <= 0 or total_dropped < min_dropped or total_kept == 0:
                return None
            if bsz == 1:
                rows = torch.arange(max_q - kept_len, max_q, dtype=torch.long, device=device)
            else:
                seq_starts = torch.arange(bsz, dtype=torch.long, device=device) * max_q + (max_q - kept_len)
                rows = (
                    seq_starts[:, None] + torch.arange(kept_len, dtype=torch.long, device=device)[None, :]
                ).reshape(-1)
            kept_q_seqlens = v41_meta.q_seqlens.new_full((bsz,), kept_len)
            kept_q_l = kept_q_seqlens.to(torch.long)
            kept_start = v41_meta.kv_seqlens.to(torch.long) - kept_q_l
            kv_floor = torch.where(
                kept_q_l < v41_meta.q_seqlens.to(torch.long), kept_start, torch.zeros_like(kept_start)
            )
            if active_decoder_kv_floor is not None:
                kv_floor = torch.maximum(kv_floor, active_decoder_kv_floor)
            if getattr(context, 'swa_decoder_start', None) is not None:
                kv_floor = torch.maximum(kv_floor, context.swa_decoder_start.to(kv_floor.dtype))
            uncomp = total_kept + (bsz * window_size if kept_len == max_q else 0)
            replay_meta = self._build_tail_meta(v41_meta, kept_q_seqlens, kv_floor, safe_state_ids,
                                           window_size, kept_len, total_kept, uncomp)
            return rows, replay_meta, total_kept

        layout = getattr(context, 'prefill_layout', None)
        q_lens_host = [max_q] * bsz if uniform else _host_lengths(getattr(layout, 'lengths', None))
        if q_lens_host is None or len(q_lens_host) != bsz:
            q_lens_host = _host_lengths(getattr(context, 'swa_q_lengths', None))
        if q_lens_host is None or len(q_lens_host) != bsz:
            q_lens_host = _host_lengths(getattr(context, 'q_seqlens', None))
        if q_lens_host is None:
            q_lens_host = _host_lengths(v41_meta.q_seqlens)
        if q_lens_host is None or len(q_lens_host) != bsz:
            # Without host sizes a ragged compaction would need D2H shape discovery.
            return None
        if save_offsets is not None:
            if save_offsets_host is None:
                save_offsets_host = _host_lengths(getattr(context, 'swa_save_offsets', None))
            if save_offsets_host is None or len(save_offsets_host) != bsz:
                return None
            save_offs_host = save_offsets_host
            kept_lens_host = [
                min(q, window_size + (q - so)) if 0 < so < q else min(q, window_size)
                for q, so in zip(q_lens_host, save_offs_host)
            ]
        else:
            kept_lens_host = [min(q, keep) for q in q_lens_host]
        total_dropped = sum(q - k for q, k in zip(q_lens_host, kept_lens_host))
        total_kept = sum(kept_lens_host)
        if total_dropped <= 0 or total_dropped < min_dropped or total_kept == 0:
            return None

        q = v41_meta.q_seqlens
        kept_q_seqlens = q.clamp_max(keep)
        if save_offsets is not None:
            offsets = save_offsets.to(q.dtype)
            internal = (offsets > 0) & (offsets < q)
            kept_q_seqlens = torch.where(internal, q - (offsets - window_size).clamp_min(0), kept_q_seqlens)
        cu = kept_q_seqlens.cumsum(0)
        flat = torch.arange(total_kept, dtype=cu.dtype, device=device)
        seq = torch.searchsorted(cu, flat, right=True)
        rows = flat + (v41_meta.cu_q_seqlens[1:] - cu).index_select(0, seq)
        kept_q_l = kept_q_seqlens.to(torch.long)
        kept_start = v41_meta.kv_seqlens.to(torch.long) - kept_q_l
        kv_floor = torch.where(kept_q_l < v41_meta.q_seqlens.to(torch.long), kept_start, torch.zeros_like(kept_start))
        if placeholder:
            kv_floor = kept_start  # even for q=1 in a ragged batch, never consult prior SWA
        elif configured:
            kv_floor = (v41_meta.kv_seqlens.long() - window_size).clamp_min(0)
        if active_decoder_kv_floor is not None:
            kv_floor = torch.maximum(kv_floor, active_decoder_kv_floor)
        if getattr(context, 'swa_decoder_start', None) is not None:
            kv_floor = torch.maximum(kv_floor, context.swa_decoder_start.to(kv_floor.dtype))
        untrimmed_seqs = sum(1 for q, k in zip(q_lens_host, kept_lens_host) if q == k and k > 0)
        replay_meta = self._build_tail_meta(v41_meta, kept_q_seqlens, kv_floor, safe_state_ids, window_size,
                                       max(kept_lens_host), total_kept, total_kept + untrimmed_seqs * window_size)
        return rows, replay_meta, total_kept

    def _build_decoder_replay_plan(
        self,
        context: StepContext,
        v41_meta: V41AttentionMetadata,
        safe_state_ids: torch.Tensor,
        batch_dim: int,
        *,
        num_tokens: int | None = None,
        save_offsets: torch.Tensor | None = None,
        save_offsets_host: list[int] | None = None,
        active_decoder_kv_floor: torch.Tensor | None = None,
        return_ce_loss: bool = False,
    ) -> _V41DecoderReplayPlan | None:
        """Build ``_V41DecoderReplayPlan(cut, kept_rows, replay_meta,
        dp_updates)`` or ``None``."""
        if v41_meta.q_seqlens.is_cuda and torch.cuda.is_current_stream_capturing():
            return None
        if not self._decoder_replay_supported(context):
            return None
        cut = self._decoder_replay_cut
        local_allowed = self._swa_modes(context, return_ce_loss)[1] == 'compact'
        dp_meta = getattr(context, 'dp_meta', None)
        if dp_meta is None:
            if not local_allowed:
                return None
            local = self._build_local_decoder_replay(
                context, v41_meta, safe_state_ids, batch_dim, num_tokens=num_tokens, save_offsets=save_offsets,
                save_offsets_host=save_offsets_host, active_decoder_kv_floor=active_decoder_kv_floor
            )
            if local is None:
                return None
            rows, replay_meta, _ = local
            return _V41DecoderReplayPlan(cut=cut, rows=rows, replay_meta=replay_meta, dp_updates=None)

        # Global decode guard (collective-safe: identical on all DP ranks, zero overhead on decode).
        global_decoding = (
            context.global_is_decoding()
            if hasattr(context, 'global_is_decoding')
            else bool(getattr(dp_meta, 'dp_is_decoding', v41_meta.is_decoding))
        )
        if global_decoding:
            return None

        if num_tokens is not None:
            local_full = int(num_tokens)
        elif v41_meta.sum_q_seqlen is not None:
            local_full = int(v41_meta.sum_q_seqlen)
        else:
            local_full = int(v41_meta.q_seqlens.sum().item())

        local = self._build_local_decoder_replay(
            context, v41_meta, safe_state_ids, batch_dim, num_tokens=num_tokens, save_offsets=save_offsets,
            save_offsets_host=save_offsets_host, active_decoder_kv_floor=active_decoder_kv_floor
        ) if local_allowed else None
        if local is not None:
            rows, replay_meta, local_kept = local
            local_wants = True
        else:
            rows = None
            replay_meta = None
            local_wants = False
            local_kept = local_full

        counts = getattr(dp_meta, 'dp_post_cut_num_tokens', None)
        if counts is not None:
            rank = torch_dist.get_rank() if torch_dist.is_initialized() else 0
            if not 0 <= rank < len(counts) or counts[rank] != local_kept:
                raise RuntimeError(f'DP replay mismatch on rank {rank}: kept {local_kept}, announced {counts}')
            updates = self._build_dp_replay_updates(dp_meta, local_kept, list(counts))
            return _V41DecoderReplayPlan(cut, rows, replay_meta, updates)

        cpu_pg, global_ws, my_rank = self._resolve_dp_replay_group()
        if cpu_pg is not None and global_ws > 1:
            attn_tp_ws, _ = get_tp_world_rank('attn')
            my_tp_ranks: tuple[int, ...] = ()
            if attn_tp_ws > 1:
                try:
                    attn_grp = get_dist_manager().current_context().attn_tp_group.gpu_group
                    my_tp_ranks = tuple(torch_dist.get_process_group_ranks(attn_grp))
                except Exception:
                    my_tp_ranks = ()
            gathered: list[tuple[Any, ...]] = [(False, 0, 0, ())] * global_ws
            torch_dist.all_gather_object(gathered, (local_wants, local_kept, local_full, my_tp_ranks), group=cpu_pg)
            # Within any attn_tp subgroup, all TP peers must agree before trimming; update every
            # rank in each disagreeing subgroup so DP token counts and any(...) stay consistent.
            if attn_tp_ws > 1:
                subgroups: list[tuple[int, ...]] = []
                seen_groups: set[tuple[int, ...]] = set()
                for entry in gathered:
                    if len(entry) >= 4 and entry[3]:
                        grp_key = tuple(entry[3])
                        if grp_key not in seen_groups:
                            seen_groups.add(grp_key)
                            subgroups.append(grp_key)
                if not subgroups and my_tp_ranks:
                    subgroups.append(my_tp_ranks)
                for tp_ranks in subgroups:
                    if (not all(gathered[r][0] for r in tp_ranks)
                            or len({gathered[r][1] for r in tp_ranks}) != 1):
                        if my_rank in tp_ranks:
                            local_wants = False
                            rows = None
                            replay_meta = None
                            local_kept = local_full
                        for r in tp_ranks:
                            r_full = int(gathered[r][2]) if len(gathered[r]) >= 3 else local_full
                            gathered[r] = (False, r_full, r_full, tp_ranks)
            if not any(entry[0] for entry in gathered):
                return None
            all_kept = [int(entry[1]) for entry in gathered]
        else:
            if not local_wants:
                return None
            all_kept = [local_kept]

        dp_updates = self._build_dp_replay_updates(dp_meta, local_kept, all_kept)
        return _V41DecoderReplayPlan(cut=cut, rows=rows, replay_meta=replay_meta, dp_updates=dp_updates)

    def _refresh_derived_weights(self, *, skip_children: bool = False) -> None:
        """Refresh cached derived buffers after initial load or online RL
        updates."""
        self._refresh_l0_hc_presum()
        if skip_children:
            for layer in self.layers:
                experts = layer.ffn.experts
                if experts._aborted_dirty or (getattr(experts.impl, 'requires_weight_repack', False)
                                              and experts.gate_up.weight.is_cuda and not experts.impl._repacked):
                    experts.update_weights()
            return
        for layer in self.layers:
            layer.update_weights()
            layer.ffn.gate.update_weights()
            projs: list[Any] = [
                layer.attn.wq_a_wkv,
                layer.attn.wq_b,
                layer.attn.wo_a,
                layer.attn.wo_b,
                layer.ffn.shared_experts.w13,
                layer.ffn.shared_experts.w2,
            ]
            if layer.attn.indexer is not None:
                projs.append(layer.attn.indexer.wq_b)
            if layer.engram is not None:
                projs.append(layer.engram.wkv)
            for proj in projs:
                updater = getattr(proj, 'update_weights', None)
                if updater is not None:
                    updater()
            if layer.ffn.experts.gate_up.weight.device.type != 'meta':
                layer.ffn.experts.update_weights()
            if layer.attn.compressor is not None:
                layer.attn.compressor.update_weights()

    def update_weights(self):
        # The generic loader visits the root before children can commit and clear dirty masks.
        """Finalize loaded or updated weights and repack quantized kernels."""
        self._record_dirty_experts()
        if self._in_online_weight_update:
            self._sync_distributed_capabilities()
        if getattr(self.config, 'tie_word_embeddings', False):
            if isinstance(self.head, ParallelLMHead):
                self.head.tie_weights(self.embed)
            else:
                self.head.weight = self.embed.weight
        # Child modules are visited individually by model_weight_loader.process_weights_after_loading;
        # avoid re-running their update_weights() here (standalone process_weights_after_loading()
        # still refreshes all children when _updated_since_load is False).
        self._refresh_l0_hc_presum()
        pending_initial_check = bool(self._loaded_checkpoint_keys) and not self._has_completed_initial_load
        if (
            not self._in_online_weight_update
            and not self._online_update_aborted
            and not getattr(self, '_requires_full_reload', False)
            and not self._load_buffers
            and not pending_initial_check
            and (len(self.layers) == 0 or self.layers[0].hc_attn_fn.device.type != 'meta')
        ):
            self._weights_materialized = True

    def on_sleep(self, level: int = 1) -> None:
        """Clear graphs and offload auxiliary model state on engine sleep."""
        self._clear_replay_tail_graphs()
        self.clear_spec_cudagraph_state()
        if level >= 1:
            self._l0_hc_attn_fn_sum = self._l0_hc_attn_fn_sum_hilo = None
            if isinstance(self.head, ParallelLMHead):
                self.head.release_gather_workspace()
            self._reset_decoder_floors()
        if level >= 1 and (self._in_online_weight_update or self._load_buffers):
            self.abort_weight_update(force=False)
        if level >= 2:
            self._reset_online_update()
            if any(p.device.type == 'meta' for p in self.parameters()):
                self._weights_materialized = False
            self._load_buffers.clear()
            self._auto_quantized_scale_keys.clear()
            self._in_online_weight_update = False
            self._initial_load_completed_this_update = False
        if self.vision is not None:
            self.vision.clear_cache()
        for layer in self.layers:
            if isinstance(layer.attn.wo_a, V41GroupedWoA):
                layer.attn.wo_a.on_sleep(level)
            if layer.engram is not None:
                layer.engram.on_sleep(level)
        if level >= 1:
            for owner in self._iter_unique_moe_workspace_owners():
                release_ws = getattr(owner, 'release_workspaces', None)
                if callable(release_ws):
                    release_ws()
                if hasattr(owner, 'restore_workspaces'):
                    owner._defer_workspace_restore = True

    def on_wakeup_local(self) -> None:
        """Restore pure-local offloaded model state with zero distributed
        collectives."""
        self._reset_decoder_floors()
        self._clear_replay_tail_graphs()
        self.clear_spec_cudagraph_state()
        if self._l0_hc_attn_fn_sum is None:
            self._refresh_l0_hc_presum()
        for layer in self.layers:
            if layer.hc_attn_fn.is_cuda and layer._hc_hilo_needs_refresh:
                layer._refresh_hc_hilo()
            if isinstance(layer.attn.wo_a, V41GroupedWoA):
                layer.attn.wo_a.on_wakeup()
            if layer.engram is not None:
                local_wake = getattr(layer.engram, 'on_wakeup_local', None)
                if callable(local_wake):
                    local_wake()

    def on_wakeup_sync(self) -> None:
        """Restore collective-dependent wakeup state and synchronize
        distributed capabilities."""
        if isinstance(self.head, ParallelLMHead):
            self.head.prepare_gather_workspace()
        for layer in self.layers:
            if layer.engram is not None:
                sync_wake = getattr(layer.engram, 'on_wakeup_sync', None)
                if callable(sync_wake):
                    sync_wake()
                elif not callable(getattr(layer.engram, 'on_wakeup_local', None)):
                    layer.engram.on_wakeup()
        for owner in self._iter_unique_moe_workspace_owners():
            if hasattr(owner, '_defer_workspace_restore'):
                owner._defer_workspace_restore = False
            restore_ws = getattr(owner, 'restore_workspaces', None)
            if callable(restore_ws):
                restore_ws()
        self._sync_distributed_capabilities()

    def on_wakeup(self) -> None:
        """Restore offloaded model state and reset transient floors on engine
        wakeup."""
        self.on_wakeup_local()
        self.on_wakeup_sync()

    def on_release(self) -> None:
        """Hard-release model resources including persistent CPU /dev/shm
        Engram mappings."""
        self._reset_decoder_floors()
        self._reset_online_update()
        self._clear_replay_tail_graphs()
        self.clear_spec_cudagraph_state()
        if isinstance(self.head, ParallelLMHead):
            self.head.release_gather_workspace()
        self._weights_materialized = False
        self._load_buffers.clear()
        self._auto_quantized_scale_keys.clear()
        self._in_online_weight_update = False
        self._initial_load_completed_this_update = False
        if self.vision is not None:
            self.vision.clear_cache()
        for layer in self.layers:
            if isinstance(layer.attn.wo_a, V41GroupedWoA):
                layer.attn.wo_a.on_release()
            if layer.engram is not None:
                on_rel = getattr(layer.engram, 'on_release', None)
                if on_rel is not None:
                    on_rel()
                else:
                    layer.engram.on_sleep(2)
        for owner in self._iter_unique_moe_workspace_owners():
            release_ws = getattr(owner, 'release_workspaces', None)
            if callable(release_ws):
                release_ws()
            if hasattr(owner, '_defer_workspace_restore'):
                owner._defer_workspace_restore = False
        clear_persistent_engram_shm_cache()

    @staticmethod
    def _has_multimodal_values(input_multimodals: Any) -> bool:
        """Return whether input_multimodals carries any non-empty visual
        payloads."""
        return bool(input_multimodals) and any(
            bool(v)
            for item in input_multimodals
            if item
            for v in (item.values() if isinstance(item, dict) else (item,))
        )

    @staticmethod
    def _reject_image_inputs(
        context: StepContext,
        kwargs: Mapping[str, Any],
        vision_items: Any = None,
        image_mask: torch.Tensor | None = None,
    ) -> None:
        """Raise NotImplementedError when image inputs are passed to text-only
        runs."""
        if vision_items is not None or image_mask is not None:
            raise NotImplementedError('DeepSeek-V4.1 vision/image inputs are not supported in text-only mode.')
        for key in ('pixel_values', 'images', 'vision_groups', 'grid_thw', 'image_grid_thw'):
            val = kwargs.get(key)
            if val is not None and (not isinstance(val, (list, tuple)) or len(val) > 0):
                raise NotImplementedError('DeepSeek-V4.1 vision/image inputs are not supported in text-only mode.')
        if context is None:
            return
        if getattr(context, 'is_chunk_multimodal', False):
            raise NotImplementedError('DeepSeek-V4.1 vision/image inputs are not supported in text-only mode.')
        if DeepseekV41ForCausalLM._has_multimodal_values(getattr(context, 'input_multimodals', None)):
            raise NotImplementedError('DeepSeek-V4.1 vision/image inputs are not supported in text-only mode.')
        vis = getattr(context, 'vision_inputs', None)
        if vis is not None:
            if DeepseekV41ForCausalLM._has_multimodal_values(vis.input_multimodals) or (
                vis.input_embeddings and any(bool(item) for item in vis.input_embeddings)
            ):
                raise NotImplementedError('DeepSeek-V4.1 vision/image inputs are not supported in text-only mode.')

    @staticmethod
    def _extract_vision_items(
        context: StepContext | None,
        q_seqlens: torch.Tensor | None,
        start_pos: torch.Tensor | None,
    ) -> list[_V41VisionSpan] | None:
        """Resolve per-chunk overlapping image slices (supports mid-image
        chunked prefill)."""
        if context is None:
            return None
        input_multimodals = getattr(context, 'input_multimodals', None)
        if not DeepseekV41ForCausalLM._has_multimodal_values(input_multimodals):
            return None
        if q_seqlens is None or start_pos is None:
            raise ValueError('DeepSeek-V4.1 multimodal prefill requires q_seqlens and start_pos.')

        q_lens = (_host_lengths(getattr(context, 'swa_q_lengths', None))
                  or _host_lengths(getattr(getattr(context, 'prefill_layout', None), 'lengths', None))
                  or _host_lengths(q_seqlens))
        if q_lens is None:
            q_lens = [int(v) for v in q_seqlens.reshape(-1).tolist()]
        starts = (_host_lengths(getattr(context, 'swa_start_pos', None))
                  or _host_lengths(start_pos))
        if starts is None:
            starts = [int(v) for v in start_pos.reshape(-1).tolist()]
        spans: list[_V41VisionSpan] = []
        cursor = 0
        for req_mm, q_len, hist_len in zip(input_multimodals, q_lens, starts):
            if req_mm:
                unsupported = [k for k, v in req_mm.items() if k != 'image' and v]
                if unsupported:
                    raise NotImplementedError(
                        f'DeepSeek-V4.1 only supports image inputs, got {sorted(unsupported)}.'
                    )
                req_end = hist_len + q_len
                for mm in req_mm.get('image', ()):
                    mm_end = mm.start if mm.end is None else mm.end
                    ov_start = max(int(mm.start), hist_len)
                    ov_end = min(int(mm_end), req_end)
                    if ov_start >= ov_end:
                        continue
                    meta = mm.meta or {}
                    grid_thw = getattr(mm, 'image_grid_thw_host', None)
                    if grid_thw is None:
                        grid_thw = meta.get('image_grid_thw_host')
                    if grid_thw is None:
                        grid_thw = meta['image_grid_thw'].reshape(-1).tolist()
                    n_h, n_w = int(grid_thw[1]), int(grid_thw[2])
                    spans.append(
                        _V41VisionSpan(
                            pixel_values=mm.data,
                            n_h=n_h,
                            n_w=n_w,
                            token_types=meta['token_types'],
                            span_lo=ov_start - int(mm.start),
                            span_hi=ov_end - int(mm.start),
                            dst_lo=cursor + (ov_start - hist_len),
                            dst_hi=cursor + (ov_end - hist_len),
                        )
                    )
            cursor += q_len
        return spans or None

    @staticmethod
    def _build_image_mask(
        total_tokens: int,
        vision_items: list[_V41VisionSpan],
        device: torch.device,
    ) -> torch.Tensor:
        """Construct a boolean token mask identifying visual token
        positions."""
        mask = torch.zeros((1, total_tokens), dtype=torch.bool, device=device)
        for item in vision_items:
            types_slice = item.token_types[item.span_lo:item.span_hi].to(device=device)
            mask[0, item.dst_lo:item.dst_hi] = types_slice >= 0
        return mask

    def _apply_vision_embeddings(
        self,
        h_emb: torch.Tensor,
        vision_items: list[_V41VisionSpan],
    ) -> torch.Tensor:
        """Encode visual spans and scatter image embeddings into token
        embeddings."""
        if h_emb.size(0) != 1:
            raise ValueError(f'DeepSeek-V4.1 multimodal prefill expects packed batch dim 1, got {tuple(h_emb.shape)}.')
        assert (
            self.vision is not None
            and self.aligner is not None
            and self.image_start is not None
            and self.image_end is not None
            and self.image_newline is not None
        )
        device = h_emb.device
        dtype = h_emb.dtype
        align_dtype = self.aligner.w1.weight.dtype
        for item in vision_items:
            feats = self.vision(item.pixel_values.to(device=device), item.n_h, item.n_w)
            if feats.dtype != align_dtype:
                feats = feats.to(dtype=align_dtype)
            aligned = self.aligner(feats, item.n_h, item.n_w)
            span = build_image_span_embeddings(
                aligned,
                item.token_types,
                self.image_start,
                self.image_end,
                self.image_newline,
                out_dtype=dtype,
            )
            h_emb[0, item.dst_lo:item.dst_hi] = span[item.span_lo:item.span_hi]
        return h_emb

    def _compute_rotary_pair(
        self,
        rotary_emb: nn.Module,
        rope_ref: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute cosine, sine, and negated sine rotary embeddings for
        positions."""
        half = self.args.rope_head_dim // 2
        cos, sin = rotary_emb(rope_ref, position_ids)
        return cos[0, :, :half].contiguous(), sin[0, :, :half].contiguous()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        position_ids: torch.Tensor,
        past_key_values: list | None = None,
        attn_metadata: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        state_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Execute the full DeepSeek-V4.1 forward pass across encoder and
        decoder."""
        self._assert_weights_ready_for_inference()
        if state_ids is None:
            raise RuntimeError('DeepSeek-V4.1 requires state_ids to provide stable cache slots.')

        context = self.ctx_mgr.current_context()
        kwargs.pop('cudagraph_block_bucket', None)
        return_ce_loss = bool(kwargs.pop('return_ce_loss', False))
        vision_items: list[_V41VisionSpan] | None = kwargs.pop('vision_items', None)
        image_mask: torch.Tensor | None = kwargs.pop('image_mask', None)
        if not self.has_vision:
            self._reject_image_inputs(context, kwargs, vision_items=vision_items, image_mask=image_mask)
        else:
            for key in ('pixel_values', 'images', 'vision_groups', 'grid_thw', 'image_grid_thw'):
                val = kwargs.get(key)
                if val is not None and (not isinstance(val, (list, tuple)) or len(val) > 0):
                    raise NotImplementedError(
                        f'DeepSeek-V4.1 expects multimodal payloads via StepContext.input_multimodals, not {key!r}.'
                    )

        caches = V4Caches(
            named_state_caches=context.named_state_caches,
            block_caches=context.block_caches,
        )

        ring_capacity = None
        named = caches.named_state_caches
        if named is not None and self.args.window_size > 0 and (
            not isinstance(named, Mapping) or V41_WINDOW_KV_CACHE_NAME in named
        ):
            ring_capacity = caches.state_cache(V41_WINDOW_KV_CACHE_NAME, 0).size(1)
        safe_state_ids = state_ids.to(torch.long)
        num_tokens_chk = (
            input_ids.numel()
            if input_ids is not None
            else (inputs_embeds.size(0) * inputs_embeds.size(1) if inputs_embeds is not None else 0)
        )
        encoder_mode, decoder_mode = self._swa_modes(context, return_ce_loss)
        saved_ctx_input_ids = None
        if (
            context is not None
            and input_ids is not None
            and getattr(context, 'input_ids', None) is not None
            and context.input_ids.numel() != input_ids.numel()
        ):
            saved_ctx_input_ids = context.input_ids
            context.input_ids = input_ids
        try:
            v41_meta = self._attn_metadata_cls.from_step_context(
                attn_metadata, context, window_size=self.args.window_size, slot=safe_state_ids,
                ring_storage_capacity=ring_capacity,
                total_tokens=num_tokens_chk if not context.is_decoding else None,
                force_exact_swa=not context.is_decoding and encoder_mode == decoder_mode == 'off',
            )
        finally:
            if saved_ctx_input_ids is not None:
                context.input_ids = saved_ctx_input_ids
        cache_cfg = None if context is None else getattr(context, 'cache_config', None)
        # Only a restore can lack the preceding ratio-2 half pair. Live
        # continuations retain it, including when a new turn starts odd.
        if (self._has_r2_layers and not v41_meta.is_decoding and not getattr(context, 'is_dummy', False)
                and getattr(context, 'is_first_chunk', False)
                and (v41_meta.write_floor is not None or v41_meta.kv_floor is not None)
                and getattr(context, 'swa_q_lengths', None) is None
                and not (v41_meta.start_pos.is_cuda and torch.cuda.is_current_stream_capturing())):
            # InputsMaker checks serving rows individually before H2D.
            if v41_meta.start_pos.numel() == 1 and v41_meta.sum_kv_seqlen is not None:
                if (v41_meta.sum_kv_seqlen - num_tokens_chk) & 1:
                    restored = any(
                        floor is not None and bool((floor > 0).any().item())
                        for floor in (v41_meta.kv_floor, v41_meta.write_floor)
                    )
                    if restored:
                        raise ValueError('Ratio-2 prefix restore requires even start_pos.')
            else:
                restored = torch.zeros_like(v41_meta.start_pos, dtype=torch.bool)
                for floor in (v41_meta.kv_floor, v41_meta.write_floor):
                    if floor is not None:
                        restored |= floor > 0
                if v41_meta.start_pos.is_cuda:
                    torch._assert_async((~restored | ((v41_meta.start_pos & 1) == 0)).all(),
                                        'Ratio-2 prefix restore requires even start_pos.')
                elif bool((restored & ((v41_meta.start_pos & 1) != 0)).any().item()):
                    raise ValueError('Ratio-2 prefix restore requires even start_pos.')
        if not self._are_weights_materialized() and not (context is not None and getattr(context, 'is_dummy', False)):
            raise RuntimeError(
                'DeepSeek-V4.1 weights are not materialized/finalized; complete weight loading '
                'and call process_weights_after_loading() before non-dummy forward().'
            )

        # Auto-snapshot mutable V4.1 states before multi-token speculative decode verify
        # so ModelAgent._commit_model_spec_state(named_state_caches, state_offsets, ...)
        # can roll back rejected suffix rows atomically (eager or CUDA-graph captured).
        verify = v41_meta.decode_part or v41_meta
        if (
            verify.is_decoding
            and (verify.max_q_seqlen or 1) > 1
            and context is not None
            and context.named_state_caches is not None
        ):
            is_cap = safe_state_ids.is_cuda and torch.cuda.is_current_stream_capturing()
            spec_tx = self.snapshot_spec_state(
                context.named_state_caches,
                safe_state_ids[:verify.q_seqlens.numel()],
                history_lengths=verify.start_pos,
                seq_length=verify.q_seqlens,
                max_q_seqlen=int(verify.max_q_seqlen),
                cu_q_seqlens=verify.cu_q_seqlens,
                total_tokens=verify.sum_q_seqlen,
            )
            verify.spec_tx = spec_tx
            if is_cap:
                if input_ids is not None:
                    self._graph_spec_txs[int(input_ids.data_ptr())] = (spec_tx, input_ids)
            else:
                self._pending_spec_tx = spec_tx
                self._pending_spec_verify_input_ids = (input_ids[:, :verify.sum_q_seqlen]
                                                       if input_ids is not None else None)
                self._expect_spec_tx = True

        if (
            self.has_vision
            and vision_items is None
            and context is not None
            and self._has_multimodal_values(context.input_multimodals)
        ):
            vision_items = self._extract_vision_items(context, context.q_seqlens, v41_meta.start_pos)

        ext_embeddings = None
        if self.has_vision and context is not None:
            cand_emb = getattr(context, 'input_embeddings', None)
            if cand_emb is not None and len(cand_emb) > 0:
                if vision_items is not None:
                    raise ValueError('DeepSeek-V4.1 image payloads cannot be mixed with external input_embeddings.')
                ext_embeddings = cand_emb

        if vision_items is not None:
            if v41_meta.is_decoding:
                raise ValueError('DeepSeek-V4.1 image payloads must not be replayed during decode.')
            if inputs_embeds is not None:
                raise ValueError('DeepSeek-V4.1 image inputs cannot be combined with precomputed inputs_embeds.')
            if input_ids is None:
                raise ValueError('DeepSeek-V4.1 image inputs require input_ids.')
            image_mask = self._build_image_mask(
                input_ids.size(0) * input_ids.size(1), vision_items, input_ids.device
            )
        elif ext_embeddings is not None:
            emb_idx = context.input_embedding_indexing
            if emb_idx is None:
                raise ValueError('DeepSeek-V4.1 external input_embeddings require input_embedding_indexing.')
            if image_mask is None:
                ref_shape = inputs_embeds.shape[:2] if inputs_embeds is not None else input_ids.shape[:2]
                image_mask = torch.zeros(ref_shape, dtype=torch.bool, device=position_ids.device)
                image_mask[:, emb_idx] = True
        elif image_mask is not None:
            image_mask = image_mask.to(device=position_ids.device, dtype=torch.bool)

        save_offsets_host = None
        save_dst_slots: torch.Tensor | None = None
        save_offsets: torch.Tensor | None = None
        save_abs_steps: torch.Tensor | None = None
        if (
            context is not None
            and not v41_meta.is_decoding
            and not getattr(context, 'is_dummy', False)
            and getattr(context, 'state_save_dst_slots', None) is not None
            and getattr(context, 'state_save_offsets', None) is not None
        ):
            save_offsets_host = _host_lengths(getattr(context, 'swa_save_offsets', None))
            if save_offsets_host is None:
                save_offsets_host = _host_lengths(getattr(context, 'state_save_offsets_host', None))
            if save_offsets_host is None:
                save_offsets_host = _host_lengths(context.state_save_offsets)
            save_dst_slots = context.state_save_dst_slots.to(device=safe_state_ids.device, dtype=torch.long)
            save_offsets = context.state_save_offsets.to(device=safe_state_ids.device, dtype=torch.long)
            save_abs_steps = torch.where(
                (save_dst_slots >= 0) & (save_offsets > 0),
                v41_meta.start_pos + save_offsets,
                torch.zeros_like(save_offsets),
            )

        engram_hashes = None
        engram_prefetched: dict[int, _EngramPrefetch] = {}
        # Clearing the split projections selects the full reference prefill path.
        reference_prefill = (not v41_meta.is_decoding and num_tokens_chk > 128 and self.args.dim == 5120
                             and self._l0_hc_attn_fn_sum is None and len(self.layers) > 0
                             and self.layers[0]._hc_attn_fn_hi is None and self.layers[0]._hc_ffn_fn_hi is None)
        deterministic_engram = self.enable_deterministic or reference_prefill
        if self.engram_layout is not None:
            if self.engram_hasher is None:
                model_path = self._resolve_model_path()
                if not _has_tokenizer_json(model_path):
                    raise RuntimeError(
                        'DeepSeek-V4.1 Engram requires tokenizer.json via config._model_path or load_external_weights.'
                    )
                self._init_engram_hasher(model_path, device=position_ids.device)
            if input_ids is None:
                raise ValueError('DeepSeek-V4.1 with Engram requires input_ids alongside inputs_embeds.')
            history_cache = caches.state_cache(V41_ENGRAM_HISTORY_CACHE_NAME, 0)
            history_lengths = v41_meta.start_pos
            if not v41_meta.is_decoding and getattr(context, 'engram_prefix_ids', None) is not None:
                seed_kwargs = {'num_decode_seqs': v41_meta.num_decode_seqs} if v41_meta.num_decode_seqs else {}
                self.engram_hasher.seed_history_from_prefix(
                    history_cache, safe_state_ids, context.engram_prefix_ids, context.engram_prefix_len,
                    getattr(context, 'engram_prefix_image_mask', None), **seed_kwargs,
                )
            engram_hashes = self.engram_hasher(
                input_ids,
                context.q_seqlens,
                history_lengths,
                safe_state_ids,
                history_cache,
                image_mask=image_mask,
                deterministic=deterministic_engram,
            )
            if save_dst_slots is not None and save_offsets is not None and self.engram_hasher.hist_width > 0:
                ids_1d = input_ids.reshape(-1)
                if ids_1d.numel() > 0:
                    token_map = (
                        self.engram_hasher.token_map
                        if self.engram_hasher.token_map.device == ids_1d.device
                        else self.engram_hasher.token_map.to(ids_1d.device)
                    )
                    safe_ids = ids_1d.to(torch.long).clamp(0, self.engram_hasher.vocab_size - 1)
                    compressed = token_map.index_select(0, safe_ids)
                    if image_mask is not None:
                        compressed = torch.where(
                            image_mask.reshape(ids_1d.numel()).bool(), self.engram_hasher.DEAD, compressed
                        )
                    save_cu_ends = v41_meta.cu_q_seqlens[:-1].to(torch.long) + save_offsets
                    self._engram_ops.update_history_cache(
                        history_cache,
                        compressed,
                        save_offsets,
                        history_lengths,
                        save_cu_ends,
                        save_dst_slots,
                    )

        if inputs_embeds is not None:
            h_emb = inputs_embeds
        else:
            if input_ids is None:
                raise ValueError('Either input_ids or inputs_embeds must be provided.')
            h_emb = self.embed(input_ids)
        if vision_items is not None:
            h_emb = self._apply_vision_embeddings(h_emb, vision_items)
        elif ext_embeddings is not None:
            h_emb[:, context.input_embedding_indexing, :] = ext_embeddings.to(device=h_emb.device, dtype=h_emb.dtype)

        num_tokens = h_emb.size(0) * h_emb.size(1)
        rope_ref = torch.empty(0, dtype=torch.float32, device=h_emb.device)
        cos_plain, sin_plain = self._compute_rotary_pair(self.rotary_emb_plain, rope_ref, position_ids)
        rotary_pos_emb_plain = (cos_plain, sin_plain, -sin_plain)

        cos_comp, sin_comp = self._compute_rotary_pair(self.rotary_emb_compress, rope_ref, position_ids)
        rotary_pos_emb_compress = (cos_comp, sin_comp, -sin_comp)

        compress_pos_emb: dict[int, tuple[torch.Tensor, torch.Tensor]] = {1: (cos_comp, sin_comp)}
        if self._has_r2_layers:
            cidx_r2 = (position_ids // 2) * 2
            compress_pos_emb[2] = self._compute_rotary_pair(self.rotary_emb_compress, rope_ref, cidx_r2)

        all_routed_experts = None
        if self.enable_return_routed_experts:
            all_routed_experts = position_ids.new_full(
                (num_tokens, self.args.n_layers, self.args.n_activated_experts),
                torch.iinfo(torch.uint16).max,
                dtype=torch.uint16,
            )

        args = self.args
        use_fused_mhc = (
            not self.enable_deterministic and not reference_prefill
            and self.dtype == torch.bfloat16
            and self._hc_impl.can_use_shifted_mhc(
                num_tokens, args.hc_mult, args.dim, args.hc_sinkhorn_iters, h_emb.dtype, h_emb.device
            )
        )
        l0_fn_sum = self._l0_hc_attn_fn_sum
        use_l0_presum = (
            not self.enable_deterministic
            and num_tokens > 0
            and l0_fn_sum is not None
            and len(self.layers) > 0
            and self.layers[0].engram is None
            and h_emb.is_cuda
            and l0_fn_sum.device == h_emb.device
        )

        active_floor = self._active_decoder_floor(context, v41_meta, safe_state_ids)
        replay_context = context
        # The engine dummy carries a zero adapter-ID tensor even on adapter-free
        # models. Build a separate synthetic plan only for startup capture.
        if (self._prepare_replay_graphs and getattr(context, 'is_dummy', False)
                and _has_lora(context) and not any(_layer_has_lora(layer) for layer in self.layers)):
            from copy import copy
            replay_context = copy(context)
            replay_context.local_adapter_ids = None
        replay_plan = self._build_decoder_replay_plan(
            replay_context,
            v41_meta,
            safe_state_ids,
            h_emb.size(0),
            num_tokens=num_tokens,
            save_offsets=save_offsets,
            save_offsets_host=save_offsets_host,
            active_decoder_kv_floor=active_floor,
            return_ce_loss=return_ce_loss,
        )
        replay_cut: int | None = None
        replay_rows: torch.Tensor | None = None
        replay_meta: V41AttentionMetadata | None = None
        replay_dp_updates: _V41DPReplayUpdates | None = None
        if replay_plan is not None:
            replay_cut, replay_rows, replay_meta, replay_dp_updates = replay_plan

        compact_kv = encoder_mode == 'compact' and v41_meta.write_floor is not None
        compact_tail = (decoder_mode == 'compact' and getattr(cache_cfg, 'decoder_swa_bounded_replay', None)
                        and (v41_meta.max_kv_seqlen or 0) > args.window_size)
        skip_lengths = getattr(context, 'swa_skip_lengths', None)
        decoder_start = getattr(context, 'swa_decoder_start', None)
        # Keep the full hidden batch for decoder mask/off. Only the source
        # projection may be shortened independently of the decoder row plan.
        full_cut = (replay_rows is None and not v41_meta.is_decoding and not getattr(context, 'is_dummy', False)
                    and (compact_kv or decoder_mode == 'mask' or compact_tail or decoder_start is not None)
                    and self._can_use_decoder_replay())
        if full_cut:
            replay_cut = self._decoder_replay_cut

        aux_layers = self._get_target_aux_layers()
        # Use the same adapter-free dummy context for the TP dispatch gates.
        sp = self._prefill_sp(replay_context, v41_meta, h_emb, replay_cut, aux_layers, all_routed_experts,
                              reference_prefill, use_fused_mhc)
        full_image_mask = image_mask
        if sp is not None:
            h_emb = sp.shard(h_emb[0]).unsqueeze(0)
            if engram_hashes is not None:
                engram_hashes = sp.shard(engram_hashes)
            if image_mask is not None:
                full_image_mask = image_mask.reshape(1, num_tokens)
                image_mask = sp.shard(full_image_mask[0]).unsqueeze(0)
        aux_layer_set = frozenset(aux_layers)
        aux_hidden_by_layer: dict[int, torch.Tensor] = {}

        # Deferred (sublayer_out, residual, prev_pre, prev_post, prev_comb) fused into
        # the next interior boundary when shifted_mhc_post_proj_norm is active.
        pending_post: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        shared_state = V41SharedStepState(
            allow_tp_shard=not _has_lora(replay_context),
            internal_save_dst_slots=save_dst_slots,
            internal_save_offsets=save_offsets,
            internal_win_save=(
                _build_internal_window_save(v41_meta, save_dst_slots, save_abs_steps, args.window_size)
                if save_dst_slots is not None and save_abs_steps is not None
                else None
            ),
        )
        if not v41_meta.is_decoding and getattr(context, 'swa_attach_pos', None) is not None:
            replica = getattr(context, 'swa_replica_buf', None)
            if replica is not None:
                shared_state.replica_buf = replica
                if getattr(context, 'swa_seed_replica', False):
                    window = caches.named_state_caches[V41_WINDOW_KV_CACHE_NAME]
                    self._attn_impl.copy_ring_to_replica_fp8(
                        window, replica, safe_state_ids, safe_state_ids, context.swa_seed_pos,
                        num_layers=replica.size(1), end_pos=v41_meta.start_pos)
                shared_state.replica_save = _build_internal_window_save(
                    v41_meta.prefill_part or v41_meta, safe_state_ids[v41_meta.num_decode_seqs:],
                    context.swa_attach_pos[v41_meta.num_decode_seqs:], V41_REPLICA_ROWS, replica=True)
        saved_dp_meta: dict[str, Any] | None = None
        saved_valid_count = getattr(context, 'moe_valid_token_count', None)
        original_slots = safe_state_ids
        original_kv = v41_meta.kv_seqlens
        placeholder = replay_meta is not None and replay_meta.replay_placeholder
        write_window = True
        tail_completed = False
        tail_aux_cat: torch.Tensor | None = None
        try:
            if (engram_hashes is not None and not deterministic_engram and not _has_lora(context)
                    and not any(layer.engram is not None and _has_lora(None, layer.engram.wkv)
                                for layer in self.layers)):
                engram_prefetched = self._launch_engram_prefetch(
                    engram_hashes, out_dtype=h_emb.dtype, num_tokens=h_emb.size(1), is_decoding=v41_meta.is_decoding)
            h = h_emb.unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
            l0_attn_mixes: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            l0_attn_in: torch.Tensor | None = None
            pre_mix: torch.Tensor | None = None
            if use_l0_presum:
                assert l0_fn_sum is not None
                l0 = self.layers[0]
                l0_attn_mixes = self._hc_impl.l0_hc_mixes(
                    h_emb,
                    l0_fn_sum,
                    l0.hc_attn_scale,
                    l0.hc_attn_base,
                    rms_norm_eps=args.norm_eps,
                    hc_eps=args.hc_eps,
                    hc_mult=args.hc_mult,
                    sinkhorn_iters=args.hc_sinkhorn_iters,
                    hc_fn_sum_hilo=self._l0_hc_attn_fn_sum_hilo,
                )
                l0_attn_in = l0.attn_norm(h_emb)
            else:
                pre_mix = h.new_zeros(h.size(0), h.size(1), args.hc_mult, dtype=torch.float32)
                pre_mix[..., 0] = 1.0

            for lid, layer in enumerate(self.layers):
                if layer.engram is not None:
                    assert engram_hashes is not None
                    if pending_post is not None:
                        sub_out, prev_res, prev_pre, prev_post, prev_comb = pending_post
                        h = layer.hc_prepost.post_expand(sub_out, prev_res, prev_post, prev_comb)
                        pre_mix = prev_pre
                        pending_post = None
                    pf = engram_prefetched.pop(layer.layer_id, None)
                    data = pf.consume(torch.cuda.current_stream(h.device)) if pf is not None else None
                    h = layer.engram(
                        h,
                        engram_hashes[:, layer.engram.layer_hash_index, :],
                        image_mask=image_mask,
                        prefetched=data if pf is not None and not pf.is_kv else None,
                        prefetched_kv=data if pf is not None and pf.is_kv else None,
                        deterministic=deterministic_engram,
                    )
                    del pf, data

                skip_kv_write = False
                pre_attn_in: torch.Tensor | None = None
                inv_attn = None
                prefill_fusion = layer.use_prefill_fusion(h, v41_meta)
                # The cut needs a full-length normalized input for its KV write.
                # Other aux layers can emit their mean and RMS in the same launch.
                if not use_fused_mhc and pending_post is not None and (lid not in aux_layer_set or lid == replay_cut):
                    sub_out, prev_res, pre_mix, prev_post, prev_comb = pending_post
                    if prefill_fusion:
                        h, pre_attn_in, inv_attn = self._hc_impl.hc_post_expand_rms_norm(
                            sub_out, prev_res, prev_post, prev_comb, pre_mix, layer.attn_norm.weight, args.norm_eps,
                            return_inv_rms=True)
                    else:
                        h = layer.hc_prepost.post_expand(sub_out, prev_res, prev_post, prev_comb)
                    pending_post = None
                if (active_floor is not None and lid == self._decoder_replay_cut
                        and replay_rows is None and not full_cut):
                    v41_meta = self._with_prompt_floor(v41_meta, safe_state_ids, active_floor)
                if replay_cut is not None and lid == replay_cut:
                    if replay_dp_updates is not None:
                        saved_dp_meta = self._apply_dp_replay_updates(replay_dp_updates)
                    if replay_dp_updates is not None or placeholder:
                        valid = 0 if placeholder or context.is_dummy else (
                            replay_rows.numel() if replay_rows is not None else num_tokens)
                        context.moe_valid_token_count = safe_state_ids.new_full((), valid, dtype=torch.int32)
                    if replay_rows is not None or full_cut:
                        if pending_post is not None:
                            sub_out, prev_res, prev_pre, prev_post, prev_comb = pending_post
                            h = layer.hc_prepost.post_expand(sub_out, prev_res, prev_post, prev_comb)
                            pre_mix = prev_pre
                            pending_post = None
                        assert pre_mix is not None
                        attn_in_full = pre_attn_in
                        if attn_in_full is None:
                            attn_in_full = layer.attn_norm(layer.hc_prepost.pre_reduce(h, pre_mix, h.dtype))
                        if sp is not None:
                            attn_in_full = sp.gather(attn_in_full[0]).unsqueeze(0)
                        self._write_cut_kv(layer.attn, attn_in_full, caches, v41_meta, compress_pos_emb[1],
                                           shared_state, safe_state_ids, compact_kv, skip_lengths)
                        skip_kv_write = True
                        pre_attn_in = attn_in_full
                        if replay_rows is None and (
                                decoder_mode != 'off' or decoder_start is not None or active_floor is not None):
                            # A hot hit restores encoder layers only. Even with truncation
                            # off, decoder rows preceding the restore have no live storage.
                            floor = decoder_start
                            if decoder_mode != 'off':
                                tail = (v41_meta.kv_seqlens.long() - args.window_size).clamp_min(0)
                                floor = tail if floor is None else torch.maximum(tail, floor)
                            if active_floor is not None:
                                floor = active_floor if floor is None else torch.maximum(active_floor, floor)
                            v41_meta = self._with_prompt_floor(v41_meta, safe_state_ids, floor)
                    if replay_rows is not None:
                        assert replay_meta is not None
                        pre_attn_in = attn_in_full.index_select(1, replay_rows).contiguous()
                        if sp is not None:
                            h = sp.replay_rows(h, replay_rows)
                            pre_mix = sp.replay_rows(pre_mix, replay_rows)
                            inv_attn = None  # local indices no longer apply to the replicated tail
                            image_mask = full_image_mask
                            sp = None
                        else:
                            h = h.index_select(1, replay_rows).contiguous()
                            if inv_attn is not None:
                                inv_attn = inv_attn.index_select(0, replay_rows)
                            pre_mix = pre_mix.index_select(1, replay_rows).contiguous()
                        if image_mask is not None:
                            image_mask = image_mask.index_select(1, replay_rows).contiguous()
                        cos_p, sin_p, neg_sin_p = rotary_pos_emb_plain
                        rotary_pos_emb_plain = (
                            cos_p.index_select(0, replay_rows).contiguous(),
                            sin_p.index_select(0, replay_rows).contiguous(),
                            neg_sin_p.index_select(0, replay_rows).contiguous(),
                        )
                        cos_c, sin_c, neg_sin_c = rotary_pos_emb_compress
                        cos_c = cos_c.index_select(0, replay_rows).contiguous()
                        sin_c = sin_c.index_select(0, replay_rows).contiguous()
                        neg_sin_c = neg_sin_c.index_select(0, replay_rows).contiguous()
                        rotary_pos_emb_compress = (cos_c, sin_c, neg_sin_c)
                        compress_pos_emb[1] = (cos_c, sin_c)
                        v41_meta = replay_meta
                        if replay_meta.replay_slots is not None:
                            safe_state_ids = replay_meta.replay_slots
                            layout = context.prefill_layout
                            keep_lengths = self._layout_tail_lengths(layout)
                            dropped = [j + context.num_decode_seqs for j, length in enumerate(keep_lengths)
                                       if not length]
                            if dropped:
                                capacity = caches.state_cache(V41_WINDOW_KV_CACHE_NAME, lid).size(0)
                                self._store_decoder_floors(
                                    torch.cat([original_slots[j:j + 1] for j in dropped]),
                                    torch.cat([original_kv[j:j + 1] for j in dropped]), capacity)
                                self._has_any_skipped_decoder_swa = True
                        # A real one-token continuation can also be retained to enforce a floor.
                        write_window = not placeholder and not (
                            replay_meta.replay_slots is None and replay_meta.max_q_seqlen == 1
                            and replay_meta.window_snapshot_fn is None
                            and self._nonfinal_placeholder(
                                context, save_offsets, num_tokens, args.window_size, safe_state_ids.numel(),
                                enabled_override=getattr(self, '_synced_placeholder_enabled', None)))
                        if not write_window and not placeholder:
                            capacity = caches.state_cache(V41_WINDOW_KV_CACHE_NAME, lid).size(0)
                            self._store_decoder_floors(safe_state_ids, v41_meta.kv_seqlens, capacity)
                            self._has_any_skipped_decoder_swa = True
                            safe_state_ids = torch.full_like(safe_state_ids, -1)
                        prefill_fusion = layer.use_prefill_fusion(h, v41_meta)
                        if save_dst_slots is not None and save_abs_steps is not None:
                            shared_state.internal_win_save = _build_internal_window_save(
                                replay_meta, save_dst_slots, save_abs_steps, args.window_size
                            )
                        kept_tokens = replay_rows.numel()
                        use_fused_mhc = (
                            not self.enable_deterministic
                            and self.dtype == torch.bfloat16
                            and self._hc_impl.can_use_shifted_mhc(
                                kept_tokens, args.hc_mult, args.dim, args.hc_sinkhorn_iters, h.dtype, h.device
                            )
                        )
                        cg_max_kept = (
                            min(2 * args.window_size - 1, args.window_size + 64)
                            if save_dst_slots is not None
                            else args.window_size
                        )
                        if (
                            self._can_capture_replay_tail_cudagraph(
                                num_tokens=kept_tokens,
                                hidden_dim=args.dim,
                                dtype=h.dtype,
                            )
                            and not self.enable_deterministic
                            and v41_meta.decode_part is None
                            and replay_dp_updates is None
                            and getattr(context, 'dp_meta', None) is None
                            and image_mask is None
                            and all_routed_experts is None
                            and h.is_cuda
                            and not torch.cuda.is_current_stream_capturing()
                            and kept_tokens <= cg_max_kept
                        ):
                            prepare = self._prepare_replay_graphs and getattr(context, 'is_dummy', False)
                            run_tail = self._warmup_replay_tail if prepare else self._maybe_run_replay_tail_cudagraph
                            cg_out = run_tail(
                                cut=replay_cut,
                                h=h,
                                pre_mix=pre_mix,
                                pre_attn_in=pre_attn_in,
                                v41_meta=v41_meta,
                                safe_state_ids=safe_state_ids,
                                caches=caches,
                                shared_state=shared_state,
                                rotary_pos_emb_plain=rotary_pos_emb_plain,
                                rotary_pos_emb_compress=rotary_pos_emb_compress,
                                aux_layers=aux_layers,
                                use_fused_mhc=use_fused_mhc,
                                write_window=write_window,
                            )
                            # A peer may still hit the graph after a rank-local cache rebind.
                            # Keep the TP reductions at 192 rows on the eager rank too.
                            if (cg_out is None and self._synced_replay_cg_enabled and 128 < kept_tokens < 192
                                    and shared_state.candidate_blocks is None):
                                cg_out = self._run_padded_tail_fallback(
                                    replay_cut, h, pre_mix, pre_attn_in, v41_meta, safe_state_ids, caches,
                                    shared_state, rotary_pos_emb_compress, aux_layers, use_fused_mhc)
                            if cg_out is not None:
                                h, tail_aux_cat = cg_out
                                tail_completed = True
                                pending_post = None
                                break
                    elif sp is not None:
                        # The common cut path flushed pending_post and gathered pre_attn_in for forward_kv.
                        # Full-cut mask/off paths keep every row across the decoder tail.
                        assert full_cut and pending_post is None and pre_mix is not None
                        h = sp.gather(h[0]).unsqueeze(0)
                        pre_mix = sp.gather(pre_mix[0]).unsqueeze(0)
                        inv_attn = None
                        image_mask = full_image_mask
                        sp = None
                        prefill_fusion = layer.use_prefill_fusion(h, v41_meta)

                if lid in aux_layer_set:
                    if pending_post is not None:
                        sub_out, prev_res, prev_pre, prev_post, prev_comb = pending_post
                        if (
                            self._hc_impl.supports_shifted_mhc_prefill_fusion()
                            and not self.enable_deterministic
                            and h.is_cuda
                            and pre_attn_in is None
                        ):
                            boundary = self._hc_impl.hc_post_expand_rms_norm(
                                sub_out,
                                prev_res,
                                prev_post,
                                prev_comb,
                                prev_pre,
                                layer.attn_norm.weight,
                                rms_norm_eps=args.norm_eps,
                                hc_mult=args.hc_mult,
                                return_aux_mean=True,
                                return_inv_rms=prefill_fusion,
                            )
                            h, pre_attn_in, aux_mean = boundary[:3]
                            if prefill_fusion:
                                inv_attn = boundary[3]
                            pre_mix = prev_pre
                            pending_post = None
                            aux_hidden_by_layer[lid] = aux_mean
                        elif (self._hc_impl.supports_shifted_mhc_prefill_fusion()
                              and not self.enable_deterministic and h.is_cuda):
                            h, aux_mean = self._hc_impl.hc_post_expand_aux_mean(
                                sub_out, prev_res, prev_post, prev_comb, hc_mult=args.hc_mult
                            )
                            pre_mix = prev_pre
                            pending_post = None
                            aux_hidden_by_layer[lid] = aux_mean
                        else:
                            h = layer.hc_prepost.post_expand(sub_out, prev_res, prev_post, prev_comb)
                            pre_mix = prev_pre
                            pending_post = None
                            aux_hidden_by_layer[lid] = h.mean(dim=2)
                    else:
                        aux_hidden_by_layer[lid] = h.mean(dim=2)

                ratio = layer.attn.compress_ratio
                if ratio > 0:
                    rot_emb = rotary_pos_emb_compress
                    comp_emb = compress_pos_emb[ratio]
                else:
                    rot_emb = rotary_pos_emb_plain
                    comp_emb = None

                if not use_fused_mhc and not prefill_fusion and not (lid == 0 and l0_attn_mixes is not None):
                    assert pre_mix is not None
                    h, pre_mix = layer(
                        h,
                        v41_meta,
                        safe_state_ids,
                        caches,
                        shared_state,
                        pre_mix,
                        rotary_pos_emb=rot_emb,
                        compress_pos_emb=comp_emb,
                        image_mask=image_mask,
                        all_routed_experts=all_routed_experts,
                        skip_kv_write=skip_kv_write,
                        write_window=write_window,
                        pre_attn_in=pre_attn_in,
                        sp=sp,
                    )
                    continue

                if lid == 0 and l0_attn_mixes is not None:
                    assert l0_attn_in is not None
                    attn_in = l0_attn_in
                    attn_pre, attn_post, attn_comb = l0_attn_mixes
                elif pending_post is not None:
                    sub_out, prev_res, prev_pre, prev_post, prev_comb = pending_post
                    h, attn_in, attn_pre, attn_post, attn_comb = self._hc_impl.shifted_post_proj_norm(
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
                    assert pre_mix is not None
                    attn_pre, attn_post, attn_comb = layer.compute_hc_mixes(
                        h,
                        layer.hc_attn_fn,
                        layer._hc_attn_fn_hi,
                        layer._hc_attn_fn_lo,
                        layer.hc_attn_scale,
                        layer.hc_attn_base,
                        inv_rms=inv_attn,
                    )
                    attn_in = (
                        pre_attn_in
                        if pre_attn_in is not None
                        else layer.attn_norm(layer.hc_prepost.pre_reduce(h, pre_mix, h.dtype))
                    )

                attn_out = layer.attn(
                    attn_in,
                    v41_meta,
                    safe_state_ids,
                    caches,
                    shared_state,
                    rotary_pos_emb=rot_emb,
                    compress_pos_emb=comp_emb,
                    skip_kv_write=skip_kv_write,
                    write_window=write_window,
                    sp=sp,
                )

                if use_fused_mhc:
                    h, ffn_in, ffn_pre, ffn_post, ffn_comb = self._hc_impl.shifted_post_proj_norm(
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
                    ffn_out = layer.ffn(ffn_in, image_mask=image_mask, all_routed_experts=all_routed_experts)
                    pending_post = (ffn_out, h, ffn_pre, ffn_post, ffn_comb)
                else:
                    inv_ffn = None
                    if prefill_fusion:
                        h, ffn_in, inv_ffn = self._hc_impl.hc_post_expand_rms_norm(
                            attn_out, h, attn_post, attn_comb, attn_pre, layer.ffn_norm.weight, args.norm_eps,
                            return_inv_rms=True)
                    else:
                        h = layer.hc_prepost.post_expand(attn_out, h, attn_post, attn_comb)
                        ffn_in = layer.ffn_norm(layer.hc_prepost.pre_reduce(h, attn_pre, h.dtype))
                    ffn_pre, ffn_post, ffn_comb = layer.compute_hc_mixes(
                        h,
                        layer.hc_ffn_fn,
                        layer._hc_ffn_fn_hi,
                        layer._hc_ffn_fn_lo,
                        layer.hc_ffn_scale,
                        layer.hc_ffn_base,
                        inv_rms=inv_ffn,
                    )
                    ffn_out = layer.ffn(ffn_in, image_mask=image_mask, all_routed_experts=all_routed_experts,
                                        sp=sp)
                    if prefill_fusion:
                        pending_post = (ffn_out, h, ffn_pre, ffn_post, ffn_comb)
                    else:
                        h = layer.hc_prepost.post_expand(ffn_out, h, ffn_post, ffn_comb)
                        pre_mix = ffn_pre
        finally:
            if engram_prefetched:
                # On an exception or early exit, join even the unconsumed side work.
                wait([p.work for p in engram_prefetched.values() if isinstance(p.work, Future)])
                for pf in engram_prefetched.values():
                    torch.cuda.current_stream(h_emb.device).wait_event(pf.done)
            if saved_dp_meta is not None or placeholder:
                context.moe_valid_token_count = saved_valid_count
            if saved_dp_meta is not None and replay_dp_updates is not None:
                self._restore_dp_replay_updates(replay_dp_updates, saved_dp_meta)

        if write_window and active_floor is not None:
            if replay_meta is not None and replay_meta.replay_slots is not None:
                kept = self._layout_tail_lengths(context.prefill_layout)
                k = context.num_decode_seqs
                live = [slice(k + i, k + i + 1) for i, length in enumerate(kept) if length]
                if live:
                    self._finish_decoder_floor(*(torch.cat([tensor[span] for span in live])
                                                 for tensor in (original_slots, original_kv, active_floor)))
            else:
                self._finish_decoder_floor(safe_state_ids, v41_meta.kv_seqlens, active_floor)
        if not tail_completed:
            if pending_post is not None:
                sub_out, prev_res, prev_pre, prev_post, prev_comb = pending_post
                h = self.layers[-1].hc_prepost.post_expand(sub_out, prev_res, prev_post, prev_comb)
                pre_mix = prev_pre
            assert pre_mix is not None
            h = self.layers[-1].hc_prepost.pre_reduce(h, pre_mix, h.dtype)
            if sp is not None:
                h = sp.gather(h[0]).unsqueeze(0)
        if replay_rows is not None:
            h_full = h.new_zeros((1, num_tokens, args.dim))
            if not placeholder:
                h_full.index_copy_(1, replay_rows, h)
            h = h_full

        aux_hidden_states: torch.Tensor | None = None
        if aux_layers:
            aux_cat = (
                tail_aux_cat
                if tail_completed
                else torch.cat([aux_hidden_by_layer[lid] for lid in aux_layers], dim=-1)
            )
            assert aux_cat is not None
            if not tail_completed and sp is not None:
                aux_cat = sp.gather(aux_cat[0]).unsqueeze(0)
            if replay_rows is not None:
                aux_full = aux_cat.new_zeros((1, num_tokens, aux_cat.size(-1)))
                if not placeholder:
                    aux_full.index_copy_(1, replay_rows, aux_cat)
                aux_hidden_states = aux_full
            else:
                aux_hidden_states = aux_cat

        if all_routed_experts is not None or aux_hidden_states is not None:
            out_dict: dict[str, torch.Tensor] = dict(hidden_states=h)
            if all_routed_experts is not None:
                out_dict['all_routed_experts'] = all_routed_experts
            if aux_hidden_states is not None:
                out_dict['aux_hidden_states'] = aux_hidden_states
            return out_dict
        return h

    def _replay_uses_shifted_mhc(self, h: torch.Tensor, tokens: int) -> bool:
        """Return whether the replay tail should use fused shifted-mHC
        kernels."""
        args = self.args
        return (not self.enable_deterministic and self.dtype == torch.bfloat16
                and self._hc_impl.can_use_shifted_mhc(
                    tokens, args.hc_mult, args.dim, args.hc_sinkhorn_iters, h.dtype, h.device,
                ))

    def _run_replay_tail_eager(
        self,
        *,
        cut: int,
        h: torch.Tensor,
        pre_mix: torch.Tensor,
        pre_attn_in: torch.Tensor,
        v41_meta: V41AttentionMetadata,
        safe_state_ids: torch.Tensor,
        caches: V4Caches,
        shared_state: V41SharedStepState,
        rotary_pos_emb_compress: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        aux_layers: tuple[int, ...],
        use_fused_mhc: bool,
        write_window: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run decoder layers L20..L39 eagerly over compacted replay-tail
        tokens."""
        args = self.args
        aux_set = frozenset(aux_layers)
        aux_by_layer: dict[int, torch.Tensor] = {}
        cos_c, sin_c, _ = rotary_pos_emb_compress
        comp_emb = (cos_c, sin_c)
        pending_post: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        cur_pre_mix: torch.Tensor | None = pre_mix
        for lid in range(cut, len(self.layers)):
            layer = self.layers[lid]
            skip_kv = lid == cut
            layer_pre_attn = pre_attn_in if lid == cut else None
            inv_attn = None
            prefill_fusion = not use_fused_mhc and layer.use_prefill_fusion(h, v41_meta)
            emit_aux = lid in aux_set
            aux_mean = None
            if pending_post is not None and (emit_aux or not use_fused_mhc):
                sub_out, prev_res, cur_pre_mix, prev_post, prev_comb = pending_post
                if (self._hc_impl.supports_shifted_mhc_prefill_fusion() and layer_pre_attn is None
                        and (prefill_fusion or (emit_aux and h.is_cuda and not self.enable_deterministic))):
                    boundary = self._hc_impl.hc_post_expand_rms_norm(
                        sub_out, prev_res, prev_post, prev_comb, cur_pre_mix, layer.attn_norm.weight,
                        rms_norm_eps=args.norm_eps, hc_mult=args.hc_mult,
                        return_aux_mean=emit_aux, return_inv_rms=prefill_fusion,
                    )
                    h, layer_pre_attn = boundary[:2]
                    if emit_aux:
                        aux_mean = boundary[2]
                    if prefill_fusion:
                        inv_attn = boundary[-1]
                else:
                    h = layer.hc_prepost.post_expand(sub_out, prev_res, prev_post, prev_comb)
                pending_post = None
            if emit_aux:
                aux_by_layer[lid] = aux_mean if aux_mean is not None else h.mean(dim=2)
            if not use_fused_mhc and not prefill_fusion:
                assert cur_pre_mix is not None
                h, cur_pre_mix = layer(
                    h,
                    v41_meta,
                    safe_state_ids,
                    caches,
                    shared_state,
                    cur_pre_mix,
                    rotary_pos_emb=rotary_pos_emb_compress,
                    compress_pos_emb=comp_emb,
                    skip_kv_write=skip_kv,
                    write_window=write_window,
                    pre_attn_in=layer_pre_attn,
                )
                continue
            if pending_post is not None:
                sub_out, prev_res, prev_pre, prev_post, prev_comb = pending_post
                h, attn_in, attn_pre, attn_post, attn_comb = self._hc_impl.shifted_post_proj_norm(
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
                assert cur_pre_mix is not None
                attn_pre, attn_post, attn_comb = layer.compute_hc_mixes(
                    h,
                    layer.hc_attn_fn,
                    layer._hc_attn_fn_hi,
                    layer._hc_attn_fn_lo,
                    layer.hc_attn_scale,
                    layer.hc_attn_base,
                    inv_rms=inv_attn,
                )
                attn_in = (
                    layer_pre_attn
                    if layer_pre_attn is not None
                    else layer.attn_norm(layer.hc_prepost.pre_reduce(h, cur_pre_mix, h.dtype))
                )
            attn_out = layer.attn(
                attn_in,
                v41_meta,
                safe_state_ids,
                caches,
                shared_state,
                rotary_pos_emb=rotary_pos_emb_compress,
                compress_pos_emb=comp_emb,
                skip_kv_write=skip_kv,
                write_window=write_window,
            )
            if use_fused_mhc:
                h, ffn_in, ffn_pre, ffn_post, ffn_comb = self._hc_impl.shifted_post_proj_norm(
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
            else:
                h, ffn_in, inv_ffn = self._hc_impl.hc_post_expand_rms_norm(
                    attn_out, h, attn_post, attn_comb, attn_pre, layer.ffn_norm.weight,
                    rms_norm_eps=args.norm_eps, hc_mult=args.hc_mult, return_inv_rms=True,
                )
                ffn_pre, ffn_post, ffn_comb = layer.compute_hc_mixes(
                    h, layer.hc_ffn_fn, layer._hc_ffn_fn_hi, layer._hc_ffn_fn_lo,
                    layer.hc_ffn_scale, layer.hc_ffn_base, inv_rms=inv_ffn,
                )
            ffn_out = layer.ffn(ffn_in)
            pending_post = (ffn_out, h, ffn_pre, ffn_post, ffn_comb)
        if pending_post is not None:
            sub_out, prev_res, prev_pre, prev_post, prev_comb = pending_post
            h = self.layers[-1].hc_prepost.post_expand(sub_out, prev_res, prev_post, prev_comb)
            cur_pre_mix = prev_pre
        assert cur_pre_mix is not None
        h_out = self.layers[-1].hc_prepost.pre_reduce(h, cur_pre_mix, h.dtype)
        aux_cat = torch.cat([aux_by_layer[lid] for lid in aux_layers], dim=-1) if aux_layers else None
        return h_out, aux_cat

    def _bucket_replay_meta(self, meta: V41AttentionMetadata, target: int | None = None):
        """Materialize a stand-alone bucket for eager validation or startup."""
        bucket = _V41ReplayBucket.select(self.args, meta, target)
        if bucket is None:
            return meta
        inputs = bucket.copy_inputs(_replay_meta_inputs(meta), meta.max_kv_seqlen)
        if not bucket.dummy:
            inputs['kv_seqlens'] = meta.kv_seqlens
        return _static_replay_meta(meta, inputs, bucket)

    def _run_padded_tail_fallback(self, cut, h, pre_mix, pre_attn_in, meta, slots, caches, shared, rotary,
                                  aux_layers, use_fused_mhc):
        """Run a padded replay-tail CUDA graph fallback when bucketed replay
        fits."""
        bucket = _V41ReplayBucket.select(self.args, meta)
        if bucket is None:
            return None
        live_q = h.size(1)
        effective_use_fused_mhc = ((bucket.q != live_q or use_fused_mhc)
                                   and self._replay_uses_shifted_mhc(h, bucket.q))
        live = dict(h=h, pre_mix=pre_mix, pre_attn_in=pre_attn_in, safe_state_ids=slots,
                    cos_c=rotary[0], sin_c=rotary[1], neg_sin_c=rotary[2], **_replay_meta_inputs(meta))
        if shared.internal_win_save is not None:
            live['int_save_slot'], live['int_save_pos'] = shared.internal_win_save
        inputs = bucket.copy_inputs(live, meta.max_kv_seqlen)
        internal = ((inputs['int_save_slot'], inputs['int_save_pos']) if shared.internal_win_save is not None else None)
        out, aux = self._run_replay_tail_eager(
            cut=cut, h=inputs['h'], pre_mix=inputs['pre_mix'], pre_attn_in=inputs['pre_attn_in'],
            v41_meta=_static_replay_meta(meta, inputs, bucket), safe_state_ids=inputs['safe_state_ids'],
            caches=caches, shared_state=replace(shared, internal_win_save=internal),
            rotary_pos_emb_compress=(inputs['cos_c'], inputs['sin_c'], inputs['neg_sin_c']),
            aux_layers=aux_layers, use_fused_mhc=effective_use_fused_mhc)
        return out[:, :live_q], aux[:, :live_q] if aux is not None else None

    def _warmup_replay_tail(self, **kwargs):
        """Prime the common prefix, internal checkpoint and intermediate chunk
        shapes."""
        meta = kwargs['v41_meta']
        # Run the long dummy eagerly, reserving one-shot graph preparation
        # for the 1536-token dummy. A live 8K length would skip 2K/4K buckets.
        if meta.max_kv_seqlen == _V41_LONG_PREFILL_WARMUP:
            return None
        self._prepare_replay_graphs = False
        if (_V41ReplayBucket.select(self.args, meta) is None or meta.max_kv_seqlen > 8704
                or meta.max_q_seqlen != 128):
            return self._maybe_run_replay_tail_cudagraph(**kwargs)
        self._replay_tail_graph_warmup = 0
        # Preserve the dummy's actual KV length. Enlarge only allocation bounds.
        # Run the candidate source at cut inside the graph so long-context
        # consumers use live candidates on every replay.
        slots = torch.full_like(kwargs['safe_state_ids'], -1)
        result = None
        primed = []
        targets = self._replay_tail_warmup_targets()
        if not targets:
            return None
        shared_io = _V41ReplayBuffers(targets[-1])
        for q in (128, 132, 1):
            step = dict(kwargs)
            step['safe_state_ids'] = slots
            step['write_window'] = q != 1
            step['use_fused_mhc'] = self._replay_uses_shifted_mhc(kwargs['h'], q)
            kept = meta.q_seqlens.new_full((1,), q)
            step['v41_meta'] = self._build_tail_meta(meta, kept, meta.kv_seqlens.long() - q, slots, 128, q, q, q)
            internal = (slots.new_full((q,), -1), slots.new_full((q,), -1)) if q > 128 else None
            step['shared_state'] = replace(kwargs['shared_state'], internal_win_save=internal,
                                           candidate_blocks=None, index_out=None)
            if q != 128:
                for name in ('h', 'pre_mix', 'pre_attn_in'):
                    x = kwargs[name]
                    step[name] = x.new_zeros((1, q, *x.shape[2:]))
                step['rotary_pos_emb_compress'] = tuple(
                    x.new_zeros((q, *x.shape[1:])) for x in kwargs['rotary_pos_emb_compress'])
            for target in targets:
                if target < meta.max_kv_seqlen or (q == 1 and target < 8704):
                    continue
                output = self._maybe_run_replay_tail_cudagraph(
                    **step, warmup_kv=target, allow_capture=True, shared_io=shared_io)
                if output is not None:
                    primed.append((192 if q > 128 else q, target))
                    if q == 128:
                        result = output
        self._replay_tail_warmed = True
        logger.info('V4.1 replay-tail graphs ready (Q, KV): %s', primed)
        return result

    @staticmethod
    def _build_replay_tail_graph_key(
        *,
        cut: int,
        h: torch.Tensor,
        v41_meta: V41AttentionMetadata,
        shared_state: V41SharedStepState,
        aux_layers: tuple[int, ...],
        use_fused_mhc: bool,
        bucket: _V41ReplayBucket | None = None,
    ) -> tuple[Any, ...] | None:
        """Build a strictly TP-rank-invariant cache key (no ``data_ptr()``
        values)."""
        r1_meta = v41_meta.get_ratio_meta(1)
        if r1_meta is None:
            return None
        prefill_r1 = r1_meta.prefill
        pw = v41_meta.prefill_window
        ps = v41_meta.prefill_shared
        if (
            prefill_r1 is None
            or pw is None
            or ps is None
            or shared_state.main_kv is None
            or shared_state.index_k is None
            or v41_meta.window_snapshot_fn is not None
        ):
            return None
        # The static metadata uses the bucket capacity for dispatch, even if the
        # live prompt is shorter. Never reuse a graph across a dispatch change.
        paged_prefill = getattr(v41_meta, 'paged_prefill_enabled', V41AttentionMetadata.paged_prefill_enabled)
        if bucket is not None:
            paged = paged_prefill(
                bucket.kv, bucket.q, compress_ratio=1,
                sum_kv_seqlen=bucket.kv + (V41_BLOCK_SIZE if bucket.dummy else 0),
            )
        else:
            paged = paged_prefill(
                v41_meta.max_kv_seqlen, v41_meta.sum_q_seqlen or h.size(1),
                compress_ratio=1, sum_kv_seqlen=v41_meta.sum_kv_seqlen,
            )
        if bucket is not None:
            return ('bucket', cut, bucket, tuple(h.shape[2:]), h.dtype,
                    tuple(shared_state.main_kv.shape), shared_state.main_kv.dtype,
                    tuple(shared_state.index_k.shape), shared_state.index_k.dtype,
                    aux_layers, bool(use_fused_mhc), v41_meta.ring_storage_capacity,
                    shared_state.internal_win_save is not None, paged)
        idx_meta = r1_meta.index_score_meta
        idx_sig = None
        if idx_meta is not None:
            chunk_sig = None
            if idx_meta.chunk_schedule_metadata is not None:
                if not all(isinstance(t, torch.Tensor) for t in idx_meta.chunk_schedule_metadata):
                    return None
                chunk_sig = tuple((tuple(t.shape), str(t.dtype)) for t in idx_meta.chunk_schedule_metadata)
            sched_sig = None
            if idx_meta.schedule_metadata is not None:
                if not isinstance(idx_meta.schedule_metadata, torch.Tensor):
                    return None
                sched_sig = (tuple(idx_meta.schedule_metadata.shape), str(idx_meta.schedule_metadata.dtype))
            bo_shape = (
                (int(idx_meta.topk_seqlens.numel()), int(idx_meta.num_block_cols))
                if hasattr(idx_meta, 'num_block_cols')
                else tuple(idx_meta.block_offsets.shape)
            )
            idx_sig = (
                tuple(idx_meta.context_lens.shape),
                tuple(idx_meta.topk_seqlens.shape),
                bo_shape,
                sched_sig,
                chunk_sig,
                int(idx_meta.max_k_seqlen or 0),
                int(idx_meta.entries_per_block or 0),
                idx_meta.chunk_size,
            )
        cand = shared_state.candidate_blocks
        cand_sig = None if cand is None else (tuple(cand.shape), str(cand.dtype))
        return (
            cut,
            tuple(h.shape),
            str(h.dtype),
            tuple(shared_state.main_kv.shape),
            str(shared_state.main_kv.dtype),
            tuple(shared_state.index_k.shape),
            str(shared_state.index_k.dtype),
            int(v41_meta.kv_seqlens.numel()),
            int(v41_meta.max_q_seqlen or 0),
            int(v41_meta.max_kv_seqlen or 0),
            int(v41_meta.sum_q_seqlen or 0),
            int(v41_meta.sum_kv_seqlen or 0),
            int(pw.slot.numel()),
            int(ps.token_seq.numel()),
            int(prefill_r1.total_flat_kv_tokens),
            int(prefill_r1.max_flat_kv_len),
            int(prefill_r1.compress_width),
            int(v41_meta.block_offsets.size(1)),
            aux_layers,
            bool(use_fused_mhc),
            cand_sig,
            idx_sig,
            v41_meta.cu_seqlens_k is not None,
            v41_meta.kv_floor is not None,
            v41_meta.ring_storage_capacity,
            shared_state.internal_win_save is not None,
            paged,
        )

    @staticmethod
    def _vote_replay_tail_capture_ok(local_ok: bool, device: torch.device) -> bool:
        """Collectively vote on replay-tail CUDA graph capture success across
        ``attn_tp`` peers."""
        attn_tp_ws, _ = get_tp_world_rank('attn')
        if attn_tp_ws <= 1 or not torch_dist.is_initialized():
            return bool(local_ok)
        dist_ctx = get_dist_manager().current_context()
        attn_grp = None if dist_ctx is None else getattr(dist_ctx, 'attn_tp_group', None)
        if attn_grp is None:
            return bool(local_ok)
        cpu_pg = getattr(attn_grp, 'cpu_group', None)
        if cpu_pg is not None:
            vote = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device='cpu')
            torch_dist.all_reduce(vote, op=torch_dist.ReduceOp.MIN, group=cpu_pg)
            return vote.item() == 1
        gpu_pg = getattr(attn_grp, 'gpu_group', None)
        if gpu_pg is None:
            return bool(local_ok)
        use_cpu = device.type != 'cuda'
        if not use_cpu:
            try:
                use_cpu = torch_dist.get_backend(gpu_pg) == 'gloo'
            except Exception:
                use_cpu = False
        vote = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device='cpu' if use_cpu else device)
        torch_dist.all_reduce(vote, op=torch_dist.ReduceOp.MIN, group=gpu_pg)
        return vote.item() == 1

    def _maybe_run_replay_tail_cudagraph(
        self,
        *,
        cut: int,
        h: torch.Tensor,
        pre_mix: torch.Tensor,
        pre_attn_in: torch.Tensor,
        v41_meta: V41AttentionMetadata,
        safe_state_ids: torch.Tensor,
        caches: V4Caches,
        shared_state: V41SharedStepState,
        rotary_pos_emb_plain: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        rotary_pos_emb_compress: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        aux_layers: tuple[int, ...],
        use_fused_mhc: bool,
        write_window: bool = True,
        warmup_kv: int | None = None,
        allow_capture: bool = False,
        shared_io: _V41ReplayBuffers | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        """Replay or capture a CUDA graph for the compacted decoder replay
        tail."""
        del rotary_pos_emb_plain
        if not allow_capture:
            live = self._synced_live_capture
            allow_capture = live if live is not None else os.getenv('LMDEPLOY_V41_REPLAY_CG_LIVE_CAPTURE', '0') == '1'
        bucket = _V41ReplayBucket.select(self.args, v41_meta, warmup_kv)
        if bucket is not None and shared_state.candidate_blocks is not None:
            bucket = None
        live_q = h.size(1)
        effective_q = bucket.q if bucket is not None else live_q
        effective_use_fused_mhc = ((effective_q != live_q or use_fused_mhc)
                                   and self._replay_uses_shifted_mhc(h, effective_q))
        if not self._can_capture_replay_tail_cudagraph(
            num_tokens=effective_q,
            hidden_dim=h.size(-1),
            dtype=h.dtype,
        ):
            return None
        if int(v41_meta.max_kv_seqlen or 0) > _V41_REPLAY_TAIL_GRAPH_MAX_KV_SEQLEN:
            return None
        key = self._build_replay_tail_graph_key(
            cut=cut,
            h=h,
            v41_meta=v41_meta,
            shared_state=shared_state,
            aux_layers=aux_layers,
            use_fused_mhc=effective_use_fused_mhc,
            bucket=bucket,
        )
        if key is not None and not write_window:
            key += ('no_window',)
        if key is None or key in self._replay_tail_graph_blacklist:
            return None
        cand = shared_state.candidate_blocks
        assert shared_state.main_kv is not None and shared_state.index_k is not None

        # Track persistent KV/state cache base pointers outside `key` so `key` stays
        # strictly TP-rank-invariant while sleep/wakeup cache reallocations still
        # invalidate the whole private pool cleanly.
        r1_kv_buf = caches.block_caches.get(V41_COMPRESSED_KV_R1_CACHE_NAME)
        r1_idx_buf = caches.block_caches.get(V41_INDEX_KV_R1_CACHE_NAME)
        cache_ptrs = (
            int(caches.state_cache(V41_WINDOW_KV_CACHE_NAME, cut).data_ptr()),
            int(shared_state.main_kv.data_ptr()),
            int(shared_state.index_k.data_ptr()),
            int(r1_kv_buf.data_ptr()) if isinstance(r1_kv_buf, torch.Tensor) else 0,
            int(r1_idx_buf.data_ptr()) if isinstance(r1_idx_buf, torch.Tensor) else 0,
        )
        if self._replay_tail_cache_ptrs is not None and self._replay_tail_cache_ptrs != cache_ptrs:
            # Always retire replay graphs on a live cache-arena change (even with LIVE_CAPTURE=1)
            # so a single-rank rebind cannot diverge into capture while peers replay.
            retire_live = warmup_kv is None
            self._clear_replay_tail_graphs(retire=retire_live)
            if retire_live:
                logger.warning('V4.1 cache arena changed. Retiring replay graphs until the next warmup.')
                return None
        entry = self._replay_tail_graphs.get(key)
        if entry is None and not allow_capture:
            return None
        self._replay_tail_cache_ptrs = cache_ptrs

        live_inputs: dict[str, torch.Tensor] = {
            'h': h,
            'pre_mix': pre_mix,
            'pre_attn_in': pre_attn_in,
            'cos_c': rotary_pos_emb_compress[0],
            'sin_c': rotary_pos_emb_compress[1],
            'neg_sin_c': rotary_pos_emb_compress[2],
            'safe_state_ids': safe_state_ids,
            **_replay_meta_inputs(v41_meta),
        }
        if cand is not None:
            live_inputs['candidate_blocks'] = cand
        if shared_state.internal_win_save is not None:
            live_inputs['int_save_slot'] = shared_state.internal_win_save[0]
            live_inputs['int_save_pos'] = shared_state.internal_win_save[1]

        if entry is not None:
            if bucket is not None:
                bucket.copy_inputs(live_inputs, v41_meta.max_kv_seqlen, entry.inputs)
            else:
                for k, src in live_inputs.items():
                    entry.inputs[k].copy_(src)
            entry.graph.replay()
            # These views are consumed immediately by index_copy_ on the same
            # stream, before any sibling graph may reuse the private pool.
            h_res = entry.outputs['h'][:, :live_q]
            aux_res = entry.outputs['aux'][:, :live_q] if 'aux' in entry.outputs else None
            return h_res, aux_res

        # Never evict individual graphs from a live shared graph_pool_handle():
        # freeing one graph while sibling graphs share the private pool lets
        # torch.cuda.graph's empty_cache / next capture invalidate pool segments
        # still referenced by remaining graphs on TP8. Once full, stay eager for
        # overflow shapes while continuing to replay already-captured hot shapes.
        if len(self._replay_tail_graphs) >= _V41_REPLAY_TAIL_GRAPH_MAX_ENTRIES:
            return None

        if key not in self._replay_tail_graph_seen:
            self._replay_tail_graph_seen.add(key)
            if self._replay_tail_graph_warmup > 0:
                return None

        shared_h = shared_aux = None
        with torch.inference_mode(False), torch.no_grad():
            if bucket is not None:
                static_inputs = bucket.copy_inputs(live_inputs, v41_meta.max_kv_seqlen, shared=shared_io)
                if shared_io is not None:
                    shared_h = shared_io.view('out_h', h, (1, bucket.q, h.size(-1)))
                    if aux_layers:
                        shared_aux = shared_io.view('out_aux', h, (1, bucket.q, h.size(-1) * len(aux_layers)))
            else:
                static_inputs = {k: v.detach().clone() for k, v in live_inputs.items()}
        g_meta = _static_replay_meta(v41_meta, static_inputs, bucket)
        g_shared = V41SharedStepState(
            main_kv=shared_state.main_kv,
            index_k=shared_state.index_k,
            candidate_blocks=static_inputs.get('candidate_blocks'),
            internal_win_save=(
                (static_inputs['int_save_slot'], static_inputs['int_save_pos'])
                if 'int_save_slot' in static_inputs
                else None
            ),
        )
        g_rot = (static_inputs['cos_c'], static_inputs['sin_c'], static_inputs['neg_sin_c'])
        tail_args = dict(
            cut=cut, h=static_inputs['h'], pre_mix=static_inputs['pre_mix'],
            pre_attn_in=static_inputs['pre_attn_in'], v41_meta=g_meta, safe_state_ids=static_inputs['safe_state_ids'],
            caches=caches, rotary_pos_emb_compress=g_rot, aux_layers=aux_layers,
            use_fused_mhc=effective_use_fused_mhc, write_window=write_window)
        if warmup_kv is not None:
            # Lazy kernel compilation and workspace creation must precede capture.
            # Keep step caches private to warmup. The graph must record their
            # producers (e.g. the index-K gather) against the same static inputs.
            warmup_meta = _static_replay_meta(v41_meta, static_inputs, bucket)
            self._run_replay_tail_eager(**dict(tail_args, v41_meta=warmup_meta), shared_state=replace(g_shared))
            del warmup_meta
        if self._replay_tail_graph_pool is None:
            self._replay_tail_graph_pool = torch.cuda.graph_pool_handle()
        torch.cuda.synchronize(h.device)
        cur_stream = torch.cuda.current_stream(h.device)
        cap_stream = cur_stream if cur_stream != torch.cuda.default_stream(h.device) else None
        graph = torch.cuda.CUDAGraph()
        capture_ok = True
        out_h: torch.Tensor | None = None
        out_aux: torch.Tensor | None = None
        try:
            with torch.cuda.graph(
                graph,
                pool=self._replay_tail_graph_pool,
                stream=cap_stream,
                capture_error_mode='thread_local',
            ):
                out_h, out_aux = self._run_replay_tail_eager(**tail_args, shared_state=g_shared)
                if shared_h is not None:
                    out_h = shared_h.copy_(out_h)
                    if shared_aux is not None:
                        out_aux = shared_aux.copy_(out_aux)
        except RuntimeError as exc:
            logger.warning('V4.1 replay tail CUDA graph capture skipped (%s); continuing eagerly.', exc)
            capture_ok = False

        if not self._vote_replay_tail_capture_ok(capture_ok, h.device):
            del graph
            self._replay_tail_graph_blacklist.add(key)
            return None
        assert out_h is not None

        outputs: dict[str, torch.Tensor] = {'h': out_h}
        if out_aux is not None:
            outputs['aux'] = out_aux
        # Only external storage and scheduler handles need pinning. Temporaries
        # produced inside capture (gathered index K, candidates, sparse indices)
        # belong to the private graph pool and can be reused by later captures.
        keepalive = ((g_shared.main_kv, g_shared.index_k, g_meta.flash_mla_sched_cache)
                     if shared_h is not None else (g_meta, g_shared))
        self._replay_tail_graphs[key] = _V41ReplayTailGraphEntry(
            graph=graph, inputs=static_inputs, outputs=outputs, keepalive=keepalive)
        graph.replay()
        if warmup_kv is not None:
            # The dummy output can outlive the next capture in the shared pool.
            return out_h[:, :live_q].clone(), (out_aux[:, :live_q].clone() if out_aux is not None else None)
        return out_h[:, :live_q], (out_aux[:, :live_q] if out_aux is not None else None)

    def prepare_inputs_for_generation(
        self,
        past_key_values: list[list[torch.Tensor]],
        inputs_embeds: torch.Tensor | None = None,
        context: StepContext = None,
    ):
        """Assemble step inputs, attention metadata, and caches for forward."""
        model_inputs = dict(
            input_ids=context.input_ids,
            position_ids=context.position_ids,
            past_key_values=past_key_values,
            attn_metadata=context.attn_metadata,
            inputs_embeds=inputs_embeds,
            state_ids=context.state_offsets,
        )
        if not self.has_vision:
            return model_inputs
        if self._has_multimodal_values(getattr(context, 'input_multimodals', None)):
            is_decoding = getattr(context, 'is_decoding', getattr(context.attn_metadata, 'is_decoding', False))
            if is_decoding:
                raise ValueError('DeepSeek-V4.1 image payloads must not be replayed during decode.')
            q_seqlens = context.q_seqlens
            start_pos = context.kv_seqlens - q_seqlens
            vision_items = self._extract_vision_items(context, q_seqlens, start_pos)
            if vision_items is not None:
                model_inputs['vision_items'] = vision_items
        return model_inputs

    @staticmethod
    def _resolve_state_cache_layers(
        state_caches: Any,
        cache_name: str,
        layer_ids: Iterable[int],
        *,
        per_layer_ndim: int,
    ) -> list[torch.Tensor] | None:
        """Slice per-layer state cache views for the specified layer IDs."""
        lids = [int(lid) for lid in layer_ids]
        if not lids or state_caches is None:
            return None
        if hasattr(state_caches, 'layer'):
            try:
                return [state_caches.layer(cache_name, lid) for lid in lids]
            except (KeyError, IndexError):
                return None
        if isinstance(state_caches, Mapping):
            val = state_caches.get(cache_name)
            if val is None:
                return None
            if isinstance(val, Mapping):
                return [val[lid] for lid in lids]
            if isinstance(val, (list, tuple)):
                return list(val) if len(val) == len(lids) else [val[lid] for lid in lids]
            if isinstance(val, torch.Tensor):
                if val.ndim == per_layer_ndim:
                    return [val] if len(lids) == 1 else None
                if val.ndim == per_layer_ndim + 1:
                    if val.size(0) == len(lids):
                        return [val[i] for i in range(len(lids))]
                    return [val[lid] for lid in lids]
        return None

    def _r2_source_layer_ids(self) -> tuple[int, ...]:
        """Return the KV owner layer IDs that use ratio-2 compression."""
        return tuple(
            lid for lid in self.args.kv_source_layer_ids if self.args.compress_ratios[lid] == 2
        )

    @staticmethod
    def _resolve_stacked_state_cache(
        state_caches: Any,
        cache_name: str,
        *,
        expected_ndim: int,
    ) -> torch.Tensor | None:
        """Look up a named state cache tensor and validate its
        dimensionality."""
        if state_caches is None:
            return None
        raw = None
        if isinstance(state_caches, Mapping):
            raw = state_caches.get(cache_name)
        elif hasattr(state_caches, 'get'):
            try:
                raw = state_caches.get(cache_name)
            except Exception:
                raw = None
        elif hasattr(state_caches, '_tensors') and isinstance(state_caches._tensors, Mapping):
            raw = state_caches._tensors.get(cache_name)
        if isinstance(raw, torch.Tensor):
            if raw.ndim == expected_ndim:
                return raw
            if expected_ndim == 2 and raw.ndim == 3 and raw.size(0) == 1:
                return raw[0]
        return None

    def snapshot_spec_state(
        self,
        state_caches: Any,
        state_offsets: torch.Tensor,
        *,
        history_lengths: torch.Tensor | None = None,
        seq_length: torch.Tensor | None = None,
        max_q_seqlen: int | None = None,
        cu_q_seqlens: torch.Tensor | None = None,
        total_tokens: int | None = None,
        **tx_buf_kwargs: Any,
    ) -> Any:
        """Snapshot mutable V4.1 window, ratio-2, and Engram state slots before
        speculative verify.

        Uses zero-sync ``begin_v41_spec_transaction`` from ``v41_spec_rollback`` when installed
        and ``history_lengths`` + ``max_q_seqlen`` are supplied; otherwise captures a PyTorch dict.
        """
        if history_lengths is not None and max_q_seqlen is not None:
            if self._attn_impl.supports_spec_transaction(state_offsets):
                win_t = self._resolve_stacked_state_cache(state_caches, V41_WINDOW_KV_CACHE_NAME, expected_ndim=4)
                r2_t = self._resolve_stacked_state_cache(
                    state_caches, V41_COMPRESS_STATE_R2_CACHE_NAME, expected_ndim=5
                )
                eng_t = self._resolve_stacked_state_cache(
                    state_caches, V41_ENGRAM_HISTORY_CACHE_NAME, expected_ndim=2
                )
                if win_t is not None or r2_t is not None or eng_t is not None:
                    return self._attn_impl.begin_spec_transaction(
                        state_offsets,
                        history_lengths,
                        int(max_q_seqlen),
                        cu_q_seqlens=cu_q_seqlens,
                        q_seqlens=seq_length,
                        total_tokens=total_tokens,
                        window_state_fp8=win_t,
                        r2_state=r2_t,
                        engram_history=eng_t,
                        **tx_buf_kwargs,
                    )

        slots = state_offsets.reshape(-1).to(torch.long)
        safe_slots = slots.clamp_min(0)
        snap: dict[str, Any] = {'state_offsets': slots.clone()}

        win_layers = self._resolve_state_cache_layers(
            state_caches, V41_WINDOW_KV_CACHE_NAME, range(self.args.n_layers), per_layer_ndim=3
        )
        if win_layers is not None:
            snap['window'] = [cache.index_select(0, safe_slots).clone() for cache in win_layers]

        r2_lids = self._r2_source_layer_ids()
        r2_layers = self._resolve_state_cache_layers(
            state_caches, V41_COMPRESS_STATE_R2_CACHE_NAME, r2_lids, per_layer_ndim=4
        )
        if r2_layers is not None:
            snap['r2'] = {lid: cache.index_select(0, safe_slots).clone() for lid, cache in zip(r2_lids, r2_layers)}

        eng_layers = self._resolve_state_cache_layers(
            state_caches, V41_ENGRAM_HISTORY_CACHE_NAME, (0,), per_layer_ndim=2
        )
        if eng_layers is not None:
            snap['engram'] = eng_layers[0].index_select(0, safe_slots).clone()
        return snap

    def _map_verify_compressed_ids(
        self,
        verify_input_ids: torch.Tensor | None,
        verify_compressed_ids: torch.Tensor | None,
        verify_image_mask: torch.Tensor | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Map verified token IDs to Engram compressed vocabulary indices."""
        if verify_compressed_ids is not None:
            return verify_compressed_ids.reshape(-1).to(device=device, dtype=dtype)
        if verify_input_ids is not None and self.engram_hasher is not None:
            flat_ids = verify_input_ids.reshape(-1).to(device=device, dtype=torch.long)
            tmap = self.engram_hasher.token_map
            if tmap.device != device:
                tmap = tmap.to(device)
            comp = tmap.index_select(0, flat_ids.clamp(0, tmap.numel() - 1)).to(dtype)
            if verify_image_mask is not None:
                comp = torch.where(
                    verify_image_mask.reshape(-1).to(device=device, dtype=torch.bool),
                    comp.new_full((), EngramHasher.DEAD),
                    comp,
                )
            return comp
        return None

    def commit_spec_state(
        self,
        state_caches: Any,
        state_offsets: torch.Tensor,
        history_lengths: torch.Tensor,
        seq_length: torch.Tensor,
        accepted_lengths: torch.Tensor,
        *,
        snapshot: Any = None,
        verify_input_ids: torch.Tensor | None = None,
        verify_compressed_ids: torch.Tensor | None = None,
        verify_image_mask: torch.Tensor | None = None,
        verify_r2_states: Mapping[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> bool:
        """Commit accepted verify positions and roll back rejected V4.1 mutable
        state slots.

        Delegates to zero-sync ``commit_v41_spec_state(accepted_lengths, tx, ...)`` when
        ``snapshot`` is a ``V41SpecTransaction``; otherwise runs an exact PyTorch rollback
        handling split ``[window_size * 576 | window_size * 8]`` FP8 ring wrap-around,
        ``r2`` parity, ``engram_history``, and negative padded ``state_offsets``.
        """
        if snapshot is None:
            expected = getattr(self, '_expect_spec_tx', False)
            self._expect_spec_tx = False
            snapshot = self._pending_spec_tx
            self._pending_spec_tx = None
            if verify_input_ids is None and verify_compressed_ids is None:
                verify_input_ids = self._pending_spec_verify_input_ids
            self._pending_spec_verify_input_ids = None
            if snapshot is None:
                if expected and seq_length.numel() > 0 and bool((seq_length > 1).any().item()):
                    raise RuntimeError(
                        'DeepSeek-V4.1 multi-token speculative verification is missing its rollback snapshot.'
                    )
                return False
        else:
            self._expect_spec_tx = False

        if not isinstance(snapshot, Mapping):
            win_t = self._resolve_stacked_state_cache(state_caches, V41_WINDOW_KV_CACHE_NAME, expected_ndim=4)
            r2_t = self._resolve_stacked_state_cache(state_caches, V41_COMPRESS_STATE_R2_CACHE_NAME, expected_ndim=5)
            eng_t = self._resolve_stacked_state_cache(state_caches, V41_ENGRAM_HISTORY_CACHE_NAME, expected_ndim=2)
            comp_ids = (
                self._map_verify_compressed_ids(
                    verify_input_ids, verify_compressed_ids, verify_image_mask, eng_t.device, eng_t.dtype
                )
                if eng_t is not None
                else None
            )
            snap_slot = getattr(snapshot, 'slot', None)
            if snap_slot is not None and snap_slot.numel() > accepted_lengths.numel():
                # Graph capture includes padded rows with negative state slots.
                accepted_lengths = torch.nn.functional.pad(
                    accepted_lengths.reshape(-1), (0, snap_slot.numel() - accepted_lengths.numel()))
            self._attn_impl.commit_spec_state(
                accepted_lengths,
                snapshot,
                window_state_fp8=win_t,
                r2_state=r2_t,
                engram_history=eng_t,
                verify_compressed_ids=comp_ids,
                dead_token_id=EngramHasher.DEAD,
            )
            return True

        slots_host = [int(x) for x in state_offsets.reshape(-1).tolist()]
        hist_host = [int(x) for x in history_lengths.reshape(-1).tolist()]
        q_host = [int(x) for x in seq_length.reshape(-1).tolist()]
        acc_host = [int(x) for x in accepted_lengths.reshape(-1).tolist()]
        bsz = len(slots_host)
        cu_q_host = [0] * (bsz + 1)
        for b, q in enumerate(q_host):
            cu_q_host[b + 1] = cu_q_host[b] + max(0, q)

        # 1. Window ring buffer rollback with split [W * 576 | W * 8] byte layout.
        win_layers = self._resolve_state_cache_layers(
            state_caches, V41_WINDOW_KV_CACHE_NAME, range(self.args.n_layers), per_layer_ndim=3
        )
        win_snaps = snapshot.get('window')
        if win_layers is not None and win_snaps is not None:
            for cache, snap_layer in zip(win_layers, win_snaps):
                num_slots, win_size, packed_dim = cache.shape
                if packed_dim != V4_PACKED_TOKEN_DIM:
                    raise ValueError(
                        f'Expected window packed dim {V4_PACKED_TOKEN_DIM}, got {packed_dim}.'
                    )
                cache_u8 = cache.view(torch.uint8).reshape(num_slots, win_size * packed_dim)
                val_end = win_size * _V41_WINDOW_VAL_BYTES
                cache_vals = cache_u8[:, :val_end].view(num_slots, win_size, _V41_WINDOW_VAL_BYTES)
                cache_scales = cache_u8[:, val_end:].view(num_slots, win_size, _V41_WINDOW_SCALE_BYTES)

                snap_dev = snap_layer if snap_layer.device == cache.device else snap_layer.to(cache.device)
                snap_u8 = snap_dev.view(torch.uint8).reshape(bsz, win_size * packed_dim)
                snap_vals = snap_u8[:, :val_end].view(bsz, win_size, _V41_WINDOW_VAL_BYTES)
                snap_scales = snap_u8[:, val_end:].view(bsz, win_size, _V41_WINDOW_SCALE_BYTES)

                for b in range(bsz):
                    slot = slots_host[b]
                    q = q_host[b]
                    if slot < 0 or q <= 0:
                        continue
                    h = hist_host[b]
                    a = max(0, min(acc_host[b], q))
                    if a >= q:
                        continue
                    accepted_ring = {(h + i) % win_size for i in range(a)}
                    rej_ring: list[int] = []
                    seen_rej: set[int] = set()
                    for i in range(a, q):
                        rp = (h + i) % win_size
                        if rp not in accepted_ring and rp not in seen_rej:
                            seen_rej.add(rp)
                            rej_ring.append(rp)
                    if rej_ring:
                        idx_t = torch.tensor(rej_ring, dtype=torch.long, device=cache.device)
                        cache_vals[slot, idx_t] = snap_vals[b, idx_t]
                        cache_scales[slot, idx_t] = snap_scales[b, idx_t]

        # 2. Ratio-2 compressor state rollback (even/odd parity slots).
        r2_lids = self._r2_source_layer_ids()
        r2_layers = self._resolve_state_cache_layers(
            state_caches, V41_COMPRESS_STATE_R2_CACHE_NAME, r2_lids, per_layer_ndim=4
        )
        r2_snaps = snapshot.get('r2')
        if r2_layers is not None and r2_snaps is not None:
            for lid, cache in zip(r2_lids, r2_layers):
                snap_layer = r2_snaps[lid]
                snap_dev = snap_layer if snap_layer.device == cache.device else snap_layer.to(cache.device)
                for b in range(bsz):
                    slot = slots_host[b]
                    q = q_host[b]
                    if slot < 0 or q <= 0:
                        continue
                    h = hist_host[b]
                    a = max(0, min(acc_host[b], q))
                    if a >= q:
                        continue
                    if a == 0:
                        cache[slot].copy_(snap_dev[b])
                        continue
                    new_end = h + a
                    last_even = ((new_end - 1) // 2) * 2 if new_end > 0 else -1
                    last_odd = (((new_end - 1) - 1) // 2) * 2 + 1 if new_end >= 2 else -1
                    written_even = ((h + q - 1) // 2) * 2 if h + q > 0 else -1
                    written_odd = (((h + q - 1) - 1) // 2) * 2 + 1 if h + q >= 2 else -1
                    if last_even < h:
                        cache[slot, :, 0, :].copy_(snap_dev[b, :, 0, :])
                    elif last_even != written_even and verify_r2_states is not None and lid in verify_r2_states:
                        kv_all, sc_all = verify_r2_states[lid]
                        tok_idx = cu_q_host[b] + (last_even - h)
                        cache[slot, 0, 0, :].copy_(kv_all[tok_idx].to(device=cache.device, dtype=cache.dtype))
                        cache[slot, 1, 0, :].copy_(sc_all[tok_idx].to(device=cache.device, dtype=cache.dtype))
                    if last_odd < h:
                        cache[slot, :, 1, :].copy_(snap_dev[b, :, 1, :])
                    elif last_odd != written_odd and verify_r2_states is not None and lid in verify_r2_states:
                        kv_all, sc_all = verify_r2_states[lid]
                        tok_idx = cu_q_host[b] + (last_odd - h)
                        cache[slot, 0, 1, :].copy_(kv_all[tok_idx].to(device=cache.device, dtype=cache.dtype))
                        cache[slot, 1, 1, :].copy_(sc_all[tok_idx].to(device=cache.device, dtype=cache.dtype))

        # 3. Engram rolling history rollback: tail of concat(pre_snap, accepted_compressed).
        eng_layers = self._resolve_state_cache_layers(
            state_caches, V41_ENGRAM_HISTORY_CACHE_NAME, (0,), per_layer_ndim=2
        )
        eng_snap = snapshot.get('engram')
        if eng_layers is not None and eng_snap is not None:
            eng_cache = eng_layers[0]
            eng_snap_dev = eng_snap if eng_snap.device == eng_cache.device else eng_snap.to(eng_cache.device)
            comp_ids = self._map_verify_compressed_ids(
                verify_input_ids, verify_compressed_ids, verify_image_mask, eng_cache.device, eng_cache.dtype
            )
            hist_w = eng_cache.size(-1)
            for b in range(bsz):
                slot = slots_host[b]
                q = q_host[b]
                if slot < 0 or q <= 0:
                    continue
                a = max(0, min(acc_host[b], q))
                if a >= q:
                    continue
                if a == 0:
                    eng_cache[slot].copy_(eng_snap_dev[b])
                elif comp_ids is not None:
                    accepted_comp = comp_ids[cu_q_host[b] : cu_q_host[b] + a]
                    combined = torch.cat((eng_snap_dev[b], accepted_comp), dim=0)
                    eng_cache[slot].copy_(combined[-hist_w:])
        return True

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Return whether ``name`` is excluded from Pass-1 streaming (symmetric
        across ranks)."""
        if name in self._engram_embed_names:
            return True
        if name.startswith(_UNUSED_PREFIXES):
            return True
        if not self.has_vision and (name in _IMAGE_EXACT_KEYS or name.startswith(_VISION_PREFIXES)):
            return True
        match = _LAYER_PREFIX_RE.match(name)
        if match is not None and int(match.group(1)) >= self.args.n_layers:
            return True
        return False

    def retained_cpu_engram(self):
        """Return CPU stores that survived level-2 sleep, including incomplete
        updates."""
        return {layer.layer_id: layer.engram.store for layer in self.layers
                if layer.engram is not None and layer.engram.store.placement == 'cpu'
                and layer.engram.store.weight is not None}

    def restore_cpu_engram(self, stores) -> bool:
        """Rebind retained mappings and report whether all layers are
        populated."""
        for lid, store in stores.items():
            engram = self.layers[lid].engram
            fresh = engram.store
            if (fresh.placement != 'cpu' or fresh.weight is not None or fresh.head_dim != store.head_dim
                    or fresh.num_embeddings != store.num_embeddings or fresh.block_size != store.block_size):
                raise RuntimeError(f'Incompatible Engram store after level-2 rebuild at layer {lid}')
            engram.store = store
            if store.is_loaded:
                self._loaded_external_keys.update(V41Engram.embed_tensor_names(lid))
            elif store._mutated_online and not store._weight_populated and not store._scale_populated:
                self._online_engram_invalidated_layers.add(lid)
        return all(layer.engram is None or layer.engram.store.is_loaded for layer in self.layers)

    def load_external_weights(
        self,
        model_path: str,
        runai_uri: str | None = None,
        device: torch.device | str | None = None,
        runai_config: dict | None = None,
        only_layers: set[int] | None = None,
    ) -> None:
        """Load paired external tables, optionally restricting Pass-2 to
        selected layers."""
        if model_path:
            self.config._model_path = model_path
        if self.engram_layout is None:
            return

        resolved_path = self._resolve_model_path(model_path)
        if not resolved_path:
            raise RuntimeError('DeepSeek-V4.1 load_external_weights requires a valid local metadata model_path.')
        if self.engram_hasher is None:
            if not _has_tokenizer_json(resolved_path):
                raise FileNotFoundError(
                    f'DeepSeek-V4.1 Engram requires tokenizer.json in {resolved_path!r}.'
                )
            self._init_engram_hasher(resolved_path, device=device)

        dist_ctx = get_dist_manager().current_context()
        tp_world_size, _ = get_tp_world_rank('attn')
        tp_group = dist_ctx.tp_group if tp_world_size > 1 else None
        target_dev = (
            torch.device(device)
            if device is not None
            else (self.layers[0].hc_attn_fn.device if len(self.layers) > 0 else torch.device('cpu'))
        )
        peer_group = None
        peer_cpu_group = None
        if getattr(self, 'engram_placement', 'cpu') == 'gpu' and target_dev.type == 'cuda':
            peer_ok, local_ws = check_intra_node_nvlink_p2p(device=target_dev)
            if peer_ok and local_ws > 1:
                peer_group = get_local_host_gpu_group()
                peer_cpu_group = get_local_host_cpu_group()
        for layer in self.layers:
            if layer.engram is None or (only_layers is not None and layer.layer_id not in only_layers):
                continue
            store = layer.engram.store
            weight_name, scale_name = V41Engram.embed_tensor_names(layer.layer_id)
            if store.is_loaded:
                self._loaded_external_keys.update((weight_name, scale_name))
                continue
            # An incomplete online pair must fail validation, never fall back to stale bytes.
            if (getattr(store, '_mutated_online', False)
                    and (store._weight_populated != store._scale_populated
                         or layer.layer_id not in getattr(self, '_online_engram_invalidated_layers', ()))):
                continue
            prefix = f'layers.{layer.layer_id}.engram.embed'
            layer.engram.load_embed_from_source(
                model_path=resolved_path,
                runai_uri=runai_uri,
                tensor_name_prefix=prefix,
                tp_group=tp_group,
                peer_group=peer_group,
                peer_cpu_group=peer_cpu_group,
                device=device,
                runai_config=runai_config,
            )
            if not layer.engram.store.is_loaded:
                raise RuntimeError(f'Failed to load external Engram weights for layer {layer.layer_id}.')
            self._loaded_external_keys.add(weight_name)
            self._loaded_external_keys.add(scale_name)
            getattr(self, '_online_engram_invalidated_layers', set()).discard(layer.layer_id)

        expected = self._engram_embed_names
        if only_layers is not None:
            expected = {name for lid in only_layers for name in V41Engram.embed_tensor_names(lid)}
        missing_external = expected - self._loaded_external_keys
        if missing_external:
            raise RuntimeError(f'Missing external Engram weights: {sorted(missing_external)}.')

    def _is_quantized(self) -> bool:
        """Return whether the model configuration enables weight
        quantization."""
        return getattr(self.config, 'quantization_config', None) is not None

    def expected_checkpoint_weight_names(self, include_external: bool = False) -> set[str]:
        """Return the exact set of checkpoint tensor names owned by this
        model."""
        args = self.args
        quantized = self._is_quantized()
        kv_sources = set(args.kv_source_layer_ids)
        idx_sources = set(args.index_source_layer_ids)
        engram_layers = set(self.engram_layout.layer_ids) if self.engram_layout is not None else set()

        expected = {'embed.weight', 'norm.weight', 'head.weight'}
        if self.has_vision:
            assert self.vision_args is not None
            expected.update(expected_vl_weight_names(self.vision_args))
        for lid in range(args.n_layers):
            prefix = f'layers.{lid}'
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
            if lid in kv_sources:
                expected.add(f'{prefix}.attn.compressor.norm.weight')
                expected.add(f'{prefix}.attn.compressor.wkv.weight')
                if args.compress_ratios[lid] > 1:
                    expected.add(f'{prefix}.attn.compressor.wgate.weight')
            if lid in idx_sources:
                expected.add(f'{prefix}.attn.indexer.wq_b.weight')
                if quantized:
                    expected.add(f'{prefix}.attn.indexer.wq_b.scale')
                expected.add(f'{prefix}.attn.indexer.weights_proj.weight')
                if lid in kv_sources:
                    expected.add(f'{prefix}.attn.indexer.wk.weight')
                    expected.add(f'{prefix}.attn.indexer.k_norm.weight')
            if lid in engram_layers:
                expected.add(f'{prefix}.engram.wkv.weight')
                if quantized:
                    expected.add(f'{prefix}.engram.wkv.scale')
                expected.add(f'{prefix}.engram.q_weight')
                expected.add(f'{prefix}.engram.k_weight')
                if include_external:
                    expected.update(V41Engram.embed_tensor_names(lid))
            for proj in ('w1', 'w2', 'w3'):
                expected.add(f'{prefix}.ffn.shared_experts.{proj}.weight')
                if quantized:
                    expected.add(f'{prefix}.ffn.shared_experts.{proj}.scale')
            experts = self.layers[lid].ffn.experts
            for eid in range(args.n_routed_experts):
                if _local_expert_id(experts, eid) is None:
                    continue
                for proj in ('w1', 'w2', 'w3'):
                    expected.add(f'{prefix}.ffn.experts.{eid}.{proj}.weight')
                    expected.add(f'{prefix}.ffn.experts.{eid}.{proj}.scale')
        return expected

    def get_missing_checkpoint_weights(self, include_external: bool = False) -> set[str]:
        """Return expected checkpoint keys that have not yet been loaded."""
        expected = self.expected_checkpoint_weight_names(include_external=include_external)
        loaded = self._loaded_checkpoint_keys
        if include_external:
            loaded = loaded | self._loaded_external_keys
        return expected - loaded

    @staticmethod
    def _has_external_engram_source(model_path: str | None, runai_uri: str | None) -> bool:
        """Return whether external Engram safetensors shards are available to
        load."""
        if runai_uri:
            return True
        if not model_path or not os.path.isdir(model_path):
            return False
        if os.path.isfile(os.path.join(model_path, 'model.safetensors.index.json')):
            return True
        if os.path.isfile(os.path.join(model_path, 'model.safetensors')):
            return True
        return any(name.endswith('.safetensors') for name in os.listdir(model_path))

    def _maybe_autoload_engram(self) -> None:
        """Single-rank fallback to auto-load frozen external Engram tables
        during finalization.

        Multi-rank engines must load external weights at build/wakeup time (outside
        ``process_weights_after_loading``) so no distributed collective can race a peer's
        manifest/finalization failure.
        """
        if self.engram_layout is None or len(self.layers) == 0:
            return
        invalidated = getattr(self, '_online_engram_invalidated_layers', ())
        # A missing online table must come from the retrying actor or an
        # explicit Pass-2 reload. Never mix in the original disk checkpoint.
        missing = {layer.layer_id for layer in self.layers
                   if layer.engram is not None and not layer.engram.store.is_loaded
                   and not layer.engram.store._mutated_online
                   and layer.layer_id not in invalidated}
        if not missing:
            return
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            return
        allow_autoload = (
            envs.env_to_bool('LMDEPLOY_ENGRAM_LOAD_ON_EMPTY_INIT', True)
            if 'LMDEPLOY_ENGRAM_LOAD_ON_EMPTY_INIT' in os.environ
            else bool(envs.engram_load_on_empty_init)
        )
        if not allow_autoload:
            return
        dev = self.layers[0].hc_attn_fn.device
        if dev.type == 'meta':
            return
        ext_ctx = self._external_weights_ctx or {}
        model_path = ext_ctx.get('model_path') or self._resolve_model_path()
        runai_uri = ext_ctx.get('runai_uri')
        runai_config = ext_ctx.get('runai_config')
        if not model_path or not self._has_external_engram_source(model_path, runai_uri):
            return
        if self.engram_hasher is None and not _has_tokenizer_json(model_path):
            return
        self.load_external_weights(model_path, runai_uri=runai_uri, device=dev, runai_config=runai_config,
                                   only_layers=missing)

    def validate_external_weights_ready(self) -> None:
        """Verify Engram hasher and external embedding stores are loaded before
        serving."""
        if self.engram_layout is None or len(self.layers) == 0:
            return
        if self.layers[0].hc_attn_fn.device.type == 'meta':
            return
        invalidated = getattr(self, '_online_engram_invalidated_layers', ())
        touched = getattr(self, '_online_engram_touched_layers', ())
        missing_layers = [
            layer.layer_id
            for layer in self.layers
            if layer.engram is not None and (
                not layer.engram.store.is_loaded
                or (layer.layer_id in invalidated and layer.layer_id not in touched))
        ]
        if missing_layers:
            raise RuntimeError(
                f'DeepSeek-V4.1 external Engram weights are not loaded for layer(s) {missing_layers}; '
                'ensure load_external_weights() ran before finalizing weights.'
            )
        if self.engram_hasher is None:
            model_path = self._resolve_model_path()
            if _has_tokenizer_json(model_path):
                self._init_engram_hasher(model_path, device=self.layers[0].hc_attn_fn.device)
            else:
                raise RuntimeError(
                    'DeepSeek-V4.1 Engram hasher is not initialized; '
                    'tokenizer.json is required via config._model_path or load_external_weights().'
                )

    def validate_weight_update(self):
        """Validate FP8, wo_a, and online Engram pairs before finalizing
        buffers."""
        super().validate_weight_update()
        engram_keys = getattr(self, '_online_engram_keys', set())
        for lid in getattr(self, '_online_engram_touched_layers', ()):
            missing = set(V41Engram.embed_tensor_names(lid)) - engram_keys
            if missing:
                raise RuntimeError(f'Unpaired online Engram table, missing {sorted(missing)}')

    def process_weights_after_loading(self) -> None:
        """Only publish an update after the last child and all dependent hooks
        succeeded."""
        self._clear_replay_tail_graphs()
        self._record_dirty_experts()
        try:
            if self._in_online_weight_update:
                self._sync_distributed_capabilities()
            self._finalize_weights()
            if not self._in_online_weight_update:
                self._sync_distributed_capabilities()
            if self._in_online_weight_update:
                self._last_update_touched_moe_layers = self._online_update_touched_moe_layers.copy()
                self._online_update_touched_moe_layers.clear()
                online_engram = getattr(self, '_online_update_touched_engram_layers', None)
                if online_engram is not None:
                    self._last_update_touched_engram_layers = online_engram.copy()
                    online_engram.clear()
            self._online_update_aborted = False
        except BaseException:
            if self._in_online_weight_update and not self._wrote_weights_in_update:
                self.abort_weight_update(force=False)
            else:
                self._weights_materialized = False
                if self._in_online_weight_update:
                    self._online_update_aborted = True
                    self._invalidate_online_engram()
                    self._requires_full_reload = True
                    self._has_completed_initial_load = False
            raise
        finally:
            self._in_online_weight_update = False
            self._clear_online_fp8_pairs()

    def _finalize_weights(self):
        """Finalize deferred weight buffers such as paired wo_a FP8 scales."""
        self.validate_weight_update()
        validating_initial = not self._has_completed_initial_load and (
            bool(self._loaded_checkpoint_keys) or self._in_online_weight_update
            or getattr(self, '_requires_full_reload', False)
        )
        if validating_initial:
            missing = self.get_missing_checkpoint_weights(include_external=False)
            if missing:
                sample = sorted(missing)[:10]
                raise RuntimeError(
                    f'Missing {len(missing)} DeepSeek-V4.1 checkpoint weights (first {len(sample)}: {sample}).'
                )
        children_updated = bool(self.layers) and all(layer._updated_since_load for layer in self.layers)
        self._refresh_derived_weights(skip_children=children_updated)
        for layer in self.layers:
            experts = layer.ffn.experts
            if experts._aborted_dirty or (experts.gate_up.weight.is_cuda
                                          and getattr(experts.impl, 'requires_weight_repack', False)
                                          and not experts.impl._repacked):
                raise RuntimeError('V4.1 expert recovery is incomplete. Reload all affected experts.')
            layer._updated_since_load = False
        if validating_initial:
            self._maybe_autoload_engram()
            self.validate_external_weights_ready()
            self._has_completed_initial_load = True
            self._requires_full_reload = False
            if self._in_online_weight_update:
                self._initial_load_completed_this_update = True
            self._auto_quantized_scale_keys.clear()
        elif self._in_online_weight_update:
            self.validate_external_weights_ready()
        if len(self.layers) == 0:
            self._weights_materialized = True
            return
        dev = self.layers[0].hc_attn_fn.device
        if dev.type != 'meta':
            self._weights_materialized = True
        if dev.type != 'cuda':
            return
        args = self.args
        if (
            not self.enable_deterministic
            and not self._shifted_mhc_warmed
            and self._hc_impl.can_use_shifted_mhc(1, args.hc_mult, args.dim, args.hc_sinkhorn_iters, self.dtype, dev)
        ):
            self._hc_impl.warmup_shifted_mhc(dev, args.norm_eps, args.dim)
            self._shifted_mhc_warmed = True
        if self.engram_layout is not None:
            self._ensure_engram_stream(dev)

    @classmethod
    def rename_weight(cls, name: str) -> str:
        """Canonicalize the HF output head before manifest and duplicate
        checks."""
        return 'head.weight' if name == 'lm_head.weight' else name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Strictly load Pass-1 checkpoint weights (no ``model.`` prefix)."""
        try:
            self._load_checkpoint_bucket(weights)
        except Exception:
            if self._in_online_weight_update:
                self.abort_weight_update(force=False)
            raise

    def _load_checkpoint_bucket(self, weights):
        """Partition and load one checkpoint bucket into regular and Engram
        targets."""
        for layer in self.layers:
            layer._updated_since_load = False
        if not self._in_online_weight_update:
            self._load_regular_weights(weights)
            return

        regular, embeds = [], []
        for item in weights:
            (embeds if item[0] in self._engram_embed_names else regular).append(item)
        engram_frozen = os.getenv('LMDEPLOY_V41_ENGRAM_FROZEN', '1').strip().lower() not in ('0', 'false', 'off', 'no')
        if engram_frozen and embeds:
            raise RuntimeError(
                'Online Engram embedding updates are frozen (LMDEPLOY_V41_ENGRAM_FROZEN=1; '
                f'received {[name for name, _ in embeds[:4]]}).'
            )
        error = None
        try:
            self._load_regular_weights(regular)
        except Exception as exc:
            error = exc
        if not engram_frozen and embeds:
            self._check_engram_manifest(embeds)
            for name, tensor in embeds:
                layer = self.layers[int(name.split('.')[1])]
                store = layer.engram.store
                before = store.online_write_generation
                first_touch = layer.layer_id not in self._online_engram_touched_layers
                try:
                    layer.engram.load_online_embed_tensor(name, tensor, tx_id=self._online_update_tx_id,
                                                         prior_error=str(error) if error is not None else None)
                finally:
                    if store.online_write_generation != before:
                        self._mark_online_write()
                        self._online_engram_touched_layers.add(layer.layer_id)
                        self._online_update_touched_engram_layers.add(layer.layer_id)
                        if first_touch:
                            # Writing one half of a pair invalidates the partner half until it is also updated.
                            if name.endswith('.weight'):
                                store._scale_populated = False
                            elif name.endswith('.scale'):
                                store._weight_populated = False
                            for key in V41Engram.embed_tensor_names(layer.layer_id):
                                if key != name:
                                    self._loaded_external_keys.discard(key)
                self._online_engram_keys.add(name)
                self._loaded_external_keys.add(name)
        if error is not None:
            raise error

    def _check_engram_manifest(self, embeds):
        # A missing or reordered tensor cannot be detected by a per-tensor vote alone.
        # Prefer a full-world CPU group in multi-node deployments so all nodes agree.
        """Verify that all distributed ranks received consistent Engram
        shards."""
        if self.engram_layout is None or not torch_dist.is_initialized():
            return
        eng = next((layer.engram for layer in self.layers if layer.engram is not None), None)
        if eng is None:
            return
        pg = eng.store._shm_pg
        if eng.store.has_peer:
            peer = eng.store._peer_handle
            pg = peer.peer_cpu_pg if peer.peer_cpu_pg is not None else peer.peer_gpu_pg
        if pg is None:
            return
        if torch_dist.get_world_size() > torch_dist.get_world_size(pg):
            from lmdeploy.pytorch.models.deepseek_v41.engram_loader import _get_world_cpu_group
            pg = _get_world_cpu_group()
        manifest = (self._online_update_tx_id, tuple(name for name, _ in embeds))
        statuses = [None] * torch_dist.get_world_size(pg)
        torch_dist.all_gather_object(statuses, manifest, group=pg)
        if any(item != manifest for item in statuses):
            raise RuntimeError('Online Engram update aborted: bucket manifest mismatch')

    def _load_weights_engram(self, name: str, weight: torch.Tensor, params_dict: dict[str, nn.Parameter]) -> None:
        """Load Engram projection and norm parameters for one layer."""
        target_name = name[:-6] + '.weight_scale_inv' if name.endswith('.scale') else name
        if target_name not in params_dict:
            raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')
        param = params_dict[target_name]
        load_weight(param, weight)
        self._maybe_mark_auto_quantized_scale(name, weight, param)

    def _load_regular_weights(self, weights):
        """Load standard non-Engram checkpoint parameters into model
        weights."""
        params_dict = dict(self.named_parameters())
        # A tied parameter appears only once in named_parameters().
        params_dict['head.weight'] = self.head.weight
        for name, loaded_weight in weights:
            if name == 'lm_head.weight':
                name = self.rename_weight(name)
            if name == 'head.weight' and hasattr(self.head, 'vocab_size_padded') and not self._in_online_weight_update:
                # Online updates validate in _load_checkpoint_tensor. Validate
                # initial streams too, before slicing could hide a short shard.
                self._validate_destination(name, self.head.weight, loaded_weight, None)
            if name in self._engram_embed_names:
                continue
            if self.is_unused_checkpoint_weight(name):
                continue
            self._load_checkpoint_tensor(name, name, loaded_weight, params_dict)
            self._record_checkpoint_field(name, name)
