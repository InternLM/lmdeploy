# Copyright (c) OpenMMLab. All rights reserved.
import dataclasses
import enum
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import gcd
from typing import Any, Literal

import torch

from lmdeploy.messages import (
    _TRACKED_CACHE_DEFAULTS,
    KVTransferConfig,
    PytorchEngineConfig,
    QuantPolicy,
    _UnsetInt,
)
from lmdeploy.pytorch import envs
from lmdeploy.pytorch.disagg.config import EngineRole, MigrationBackend
from lmdeploy.pytorch.utils import maybe_register_config_serialize_by_value
from lmdeploy.utils import get_logger, is_bf16_supported

logger = get_logger('lmdeploy')
field = dataclasses.field


def validate_replayssm_config(buffer_len: int, num_spec_tokens: int) -> None:
    """Validate history capacity against the configured verification window."""
    if buffer_len not in (8, 16, 32):
        raise ValueError('replayssm_buffer_len must be one of 8, 16, or 32.')
    if num_spec_tokens < 0:
        raise ValueError('num_spec_tokens must be nonnegative.')
    tmax = num_spec_tokens + 1
    if num_spec_tokens > 0 and buffer_len < 2 * tmax:
        raise ValueError('MTP ReplaySSM requires replayssm_buffer_len >= '
                         '2 * (num_speculative_tokens + 1), got '
                         f'L={buffer_len}, Tmax={tmax}.')


def _parse_compressed_tensors_config(quant_config: Mapping[str, Any]):
    """Parse the pre-packed W4A16 metadata needed by the inference backend."""
    if quant_config.get('format') != 'pack-quantized':
        raise ValueError('Only compressed-tensors `pack-quantized` format is supported.')
    if quant_config.get('quantization_status') != 'compressed':
        raise ValueError('Compressed-tensors checkpoint must have `compressed` status.')

    config_groups = quant_config.get('config_groups')
    if not isinstance(config_groups, Mapping) or set(config_groups) != {'group_0'}:
        raise ValueError('Compressed-tensors config must contain exactly `config_groups.group_0`.')
    group = config_groups['group_0']
    if not isinstance(group, Mapping) or group.get('targets') != ['Linear']:
        raise ValueError('Compressed-tensors `group_0` must target `Linear`.')
    if group.get('input_activations') is not None or group.get('output_activations') is not None:
        raise ValueError('Compressed-tensors activation quantization is not supported.')

    weights = group.get('weights')
    expected_weights = {
        'num_bits': 4,
        'group_size': 32,
        'strategy': 'group',
        'symmetric': True,
        'dynamic': False,
        'type': 'int',
    }
    if not isinstance(weights, Mapping):
        raise ValueError('Compressed-tensors `group_0.weights` must be an object.')
    for key, expected in expected_weights.items():
        if weights.get(key) != expected:
            raise ValueError(
                f'Unsupported compressed-tensors `{key}`: expected {expected!r}, got {weights.get(key)!r}.')

    ignored_layers = quant_config.get('ignore', [])
    if not isinstance(ignored_layers, list) or not all(isinstance(rule, str) for rule in ignored_layers):
        raise ValueError('Compressed-tensors `ignore` must be a list of strings.')
    return weights['num_bits'], weights['group_size'], ignored_layers


def _matches_compressed_tensors_ignore(rule: str, prefix: str) -> bool:
    if rule.startswith('re:'):
        return re.match(rule[3:], prefix) is not None
    return rule == prefix


def normalize_cudagraph_capture_batch_sizes(capture_sizes: list[int] | None, max_batches: int) -> list[int] | None:
    """Normalize configured cudagraph capture batch sizes."""
    if capture_sizes is None:
        return None

    assert len(capture_sizes) > 0, 'cudagraph_capture_batch_sizes should not be empty'
    assert all(isinstance(size, int) and size > 0 for size in capture_sizes), (
        'cudagraph_capture_batch_sizes should be positive integers')

    capture_sizes = sorted({size for size in capture_sizes if size <= max_batches})
    assert len(capture_sizes) > 0, (
        'cudagraph_capture_batch_sizes should contain at least one value '
        f'<= max_batch_size ({max_batches})')
    if capture_sizes[-1] != max_batches:
        capture_sizes.append(max_batches)
    return capture_sizes


def _update_torch_dtype(config: 'ModelConfig', dtype: str, device_type: str = 'auto'):
    """Update the torch dtype from the model config.

    Args:
        config (ModelConfig): The input model config.
        dtype (str): user specified data type. Refer to
            `PyTorchEngineConfig.dtype` for detailed info
        device_type (str): The device type. Refer to `PyTorchEngineConfig.device_type` for detailed info
    """
    quantization_config = getattr(config.hf_config, 'quantization_config', None) or dict()
    quant_method = quantization_config.get('quant_method', None)
    if quant_method == 'awq':
        logger.debug('set torch_dtype to float16 for awq.')
        config.hf_config.torch_dtype = 'float16'
        config.dtype = torch.float16
        return config

    torch_dtype = getattr(config.hf_config, 'dtype', None)
    if torch_dtype is None and hasattr(config.hf_config, 'text_config'):
        torch_dtype = getattr(config.hf_config.text_config, 'dtype', None)

    if torch_dtype is None:
        torch_dtype = getattr(config.hf_config, 'torch_dtype', None)

    # deal with case when torch_dtype is not string but torch.dtype
    if isinstance(torch_dtype, torch.dtype):
        torch_dtype = str(torch_dtype).split('.')[1]

    if torch_dtype is None:
        _dtype = 'float16' if dtype == 'auto' else dtype
        logger.warning('Model config does not have `torch_dtype`,'
                       f' use: {_dtype}')
        torch_dtype = _dtype
        # update hf_config as well
        setattr(config.hf_config, 'torch_dtype', torch_dtype)
    else:
        if torch_dtype == 'bfloat16' and not is_bf16_supported(device_type):
            torch_dtype = 'float16'
        # change to user specified data type if it is not 'auto'
        if dtype == 'auto':
            torch_dtype = torch_dtype if torch_dtype in ['float16', 'bfloat16'] else 'float16'
        else:
            torch_dtype = dtype

    resolved_dtype = getattr(torch, torch_dtype, None)
    if not isinstance(resolved_dtype, torch.dtype):
        raise ValueError(f'Invalid torch dtype "{torch_dtype}" resolved from model config; '
                         'expected a torch.dtype attribute on torch.')
    config.dtype = resolved_dtype

    return config


@dataclass
class BackendConfig:
    """Backend config."""
    eager_mode: bool = True
    device_type: str = 'cuda'
    piecewise_cudagraph_max_tokens: int | None = None
    enable_deterministic: bool = False
    moe_backend: str = 'default'
    model_loader_extra_config: dict[str, Any] | None = None


@dataclass
class ModelCapabilities:
    supports_mixed_prefill_decode: bool = False
    default_mixed_prefill_decode: bool = False
    supports_stateful_mixed_prefill_decode: bool = False
    mixed_prefill_min_final_chunk_tokens: int = 0
    mixed_prefill_chunk_alignment: int = 0
    mixed_prefill_reference_tokens: int = 512
    mixed_prefill_sparse_kv_cap: int = 0


@dataclass(kw_only=True)
class MixedPrefillConfig:
    enable_mixed_prefill_decode: bool = False
    max_mixed_prefill_tokens: int = 0
    mixed_prefill_target_step_ms: float = 16.0
    mixed_prefill_min_final_chunk_tokens: int = 0
    mixed_prefill_chunk_alignment: int = 0
    capabilities: ModelCapabilities = field(default_factory=ModelCapabilities)

    def resolve_mixed(self, capabilities: ModelCapabilities, explicit: bool, *, warn: bool = True):
        self.capabilities = capabilities
        was_explicit_on = explicit and self.enable_mixed_prefill_decode
        requested = self.enable_mixed_prefill_decode or (not explicit and capabilities.default_mixed_prefill_decode)
        self.enable_mixed_prefill_decode = requested and capabilities.supports_mixed_prefill_decode
        if warn and was_explicit_on and not self.enable_mixed_prefill_decode:
            logger.warning(
                'Disabling explicitly requested enable_mixed_prefill_decode=True '
                '(model does not declare supports_mixed_prefill_decode=True); '
                'falling back to separate prefill and decode turns.'
            )
        self.mixed_prefill_min_final_chunk_tokens = capabilities.mixed_prefill_min_final_chunk_tokens
        self.mixed_prefill_chunk_alignment = capabilities.mixed_prefill_chunk_alignment


@dataclass
class SchedulerConfig(MixedPrefillConfig):
    """Config of scheduler."""

    max_batches: int
    max_session_len: int
    max_request_output_len: int = 512
    eviction_type: str = 'recompute'
    prefill_interval: int = 16
    max_active_adapters: int = 64
    max_prefill_token_num: int = 8192

    def compute_mixed_prefill_budget(self, num_decode_seqs: int, max_batch: int | None = None, *,
                                     active_decode_seqs=None, waiting_seq=None,
                                     max_prefill_token_num: int | None = None, decode_width: int = 1,
                                     capabilities: ModelCapabilities | None = None) -> int:
        """Conservative starting policy, not a device-independent latency
        guarantee.

        Charge the full verification width before admission. In automatic mode, scale the model's 16 ms reference chunk
        by free batch fraction and KV read pressure. Sparse models can bound the history read per sequence. The
        scheduler separately enforces actual KV and state availability.
        """
        capacity = self.max_batches if max_batch is None else max_batch
        limit = self.max_prefill_token_num if max_prefill_token_num is None else max_prefill_token_num
        width = max(1, decode_width)
        room = limit - num_decode_seqs * width
        if num_decode_seqs >= capacity or room <= 0:
            return 0
        if self.max_mixed_prefill_tokens > 0:
            return max(0, min(room, self.max_mixed_prefill_tokens))
        caps = self.capabilities if capabilities is None else capabilities
        ref_tokens = max(1, getattr(caps, 'mixed_prefill_reference_tokens', 512) or 512)
        kv_cap = max(0, getattr(caps, 'mixed_prefill_sparse_kv_cap', 0) or 0)

        def history_cost(seq):
            length = getattr(seq, 'num_history_ids', 0)
            return min(length, kv_cap) if kv_cap else length

        history = sum(history_cost(seq) for seq in (active_decode_seqs or ()))
        prompt_history = history_cost(waiting_seq)
        pressure = 1 + history / 131072 + prompt_history / 32768 + num_decode_seqs * (width - 1) / capacity
        estimate = ref_tokens * (self.mixed_prefill_target_step_ms / 16) * (1 - num_decode_seqs / capacity) / pressure
        return max(0, min(room, int(estimate)))


def compute_mixed_prefill_budget(active_decode_seqs, waiting_seq=None, *, max_mixed_prefill_tokens: int = 0,
                                 max_prefill_token_num: int = 8192, max_batches: int = 64,
                                 decode_width: int = 1, target_step_ms: float = 16.0,
                                 capabilities: ModelCapabilities | None = None) -> int:
    config = SchedulerConfig(max_batches, 0, max_mixed_prefill_tokens=max_mixed_prefill_tokens,
                             max_prefill_token_num=max_prefill_token_num, mixed_prefill_target_step_ms=target_step_ms)
    return config.compute_mixed_prefill_budget(len(active_decode_seqs), active_decode_seqs=active_decode_seqs,
                                               waiting_seq=waiting_seq, decode_width=decode_width,
                                               capabilities=capabilities)


@dataclass
class CacheConfig(MixedPrefillConfig):
    """Config of key value cache."""

    max_batches: int
    block_size: int  # Physical tokens per rank; logical block size is block_size * dcp.
    num_cpu_blocks: int
    num_gpu_blocks: int
    kernel_block_size: int = -1
    dcp: int = 1
    window_size: int = -1
    cache_max_entry_count: float = 0.8
    max_prefill_token_num: int = 8192
    cudagraph_capture_batch_sizes: list[int] | None = None
    enable_prefix_caching: bool = False
    quant_policy: QuantPolicy = QuantPolicy.NONE
    device_type: str = 'cuda'
    num_state_caches: int = None
    # Internal geometry derived from the model/backend state layout at startup.
    compact_state_capacity: 'SSMStateCapacity | None' = None
    prefix_cache_state_budget: int = _UnsetInt(0)
    prefix_cache_decode_state_interval: int = 0
    prefix_cache_decode_save_first: bool = False
    prefix_cache_decode_store_last_only: bool = field(default=False, kw_only=True)
    prefill_save_alignment: int = _UnsetInt(1024)
    prefill_save_last_only: bool | None = None
    mooncake_state_save_slots: int = 8
    # Model-owned checkpoint validity constraint, independent of prefill chunking.
    prefix_cache_block_aligned: bool = False
    prefix_cache_token_lookahead: int = 0
    # Model-supported non-compact internal prefill checkpoint stride (0 keeps legacy cuts).
    internal_prefill_checkpoint_stride: int = 0
    # Requested feature flag; validated before allocating model/cache resources.
    enable_replayssm: bool = False
    replayssm_buffer_len: int = 16
    states_shapes: list[tuple] = field(default_factory=list)
    store_state_specs: tuple['StateCacheSpec', ...] | None = None

    # reserved blocks for dummy inputs, init to 0 for unit test.
    num_reserved_gpu_blocks: int = 0

    # For PD Disaggregation
    role: EngineRole = EngineRole.Hybrid
    migration_backend: MigrationBackend = MigrationBackend.DLSlime
    kv_transfer_config: KVTransferConfig | None = None
    requires_single_prefill: bool = False
    # Only set on the target after validating the resolved DFlash2 pair.
    dflash2_piecewise: bool = False
    swa_recovery_policy: Literal['hot_swa_plus_bounded_replay', 'always_bounded_replay', 'exact'] | None = None
    encoder_swa_bounded_replay: Literal['off', 'mask', 'compact'] | None = None
    decoder_swa_bounded_replay: Literal['off', 'mask', 'compact'] | None = None
    hot_swa_pool_backend: Literal['host', 'hbm'] | None = None
    hot_swa_pool_slots: int | None = None
    hot_swa_ttl_sec: float | None = None
    swa_alignment: int = 0
    swa_window_size: int = 0
    swa_require_exact: bool = False
    swa_allow_approx_in_exact: bool = False
    hot_swa_layers: int = 0
    mixed_explicit: bool = field(default=False, kw_only=True)
    max_session_len: int | None = None
    # Extra positions visible to decode kernels before stopping is checked.
    decode_lookahead: int = 0

    def resolve_session_len(self, session_len: int | None, *, min_reserved_tokens: int = 0) -> int:
        """Limit a session to the usable unsharded cache, reserving one spare
        block."""
        block_size = self.block_size * self.dcp
        capacity = (self.num_gpu_blocks - self.num_reserved_gpu_blocks) * block_size
        if 0 < self.window_size <= capacity:
            capacity = (1 << 63) - 1
        limit = capacity - max(block_size, min_reserved_tokens)
        return limit if session_len is None else min(limit, session_len)

    @property
    def bounded_swa(self) -> bool:
        return self.swa_alignment > 0 and self.swa_recovery_policy in (
            'hot_swa_plus_bounded_replay', 'always_bounded_replay')

    @property
    def hot_swa_enabled(self) -> bool:
        return (self.bounded_swa and self.enable_prefix_caching
                and self.swa_recovery_policy == 'hot_swa_plus_bounded_replay' and bool(self.hot_swa_pool_slots))

    def bind_store_state_specs(self, specs):
        """Resolve the intersection of resumable and transferable named
        state."""
        self.store_state_specs = tuple(spec for spec in specs if spec.prefix_checkpoint and spec.store_cacheable)

    @property
    def has_store_checkpoints(self) -> bool:
        if self.store_state_specs is not None:
            return bool(self.store_state_specs)
        return bool(self.states_shapes) and not self.bounded_swa

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _TRACKED_CACHE_DEFAULTS:
            unset = self.__dict__.get('_unset_cache_fields')
            if unset is None:
                unset = set()
                object.__setattr__(self, '_unset_cache_fields', unset)
            if isinstance(value, _UnsetInt) or value is None:
                unset.add(name)
                value = _TRACKED_CACHE_DEFAULTS[name]
            else:
                unset.discard(name)
        object.__setattr__(self, name, value)

    def __post_init__(self):
        """Post init."""
        assert self.dcp >= 1, 'invalid dcp'
        if self.migration_backend == MigrationBackend.Mooncake:
            if self.dcp != 1 or self.num_cpu_blocks:
                raise ValueError('Mooncake PD requires DCP=1 and GPU-only cache allocation.')
            if (self.role == EngineRole.Decode and self.use_mooncake_store
                    and self.kv_transfer_config.kv_role != 'kv_producer'):
                raise ValueError('Mooncake PD decode Store must use kv_producer.')
        assert self.prefix_cache_state_budget >= 0, 'invalid prefix_cache_state_budget'
        assert self.prefix_cache_decode_state_interval >= 0, 'invalid prefix_cache_decode_state_interval'
        assert self.prefill_save_alignment > 0, 'invalid prefill_save_alignment'
        assert self.mooncake_state_save_slots > 0, 'invalid mooncake_state_save_slots'
        if self.window_size > 1 and self.enable_prefix_caching:
            logger.warning('Prefix caching is not available for window attention.')
            self.enable_prefix_caching = False
        if self.kernel_block_size == -1:
            self.kernel_block_size = self.block_size
        if self.prefix_cache_decode_state_interval > 0:
            assert self.prefix_cache_decode_state_interval % self.block_size == 0, (
                'prefix_cache_decode_state_interval must be a multiple of block_size')
        self.cudagraph_capture_batch_sizes = normalize_cudagraph_capture_batch_sizes(
            self.cudagraph_capture_batch_sizes, self.max_batches)

    @property
    def use_mooncake_store(self) -> bool:
        """Whether this engine uses the Mooncake Store connector."""
        config = self.kv_transfer_config
        return (config is not None and config.is_kv_transfer_instance
                and config.kv_connector == 'MooncakeStoreConnector')

    @property
    def num_store_state_caches(self) -> int:
        """Reserved tail slots, excluded from runtime and local APC
        allocation."""
        if self.has_store_checkpoints and self.use_mooncake_store and self.kv_transfer_config.is_kv_producer:
            return self.mooncake_state_save_slots
        return 0

    @property
    def needs_prefix_cache_identity(self) -> bool:
        """Local APC and Mooncake Store need stable multimodal identities."""
        return self.enable_prefix_caching or self.use_mooncake_store

    @property
    def store_checkpoint_interval(self) -> int:
        """Spacing for optional tail-relative Mooncake prefill checkpoints."""
        if (not self.use_mooncake_store or not self.kv_transfer_config.is_kv_producer
                or not self.prefill_save_last_only or self.compact_state_capacity is None
                or self.compact_state_capacity.runtime_is_auxiliary):
            return 0
        if envs.store_checkpoint_keep < -1:
            raise ValueError('LMDEPLOY_STORE_CHECKPOINT_KEEP must be -1 or a nonnegative grid point count')
        interval = envs.store_checkpoint_interval
        if interval <= 0 or envs.store_checkpoint_keep == 0:
            return 0
        if interval % 64 or interval % self.prefill_save_alignment:
            raise ValueError('Store checkpoint interval must align to both the compact stride (64) '
                             'and prefill saves')
        return interval

    def validate_decode_store_layout(self) -> None:
        """Check the requested policy after the model's state layout is
        resolved."""
        if self.prefix_cache_decode_store_last_only and self.compact_state_capacity is None and not self.bounded_swa:
            raise ValueError('--prefix-cache-decode-store-last-only requires the compact state layout. '
                             'Remove this option for the legacy layout.')

    @property
    def defer_decode_store_save(self) -> bool:
        """Only hybrid Store producers with a decode phase can defer
        publication."""
        return bool(self.prefix_cache_decode_store_last_only and self.enable_decode_checkpoints
                    and self.num_store_state_caches
                    and self.role != EngineRole.Prefill)

    @property
    def enable_decode_checkpoints(self) -> bool:
        """Whether an SSM cache owner can save accepted decode states."""
        return bool(self.has_store_checkpoints and (self.enable_prefix_caching or self.num_store_state_caches)
                    and (self.prefix_cache_decode_save_first or self.prefix_cache_decode_state_interval))

    @property
    def lookup_alignment(self) -> int:
        """Reusable Store boundaries can be coarser than individual KV
        pages."""
        if self.has_store_checkpoints:
            return self.state_lookup_alignment
        return self.swa_alignment if self.swa_alignment > 0 else self.block_size

    @property
    def state_lookup_alignment(self) -> int:
        """Cover prefill, decode and retry boundaries; interval 0 keeps prefill
        alignment."""
        return gcd(self.prefill_save_alignment, self.prefix_cache_decode_state_interval)


class TPMode(enum.Enum):
    """TP Mode."""
    DEFAULT = enum.auto()
    DP_TP = enum.auto()


@dataclass
class DistConfig:
    dp: int = 1
    ep: int = 1
    dp_rank: int = 0
    enable_microbatch: bool = False
    enable_eplb: bool = False
    world_size: int = 1

    # tp
    tp: int = 1  # default tp, equal to attn_tp
    dcp: int = 1  # decode context parallelism inside attention tp
    attn_tp: int = None  # tp for attention
    mlp_tp: int = None  # tp for mlp
    moe_tp: int = None  # tp for moe

    # tp mode
    mlp_tp_mode: TPMode = TPMode.DEFAULT
    moe_tp_mode: TPMode = TPMode.DEFAULT

    # communication
    communication_backend: Literal['nccl', 'auto'] = 'nccl'
    enable_deterministic: bool = False

    def __post_init__(self):
        """Post init."""
        assert self.dp_rank < self.dp
        assert self.dp >= 1
        assert self.dcp >= 1

        dp = self.dp
        tp = self.tp
        ep = self.ep

        # ignore layer to for dp==1
        if dp == 1:
            self.mlp_tp = None
            self.attn_tp = None
            self.moe_tp = None

        # mlp and moe tp
        self.mlp_tp = self.mlp_tp or tp
        self.moe_tp = self.moe_tp or (1 if ep > 1 else self.mlp_tp)

        # world_size
        world_size = ep if ep > 1 else max(self.mlp_tp, self.moe_tp)
        self.world_size = world_size
        assert (world_size >= dp and world_size % dp == 0), (f'world_size {world_size}, dp {dp}')
        assert (world_size >= ep and world_size % ep == 0), (f'world_size {world_size}, ep {ep}')
        assert (world_size >= self.mlp_tp
                and world_size % self.mlp_tp == 0), (f'world_size {world_size}, mlp_tp {self.mlp_tp}')
        assert (world_size >= self.moe_tp
                and world_size % self.moe_tp == 0), (f'world_size {world_size}, moe_tp {self.moe_tp}')

        # attn tp
        self.attn_tp = self.attn_tp or self.world_size // dp
        self.tp = self.attn_tp
        if self.dcp > 1:
            if self.attn_tp * dp != world_size:
                raise ValueError(f'DCP requires attn_tp ({self.attn_tp}) times dp ({dp}) '
                                 f'to equal world_size ({world_size})')
            assert self.attn_tp % self.dcp == 0, (
                f'attn_tp {self.attn_tp} must be divisible by dcp {self.dcp}')
            if ep > 1 and self.moe_tp != 1:
                raise ValueError('DCP with expert parallelism requires moe_tp_size=1')
        if self.mlp_tp > 1:
            assert (self.mlp_tp >= self.attn_tp
                    and self.mlp_tp % self.attn_tp == 0), (f'mlp_tp {self.mlp_tp}, attn_tp {self.attn_tp}')
        if self.moe_tp > 1:
            assert (self.moe_tp >= self.attn_tp
                    and self.moe_tp % self.attn_tp == 0), (f'moe_tp {self.moe_tp}, attn_tp {self.attn_tp}')
        assert (world_size >= self.attn_tp
                and world_size % self.attn_tp == 0), (f'world_size {world_size}, attn_tp {self.attn_tp}')

        # tp mode
        self.mlp_tp_mode = TPMode.DEFAULT if (self.mlp_tp in [1, self.attn_tp]) else TPMode.DP_TP
        self.moe_tp_mode = TPMode.DEFAULT if (self.moe_tp in [1, self.attn_tp]) else TPMode.DP_TP

    def get_tp_by_layer(self, layer_type: str):
        """Get tp by layer type."""
        if layer_type == 'attn':
            return self.attn_tp, TPMode.DEFAULT
        elif layer_type == 'mlp':
            return self.mlp_tp, self.mlp_tp_mode
        elif layer_type == 'moe':
            return self.moe_tp, self.moe_tp_mode
        elif layer_type is None:
            # for some layer that we don't need tp
            return 1, TPMode.DEFAULT
        else:
            raise ValueError(f'Unknown layer type: {layer_type}')

    @classmethod
    def from_engine_config(cls, engine_config: PytorchEngineConfig):
        """From engine config."""
        dist_config = cls(
            dp=engine_config.dp,
            ep=engine_config.ep,
            dp_rank=engine_config.dp_rank,
            enable_microbatch=engine_config.enable_microbatch,
            enable_eplb=engine_config.enable_eplb,
            communication_backend=engine_config.communication_backend,
            enable_deterministic=getattr(engine_config, 'enable_deterministic', False),
            tp=engine_config.tp,
            dcp=engine_config.dcp,
            attn_tp=engine_config.attn_tp_size,
            mlp_tp=engine_config.mlp_tp_size,
            moe_tp=engine_config.moe_tp_size,
        )
        return dist_config


def _override_hf_config_dict(hf_config: dict, key: str, hf_overrides):
    """Override hf_config dict."""
    from transformers import PretrainedConfig
    if key not in hf_config:
        # copy if key not in hf_config
        hf_config[key] = hf_overrides
        return

    hf_config_val = hf_config[key]
    is_dict = isinstance(hf_config_val, dict)
    is_cfg = isinstance(hf_config_val, PretrainedConfig)
    if not isinstance(hf_overrides, dict) or not (is_dict or is_cfg):
        # if one of them is not dict, just override
        hf_config[key] = hf_overrides
        return

    for key, value in hf_overrides.items():
        _override_hf_config(hf_config_val, key, value)


def _overide_hf_config_cfg(hf_config: list, key: str, hf_overrides):
    """Override hf_config config."""
    from transformers import PretrainedConfig
    if getattr(hf_config, key, None) is None:
        hf_config.update({key: hf_overrides})

    hf_config_val = getattr(hf_config, key)
    is_dict = isinstance(hf_config_val, dict)
    is_cfg = isinstance(hf_config_val, PretrainedConfig)
    if not isinstance(hf_overrides, dict) or not (is_dict or is_cfg):
        # if one of them is not list, just override
        hf_config.update({key: hf_overrides})
        return

    for key, value in hf_overrides.items():
        _override_hf_config(hf_config_val, key, value)


def _override_hf_config(hf_config: Any, key: str, hf_overrides):
    """Override HF config."""
    if isinstance(hf_config, dict):
        _override_hf_config_dict(hf_config, key, hf_overrides)
    else:
        _overide_hf_config_cfg(hf_config, key, hf_overrides)


def override_hf_config(hf_config: Any, hf_overrides: dict[str, Any]):
    """Override HF config."""
    for k, v in hf_overrides.items():
        _override_hf_config(hf_config, k, v)


def _default_check_env(device: str):
    pass


def _patch_quantization_config(hf_config: Any, model_format: str = None):
    """Patch quantization config."""
    if model_format is None:
        return hf_config

    # skip the quantized llm and vlm models
    if hasattr(hf_config, 'quantization_config') or \
        (hasattr(hf_config, 'llm_config') and hasattr(hf_config.llm_config, 'quantization_config')) \
            or (hasattr(hf_config, 'text_config') and hasattr(hf_config.text_config, 'quantization_config')):
        logger.warning('Can not perform weight quantization on quantized model.')
        return hf_config

    if model_format == 'fp8':
        logger.debug('Patch quantization config for fp8.')
        from lmdeploy.pytorch.envs import scale_fmt
        quantization_config = dict(quant_method='fp8',
                                   fmt='e4m3',
                                   weight_block_size=[128, 128],
                                   scale_fmt=scale_fmt,
                                   lmdeploy_patched=True)
    else:
        raise RuntimeError(f'Unsupported weight quantization method: {model_format}')

    hf_config.quantization_config = quantization_config
    # for vlm models
    if hasattr(hf_config, 'text_config'):
        hf_config.text_config.quantization_config = quantization_config
    elif hasattr(hf_config, 'llm_config'):
        hf_config.llm_config.quantization_config = quantization_config

    return hf_config


@dataclass
class MemDecodeConfig:
    """Configuration for MemDecode auxiliary memory model and fusion."""

    memory_model_path: str
    memory_model_config: 'ModelConfig'
    lambda_value: float = 1.0
    adaptive_router: bool = True
    router_path: str | None = None
    lambda_base_only_threshold: float = -1.0

    def __post_init__(self):
        self.lambda_value = float(self.lambda_value)
        self.lambda_base_only_threshold = float(self.lambda_base_only_threshold)
        if not 0.0 <= self.lambda_value <= 1.0:
            raise ValueError(f'lambda_value must be in [0, 1], got {self.lambda_value}')
        if self.adaptive_router and self.router_path is None:
            raise ValueError('router_path is required when adaptive_router is enabled.')


@dataclass(frozen=True)
class SSMStateCapacity:
    """Separate request capacity from private state-unit capacity.

    This is an internal geometry contract, not a reinterpretation of
    ``CacheConfig.num_state_caches``. ``request_slots`` includes reserved slot
    zero; checkpoint and Store budgets count shared units, not extra banks.
    """

    request_slots: int
    max_update_tokens: int
    checkpoint_budget: int = 0
    store_budget: int = 0
    runtime_is_auxiliary: bool = False
    # Store consumers need shared load destinations even when runtime has no unit bank.
    load_budget: int = 0

    def __post_init__(self):
        values = (self.request_slots, self.max_update_tokens,
                  self.checkpoint_budget, self.store_budget, self.load_budget)
        if self.load_budget and not self.runtime_is_auxiliary:
            raise ValueError('Separate Store load capacity is only needed for auxiliary runtime.')
        if type(self.runtime_is_auxiliary) is not bool:
            raise ValueError('runtime_is_auxiliary must be a bool.')
        if self.request_slots == 0 and self.runtime_is_auxiliary:
            raise ValueError('Stateless models cannot have auxiliary runtime.')
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in values):
            raise ValueError('Compact state capacities must be non-negative integers.')
        if self.request_slots == 0:
            if any(values[1:]):
                raise ValueError('Stateless models must have zero compact state capacities.')
        elif self.max_update_tokens == 0:
            raise ValueError('Stateful models need at least one update token.')

    @classmethod
    def from_cache_config(cls, cache: CacheConfig, max_update_tokens: int, *,
                          runtime_is_auxiliary: bool = False) -> 'SSMStateCapacity':
        """Normalize default state slots and derive capacity for a stateful
        target."""
        # Prefill publishes one final state per chunk and never verifies draft
        # tokens. Its MTP model still runs the prefix, but needs no candidate bank.
        if cache.role == EngineRole.Prefill:
            max_update_tokens = 1
        # CacheConfig.states_shapes is populated later than executor selection.
        store_budget = (cache.mooncake_state_save_slots
                        if cache.use_mooncake_store and cache.kv_transfer_config.is_kv_producer else 0)
        if cache.num_state_caches is None:
            cache.num_state_caches = cache.max_batches + 2 + cache.prefix_cache_state_budget + store_budget
        load_budget = (cache.num_state_caches - cache.prefix_cache_state_budget - store_budget - 1
                       if runtime_is_auxiliary and cache.use_mooncake_store
                       and cache.kv_transfer_config.is_kv_consumer else 0)
        return cls.from_state_slots(cache.num_state_caches, cache.prefix_cache_state_budget,
                                    store_budget, max_update_tokens, runtime_is_auxiliary=runtime_is_auxiliary,
                                    load_budget=load_budget)

    @classmethod
    def from_state_slots(cls, num_state_caches: int | None, checkpoint_budget: int,
                    store_budget: int, max_update_tokens: int, *,
                         runtime_is_auxiliary: bool = False, load_budget: int = 0) -> 'SSMStateCapacity':
        """Preserve A=M-B-S, R=A-1; absence of state allocates nothing."""
        if num_state_caches is None:
            return cls(0, 0)
        request_slots = num_state_caches - checkpoint_budget - store_budget
        if request_slots < 1:
            raise ValueError('State capacity must include reserved request slot zero.')
        return cls(request_slots, max_update_tokens, checkpoint_budget, store_budget, runtime_is_auxiliary, load_budget)

    @property
    def request_capacity(self) -> int:
        return max(0, self.request_slots - 1)

    @property
    def bank_width(self) -> int:
        """Native uses one destination per token; auxiliary Replay uses
        none."""
        return self.max_update_tokens if self.request_slots and not self.runtime_is_auxiliary else 0

    @property
    def num_units(self) -> int:
        if not self.request_slots:
            return 0
        return (1 + self.request_capacity * self.bank_width
                + self.checkpoint_budget + self.store_budget + self.load_budget)


@dataclass
class StateCacheSpec:
    """Spec for a named sequence-scoped state cache (e.g. compressor
    scratch)."""
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    layer_ids: list[int] | None = None
    alignment: int = 256
    store_cacheable: bool = True
    # False only when resuming at every supported prefix boundary needs no
    # prior contents. Runtime allocation and speculative rollback are unchanged.
    prefix_checkpoint: bool = True


def validate_moe_backend(model_config: 'ModelConfig', moe_backend: str) -> None:
    """Validate the model families with SM90 MegaMoE support."""
    if moe_backend != 'default':
        hf_cfg = getattr(model_config, 'hf_config', None)
        model_types = {
            getattr(hf_cfg, 'model_type', None),
            getattr(getattr(hf_cfg, 'text_config', None), 'model_type', None),
        }
        if not (model_types & {'glm5_next', 'deepseek_v41', 'deepseek_v41_text'}):
            raise ValueError('SM90 MegaMoE is supported for GLM-5.3-Flash and DeepSeek-V4.1 models.')


@dataclass
class ModelConfig:
    """Config of model."""

    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    bos_token_id: int
    eos_token_id: list[int]
    head_dim: int
    k_head_dim: int = None
    v_head_dim: int = None
    sliding_window: int = -1
    dtype: torch.dtype = torch.float16
    vocab_size: int = 40000
    hf_config: Any = None
    llm_config: Any = None
    dist_config: DistConfig = None
    cogvlm_style: bool = False
    custom_module_map: dict[str, setattr] = None

    # flash mla
    use_flash_mla: bool = False
    mla_kv_cache_dtype: str | None = None
    mla_index_topk: int | None = None
    v4_ring_storage_capacity: int | None = None
    # Custom indexers (e.g. GLM KPool) can use the packed MLA cache without NSA.
    supports_mla_fp8_cache: bool = False
    # Custom sparse indexers also need score memory without selecting NSA.
    reserve_dsa_score_workspace: bool = False

    # dllm
    model_paradigm: str = 'ar'
    dllm_mask_token: int = 0
    dllm_block_length: int = None

    # added for qwen3_next
    # could used for any SSM model.
    states_shapes: list[tuple[tuple[int], torch.dtype]] = field(default_factory=list)
    # flag to indicate that the model uses gated delta rule layers
    # and requires prepare_chunk_indices during prefill
    is_gated_delta: bool = False
    # Effective flag: a supported target builder has installed the Replay schema.
    enable_replayssm: bool = False
    replayssm_buffer_len: int = 16

    # Named state-cache specs for models that need layered sequence state.
    state_cache_specs: list[StateCacheSpec] = field(default_factory=list)
    # Model/backend storage contract, not a runtime feature toggle.
    state_cache_is_indexed: bool = False
    use_standard_kv_cache: bool = True

    # A model can reject generic prefix-cache reuse when its auxiliary state
    # cannot be restored at scheduler block boundaries.  ``None`` keeps the
    # default supported behavior; a non-empty reason is surfaced before model
    # weights are built.
    prefix_caching_unsupported_reason: str | None = None

    # check env for model-device combination
    check_env_func: Callable = _default_check_env

    # fp32 lm head
    fp32_lm_head: bool = False
    tie_word_embeddings: bool = False

    # quant config
    quant_config: 'QuantizationConfig' = None

    # flags mark if this model use mrope
    use_mrope: bool = False

    # update cache config
    update_cache_config_func: Any = None
    validate_cache_config_func: Callable | None = None
    draft_weight_names: tuple[str, ...] = ()
    uses_device_sparse_mla: bool = False
    # Per-token temporary storage retained for the lifetime of the KV cache.
    cache_workspace_bytes_per_token: int = 0

    # Number of contiguous TP ranks that own the same logical KV-head shard.
    num_replicate_key_value_heads: int = 1

    capabilities: ModelCapabilities = field(default_factory=ModelCapabilities)

    @property
    def supports_mixed_prefill_decode(self):
        return self.capabilities.supports_mixed_prefill_decode

    # Raw token lookback requested for prefill history seeding.
    engram_prefix_lookback: int = 0
    engram_prefix_pad_id: int = 0
    swa_alignment: int = 0

    @property
    def use_mla_fp8_cache(self):
        """Whether MLA uses the DeepSeek-V3.2 FP8 cache layout."""
        return self.mla_kv_cache_dtype == 'fp8_ds_mla'

    def get_head_size(self):
        """Get head size."""
        return self.head_dim

    def get_num_qkv_head_by_tp(self):
        """Get q and kv heads per TP rank."""
        dist_config = self.dist_config or DistConfig()
        tp = dist_config.attn_tp
        assert self.num_attention_heads % tp == 0
        if self.num_key_value_heads >= tp:
            assert self.num_key_value_heads % tp == 0
        else:
            assert tp % self.num_key_value_heads == 0
        num_q_heads = self.num_attention_heads // tp
        num_kv_heads = max(self.num_key_value_heads // tp, 1)
        return num_q_heads, num_kv_heads

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        trust_remote_code: bool = False,
        dtype: str = 'auto',
        dist_config: DistConfig = None,
        hf_overrides: dict[str, Any] = None,
        is_draft_model: bool = False,
        spec_method: str = None,
        num_spec_tokens: int = 0,
        enable_replayssm: bool = False,
        replayssm_buffer_len: int = 16,
        model_format: str = None,
        device_type: str = 'auto',
        block_size: int = 64,
    ):
        """Instantiate one of the configuration classes of the library from a
        pretrained model configuration.

        Args:
            pretrained_model_name_or_path (str): the pretrained model path
            trust_remote_code (bool):  Whether or not to allow for custom
                models defined on the Hub in their own modeling files.
            dtype (str): user specified data type for model weights and
                activations. Refer to `PyTorchEngineConfig` for details
            hf_overrides (dict[str, Any]): overrides for the HF config.
            model_format (str): the quantization format of the model.
        """
        from transformers import AutoConfig

        from lmdeploy.pytorch.transformers import config_from_pretrained
        hf_config = config_from_pretrained(pretrained_model_name_or_path, trust_remote_code=trust_remote_code)
        if is_draft_model and spec_method == 'dspark':
            from lmdeploy.pytorch.spec_decode.dspark_utils import prepare_dspark_hf_config
            # Normalize the effective 1-based IDs, not the stale checkpoint IDs.
            if hf_overrides and 'aux_hidden_state_layer_ids' in hf_overrides:
                hf_overrides = hf_overrides.copy()
                hf_config.aux_hidden_state_layer_ids = hf_overrides.pop('aux_hidden_state_layer_ids')
            hf_config = prepare_dspark_hf_config(hf_config)
        if getattr(hf_config, 'model_type', None) in ['phi3']:
            # phi3 + trust_remote_code leads to error when tp.
            hf_config = AutoConfig.from_pretrained(pretrained_model_name_or_path)

        # update quantization config
        checkpoint_quant = getattr(hf_config, 'quantization_config', None)
        hf_config = _patch_quantization_config(hf_config, model_format=model_format)
        online_dspark = (is_draft_model and spec_method == 'dspark' and model_format == 'fp8'
                         and getattr(hf_config, 'quantization_config', None) is not checkpoint_quant)

        model_config = cls.from_hf_config(
            hf_config,
            pretrained_model_name_or_path,
            dtype=dtype,
            dist_config=dist_config,
            is_draft_model=is_draft_model,
            spec_method=spec_method,
            num_spec_tokens=num_spec_tokens,
            enable_replayssm=enable_replayssm,
            replayssm_buffer_len=replayssm_buffer_len,
            device_type=device_type,
        )
        fp32_lm_head = bool(getattr(model_config, 'fp32_lm_head', False))
        if hf_overrides is not None:
            logger.warning(f'Overriding HF config with {hf_overrides}')
            fp32_lm_head = bool(hf_overrides.get('fp32_lm_head', fp32_lm_head))
            override_hf_config(model_config.hf_config, hf_overrides)

        if online_dspark:
            # Only the backbone is quantized online. Keep the exclusion in the HF
            # policy (also serialized for Store identity), alongside user overrides.
            policy = model_config.hf_config.quantization_config
            key = 'ignored_layers' if policy.get('ignored_layers') else 'modules_to_not_convert'
            excluded = policy.get(key) or []
            if 'fc' not in excluded:
                policy[key] = [*excluded, 'fc']

        # for fp32 head
        model_config.fp32_lm_head = fp32_lm_head
        model_config.tie_word_embeddings = getattr(hf_config, 'tie_word_embeddings', False)

        # for serialization of transformers modules
        maybe_register_config_serialize_by_value(trust_remote_code)

        # add quant_config
        model_config.quant_config = QuantizationConfig.from_config(hf_config)
        model_config.block_size = block_size
        return model_config

    @classmethod
    def from_hf_config(
        cls,
        hf_config: Any,
        model_path: str = None,
        dtype: str = 'auto',
        dist_config: DistConfig = None,
        is_draft_model: bool = False,
        spec_method: str = None,
        device_type: str = 'auto',
        num_spec_tokens: int = 0,
        enable_replayssm: bool = False,
        replayssm_buffer_len: int = 16,
    ):
        """From huggingface config."""
        from lmdeploy.pytorch.configurations import AutoModelConfigBuilder
        if dist_config is None:
            dist_config = DistConfig()
        tp = dist_config.attn_tp

        is_v41_dspark = (
            is_draft_model and spec_method == 'dspark'
            and getattr(hf_config, 'model_type', None) == 'deepseek_v41_dspark'
        )
        if is_v41_dspark:
            from lmdeploy.pytorch.models.deepseek_v41.dspark_config import build_v41_dspark_model_config
            model_config = build_v41_dspark_model_config(
                hf_config,
                model_path=model_path,
                tp=tp,
                num_spec_tokens=num_spec_tokens,
            )
        else:
            model_config = AutoModelConfigBuilder.build(
                hf_config,
                model_path,
                tp=tp,
                dcp=dist_config.dcp,
                dist_config=dist_config,
                is_draft_model=is_draft_model,
                spec_method=spec_method,
                num_spec_tokens=num_spec_tokens,
                enable_replayssm=enable_replayssm,
                replayssm_buffer_len=replayssm_buffer_len,
                device_type=device_type,
            )

        if model_config.k_head_dim is None:
            assert model_config.head_dim is not None
            model_config.k_head_dim = model_config.head_dim
        if model_config.v_head_dim is None:
            assert model_config.head_dim is not None
            model_config.v_head_dim = model_config.head_dim

        # check for tp
        assert model_config.num_attention_heads % tp == 0
        if model_config.num_key_value_heads >= tp:
            assert model_config.num_key_value_heads % tp == 0
        else:
            assert tp % model_config.num_key_value_heads == 0
        model_config.dist_config = dist_config

        if dist_config.dcp > 1:
            if not model_config.use_flash_mla:
                replicas = model_config.num_replicate_key_value_heads
                assert replicas % dist_config.dcp == 0, (
                    'GQA DCP groups must share replicated KV heads: '
                    f'KV replication factor {replicas} at attn_tp {tp} must be divisible by dcp {dist_config.dcp}')
            assert model_config.sliding_window < 0, 'DCP does not support sliding-window attention'
            if model_config.mla_index_topk is not None:
                from lmdeploy.pytorch import envs
                assert envs.sparse_mla_backend != 'tilelang', 'DCP does not support TileLang attention'

        # should after setting `hf_config` and `model_arch` attributes
        model_config = _update_torch_dtype(model_config, dtype, device_type=device_type)

        if spec_method in ('dflash', 'dspark'):
            model_config.model_paradigm = 'ar_spec'

        if model_config.enable_replayssm:
            from lmdeploy.pytorch.consts import (
                GDN_REPLAY_BETA_CACHE_NAME,
                GDN_REPLAY_CURSOR_CACHE_NAME,
                GDN_REPLAY_RAW_K_CACHE_NAME,
                GDN_REPLAY_RAW_V_CACHE_NAME,
            )
            speculative = num_spec_tokens > 0
            if is_draft_model or num_spec_tokens < 0 or speculative != (model_config.model_paradigm == 'ar_spec'):
                raise ValueError('ReplaySSM target schema must match num_spec_tokens and model_paradigm.')
            names = {spec.name for spec in model_config.state_cache_specs}
            raw_names = {GDN_REPLAY_RAW_K_CACHE_NAME, GDN_REPLAY_RAW_V_CACHE_NAME, GDN_REPLAY_BETA_CACHE_NAME}
            if (GDN_REPLAY_CURSOR_CACHE_NAME not in names
                    or names & raw_names != (raw_names if speculative else set())):
                raise ValueError('ReplaySSM raw-history schema must match the configured speculative protocol.')

        # update eos_token_id to list
        if isinstance(model_config.eos_token_id, int):
            model_config.eos_token_id = [model_config.eos_token_id]

        return model_config


def validate_dcp_dllm_compatibility(model_config: ModelConfig, block_length: int) -> None:
    """Reject block-sparse dLLM attention when DCP is enabled.

    The DCP GQA implementation currently evaluates dense attention.  The effective dLLM block length must therefore be
    one before the attention backend is constructed.
    """
    dist_config = model_config.dist_config
    if (dist_config is None or dist_config.dcp <= 1 or model_config.model_paradigm != 'dllm'
            or block_length == 1):
        return

    raise ValueError(
        'DCP does not support SDAR/dLLM block-sparse attention with '
        f'dllm_block_length={block_length}. Use dcp=1 or set dllm_block_length=1.')


class UnmaskingStrategy(enum.Enum):
    """Unmasking Strategy."""

    # unmasking from left to right
    SEQUENTIAL = enum.auto()
    # unmasking with confidence threshold
    LOW_CONFIDENCE_DYNAMIC = enum.auto()
    # unmasking with topk in a block
    LOW_CONFIDENCE_STATIC = enum.auto()

    @classmethod
    def from_str(cls, strategy: str):
        """From string."""
        strategy = strategy.lower()
        if strategy == 'sequential':
            return cls.SEQUENTIAL
        elif strategy == 'low_confidence_dynamic':
            return cls.LOW_CONFIDENCE_DYNAMIC
        elif strategy == 'low_confidence_static':
            return cls.LOW_CONFIDENCE_STATIC
        else:
            raise ValueError(f'Unknown unmasking strategy: {strategy}')


@dataclass
class DLLMConfig:
    block_length: int = 1
    unmasking_strategy: UnmaskingStrategy = UnmaskingStrategy.LOW_CONFIDENCE_DYNAMIC
    denoising_steps: int = None
    confidence_threshold: float = 0.85


@dataclass
class MiscConfig(MixedPrefillConfig):
    prefill_interval: int = 16
    custom_module_map: str = None
    empty_init: bool = False
    model_format: str = None
    hf_overrides: dict[str, Any] = None
    language_model_only: bool = False
    logprobs_mode: str = None
    dllm_config: DLLMConfig = None
    enable_return_routed_experts: bool = False
    enable_chunked_prefill: bool = False
    memdecode_config: MemDecodeConfig = None

    @classmethod
    def from_engine_config(cls, engine_config: PytorchEngineConfig):
        """From engine config."""
        dllm_unmasking_strategy = UnmaskingStrategy.from_str(engine_config.dllm_unmasking_strategy)
        dllm_config = DLLMConfig(block_length=engine_config.dllm_block_length,
                                 unmasking_strategy=dllm_unmasking_strategy,
                                 denoising_steps=engine_config.dllm_denoising_steps,
                                 confidence_threshold=engine_config.dllm_confidence_threshold)
        misc_config = cls(
            custom_module_map=engine_config.custom_module_map,
            empty_init=engine_config.empty_init,
            prefill_interval=engine_config.prefill_interval,
            model_format=engine_config.model_format,
            hf_overrides=engine_config.hf_overrides,
            language_model_only=engine_config.language_model_only,
            logprobs_mode=engine_config.logprobs_mode,
            dllm_config=dllm_config,
            enable_return_routed_experts=engine_config.enable_return_routed_experts,
            enable_chunked_prefill=False,
            enable_mixed_prefill_decode=getattr(engine_config, 'enable_mixed_prefill_decode', False),
            max_mixed_prefill_tokens=getattr(engine_config, 'max_mixed_prefill_tokens', 0),
        )
        return misc_config


@dataclass(frozen=True)
class DSparkConfig:
    """Resolved checkpoint metadata for DSpark query layout and Markov
    correction."""

    target_layer_ids: tuple[int, ...]
    mask_token_id: int
    sample_from_anchor: bool
    draft_query_len: int
    verify_block_len: int
    checkpoint_block_capacity: int
    draft_vocab_size: int
    markov_rank: int
    markov_head_type: str
    enable_confidence_head: bool
    confidence_head_with_markov: bool
    bundled_draft: bool = False
    ring_storage_capacity: int | None = None
    adaptive_verification_uses_draft_logits: bool = False
    draft_sample_method: str = 'greedy'
    confidence_threshold: float | None = None
    dynamic_verify_policy: str = 'fixed'


@dataclass
class SpecDecodeConfig:
    model: str
    method: str
    cache_config: CacheConfig = None
    num_speculative_tokens: int = 1
    model_config: ModelConfig = None
    dist_config: DistConfig = field(default_factory=DistConfig)
    target_layer_ids: tuple[int, ...] | None = None
    mask_token_id: int | None = None
    dspark: DSparkConfig | None = None
    enable_adaptive_verification: bool = False
    draft_sample_method: str = 'greedy'

    @classmethod
    def from_config(
        cls,
        method: str,
        num_speculative_tokens: int,
        model: str,
        target_cache_cfg: CacheConfig,
        target_model: str = None,
        dtype: str = 'auto',
        trust_remote_code: bool = False,
        model_format: str = None,
        hf_overrides: dict[str, Any] = None,
        dist_config: DistConfig = None,
        enable_adaptive_verification: bool = False,
        draft_sample_method: str | None = None,
        confidence_threshold: float | None = None,
    ):
        if draft_sample_method is not None and draft_sample_method not in ('greedy', 'probabilistic'):
            raise ValueError(
                f'Unsupported draft_sample_method={draft_sample_method!r}; '
                'expected "greedy" or "probabilistic".'
            )
        if method == 'dspark' and not model:
            from lmdeploy.pytorch.models.deepseek_v41.dspark_config import has_bundled_v41_dspark_config
            if not has_bundled_v41_dspark_config(
                    target_model, trust_remote_code=trust_remote_code, allow_remote=target_cache_cfg is not None):
                raise ValueError('DSpark requires an explicit external draft model for non-bundled targets.')
        block_draft_archs = {
            'dflash': (['DFlashDraftModel'], ['DFlash2DraftModel']),
            'dspark': (['Qwen3DSparkModel'], ['DSparkDraftModel'], ['DeepseekV41DSparkModel']),
        }.get(method)
        if block_draft_archs is not None:
            if target_cache_cfg.device_type != 'cuda':
                raise ValueError(f'{method} requires CUDA for draft context KV materialization; '
                                 f'got device_type={target_cache_cfg.device_type!r}.')
            from lmdeploy.pytorch.spec_decode.dflash_utils import validate_block_draft_cache_config
            # Prefix capability needs the actual target/draft pair below.
            # Quantized KV still fails before either model is constructed.
            validate_block_draft_cache_config(target_cache_cfg, method, allow_prefix=True)
        draft_model = model or target_model
        dist_config = dist_config or DistConfig()
        model_config = ModelConfig.from_pretrained(draft_model,
                                                   trust_remote_code=trust_remote_code,
                                                   dtype=dtype,
                                                   dist_config=dist_config,
                                                   is_draft_model=True,
                                                   spec_method=method,
                                                   num_spec_tokens=num_speculative_tokens,
                                                   block_size=target_cache_cfg.block_size,
                                                   model_format=None if method == 'dflash' else model_format,
                                                   hf_overrides=None if method == 'dflash' else hf_overrides,
                                                   device_type=target_cache_cfg.device_type,
                                                   )
        if method == 'dspark' and not model and model_config.hf_config.architectures != ['DeepseekV41DSparkModel']:
            raise ValueError('DSpark requires an explicit external draft model for non-bundled targets.')
        if block_draft_archs is not None and model_config.hf_config.architectures not in block_draft_archs:
            raise ValueError(f'{method} requires draft architecture {block_draft_archs}; '
                             f'got {model_config.hf_config.architectures!r}.')
        target_layer_ids = None
        mask_token_id = None
        dspark_config = None
        resolved_draft_sample_method = draft_sample_method or 'greedy'
        if method == 'dflash':
            from lmdeploy.pytorch.spec_decode.dflash_utils import parse_dflash_config
            if target_model is None:
                raise ValueError('DFlash requires an explicit target_model for checkpoint compatibility checks.')
            target_model_config = ModelConfig.from_pretrained(
                target_model,
                trust_remote_code=trust_remote_code,
                dtype=dtype,
                dist_config=dist_config,
                is_draft_model=False,
                spec_method=method,
                num_spec_tokens=num_speculative_tokens,
                model_format=model_format,
                hf_overrides=hf_overrides,
                device_type=target_cache_cfg.device_type,
                block_size=target_cache_cfg.block_size,
            )
            # Hybrid target configs use ``ModelConfig.num_layers`` for the
            # number of KV-cache attention layers, while DFlash layer ids
            # address every transformer layer. Prefer the underlying text
            # config depth and fall back to the generic ModelConfig field.
            target_num_layers = getattr(target_model_config.llm_config, 'num_hidden_layers',
                                        target_model_config.num_layers)
            target_layer_ids, mask_token_id = parse_dflash_config(
                model_config.hf_config,
                num_speculative_tokens,
                target_num_layers=target_num_layers,
            )
            if target_cache_cfg.enable_prefix_caching:
                from lmdeploy.pytorch.spec_decode.dflash_utils import is_glm5_dflash2_pair
                validate_block_draft_cache_config(
                    target_cache_cfg, method, allow_prefix=is_glm5_dflash2_pair(target_model_config, model_config))
            if 'DFlash2DraftModel' in model_config.hf_config.architectures:
                resolved_draft_sample_method = draft_sample_method or 'probabilistic'
                draft = model_config.hf_config
                target = target_model_config.llm_config
                for attr in ('hidden_size', 'vocab_size'):
                    if getattr(draft, attr) != getattr(target, attr):
                        raise ValueError(f'DFlash2 target/draft {attr} mismatch.')
                if getattr(draft, 'quantization_config', None):
                    raise ValueError('DFlash2 quantized drafts are not supported.')
                from lmdeploy.pytorch.spec_decode.dflash_utils import validate_dflash2_dist_config
                validate_dflash2_dist_config(target_model_config, model_config, dist_config)
                if target_cache_cfg.use_mooncake_store:
                    from lmdeploy.pytorch.spec_decode.dflash_utils import is_glm5_dflash2_pair
                    if not is_glm5_dflash2_pair(target_model_config, model_config):
                        raise ValueError('DFlash2 Mooncake Store requires the GLM-5.3-Flash/DFlash2 pair.')
        elif method == 'dspark':
            from lmdeploy.pytorch.spec_decode.dspark_utils import (
                parse_dspark_config,
                validate_dspark_target_config,
            )
            if target_model is None:
                raise ValueError('DSpark requires an explicit target_model for checkpoint compatibility checks.')
            target_model_config = ModelConfig.from_pretrained(
                target_model,
                trust_remote_code=trust_remote_code,
                dtype=dtype,
                dist_config=dist_config,
                is_draft_model=False,
                spec_method=method,
                num_spec_tokens=num_speculative_tokens,
                model_format=model_format,
                hf_overrides=hf_overrides,
                device_type=target_cache_cfg.device_type,
                block_size=target_cache_cfg.block_size,
            )
            target_num_layers = getattr(target_model_config.llm_config, 'num_hidden_layers',
                                        target_model_config.num_layers)
            dspark_config = parse_dspark_config(
                model_config.hf_config,
                num_speculative_tokens,
                target_num_layers=target_num_layers,
                draft_sample_method=draft_sample_method,
                confidence_threshold=confidence_threshold,
            )
            validate_dspark_target_config(
                model_config.hf_config,
                target_model_config.hf_config,
                dspark_config,
            )
            target_layer_ids = dspark_config.target_layer_ids
            mask_token_id = dspark_config.mask_token_id
            resolved_draft_sample_method = dspark_config.draft_sample_method
            # Draft model constructors consume normalized values regardless of
            # whether the source checkpoint used Speculators or dspark_* keys.
            for key, value in (
                    ('markov_rank', dspark_config.markov_rank),
                    ('markov_head_type', dspark_config.markov_head_type),
                    ('draft_vocab_size', dspark_config.draft_vocab_size),
                    ('dspark_sample_from_anchor',
                     dspark_config.sample_from_anchor),
                    ('dspark_draft_query_len', dspark_config.draft_query_len),
                    ('dspark_num_speculative_tokens', num_speculative_tokens),
                    ('dspark_draft_sample_method', dspark_config.draft_sample_method)):
                setattr(model_config.hf_config, key, value)
        cache_config = None
        # include medusa
        no_caches = ['medusa']
        if method not in no_caches:
            cache_config = CacheConfig(max_batches=target_cache_cfg.max_batches,
                                       dcp=dist_config.dcp,
                                       block_size=target_cache_cfg.block_size,
                                       kernel_block_size=target_cache_cfg.kernel_block_size,
                                       num_cpu_blocks=target_cache_cfg.num_cpu_blocks,
                                       num_gpu_blocks=target_cache_cfg.num_gpu_blocks,
                                       max_session_len=target_cache_cfg.max_session_len,
                                       decode_lookahead=target_cache_cfg.decode_lookahead,
                                       cache_max_entry_count=target_cache_cfg.cache_max_entry_count,
                                       max_prefill_token_num=target_cache_cfg.max_prefill_token_num,
                                       cudagraph_capture_batch_sizes=target_cache_cfg.cudagraph_capture_batch_sizes,
                                       device_type=target_cache_cfg.device_type,
                                       quant_policy=target_cache_cfg.quant_policy,
                                       migration_backend=target_cache_cfg.migration_backend)
            if dspark_config is not None and dspark_config.bundled_draft and (
                    target_cache_cfg.enable_prefix_caching or target_cache_cfg.use_mooncake_store):
                cache_config.num_state_caches = target_cache_cfg.num_state_caches
                cache_config.prefix_cache_state_budget = target_cache_cfg.prefix_cache_state_budget
                if target_cache_cfg.use_mooncake_store and cache_config.num_state_caches is None:
                    transfer = target_cache_cfg.kv_transfer_config
                    tail = target_cache_cfg.mooncake_state_save_slots if transfer and transfer.is_kv_producer else 0
                    cache_config.num_state_caches = (
                        target_cache_cfg.max_batches + 2 + target_cache_cfg.prefix_cache_state_budget + tail
                    )
        obj = cls(
            model=draft_model,
            method=method,
            cache_config=cache_config,
            model_config=model_config,
            dist_config=dist_config,
            num_speculative_tokens=num_speculative_tokens,
            target_layer_ids=target_layer_ids,
            mask_token_id=mask_token_id,
            dspark=dspark_config,
            enable_adaptive_verification=bool(
                enable_adaptive_verification
                and dspark_config is not None
                and dspark_config.enable_confidence_head
            ),
            draft_sample_method=resolved_draft_sample_method,
        )
        return obj


@dataclass
class QuantizationConfig:
    quant_method: str = None
    quant_dtype: torch.dtype = None
    scale_fmt: str = None
    bits: int = None
    group_size: int = None
    weight_block_size: tuple[int] = None
    activation_scheme: str = None
    ignored_layers: list[str] = field(default_factory=list)
    fp8_quant_scope: str | None = None
    hf_quant_config: dict[str, Any] = field(default_factory=dict)
    expert_dtype: str | None = None

    def __post_init__(self):
        """Validate quantization scope."""
        if self.fp8_quant_scope not in {None, 'moe_only'}:
            raise ValueError(f'Unsupported fp8 quant scope: {self.fp8_quant_scope}')
        if self.fp8_quant_scope is not None and self.quant_method != 'fp8':
            raise ValueError('fp8_quant_scope is only supported for fp8 quantization.')

    @classmethod
    def from_config(cls, hf_config: Any):
        quant_sources = []
        quant_config = getattr(hf_config, 'quantization_config', None)
        if quant_config is not None:
            quant_sources.append(('quantization_config', quant_config))
        for config_name in ('llm_config', 'text_config'):
            nested_config = getattr(hf_config, config_name, None)
            nested_quant_config = getattr(nested_config, 'quantization_config', None)
            if nested_quant_config is not None:
                quant_sources.append((f'{config_name}.quantization_config', nested_quant_config))

        # no quant config found in hf config
        if not quant_sources:
            return cls()

        quant_config = quant_sources[0][1]
        compressed_sources = [(path, config) for path, config in quant_sources
                              if isinstance(config, Mapping) and config.get('quant_method') == 'compressed-tensors']
        if compressed_sources:
            if len(compressed_sources) != len(quant_sources):
                paths = [path for path, _ in quant_sources]
                raise ValueError(f'Conflicting quantization configs found at {paths}: compressed-tensors cannot be '
                                 'combined with another quantization method')
            quant_config = compressed_sources[0][1]
            for path, candidate in compressed_sources[1:]:
                if candidate != quant_config:
                    raise ValueError(f'Conflicting compressed-tensors config found at `{path}`')

        quant_method = quant_config['quant_method']
        quant_dtype = quant_config.get('quant_dtype', None)
        scale_fmt = quant_config.get('scale_fmt', None)
        weight_block_size = quant_config.get('weight_block_size', None)
        activation_scheme = quant_config.get('activation_scheme', None)
        fp8_quant_scope = quant_config.get('fp8_quant_scope', None)
        expert_dtype = quant_config.get('expert_dtype', None)

        bits = None
        group_size = None
        ignored_layers = None

        if quant_method == 'awq':
            bits = quant_config.get('bits', 4)
            group_size = quant_config.get('group_size', 128)
            if quant_dtype is None:
                # awq does not need a quant dtype, this is just a placeholder
                quant_dtype = 'bfloat16'
        elif quant_method in ('smooth_quant', 'modelslim'):
            if quant_dtype is None:
                quant_dtype = 'int8'
        elif quant_method == 'fp8':
            fmt = quant_config.get('fmt', 'e4m3')
            if fmt == 'e4m3':
                quant_dtype = 'float8_e4m3fn'
            elif fmt == 'e5m2':
                quant_dtype = 'float8_e5m2'
            else:
                raise TypeError(f'Unsupported fp8 fmt: {fmt}')
        elif quant_method == 'compressed-tensors':
            bits, group_size, ignored_layers = _parse_compressed_tensors_config(quant_config)
        else:
            raise TypeError(f'Unsupported quant method: {quant_method}')

        if quant_dtype is not None:
            resolved_quant_dtype = getattr(torch, quant_dtype, None)
            if not isinstance(resolved_quant_dtype, torch.dtype):
                raise ValueError(f'Invalid quant dtype "{quant_dtype}" resolved from model config; '
                                 'expected a torch.dtype attribute on torch.')
            quant_dtype = resolved_quant_dtype

        if ignored_layers is None:
            ignored_layers = quant_config.get('ignored_layers', [])
            if not ignored_layers:
                ignored_layers = quant_config.get('modules_to_not_convert', [])

        return cls(
            quant_method=quant_method,
            quant_dtype=quant_dtype,
            scale_fmt=scale_fmt,
            bits=bits,
            group_size=group_size,
            weight_block_size=weight_block_size,
            activation_scheme=activation_scheme,
            ignored_layers=ignored_layers,
            fp8_quant_scope=fp8_quant_scope,
            hf_quant_config=quant_config,
            expert_dtype=expert_dtype,
        )

    def get_quant_method(self, prefix: str = '', module_kind: str = 'linear', *, num_experts: int | None = None):
        """Get quant method for module."""
        if module_kind not in {'linear', 'moe', 'norm'}:
            raise ValueError(f'Unsupported quant module kind: {module_kind}')
        if self.quant_method == 'modelslim':
            from lmdeploy.pytorch.backends.ascend.modelslim import get_modelslim_quant_method
            return get_modelslim_quant_method(self, prefix, module_kind, num_experts)
        if self.quant_method == 'compressed-tensors':
            if module_kind == 'norm':
                return None
            if not prefix:
                raise ValueError('compressed-tensors dispatch requires a non-empty canonical module prefix')
            is_ignored = any(_matches_compressed_tensors_ignore(rule, prefix) for rule in self.ignored_layers)
            return None if is_ignored else self.quant_method
        if self.quant_method == 'fp8' and self.fp8_quant_scope == 'moe_only' and module_kind != 'moe':
            quant_method = None
            return quant_method
        if not prefix or not self.ignored_layers:
            quant_method = self.quant_method
            return quant_method

        is_ignore = any([prefix in layer_name for layer_name in self.ignored_layers])
        quant_method = None if is_ignore else self.quant_method
        return quant_method

    def get(self, key, default=None):
        """Get extra key from hf quant config."""
        return self.hf_quant_config.get(key, default)
