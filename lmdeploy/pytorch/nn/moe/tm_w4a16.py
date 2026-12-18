# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""TurboMind grouped W4A16 routed experts over canonical AWQ parameters.

The module accepts the canonical AWQ layout that every supported checkpoint
source normalizes into at load time: AWQ native, plus compressed-tensors and
GPTQ through ``normalize_ct_weights``/``normalize_gptq_weights``. Weights
stay packed per projection and per expert. The TurboMind channel packs them
once in ``update_weights``, and forward consumes only activations plus
routing.

Scope: eager default TP (moe-TP slices every expert along the expert
width) and plain expert parallelism: each EP rank holds one contiguous
block of experts at full width, serves the whole token batch, and the
disjoint partial outputs are summed by one ordinary group all-reduce
(``moe_gather_inputs``/``moe_reduce`` shape; no DeepEP low-latency
all-to-all — that dispatch stays on the routes implementing it).
DP-attention token partitioning and DP_TP remain documented boundaries
and are rejected loudly.
"""

from itertools import product

import torch
from torch import nn

import lmdeploy.pytorch.distributed as dist
from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.cuda.tm_moe_modules import FusedMoETmW4A16BuildSpec, turbomind_moe_support_reason
from lmdeploy.pytorch.backends.tm_moe_modules import FusedMoETmW4A16Impl
from lmdeploy.pytorch.config import TPMode
from lmdeploy.pytorch.distributed import get_dist_manager, get_ep_world_rank, get_tp_world_rank
from lmdeploy.pytorch.models.patch import get_build_model_context

from .base import FusedMoEBase, MoeType, moe_gather_inputs, moe_reduce, update_dims

_PARTS = ('qweight', 'scales', 'qzeros')


class TmMoeWeights(nn.Module):
    """Rank-local canonical AWQ parameters for one fused MoE projection.

    The parameters are CPU-resident: they are the source of truth the
    TurboMind channel packs from, so the raw expert bytes never occupy
    device memory.
    """

    def __init__(self, num_experts: int, in_features: int, out_features: int, group_size: int, weight_type: str,
                 device: torch.device):
        super().__init__()
        # CPU-direct packing: the rank-local expert bytes are the CPU source
        # of truth. ``device`` is accepted for interface compatibility; these
        # parameters always live on the host and the channel's prepare_weight
        # performs the H2D copy. Meta-device init (deferred allocation) is
        # honored so meta flows can construct the holder without CPU buffers.
        device = torch.device(device) if not isinstance(device, torch.device) else device
        if device.type != 'meta':
            device = torch.device('cpu')
        self.cpu_resident = device.type != 'meta'
        if weight_type not in ('gate_up', 'down'):
            raise ValueError(f'Unknown weight type: {weight_type!r}')
        self.weight_type = weight_type
        self.group_size = group_size
        self.in_features = in_features
        self.out_features = out_features
        ep_world, ep_rank = get_ep_world_rank()
        if num_experts % ep_world != 0:
            raise ValueError(f'num_experts={num_experts} is not divisible by EP={ep_world}')
        # Contiguous expert blocks: this rank stores experts
        # [first_local_expert, first_local_expert + num_local_experts).
        num_local_experts = num_experts // ep_world
        first_local_expert = ep_rank * num_local_experts
        expert_list = list(range(first_local_expert, first_local_expert + num_local_experts))
        # Keep ``num_experts`` as the global router domain for compatibility.
        # Parameters, loader destinations and completeness are rank-local.
        self.global_num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.expert_list = expert_list
        self.expert_map = {global_expert_id: local_slot for local_slot, global_expert_id in enumerate(expert_list)}
        # gate_up stores the gate half first, the up half second; the split
        # marks the per-projection width inside the fused storage.
        self.split = out_features // 2 if weight_type == 'gate_up' else None
        num_words = out_features // 8
        num_groups = in_features // group_size

        shapes = {
            'qweight': (num_local_experts, in_features, num_words),
            'scales': (num_local_experts, num_groups, out_features),
            'qzeros': (num_local_experts, num_groups, num_words),
        }
        self._loaded_parts: set[tuple[int, str, str]] = set()
        for name, shape in shapes.items():
            dtype = torch.int32 if name != 'scales' else torch.float16
            parameter = nn.Parameter(torch.empty(shape, dtype=dtype, device=device), requires_grad=False)
            parameter.weight_loader = self.weight_loader
            self.register_parameter(name, parameter)

    def _apply(self, fn, recurse=True):
        """Exclude materialized CPU-resident expert bytes from module moves.

        Engine flows move the whole model: the post-load ``Module.to(cuda)``,
        sleep's ``to(cpu/meta)`` and wakeup's ``to(cuda)``. Re-uploading
        these parameters would defeat the CPU-direct packing. Meta parameters
        (from meta-device init or level-2 sleep) are still passed through so
        ``to_empty()`` can materialize them; any CUDA target is redirected to
        CPU so the parameters stay CPU-resident, and ``weight_loader`` is
        preserved across parameter replacement.
        """
        had_meta = any(param is not None and param.is_meta for param in self._parameters.values())
        if not had_meta:
            if self.cpu_resident:
                return self
            return super()._apply(fn, recurse=recurse)

        def _redirect_meta(tensor):
            if not tensor.is_meta:
                return tensor
            # Probe with a zero-element meta tensor so ``to_empty(device='cuda')``
            # does not allocate a full GPU buffer before redirecting to CPU.
            probe = fn(torch.empty(0, dtype=tensor.dtype, device='meta'))
            if probe.device.type == 'cuda':
                return torch.empty_like(tensor, dtype=probe.dtype, device='cpu')
            return fn(tensor)

        loaders = {
            name: getattr(param, 'weight_loader', None)
            for name, param in self._parameters.items()
            if param is not None
        }
        result = super()._apply(_redirect_meta, recurse=recurse)
        for name, param in self._parameters.items():
            loader = loaders.get(name)
            if param is not None and loader is not None and not hasattr(param, 'weight_loader'):
                param.weight_loader = loader
        if all(param is None or not param.is_meta for param in self._parameters.values()):
            self.cpu_resident = True
        return result

    def _expected_shards(self) -> tuple[str, ...]:
        if self.weight_type == 'gate_up':
            return ('gate', 'up')
        return ('down', )

    def _expected_keys(self) -> set:
        """The complete loaded-part ledger of a fully loaded module."""
        return set(product(range(self.qweight.shape[0]), self._expected_shards(), _PARTS))

    def _half(self, shard_id: str) -> tuple[int, int]:
        """Column range of one logical projection inside the fused gate_up
        storage."""
        if self.weight_type == 'gate_up':
            if shard_id == 'gate':
                return 0, self.split
            if shard_id == 'up':
                return self.split, 2 * self.split
            raise ValueError(f'gate_up weights reject shard {shard_id!r}')
        if shard_id == 'down':
            return 0, self.out_features
        raise ValueError(f'down weights reject shard {shard_id!r}')

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, expert_id: int = -1,
                      shard_id: str = ''):
        """Validate and copy one checkpoint tensor owned by this rank."""
        if not 0 <= expert_id < self.global_num_experts or shard_id not in self._expected_shards():
            raise ValueError(f'AWQ routed-expert loading requires a global expert_id in '
                             f'[0, {self.global_num_experts}) and a {self._expected_shards()} '
                             f'shard, got expert_id={expert_id} shard_id={shard_id!r}')
        if param is self.qweight:
            part = 'qweight'
        elif param is self.scales:
            part = 'scales'
        elif param is self.qzeros:
            part = 'qzeros'
        else:
            raise ValueError(f'Unknown AWQ routed-expert part for {param!r}')
        # Foreign experts belong to another EP rank: skip them silently, the
        # completeness ledger only tracks local slots.
        local_expert_id = self.expert_map.get(expert_id)
        if local_expert_id is None:
            return
        key = (local_expert_id, shard_id, part)
        if key in self._loaded_parts:
            if self._loaded_parts == self._expected_keys():
                # A complete module re-fed from the start is a hot update:
                # reset the ledger and accept the new stream. This is the
                # only accepted duplicate shape — the ledger is all-or-
                # nothing; a partial re-feed lands here, fails this check,
                # and then fails again at validate_complete during finalize.
                self._loaded_parts.clear()
            else:
                raise RuntimeError(f'Duplicate AWQ checkpoint tensor for expert={expert_id}, shard={shard_id}, '
                                   f'part={part}')

        world_size, rank = get_tp_world_rank('moe')
        # gate/up slice the expert width (last axis of the checkpoint
        # tensor); down slices the input width. The moe-TP grid keeps every
        # sliced side on the checkpoint group grid (guarded by the probe),
        # so equal chunks stay scale-coherent.
        chunk_axis = 0 if self.weight_type == 'down' else 1
        shard = loaded_weight.chunk(world_size, dim=chunk_axis)[rank]

        begin, end = self._half(shard_id)
        if part == 'scales':
            destination = param.data[local_expert_id, :, begin:end]
        elif part == 'qweight':
            destination = param.data[local_expert_id, :, begin // 8:end // 8]
        else:
            destination = param.data[local_expert_id, :, begin // 8:end // 8]
        if tuple(shard.shape) != tuple(destination.shape):
            raise RuntimeError(f'AWQ routed-expert shard shape mismatch for expert={expert_id}, '
                               f'shard={shard_id}, part={part}: source={tuple(shard.shape)}, '
                               f'destination={tuple(destination.shape)}; check the moe-TP slicing grid')
        destination.copy_(shard.to(destination.device))
        self._loaded_parts.add(key)

    def validate_complete(self):
        """Reject inference unless every local projection triplet was
        loaded."""
        expected = self._expected_keys()
        missing = sorted(expected - self._loaded_parts)
        unexpected = sorted(self._loaded_parts - expected)
        if missing or unexpected:
            missing_preview = ', '.join(map(str, missing[:8]))
            unexpected_preview = ', '.join(map(str, unexpected[:8]))
            raise RuntimeError(f'Incomplete AWQ {self.weight_type} weights: missing={len(missing)} '
                               f'[{missing_preview}], unexpected={len(unexpected)} [{unexpected_preview}]')


class FusedMoETmW4A16(FusedMoEBase):
    """TurboMind grouped W4A16 MoE over canonical AWQ expert weights."""

    # The routed reduce matches the compressed-tensors contract: FP32
    # products and one outer TP reduction.
    tp_reduce_dtype = torch.float32

    def __init__(
        self,
        hidden_dim: int,
        ffn_dim: int,
        num_experts: int,
        top_k: int,
        renormalize: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        all_reduce: bool = True,
        num_bits: int = 4,
        group_size: int = 128,
        layer_idx: int = 0,
    ):
        device = device or torch.device('cpu')
        dtype = dtype or torch.float16
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f'TurboMind W4A16 requires a 16-bit floating dtype, got {dtype}')

        self.init_dist_args(all_reduce)
        dist_ctx = get_dist_manager().current_context()
        dist_config = dist_ctx.dist_config
        if self.tp_mode != TPMode.DEFAULT:
            raise RuntimeError('TurboMind W4A16 MoE only supports eager default TP mode.')
        if dist_config.enable_eplb:
            # EPLB permutes experts away from contiguous blocks, which the
            # rank-local expert_map below cannot express; re-evaluate it
            # together with EP before lifting this.
            raise RuntimeError('TurboMind W4A16 MoE does not support EPLB.')
        if dist_config.enable_microbatch:
            raise RuntimeError('TurboMind W4A16 MoE does not support microbatch execution.')
        if num_experts % self.ep != 0:
            raise RuntimeError(f'TurboMind W4A16 MoE requires num_experts={num_experts} to be divisible by '
                               f'EP={self.ep}.')
        if top_k > num_experts:
            # The only router constraint that survives EP: the global router
            # may exceed the rank-local expert count (surplus foreign routes
            # park in the skip block), but more routes than experts would
            # silently produce all-zero outputs.
            raise RuntimeError(f'TurboMind W4A16 MoE requires top_k={top_k} <= num_experts={num_experts}: '
                               'more routes than experts would silently produce all-zero outputs.')
        if self.ep > 1 and dist_config.dp > 1:
            # Plain EP serves the whole token batch per rank; DP attention
            # partitions tokens, which needs all-to-all dispatch (DeepEP) —
            # outside this route.
            raise RuntimeError('TurboMind W4A16 MoE EP requires dp=1: every rank must see the full token '
                               'batch, but DP attention partitions tokens per rank.')
        if self.ep > 1:
            # init_dist_args disables the outer reduce at moe_tp==1; expert
            # parallelism re-enables exactly one group-wide sum of the
            # disjoint per-rank expert partials (see ``combine``).
            self.all_reduce = all_reduce
            self.ep_group = dist_ctx.ep_gpu_group
        else:
            self.ep_group = None

        super().__init__(tp=self.tp, tp_mode=self.tp_mode, do_renormalize=renormalize)

        hidden_dim, local_ffn_dim = update_dims(hidden_dim, ffn_dim)
        # The builder checked the global shapes; the moe-TP slice must sit on
        # the same registry alignment grid or the pack would miscompute.
        reason = turbomind_moe_support_reason(hidden_dim, local_ffn_dim, num_bits, group_size, dtype)
        if reason is not None:
            raise RuntimeError(f'TurboMind W4A16 MoE rejected the TP-sliced expert geometry: {reason}')

        ep_world, ep_rank = get_ep_world_rank()
        num_local_experts = num_experts // ep_world
        first_local_expert = ep_rank * num_local_experts

        self.impl: FusedMoETmW4A16Impl = get_backend().build_op(
            FusedMoETmW4A16BuildSpec(
                top_k=top_k,
                # The kernel sees only the rank-local expert list; the module
                # remaps global router ids to local slots before routing.
                num_experts=num_local_experts,
                hidden_dim=hidden_dim,
                ffn_dim=local_ffn_dim,
                renormalize=renormalize,
                group_size=group_size,
                output_dtype=dtype,
                prefix=f'layer_{layer_idx}',
                ep=self.ep,
            ),
            enable_deterministic=get_build_model_context().enable_deterministic,
        )

        self.gate_up = TmMoeWeights(num_experts, hidden_dim, 2 * local_ffn_dim, group_size, 'gate_up', device)
        self.down = TmMoeWeights(num_experts, local_ffn_dim, hidden_dim, group_size, 'down', device)
        self.hidden_dim = hidden_dim
        self.ffn_dim = local_ffn_dim
        # Keep ``num_experts`` as the global router domain for compatibility.
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.first_local_expert = first_local_expert
        self.expert_list = self.gate_up.expert_list if self.ep > 1 else None
        self.dtype = dtype
        self.device = device

    def update_weights(self):
        """Pack the loaded AWQ experts into the TurboMind channel.

        The rank-local parameters are CPU-resident; the channel's
        ``prepare_weight`` performs the H2D transform from the host bytes.
        No GPU copy exists, so there is nothing to spill or restore: the
        CPU parameters are the steady-state source of truth across loads,
        hot updates and sleep/wakeup cycles alike.

        The expert ledger is all-or-nothing: only a complete re-feed of the
        module (every expert/shard/part the ledger expects) resets it for a
        hot update; a partial re-feed fails loudly at ``validate_complete``
        during the finalize walk. There is no per-expert partial update.
        """
        if self.gate_up.qweight.is_meta or self.gate_up.qweight.numel() == 0:
            # A meta/dummy/skipped module has empty storages; packing would read
            # them pointlessly or fail on meta tensors.
            return
        self.gate_up.validate_complete()
        self.down.validate_complete()
        self.impl.update_weights(
            self.gate_up.qweight.data,
            self.gate_up.scales.data,
            self.gate_up.qzeros.data,
            self.down.qweight.data,
            self.down.scales.data,
            self.down.qzeros.data,
        )

    def _release_source_params(self, *, require_cpu_resident: bool) -> bool:
        """Replace non-meta source parameters with meta placeholders while
        preserving ``weight_loader``."""
        released = False
        for weights in (self.gate_up, self.down):
            if require_cpu_resident and not weights.cpu_resident:
                continue
            for name, param in tuple(weights._parameters.items()):
                if param is not None and not param.is_meta:
                    meta_param = nn.Parameter(torch.empty_like(param, device='meta'), requires_grad=False)
                    weight_loader = getattr(param, 'weight_loader', None)
                    if weight_loader is not None:
                        meta_param.weight_loader = weight_loader
                    weights._parameters[name] = meta_param
                    released = True
            weights._loaded_parts.clear()
            weights.cpu_resident = False
        return released

    @property
    def cpu_resident(self) -> bool:
        """Whether either source weight holder retains CPU-resident tensors."""
        return bool(self.gate_up.cpu_resident or self.down.cpu_resident)

    def release_cpu_weights(self) -> bool:
        """Release CPU-resident source parameters after packing.

        Replaces materialized host parameters with ``meta`` placeholders while
        preserving ``weight_loader``. No-op if the parameters are not
        CPU-resident or are already ``meta``.
        """
        if not self.gate_up.cpu_resident and not self.down.cpu_resident:
            return False
        return self._release_source_params(require_cpu_resident=True)

    def sleep_release(self, level: int = 1, retire_sync: bool = True):
        """Release packed handles and sleep-level-specific source buffers.

        Packed handles bypass module moves. Level 1 retains the CPU-direct source bytes for re-packing; level 2 releases
        them before rebuild.
        """
        self.impl.sleep_release(retire_sync=retire_sync)
        if level == 2:
            self._release_source_params(require_cpu_resident=False)

    def sleep_wakeup(self):
        """Re-pack from the CPU-resident parameters.

        No spill happened (the parameters never left the host), so the
        wakeup walk lands here after ``Module.to(cuda)`` — which the
        CPU-resident parameters skip via ``_apply`` — and only the pack
        step runs.
        """
        if self.gate_up.qweight.is_meta or self.gate_up.qweight.numel() == 0:
            raise RuntimeError(
                'TurboMind W4A16 MoE weights were never loaded or were released; '
                'wakeup cannot re-pack an empty or meta module. '
                'Set LMDEPLOY_TM_KEEP_CPU_WEIGHTS=1 to retain CPU-resident source weights for sleep/wakeup.')
        self.gate_up.validate_complete()
        self.down.validate_complete()
        self.impl.update_weights(
            self.gate_up.qweight.data,
            self.gate_up.scales.data,
            self.gate_up.qzeros.data,
            self.down.qweight.data,
            self.down.scales.data,
            self.down.qzeros.data,
        )

    def dispatch(self, state: dict):
        """Gather eager default-TP inputs.

        Under EP (moe_tp==1) the gather is a no-op: every rank keeps the full token batch and serves only its local
        experts.
        """
        moe_type = state['moe_type']
        if moe_type != MoeType.Default:
            raise NotImplementedError(f'TurboMind W4A16 MoE does not support MoE mode: {moe_type}')
        hidden_states, topk_weights, topk_idx = moe_gather_inputs(
            state['hidden_states'],
            state['topk_weights'],
            state['topk_idx'],
            group=self.gather_group,
        )
        return {
            'hidden_states': hidden_states,
            'topk_idx': topk_idx,
            'topk_weights': topk_weights,
            'moe_type': moe_type,
        }

    def gemm(self, state: dict):
        """Run the TurboMind grouped implementation."""
        topk_idx = state['topk_idx']
        if self.ep > 1:
            # Global router ids -> local blocked slots. ``blocked_route``
            # indexes prefix sums by raw id and the packed weights are
            # (num_local_experts, ...), so the remap must happen before
            # routing. Foreign experts fall outside [0, num_local_experts)
            # and are parked in the skip block (zeroed before the reduce),
            # which is exactly the per-rank partial this route reduces.
            topk_idx = topk_idx - self.first_local_expert
        output = self.impl.forward(
            state['hidden_states'],
            state['topk_weights'],
            topk_idx,
        )
        return {'hidden_states': output, 'moe_type': state['moe_type']}

    def combine(self, state: dict):
        """Apply the existing MoE TP reduction contract exactly once."""
        moe_type = state['moe_type']
        if moe_type != MoeType.Default:
            raise NotImplementedError(f'TurboMind W4A16 MoE does not support MoE mode: {moe_type}')
        if self.ep > 1:
            # Every rank owns one expert subset. Either reconstruct routed
            # output here, or let a caller reduce routed plus TP-sharded
            # shared output together; never perform both reductions. Kimi-style
            # callers reduce only shared under EP and set this flag through
            # ep_routed_reduce_required() — see the CONTRACT comment in
            # kimi_k2_language.KimiK2MoE.__init__.
            if self.all_reduce:
                hidden_states = state['hidden_states']
                output_dtype = hidden_states.dtype
                if self.tp_reduce_dtype is not None and output_dtype != self.tp_reduce_dtype:
                    hidden_states = hidden_states.to(self.tp_reduce_dtype)
                dist.all_reduce(hidden_states, group=self.ep_group)
                if hidden_states.dtype != output_dtype:
                    hidden_states = hidden_states.to(output_dtype)
                state['hidden_states'] = hidden_states
            return {'hidden_states': state['hidden_states'], 'moe_type': moe_type}
        if self.all_reduce:
            state['hidden_states'] = moe_reduce(
                state['hidden_states'],
                rank=self.tp_rank,
                tp_mode=self.tp_mode,
                group=self.tp_group,
            )
        return {'hidden_states': state['hidden_states'], 'moe_type': moe_type}

    def wait(self, state: dict):
        """Async execution is outside the synchronous eager path."""
        raise NotImplementedError('TurboMind W4A16 MoE only supports synchronous eager execution.')
