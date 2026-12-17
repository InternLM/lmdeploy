# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Float-quantized linear layers backed by the TurboMind GEMM channel.

Two lanes served by one implementation family:

- ``nvfp4``: compressed-tensors ``nvfp4-pack-quantized`` checkpoints. The
  module registers the checkpoint suffixes as parameter names
  (``weight_packed``/``weight_scale``/``weight_global_scale``), so raw
  checkpoint keys load without any stream-level renaming. Compute dtype is
  fp16; inputs are converted like the W4A16 route.
- ``ct_fp8``: compressed-tensors ``float-quantized`` FP8 checkpoints
  (per-channel ``weight_scale`` ``[N, 1]`` or 128-blocked). Compute dtype
  is bf16; the kernel quantizes activations dynamically.

Merged projections (gate/up, QKV) pack compatible shards into a single handle
when their global scales match and scale blocks align; otherwise each shard
keeps its own packed handle and forward concatenates the shard outputs before
the module-level activation.

CPU-direct packing: the checkpoint-layout quant parameters
(``weight_packed``/``weight_scale``/``weight_global_scale``/``weight``)
are CPU-resident and are the single source of truth -- the TurboMind
channel packs from the host (its pack API is device-agnostic, proven by
the CPU-source parity gates in the lane suites). Bias stays on the module
device because forward adds it python-side. Sleep/wakeup re-pack from the
unchanged host params; there is no device copy to spill.
"""

from contextlib import nullcontext
from typing import Any

import torch
from torch import nn

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.tm_quant_modules import LinearTmQuantBuildSpec
from lmdeploy.pytorch.models.patch import get_build_model_context
from lmdeploy.pytorch.weight_loader.model_weight_loader import default_weight_loader
from lmdeploy.utils import get_logger

from ..utils import chunk_aligned, get_distribute_size
from .base import LinearBase
from .utils import QKVMixin, check_qkv_split_layout

logger = get_logger('lmdeploy')

_LANE_COMPUTE_DTYPE = {'nvfp4': torch.float16, 'ct_fp8': torch.bfloat16}
_FP8_DTYPE = torch.float8_e4m3fn


class TmQuantLinearMixin:
    """Shared construction/pack plumbing for the TurboMind float lanes."""

    lane: str
    cpu_resident = True

    @property
    def _fp8_block_out(self):
        """ct_fp8 scale layout: 1 = per-channel, 128 = blocked."""
        return 128 if getattr(self, 'fp8_blocked', False) else 1

    @property
    def block_size(self):
        """Output-channel block factor of the scale layout.

        The qwen3_5 fused-QKV loader divides section sizes by it when a 2-D tensor arrives with its dim0 already shrunk
        (blocked scales).
        """
        return self._fp8_block_out

    def _blocked_scale_sections(self, out_features_list):
        """Per-section scale row counts: ceil(N_i / block_out).

        Only valid for quantize-then-concatenate checkpoints: each
        projection was quantized independently, so its scale rows are
        ``ceil(N_i / 128)``. A checkpoint quantized after physical fusion
        carries rows covering fused channels — when a section boundary is
        not a multiple of the block, blocks straddle the boundary and this
        per-section split silently applies the wrong scales. The two cases
        are indistinguishable by shape alone (row totals can coincide), so
        the ambiguous regime warns loudly instead of refusing.
        """
        block = self._fp8_block_out
        if len(out_features_list) > 1:
            boundary = 0
            for n in out_features_list[:-1]:
                boundary += n
                if boundary % block != 0:
                    logger.warning(
                        'blocked scale sections %s have a fused boundary at row %d that is not '
                        'a multiple of the block size %d. Per-section scale rows are only '
                        'correct for quantize-then-concatenate checkpoints; a checkpoint '
                        'quantized after physical fusion would be silently mis-scaled. If '
                        'in doubt, quantize each projection separately.',
                        list(out_features_list), boundary, block)
        return [(n + block - 1) // block for n in out_features_list]

    def get_unquantized_weight(self, out_dtype: torch.dtype) -> torch.Tensor:
        """Return the local dequantized weight in ``[out_features,
        in_features]`` layout."""
        if self.cpu_resident:
            # The raw quant storages are host-resident: this identity probe
            # would reach the device GEMM from the host. MLA absorption is
            # served by the ``cpu_resident=False`` modules instead; refuse
            # the host-resident ones loudly.
            raise NotImplementedError(
                'CPU-resident TurboMind float-quantized linears cannot serve '
                'get_unquantized_weight: the packed weights live on the host '
                'while the native GEMM channel runs on the device.')
        param = next(self.parameters())
        inputs = torch.eye(self.in_features, dtype=out_dtype, device=param.device)
        outputs = self._forward_default(inputs, all_reduce=False, tp_sizes=None)
        bias = getattr(self, 'bias', None)
        if bias is not None:
            outputs = outputs - bias
        # The packed forward returns one [K, N] plane per input row.
        if outputs.dim() == 3:
            assert outputs.size(0) == 1, 'expected a single [K, N] plane from the packed forward'
            outputs = outputs.squeeze(0)
        assert outputs.dim() == 2, f'unexpected forward output rank {outputs.dim()}, expected [1, K, N] or [K, N]'
        return outputs.T.to(out_dtype)

    def _apply(self, fn, recurse=True):
        """Keep the host-resident quant params out of module moves.

        They are the CPU-direct pack source: the engine's moves (the
        post-load ``Module.to(cuda)`` and wakeup's ``to(cuda)``) must not
        re-upload them. Bias and any other registered tensors still travel.
        """
        if not self.cpu_resident:
            return super()._apply(fn, recurse=recurse)
        pinned = [(name, self._parameters.pop(name)) for name in list(self._parameters) if name != 'bias']
        try:
            return super()._apply(fn, recurse=recurse)
        finally:
            for name, param in pinned:
                self._parameters[name] = param

    def _create_lane_weights(self, in_features: int, out_features: int, bias: bool, device: torch.device,
                             cpu_resident: bool = True):
        """Allocate the checkpoint-layout parameters of one lane.

        CPU-direct packing (``cpu_resident=True``): the quantized
        checkpoint-layout tensors are the host source of truth (single
        occupancy -- there is no device-side raw copy), and the channel's
        ``prepare_weight`` performs the H2D transform. With
        ``cpu_resident=False`` (device-coherent consumers such as MLA
        absorption) the tensors are allocated on the module device. Bias
        stays on the module device either way: forward adds it python-side
        against device-resident activations. Meta-init flows keep deferred
        allocation instead of forcing host buffers.
        """
        pack_device = torch.device('cpu') if cpu_resident and device.type != 'meta' else device
        compute_dtype = _LANE_COMPUTE_DTYPE[self.lane]
        params: dict[str, torch.Tensor | None] = {}
        if self.lane == 'nvfp4':
            if in_features % 16 != 0:
                raise ValueError(f'NVFP4 requires in_features % 16 == 0, got {in_features}')
            if out_features % 2 != 0:
                raise ValueError(f'NVFP4 requires out_features % 2 == 0, got {out_features}')
            params['weight_packed'] = torch.empty((out_features, in_features // 2), dtype=torch.uint8,
                                                  device=pack_device)
            params['weight_scale'] = torch.empty((out_features, in_features // 16), dtype=_FP8_DTYPE,
                                                 device=pack_device)
            params['weight_global_scale'] = torch.full((self.num_shards, ), float('nan'), dtype=torch.float32,
                                                       device=pack_device)
        else:
            if in_features % 128 != 0:
                raise ValueError(f'CT FP8 requires in_features % 128 == 0, got {in_features}')
            if out_features % 2 != 0:
                raise ValueError(f'CT FP8 requires out_features % 2 == 0, got {out_features}')
            params['weight'] = torch.empty((out_features, in_features), dtype=_FP8_DTYPE, device=pack_device)
            if self._fp8_block_out == 1:
                # Per-channel checkpoint scales: [N, 1] (FP8Format(block_out=1)
                # expands them to the kernel's [K//128, N] layout in
                # finalize).
                scale_shape = (out_features, 1)
            else:
                # 128-blocked checkpoint scales follow the format's accepts
                # convention: [ceil(N/128), ceil(K/128)] (one scale per
                # output block per input group). Merged projections keep
                # per-projection sections of ceil(N_i/128) rows: a section
                # ending inside a block must not share its block row.
                if hasattr(self, 'all_out_features'):
                    scale_rows = sum(self._blocked_scale_sections(self.all_out_features))
                else:
                    scale_rows = (out_features + 127) // 128
                scale_shape = (scale_rows, (in_features + 127) // 128)
            params['weight_scale'] = torch.empty(scale_shape, dtype=compute_dtype, device=pack_device)
        params['bias'] = torch.empty((out_features, ), dtype=compute_dtype, device=device) if bias else None
        return params

    def _register_lane_parameters(self, params: dict[str, torch.Tensor | None]):
        """Register parameters under their checkpoint suffix names."""
        for name, tensor in params.items():
            if tensor is None:
                self.register_parameter(name, None)
                continue
            tensor = nn.Parameter(tensor, requires_grad=False)
            self.register_parameter(name, tensor)
            if name == 'weight_global_scale':
                # Per-shard per-tensor scales load by shard id.
                tensor.weight_loader = self.global_scale_loader
                tensor._weight_type = name
            else:
                tensor.weight_loader = self.weight_loader
                tensor._weight_type = name
            if name == 'weight_scale':
                tensor._tm_scale_block_out = self._fp8_block_out

    def _update_all_out_features(self, all_out_features: list[int]):
        """TP-distribute each fused section, keeping kernel N alignment."""
        world_size, rank = self.get_tp_world_rank()
        if world_size == 1:
            return list(all_out_features)
        align = 8  # the channel's dense families align N to 8 on both lanes
        return [get_distribute_size(out_feat, world_size, rank, align) for out_feat in all_out_features]

    def _shard_slices(self):
        """Row ranges of each shard inside the fused parameters."""
        ends = []
        total = 0
        for size in self.shard_sections:
            total += size
            ends.append(total)
        starts = [0] + ends[:-1]
        return list(zip(starts, ends, strict=True))

    def _section_slices(self, sections):
        """Row ranges of each section inside a parameter."""
        ends = []
        total = 0
        for size in sections:
            total += size
            ends.append(total)
        starts = [0] + ends[:-1]
        return list(zip(starts, ends, strict=True))

    def _lane_shards(self):
        """Per-shard views of the fused parameters for packing."""
        slices = self._shard_slices()
        if self.lane == 'nvfp4':
            weight_key, scale_key = 'weight_packed', 'weight_scale'
            gs = getattr(self, 'weight_global_scale')
            global_scales = [gs[i:i + 1] for i in range(self.num_shards)]
            scale_slices = slices
        else:
            weight_key, scale_key = 'weight', 'weight_scale'
            global_scales = None
            if self._fp8_block_out == 1:
                scale_slices = slices
            else:
                # Blocked scales hold one row per output block and each
                # fused section keeps its own ceil(N_i/128) rows (a section
                # may end inside a block), so slices come from the
                # per-section counts, not the contiguous row boundaries.
                scale_slices = self._section_slices(self._blocked_scale_sections(self.shard_sections))
        weights = [getattr(self, weight_key)[start:end] for start, end in slices]
        scales = [getattr(self, scale_key)[start:end] for start, end in scale_slices]
        biases = ([getattr(self, 'bias')[start:end] for start, end in slices]
                  if getattr(self, 'bias', None) is not None else None)
        return weights, scales, global_scales, biases

    def _build_impl(self, device: torch.device):
        """Build the TurboMind float-lane operator.

        No native fallback
        exists: a declined route raises with the routing reason.
        """
        device = torch.device(device) if not isinstance(device, torch.device) else device
        device_guard = (torch.cuda.device(device) if device is not None and device.type == 'cuda'
                        else nullcontext())
        with device_guard:
            return get_backend().build_op(
                LinearTmQuantBuildSpec(
                    in_features=self.in_features,
                    out_features=self.out_features,
                    lane=self.lane,
                    bias=getattr(self, 'bias_flag', False),
                    fp8_block_out=self._fp8_block_out if self.lane == 'ct_fp8' else None,
                    prefix=getattr(self, 'tm_prefix', ''),
                ),
                enable_deterministic=get_build_model_context().enable_deterministic,
            )

    def update_weights(self):
        """Pack the checkpoint-layout parameters into the TurboMind channel."""
        weights, scales, global_scales, biases = self._lane_shards()
        if self.lane == 'nvfp4':
            # Loud gate: the gs param starts NaN; a slot never reached by a
            # loader means the checkpoint carries no global scale for that
            # shard and the kernel epilogue would silently skip the multiply
            # (output off by gs). Refuse to pack garbage.
            gs = getattr(self, 'weight_global_scale')
            if not bool(torch.isfinite(gs).all()):
                raise ValueError(
                    f'{type(self).__name__} lane nvfp4 has uninitialized '
                    'weight_global_scale slots: the checkpoint bundle '
                    'carries no global scale for every shard; loading it '
                    'as-is would compute silently wrong results (output '
                    'off by the global scale)')
        self.impl.update_weights(weights, scales, global_scales, biases)

    def release_cpu_weights(self) -> bool:
        """Replace CPU-resident quant source params with ``meta`` tensors.

        Keeps ``bias`` untouched and preserves ``weight_loader`` metadata on
        each replaced parameter. Returns ``False`` when the module is not
        CPU-resident or its source parameters are already on ``meta``.
        """
        if not getattr(self, 'cpu_resident', False):
            return False
        released = False
        for name, param in tuple(self._parameters.items()):
            if name == 'bias' or param is None or param.is_meta or param.device.type != 'cpu':
                continue
            meta_param = nn.Parameter(torch.empty_like(param, device='meta'), requires_grad=False)
            for attr in ('weight_loader', 'weight_spliter', '_weight_type', '_tm_scale_block_out'):
                value = getattr(param, attr, None)
                if value is not None:
                    setattr(meta_param, attr, value)
            self._parameters[name] = meta_param
            released = True
        if released:
            self.cpu_resident = False
        return released

    def sleep_release(self, level: int = 1, retire_sync: bool = True):
        """Release packed handles and level-two checkpoint storages."""
        self.impl.sleep_release(retire_sync=retire_sync)
        if level == 2 and self.cpu_resident:
            for name, param in tuple(self._parameters.items()):
                if name != 'bias' and param is not None:
                    self._parameters[name] = nn.Parameter(torch.empty_like(param, device='meta'),
                                                          requires_grad=False)

    def sleep_wakeup(self):
        """Re-pack from the unchanged host params after wakeup."""
        source_names = (('weight_packed', 'weight_scale', 'weight_global_scale')
                        if self.lane == 'nvfp4' else ('weight', 'weight_scale'))
        for name in source_names:
            param = getattr(self, name, None)
            if param is None or param.is_meta or param.numel() == 0:
                raise RuntimeError(
                    f'TurboMind {self.lane} parameter {name!r} was never loaded or was released; '
                    'wakeup cannot re-pack an empty or meta module. '
                    'Set LMDEPLOY_TM_KEEP_CPU_WEIGHTS=1 to retain host source weights for sleep/wakeup.')
        self.update_weights()

    def _forward_default(self, x, all_reduce, tp_sizes):
        """Default forward implement."""
        biases = None
        bias = getattr(self, 'bias', None)
        if bias is not None:
            biases = [bias[s:e] for s, e in self._shard_slices()]
        return self.impl.forward(
            x,
            biases=biases,
            all_reduce=all_reduce,
            group=self.tp_group,
            rank=self.tp_rank,
            scatter_size=tp_sizes,
        )


class TmQuantLinear(TmQuantLinearMixin, LinearBase):
    """Single-shard float-quantized linear served by the TurboMind channel."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        lane: str,
        bias: bool,
        fp8_blocked: bool = False,
        device: torch.device | None = None,
        colwise: bool = True,
        is_tp: bool = False,
        all_reduce: bool = True,
        out_features_local: bool = False,
        layer_type: str = 'attn',
        prefix: str = '',
        cpu_resident: bool = True,
    ):
        self.lane = lane
        self.fp8_blocked = fp8_blocked
        self.tm_prefix = prefix
        self.bias_flag = bias
        self.cpu_resident = cpu_resident
        self.init_tp_args(is_tp, all_reduce, colwise, layer_type)
        if fp8_blocked and self.tp > 1:
            raise NotImplementedError('Blocked CT FP8 TP sharding is not implemented; '
                                      'serve blocked float-quantized checkpoints with tp=1.')
        self.num_shards = getattr(self, 'num_shards', 1)
        if self.is_tp and not out_features_local:
            world_size, rank = self.get_tp_world_rank()
            if colwise:
                if out_features % 8 != 0:
                    raise ValueError('Float-quantized lanes shard the output dim with '
                                     f'alignment 8; out_features % 8 must be 0, got {out_features}')
                out_features = get_distribute_size(out_features, world_size, rank, align=8)
            else:
                in_features = get_distribute_size(in_features,
                                                  world_size,
                                                  rank,
                                                  align=16 if lane == 'nvfp4' else 128)
        self.in_features = in_features
        self.out_features = out_features
        self.shard_sections = [out_features]
        # Callers may pass a device string; normalize before any .type read.
        device = torch.device(device) if device is not None and not isinstance(device, torch.device) else \
            (device or torch.device('cpu'))
        params = self._create_lane_weights(in_features, out_features, bias, device,
                                           cpu_resident=self.cpu_resident)
        LinearBase.__init__(
            self,
            dtype=_LANE_COMPUTE_DTYPE[lane],
            device=device,
            colwise=colwise,
            is_tp=is_tp,
            all_reduce=all_reduce,
            layer_type=layer_type,
        )
        self.impl = self._build_impl(device)
        self._register_lane_parameters(params)

    def global_scale_loader(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor):
        """Plain variants keep one global scale per rank, whole."""
        default_weight_loader(param, loaded_weight.reshape(1))

    def setup_loaders(self):
        """Rebind the parameter loaders to the module's current loaders.

        Model patches that override ``weight_loader`` (e.g. non-uniform QKV
        TP splits) re-run this so the parameters pick up the patched
        loader.
        """
        for name, param in self.named_parameters(recurse=False):
            if param is None:
                continue
            param.weight_loader = self.global_scale_loader if name == 'weight_global_scale' else self.weight_loader

    def weight_loader(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor):
        """Weight loader for the plain variants."""
        if not self.is_tp:
            return default_weight_loader(param, loaded_weight)

        world_size, rank = self.get_tp_world_rank()
        weight_type = param._weight_type
        if self.colwise:
            if weight_type == 'bias':
                weight = chunk_aligned(loaded_weight, world_size, 0, 8)[rank]
                return default_weight_loader(param, weight)
            # weight / packed weight / scale rows split by output channels
            weight = chunk_aligned(loaded_weight, world_size, 0, 8)[rank]
            return default_weight_loader(param, weight)

        # rowwise: the input dim splits, per-channel scales stay whole.
        if weight_type == 'bias':
            if rank != 0:
                loaded_weight = torch.zeros_like(loaded_weight)
            return default_weight_loader(param, loaded_weight)
        if weight_type == 'weight_scale' and loaded_weight.size(-1) == 1:
            return default_weight_loader(param, loaded_weight)
        if weight_type == 'weight_packed':
            # packed rows: 8 bytes hold one 16-code group
            weight = chunk_aligned(loaded_weight, world_size, -1, 8)[rank]
            return default_weight_loader(param, weight)
        if weight_type == 'weight_scale':
            # The allocation distributes the input dim through
            # get_distribute_size (align=16 for nvfp4 groups; the scale
            # columns inherit that distribution). A plain torch.chunk splits
            # by ceil-counts instead and disagrees whenever the group count
            # does not divide the TP degree -- it can even emit fewer chunks
            # than world_size, leaving the top ranks without a shard.
            sections = [
                get_distribute_size(loaded_weight.size(-1), world_size, r, 1)
                for r in range(world_size)
            ]
            weight = loaded_weight.split(sections, dim=-1)[rank]
            return default_weight_loader(param, weight)
        if weight_type == 'weight':
            # fp8 weight: [N, K], split K with the kernel's 128 alignment
            weight = chunk_aligned(loaded_weight, world_size, -1, 128)[rank]
            return default_weight_loader(param, weight)
        return default_weight_loader(param, loaded_weight)


class MergedTmQuantLinear(TmQuantLinear):
    """Fused-output float-quantized linear (gate/up style).

    Compatible shards merge into a single packed handle; shards with distinct
    global scales or unaligned blocked scales keep one handle per shard and
    forward concatenates the outputs.
    """

    def __init__(
        self,
        in_features: int,
        all_out_features: list[int],
        lane: str,
        bias: bool,
        fp8_blocked: bool = False,
        device: torch.device | None = None,
        is_tp: bool = True,
        out_names: list[Any] | None = None,
        layer_type: str = 'attn',
        prefix: str = '',
        cpu_resident: bool = True,
    ):
        self.init_tp_args(is_tp, all_reduce=False, colwise=True, layer_type=layer_type)
        self.split_section = list(all_out_features)
        if out_names is None:
            out_names = torch.arange(len(all_out_features)).tolist()
        self.out_names_map = dict((name, idx) for idx, name in enumerate(out_names))
        self.num_shards = len(all_out_features)
        self.all_out_features = self._update_all_out_features(all_out_features)
        out_features = sum(self.all_out_features)
        super().__init__(
            in_features,
            out_features,
            lane,
            bias,
            fp8_blocked=fp8_blocked,
            device=device,
            colwise=True,
            is_tp=is_tp,
            out_features_local=True,
            layer_type=layer_type,
            prefix=prefix,
            cpu_resident=cpu_resident,
        )
        self.shard_sections = list(self.all_out_features)
        self.setup_loaders()

    def setup_loaders(self):
        """Attach loaders and fused-checkpoint splitters to every parameter."""
        super().setup_loaders()
        for name, param in self.named_parameters(recurse=False):
            if param is None:
                continue
            if name == 'weight_global_scale':
                param.weight_spliter = self.global_scale_spliter
            elif name == 'weight_scale' and self._fp8_block_out != 1:
                param.weight_spliter = self.blocked_scale_spliter
            else:
                param.weight_spliter = self.weight_spliter

    def weight_spliter(self, loaded_weight: torch.Tensor):
        """Split a fused checkpoint tensor at its original output sections."""
        return loaded_weight.split(self.split_section, dim=0)

    def global_scale_spliter(self, loaded_weight: torch.Tensor):
        """Duplicate one fused per-tensor scale for every logical
        projection."""
        return (loaded_weight, ) * self.num_shards

    def blocked_scale_spliter(self, loaded_weight: torch.Tensor):
        """Split a physical fused checkpoint by blocked scale-row counts."""
        sections = self._blocked_scale_sections(self.split_section)
        return loaded_weight.split(sections, dim=0)

    def _target_shard(self, param: torch.nn.Parameter, idx: int):
        """View one rank-local target section independently of source
        chunks."""
        sections = self.all_out_features
        if param._weight_type == 'weight_scale' and self._fp8_block_out != 1:
            sections = self._blocked_scale_sections(sections)
        start = sum(sections[:idx])
        return param.data.narrow(0, start, sections[idx])

    def global_scale_loader(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, shard_id: Any | None = None):
        """Load one shard's per-tensor global scale.

        Per-shard checkpoints pass ``shard_id`` and fill their own slot; a
        fused checkpoint module carries ONE scale for all sections, so no
        shard id broadcasts it into every slot.
        """
        if shard_id is None:
            default_weight_loader(param, loaded_weight.reshape(1).expand(param.shape))
            return
        idx = self.out_names_map[shard_id]
        default_weight_loader(param[idx:idx + 1], loaded_weight.reshape(1))

    def weight_loader(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, shard_id: Any = 0):
        """Weight loader splitting the fused parameter rows by shard."""
        idx = self.out_names_map[shard_id]
        param_w = self._target_shard(param, idx)
        if self.tp == 1:
            param_w.copy_(loaded_weight)
            return
        align = 1 if param._weight_type == 'weight_scale' and self._fp8_block_out != 1 else 8
        weight = chunk_aligned(loaded_weight, self.tp, 0, align)[self.tp_rank]
        param_w.copy_(weight)


class QKVTmQuantLinear(MergedTmQuantLinear, QKVMixin):
    """QKV float-quantized linear served by the TurboMind channel."""

    def __init__(
        self,
        in_features: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_size: int,
        head_size_v: int,
        lane: str,
        bias: bool = False,
        fp8_blocked: bool = False,
        device: torch.device | None = None,
        is_tp: bool = True,
        num_replicate_kv_heads: int = 1,
        prefix: str = '',
        cpu_resident: bool = True,
    ):
        self.init_tp_args(is_tp, all_reduce=False, colwise=True, layer_type='attn')
        QKVMixin.__init__(
            self,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            head_size_v=head_size_v,
            num_replicate_kv_heads=num_replicate_kv_heads,
            is_tp=is_tp,
            tp=self.tp,
            tp_rank=self.tp_rank,
        )
        super().__init__(
            in_features,
            self.get_qkv_out_feautures(),
            lane,
            bias,
            fp8_blocked=fp8_blocked,
            device=device,
            is_tp=is_tp,
            out_names=('q', 'k', 'v'),
            layer_type='attn',
            prefix=prefix,
            cpu_resident=cpu_resident,
        )

    def _update_all_out_features(self, all_out_features: list[int]):
        """Head-derived sections distribute exactly; alignment is inherited
        from the head geometry."""
        return all_out_features

    def weight_loader(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, shard_id: Any = 'q'):
        """Weight loader with non-replicated k/v head chunking."""
        world_size, rank = self.get_tp_world_rank()
        chunk_size, chunk_idx = world_size, rank
        idx = self.out_names_map[shard_id]

        if self.num_replicate_kv_heads > 1 and shard_id in ('k', 'v'):
            chunk_size = world_size // self.num_replicate_kv_heads
            chunk_idx = rank // self.num_replicate_kv_heads

        param_w = self._target_shard(param, idx)
        # Chunk at head granularity like the dense QKV loader, expressed in
        # the param's row units: packed weights, fp8 weights, per-channel
        # scales and nvfp4 weight scales carry one row per channel
        # (head_size rows per head). A flat alignment splits by ceil-counts
        # and disagrees with the front-heavy head distribution whenever
        # heads per rank are uneven. Blocked scales never shard (tp > 1 is
        # refused at construction).
        if param._weight_type == 'weight_scale':
            if self._fp8_block_out != 1:
                align = 1
            else:
                rows_per_head = self.head_size_v if shard_id == 'v' else self.head_size
                # nvfp4 weight_scale dim0 is one row per output channel, the
                # same row semantics as fp8 per-channel scales: head-granular
                # alignment, not channels/16.
                align = rows_per_head
        else:
            align = self.head_size_v if shard_id == 'v' else self.head_size
        weight = chunk_aligned(loaded_weight, chunk_size, 0, align)[chunk_idx]
        param_w.copy_(weight)

    def blocked_scale_spliter(self, loaded_weight: torch.Tensor, layout: str = 'default'):
        """Split a physical fused QKV checkpoint's blocked scales."""
        check_qkv_split_layout(layout)
        if layout != 'default':
            raise NotImplementedError(
                f'Blocked CT FP8 QKV scale splitting only supports layout="default", got {layout!r}.')
        return super().blocked_scale_spliter(loaded_weight)

    def weight_spliter(self, loaded_weight: torch.Tensor, layout: str = 'default'):
        """Split fused QKV checkpoint tensors in source layout."""
        check_qkv_split_layout(layout)
        if layout == 'default':
            return loaded_weight.split(self.qkv_split_section, dim=0)
        assert self.head_size == self.head_size_v
        heads = [section // self.head_size for section in self.qkv_split_section]
        kv_heads = heads[-1]
        loaded_weight = loaded_weight.unflatten(0, (kv_heads, -1, self.head_size))
        q = loaded_weight[:, :-2].flatten(0, 2)
        k = loaded_weight[:, -2].flatten(0, 1)
        v = loaded_weight[:, -1].flatten(0, 1)
        return q, k, v
