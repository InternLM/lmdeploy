# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""W4A16 linear layers backed by the TurboMind GEMM channel.

The shapes mirror the AWQ family (plain, merged, QKV). A shared mixin swaps the backend operator and the post-load
weight update; everything else -- weight layout, loaders, TP splitting, forward plumbing -- stays inherited from the AWQ
classes.
"""

from contextlib import nullcontext

import torch

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.cuda.tm_gemm_modules import TurbomindGemmW4A16Impl
from lmdeploy.pytorch.backends.tm_gemm_modules import LinearTmGemmBuildSpec
from lmdeploy.pytorch.models.patch import get_build_model_context

from .awq import AwqLinear, MergedAwqLinear, QKVAwqLinear


class TmGemmLinearMixin:
    """TurboMind GEMM adaptation shared by the plain, merged, and QKV linears.

    The TurboMind route packs CPU-direct: at module build time the packed
    quant storages (qweight/scales/qzeros) are routed to the host, so the
    loader fills CPU buffers and ``update_weights`` packs from host memory.
    The raw weights never occupy device memory, so the former spill (copy to
    CPU, free the GPU storage) has nothing left to free.

    ``cpu_resident`` (default true) selects this CPU-direct route.
    Modules that feed ``get_unquantized_weight`` (MLA absorption such as
    kv_b_proj) set it to False: they keep device-resident registered copies
    because the absorption path reads them through the module.

    Two seams of the AWQ shapes are overridden:

    - ``_build_impl`` requests ``LinearTmGemmBuildSpec``. The backend probe
      then picks the TurboMind kernel per module and falls back to the AWQ
      Triton kernel otherwise (which keeps CUDA-resident weights), mirroring
      the ``LMDEPLOY_W4A16_GEMM_BACKEND`` semantics.
    - ``update_weights`` packs into the TurboMind channel from the
      registered storages (host-resident under the CPU-direct route).
    """

    def _build_impl(self, in_features: int, out_features: int, w_bit: int, group_size: int, bias: bool,
                    output_dtype: torch.dtype, device: torch.device):
        """Build the backend operator with the TurboMind GEMM spec."""
        # Provider checks must inspect the device that owns these weights.
        device_guard = torch.cuda.device(device) if device.type == 'cuda' else nullcontext()
        with device_guard:
            return get_backend().build_op(
                LinearTmGemmBuildSpec(
                    in_features=in_features,
                    out_features=out_features,
                    w_bit=w_bit,
                    group_size=group_size,
                    bias=bias,
                    output_dtype=output_dtype,
                    prefix=self.tm_prefix,
                ),
                enable_deterministic=get_build_model_context().enable_deterministic,
            )

    def get_unquantized_weight(self, out_dtype: torch.dtype) -> torch.Tensor:
        """Return the local dequantized weight in ``[out_features,
        in_features]`` layout."""
        if self.cpu_resident:
            # The raw quant storages are host-resident on the CPU-direct
            # route; the identity probe below would run on host while the
            # packed handle lives on device. Callers on this route (MLA
            # absorption) must construct the module with
            # cpu_resident=False to keep device-resident storages.
            raise NotImplementedError(
                'get_unquantized_weight() is not supported while the module '
                'is CPU-resident (TurboMind CPU-direct packing route); '
                'rebuild with cpu_resident=False.')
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

    @property
    def cpu_resident(self) -> bool:
        """Whether the packed quant storages live on the host (CPU-direct
        TurboMind route)."""
        return (self.cpu_resident_requested
                and isinstance(getattr(self, 'impl', None), TurbomindGemmW4A16Impl))

    @cpu_resident.setter
    def cpu_resident(self, value: bool) -> None:
        self.cpu_resident_requested = bool(value)

    def release_cpu_weights(self) -> bool:
        """Replace CPU-resident quant storages with meta tensors after packing.

        Preserves loader metadata (including ``weight_loader``) and leaves
        ``bias`` untouched. Returns ``True`` when at least one CPU parameter
        was released; no-op returning ``False`` when not CPU-resident or
        already on ``meta``.
        """
        if not getattr(self, 'cpu_resident', False):
            return False
        released = False
        for name in ('qweight', 'scales', 'qzeros'):
            param = self._parameters.get(name)
            if param is None or param.is_meta or param.device.type != 'cpu':
                continue
            meta_param = torch.nn.Parameter(torch.empty_like(param, device='meta'), requires_grad=False)
            for attr in ('weight_loader', 'weight_spliter', '_weight_type'):
                if hasattr(param, attr):
                    setattr(meta_param, attr, getattr(param, attr))
            self._parameters[name] = meta_param
            released = True
        if released:
            self.cpu_resident = False
        return released

    def register_all_parameters(self, qweight: torch.Tensor, scales: torch.Tensor, qzeros: torch.Tensor,
                                bias: torch.Tensor | None = None):
        """Register the packed storages as parameters.

        At module build time the storages are still the untouched CUDA
        empties ``create_weights`` produced. When the probe picked the
        TurboMind channel (and the module is not MLA-exempt), they are
        replaced with host empties so the loader fills CPU-direct buffers.
        Later calls re-register the loaded storages verbatim: the channel
        has already packed them, and a fresh allocation would only discard
        data. Bias always stays on the module device — forward reads it
        python-side on every call.
        """
        if self.cpu_resident and qweight.is_cuda:
            qweight = torch.empty(tuple(qweight.shape), dtype=qweight.dtype, device='cpu')
            scales = torch.empty(tuple(scales.shape), dtype=scales.dtype, device='cpu')
            qzeros = torch.empty(tuple(qzeros.shape), dtype=qzeros.dtype, device='cpu')
        super().register_all_parameters(qweight, scales, qzeros, bias)

    def _apply(self, fn, recurse=True):
        """Keep the host-resident quant storages out of module moves.

        They are the CPU-direct pack source: the engine's moves (the
        post-load ``Module.to(cuda)`` and wakeup's ``to(cuda)``) must not
        re-upload them. Bias and any other registered tensors still travel.
        """
        if not self.cpu_resident:
            return super()._apply(fn, recurse=recurse)
        pinned = [(name, self._parameters.pop(name)) for name in ('qweight', 'scales', 'qzeros')
                  if name in self._parameters]
        try:
            return super()._apply(fn, recurse=recurse)
        finally:
            for name, param in pinned:
                self._parameters[name] = param

    def update_weights(self):
        """Pack into the TurboMind channel.

        Under the CPU-direct route the registered storages are host-resident
        and the channel's ``prepare_weight`` performs the H2D transform; no
        device-side raw copy exists to spill. The Triton fallback keeps its
        torch weights, and the MLA-exempt modules keep theirs by design.
        """
        if self.qweight.numel() == 0:
            # A dummy/skipped module has empty storages; packing would read
            # them pointlessly.
            return
        qweight, scales, qzeros, bias = self.impl.update_weights(self.qweight, self.scales, self.qzeros, self.bias)
        self.register_all_parameters(qweight, scales, qzeros, bias)

    def sleep_release(self, level: int = 1, retire_sync: bool = True):
        """Release native and, for level 2, host packing storages.

        Level-1 wakeup re-packs from the CPU-direct storages. Level 2 rebuilds the model, so retaining those storages
        only doubles host memory during rebuild.
        """
        if not isinstance(self.impl, TurbomindGemmW4A16Impl):
            return
        self.impl.sleep_release(retire_sync=retire_sync)
        if level == 2 and self.cpu_resident:
            for name in ('qweight', 'scales', 'qzeros'):
                param = self._parameters.get(name)
                if param is not None:
                    self._parameters[name] = torch.nn.Parameter(torch.empty_like(param, device='meta'),
                                                                requires_grad=False)

    def sleep_wakeup(self):
        """Re-pack after the model move.

        CPU-direct modules re-pack from the unchanged host storages; MLA-exempt modules re-pack from their registered
        CUDA copies. No spill/restore exists in either path.
        """
        if not isinstance(self.impl, TurbomindGemmW4A16Impl):
            return
        if self.qweight.is_meta or self.qweight.numel() == 0:
            raise RuntimeError(
                'TurboMind W4A16 weights are empty or meta (never loaded or released from CPU after packing); '
                'wakeup cannot re-pack them. Set LMDEPLOY_TM_KEEP_CPU_WEIGHTS=1 to retain CPU-resident '
                'source weights for level-1 sleep/wakeup.')
        self.impl.sleep_wakeup(self.qweight, self.scales, self.qzeros, self.bias)


class TmGemmLinear(TmGemmLinearMixin, AwqLinear):
    """W4a16 linear that prefers the TurboMind GEMM kernel.

    Falls back to the AWQ Triton kernel per layer when the registry probe
    rejects the shape, mirroring the ``LMDEPLOY_W4A16_GEMM_BACKEND``
    semantics.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        w_bit: int,
        group_size: int,
        bias: bool,
        device: torch.device | None = None,
        colwise: bool = True,
        is_tp: bool = False,
        all_reduce: bool = True,
        layer_type: str = 'attn',
        cpu_resident: bool = True,
        prefix: str = '',
    ):
        # The mixin reads these while the AWQ base class builds the operator.
        self.cpu_resident_requested = cpu_resident
        self.tm_prefix = prefix
        super().__init__(
            in_features,
            out_features,
            w_bit=w_bit,
            group_size=group_size,
            bias=bias,
            device=device,
            colwise=colwise,
            is_tp=is_tp,
            all_reduce=all_reduce,
            layer_type=layer_type,
        )


class MergedTmGemmLinear(TmGemmLinearMixin, MergedAwqLinear):
    """Merged AWQ linear that prefers the TurboMind GEMM kernel.

    Gate/up style merged projections issue one TurboMind GEMM call over the concatenated output columns.
    """

    def __init__(self,
                 in_features: int,
                 all_out_features: list[int],
                 w_bit: int,
                 group_size: int,
                 bias: bool,
                 device: torch.device | None = None,
                 is_tp: bool = True,
                 out_names: list[int] | None = None,
                 layer_type: str = 'attn',
                 cpu_resident: bool = True,
                 prefix: str = ''):
        self.cpu_resident_requested = cpu_resident
        self.tm_prefix = prefix
        super().__init__(
            in_features,
            all_out_features=all_out_features,
            w_bit=w_bit,
            group_size=group_size,
            bias=bias,
            device=device,
            is_tp=is_tp,
            out_names=out_names,
            layer_type=layer_type,
        )


class QKVTmGemmLinear(TmGemmLinearMixin, QKVAwqLinear):
    """QKV AWQ linear that prefers the TurboMind GEMM kernel."""

    def __init__(self,
                 in_features: int,
                 num_q_heads: int,
                 num_kv_heads: int,
                 head_size: int,
                 head_size_v: int,
                 w_bit: int,
                 group_size: int,
                 bias: bool = False,
                 device: torch.device | None = None,
                 is_tp: bool = True,
                 num_replicate_kv_heads: int = 1,
                 cpu_resident: bool = True,
                 prefix: str = ''):
        self.cpu_resident_requested = cpu_resident
        self.tm_prefix = prefix
        super().__init__(
            in_features,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            head_size_v=head_size_v,
            w_bit=w_bit,
            group_size=group_size,
            bias=bias,
            device=device,
            is_tp=is_tp,
            num_replicate_kv_heads=num_replicate_kv_heads,
        )
