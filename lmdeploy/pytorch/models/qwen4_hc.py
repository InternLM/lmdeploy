# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 gated residuals, adapted from vLLM's Qwen4 hyperconnections."""

import threading
from functools import cache

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.modules import module as nn_module

from ..qwen4_prefill import is_qwen4_long_prefill, qwen4_prefill_tokens


def _use_triton(residual: torch.Tensor) -> bool:
    return (residual.is_cuda and torch.version.cuda is not None and residual.dtype == torch.bfloat16
            and residual.numel() > 0 and residual.stride(-1) == 1 and not torch.is_grad_enabled())


@cache
def _sm90(device: torch.device) -> bool:
    return (device.type == 'cuda' and torch.version.cuda is not None
            and torch.cuda.get_device_capability(device) == (9, 0))


_HC_MEDIUM_SMALL_M = threading.local()


def set_hc_medium_small_m(enabled: bool) -> bool:
    prev = getattr(_HC_MEDIUM_SMALL_M, 'enabled', False)
    _HC_MEDIUM_SMALL_M.enabled = bool(enabled)
    return prev


def _has_no_global_hooks() -> bool:
    return not (nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks)


def _is_unhooked_module(module: nn.Module, expected_type: type | tuple[type, ...] | None = None,
                        *, method: str = 'forward') -> bool:
    if expected_type is not None:
        matched = (type(module) in expected_type if isinstance(expected_type, tuple)
                   else type(module) is expected_type)
        if not matched:
            return False
    return method not in vars(module) and not (module._forward_hooks or module._forward_pre_hooks)


def _plain_linear(module: nn.Module) -> bool:
    return (_is_unhooked_module(module, nn.Linear) and module.bias is None
            and _has_no_global_hooks() and not torch.is_autocast_enabled())


@cache
def _get_hc_down_silu(device: torch.device):
    from ..kernels.cuda.qwen4_hc import has_sm90_hc_cute

    if has_sm90_hc_cute(device):
        try:
            from ..kernels.cuda.qwen4_hc_down import hc_down_silu
        except (ImportError, OSError):
            return None
        return hc_down_silu
    return None


class GroupedGemmaRMSNorm(nn.Module):
    """Normalize each residual stream with its own offset scale."""

    def __init__(self, hidden_size: int, hc_count: int, eps: float, dtype: torch.dtype, device=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hc_count * hidden_size, dtype=dtype, device=device))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize the streams packed along the final dimension.

        Compute the inverse RMS in FP32 per ``hidden_size`` features, apply the per-channel scale ``1 + weight``
        and return the original shape and dtype.
        """
        streams = hidden_states.float().unflatten(-1, (-1, self.hidden_size))
        inverse_rms = torch.rsqrt(streams.square().mean(dim=-1, keepdim=True) + self.eps)
        normalized = (streams * inverse_rms).flatten(-2)
        return (normalized * (1.0 + self.weight.float())).to(hidden_states.dtype)


class Qwen4GatedResidual(nn.Module):
    """Read from the residual streams and gate the corresponding write back."""

    def __init__(self, config, dtype: torch.dtype, device=None, *, use_combine: bool = True,
                 tiled_norm: bool | None = None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.tiled_norm = tiled_norm
        hyper_size = self.hc_count * self.hidden_size
        linear_kwargs = dict(bias=False, dtype=dtype, device=device)
        self.hc_norm = GroupedGemmaRMSNorm(self.hidden_size, self.hc_count, config.rms_norm_eps, dtype, device)
        self.input_mix_weight_down = nn.Linear(hyper_size, config.hc_lowrank, **linear_kwargs)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, hyper_size, **linear_kwargs)
        self.block_inject_weight = nn.Linear(hyper_size, self.hc_count, **linear_kwargs) if use_combine else None
        self.register_buffer('_down_inject_weight', None, persistent=False)

    def _packed_weights(self) -> torch.Tensor | None:
        packed = self._down_inject_weight
        if packed is None:
            return None
        down = self.input_mix_weight_down.weight
        inject = self.block_inject_weight.weight
        if (down.device == inject.device == packed.device and down.dtype == inject.dtype == packed.dtype
                and down.shape == (256, 8192) and inject.shape == (4, 8192)
                and packed.shape == (272, 8192)
                and down.is_contiguous() and inject.is_contiguous() and packed.is_contiguous()
                and down.data_ptr() == packed.data_ptr()
                and inject.data_ptr() == packed.data_ptr() + down.numel() * down.element_size()):
            return packed
        return None

    @torch.no_grad()
    def process_weights_after_loading(self):
        """Pack the SM90 down and injection projections into one BF16 buffer.

        The ``[272, 8192]`` buffer holds 256 down rows, four injection rows and 12 zero rows for the long-prefill
        GEMM geometry. Both checkpoint parameters become views of their slices, so weight reloads update the
        packed kernel inputs through the same parameters.
        """
        if self.block_inject_weight is None:
            return
        down = self.input_mix_weight_down.weight
        inject = self.block_inject_weight.weight
        if (self.tiled_norm is None or not _sm90(down.device) or down.dtype != torch.bfloat16
                or (down.shape, inject.shape) != ((256, 8192), (4, 8192))
                or inject.device != down.device or inject.dtype != down.dtype or self._packed_weights() is not None):
            return
        # The same storage serves the fused kernel and the original Linear
        # calls. Preserve both Parameter objects and checkpoint names on reload.
        packed = torch.cat((down, inject, down.new_zeros((12, down.shape[1]))))
        down.data = packed[:256]
        inject.data = packed[256:260]
        self._down_inject_weight = packed

    def mix(self, hyper_input: torch.Tensor, *, normalized: torch.Tensor | None = None
            ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return a normalized block input and per-stream injection logits."""
        weight = self.hc_norm.weight
        injection = None
        if (_use_triton(hyper_input) and hyper_input.size(-1) == weight.numel()
                and weight.device == hyper_input.device and weight.is_contiguous()):
            from ..kernels.cuda.qwen4_hc import grouped_gemma_rmsnorm, hc_gate_mix, hc_silu, try_hc_up_gate_mix_small_m

            if normalized is None:
                tiled_norm = self.tiled_norm if _sm90(hyper_input.device) else None
                normalized = grouped_gemma_rmsnorm(hyper_input, weight, self.hc_norm.eps, self.hc_count,
                                                    tiled=tiled_norm)
            down, inject = self.input_mix_weight_down, self.block_inject_weight
            rows = normalized.numel() // weight.numel()
            long_prefill = is_qwen4_long_prefill(rows)
            packed = self._packed_weights() if rows <= 64 or long_prefill else None
            if packed is not None and not (_plain_linear(down) and _plain_linear(inject)):
                packed = None
            down_silu = _get_hc_down_silu(normalized.device) if packed is not None and not long_prefill else None
            if down_silu is not None:
                lowrank, injection = down_silu(normalized.view(rows, -1), packed[:260])
                lowrank = lowrank.view(*normalized.shape[:-1], -1)
                injection = injection.view(*normalized.shape[:-1], self.hc_count)
            else:
                if packed is not None and long_prefill:
                    # The padded output extent selects the reference cuBLAS reduction.
                    projected = F.linear(normalized, packed)
                    down_logits, injection, _ = projected.split((256, 4, 12), dim=-1)
                else:
                    down_logits = down(normalized)
                lowrank = hc_silu(down_logits, self.hc_count, normalized.dtype)
            up = self.input_mix_weight_up
            mixed = None
            # Preserve the Linear call when callers instrument or replace it.
            max_small_m_rows = 64 if getattr(_HC_MEDIUM_SMALL_M, 'enabled', False) else 16
            if rows <= max_small_m_rows and _plain_linear(up):
                mixed = try_hc_up_gate_mix_small_m(lowrank, normalized, up.weight, self.hc_count)
            if mixed is None:
                mixed = hc_gate_mix(normalized, up(lowrank), self.hc_count)
        else:
            normalized = self.hc_norm(hyper_input)
            lowrank = self.input_mix_weight_down(normalized)
            lowrank = F.silu(lowrank.float() / self.hc_count).to(normalized.dtype)
            logits = self.input_mix_weight_up(lowrank)
            streams = normalized.float().unflatten(-1, (self.hc_count, self.hidden_size))
            gates = logits.float().sigmoid().reshape_as(streams)
            mixed = (streams * gates).mean(dim=-2).to(hyper_input.dtype)
        if injection is None and self.block_inject_weight is not None:
            injection = self.block_inject_weight(normalized)
        return mixed, injection

    def combine(self, hyper_input: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor) -> torch.Tensor:
        """Apply a block result to the same unnormalized residual streams."""
        if self.block_inject_weight is None or injection is None:
            raise ValueError('Qwen4 gated residual combine requires injection logits from mix().')
        leading_shape = hyper_input.shape[:-1]
        if (_use_triton(hyper_input) and hyper_input.size(-1) == self.hc_count * self.hidden_size
                and block_output.shape == (*leading_shape, self.hidden_size)
                and injection.shape == (*leading_shape, self.hc_count)
                and block_output.device == injection.device == hyper_input.device
                and block_output.stride(-1) == injection.stride(-1) == 1):
            from ..kernels.cuda.qwen4_hc import hc_combine

            return hc_combine(hyper_input, block_output, injection, self.hc_count)

        streams = hyper_input.float().unflatten(-1, (self.hc_count, self.hidden_size))
        gates = 2.0 * torch.sigmoid(injection.float() / self.hc_count)
        combined = torch.addcmul(streams, block_output.float().unsqueeze(-2), gates.unsqueeze(-1))
        return combined.flatten(-2).to(hyper_input.dtype)

    def combine_and_normalize(
        self,
        hyper_input: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
        next_hc: 'Qwen4GatedResidual | None',
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Write back and optionally prepare the next HC read."""
        if (type(self) is Qwen4GatedResidual and type(next_hc) is Qwen4GatedResidual
                and 'mix' not in vars(next_hc) and 'combine' not in vars(self)
                and next_hc.tiled_norm is True and type(next_hc.hc_norm) is GroupedGemmaRMSNorm
                and self.block_inject_weight is not None and injection is not None
                and (self.hc_count, self.hidden_size, next_hc.hc_count, next_hc.hidden_size) == (4, 2048, 4, 2048)
                and not torch.is_grad_enabled() and _sm90(hyper_input.device)):
            short = hyper_input.ndim == 3 and hyper_input.size(0) == 1 and 0 < hyper_input.size(1) <= 64
            # The projection can leave padding between its four logits; the
            # SM90 combine_norm kernels accept any unit-inner-stride injection view.
            if short or (injection.stride(-1) == 1 and hyper_input.numel() // 8192 in qwen4_prefill_tokens()):
                from ..kernels.cuda.qwen4_hc import _try_hc_combine_norm_sm90

                norm = next_hc.hc_norm
                fused = _try_hc_combine_norm_sm90(hyper_input, block_output, injection, norm.weight, norm.eps)
                if fused is not None:
                    return fused
        return self.combine(hyper_input, block_output, injection), None

    def combine_moe(self, hyper_input: torch.Tensor, down: torch.Tensor, shared: torch.Tensor,
                    gate: torch.Tensor, injection: torch.Tensor) -> torch.Tensor:
        """Fuse MoE route reduction, shared combine, and HC combine when eligible."""
        if (type(self) is Qwen4GatedResidual and 'combine' not in vars(self)
                and self.block_inject_weight is not None and injection is not None
                and (self.hc_count, self.hidden_size) == (4, 2048)
                and not torch.is_grad_enabled() and _sm90(hyper_input.device)):
            from ..kernels.cuda.qwen4_hc import try_moe_hc_combine_sm90

            fused = try_moe_hc_combine_sm90(hyper_input, down, shared, gate, injection)
            if fused is not None:
                return fused
        from ..kernels.cuda.moe.blocked_fp8 import sum_and_shared_moe_combine

        block_output = sum_and_shared_moe_combine(down, shared, gate).reshape(*hyper_input.shape[:-1], -1)
        return self.combine(hyper_input, block_output, injection)

    def combine_moe_and_normalize(
        self,
        hyper_input: torch.Tensor,
        down: torch.Tensor,
        shared: torch.Tensor,
        gate: torch.Tensor,
        injection: torch.Tensor,
        next_hc: 'Qwen4GatedResidual | None',
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fuse MoE route reduction, shared combine, HC combine, and next HC RMSNorm."""
        if (type(self) is Qwen4GatedResidual and type(next_hc) is Qwen4GatedResidual
                and 'mix' not in vars(next_hc) and 'combine' not in vars(self)
                and next_hc.tiled_norm is True and type(next_hc.hc_norm) is GroupedGemmaRMSNorm
                and self.block_inject_weight is not None and injection is not None
                and (self.hc_count, self.hidden_size, next_hc.hc_count, next_hc.hidden_size) == (4, 2048, 4, 2048)
                and not torch.is_grad_enabled() and _sm90(hyper_input.device)):
            short = hyper_input.ndim == 3 and hyper_input.size(0) == 1 and 0 < hyper_input.size(1) <= 64
            if short or (injection.stride(-1) == 1 and hyper_input.numel() // 8192 in qwen4_prefill_tokens()):
                from ..kernels.cuda.qwen4_hc import try_moe_hc_combine_norm_sm90

                norm = next_hc.hc_norm
                fused = try_moe_hc_combine_norm_sm90(
                    hyper_input, down, shared, gate, injection, norm.weight, norm.eps)
                if fused is not None:
                    return fused
        from ..kernels.cuda.moe.blocked_fp8 import sum_and_shared_moe_combine

        block_output = sum_and_shared_moe_combine(down, shared, gate).reshape(*hyper_input.shape[:-1], -1)
        return self.combine_and_normalize(hyper_input, block_output, injection, next_hc)
