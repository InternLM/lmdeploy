# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA/SM90 backend implementation for Qwen4 gated residuals."""

from functools import cache

import torch
import torch.nn.functional as F

from ..default.gated_residual import DefaultGatedResidualImpl
from ..gated_residual import get_hc_medium_small_m


def _use_triton(residual: torch.Tensor) -> bool:
    return (residual.is_cuda and torch.version.cuda is not None and residual.dtype == torch.bfloat16
            and residual.numel() > 0 and residual.stride(-1) == 1 and not torch.is_grad_enabled())


@cache
def _is_sm90(device: torch.device) -> bool:
    return (device.type == 'cuda' and torch.version.cuda is not None
            and torch.cuda.get_device_capability(device) == (9, 0))


@cache
def _get_hc_down_silu(device: torch.device):
    from lmdeploy.pytorch.kernels.cuda.qwen4_hc import has_sm90_hc_cute

    if has_sm90_hc_cute(device):
        try:
            from lmdeploy.pytorch.kernels.cuda.qwen4_hc_down import hc_down_silu
        except (ImportError, OSError):
            return None
        return hc_down_silu
    return None


def _tensor_version(tensor: torch.Tensor) -> int | None:
    return None if tensor.is_inference() else tensor._version


class CudaGatedResidualImpl(DefaultGatedResidualImpl):
    """CUDA/SM90 accelerated implementation for Qwen4 gated residuals."""

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        hc_lowrank: int,
        eps: float = 1e-6,
        use_combine: bool = True,
        tiled_norm: bool | None = None,
    ):
        super().__init__(
            hidden_size=hidden_size,
            hc_count=hc_count,
            hc_lowrank=hc_lowrank,
            eps=eps,
            use_combine=use_combine,
            tiled_norm=tiled_norm,
        )
        self._packed_down_inject: torch.Tensor | None = None
        self._packed_key: tuple | None = None

    @staticmethod
    def _make_packed_key(down_weight: torch.Tensor, inject_weight: torch.Tensor) -> tuple:
        return (
            down_weight.device,
            down_weight.data_ptr(),
            inject_weight.data_ptr(),
            down_weight.untyped_storage()._cdata,
            inject_weight.untyped_storage()._cdata,
            _tensor_version(down_weight),
            _tensor_version(inject_weight),
        )

    def _can_pack(self, down_weight: torch.Tensor, inject_weight: torch.Tensor | None) -> bool:
        return (self.use_combine
                and self.tiled_norm is not None
                and inject_weight is not None
                and down_weight.is_cuda
                and _is_sm90(down_weight.device)
                and down_weight.dtype == torch.bfloat16
                and inject_weight.dtype == torch.bfloat16
                and inject_weight.device == down_weight.device
                and down_weight.shape == (256, 8192)
                and inject_weight.shape == (4, 8192))

    @torch.no_grad()
    def _refresh_packed(self, down_weight: torch.Tensor, inject_weight: torch.Tensor) -> torch.Tensor:
        """Populate an internal ``[272, 8192]`` buffer without aliasing
        parameter storage."""
        packed = self._packed_down_inject
        if (packed is not None and packed.device == down_weight.device
                and packed.dtype == down_weight.dtype and packed.shape == (272, 8192)):
            packed[:256].copy_(down_weight)
            packed[256:260].copy_(inject_weight)
            packed[260:].zero_()
        else:
            packed = torch.cat((down_weight, inject_weight, down_weight.new_zeros((12, down_weight.shape[1]))))
            self._packed_down_inject = packed
        self._packed_key = self._make_packed_key(down_weight, inject_weight)
        return packed

    @torch.no_grad()
    def update_weights(self, down_weight: torch.Tensor, inject_weight: torch.Tensor | None) -> None:
        """Refresh the internal SM90 packed down+inject buffer after weight
        loading or reload."""
        if not self._can_pack(down_weight, inject_weight):
            self.release_resources()
            return
        self._refresh_packed(down_weight, inject_weight)

    def release_resources(self) -> None:
        """Drop the internal packed buffer (e.g., on sleep or device
        change)."""
        self._packed_down_inject = None
        self._packed_key = None

    def _get_packed(self, down_weight: torch.Tensor, inject_weight: torch.Tensor | None) -> torch.Tensor | None:
        if not self._can_pack(down_weight, inject_weight):
            if self._packed_down_inject is not None and self._packed_down_inject.device != down_weight.device:
                self.release_resources()
            return None
        key = self._make_packed_key(down_weight, inject_weight)
        if self._packed_down_inject is not None and self._packed_key == key:
            return self._packed_down_inject
        if torch.cuda.is_current_stream_capturing():
            return None
        return self._refresh_packed(down_weight, inject_weight)

    def supports_fused_layer_loop(
        self,
        residual: torch.Tensor,
        num_tokens: int,
        is_decoding: bool,
        global_is_decoding: bool,
        is_dummy: bool,
    ) -> tuple[bool, bool]:
        """Return ``(use_fused_hc, short_decode)`` for SM90 BF16 8192-channel
        residual loops."""
        if (residual.is_cuda and residual.dtype == torch.bfloat16 and residual.size(-1) == 8192
                and not torch.is_grad_enabled() and _is_sm90(residual.device)):
            short_decode = 0 < num_tokens <= 64 and global_is_decoding
            prefill_fused = not is_decoding and not is_dummy and num_tokens > 0
            return (short_decode or prefill_fused), short_decode
        return False, False

    def mix(
        self,
        hyper_input: torch.Tensor,
        hc_norm_weight: torch.Tensor,
        down_weight: torch.Tensor,
        up_weight: torch.Tensor,
        inject_weight: torch.Tensor | None = None,
        *,
        normalized: torch.Tensor | None = None,
        medium_small_m: bool = False,
        down_fn=None,
        up_fn=None,
        inject_fn=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return a normalized block input and optional per-stream injection
        logits."""
        if (down_fn is not None or up_fn is not None or inject_fn is not None
                or not (_use_triton(hyper_input) and hyper_input.size(-1) == hc_norm_weight.numel()
                        and hc_norm_weight.device == hyper_input.device and hc_norm_weight.is_contiguous())):
            return super().mix(
                hyper_input,
                hc_norm_weight,
                down_weight,
                up_weight,
                inject_weight,
                normalized=normalized,
                medium_small_m=medium_small_m,
                down_fn=down_fn,
                up_fn=up_fn,
                inject_fn=inject_fn,
            )

        from lmdeploy.pytorch.kernels.cuda.qwen4_hc import (
            grouped_gemma_rmsnorm,
            hc_gate_mix,
            hc_silu,
            try_hc_up_gate_mix_small_m,
        )

        if normalized is None:
            tiled_norm = self.tiled_norm if _is_sm90(hyper_input.device) else None
            normalized = grouped_gemma_rmsnorm(hyper_input, hc_norm_weight, self.eps, self.hc_count, tiled=tiled_norm)

        rows = normalized.numel() // hc_norm_weight.numel()
        long_prefill = rows > 64
        packed = self._get_packed(down_weight, inject_weight)
        injection = None
        down_silu = (
            _get_hc_down_silu(normalized.device)
            if packed is not None and not long_prefill and normalized.is_contiguous()
            and normalized.dtype == torch.bfloat16
            else None
        )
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
                down_logits = F.linear(normalized, down_weight)
            lowrank = hc_silu(down_logits, self.hc_count, normalized.dtype)

        mixed = None
        use_medium = medium_small_m or get_hc_medium_small_m()
        max_small_m_rows = 64 if use_medium else 16
        if rows <= max_small_m_rows:
            mixed = try_hc_up_gate_mix_small_m(lowrank, normalized, up_weight, self.hc_count)
        if mixed is None:
            mixed = hc_gate_mix(normalized, F.linear(lowrank, up_weight), self.hc_count)

        if injection is None and inject_weight is not None:
            injection = F.linear(normalized, inject_weight)
        return mixed, injection

    def combine(
        self,
        hyper_input: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        """Apply a block result to the unnormalized residual streams."""
        if not self.use_combine or injection is None:
            raise ValueError('Qwen4 gated residual combine requires injection logits from mix().')
        leading_shape = hyper_input.shape[:-1]
        if (_use_triton(hyper_input) and hyper_input.size(-1) == self.hc_count * self.hidden_size
                and block_output.shape == (*leading_shape, self.hidden_size)
                and injection.shape == (*leading_shape, self.hc_count)
                and block_output.device == injection.device == hyper_input.device
                and block_output.stride(-1) == injection.stride(-1) == 1):
            from lmdeploy.pytorch.kernels.cuda.qwen4_hc import hc_combine

            return hc_combine(hyper_input, block_output, injection, self.hc_count)
        return super().combine(hyper_input, block_output, injection)

    def combine_and_normalize(
        self,
        hyper_input: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
        next_norm_weight: torch.Tensor | None,
        next_eps: float,
        next_tiled_norm: bool | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Write back and optionally fuse the next HC tiled RMSNorm on SM90."""
        if (self.use_combine and injection is not None
                and next_norm_weight is not None and next_tiled_norm is True
                and (self.hc_count, self.hidden_size) == (4, 2048)
                and next_norm_weight.shape == (8192, )
                and not torch.is_grad_enabled() and _is_sm90(hyper_input.device)):
            short = hyper_input.ndim == 3 and hyper_input.size(0) == 1 and 0 < hyper_input.size(1) <= 64
            # The projection can leave padding between its four logits; the
            # SM90 combine_norm kernels accept any unit-inner-stride injection view.
            if short or injection.stride(-1) == 1:
                from lmdeploy.pytorch.kernels.cuda.qwen4_hc import _try_hc_combine_norm_sm90

                fused = _try_hc_combine_norm_sm90(
                    hyper_input, block_output, injection, next_norm_weight, next_eps)
                if fused is not None:
                    return fused
        return self.combine(hyper_input, block_output, injection), None

    def combine_moe(
        self,
        hyper_input: torch.Tensor,
        down: torch.Tensor,
        shared: torch.Tensor,
        gate: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse MoE route reduction, shared combine, and HC combine on SM90
        when eligible."""
        if (self.use_combine and injection is not None
                and (self.hc_count, self.hidden_size) == (4, 2048)
                and not torch.is_grad_enabled() and _is_sm90(hyper_input.device)):
            from lmdeploy.pytorch.kernels.cuda.qwen4_hc import try_moe_hc_combine_sm90

            fused = try_moe_hc_combine_sm90(hyper_input, down, shared, gate, injection)
            if fused is not None:
                return fused
        if down.is_cuda and torch.version.cuda is not None and shared.is_cuda and gate.is_cuda:
            from lmdeploy.pytorch.kernels.cuda.moe.blocked_fp8 import sum_and_shared_moe_combine

            block_output = sum_and_shared_moe_combine(down, shared, gate).reshape(*hyper_input.shape[:-1], -1)
            return self.combine(hyper_input, block_output, injection)
        return super().combine_moe(hyper_input, down, shared, gate, injection)

    def combine_moe_and_normalize(
        self,
        hyper_input: torch.Tensor,
        down: torch.Tensor,
        shared: torch.Tensor,
        gate: torch.Tensor,
        injection: torch.Tensor,
        next_norm_weight: torch.Tensor | None,
        next_eps: float,
        next_tiled_norm: bool | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fuse MoE route reduction, shared combine, HC combine, and next HC
        RMSNorm on SM90."""
        if (self.use_combine and injection is not None
                and next_norm_weight is not None and next_tiled_norm is True
                and (self.hc_count, self.hidden_size) == (4, 2048)
                and next_norm_weight.shape == (8192, )
                and not torch.is_grad_enabled() and _is_sm90(hyper_input.device)):
            short = hyper_input.ndim == 3 and hyper_input.size(0) == 1 and 0 < hyper_input.size(1) <= 64
            if short or injection.stride(-1) == 1:
                from lmdeploy.pytorch.kernels.cuda.qwen4_hc import try_moe_hc_combine_norm_sm90

                fused = try_moe_hc_combine_norm_sm90(
                    hyper_input, down, shared, gate, injection, next_norm_weight, next_eps)
                if fused is not None:
                    return fused
        if down.is_cuda and torch.version.cuda is not None and shared.is_cuda and gate.is_cuda:
            from lmdeploy.pytorch.kernels.cuda.moe.blocked_fp8 import sum_and_shared_moe_combine

            block_output = sum_and_shared_moe_combine(down, shared, gate).reshape(*hyper_input.shape[:-1], -1)
            return self.combine_and_normalize(
                hyper_input,
                block_output,
                injection,
                next_norm_weight,
                next_eps,
                next_tiled_norm,
            )
        return super().combine_moe_and_normalize(
            hyper_input,
            down,
            shared,
            gate,
            injection,
            next_norm_weight,
            next_eps,
            next_tiled_norm,
        )
