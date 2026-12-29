# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA softmax top-k router and shared-expert MoE combine implementations."""

from collections.abc import Callable
from functools import cache
from typing import Any

import torch
import torch.nn.functional as F

from ...default.moe import DefaultSharedMoECombineImpl, DefaultSoftmaxTopKImpl


@cache
def _is_sm90(device: torch.device) -> bool:
    return (device.type == 'cuda' and torch.version.cuda is not None
            and torch.cuda.get_device_capability(device) == (9, 0))


@cache
def _sm90_router(device: torch.device):
    """Return the Hopper Gluon softmax+top-8 router when Triton >= 3.7.0 is
    available."""
    if not _is_sm90(device):
        return None
    import triton
    from packaging.version import Version

    # Older Gluon releases cannot infer all layouts in the warp reshape.
    if Version(triton.__version__) < Version('3.7.0'):
        return None
    from lmdeploy.pytorch.kernels.cuda.moe.qwen4_router import qwen4_topk_softmax

    return qwen4_topk_softmax


class CudaSoftmaxTopKImpl(DefaultSoftmaxTopKImpl):
    """CUDA softmax top-k routing with SM90 Gluon and single-group Triton fast
    paths."""

    def _can_use_qwen4_cuda(self, x: torch.Tensor) -> bool:
        return (self.deterministic_tie_break and self.renormalize and self.n_groups <= 0
                and self.dim in (-1, x.ndim - 1) and x.is_cuda and x.ndim == 2
                and x.stride(-1) == 1 and (x.shape[-1], self.top_k) == (256, 8))

    def route_scores(self, scores: torch.Tensor):
        """Route pre-softmaxed FP32 scores using Triton single-group top-k when
        eligible."""
        if self._can_use_qwen4_cuda(scores) and scores.dtype == torch.float32:
            from lmdeploy.pytorch.kernels.cuda.moe.route_single_group import fused_single_group_topk_router

            return fused_single_group_topk_router(
                scores,
                None,
                num_experts=256,
                top_k=8,
                routed_scaling_factor=1.0,
            )
        return super().route_scores(scores)

    def forward_logits(self, logits: torch.Tensor):
        """Compute FP32 softmax scores and route logits, using SM90 Gluon for
        BF16 (256, 8)."""
        if self._can_use_qwen4_cuda(logits) and logits.dtype == torch.bfloat16:
            router = _sm90_router(logits.device)
            if router is not None:
                return router(logits)
        scores = torch.softmax(logits, dim=self.dim, dtype=torch.float32)
        weights, ids = self.route_scores(scores)
        return scores, weights, ids

    def forward(self, x: torch.Tensor):
        """Apply softmax and route logits to ``(topk_weights, topk_ids)``."""
        if self._can_use_qwen4_cuda(x):
            if x.dtype == torch.bfloat16:
                router = _sm90_router(x.device)
                if router is not None:
                    _, weights, ids = router(x)
                    return weights, ids
            scores = torch.softmax(x, dim=self.dim, dtype=torch.float32)
            return self.route_scores(scores)
        return super().forward(x)


class CudaSharedMoECombineImpl(DefaultSharedMoECombineImpl):
    """CUDA shared-expert MoE combine with SM90 packed projection cache and
    side-stream overlap."""

    def __init__(self, num_experts: int, top_k: int, hidden_dim: int, shared_ffn_dim: int):
        super().__init__(num_experts, top_k, hidden_dim, shared_ffn_dim)
        self._packed_gate_shared: torch.Tensor | None = None
        self._packed_key: tuple | None = None
        self._side_stream: torch.cuda.Stream | None = None

    def _get_side_stream(self, device: torch.device) -> torch.cuda.Stream:
        if self._side_stream is None or self._side_stream.device != device:
            self._side_stream = torch.cuda.Stream(device=device)
        return self._side_stream

    def warm_streams(self, device: torch.device) -> None:
        """Pre-create the instance-scoped side stream before CUDA graph
        capture."""
        if device.type == 'cuda':
            self._get_side_stream(device)

    def invalidate_packed_cache(self) -> None:
        """Drop the cached packed ``[router, shared_gate_up, shared_gate]``
        weight buffer."""
        self._packed_gate_shared = None
        self._packed_key = None

    def release_graph_resources(self) -> None:
        """Drop the instance-scoped CUDA side stream while preserving packed
        weights."""
        self._side_stream = None

    def release_resources(self) -> None:
        """Release cached packed buffers and the instance-scoped CUDA side
        stream."""
        self.invalidate_packed_cache()
        self.release_graph_resources()

    @staticmethod
    def _make_packed_key(router_w: torch.Tensor, shared_gu_w: torch.Tensor, shared_g_w: torch.Tensor) -> tuple:
        return (
            router_w.device,
            router_w.data_ptr(),
            shared_gu_w.data_ptr(),
            shared_g_w.data_ptr(),
            router_w.untyped_storage()._cdata,
            shared_gu_w.untyped_storage()._cdata,
            shared_g_w.untyped_storage()._cdata,
            None if router_w.is_inference() else router_w._version,
            None if shared_gu_w.is_inference() else shared_gu_w._version,
            None if shared_g_w.is_inference() else shared_g_w._version,
        )

    @torch.no_grad()
    def _refresh_packed_gate_shared(
        self,
        router_w: torch.Tensor,
        shared_gu_w: torch.Tensor,
        shared_g_w: torch.Tensor,
    ) -> torch.Tensor:
        """Populate or copy in-place into the padded ``[1296, 2048]`` packed
        buffer."""
        buf = self._packed_gate_shared
        if (buf is not None and buf.device == router_w.device
                and buf.dtype == router_w.dtype and buf.shape == (1296, 2048)):
            buf[:256].copy_(router_w)
            buf[256:1280].copy_(shared_gu_w)
            buf[1280:1281].copy_(shared_g_w)
            buf[1281:].zero_()
        else:
            buf = torch.cat((router_w, shared_gu_w, shared_g_w, router_w.new_zeros((15, 2048))), dim=0)
            self._packed_gate_shared = buf
        self._packed_key = self._make_packed_key(router_w, shared_gu_w, shared_g_w)
        return buf

    @torch.no_grad()
    def update_weights(
        self,
        router_w: torch.Tensor | None,
        shared_gu_w: torch.Tensor | None,
        shared_g_w: torch.Tensor | None,
        *,
        enable_pack: bool = True,
    ) -> None:
        """Pre-allocate or refresh the SM90 packed gate+shared projection
        buffer after weight load."""
        if (not enable_pack
                or (self.num_experts, self.top_k, self.hidden_dim, self.shared_ffn_dim) != (256, 8, 2048, 512)
                or router_w is None or shared_gu_w is None or shared_g_w is None
                or not (router_w.is_cuda and router_w.device == shared_gu_w.device == shared_g_w.device)
                or not (router_w.dtype == shared_gu_w.dtype == shared_g_w.dtype == torch.bfloat16)
                or router_w.shape != (256, 2048) or shared_gu_w.shape != (1024, 2048)
                or shared_g_w.shape != (1, 2048)
                or not (router_w.is_contiguous() and shared_gu_w.is_contiguous() and shared_g_w.is_contiguous())
                or _sm90_router(router_w.device) is None):
            self.invalidate_packed_cache()
            return
        self._refresh_packed_gate_shared(router_w, shared_gu_w, shared_g_w)

    def _get_packed_gate_shared(
        self,
        router_w: torch.Tensor,
        shared_gu_w: torch.Tensor,
        shared_g_w: torch.Tensor,
    ) -> torch.Tensor | None:
        """Return a non-aliasing padded ``[1296, 2048]`` packed buffer rebuilt
        on device/version change."""
        key = self._make_packed_key(router_w, shared_gu_w, shared_g_w)
        if self._packed_gate_shared is not None and self._packed_key == key:
            return self._packed_gate_shared
        if torch.cuda.is_current_stream_capturing():
            return None
        return self._refresh_packed_gate_shared(router_w, shared_gu_w, shared_g_w)

    def combine(self, routed: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Combine routed and sigmoid-gated shared expert outputs in FP32."""
        if (routed.shape == shared.shape and gate.shape == (routed.shape[0], 1)
                and routed.numel() > 0 and routed.dtype == shared.dtype == gate.dtype == torch.bfloat16
                and routed.device == shared.device == gate.device and _is_sm90(routed.device)
                and routed.is_contiguous() and shared.is_contiguous() and gate.stride(-1) == 1
                and not torch.is_grad_enabled()):
            from lmdeploy.pytorch.kernels.cuda.qwen4_hc import hc_shared_moe_combine

            return hc_shared_moe_combine(routed, shared, gate)
        return super().combine(routed, shared, gate)

    def combine_routes(self, down: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Reduce unreduced BF16 route outputs and combine with gated shared
        output in FP32."""
        if (down.is_cuda and down.ndim == 3
                and down.device == shared.device == gate.device
                and shared.shape == (down.shape[0], down.shape[2])
                and gate.shape == (down.shape[0], 1)
                and down.shape[1] > 0 and down.shape[2] > 0
                and down.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and shared.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and gate.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and down.is_contiguous() and shared.is_contiguous() and gate.stride(-1) == 1
                and not torch.is_grad_enabled()):
            from lmdeploy.pytorch.kernels.cuda.moe.blocked_fp8 import sum_and_shared_moe_combine

            return sum_and_shared_moe_combine(down, shared, gate)
        return super().combine_routes(down, shared, gate)

    def forward_routes(
        self,
        hidden_states: torch.Tensor,
        *,
        router_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        shared_expert_fn: Callable[[torch.Tensor], torch.Tensor],
        shared_gate_fn: Callable[[torch.Tensor], torch.Tensor],
        experts_impl: Any = None,
        gate_up_weight: torch.Tensor | None = None,
        gate_up_scale: torch.Tensor | None = None,
        down_weight: torch.Tensor | None = None,
        down_scale: torch.Tensor | None = None,
        router_weight: torch.Tensor | None = None,
        shared_gate_up_weight: torch.Tensor | None = None,
        shared_down_weight: torch.Tensor | None = None,
        shared_gate_weight: torch.Tensor | None = None,
        shared_down_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Run SM90 UE8M0 FP8 routed experts + shared expert returning ``(down,
        shared, gate)``."""
        if self._packed_gate_shared is not None and self._packed_gate_shared.device != hidden_states.device:
            self.invalidate_packed_cache()
        if (experts_impl is None or gate_up_weight is None or gate_up_scale is None
                or down_weight is None or down_scale is None
                or torch.is_grad_enabled() or not hidden_states.is_cuda
                or hidden_states.ndim != 2 or hidden_states.stride(-1) != 1
                or hidden_states.dtype != torch.bfloat16 or hidden_states.numel() == 0
                or not _is_sm90(hidden_states.device)
                or not hasattr(experts_impl, 'supports_qwen4_fp8')
                or not experts_impl.supports_qwen4_fp8(hidden_states, torch.float32)):
            return None

        rows = hidden_states.size(0)
        can_use_packed = (
            rows <= 64
            and (self.num_experts, self.top_k, self.hidden_dim, self.shared_ffn_dim) == (256, 8, 2048, 512)
            and router_weight is not None and shared_gate_up_weight is not None
            and shared_gate_weight is not None and shared_down_weight is not None
            and router_weight.device == shared_gate_up_weight.device == shared_gate_weight.device
            == shared_down_weight.device == hidden_states.device
            and router_weight.dtype == shared_gate_up_weight.dtype == shared_gate_weight.dtype
            == shared_down_weight.dtype == torch.bfloat16
            and router_weight.shape == (256, 2048)
            and shared_gate_up_weight.shape == (1024, 2048)
            and shared_gate_weight.shape == (1, 2048)
            and shared_down_weight.shape == (2048, 512)
            and router_weight.is_contiguous() and shared_gate_up_weight.is_contiguous()
            and shared_gate_weight.is_contiguous() and shared_down_weight.is_contiguous()
            and _sm90_router(hidden_states.device) is not None
        )
        packed = (
            self._get_packed_gate_shared(router_weight, shared_gate_up_weight, shared_gate_weight)
            if can_use_packed else None
        )
        if packed is not None:
            from lmdeploy.pytorch.kernels.cuda.moe.blocked_fp8 import quant_fp8_and_silu_mul_ue8m0
            from lmdeploy.pytorch.kernels.cuda.moe.qwen4_router import qwen4_topk_softmax_ids32
            from lmdeploy.pytorch.kernels.cuda.qwen4_small_m_gemm import small_m_bf16_linear

            proj = small_m_bf16_linear(hidden_states, packed) if rows <= 16 else None
            if proj is None:
                proj = F.linear(hidden_states, packed)
            router_logits = proj[:, :256]
            shared_gate_up = proj[:, 256:1280]
            gate = proj[:, 1280:1281]
            a1, a1_scale, shared_act = quant_fp8_and_silu_mul_ue8m0(
                hidden_states, shared_gate_up, dtype=gate_up_weight.dtype)
            prequantized_a1 = (a1, a1_scale)
            down_fallback = shared_down_fn if shared_down_fn is not None else (
                lambda act: F.linear(act, shared_down_weight)
            )
            if torch.cuda.is_current_stream_capturing():
                main_stream = torch.cuda.current_stream(hidden_states.device)
                side_stream = self._get_side_stream(hidden_states.device)
                start_ev = torch.cuda.Event()
                start_ev.record(main_stream)
                side_stream.wait_event(start_ev)
                shared_act.record_stream(side_stream)
                with torch.cuda.stream(side_stream):
                    shared = (small_m_bf16_linear(shared_act, shared_down_weight)
                              if shared_down_weight is not None and shared_act.size(0) <= 32 else None)
                    if shared is None:
                        shared = down_fallback(shared_act)
                shared.record_stream(main_stream)
                done_ev = torch.cuda.Event()
                done_ev.record(side_stream)
                topk_weights, topk_ids = qwen4_topk_softmax_ids32(router_logits)
                down = experts_impl.forward_qwen4_routes(
                    hidden_states,
                    topk_weights,
                    topk_ids,
                    gate_up_weight,
                    gate_up_scale,
                    down_weight,
                    down_scale,
                    prequantized_a1=prequantized_a1,
                )
                main_stream.wait_event(done_ev)
            else:
                topk_weights, topk_ids = qwen4_topk_softmax_ids32(router_logits)
                down = experts_impl.forward_qwen4_routes(
                    hidden_states,
                    topk_weights,
                    topk_ids,
                    gate_up_weight,
                    gate_up_scale,
                    down_weight,
                    down_scale,
                    prequantized_a1=prequantized_a1,
                )
                shared = (small_m_bf16_linear(shared_act, shared_down_weight)
                          if shared_down_weight is not None and shared_act.size(0) <= 64 else None)
                if shared is None:
                    shared = down_fallback(shared_act)
            return down, shared, gate

        if torch.cuda.is_current_stream_capturing():
            main_stream = torch.cuda.current_stream(hidden_states.device)
            side_stream = self._get_side_stream(hidden_states.device)
            start_ev = torch.cuda.Event()
            start_ev.record(main_stream)
            side_stream.wait_event(start_ev)
            hidden_states.record_stream(side_stream)
            with torch.cuda.stream(side_stream):
                shared = shared_expert_fn(hidden_states)
                gate = shared_gate_fn(hidden_states)
            shared.record_stream(main_stream)
            gate.record_stream(main_stream)
            done_ev = torch.cuda.Event()
            done_ev.record(side_stream)
            _, topk_weights, topk_ids = router_fn(hidden_states)
            down = experts_impl.forward_qwen4_routes(
                hidden_states,
                topk_weights,
                topk_ids,
                gate_up_weight,
                gate_up_scale,
                down_weight,
                down_scale,
            )
            main_stream.wait_event(done_ev)
        else:
            _, topk_weights, topk_ids = router_fn(hidden_states)
            down = experts_impl.forward_qwen4_routes(
                hidden_states,
                topk_weights,
                topk_ids,
                gate_up_weight,
                gate_up_scale,
                down_weight,
                down_scale,
            )
            shared = shared_expert_fn(hidden_states)
            gate = shared_gate_fn(hidden_states)
        return down, shared, gate

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        router_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        experts_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        shared_expert_fn: Callable[[torch.Tensor], torch.Tensor],
        shared_gate_fn: Callable[[torch.Tensor], torch.Tensor],
        experts_impl: Any = None,
        gate_up_weight: torch.Tensor | None = None,
        gate_up_scale: torch.Tensor | None = None,
        down_weight: torch.Tensor | None = None,
        down_scale: torch.Tensor | None = None,
        router_weight: torch.Tensor | None = None,
        shared_gate_up_weight: torch.Tensor | None = None,
        shared_down_weight: torch.Tensor | None = None,
        shared_gate_weight: torch.Tensor | None = None,
        shared_down_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run routed + shared experts with CUDA side-stream overlap during
        graph capture."""
        routes = self.forward_routes(
            hidden_states,
            router_fn=router_fn,
            shared_expert_fn=shared_expert_fn,
            shared_gate_fn=shared_gate_fn,
            experts_impl=experts_impl,
            gate_up_weight=gate_up_weight,
            gate_up_scale=gate_up_scale,
            down_weight=down_weight,
            down_scale=down_scale,
            router_weight=router_weight,
            shared_gate_up_weight=shared_gate_up_weight,
            shared_down_weight=shared_down_weight,
            shared_gate_weight=shared_gate_weight,
            shared_down_fn=shared_down_fn,
        )
        if routes is not None:
            down, shared, gate = routes
            return self.combine_routes(down, shared, gate)

        if hidden_states.is_cuda and torch.cuda.is_current_stream_capturing():
            main_stream = torch.cuda.current_stream(hidden_states.device)
            side_stream = self._get_side_stream(hidden_states.device)
            start_ev = torch.cuda.Event()
            start_ev.record(main_stream)
            side_stream.wait_event(start_ev)
            hidden_states.record_stream(side_stream)
            with torch.cuda.stream(side_stream):
                shared = shared_expert_fn(hidden_states)
                gate = shared_gate_fn(hidden_states)
            shared.record_stream(main_stream)
            gate.record_stream(main_stream)
            done_ev = torch.cuda.Event()
            done_ev.record(side_stream)
            _, topk_weights, topk_ids = router_fn(hidden_states)
            routed = experts_fn(hidden_states, topk_weights, topk_ids)
            main_stream.wait_event(done_ev)
        else:
            _, topk_weights, topk_ids = router_fn(hidden_states)
            routed = experts_fn(hidden_states, topk_weights, topk_ids)
            shared = shared_expert_fn(hidden_states)
            gate = shared_gate_fn(hidden_states)
        return self.combine(routed, shared, gate)
