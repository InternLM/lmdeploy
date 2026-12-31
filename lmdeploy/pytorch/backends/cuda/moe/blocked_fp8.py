# Copyright (c) OpenMMLab. All rights reserved.

from collections.abc import Callable
from functools import partial
from inspect import signature

import torch
import torch.distributed as dist

from lmdeploy.pytorch.backends.cuda.token_dispatcher import (
    DeepEPBuffer,
    DeepEPTokenDispatcherLowLatency,
    DeepEPTokenDispatcherNormal,
    DisposibleTensor,
    use_deepep,
)
from lmdeploy.pytorch.backends.deepep_state import get_deepep_state
from lmdeploy.pytorch.backends.moe import FusedMoEBlockedF8BuildSpec, FusedMoEBlockedF8Impl
from lmdeploy.pytorch.distributed import get_dist_manager
from lmdeploy.pytorch.kernels.cuda.activation import silu_and_mul_masked_post_quant_fwd
from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import per_token_group_quant_fp8, quant_fp8
from lmdeploy.pytorch.kernels.cuda.moe.blocked_fp8 import fused_moe_blocked_fp8, fused_moe_blocked_fp8_ue8m0
from lmdeploy.pytorch.kernels.cuda.moe.ep_fp8 import fused_moe_v3_fp8
from lmdeploy.pytorch.kernels.cuda.moe.fused_moe import _renormalize
from lmdeploy.pytorch.model_inputs import get_step_ctx_manager
from lmdeploy.utils import get_logger

from ..step_metadata import register_piecewise_graph_impl
from .ep_utils import gather_outputs_by_attn_tp, split_inputs_by_attn_tp

logger = get_logger('lmdeploy')


def _is_static_moe_activation(value: object) -> bool:
    """Only the model's fixed, scalar-bound SwiGLU is safe for direct
    replay."""
    if type(value) is not partial:
        return False
    from lmdeploy.pytorch.models.glm5_next import _GLM53_COMPACT_FP8_MOE_ACT
    return value is _GLM53_COMPACT_FP8_MOE_ACT


class FusedMoENormal:

    def __init__(
        self,
        ep_size: int,
        ep_group: dist.ProcessGroup,
        num_experts: int,
        hidden_dim: int,
        layer_index: int = 0,
        block_size: int = 128,
        top_k: int = 8,
        out_dtype: torch.dtype = torch.bfloat16,
        fp8_dtype: torch.dtype | None = None,
        scale_fmt: str | None = None,
        num_max_dispatch_tokens_per_rank: int = 128,
        chunk_size: int | None = 32 * 1024,
        expert_alignment: int = 128,
        fp32_acc: bool = False,
        output_scale: float = 1.0,
    ):
        self.layer_index = layer_index
        self.top_k = top_k
        self.num_experts = num_experts
        self.block_size = block_size
        self.num_local_experts = num_experts // ep_size
        self.out_dtype = out_dtype
        self.output_scale = output_scale
        self.fp8_dtype = fp8_dtype
        self.scale_fmt = scale_fmt
        self.fp32_acc = fp32_acc
        self.gate_up_projection: Callable | None = None
        self.token_dispatcher = DeepEPTokenDispatcherNormal(
            group=ep_group,
            num_experts=num_experts,
            num_local_experts=self.num_local_experts,
            hidden_size=hidden_dim,
            params_dtype=out_dtype,
            num_max_dispatch_tokens_per_rank=num_max_dispatch_tokens_per_rank,
            expert_alignment=expert_alignment,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
        up_weights: torch.Tensor,
        up_scale: torch.Tensor,
        down_weights: torch.Tensor,
        down_scale: torch.Tensor,
        expert_list: list[int] = None,
        act_func: Callable = None,
    ):
        hs_quant, hs_scale = per_token_group_quant_fp8(hidden_states,
                                                       self.block_size,
                                                       dtype=up_weights.dtype,
                                                       scale_fmt=self.scale_fmt)
        x, recv_topk_ids, recv_topk_weights, recv_tokens_per_expert = self.token_dispatcher.dispatch(
            (hs_quant, hs_scale),
            topk_ids,
            topk_weights,
            expert_list,
        )
        out_states = fused_moe_v3_fp8(x, recv_topk_ids, recv_topk_weights, (up_weights, up_scale),
                                      (down_weights, down_scale), recv_tokens_per_expert,
                                      act_func=act_func, scale_fmt=self.scale_fmt,
                                      fp32_acc=self.fp32_acc, output_scale=self.output_scale,
                                      gate_up_projection=self.gate_up_projection)
        return self.token_dispatcher.combine(out_states)

    def capture(self):
        return self.token_dispatcher.buffer_normal.capture()

    def wait(self, event):
        self.token_dispatcher.release()
        event.current_stream_wait()

    def dispatch_async(self,
                       x: tuple[torch.Tensor, torch.Tensor] | torch.Tensor,
                       topk_idx: torch.Tensor,
                       topk_weights: torch.Tensor,
                       num_experts: int | None = None,
                       previous_event=None,
                       async_finish=True):
        if isinstance(x, torch.Tensor):
            x = self.per_token_group_quant_fp8(x)
        return self.token_dispatcher.dispatch_normal_async(x, topk_idx, topk_weights, num_experts, previous_event,
                                                           async_finish)

    def combine_async(self, x: torch.Tensor, handle: tuple, previous_event=None, async_finish=True):
        return self.token_dispatcher.combine_normal_async(x, handle, previous_event, async_finish)

    def release(self):
        return self.token_dispatcher.release()

    def fusedmoe_forward(self, state, up_weight, up_scale, down_weight, down_scale, act_func=None):
        return fused_moe_v3_fp8(state['recv_hidden_states'], state['recv_topk_idx'], state['recv_topk_weights'],
                                (up_weight, up_scale), (down_weight, down_scale), state['recv_tokens_per_expert'],
                                act_func=act_func, scale_fmt=self.scale_fmt,
                                fp32_acc=self.fp32_acc, output_scale=self.output_scale,
                                gate_up_projection=self.gate_up_projection)

    def per_token_group_quant_fp8(self,
                                  x: torch.Tensor,
                                  dtype: torch.dtype | None = None,
                                  scale_fmt: str | None = None):
        dtype = dtype if dtype is not None else self.fp8_dtype
        scale_fmt = scale_fmt if scale_fmt is not None else self.scale_fmt
        return per_token_group_quant_fp8(x, self.block_size, dtype=dtype, scale_fmt=scale_fmt)


class FusedMoELowLatency:

    def __init__(
        self,
        ep_size: int,
        ep_group: dist.ProcessGroup,
        num_experts: int,
        hidden_dim: int,
        layer_index: int,
        block_size: int = 128,
        out_dtype: torch.dtype = torch.bfloat16,
        num_max_dispatch_tokens_per_rank: int = 128,
        scale_fmt: str | None = None,
        output_scale: float = 1.0,
    ):
        self.num_experts = num_experts
        self.layer_index = layer_index
        self.block_size = block_size
        self.out_dtype = out_dtype
        self.scale_fmt = scale_fmt
        self.output_scale = output_scale
        from lmdeploy.pytorch.backends.cuda.blockedf8_modules import _has_gluon
        from lmdeploy.pytorch.envs import blocked_fp8_gemm_backend

        self._small_m_gluon = (blocked_fp8_gemm_backend == 'auto' and ep_size == 8
                               and num_experts == 288 and hidden_dim == 4096
                               and block_size == 128 and out_dtype == torch.bfloat16
                               and scale_fmt is None and _has_gluon())
        self.token_dispatcher = DeepEPTokenDispatcherLowLatency(
            group=ep_group,
            num_experts=num_experts,
            num_local_experts=num_experts // ep_size,
            hidden_size=hidden_dim,
            params_dtype=out_dtype,
            num_max_dispatch_tokens_per_rank=num_max_dispatch_tokens_per_rank,
        )

    def _deepgemm_grouped_fp8_nt_masked(self, input_tuple, w_tuple, out: torch.Tensor, masked_m: torch.Tensor,
                                        expected_m: int):
        aq, asc = input_tuple
        bq, bsc = w_tuple
        if (self._small_m_gluon and 0 <= expected_m <= 4
                and get_step_ctx_manager().current_context().global_is_decoding()
                and aq.ndim == bq.ndim == asc.ndim == bsc.ndim == 3
                and aq.shape[0] == bq.shape[0] == 36
                and aq.shape[1] % 8 == 0 and aq.shape[1] > 0
                and aq.shape[2] in (2048, 4096) and bq.shape[1:] == (4096, aq.shape[2])
                and aq.dtype == bq.dtype == torch.float8_e4m3fn
                and asc.dtype == bsc.dtype == torch.float32 and out.dtype == torch.bfloat16
                and aq.is_contiguous() and bq.is_contiguous() and out.is_contiguous()
                and asc.stride(1) > 0 and asc.stride(2) > 0
                and bsc.is_contiguous() and masked_m.dtype == torch.int32 and masked_m.is_contiguous()):
            from lmdeploy.pytorch.kernels.cuda.blocked_fp8_gemm_gluon import grouped_fp8_gemm_nt_masked

            return grouped_fp8_gemm_nt_masked(input_tuple, w_tuple, out, masked_m)
        from lmdeploy.pytorch.third_party.deep_gemm import m_grouped_fp8_gemm_nt_masked
        return m_grouped_fp8_gemm_nt_masked(input_tuple, w_tuple, out, masked_m, expected_m)

    def experts(
        self,
        hidden_states_fp8,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        gate_down_weight: torch.Tensor,
        gate_down_scale: torch.Tensor,
        masked_m: torch.Tensor,
        expected_m: int,
        act_func: Callable = None,
    ):
        gate_up_weight_fp8 = (gate_up_weight, gate_up_scale)
        gate_down_weight_fp8 = (gate_down_weight, gate_down_scale)
        num_groups, m, _ = hidden_states_fp8[0].shape
        n = gate_up_weight.size(1)
        expected_m = min(expected_m, m)
        gateup_output = torch.empty((num_groups, m, n), device=hidden_states_fp8[0].device, dtype=self.out_dtype)
        self._deepgemm_grouped_fp8_nt_masked([DisposibleTensor.maybe_unwrap(x) for x in hidden_states_fp8],
                                            gate_up_weight_fp8, gateup_output, masked_m, expected_m)
        DisposibleTensor.maybe_dispose(hidden_states_fp8[0])
        DisposibleTensor.maybe_dispose(hidden_states_fp8[1])
        down_input = torch.empty((gateup_output.shape[0], gateup_output.shape[1], gateup_output.shape[2] // 2),
                                 device=gateup_output.device,
                                 dtype=gate_down_weight.dtype)
        down_input_scale = torch.empty(
            (gateup_output.shape[0], gateup_output.shape[1], gateup_output.shape[2] // 2 // self.block_size),
            device=gateup_output.device,
            dtype=torch.float32)
        # Custom activations can explicitly supply a masked FP8 fusion while
        # retaining the existing callable fallback for other implementations.
        masked_post_quant = (silu_and_mul_masked_post_quant_fwd if act_func is None
                             else getattr(act_func, 'masked_post_quant', None))
        if masked_post_quant is not None:
            masked_post_quant(gateup_output, down_input, down_input_scale, self.block_size, masked_m,
                              scale_fmt=self.scale_fmt)
        else:
            # Only masked_m valid rows are consumed by the following GEMM.
            # Reuse the model's activation and the shared quantizer unchanged.
            from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import _quant_fp8_launcher
            activated = act_func(gateup_output.flatten(0, 1))
            _quant_fp8_launcher(activated, self.block_size, down_input.flatten(0, 1),
                                down_input_scale.flatten(0, 1), scale_fmt=self.scale_fmt)
        del gateup_output
        down_output = torch.empty((num_groups, m, gate_down_weight.size(1)),
                                  device=down_input.device,
                                  dtype=self.out_dtype)
        self._deepgemm_grouped_fp8_nt_masked((down_input, down_input_scale), gate_down_weight_fp8, down_output,
                                            masked_m, expected_m)
        return down_output

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
        up_weights: torch.Tensor,
        up_scale: torch.Tensor,
        down_weights: torch.Tensor,
        down_scale: torch.Tensor,
        expert_list: list[int] = None,
        act_func: Callable = None,
    ):
        recv_hidden_states, topk_idx, topk_weights, masked_m, expected_m = self.token_dispatcher.dispatch(
            hidden_states, topk_ids, topk_weights, self.num_experts)
        out_states = self.experts(recv_hidden_states, up_weights, up_scale, down_weights, down_scale, masked_m,
                                  expected_m, act_func=act_func)
        # DeepEP LL accumulates weighted BF16 expert outputs in FP32, then
        # stores BF16. Scale FP32 weights here (not in routing) so scaling
        # precedes that sole store. Only FP32 reassociation differs from TP.
        if self.output_scale != 1.0:
            topk_weights = topk_weights.float() * self.output_scale
        return self.token_dispatcher.combine(out_states, topk_idx, topk_weights)

    def wait(self, event):
        event.current_stream_wait()

    def dispatch_async(self,
                       hidden_states: torch.Tensor,
                       topk_idx: torch.Tensor,
                       num_experts: int | None = None,
                       use_fp8: bool = True,
                       async_finish: bool = True):
        return self.token_dispatcher.dispatch_async(hidden_states, topk_idx, num_experts, use_fp8, async_finish)

    def combine_async(self,
                      hidden_states: torch.Tensor,
                      topk_idx: torch.Tensor,
                      topk_weights: torch.Tensor,
                      handle: tuple,
                      async_finish: bool):
        if self.output_scale != 1.0:
            topk_weights = topk_weights.float() * self.output_scale
        return self.token_dispatcher.combine_async(hidden_states, topk_idx, topk_weights, handle, async_finish)

    def fusedmoe_forward(self, state, up_weight, up_scale, down_weight, down_scale, act_func=None):
        recv_hidden_states = state['recv_hidden_states']
        masked_m = state['recv_expert_count']
        hidden_shape = state['raw_hidden_shape']
        topk_idx = state['topk_idx']
        expected_m = (hidden_shape[0] * self.token_dispatcher.buffer_low_latency.group_size * topk_idx.shape[1] +
                      self.token_dispatcher.num_experts) // self.token_dispatcher.num_experts
        return self.experts(recv_hidden_states, up_weight, up_scale, down_weight, down_scale, masked_m, expected_m,
                            act_func=act_func)


def _build_deepep_moe(
    low_latency_mode: bool,
    ep_size: int,
    ep_group: dist.ProcessGroup,
    num_experts: int,
    hidden_dim: int,
    block_size: int,
    top_k: int,
    out_dtype: torch.dtype,
    fp8_dtype: torch.dtype | None = None,
    scale_fmt: str | None = None,
    layer_idx: int = 0,
    num_max_dispatch_tokens_per_rank: int = 128,
    chunk_size: int | None = 32 * 1024,
    expert_alignment: int = 128,
    fp32_acc: bool = False,
    output_scale: float = 1.0,
):
    if low_latency_mode:
        return FusedMoELowLatency(ep_size=ep_size,
                                  ep_group=ep_group,
                                  num_experts=num_experts,
                                  hidden_dim=hidden_dim,
                                  layer_index=layer_idx,
                                  block_size=block_size,
                                  out_dtype=out_dtype,
                                  scale_fmt=scale_fmt,
                                  num_max_dispatch_tokens_per_rank=num_max_dispatch_tokens_per_rank,
                                  output_scale=output_scale)
    return FusedMoENormal(ep_size=ep_size,
                          ep_group=ep_group,
                          num_experts=num_experts,
                          hidden_dim=hidden_dim,
                          layer_index=layer_idx,
                          block_size=block_size,
                          top_k=top_k,
                          out_dtype=out_dtype,
                          fp8_dtype=fp8_dtype,
                          scale_fmt=scale_fmt,
                          num_max_dispatch_tokens_per_rank=num_max_dispatch_tokens_per_rank,
                          chunk_size=chunk_size,
                          expert_alignment=expert_alignment,
                          fp32_acc=fp32_acc,
                          output_scale=output_scale)


class TritonFusedMoEBlockedF8Impl(FusedMoEBlockedF8Impl):
    """Triton fused moe blocked f8 implementation."""

    def __init__(self,
                 top_k: int,
                 num_experts: int,
                 renormalize: bool = False,
                 block_size: int = 128,
                 out_dtype: torch.dtype = torch.float16,
                 output_scale: float = 1.0,
                 fp32_acc: bool = False,
                 act_scale_fmt: str | None = None,
                 layer_idx: int = 0):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.renormalize = renormalize
        self.block_size = block_size
        self.out_dtype = out_dtype
        self.output_scale = output_scale
        self.fp32_acc = fp32_acc
        self.act_scale_fmt = act_scale_fmt
        self.layer_idx = layer_idx
        self.use_qwen4_fp8 = False

    def update_weights(self, gate_up_weights: torch.Tensor, down_weights: torch.Tensor,
                       gate_up_scale: torch.Tensor, down_scale: torch.Tensor):
        """Select the Hopper UE8M0 FP8 schedule when the loaded layout
        matches."""
        self.use_qwen4_fp8 = False
        if (type(self) is TritonFusedMoEBlockedF8Impl
                and self.act_scale_fmt == 'ue8m0'
                and gate_up_weights.is_cuda and torch.version.cuda is not None
                and torch.cuda.get_device_capability(gate_up_weights.device) == (9, 0)
                and self.block_size == 128 and self.scale_fmt is None
                and self.top_k == 8 and self.num_experts == 256
                and not self.renormalize and not self.fp32_acc and self.output_scale == 1.0
                and gate_up_weights.dtype == down_weights.dtype == torch.float8_e4m3fn
                and gate_up_scale.dtype == down_scale.dtype == torch.float32
                and gate_up_weights.shape == (256, 1024, 2048)
                and down_weights.shape == (256, 2048, 512)
                and gate_up_scale.shape == (256, 8, 16)
                and down_scale.shape == (256, 16, 4)):
            import triton
            from packaging.version import Version

            if Version(triton.__version__) >= Version('3.7.0'):
                self.use_qwen4_fp8 = True
                if self.layer_idx == 0:
                    logger.info('Using Qwen4 SM90 UE8M0 FP8 experts.')
        return gate_up_weights, down_weights, gate_up_scale, down_scale

    def ep_expert_list(self, world_size: int, rank: int):
        """Experts list of current rank."""
        num_experts = self.num_experts
        expert_per_rank = (num_experts + world_size - 1) // world_size
        first_expert = rank * expert_per_rank
        last_expert = min(first_expert + expert_per_rank, num_experts)
        return list(range(first_expert, last_expert))

    def supports_qwen4_fp8(self, hidden_states: torch.Tensor, topk_weights: torch.Tensor | torch.dtype | None,
                           expert_list: list[int] | None = None,
                           gate_up_bias: torch.Tensor = None,
                           down_bias: torch.Tensor = None,
                           act_func: Callable = None) -> bool:
        if not self.use_qwen4_fp8 or not hidden_states.is_cuda:
            return False
        topk_dtype = topk_weights.dtype if isinstance(topk_weights, torch.Tensor) else topk_weights
        return (hidden_states.dtype == torch.bfloat16 and hidden_states.stride(-1) == 1
                and topk_dtype == torch.float32 and expert_list is None
                and gate_up_bias is None and down_bias is None and act_func is None)

    def forward_qwen4_routes(self,
                             hidden_states: torch.Tensor,
                             topk_weights: torch.Tensor,
                             topk_ids: torch.Tensor | None,
                             gate_up_weights: torch.Tensor,
                             gate_up_scale: torch.Tensor,
                             down_weights: torch.Tensor,
                             down_scale: torch.Tensor,
                             *,
                             prequantized_a1: tuple[torch.Tensor, torch.Tensor] | None = None,
                             precomputed_routing: tuple[torch.Tensor, ...] | None = None) -> torch.Tensor:
        return fused_moe_blocked_fp8_ue8m0(hidden_states, gate_up_weights, gate_up_scale, down_weights,
                                           down_scale, topk_weights, topk_ids, return_routes=True,
                                           prequantized_a1=prequantized_a1,
                                           precomputed_routing=precomputed_routing)

    def forward(self,
                hidden_states: torch.Tensor,
                topk_weights: torch.Tensor,
                topk_ids: torch.LongTensor,
                gate_up_weights: torch.Tensor,
                gate_up_scale: torch.Tensor,
                down_weights: torch.Tensor,
                down_scale: torch.Tensor,
                gate_up_bias: torch.Tensor = None,
                down_bias: torch.Tensor = None,
                expert_list: list[int] = None,
                act_func: Callable = None):
        """forward."""
        input_size = hidden_states.shape
        hidden_states = hidden_states.flatten(0, -2)
        if self.supports_qwen4_fp8(hidden_states, topk_weights, expert_list, gate_up_bias, down_bias, act_func):
            output = fused_moe_blocked_fp8_ue8m0(hidden_states, gate_up_weights, gate_up_scale, down_weights,
                                                 down_scale, topk_weights, topk_ids)
            return output.unflatten(0, input_size[:-1])
        input_scale_fmt = self.act_scale_fmt if self.act_scale_fmt is not None else self.scale_fmt
        ue8m0_min_scale = 1e-10 if self.act_scale_fmt == 'ue8m0' else None
        input_quant, input_scale = quant_fp8(hidden_states,
                                             self.block_size,
                                             dtype=gate_up_weights.dtype,
                                             scale_fmt=input_scale_fmt,
                                             ue8m0_min_scale=ue8m0_min_scale)
        expert_offset = 0
        num_experts = None
        if expert_list is not None and len(expert_list) != self.num_experts:
            expert_offset = expert_list[0]
            num_experts = self.num_experts
        output = fused_moe_blocked_fp8(input_quant,
                                       input_scale,
                                       gate_up_weights,
                                       gate_up_scale,
                                       down_weights,
                                       down_scale,
                                       topk_weights=topk_weights,
                                       topk_ids=topk_ids,
                                       topk=self.top_k,
                                       w1_bias=gate_up_bias,
                                       w2_bias=down_bias,
                                       out_dtype=hidden_states.dtype,
                                       expert_offset=expert_offset,
                                       num_experts=num_experts,
                                       renormalize=self.renormalize,
                                       act_func=act_func,
                                       output_scale=self.output_scale,
                                       fp32_acc=self.fp32_acc,
                                       act_scale_fmt=self.act_scale_fmt,
                                       ue8m0_min_scale=ue8m0_min_scale)
        output = output.unflatten(0, input_size[:-1])
        return output


class FusedDeepEpMoEBlockedF8Impl(TritonFusedMoEBlockedF8Impl):

    output_scale = 1.0

    def __init__(self,
                 ep_size: int,
                 ep_group: dist.ProcessGroup,
                 top_k: int,
                 num_experts: int,
                 hidden_dim: int,
                 renormalize: bool = False,
                 block_size: int = 128,
                 out_dtype: torch.dtype = torch.bfloat16,
                 fp8_dtype: torch.dtype = torch.float8_e4m3fn,
                 num_max_dispatch_tokens_per_rank: int = 128,
                 layer_idx: int = 0,
                 output_scale: float = 1.0,
                 fp32_acc: bool = False):
        super().__init__(top_k, num_experts, renormalize, block_size, out_dtype, output_scale, fp32_acc)
        self.num_experts = num_experts
        self.ep_size = ep_size
        self.ep_group = ep_group
        self.hidden_dim = hidden_dim
        self.block_size = block_size
        self.out_dtype = out_dtype
        self.fp8_dtype = fp8_dtype
        self.num_max_dispatch_tokens_per_rank = num_max_dispatch_tokens_per_rank
        self.layer_idx = layer_idx
        self.prefill_gate_up_projection: Callable | None = None
        try:
            import deep_gemm  # noqa: F401
            self.use_deep_gemm = True
        except ImportError:
            logger.exception('DeepGEMM is required for DeepEP MoE implementation.')
            raise

        if not use_deepep:
            raise ImportError('DeepEP is required for DeepEP MoE implementation. Please install '
                              'https://github.com/deepseek-ai/DeepEP.')
        get_deepep_state().enable()
        if hasattr(DeepEPBuffer, 'set_explicitly_destroy'):
            DeepEPBuffer.set_explicitly_destroy()

        # pre-allocate buffer
        self.fusedmoe_build(True)

        self._piecewise_forward: Callable[..., torch.Tensor] | None = None
        register_piecewise_graph_impl(self)

    def ep_expert_list(self, world_size: int, rank: int):
        """Experts list of current rank."""
        if get_dist_manager().current_context().dist_config.enable_eplb:
            from lmdeploy.pytorch.nn.eplb import get_eplb_phy2log_metadata_by_layer
            phy2log = get_eplb_phy2log_metadata_by_layer(self.layer_idx)
            expert_per_rank = (self.num_experts + world_size - 1) // world_size
            first_expert = rank * expert_per_rank
            last_expert = min(first_expert + expert_per_rank, self.num_experts)
            sliced_phy2log = phy2log[first_expert:last_expert].tolist()
            return sliced_phy2log
        else:
            return super().ep_expert_list(world_size=world_size, rank=rank)

    def _forward_moe(self,
                     hidden_states: torch.Tensor,
                     topk_weights: torch.Tensor,
                     topk_ids: torch.LongTensor,
                     gate_up_weights: torch.Tensor,
                     gate_up_scale: torch.Tensor,
                     down_weights: torch.Tensor,
                     down_scale: torch.Tensor,
                     gate_up_bias: torch.Tensor = None,
                     down_bias: torch.Tensor = None,
                     expert_list: list[int] = None,
                     act_func: Callable = None,
                     **kwargs):
        """forward."""
        step_ctx = get_step_ctx_manager().current_context()
        low_latency_mode = step_ctx.global_is_decoding() and self.use_deep_gemm
        hidden_states, topk_weights, topk_ids, split_size = split_inputs_by_attn_tp(
            hidden_states, topk_weights, topk_ids, mask_padding=low_latency_mode)

        topk_weights = self.do_renormalize(topk_weights)
        moe = self.fusedmoe_build(low_latency_mode)
        out_states = moe.forward(hidden_states, topk_weights, topk_ids, gate_up_weights, gate_up_scale, down_weights,
                                 down_scale, expert_list, act_func=act_func)

        bridge = kwargs.get('piecewise_out')
        if bridge is not None:
            return gather_outputs_by_attn_tp(out_states, split_size, out=bridge)
        return gather_outputs_by_attn_tp(out_states, split_size)

    def forward(self,
                hidden_states: torch.Tensor,
                topk_weights: torch.Tensor,
                topk_ids: torch.LongTensor,
                gate_up_weights: torch.Tensor,
                gate_up_scale: torch.Tensor,
                down_weights: torch.Tensor,
                down_scale: torch.Tensor,
                gate_up_bias: torch.Tensor = None,
                down_bias: torch.Tensor = None,
                expert_list: list[int] = None,
                act_func: Callable = None,
                **kwargs):
        """forward."""
        if self._piecewise_forward is not None:
            return self._piecewise_forward(hidden_states, topk_weights, topk_ids, gate_up_weights, gate_up_scale,
                                           down_weights, down_scale, gate_up_bias, down_bias, expert_list, act_func,
                                           **kwargs)
        return self._forward_moe(hidden_states, topk_weights, topk_ids, gate_up_weights, gate_up_scale, down_weights,
                                 down_scale, gate_up_bias, down_bias, expert_list, act_func, **kwargs)

    def supports_piecewise_cuda_graph(self) -> bool:
        """Return whether this DeepEP FP8 MoE implementation supports PCG."""
        return True

    def enable_piecewise_cuda_graph(self) -> None:
        """Install the DeepEP MoE eager boundary owned by this CUDA op."""
        if self._piecewise_forward is not None:
            return

        from lmdeploy.pytorch.backends.cuda.graph_runner.piecewise import (
            ViewTolerantPaddedAdapter,
            eager_boundary,
            get_piecewise_graph_execution,
        )

        @eager_boundary(
            adapter_factory=ViewTolerantPaddedAdapter,
            reuse_bridge_after_next_step=True,
            replay_out_kwarg='piecewise_out',
            is_static_callback=_is_static_moe_activation,
        )
        def run_eager_moe(
            hidden_states: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.LongTensor,
            gate_up_weights: torch.Tensor,
            gate_up_scale: torch.Tensor,
            down_weights: torch.Tensor,
            down_scale: torch.Tensor,
            gate_up_bias: torch.Tensor = None,
            down_bias: torch.Tensor = None,
            expert_list: list[int] = None,
            act_func: Callable = None,
            **kwargs,
        ):
            execution = get_piecewise_graph_execution()
            assert execution is not None
            raw_tokens = execution.raw_tokens
            if not (hidden_states.size(0) == topk_weights.size(0) == topk_ids.size(0) == raw_tokens):
                hidden_states = hidden_states[:raw_tokens]
                topk_weights = topk_weights[:raw_tokens]
                topk_ids = topk_ids[:raw_tokens]
            return self._forward_moe(hidden_states, topk_weights, topk_ids, gate_up_weights, gate_up_scale,
                                     down_weights, down_scale, gate_up_bias, down_bias, expert_list, act_func, **kwargs)

        def piecewise_forward(
            hidden_states: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.LongTensor,
            gate_up_weights: torch.Tensor,
            gate_up_scale: torch.Tensor,
            down_weights: torch.Tensor,
            down_scale: torch.Tensor,
            gate_up_bias: torch.Tensor = None,
            down_bias: torch.Tensor = None,
            expert_list: list[int] = None,
            act_func: Callable = None,
            **kwargs,
        ):
            if get_piecewise_graph_execution() is None:
                return self._forward_moe(hidden_states, topk_weights, topk_ids, gate_up_weights, gate_up_scale,
                                         down_weights, down_scale, gate_up_bias, down_bias, expert_list, act_func,
                                         **kwargs)
            return run_eager_moe(hidden_states, topk_weights, topk_ids, gate_up_weights, gate_up_scale, down_weights,
                                 down_scale, gate_up_bias, down_bias, expert_list, act_func, **kwargs)

        self._piecewise_forward = piecewise_forward

    def do_renormalize(self, topk_weights):
        return _renormalize(topk_weights, self.renormalize)

    def fusedmoe_build(self, low_latency_mode: bool = False):
        deepep_moe = _build_deepep_moe(low_latency_mode,
                                       self.ep_size,
                                       self.ep_group,
                                       self.num_experts,
                                       self.hidden_dim,
                                       self.block_size,
                                       self.top_k,
                                       self.out_dtype,
                                       fp8_dtype=self.fp8_dtype,
                                       scale_fmt=self.scale_fmt,
                                       layer_idx=self.layer_idx,
                                       num_max_dispatch_tokens_per_rank=self.num_max_dispatch_tokens_per_rank,
                                       chunk_size=16 * 1024,
                                       output_scale=self.output_scale,
                                       **({'fp32_acc': self.fp32_acc} if hasattr(self, 'fp32_acc') else {}))
        if not low_latency_mode:
            deepep_moe.gate_up_projection = self.prefill_gate_up_projection
        return deepep_moe


def _build_fused_moe_blocked_f8(spec: FusedMoEBlockedF8BuildSpec) -> FusedMoEBlockedF8Impl:
    """Build a CUDA blocked-FP8 fused MoE implementation."""
    if spec.ep_size > 1:
        if spec.act_func is not None:
            # Normal EP uses compact [tokens, 2H] inputs; LL uses padded
            # [experts, tokens, 2H] inputs plus per-expert valid row counts.
            # Validate both calling conventions before allocating EP resources,
            # not by swallowing a callback's TypeError during a forward.
            try:
                callback_signature = signature(spec.act_func)
                callback_signature.bind(None)
                callback_signature.bind(None, masked_m=None)
            except (TypeError, ValueError) as error:
                raise TypeError(
                    'Custom blocked-FP8 EP activation must support both '
                    'act_func(input) and act_func(input, masked_m=counts), '
                    'with per-expert masked rows for low-latency dispatch.') from error
        impl = FusedDeepEpMoEBlockedF8Impl(
            ep_size=spec.ep_size,
            ep_group=spec.ep_group,
            top_k=spec.top_k,
            num_experts=spec.num_experts,
            hidden_dim=spec.hidden_dim,
            renormalize=spec.renormalize,
            block_size=spec.block_size,
            out_dtype=spec.output_dtype,
            fp8_dtype=spec.fp8_dtype,
            num_max_dispatch_tokens_per_rank=spec.num_max_dispatch_tokens_per_rank,
            layer_idx=spec.layer_idx,
            output_scale=spec.output_scale,
            fp32_acc=spec.fp32_acc,
        )
    else:
        impl = TritonFusedMoEBlockedF8Impl(
            top_k=spec.top_k,
            num_experts=spec.num_experts,
            renormalize=spec.renormalize,
            block_size=spec.block_size,
            out_dtype=spec.output_dtype,
            output_scale=spec.output_scale,
            fp32_acc=spec.fp32_acc,
            act_scale_fmt=spec.act_scale_fmt,
            layer_idx=spec.layer_idx,
        )
    impl.set_scale_fmt(spec.scale_fmt)
    return impl
