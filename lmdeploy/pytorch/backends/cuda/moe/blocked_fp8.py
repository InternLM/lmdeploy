# Copyright (c) OpenMMLab. All rights reserved.

from collections.abc import Callable
from functools import cache
from inspect import signature

import torch
import torch.distributed as dist

from lmdeploy.pytorch import envs as _envs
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
from lmdeploy.pytorch.kernels.cuda.moe.blocked_fp8 import fused_moe_blocked_fp8
from lmdeploy.pytorch.kernels.cuda.moe.ep_fp8 import fused_moe_v3_fp8
from lmdeploy.pytorch.kernels.cuda.moe.fused_moe import _renormalize
from lmdeploy.pytorch.model_inputs import get_step_ctx_manager
from lmdeploy.utils import get_logger

from ..step_metadata import register_piecewise_graph_impl
from .ep_utils import gather_outputs_by_attn_tp, split_inputs_by_attn_tp

logger = get_logger('lmdeploy')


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
                 fp32_acc: bool = False):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.renormalize = renormalize
        self.block_size = block_size
        self.out_dtype = out_dtype
        self.output_scale = output_scale
        self.fp32_acc = fp32_acc

    def ep_expert_list(self, world_size: int, rank: int):
        """Experts list of current rank."""
        num_experts = self.num_experts
        expert_per_rank = (num_experts + world_size - 1) // world_size
        first_expert = rank * expert_per_rank
        last_expert = min(first_expert + expert_per_rank, num_experts)
        return list(range(first_expert, last_expert))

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
        input_quant, input_scale = quant_fp8(hidden_states,
                                             self.block_size,
                                             dtype=gate_up_weights.dtype,
                                             scale_fmt=self.scale_fmt)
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
                                       fp32_acc=self.fp32_acc)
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

        out_states = gather_outputs_by_attn_tp(out_states, split_size)
        return out_states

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
            return self._forward_moe(hidden_states[:raw_tokens], topk_weights[:raw_tokens], topk_ids[:raw_tokens],
                                     gate_up_weights, gate_up_scale, down_weights, down_scale, gate_up_bias, down_bias,
                                     expert_list, act_func, **kwargs)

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


_TM_EMPTY_CACHE_THRESHOLD_BYTES = 4 << 30


@cache
def _has_tm_blocked_fp8_moe(device_index: int | None = None) -> bool:
    """Return whether SM80..SM87 TurboMind grouped W8A16 FP8 MoE is usable."""
    if not torch.cuda.is_available():
        return False
    idx = torch.cuda.current_device() if device_index is None else device_index
    sm = torch.cuda.get_device_capability(idx)
    if sm < (8, 0) or sm >= (8, 9):
        return False
    try:
        from lmdeploy import turbomind

        if not turbomind.is_available():
            return False
        from lmdeploy.turbomind.linear import get_linear
        from lmdeploy.turbomind.weight_format import FP8Format

        with torch.cuda.device(idx):
            get_linear().get_weight_plan(weight_format=FP8Format(block_out=128), dtype=torch.bfloat16, grouped=True)
        return True
    except Exception as exc:
        logger.debug('TurboMind blocked-FP8 MoE unavailable on cuda:%d: %s', idx, exc)
        return False


def _supports_tm_blocked_fp8_moe(spec: FusedMoEBlockedF8BuildSpec) -> bool:
    if not torch.cuda.is_available():
        return False
    if (spec.ep_size != 1 or spec.block_size != 128 or spec.fp8_dtype != torch.float8_e4m3fn
            or spec.scale_fmt is not None or spec.output_dtype not in (None, torch.bfloat16)
            or spec.act_func is not None or spec.has_bias):
        return False
    if spec.hidden_dim <= 0 or spec.hidden_dim % 128 != 0:
        return False
    if spec.ffn_dim is not None and (spec.ffn_dim <= 0 or spec.ffn_dim % 128 != 0):
        return False
    return _has_tm_blocked_fp8_moe(torch.cuda.current_device())


class TmFusedMoEBlockedF8Impl(FusedMoEBlockedF8Impl):
    """Pre-Ada (SM80..SM87) blocked-FP8 MoE via TurboMind grouped W8A16 FP8.

    Packs per-expert E4M3 weights and 128x128 FP32 inverse scales into single
    grouped ``w13`` (``[2*ffn_dim, hidden_dim]``) and ``w_down`` handles via
    ``FP8Format(block_out=128)`` with BF16 activations (avoiding Triton's
    ``fp8e4nv`` W8A8 kernels unsupported below SM89).
    """

    _is_tm_packed = True

    def __init__(self,
                 top_k: int,
                 num_experts: int,
                 hidden_dim: int,
                 renormalize: bool = False,
                 block_size: int = 128,
                 out_dtype: torch.dtype = torch.bfloat16,
                 output_scale: float = 1.0,
                 ffn_dim: int | None = None):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim or 0
        self.renormalize = renormalize
        self.block_size = block_size
        self.out_dtype = out_dtype or torch.bfloat16
        self.output_scale = output_scale
        self._linear = None
        self._plan = None
        self._w13 = None
        self._w_down = None
        self._published = False
        self._ready_event: torch.cuda.Event | None = None
        self._ready_waited_streams: set[int] = set()
        self._exec_plan_cache: dict = {}
        self._weight_version = 0

    def ep_expert_list(self, world_size: int, rank: int):
        num_experts = self.num_experts
        per_rank = (num_experts + world_size - 1) // world_size
        start = rank * per_rank
        return list(range(start, min(start + per_rank, num_experts)))

    def _release(self, retire_sync: bool = True) -> None:
        linear, self._linear = self._linear, None
        w13, self._w13 = self._w13, None
        w_down, self._w_down = self._w_down, None
        self._ready_event = None
        self._ready_waited_streams.clear()
        self._exec_plan_cache.clear()
        if w13 is not None or w_down is not None:
            if retire_sync and torch.cuda.is_available():
                torch.cuda.synchronize(linear.device if linear is not None else None)
            if w13 is not None:
                w13.close()
            if w_down is not None:
                w_down.close()

    def __del__(self):
        try:
            linear = getattr(self, '_linear', None)
            if linear is None:
                return
            with torch.cuda.device(linear.device):
                self._release()
        except Exception:
            pass

    def sleep_release(self, retire_sync: bool = True) -> None:
        self._release(retire_sync=retire_sync)
        self._published = False

    def clear_exec_plan_cache(self) -> None:
        self._exec_plan_cache.clear()

    def tm_tune_targets(self) -> list[dict]:
        from ..tm_moe_modules import _build_moe_tune_targets

        return _build_moe_tune_targets(
            fmt='fp8',
            group_size=self.block_size,
            linear=self._linear,
            w13=self._w13,
            w_gate=None,
            w_up=None,
            w_down=self._w_down,
            fused_silu=False,
            hidden_dim=self.hidden_dim,
            ffn_dim=self.ffn_dim,
            num_experts=self.num_experts,
            top_k=self.top_k,
            ep=1,
            dtype=self.out_dtype,
        )

    def update_weights(self, gate_up_weights: torch.Tensor, down_weights: torch.Tensor, gate_up_scale: torch.Tensor,
                       down_scale: torch.Tensor):
        from lmdeploy.turbomind.linear import get_linear
        from lmdeploy.turbomind.weight_format import FP8Format

        ffn_dim = int(down_weights.shape[-1])
        if ffn_dim % self.block_size != 0 or int(gate_up_weights.shape[-1]) % self.block_size != 0:
            raise ValueError(
                f'TmFusedMoEBlockedF8Impl requires hidden_dim and ffn_dim divisible by {self.block_size}, '
                f'got hidden_dim={gate_up_weights.shape[-1]}, ffn_dim={ffn_dim}.')

        self._release()
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] < _TM_EMPTY_CACHE_THRESHOLD_BYTES:
            torch.cuda.empty_cache()

        linear = get_linear()
        if self._plan is None:
            self._plan = linear.get_weight_plan(
                weight_format=FP8Format(block_out=self.block_size),
                dtype=self.out_dtype,
                grouped=True,
            )

        new_w13 = None
        new_w_down = None
        stream = torch.cuda.current_stream()
        try:
            new_w13 = linear.prepare_weight(
                list(gate_up_weights.unbind(0)),
                plan=self._plan,
                scales=list(gate_up_scale.unbind(0)),
            )
            new_w_down = linear.prepare_weight(
                list(down_weights.unbind(0)),
                plan=self._plan,
                scales=list(down_scale.unbind(0)),
            )
            if self._published:
                stream.synchronize()
                ready_event = None
            else:
                ready_event = torch.cuda.Event()
                ready_event.record(stream)
        except BaseException:
            self._published = False
            if (new_w13 is not None or new_w_down is not None) and torch.cuda.is_available():
                try:
                    stream.synchronize()
                except Exception:
                    pass
            if new_w13 is not None:
                new_w13.close()
            if new_w_down is not None:
                new_w_down.close()
            raise

        self.ffn_dim = ffn_dim
        self._linear = linear
        self._w13 = new_w13
        self._w_down = new_w_down
        self._ready_event = ready_event
        self._ready_waited_streams = {stream.cuda_stream} if ready_event is not None else set()
        self._exec_plan_cache.clear()
        self._weight_version += 1
        self._published = True

        if _envs.tm_keep_cpu_weights():
            return gate_up_weights.cpu(), down_weights.cpu(), gate_up_scale.cpu(), down_scale.cpu()
        return (
            torch.empty_like(gate_up_weights, device='meta'),
            torch.empty_like(down_weights, device='meta'),
            torch.empty_like(gate_up_scale, device='meta'),
            torch.empty_like(down_scale, device='meta'),
        )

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
        if gate_up_bias is not None or down_bias is not None:
            raise NotImplementedError('TmFusedMoEBlockedF8Impl does not support expert bias.')
        if act_func is not None:
            raise NotImplementedError('TmFusedMoEBlockedF8Impl does not support custom act_func.')
        if self._w13 is None or self._w_down is None or self._linear is None:
            raise RuntimeError('update_weights() must run before forward (TM packed FP8 expert weights missing)')

        ready_event = self._ready_event
        if ready_event is not None:
            if ready_event.query():
                self._ready_event = None
                self._ready_waited_streams.clear()
            else:
                stream = torch.cuda.current_stream()
                if stream.cuda_stream not in self._ready_waited_streams:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            'TurboMind FP8 MoE weight packing is still in flight during CUDA graph capture; '
                            'run an eager warmup or synchronize before capturing.')
                    ready_event.wait(stream)
                    self._ready_waited_streams.add(stream.cuda_stream)

        input_size = hidden_states.shape
        x = hidden_states.flatten(0, -2)
        if x.dtype != self.out_dtype:
            x = x.to(self.out_dtype)
        if not x.is_contiguous():
            x = x.contiguous()
        if x.shape[0] == 0:
            return x.new_zeros(input_size)

        from ..tm_moe_modules import _get_exec_plan, _get_moe_kernels

        silu_and_mul, _, tm_blocked_route, tm_moe_combine, _ = _get_moe_kernels()
        indices, offsets, inv_slots, _ = tm_blocked_route(topk_ids, self.num_experts)
        slots = indices.shape[0]
        linear = self._linear
        wv = self._weight_version

        exec13 = _get_exec_plan(self._exec_plan_cache, ('g13', slots, x.dtype, wv),
                                linear, x, self._w13, offsets=offsets, indices=indices)
        inter_gu, _ = linear.forward_moe(x, self._w13, exec_plan=exec13, offsets=offsets, indices=indices)
        inter = silu_and_mul(inter_gu)

        exec2 = _get_exec_plan(self._exec_plan_cache, ('down', slots, inter.dtype, wv),
                               linear, inter, self._w_down, offsets=offsets)
        slot_out, _ = linear.forward_moe(inter, self._w_down, exec_plan=exec2, offsets=offsets)
        output = tm_moe_combine(slot_out, inv_slots, topk_weights, fp32_acc=True, renormalize=self.renormalize)
        if self.output_scale != 1.0:
            output = output * self.output_scale
        return output.unflatten(0, input_size[:-1])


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
    elif _supports_tm_blocked_fp8_moe(spec):
        impl = TmFusedMoEBlockedF8Impl(
            top_k=spec.top_k,
            num_experts=spec.num_experts,
            hidden_dim=spec.hidden_dim,
            renormalize=spec.renormalize,
            block_size=spec.block_size,
            out_dtype=spec.output_dtype,
            output_scale=spec.output_scale,
            ffn_dim=spec.ffn_dim,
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
        )
    impl.set_scale_fmt(spec.scale_fmt)
    return impl
