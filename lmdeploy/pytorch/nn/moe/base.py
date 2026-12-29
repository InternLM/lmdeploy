# Copyright (c) OpenMMLab. All rights reserved.
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto

import torch
import torch.nn as nn

import lmdeploy.pytorch.distributed as dist
from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.moe import SharedMoECombineBuildSpec, SoftmaxTopKBuildSpec
from lmdeploy.pytorch.config import TPMode
from lmdeploy.pytorch.distributed import get_dist_manager, get_tp_world_rank
from lmdeploy.pytorch.model_inputs import get_step_ctx_manager
from lmdeploy.pytorch.models.patch import get_build_model_context


class MoeType(Enum):
    """Batch ecex type."""
    Default = auto()
    DSAsyncDecode = auto()
    DSAsyncPrefill = auto()


class SoftmaxTopK(nn.Module):
    """Softmax topk."""

    def __init__(
        self,
        top_k: int,
        dim: int = -1,
        n_groups: int = -1,
        renormalize: bool = False,
        deterministic_tie_break: bool = False,
    ):
        super().__init__()
        self.top_k = top_k
        self.renormalize = renormalize
        self.deterministic_tie_break = deterministic_tie_break
        self.impl = get_backend().build_op(
            SoftmaxTopKBuildSpec(
                top_k,
                dim,
                n_groups=n_groups,
                renormalize=renormalize,
                deterministic_tie_break=deterministic_tie_break,
            ),
            enable_deterministic=get_build_model_context().enable_deterministic,
        )

    def forward(self, x: torch.Tensor):
        """Apply softmax and select top-k experts returning ``(weights,
        ids)``."""
        return self.impl.forward(x)

    def forward_logits(self, logits: torch.Tensor):
        """Compute FP32 softmax scores and route returning ``(scores, weights,
        ids)``."""
        return self.impl.forward_logits(logits)

    def route_scores(self, scores: torch.Tensor):
        """Route pre-softmaxed scores returning ``(weights, ids)``."""
        return self.impl.route_scores(scores)


class SharedMoECombine(nn.Module):
    """Shared-expert combine with optional backend-fused routing and side-
    stream overlap."""

    def __init__(self, num_experts: int, top_k: int, hidden_dim: int, shared_ffn_dim: int):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_dim = hidden_dim
        self.shared_ffn_dim = shared_ffn_dim
        self.impl = get_backend().build_op(
            SharedMoECombineBuildSpec(
                num_experts=num_experts,
                top_k=top_k,
                hidden_dim=hidden_dim,
                shared_ffn_dim=shared_ffn_dim,
            ),
            enable_deterministic=get_build_model_context().enable_deterministic,
        )

    def combine(self, routed: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Combine routed and sigmoid-gated shared expert outputs in FP32."""
        return self.impl.combine(routed, shared, gate)

    def combine_routes(self, down: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Reduce unreduced route outputs and combine with gated shared output
        in FP32."""
        return self.impl.combine_routes(down, shared, gate)

    def forward_routes(self, hidden_states: torch.Tensor, **kwargs):
        """Run fused/side-stream routed+shared execution returning ``(down,
        shared, gate)``, or ``None``."""
        return self.impl.forward_routes(hidden_states, **kwargs)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        """Run routed + shared experts and combine into an FP32 tensor."""
        return self.impl.forward(hidden_states, **kwargs)

    def pack_weights(
        self,
        router_w: torch.Tensor | None,
        shared_gu_w: torch.Tensor | None,
        shared_g_w: torch.Tensor | None,
        *,
        enable_pack: bool = True,
    ) -> None:
        """Pre-allocate or refresh optional packed projection buffers in the
        backend impl."""
        self.impl.update_weights(router_w, shared_gu_w, shared_g_w, enable_pack=enable_pack)

    def warm_streams(self, device: torch.device) -> None:
        """Pre-create any backend execution streams prior to CUDA graph
        capture."""
        self.impl.warm_streams(device)

    def invalidate_packed_cache(self) -> None:
        """Drop any cached packed projection buffers owned by the backend
        impl."""
        self.impl.invalidate_packed_cache()

    def release_graph_resources(self) -> None:
        """Release transient execution streams while preserving packed
        weights."""
        self.impl.release_graph_resources()

    def release_resources(self) -> None:
        """Release any cached buffers and execution streams owned by the
        backend impl."""
        self.impl.release_resources()


def update_dims(hidden_dim: int, ffn_dim: int):
    """Update dims."""
    world_size, _ = get_tp_world_rank('moe')
    assert ffn_dim % world_size == 0
    ffn_dim = ffn_dim // world_size
    return hidden_dim, ffn_dim


def split_size(size: int, world_size: int, align: int):
    size = size // align
    base = size // world_size
    remain = size % world_size
    split_size = [base + 1] * remain + [base] * (world_size - remain)
    split_size = [s * align for s in split_size]
    return split_size


def moe_gather_inputs(hidden_states, topk_weights, topk_ids, group: dist.ProcessGroup | None = None):
    dist_config = get_dist_manager().current_config()
    tp = dist_config.moe_tp
    if tp == 1:
        return hidden_states, topk_weights, topk_ids

    tp_mode = dist_config.moe_tp_mode
    if tp_mode == TPMode.DEFAULT:
        return hidden_states, topk_weights, topk_ids
    elif tp_mode == TPMode.DP_TP:
        step_ctx = get_step_ctx_manager().current_context()
        dp_meta = step_ctx.dp_meta
        tp_sizes = dp_meta.moe_tp_sizes
        hidden_states = dist.gather_by_tp_sizes(hidden_states, tp_sizes, group=group)
        topk_weights = dist.gather_by_tp_sizes(topk_weights, tp_sizes, group=group)
        topk_ids = dist.gather_by_tp_sizes(topk_ids, tp_sizes, group=group)
    else:
        raise RuntimeError('Not supported.')

    return hidden_states, topk_weights, topk_ids


def moe_reduce(ret, rank: int, tp_mode: TPMode, group: dist.ProcessGroup | None = None):
    dist_config = get_dist_manager().current_config()
    if dist_config.moe_tp == 1:
        return ret

    if tp_mode == TPMode.DEFAULT:
        dist.all_reduce(ret, group=group)
        return ret
    elif tp_mode == TPMode.DP_TP:
        step_ctx = get_step_ctx_manager().current_context()
        dp_meta = step_ctx.dp_meta
        tp_size = dp_meta.moe_tp_sizes
        ret = dist.reduce_scatter_by_tp_sizes(ret, rank, tp_size, group=group)
        return ret
    else:
        raise RuntimeError('Not supported.')


class MoEForwardDPTP:

    def __init__(self, gemm_func: Callable, max_tokens_per_round: int = 8192):
        """MoE forward dp tp."""
        self.gemm_func = gemm_func
        self.dist_ctx = get_dist_manager().current_context()
        self.dist_config = self.dist_ctx.dist_config
        self.tp = self.dist_config.moe_tp
        self.attn_tp = self.dist_config.attn_tp

        tp_group = self.dist_ctx.moe_tp_group
        self.rank = tp_group.rank
        self.gather_rank = self.rank // self.attn_tp
        self.gather_group = tp_group.gpu_gather_group
        self.tp_group = tp_group.gpu_group
        self.max_tokens_per_round = max_tokens_per_round * self.attn_tp // self.tp

    def all_gather(self, hidden_states: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor,
                   tp_sizes: list[int]):
        """All gather."""
        hidden_states, h0 = dist.gather_by_tp_sizes(hidden_states, tp_sizes, group=self.gather_group, async_op=True)
        topk_weights, h1 = dist.gather_by_tp_sizes(topk_weights, tp_sizes, group=self.gather_group, async_op=True)
        topk_ids, h2 = dist.gather_by_tp_sizes(topk_ids, tp_sizes, group=self.gather_group, async_op=True)
        return hidden_states, topk_weights, topk_ids, (h0, h1, h2)

    def reduce_scatter(self, hidden_states: torch.Tensor, out_states: torch.Tensor, tp_sizes: list[int]):
        """Reduce scatter."""
        hidden_states_list = list(hidden_states.split(tp_sizes, -2))
        cur_out_states = hidden_states_list[self.gather_rank]
        out_states.copy_(cur_out_states)
        hidden_states_list = [item for item in hidden_states_list for _ in range(self.attn_tp)]
        hidden_states_list[self.rank] = out_states
        handle = dist.reduce_scatter(out_states, hidden_states_list, group=self.tp_group, async_op=True)
        return out_states, handle

    def _gemm_and_reduce_scatter(self, hidden_states: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor,
                                 output_states: torch.Tensor, tp_sizes: list[int], handles: list[dist.Work]):
        """Gemm and reduce scatter."""
        for handle in handles:
            handle.wait()
        cur_out = self.gemm_func(hidden_states, topk_weights, topk_ids)
        return self.reduce_scatter(cur_out, output_states, tp_sizes)

    def forward(self, hidden_states: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor):
        """forward."""

        def __slice_tensor(tensor: torch.Tensor, slice_size: int):
            """Slice tensor."""
            cur_tensor = tensor[:slice_size]
            tensor = tensor[slice_size:]
            return cur_tensor, tensor

        def __slice_and_gather():
            """Slice and gather."""
            nonlocal hidden_states, topk_weights, topk_ids, tp_sizes, output_states
            cur_tp_sizes = tp_sizes.minimum(max_tokens_per_round)
            tp_sizes -= cur_tp_sizes
            cur_tp_sizes = cur_tp_sizes.tolist()

            slice_size = cur_tp_sizes[self.gather_rank]
            cur_hidden_states, hidden_states = __slice_tensor(hidden_states, slice_size)
            cur_topk_weights, topk_weights = __slice_tensor(topk_weights, slice_size)
            cur_topk_ids, topk_ids = __slice_tensor(topk_ids, slice_size)
            cur_output, output_states = __slice_tensor(output_states, slice_size)

            # all gather
            cur_hidden_states, cur_topk_weights, cur_topk_ids, handles = self.all_gather(
                cur_hidden_states, cur_topk_weights, cur_topk_ids, cur_tp_sizes)
            return dict(hidden_states=cur_hidden_states,
                        topk_weights=cur_topk_weights,
                        topk_ids=cur_topk_ids,
                        output_states=cur_output,
                        handles=handles,
                        tp_sizes=cur_tp_sizes)

        step_ctx = get_step_ctx_manager().current_context()
        tp_sizes = step_ctx.dp_meta.moe_tp_sizes
        tp_sizes = torch.tensor(tp_sizes)
        max_tokens_per_round = tp_sizes.new_tensor(self.max_tokens_per_round)

        output_states = torch.empty_like(hidden_states)
        return_states = output_states

        # pre
        cur_inputs = __slice_and_gather()

        out_handles = []
        # main loop
        while tp_sizes.sum() > 0:
            next_inputs = __slice_and_gather()
            _, handle = self._gemm_and_reduce_scatter(**cur_inputs)
            out_handles.append(handle)
            cur_inputs = next_inputs

        # post
        _, handle = self._gemm_and_reduce_scatter(**cur_inputs)
        out_handles.append(handle)
        for handle in out_handles:
            handle.wait()
        return return_states


def _renormalize(topk_weights: torch.Tensor, renormalize: bool):
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()
    return topk_weights


@dataclass
class DispatchInputs:
    """Dispatch inputs."""
    hidden_states: torch.Tensor
    topk_weights: torch.Tensor
    topk_idx: torch.LongTensor
    moe_type: MoeType = MoeType.Default

    @classmethod
    def from_dict(cls, input: dict):
        """From dict."""
        assert ['hidden_states', 'topk_weights', 'topk_idx'] in input
        moe_type = input.get('moe_type', MoeType.Default)
        return cls(
            hidden_states=input['hidden_states'],
            topk_weights=input['topk_weights'],
            topk_idx=input['topk_idx'],
            moe_type=moe_type,
        )

    def to_dict(self) -> dict:
        """To dict."""
        return {
            'hidden_states': self.hidden_states,
            'topk_weights': self.topk_weights,
            'topk_idx': self.topk_idx,
            'moe_type': self.moe_type,
        }


class FusedMoEBase(nn.Module):
    """Fused MoE base."""

    def __init__(self, tp: int, tp_mode: TPMode, do_renormalize: bool):
        super().__init__()
        self.tp = tp
        self.tp_mode = tp_mode
        self.do_renormalize = do_renormalize

    def init_dist_args(self, all_reduce: bool):
        """Init tp args."""
        dist_ctx = get_dist_manager().current_context()
        dist_cfg = dist_ctx.dist_config
        _, tp_mode = dist_cfg.get_tp_by_layer('moe')
        tp, tp_rank = get_tp_world_rank('moe')
        all_reduce = all_reduce if tp > 1 else False

        self.ep = dist_cfg.ep
        self.tp = tp
        self.tp_rank = tp_rank
        self.tp_mode = tp_mode
        self.all_reduce = all_reduce
        self.tp_group = dist_ctx.moe_tp_group.gpu_group
        self.gather_group = dist_ctx.moe_tp_group.gpu_gather_group

        if self.tp > 1 and self.tp_mode == TPMode.DP_TP:

            def __gemm_func(hidden_states, topk_weights, topk_ids):
                return self.gemm(
                    dict(
                        hidden_states=hidden_states,
                        topk_weights=topk_weights,
                        topk_idx=topk_ids,
                        moe_type=MoeType.Default,
                    ))['hidden_states']

            from lmdeploy.pytorch.backends import get_backend
            self._forward_dptp = get_backend().build_moe_forward_dptp(__gemm_func)
        else:
            self._forward_dptp = None

    def before_dispatch(self, state: DispatchInputs):
        """Before dispatch."""
        raise NotImplementedError

    def dispatch(self, state: dict):
        """dispatch."""
        raise NotImplementedError

    def gemm(self, state: dict):
        """gemm."""
        raise NotImplementedError

    def combine(self, state: dict):
        """combine."""
        raise NotImplementedError

    def wait(self, state: dict):
        """wait."""
        raise NotImplementedError

    @property
    def forward_dptp(self) -> MoEForwardDPTP:
        """Forward dptp."""
        return self._forward_dptp

    def forward_default(self, hidden_states: torch.Tensor, topk_weights: torch.Tensor, topk_idx: torch.LongTensor):
        """Default forward."""
        state = {
            'hidden_states': hidden_states,
            'topk_idx': topk_idx,
            'topk_weights': topk_weights,
            'moe_type': MoeType.Default,
        }
        recv_state = self.dispatch(state)
        gemm_state = self.gemm(recv_state)
        out_state = self.combine(gemm_state)
        return out_state['hidden_states']

    def forward(self, hidden_states: torch.Tensor, topk_weights: torch.Tensor, topk_idx: torch.LongTensor):
        """forward."""
        if self.tp > 1 and self.tp_mode == TPMode.DP_TP:
            return self.forward_dptp.forward(hidden_states, topk_weights, topk_idx)
        else:
            return self.forward_default(hidden_states, topk_weights, topk_idx)

    def renormalize(self, topk_weights):
        """renormalize."""
        return _renormalize(topk_weights, self.do_renormalize)

    def build_moe_all_reduce(self):
        """Build moe all reduce.

        This is only used when dp==1 and tp>1, and fused moe module does not perform all_reduce
        """
        dist_ctx = get_dist_manager().current_context()
        dp = dist_ctx.dist_config.dp
        enable = (dp == 1) and (not self.all_reduce)
        return MoEAllReduce(enable, self.tp, self.tp_mode)


class MoEAllReduce(nn.Module):

    def __init__(self, enable: bool, moe_tp: int, tp_mode: TPMode):
        super().__init__()
        enable_moe_tp = moe_tp > 1
        if tp_mode == TPMode.DEFAULT and enable_moe_tp:
            # else, shared expert should has same tp as moe layer
            #
            self._enable_shared_tp = enable_moe_tp
            self._all_reduce = enable and enable_moe_tp
        else:
            # do not support shared layer to perform tp
            # do not perform all reduce here
            self._enable_shared_tp = False
            self._all_reduce = False

        if self._all_reduce:
            dist_ctx = get_dist_manager().current_context()
            self.group = dist_ctx.moe_tp_group.gpu_group
        else:
            self.group = None

    def enable_shared_tp(self):
        """Shared tp."""
        return self._enable_shared_tp

    def forward(self, x: torch.Tensor):
        """forward."""
        if self._all_reduce:
            dist.all_reduce(x, group=self.group)
        return x
