# Copyright (c) OpenMMLab. All rights reserved.

import torch

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.moe import FusedMoEW8A8BuildSpec
from lmdeploy.pytorch.distributed import (
    get_dist_manager,
    get_ep_world_rank,
    get_tp_world_rank,
)
from lmdeploy.pytorch.models.patch import get_build_model_context

from .base import FusedMoEBase, MoeType, moe_gather_inputs, moe_reduce, update_dims
from .default import LinearWeights


class LinearWeightsW8A8(LinearWeights):
    """Fused moe linear w8a8 weights."""

    def __init__(self,
                 num_experts: int,
                 in_features: int,
                 out_features: int,
                 weight_type: str,
                 device: torch.device,
                 expert_list: list[int] = None,
                 quant_dtype: torch.dtype = torch.int8):
        super().__init__(
            num_experts=num_experts,
            in_features=in_features,
            out_features=out_features,
            weight_type=weight_type,
            dtype=quant_dtype,
            device=device,
            expert_list=expert_list,
        )
        self._unpack_weight = None
        self.weight.require_matching_dtype = quant_dtype == torch.int8
        scale = torch.empty((num_experts, out_features, 1), dtype=torch.float32, device=device)
        scale = torch.nn.Parameter(scale, requires_grad=False)
        self.register_parameter('scale', scale)

        if self.ep:
            self.scale.weight_loader = self.weight_loader_ep
        else:
            self.scale.weight_loader = self.weight_loader_scale_tp

    def weight_loader_ep(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, expert_id: int, shard_id: str):
        # Restore the checkpoint layout once, on the first local write. Keep
        # the Parameter object used by the loader for the rest of this bucket.
        if param is self.weight and expert_id in self.expert_map:
            self.unpack_weight()
        super().weight_loader_ep(param, loaded_weight, expert_id, shard_id)

    def unpack_weight(self):
        """Restore the checkpoint layout before reloading or moving weights."""
        if self._unpack_weight is not None:
            self.weight.data = self._unpack_weight(self.weight)
            self._unpack_weight = None

    def update_weight(self, weight: torch.Tensor, scale: torch.Tensor, *, unpack_weight=None):
        """Update weight."""
        self._unpack_weight = unpack_weight
        super().update_weight(weight=weight)
        self.weight.require_matching_dtype = self.weight.dtype == torch.int8
        weight_loader = self.scale.weight_loader
        scale = torch.nn.Parameter(scale, requires_grad=False)
        scale.weight_loader = weight_loader
        self.register_parameter('scale', scale)

    def weight_loader_scale_tp(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, expert_id: int,
                               shard_id: str):
        """Weight loader scale tp."""
        world_size, rank = get_tp_world_rank('moe')
        if shard_id == 'gate':
            param_data = param.data[expert_id, :self.half_out]
            weight = loaded_weight.chunk(world_size, dim=0)[rank]
        elif shard_id == 'up':
            param_data = param.data[expert_id, self.half_out:]
            weight = loaded_weight.chunk(world_size, dim=0)[rank]
        elif shard_id == 'down':
            param_data = param.data[expert_id]
            weight = loaded_weight
        else:
            raise RuntimeError(f'Unknown shard_id: {shard_id}')
        weight = weight.to(param.dtype)
        param_data.copy_(weight)


class FusedMoEW8A8(FusedMoEBase):
    """Fused moe w8a8."""

    def __init__(self,
                 hidden_dim: int,
                 ffn_dim: int,
                 num_experts: int,
                 top_k: int,
                 renormalize: bool = False,
                 dtype: torch.dtype | None = None,
                 quant_dtype: torch.dtype | None = torch.int8,
                 device: torch.device | None = None,
                 all_reduce: bool = True,
                 act_func=None,
                 output_scale: float = 1.0):

        device = device or torch.device('cpu')
        dtype = dtype or torch.float16
        # init distributed tp arguments
        self.init_dist_args(all_reduce)

        super().__init__(
            tp=self.tp,
            tp_mode=self.tp_mode,
            do_renormalize=renormalize,
        )

        # create implementation
        dist_ctx = get_dist_manager().current_context()
        self.ep_size, rank = get_ep_world_rank()
        self.impl = get_backend().build_op(
            FusedMoEW8A8BuildSpec(
                top_k=top_k,
                num_experts=num_experts,
                renormalize=renormalize,
                output_dtype=dtype,
                quant_dtype=quant_dtype,
                ep_size=self.ep_size,
                ep_group=dist_ctx.ep_gpu_group,
                act_func=act_func,
                output_scale=output_scale,
            ),
            enable_deterministic=get_build_model_context().enable_deterministic,
        )

        # create weights
        if self.ep_size > 1:
            expert_list = self.impl.ep_expert_list(self.ep_size, rank)
            num_experts = len(expert_list)
        else:
            hidden_dim, ffn_dim = update_dims(hidden_dim, ffn_dim)
            expert_list = None
        self.expert_list = expert_list
        self.gate_up = LinearWeightsW8A8(num_experts,
                                         hidden_dim,
                                         ffn_dim * 2,
                                         weight_type='gate_up',
                                         device=device,
                                         expert_list=expert_list,
                                         quant_dtype=quant_dtype)
        self.down = LinearWeightsW8A8(num_experts,
                                      ffn_dim,
                                      hidden_dim,
                                      weight_type='down',
                                      device=device,
                                      expert_list=expert_list,
                                      quant_dtype=quant_dtype)

        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.num_experts = num_experts
        self.dtype = dtype
        self.device = device
        self.all_reduce = all_reduce

    def _apply(self, fn, recurse=True):
        """Move finalized expert weights in their portable checkpoint
        layout."""
        if not recurse or (self.gate_up._unpack_weight is None and self.down._unpack_weight is None):
            return super()._apply(fn, recurse=recurse)

        # A CPU round trip discards device-specific formats but keeps tensor
        # dimensions. Restore the logical axes before that information is lost.
        self.gate_up.unpack_weight()
        self.down.unpack_weight()
        result = super()._apply(fn, recurse=recurse)
        # A device change can replace Parameters and drop their loader hooks.
        for layer in (self.gate_up, self.down):
            layer.setup_weight_loader()
            layer.scale.weight_loader = layer.weight_loader_ep if layer.ep else layer.weight_loader_scale_tp
        self.update_weights()
        return result

    def update_weights(self):
        """Update weights."""
        (gate_up_weights, down_weights, gate_up_scale,
         down_scale) = self.impl.update_weights(self.gate_up.weight, self.down.weight, self.gate_up.scale,
                                                self.down.scale)
        unpack_weight = getattr(self.impl, 'unpack_weight', None)
        self.gate_up.update_weight(gate_up_weights, gate_up_scale, unpack_weight=unpack_weight)
        self.down.update_weight(down_weights, down_scale, unpack_weight=unpack_weight)

    def dispatch(self, state: dict):
        """dispatch."""
        moe_type = state['moe_type']
        if moe_type == MoeType.Default:
            hidden_states, topk_weights, topk_idx = moe_gather_inputs(state['hidden_states'],
                                                                      state['topk_weights'],
                                                                      state['topk_idx'],
                                                                      group=self.gather_group)
            recv_state = {
                'hidden_states': hidden_states,
                'topk_idx': topk_idx,
                'topk_weights': topk_weights,
                'moe_type': moe_type
            }
        else:
            raise NotImplementedError(f'Not supported moe type: {moe_type}')
        return recv_state

    def forward_sequence_parallel(self, hidden_states, topk_weights, topk_ids, valid_tokens, *, active_mask=None):
        """Run experts on an already-sharded token batch and retain its
        layout."""
        return self.gemm({
            'hidden_states': hidden_states,
            'topk_weights': topk_weights,
            'topk_idx': topk_ids,
            'moe_type': MoeType.Default,
        }, sp_valid_tokens=valid_tokens, sp_active_mask=active_mask)['hidden_states']

    def gemm(self, state: dict, *, sp_valid_tokens: int | None = None, sp_active_mask=None):
        """gemm."""
        hidden_states = state['hidden_states']
        topk_weights = state['topk_weights']
        topk_ids = state['topk_idx']
        if sp_valid_tokens is not None:
            topk_weights = topk_weights.to(hidden_states.dtype)
        kwargs = {} if sp_valid_tokens is None else {
            'sp_valid_tokens': sp_valid_tokens,
            'sp_active_mask': sp_active_mask,
        }
        ret = self.impl.forward(hidden_states, topk_weights, topk_ids, self.gate_up.weight, self.gate_up.scale,
                                self.down.weight, self.down.scale, self.expert_list, **kwargs)
        return dict(hidden_states=ret, moe_type=state['moe_type'])

    def combine(self, state: dict):
        """combine."""
        moe_type = state['moe_type']
        if moe_type == MoeType.Default:
            if self.all_reduce:
                state['hidden_states'] = moe_reduce(state['hidden_states'],
                                                    rank=self.tp_rank,
                                                    tp_mode=self.tp_mode,
                                                    group=self.tp_group)
            out_state = {'hidden_states': state['hidden_states'], 'moe_type': moe_type}
        else:
            raise NotImplementedError(f'Not supported moe type: {moe_type}')
        return out_state

    def wait(self, state: dict):
        """wait."""
        raise NotImplementedError
