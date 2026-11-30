# Copyright (c) OpenMMLab. All rights reserved.
"""SM90 FlashInfer pull dispatch with separate gate/up block scales."""
import torch
import triton

from lmdeploy.pytorch.model_inputs import get_step_ctx_manager

from .mega_moe import Sm90MegaMoE, _stage_mega_moe


class FlashInferMegaMoE(Sm90MegaMoE):
    fuses_shared_expert = False

    def __init__(self, capacity, group, config):
        from flashinfer.moe_ep import BootstrapConfig, FleetParams, Sm90PullFp8MegaMoeConfig
        from flashinfer.moe_ep.core.kernel.registry import create_mega_kernel
        from flashinfer.moe_ep.core.runtime import bootstrap_moe_ep_runtime

        super().__init__(capacity, group, config)
        if not hasattr(Sm90PullFp8MegaMoeConfig, 'fc1_split_weight_scales'):
            raise ImportError('FlashInfer SM90 MegaMoE requires the split-scale provider.')
        bootstrap = BootstrapConfig(world_size=group.size(), rank=group.rank(), process_group=group,
                                    device=torch.cuda.current_device())
        fleet = FleetParams(num_experts=self.num_experts, max_tokens_per_rank=capacity,
                            token_hidden_size=self.hidden_size)
        self.kernel = create_mega_kernel(
            Sm90PullFp8MegaMoeConfig(intermediate_size=self.intermediate_size, top_k=self.top_k,
                                     fp8_scale_mode='blockwise', gate_up_clamp=self.swiglu_limit,
                                     fc1_split_weight_scales=True, dedup_dispatch=False))
        self.kernel.bind_ep_bootstrap(bootstrap)
        self.kernel.validate_init(bootstrap, fleet)
        self.runtime = bootstrap_moe_ep_runtime(bootstrap, self.kernel.runtime_requirements(bootstrap))
        self.workspace = self.kernel.prepare_workspace(bootstrap, fleet)

    def prepare_scales(self, gate_up, gate_up_sf, down, down_sf):
        gate, up = gate_up_sf.chunk(2, dim=1)
        return torch.stack((gate, up), dim=2).flatten(1, 2), down_sf

    def stage_inputs(self, hidden, topk_weights, topk_ids):
        ws = self.workspace
        rows = hidden.shape[0]
        ctx = get_step_ctx_manager().current_context()
        valid_count = ctx.moe_valid_token_count
        # Pull scans the physical routing plane. Clear its entire tail on every replay.
        tail_rows = 64
        capacity = ws.x.shape[0]
        tiles = rows + triton.cdiv(capacity - rows, tail_rows)
        _stage_mega_moe[(tiles,)](
            hidden, topk_ids, topk_weights, ws.x.view(torch.float8_e4m3fn), ws.x_sf, ws.topk_idx, ws.topk_weights,
            valid_count, None, None, rows, self.hidden_size, self.top_k, hidden.stride(0), *ws.x_sf.stride(),
            topk_ids.stride(0), topk_weights.stride(0), valid_count is not None, ctx.is_dummy, self.output_scale,
            0, 0, tail_rows, capacity, num_warps=8)

    def __call__(self, hidden, topk_weights, topk_ids, weights):
        rows = hidden.shape[0]
        if rows > self.capacity:
            raise ValueError(f'FlashInfer MegaMoE got {rows} rows with capacity {self.capacity}.')
        self.stage_inputs(hidden, topk_weights, topk_ids)
        # An empty input rank still owns experts participating in the collective.
        result = hidden.new_empty((max(1, rows), self.hidden_size))
        (w1, s1), (w2, s2) = weights
        tensors = ((w1.transpose(1, 2), s1, None, None), (w2.transpose(1, 2), s2, None, None))
        return self.kernel.compute(self.workspace, tensors, output=result)[:rows]
