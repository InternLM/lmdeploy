# Copyright (c) OpenMMLab. All rights reserved.
"""SM90 FP8 x FP4 routed experts; shared expert stays on the native path."""

import torch
import triton
import triton.language as tl

from .ep_utils import gather_outputs_by_attn_tp, mask_invalid_tokens, split_inputs_by_attn_tp


@triton.jit
def _stage(x, ids, weights, out, sf, route, prob, sf_m: tl.constexpr, sf_k: tl.constexpr):
    m = tl.program_id(0)
    k = tl.arange(0, 4096)
    v = tl.load(x + m * 4096 + k).to(tl.float32)
    blocks = tl.reshape(v, (32, 128))
    scale = tl.maximum(tl.max(tl.abs(blocks), 1), 1.e-4) / 448.
    q = tl.reshape(blocks / scale[:, None], (4096,))
    tl.store(out + m * 4096 + k, tl.clamp(q, -448., 448.))
    tl.store(sf + m * sf_m + tl.arange(0, 32) * sf_k, scale)
    col = tl.arange(0, 8)
    offset = m * 6 + col
    tl.store(route + offset, tl.load(ids + offset, mask=col < 6, other=-1), mask=col < 6)
    tl.store(prob + offset, tl.load(weights + offset, mask=col < 6, other=0.), mask=col < 6)


class Sm90FP4MegaMoE:
    """Share one symmetric workspace across sequential layers of a model."""

    supports_live_weight_updates = False

    def __init__(self, ctx, group, dist_config):
        ep = dist_config.ep
        if ep <= 1:
            raise ValueError('FP4 MegaMoE requires EP > 1.')
        if group is None or group.size() != ep:
            raise ValueError(f'FP4 MegaMoE requires an EP process group of size {ep}.')
        if dist_config.dp * dist_config.attn_tp != ep or dist_config.world_size != ep:
            raise ValueError('FP4 MegaMoE requires DP * attention TP = EP = world size.')
        if 256 % ep:
            raise ValueError(f'FP4 MegaMoE cannot evenly shard 256 experts across EP={ep}.')
        if torch.cuda.get_device_capability() != (9, 0):
            raise ValueError('FP4 MegaMoE requires SM90 GPUs.')
        try:
            import deep_gemm_mega as provider
        except ImportError as exc:
            raise ImportError('FP4 MegaMoE requires deep_gemm_mega with SM90 FP8 x FP4 support.') from exc

        self.provider = provider
        self.group = group
        self.attn_tp = dist_config.attn_tp
        self.dp = dist_config.dp
        self.capacity = max(ctx.max_prefill_token_num, ctx.max_batch_size * (1 + ctx.num_spec_tokens), 512)
        self.workspace = None

    @staticmethod
    def validate(hidden, ffn, experts, top_k, limit):
        if (hidden, ffn, experts, top_k, limit) != (4096, 2048, 256, 6, 10):
            raise ValueError('FP4 MegaMoE requires 4096/2048, 256 experts, top-6 and SwiGLU limit 10.')

    def restore_workspaces(self):
        if self.workspace is None:
            self.workspace = self.provider.get_symm_buffer_for_mega_moe(
                self.group, 256, self.capacity, 6, 4096, 2048, mma_type='fp8xfp4')

    def release_workspaces(self):
        if self.workspace is not None:
            torch.distributed.barrier(group=self.group)
            self.workspace.destroy()
            self.workspace = None

    def update_weights(self, w1, sf1, w2, sf2):
        # Packed scales are int32, unlike native checkpoint UE8M0 scales.
        # Re-running the transform would interleave FC1 a second time.
        if sf1.dtype == sf2.dtype == torch.int32:
            return w1, sf1, w2, sf2

        def raw(w, sf):
            if w.dtype != torch.int8 or sf.dtype != torch.float8_e8m0fnu:
                raise ValueError('FP4 MegaMoE requires packed FP4 and UE8M0 scales.')
            words = sf.view(torch.int32)
            return w, words.transpose(1, 2).contiguous().transpose(1, 2)

        a, b = self.provider.transform_weights_for_mega_moe(raw(w1, sf1), raw(w2, sf2))
        self.restore_workspaces()
        return *a, *b

    def _token_hint(self, rows):
        # All peers must select the same BLOCK_M. DP ranks can replay graphs
        # of different sizes, so never specialize their hint on a local shape.
        if self.dp > 1:
            return self.capacity
        return rows if rows < self.attn_tp else triton.cdiv(rows, self.attn_tp)

    def forward(self, hidden_states, topk_weights, topk_ids, gate_up_weight, gate_up_scale, down_weight, down_scale):
        if hidden_states.dtype != torch.bfloat16:
            raise ValueError('FP4 MegaMoE requires BF16 activations.')
        hint = self._token_hint(hidden_states.size(0))
        mask_invalid_tokens(topk_ids)
        x, weights, ids, splits = split_inputs_by_attn_tp(hidden_states, topk_weights, topk_ids)
        if not 0 < x.size(0) <= self.capacity:
            raise ValueError(f'FP4 MegaMoE: {x.size(0)} rows per rank, capacity {self.capacity}')
        buf = self.workspace
        _stage[(x.size(0),)](x.contiguous(), ids.contiguous(), weights.contiguous(), buf.x, buf.x_sf, buf.topk_idx,
                             buf.topk_weights, *buf.x_sf.stride())
        y = torch.empty_like(x)
        # Gate already applied the route scale. The native MoE adds the shared expert.
        self.provider.fp8_fp4_mega_moe(y, (gate_up_weight, gate_up_scale), (down_weight, down_scale), buf,
                                      activation_clamp=10., num_tokens_for_block_m=hint)
        return gather_outputs_by_attn_tp(y, splits)
