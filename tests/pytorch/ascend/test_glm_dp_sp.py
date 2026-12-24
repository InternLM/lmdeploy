# Copyright (c) OpenMMLab. All rights reserved.
"""CPU tests for the GLM SP layout and the Ascend EP dispatch contract."""
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from lmdeploy.pytorch.backends.ascend import moe
from lmdeploy.pytorch.kernels.ascend.types import MoeMetadata, MoECommType
from lmdeploy.pytorch.models import glm5_next as glm


def _run_shard(tp, dp, rank, x, active, maximum, decode):
    """Use real model and backend dispatch, substituting only the device kernel."""
    n = x.size(1)
    group = NS(rank=rank, gpu_group=object())
    dist = NS(attn_tp_group=group, dist_config=NS(dp=dp, attn_tp=tp, ep=tp * dp, world_size=tp * dp, mlp_tp=tp))
    meta = MoeMetadata(tp_size=tp, tp_rank=rank, ep_size=tp * dp, dp_size=dp,
                       max_tokens_across_dp=maximum, x_active_mask=active,
                       moe_comm_type=MoECommType.MC2 if decode else MoECommType.MEGA)
    mgr = NS(current_context=lambda: NS(moe_metadata=meta))
    model = NS(layers=[])
    inputs = NS(device=NS(type='npu'), size=x.size)
    with patch.object(glm, 'get_dist_manager', return_value=NS(current_context=lambda: dist)), \
            patch.object(glm, 'get_step_ctx_manager', return_value=mgr):
        sp = glm.Glm5NextModel._sequence_parallel(model, inputs, NS(is_decoding=decode), None)
    assert sp is not None and sp.group is group.gpu_group and sp.rank == rank
    impl = NS(use_fused_op=False, expert_ids_per_ep_rank=None, top_k=1, renormalize=False, swiglu_limit=10)

    def device_kernel(h, gu, down, gs, ds, weights, ids, top_k, renorm, m, fused, limit):
        assert m.tp_size == 1 and m.ep_size == tp * dp and m.tp_rank == 0
        assert h.size(0) + m.pad_size == max(2, (maximum + tp - 1) // tp)
        assert h.size(0) == m.x_active_mask.numel()
        count = int(m.x_active_mask.sum())
        assert count != 1
        if count == 2 and int(sp.shard(active[:n][None]).sum()) == 1:
            torch.testing.assert_close(h[0], h[1])
        return (h * 3).masked_fill(~m.x_active_mask[:, None], 0)

    def forward(h, weights, ids, valid, active_mask):
        return moe.AscendFusedMoEW8A8Impl.forward(impl, h, weights, ids, None, None, None, None,
                                                sp_valid_tokens=valid, sp_active_mask=active_mask)

    layer = NS(gate=lambda h: (h[:, :1], h[:, :1].int()), experts=NS(forward_sequence_parallel=forward),
               prefill_shared_experts=None, shared_experts=NS(forward_sequence_parallel=lambda h, sp: h * 2))
    with patch.object(moe, 'get_step_ctx_manager', return_value=mgr), \
            patch.object(moe, 'fused_moe_w8a8', side_effect=device_kernel):
        out = glm.Glm5NextMoE.forward_sequence_parallel(layer, sp.shard(x), sp)
    assert out.shape == (1, sp.rows, x.size(2))
    assert meta.tp_size == tp and meta.x_active_mask is active
    return out


@pytest.mark.parametrize('tp,dp', [(2, 8), (4, 4), (8, 2), (8, 1), (16, 2)])
@pytest.mark.parametrize('tokens,real,maximum,decode', [
    (1, 1, 1, True), (4, 4, 4, True), (8, 8, 8, True), (16, 4, 16, True),
    (32, 12, 32, True), (64, 0, 64, True), (1, 1, 8192, False), (3, 3, 127, False),
    (9, 9, 17, False), (17, 17, 19, False), (8192, 8192, 8192, False),
])
def test_dp_sp_layout(monkeypatch, tp, dp, tokens, real, maximum, decode):
    monkeypatch.setenv('LMD_GLM53_DECODE_SP', '1')
    monkeypatch.setenv('LMD_GLM53_PREFILL_SP', '1')
    x = torch.arange(1, tokens * 3 + 1, dtype=torch.float32).view(1, tokens, 3)
    active = torch.arange(tokens) < real
    shards = [_run_shard(tp, dp, rank, x, active, maximum, decode) for rank in range(tp)]
    torch.testing.assert_close(torch.cat(shards, 1)[:, :real], x[:, :real] * 5)


@pytest.mark.parametrize('tokens,tp', [(4, 8), (8, 8), (16, 8), (32, 4), (64, 8)])
def test_route_mask_replay(tokens, tp):
    """The traced operations must read the live buffer, including a dummy replay."""
    layout = glm._GlmSequenceParallel(tokens, tp, 0, None, is_decoding=True)

    def route(mask):
        routed = layout.with_routing(mask)
        return routed.route_mask, routed.route_rows

    mask = torch.ones(tokens, dtype=torch.bool)
    replay = torch.jit.trace(route, (mask,), check_trace=False)
    for real in (0, 1, tokens, 1, 0):
        mask.copy_(torch.arange(tokens) < real)
        selected, indices = replay(mask)
        expected = min(real, layout.rows)
        assert int(selected.sum()) == (2 if expected == 1 else expected)
        if expected == 1:
            assert indices[1] == 0
        if expected > 1:
            assert indices[1] == 1


@pytest.mark.parametrize('query,local,peer,dummy,mixed', [
    (1, 1, 3, False, False), (4, 1, 13, True, False), (4, 7, 1, False, False),
    (4, 2, 8, False, True), (1, 2, 8, True, True),
])
def test_dp_moe_graph_bucket(monkeypatch, query, local, peer, dummy, mixed):
    """Verify and AR share one graph bucket. Mixed phases still exchange lengths."""
    from lmdeploy.pytorch.backends.ascend import op_backend as ops

    cls = ops.AscendOpsBackend
    monkeypatch.setattr(cls, 'enable_graph', True)
    monkeypatch.setattr(cls, 'max_batches', 16)
    monkeypatch.setattr(cls, 'dist_meta', NS(dp_size=2, tp_size=8, ep_size=16, tp_rank=0, ep_rank=0,
                                           ep_group=None, tp_group=None))
    monkeypatch.setattr(ops, 'get_step_ctx_manager', lambda: NS(build_ctx=NS(num_spec_tokens=3)))
    monkeypatch.setattr(ops.SocVersion, 'is_A2', lambda: False)
    monkeypatch.setattr(ops.SocVersion, 'is_A3', lambda: True)
    monkeypatch.setattr(torch, 'npu', NS(current_device=lambda: 'cpu'), raising=False)
    monkeypatch.setenv('DLINFER_ASCEND_PREFILL_MEGA', '1')
    sizes = torch.full((local,), query, dtype=torch.int32)
    ctx = NS(is_decoding=True, global_is_decoding=lambda: not mixed, is_dummy=dummy,
             q_seqlens=sizes, kv_seqlens=sizes, max_q_seqlen=query, max_kv_seqlen=query,
             kv_caches=[(torch.empty((1, 64)),)], kv_quant_policy=0, sum_kv_seqlen=local * query,
             block_offsets=torch.zeros((local, 1), dtype=torch.int32),
             input_ids=torch.zeros((1, local * query), dtype=torch.long),
             dp_meta=NS(dp_batches=[local, peer]),
             model_config=NS(mla_index_topk=2048, is_gated_delta=False))

    def exchange(buf, values, group):
        assert mixed, 'redundant gather in graph decode'
        buf.fill_(256)

    with patch.object(ops.dist, 'all_gather_into_tensor', side_effect=exchange) as gather:
        cls.update_step_context(ctx)
    assert gather.call_count == int(mixed)
    cap = 256 if mixed else (1 << (max(local, peer) - 1).bit_length()) * query
    assert ctx.moe_metadata.max_tokens_across_dp == cap
    assert ctx.moe_metadata.x_active_mask.sum().item() == (0 if dummy else local * query)
    assert ctx.moe_metadata.moe_comm_type == (MoECommType.MEGA if mixed else MoECommType.MC2)
