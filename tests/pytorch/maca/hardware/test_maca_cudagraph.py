# Copyright (c) OpenMMLab. All rights reserved.
"""Hardware CUDAGraph capture & replay parity tests for native MACA backend."""

from types import SimpleNamespace

import torch

from lmdeploy.pytorch.backends.maca.attention import MacaAttentionImpl, MacaAttentionMetadata
from lmdeploy.pytorch.backends.maca.causal_conv1d import MacaCausalConv1dImpl
from lmdeploy.pytorch.backends.maca.gated_delta_rule import MacaGatedDeltaRuleImpl
from lmdeploy.pytorch.backends.maca.norm import MacaRMSNormGatedImpl, MacaRMSNormImpl
from lmdeploy.pytorch.kernels.cuda.step_metadata.fill_graph_common_inputs import fill_graph_common_inputs


def test_fill_graph_common_inputs_on_maca():
    """Verify LMDeploy's Triton graph buffer filler works on MetaX
    warp_size=64."""
    max_batches, max_tokens, max_blocks = 8, 8, 16
    input_ids = torch.tensor([[11, 22, 33]], device='cuda', dtype=torch.int64)
    position_ids = torch.tensor([[5, 9, 12]], device='cuda', dtype=torch.int64)
    block_offsets = torch.tensor([[1, 2], [3, 4], [5, 6]], device='cuda', dtype=torch.int32)
    q_start_loc = torch.tensor([0, 1, 2], device='cuda', dtype=torch.int32)
    q_seqlens = torch.tensor([1, 1, 1], device='cuda', dtype=torch.int32)
    kv_seqlens = torch.tensor([6, 10, 13], device='cuda', dtype=torch.int32)

    graph_input_ids = torch.full((1, max_tokens), 999, device='cuda', dtype=torch.int64)
    graph_pos_ids = torch.zeros((1, max_tokens), device='cuda', dtype=torch.int64)
    graph_blocks = torch.full((max_batches, max_blocks), -1, device='cuda', dtype=torch.int32)
    qkv_lens = torch.zeros((3, max_batches), device='cuda', dtype=torch.int32)
    cu_seqlens = torch.zeros((2, max_batches + 1), device='cuda', dtype=torch.int32)

    fill_graph_common_inputs(
        input_ids,
        position_ids,
        block_offsets,
        q_start_loc,
        q_seqlens,
        kv_seqlens,
        graph_input_ids,
        graph_pos_ids,
        graph_blocks,
        qkv_lens,
        cu_seqlens,
        pad_query_len=1,
    )
    assert graph_input_ids[0, :3].tolist() == [11, 22, 33]
    assert graph_pos_ids[0, :3].tolist() == [5, 9, 12]
    assert qkv_lens[1].tolist() == [1] * max_batches
    assert qkv_lens[2, :3].tolist() == [6, 10, 13]
    assert qkv_lens[2, 3:].tolist() == [1] * (max_batches - 3)
    assert cu_seqlens[0].tolist() == list(range(max_batches + 1))
    assert graph_blocks[:3, :2].tolist() == [[1, 2], [3, 4], [5, 6]]
    assert torch.all(graph_blocks[3:] == 0)


def test_cudagraph_hybrid_gdn_and_attention_no_double_update():
    """Capture & replay a hybrid norm+conv1d+GDN+attention decode step via
    torch.cuda.CUDAGraph.

    Verifies:
    1. Stream capture records without executing (no double state mutation between warmup & capture).
    2. 4 replay steps with padded slots [2, 0, -1, -1] match eager step-by-step outputs & states.
    3. Unreferenced state slot 3 is untouched throughout capture & replay.
    """
    torch.manual_seed(2026)
    max_b = 4
    h_k, h_v, k_dim, v_dim = 2, 4, 64, 64
    conv_dim = 2 * h_k * k_dim + h_v * v_dim
    width = 4
    num_slots = 6
    num_blocks, block_size = 16, 16
    attn_heads, kv_heads, head_dim = 8, 2, 128

    norm = MacaRMSNormImpl(conv_dim, eps=1e-6)
    norm_w = (1.0 + 0.05 * torch.randn(conv_dim, device='cuda', dtype=torch.float32))
    conv = MacaCausalConv1dImpl()
    conv_w = torch.randn((conv_dim, 1, width), device='cuda', dtype=torch.bfloat16) * 0.2
    gdn = MacaGatedDeltaRuleImpl()
    gdn_norm = MacaRMSNormGatedImpl(v_dim, eps=1e-6, activation='silu')
    gdn_norm_w = torch.ones(v_dim, device='cuda', dtype=torch.float32)
    a_log_exp = -torch.exp(torch.randn(h_v, device='cuda', dtype=torch.float32) * 0.1 - 1.0)
    dt_bias = torch.randn(h_v, device='cuda', dtype=torch.float32) * 0.1
    attn = MacaAttentionImpl(num_heads=attn_heads, head_size=head_dim, num_kv_heads=kv_heads, causal=True)

    # Identical initial states for eager vs graph
    conv_state_g = torch.randn((num_slots, conv_dim, width), device='cuda', dtype=torch.bfloat16)
    conv_state_e = conv_state_g.clone()
    rec_state_g = torch.randn((num_slots, h_v, k_dim, v_dim), device='cuda', dtype=torch.float32) * 0.1
    rec_state_e = rec_state_g.clone()
    k_cache_g = torch.randn((num_blocks, block_size, kv_heads, head_dim), device='cuda', dtype=torch.bfloat16) * 0.1
    v_cache_g = torch.randn_like(k_cache_g)
    k_cache_e = k_cache_g.clone()
    v_cache_e = v_cache_g.clone()
    untouched_conv_slot3 = conv_state_g[3].clone()
    untouched_rec_slot3 = rec_state_g[3].clone()

    # Static graph buffers
    x_buf = torch.empty((1, max_b, conv_dim), device='cuda', dtype=torch.bfloat16)
    z_buf = torch.empty((max_b, h_v, v_dim), device='cuda', dtype=torch.bfloat16)
    a_buf = torch.empty((1, max_b, h_v), device='cuda', dtype=torch.bfloat16)
    b_buf = torch.empty((1, max_b, h_v), device='cuda', dtype=torch.bfloat16)
    aq_buf = torch.empty((max_b, attn_heads, head_dim), device='cuda', dtype=torch.bfloat16)
    ak_buf = torch.empty((max_b, kv_heads, head_dim), device='cuda', dtype=torch.bfloat16)
    av_buf = torch.empty((max_b, kv_heads, head_dim), device='cuda', dtype=torch.bfloat16)

    state_ids_buf = torch.tensor([2, 0, -1, -1], device='cuda', dtype=torch.int64)
    block_offsets_buf = torch.tensor([[1, 2], [4, 5], [0, 0], [0, 0]], device='cuda', dtype=torch.int32)
    q_start_buf = torch.arange(max_b, device='cuda', dtype=torch.int32)
    q_lens_buf = torch.ones(max_b, device='cuda', dtype=torch.int32)
    kv_lens_buf = torch.tensor([10, 18, 1, 1], device='cuda', dtype=torch.int32)
    cu_q_buf = torch.arange(max_b + 1, device='cuda', dtype=torch.int32)
    cu_k_buf = torch.zeros(max_b + 1, device='cuda', dtype=torch.int32)
    cu_k_buf[1:] = kv_lens_buf.cumsum(0, dtype=torch.int32)

    def _run_step(x, z, a, b, aq, ak, av, cs, rs, kc, vc, sids, blks, qs, ql, kvl, cuq, cuk):
        attn_meta = MacaAttentionMetadata(
            is_decoding=True,
            block_offsets=blks,
            q_start_loc=qs,
            q_seqlens=ql,
            kv_seqlens=kvl,
            cu_seqlens_q=cuq,
            cu_seqlens_k=cuk,
            max_q_seqlen=1,
            max_kv_seqlen=32,
        )
        gmeta = SimpleNamespace(
            is_decoding=True,
            is_multi_token_decoding=False,
            cu_seqlens=cuq,
            q_seqlens=ql,
            has_initial_state=None,
            is_init=None,
            conv_state_indices=sids.to(torch.int32),
            origin_state_ids=sids,
            valid_state=sids >= 0,
            state_ids=sids.clamp(0),
            spec_conv_offsets=None,
            spec_state_offsets=None,
            cache_seqlens=None,
        )
        h = norm.forward(x, norm_w)
        h = conv.forward(h, conv_w, None, cs, gmeta, activation='silu')
        q_g, k_g, v_g = torch.split(h, [h_k * k_dim, h_k * k_dim, h_v * v_dim], dim=-1)
        q_g = q_g.unflatten(-1, (h_k, k_dim))
        k_g = k_g.unflatten(-1, (h_k, k_dim))
        v_g = v_g.unflatten(-1, (h_v, v_dim))
        gdn_out = gdn.forward(q_g, k_g, v_g, b, a, dt_bias, a_log_exp, rs, gmeta, h_v // h_k, True)
        gdn_out = gdn_norm.forward(gdn_out.reshape(-1, v_dim), gdn_norm_w, z.reshape(-1, v_dim))
        gdn_out = gdn_out.reshape(max_b, h_v, v_dim)
        attn_out = attn.forward(aq, ak, av, kc, vc, attn_meta)
        return gdn_out, attn_out

    # Prepare 5 decode step inputs
    steps = []
    for _ in range(5):
        steps.append((
            torch.randn_like(x_buf) * 0.3,
            torch.randn_like(z_buf) * 0.3,
            torch.randn_like(a_buf) * 0.3,
            torch.randn_like(b_buf) * 0.3,
            torch.randn_like(aq_buf) * 0.3,
            torch.randn_like(ak_buf) * 0.3,
            torch.randn_like(av_buf) * 0.3,
        ))

    # Step 0: warmup + graph capture (matches CUDASingleGraphRunner.capture contract)
    x_buf.copy_(steps[0][0])
    z_buf.copy_(steps[0][1])
    a_buf.copy_(steps[0][2])
    b_buf.copy_(steps[0][3])
    aq_buf.copy_(steps[0][4])
    ak_buf.copy_(steps[0][5])
    av_buf.copy_(steps[0][6])

    warmup_gdn, warmup_attn = _run_step(
        x_buf, z_buf, a_buf, b_buf, aq_buf, ak_buf, av_buf,
        conv_state_g, rec_state_g, k_cache_g, v_cache_g,
        state_ids_buf, block_offsets_buf, q_start_buf, q_lens_buf, kv_lens_buf, cu_q_buf, cu_k_buf,
    )
    torch.cuda.synchronize()

    # Capture graph on a dedicated stream (standard CUDAGraph pattern)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_gdn_buf, out_attn_buf = _run_step(
            x_buf, z_buf, a_buf, b_buf, aq_buf, ak_buf, av_buf,
            conv_state_g, rec_state_g, k_cache_g, v_cache_g,
            state_ids_buf, block_offsets_buf, q_start_buf, q_lens_buf, kv_lens_buf, cu_q_buf, cu_k_buf,
        )
    torch.cuda.synchronize()

    # Compare step 0 warmup output & state after capture against 1 eager step
    eager_gdn0, eager_attn0 = _run_step(
        steps[0][0], steps[0][1], steps[0][2], steps[0][3], steps[0][4], steps[0][5], steps[0][6],
        conv_state_e, rec_state_e, k_cache_e, v_cache_e,
        state_ids_buf, block_offsets_buf, q_start_buf, q_lens_buf, kv_lens_buf, cu_q_buf, cu_k_buf,
    )
    torch.testing.assert_close(warmup_gdn[:2], eager_gdn0[:2], atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(warmup_attn[:2], eager_attn0[:2], atol=1e-3, rtol=1e-3)
    # Critical check: capture did NOT double-update conv_state or rec_state!
    torch.testing.assert_close(conv_state_g[2], conv_state_e[2], atol=0.0, rtol=0.0)
    torch.testing.assert_close(rec_state_g[2], rec_state_e[2], atol=1e-5, rtol=1e-5)

    # Steps 1..4: replay graph and compare against eager
    for step_idx in range(1, 5):
        kv_lens_buf[:2] += 1
        cu_k_buf[1:] = kv_lens_buf.cumsum(0, dtype=torch.int32)
        x_buf.copy_(steps[step_idx][0])
        z_buf.copy_(steps[step_idx][1])
        a_buf.copy_(steps[step_idx][2])
        b_buf.copy_(steps[step_idx][3])
        aq_buf.copy_(steps[step_idx][4])
        ak_buf.copy_(steps[step_idx][5])
        av_buf.copy_(steps[step_idx][6])

        graph.replay()
        torch.cuda.synchronize()

        eg, ea = _run_step(
            steps[step_idx][0], steps[step_idx][1], steps[step_idx][2], steps[step_idx][3],
            steps[step_idx][4], steps[step_idx][5], steps[step_idx][6],
            conv_state_e, rec_state_e, k_cache_e, v_cache_e,
            state_ids_buf, block_offsets_buf, q_start_buf, q_lens_buf, kv_lens_buf, cu_q_buf, cu_k_buf,
        )
        torch.testing.assert_close(out_gdn_buf[:2], eg[:2], atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(out_attn_buf[:2], ea[:2], atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(conv_state_g[3], untouched_conv_slot3, atol=0.0, rtol=0.0)
        torch.testing.assert_close(rec_state_g[3], untouched_rec_slot3, atol=0.0, rtol=0.0)
