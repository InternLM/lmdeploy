# Copyright (c) OpenMMLab. All rights reserved.
"""Exact target-row comparisons, not approximate kernel/reference tests."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.fixture(autouse=True)
def policy():
    from lmdeploy.pytorch.backends.cuda.batch_invariant import apply_batch_invariant_policy
    from lmdeploy.pytorch.config import BackendConfig
    apply_batch_invariant_policy(BackendConfig(enable_batch_invariant=True), validate_device=True)
    torch.manual_seed(4666)


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('rows', [2, 8, 32, 33, 64, 65, 128])
@torch.inference_mode()
def test_mhc_batch_rows(rows):
    from lmdeploy.pytorch.nn.hc_prepost import HcPrePost
    op = HcPrePost(4, avoid_gemv=True)
    x = torch.randn(1, rows, 4, 4096, device='cuda', dtype=torch.bfloat16)
    weight = torch.randn(24, 16384, device='cuda') * .03
    projection = op.prepare_projection_weight(weight)
    scale = torch.randn(3, device='cuda')
    base = torch.randn(24, device='cuda')
    norm = torch.randn(4096, device='cuda', dtype=torch.bfloat16)

    def run(x):
        return op.pre(x, weight, scale, base, 1e-6, norm_weight=norm, projection_weight=projection)

    batched = run(x)
    for pos in (0, rows // 2, rows - 1):
        single = run(x[:, pos:pos + 1].contiguous())
        for a, b in zip(batched, single):
            exact(a[:, pos:pos + 1], b)


@pytest.mark.parametrize('rows', [2, 33, 129])
@torch.inference_mode()
def test_glm_noaux_router_batch_and_ties(rows):
    from lmdeploy.pytorch.kernels.cuda.moe.route_noaux_tc import fused_noaux_tc_routing
    x = torch.randn(rows, 288, device='cuda')
    x[0].zero_()
    bias = torch.zeros(288, device='cuda')
    weights, ids = fused_noaux_tc_routing(x, bias, num_experts=288, n_group=1, topk_group=1,
                                        routed_scaling_factor=1.0)
    exact(ids[0], torch.arange(8, device='cuda'))
    for pos in (0, rows - 1):
        w, i = fused_noaux_tc_routing(x[pos:pos + 1], bias, num_experts=288, n_group=1, topk_group=1,
                                     routed_scaling_factor=1.0)
        exact(w[0], weights[pos])
        exact(i[0], ids[pos])


@pytest.mark.parametrize('rows', [2, 8, 65])
@torch.inference_mode()
def test_sparse_mla_batch_rows(rows):
    from lmdeploy.pytorch.backends.cuda.attention.sparse_mla import FlashMLASparseImpl
    op = FlashMLASparseImpl(mla_index_topk=128, num_heads=64, head_size=512, v_head_size=512,
                           num_kv_heads=1, scale=512**-.5, use_fa3=False)
    kv = torch.randn(256, 1, 512, device='cuda', dtype=torch.bfloat16)
    q = torch.randn(rows, 64, 512, device='cuda', dtype=torch.bfloat16)
    ids = torch.arange(128, device='cuda', dtype=torch.int32).expand(rows, 1, -1).contiguous()
    batched = op._flash_mla_sparse_forward(q, kv, ids)
    for pos in (0, rows - 1):
        exact(op._flash_mla_sparse_forward(q[pos:pos + 1], kv, ids[pos:pos + 1]), batched[pos:pos + 1])


@pytest.mark.parametrize('rows', [2, 1025, 1153])
@torch.inference_mode()
def test_bf16_moe_batch_rows(rows):
    from lmdeploy.pytorch.kernels.cuda.moe.fused_moe import fused_moe
    experts, hidden, ffn, topk = 288, 512, 256, 8
    x = torch.randn(rows, hidden, device='cuda', dtype=torch.bfloat16) / 8
    w1 = torch.randn(experts, 2 * ffn, hidden, device='cuda', dtype=torch.bfloat16) / 32
    w2 = torch.randn(experts, hidden, ffn, device='cuda', dtype=torch.bfloat16) / 16
    ids = torch.randint(experts, (rows, topk), device='cuda')
    weights = torch.rand(rows, topk, device='cuda')
    weights /= weights.sum(-1, keepdim=True)

    def run(x, ids, weights):
        return fused_moe(x, w1, w2, weights, ids, topk=topk, output_scale=2.5, fp32_acc=True)

    batched = run(x, ids, weights)
    for pos in (0, rows - 1):
        exact(run(x[pos:pos + 1], ids[pos:pos + 1], weights[pos:pos + 1]), batched[pos:pos + 1])


@pytest.mark.parametrize('length', [63, 64, 65, 129])
@torch.inference_mode()
def test_indexed_kda_prefill_batch_and_state(length):
    from lmdeploy.pytorch.kernels.cuda.indexed_chunk_gated_delta import indexed_chunk_kda
    heads, width = 2, 128
    lengths = [length, 67, 131]
    tensors = [torch.randn(1, sum(lengths), heads, width, device='cuda', dtype=torch.bfloat16) / 8
               for _ in range(4)]
    beta = torch.randn(1, sum(lengths), heads, device='cuda', dtype=torch.bfloat16)
    initial = torch.randn(8, heads, width, width, device='cuda') / 16
    alog = torch.zeros(heads, device='cuda')
    bias = torch.randn(heads * width, device='cuda')

    def run(values, beta, lens, src, dst):
        pool = initial.clone()
        chunks = [(i, j) for i, n in enumerate(lens) for j in range((n + 63) // 64)]
        q = torch.tensor(lens, device='cuda', dtype=torch.int32)
        c = (q + 63) // 64
        out = indexed_chunk_kda(*values, beta, pool, torch.tensor(src, device='cuda'),
                                torch.tensor(dst, device='cuda'), A_log=alog, dt_bias=bias,
                                use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                                use_beta_sigmoid_in_kernel=True, safe_gate=True, lower_bound=-5.,
                                state_v_first=True, cu_seqlens=torch.cat((q.new_zeros(1), q.cumsum(0))),
                                chunk_indices=torch.tensor(chunks, device='cuda', dtype=torch.int32),
                                chunk_offsets=torch.cat((c.new_zeros(1), c.cumsum(0))))
        return out, pool

    batched, states = run(tensors, beta, lengths, [3, 1, 5], [6, 4, 2])
    single, state = run([x[:, :length].contiguous() for x in tensors], beta[:, :length].contiguous(),
                        [length], [3], [6])
    exact(single, batched[:, :length])
    exact(state[6], states[6])
    exact(states[[0, 1, 3, 5, 7]], initial[[0, 1, 3, 5, 7]])


@pytest.mark.parametrize('width', [1, 4, 6])
@torch.inference_mode()
def test_kda_decode_batch_state_ids(width):
    from types import SimpleNamespace

    from lmdeploy.pytorch.backends.cuda.kda import CudaKdaImpl
    impl = CudaKdaImpl(indexed_state=True)
    batch, heads = 4, 8
    channels, units = 3 * heads * 128, 40
    mixed = torch.randn(1, batch * width, channels, device='cuda', dtype=torch.bfloat16) / 8
    gate = torch.randn(1, batch * width, heads * 128, device='cuda', dtype=torch.bfloat16)
    beta = torch.randn(1, batch * width, heads, device='cuda', dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device='cuda') / 8
    alog, bias = torch.zeros(heads, device='cuda'), torch.randn(heads * 128, device='cuda')
    initial_state = torch.randn(units, heads, 128, 128, device='cuda') / 16
    initial_conv = torch.randn(units, channels, 3, device='cuda', dtype=torch.bfloat16) / 16
    src = torch.tensor([9, 2, 7, -1], device='cuda')
    dst = torch.arange(10, 10 + batch * width, device='cuda').reshape(batch, width)
    dst[-1].fill_(-1)

    def run(x, g, b, source, destination):
        conv, state = initial_conv.clone(), initial_state.clone()
        meta = SimpleNamespace(is_decoding=True,
                               ssm_state_meta=SimpleNamespace(input_state_ids=source, output_state_ids=destination))
        output = impl.forward(x, g, b, weight, None, alog, bias, conv, state, meta, heads, 128, -5.)
        return output, conv, state

    out, conv, state = run(mixed, gate, beta, src, dst)
    for pos in (0, 2):
        sl = slice(pos * width, (pos + 1) * width)
        single, single_conv, single_state = run(
            mixed[:, sl], gate[:, sl], beta[:, sl], src[pos:pos + 1], dst[pos:pos + 1])
        exact(single, out[:, sl])
        exact(single_conv[dst[pos]], conv[dst[pos]])
        exact(single_state[dst[pos]], state[dst[pos]])
    exact(conv[:10], initial_conv[:10])
    exact(state[:10], initial_state[:10])


@pytest.mark.parametrize('mode', ['extend', 'decode'])
@torch.inference_mode()
def test_kpool_compression_batch_rows(mode):
    from lmdeploy.pytorch.kernels.cuda.kpool import compress_kpool
    keys = torch.randn(65, 4, 128, device='cuda', dtype=torch.bfloat16)
    scores = torch.randn_like(keys)
    ape = torch.randn(4, 128, device='cuda', dtype=torch.bfloat16)
    out, scale = compress_kpool(keys, scores, ape, mode=mode, round_scale=False)
    for pos in (0, 32, 64):
        one, one_scale = compress_kpool(keys[pos:pos + 1], scores[pos:pos + 1], ape, mode=mode, round_scale=False)
        exact(one.view(torch.uint8), out[pos:pos + 1].view(torch.uint8))
        exact(one_scale, scale[pos:pos + 1])


@torch.inference_mode()
def test_ported_softmax_topk_and_padded_gate():
    from lmdeploy.pytorch.backends.cuda.moe.topk import CudaSoftmaxTopKImpl
    from lmdeploy.pytorch.model_inputs import BuildModelContext
    from lmdeploy.pytorch.models.patch import build_model_context
    from lmdeploy.pytorch.models.qwen3_5_moe import Qwen3_5MoeSharedExpertGate
    op = CudaSoftmaxTopKImpl(8)
    x = torch.zeros(9, 256, device='cuda')
    weights, ids = op.forward(x)
    one_w, one_i = op.forward(x[:1])
    exact(ids, one_i.expand_as(ids))
    exact(weights, one_w.expand_as(weights))
    assert (ids[:, 1:] > ids[:, :-1]).all()
    with build_model_context(BuildModelContext(enable_batch_invariant=True)):
        gate = Qwen3_5MoeSharedExpertGate(512, device='cuda', dtype=torch.bfloat16)
    weight = torch.randn(1, 512, device='cuda', dtype=torch.bfloat16) / 16
    gate.weight_loader(gate.weight, weight)
    exact(gate.weight[1:], torch.zeros_like(gate.weight[1:]))
    hidden = torch.randn(8, 512, device='cuda', dtype=torch.bfloat16)
    batch = gate(hidden)
    for i in (0, 4, 7):
        exact(batch[i:i + 1], gate(hidden[i:i + 1]))


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_kpool_head_gate_batch_rows_and_graph(dtype):
    from lmdeploy.pytorch.kernels.cuda.kpool import project_kpool_head_gate
    weight = torch.randn(32, 4096, device='cuda', dtype=torch.bfloat16).float() / 64
    target = torch.randn(1, 1, 4096, device='cuda', dtype=dtype)
    reference = project_kpool_head_gate(target, weight)
    gold = (target.double() @ weight.double().T).float()
    torch.testing.assert_close(reference, gold, rtol=2e-5, atol=2e-5)
    for rows in (1, 2, 6, 12, 24, 48, 192, 2048):
        hidden = torch.randn(1, rows, 4096, device='cuda', dtype=dtype)
        positions = sorted({0, rows // 2, rows - 1})
        hidden[:, positions] = target
        output = project_kpool_head_gate(hidden, weight)
        exact(output[:, positions], reference.expand(1, len(positions), 32))
    hidden = torch.randn(1, 12, 4096, device='cuda', dtype=dtype)
    # Capture once, then change the live input to test replay rather than capture.
    project_kpool_head_gate(hidden, weight)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = project_kpool_head_gate(hidden, weight)
    hidden[:, 5:6].copy_(target)
    graph.replay()
    exact(output[:, 5:6], reference)


@pytest.mark.parametrize('rows', [127, 128, 129, 192, 2048])
def test_grouped_mhc_preserves_original_projection(rows):
    from lmdeploy.pytorch.kernels.cuda.dsv4.hc_pre_fused import (
        _hc_project_partial_kernel,
        _hc_project_reduce_kernel,
        hc_project_mixes,
    )
    x = torch.randn(rows, 16384, device='cuda')
    weight = torch.randn(16384, 24, device='cuda')
    partials = x.new_empty((rows, 128, 32))
    expected = x.new_empty((rows, 24))
    _hc_project_partial_kernel[(rows, 128)](x, weight, partials, num_warps=1)
    _hc_project_reduce_kernel[(rows,)](partials, expected, num_warps=1, enable_fp_fusion=False)
    exact(hc_project_mixes(x, weight), expected)


@pytest.mark.parametrize('rows', [6, 192, 255, 256, 257, 384, 2048])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_kpool_gate_output_tiling_preserves_reference(rows, dtype):
    import triton

    from lmdeploy.pytorch.kernels.cuda.kpool import _project_kpool_head_gate_kernel, project_kpool_head_gate
    x = torch.randn(rows, 4096, device='cuda', dtype=dtype)
    weight = torch.randn(32, 4096, device='cuda')
    expected = torch.empty(rows, 32, device='cuda')
    _project_kpool_head_gate_kernel[(triton.cdiv(rows, 16), 1)](
        x, weight, expected, rows, 32, 4096, 16, 32, num_warps=4, num_stages=1)
    legacy = torch.empty_like(expected)
    bm = 4 if rows <= 256 else 16
    _project_kpool_head_gate_kernel[(triton.cdiv(rows, bm), 4)](
        x, weight, legacy, rows, 32, 4096, bm, 8, num_warps=1, num_stages=3)
    exact(legacy, expected)
    # The public fixed pairwise tree intentionally has a different FP32 association.
    actual = project_kpool_head_gate(x, weight)
    gold = x.double() @ weight.double().T
    norm = x.double().abs() @ weight.double().abs().T
    assert ((actual.double() - gold).abs() <= 8 * torch.finfo(torch.float32).eps * norm + 1e-7).all()


@pytest.mark.parametrize('rows', [128, 129, 2048])
def test_grouped_mhc_mutable_graph_reference(rows):
    from lmdeploy.pytorch.kernels.cuda.dsv4.hc_pre_fused import (
        _hc_project_partial_kernel,
        _hc_project_reduce_kernel,
        hc_project_mixes,
    )
    x = torch.randn(rows, 16384, device='cuda')
    weight = torch.randn(16384, 24, device='cuda')
    partials = x.new_empty((rows, 128, 32))
    expected = x.new_empty((rows, 24))
    hc_project_mixes(x, weight)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            output = hc_project_mixes(x, weight)
        for _ in range(3):
            x.normal_()
            weight.normal_()
            graph.replay()
            _hc_project_partial_kernel[(rows, 128)](x, weight, partials, num_warps=1)
            _hc_project_reduce_kernel[(rows,)](partials, expected, num_warps=1, enable_fp_fusion=False)
            assert torch.equal(output.view(torch.uint8), expected.view(torch.uint8))
    finally:
        graph.reset()


@pytest.mark.parametrize('rows', [255, 256, 257, 384, 2048])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_kpool_gate_dispatch_mutable_graph(rows, dtype):
    from lmdeploy.pytorch.kernels.cuda.kpool import project_kpool_head_gate
    hidden = torch.randn(rows, 4096, device='cuda', dtype=dtype)
    weight = torch.randn(32, 4096, device='cuda')
    project_kpool_head_gate(hidden, weight)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            output = project_kpool_head_gate(hidden, weight)
        for _ in range(3):
            hidden.normal_()
            weight.normal_()
            target = torch.randn(1, 4096, device='cuda', dtype=dtype)
            positions = [0, rows // 2, rows - 1]
            hidden[positions] = target
            graph.replay()
            eager = project_kpool_head_gate(hidden, weight)
            assert torch.equal(output.view(torch.uint8), eager.view(torch.uint8))
            gold = hidden.double() @ weight.double().T
            norm = hidden.double().abs() @ weight.double().abs().T
            assert ((output.double() - gold).abs() <= 8 * torch.finfo(torch.float32).eps * norm + 1e-7).all()
            single = project_kpool_head_gate(target, weight)
            assert torch.equal(output[positions].view(torch.uint8), single.expand(3, -1).contiguous().view(torch.uint8))
    finally:
        graph.reset()


@pytest.mark.parametrize('rows', [65, 192, 384, 2048])
def test_large_hc_scale_uses_fixed_original_tree(rows):
    from lmdeploy.pytorch.backends.cuda.hc_prepost import TritonHCPrePostImpl
    from lmdeploy.pytorch.nn.norm import rms_scale
    x = torch.randn(1, rows, 16384, device='cuda')
    mixes = torch.randn(1, rows, 24, device='cuda')
    op = TritonHCPrePostImpl(4, 20, 1e-6)
    actual = op.try_scale_mixes(mixes, x, 1e-6)
    assert actual is not None
    expected = rms_scale(mixes, x, eps=1e-6)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
