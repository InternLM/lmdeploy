# Copyright (c) OpenMMLab. All rights reserved.
"""Row offsets past int32 in the MoE kernels.

In a tensor with ``WIDE`` columns, row ``ROWS - 1`` starts 2**31 elements from
the base pointer.
"""

import pytest
import torch

ROWS, WIDE, NARROW = 2**18 + 1, 2**13, 128


def _require_gpu(free_gib: int, min_capability: int = 8):
    if not torch.cuda.is_available():
        pytest.skip('CUDA is required')
    if torch.cuda.get_device_capability()[0] < min_capability:
        pytest.skip(f'requires compute capability {min_capability}+')
    # Return what earlier cases left in the caching allocator before asking the driver.
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < free_gib * 2**30:
        pytest.skip(f'requires {free_gib} GiB free GPU memory')


def _ones(*shape, dtype=torch.float32):
    return torch.ones(shape, dtype=dtype, device='cuda')


def _int32(*values):
    return torch.tensor(values, dtype=torch.int32, device='cuda')


# Every launcher below uses one expert whose weights are all 1, so a route whose
# activations are all 1 must produce `in_features` in every output column.
def _fused_moe(a, c, sorted_idx, exp_start, exp_end):
    from lmdeploy.pytorch.kernels.cuda.moe.fused_moe import fused_moe_kernel_launcher
    w = _ones(1, c.size(1), a.size(1), dtype=a.dtype)
    fused_moe_kernel_launcher(a, w, c, sorted_idx, exp_start, exp_end, num_tokens=1)


def _fused_moe_compact(a, c, sorted_idx, exp_start, exp_end):
    from lmdeploy.pytorch.kernels.cuda.moe.fused_moe import fused_moe_compact_kernel_launcher
    w = _ones(1, c.size(1), a.size(1), dtype=a.dtype)
    fused_moe_compact_kernel_launcher(a, w, c, sorted_idx, exp_end, _int32(1), _int32(0), exp_start, block_n=128)


def _w8a8(a, c, sorted_idx, exp_start, exp_end):
    from lmdeploy.pytorch.kernels.cuda.moe.w8a8 import fused_moe_w8a8_kernel_launcher
    w = _ones(1, c.size(1), a.size(1), dtype=torch.int8)
    fused_moe_w8a8_kernel_launcher(a, _ones(a.size(0)), w, _ones(1, c.size(1)), c, sorted_idx, exp_start, exp_end,
                                   num_tokens=1)


def _blocked_fp8_weights(a, c):
    w = _ones(1, c.size(1), a.size(1), dtype=torch.float8_e4m3fn)
    a_scale = _ones(a.size(0), a.size(1) // 128)
    w_scale = _ones(1, c.size(1) // 128, a.size(1) // 128)
    return a_scale, w, w_scale


def _blocked_fp8(a, c, sorted_idx, exp_start, exp_end):
    from lmdeploy.pytorch.kernels.cuda.moe.blocked_fp8 import fused_moe_blocked_fp8_kernel_launcher
    a_scale, w, w_scale = _blocked_fp8_weights(a, c)
    fused_moe_blocked_fp8_kernel_launcher(a, a_scale, w, w_scale, c, sorted_idx, exp_start, exp_end, num_tokens=1)


def _blocked_fp8_compact(a, c, sorted_idx, exp_start, exp_end):
    from lmdeploy.pytorch.kernels.cuda.moe.blocked_fp8 import fused_moe_blocked_fp8_compact_kernel_launcher
    a_scale, w, w_scale = _blocked_fp8_weights(a, c)
    fused_moe_blocked_fp8_compact_kernel_launcher(a, a_scale, w, w_scale, c, sorted_idx, exp_end, _int32(1),
                                                  _int32(0), exp_start)


def _v4_fp4(a, c, sorted_idx, exp_start, exp_end):
    from lmdeploy.pytorch.kernels.cuda.moe.v4_fp4 import fused_moe_v4_fp4_kernel_launcher

    # Two packed FP4 codes per byte, code 2 is 1.0.
    w = torch.full((1, c.size(1), a.size(1) // 2), 0x22, dtype=torch.int8, device='cuda')
    w_scale = _ones(1, c.size(1), a.size(1) // 32)
    fused_moe_v4_fp4_kernel_launcher(a, _ones(a.size(0), a.size(1) // 128), w, w_scale, c, sorted_idx, exp_start,
                                     exp_end, num_tokens=1)


def _w4a16_weights(a, c):
    # Eight offset-binary INT4 codes per word, code 9 is 1.
    w = torch.full((1, c.size(1), a.size(1) // 8), 0x99999999 - 2**32, dtype=torch.int32, device='cuda')
    w_scale = _ones(1, c.size(1), a.size(1) // 32, dtype=torch.bfloat16)
    return w, w_scale


def _w4a16(a, c, sorted_idx, exp_start, exp_end):
    from lmdeploy.pytorch.kernels.cuda.compressed_tensors_w4a16 import fused_moe_w4a16_kernel_launcher
    w, w_scale = _w4a16_weights(a, c)
    fused_moe_w4a16_kernel_launcher(a, w, w_scale, c, sorted_idx, exp_start, exp_end, num_tokens=1)


def _w4a16_compact(a, c, sorted_idx, exp_start, exp_end):
    from lmdeploy.pytorch.kernels.cuda.compressed_tensors_w4a16 import fused_moe_w4a16_kernel_launcher
    w, w_scale = _w4a16_weights(a, c)
    fused_moe_w4a16_kernel_launcher(a, w, w_scale, c, sorted_idx, exp_start, exp_end, num_tokens=1,
                                    block_end=_int32(1), block_expert_ids=_int32(0), block_offsets=exp_start)


def _w4a16_route(a, c, sorted_idx, exp_start, exp_end):
    from lmdeploy.pytorch.kernels.cuda.compressed_tensors_w4a16 import fused_moe_w4a16_route_launcher
    w, w_scale = _w4a16_weights(a, c)
    route_expert_ids = torch.full_like(sorted_idx, -1)
    route_expert_ids[-1] = 0
    fused_moe_w4a16_route_launcher(a, w, w_scale, c, route_expert_ids, top_k=1, reindex_a=True)


@pytest.mark.parametrize(('in_features', 'out_features'), [(WIDE, NARROW), (NARROW, WIDE)], ids=['read', 'write'])
@pytest.mark.parametrize(('launch', 'dtype', 'min_capability'), [
    (_fused_moe, torch.float16, 8),
    (_fused_moe_compact, torch.float16, 9),
    (_w8a8, torch.int8, 8),
    (_blocked_fp8, torch.float8_e4m3fn, 9),
    (_blocked_fp8_compact, torch.float8_e4m3fn, 9),
    (_v4_fp4, torch.float8_e4m3fn, 9),
    (_w4a16, torch.float16, 8),
    (_w4a16_compact, torch.float16, 8),
    (_w4a16_route, torch.float16, 8),
])
@torch.inference_mode()
def test_moe_gemm_row_offset_above_int32(launch, dtype, min_capability, in_features, out_features):
    _require_gpu(6, min_capability)
    a = torch.zeros((ROWS, in_features), dtype=dtype, device='cuda')
    a[-1] = 1
    c = torch.zeros((ROWS, out_features), dtype=torch.float16, device='cuda')
    # The only route of the only expert is the last row.
    sorted_idx = torch.arange(ROWS, dtype=torch.int32, device='cuda')

    launch(a, c, sorted_idx, _int32(ROWS - 1), _int32(ROWS))

    assert torch.equal(c[-1], torch.full_like(c[-1], in_features))


@torch.inference_mode()
def test_fused_moe_forward_above_int32():
    from lmdeploy.pytorch.kernels.cuda.moe.fused_moe import fused_moe

    # The gate/up buffer (num_tokens * topk, 2 * intermediate) passes 2**31 elements.
    _require_gpu(8)
    num_tokens, hidden, intermediate = 2**14 + 64, 128, 2**15
    # Only `topk` of the experts are local. A large `num_experts` keeps the average number of routes per expert
    # below 32, so `fused_moe` uses the sorted kernels: the compact ones ask for more shared memory than SM120
    # has at this number of tokens.
    topk, num_experts = 2, 2048
    torch.manual_seed(0)
    x = torch.randint(0, 2, (num_tokens, hidden), device='cuda').half()
    w1 = torch.randint(-1, 2, (topk, 2 * intermediate, hidden), device='cuda').half()
    w2 = torch.randint(-1, 2, (topk, hidden, intermediate), device='cuda').half() / 64
    topk_ids = torch.arange(topk, device='cuda').repeat(num_tokens, 1)
    topk_weights = torch.full(topk_ids.shape, 0.5, device='cuda')

    def forward(x, topk_weights, topk_ids):
        return fused_moe(x, w1, w2, topk_weights, topk_ids, topk, num_experts=num_experts)

    out = forward(x, topk_weights, topk_ids)

    chunks = zip(x.split(4096), topk_weights.split(4096), topk_ids.split(4096))
    expected = torch.cat([forward(*chunk) for chunk in chunks])
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)


@torch.inference_mode()
def test_per_token_quant_row_offset_above_int32():
    from lmdeploy.pytorch.kernels.cuda.w8a8_triton_kernels import per_token_quant_int8

    _require_gpu(8)
    x = torch.zeros((ROWS, WIDE), dtype=torch.float16, device='cuda')
    x[-1] = 1

    x_q, _ = per_token_quant_int8(x, 1e-7)

    assert torch.equal(x_q[-1], torch.full_like(x_q[-1], 127))
