# Copyright (c) OpenMMLab. All rights reserved.
"""Parameterized Hopper CuTe two-phase Self-MUDD router kernel (router5)."""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.runtime import make_ptr

from .hopper_dsl import ADD, DEFAULT_EPS, HIDDEN_DIM, PRED_GROUPS, max_fp32

ROUTER5_CONFIGS = frozenset({
    (512, 1),
    (512, 2),
    (512, 4),
    (512, 8),
    (256, 1),
    (256, 2),
    (256, 4),
    (128, 1),
    (128, 2),
})

_ROUTER5_COMPILED: dict[tuple[int, int, int, int], object] = {}


def make_router5(S: int, R: int, threads: int = 512, BM: int = 4):
    """Build a compiled-ready CuTe launch wrapper for ``(threads, BM)``."""
    if (threads, BM) not in ROUTER5_CONFIGS:
        raise ValueError(f'Unsupported router5 config (threads={threads}, BM={BM}).')
    vec = 8
    nvec = HIDDEN_DIM // (threads * vec)
    warps = threads // 32
    W = S * R
    slots = BM * (W + 1)
    tasks = BM * W
    rounds = (tasks + warps - 1) // warps
    stasks = BM * R
    srounds = (stasks + warps - 1) // warps
    smem_bytes = slots * warps * PRED_GROUPS * 4 + BM * W * 8 + W * W * 4 + 256

    @cute.kernel
    def kernel(
        current_tensor: cute.Tensor,
        mGr: cute.Tensor,
        router_w1: cute.Tensor,
        router_w2: cute.Tensor,
        static_weight: cute.Tensor,
        output_tensor: cute.Tensor,
        view: cute.Layout,
        tl_shape: cute.Shape,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        blk, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * PRED_GROUPS)), byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=16 * vec)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)

        # ---- router gamma row (shared by every row of the CTA)
        tSgr = thr.partition_S(cute.local_tile(mGr, tl_shape, (0, 0)))
        frgr = cute.make_fragment_like(tSgr)
        cute.copy(catom, tSgr, frgr)
        gr = frgr.load().to(Float32)
        for _i in range((W * W + threads - 1) // threads):
            _idx = _i * threads + tidx
            if _idx < W * W:
                sW2[_idx] = router_w2[_idx].to(Float32)

        # ---- per-row current load and squared sum partials
        xcs = []
        for m in cutlass.range_constexpr(BM):
            tX = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + m, 0)))
            fr = cute.make_fragment_like(tX)
            cute.copy(catom, tX, fr)
            xc = fr.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD,
                threads_in_group=4,
            )
            sRed[m, warp * 8 + lane // 4] = pval
            xcs.append(xc)
        cute.arch.barrier()

        # ---- per-row inverse (redundant per warp) and BF16 router norm
        nfs = []
        for m in cutlass.range_constexpr(BM):
            v = Float32(0.0)
            for _q in range(warps * PRED_GROUPS // 32):
                v = v + sRed[m, lane + _q * 32]
            invc = cute.math.rsqrt(
                cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                fastmath=True,
            )
            nfs.append((xcs[m] * invc * gr).to(BFloat16).to(Float32))

        # ---- W1: one 16 B fragment per channel feeds every row's dot
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom, tSw, frw)
            wv = frw.load().to(Float32)
            for m in cutlass.range_constexpr(BM):
                pval = cute.arch.warp_reduction(
                    (nfs[m] * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                    ADD,
                    threads_in_group=4,
                )
                sRed[BM + m * W + w, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- BF16 -> GELU -> BF16 per (row, channel)
        for rd in cutlass.range_constexpr(rounds):
            t = rd * warps + warp
            if t < tasks:
                m = t // W
                ch = t % W
                v = Float32(0.0)
                for _q in range(warps * PRED_GROUPS // 32):
                    v = v + sRed[BM + m * W + ch, lane + _q * 32]
                h1 = cute.arch.warp_reduction(v, ADD, threads_in_group=32).to(BFloat16).to(Float32)
                sH[m, ch] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(BFloat16).to(Float32)
        cute.arch.barrier()

        # ---- W2 dot per (row, output channel): BF16 + static FP32
        for rd in cutlass.range_constexpr(rounds):
            t = rd * warps + warp
            if t < tasks:
                m = t // W
                w2 = t % W
                hv = Float32(0.0)
                if lane < W:
                    hv = sH[m, lane]
                w2v = Float32(0.0)
                if lane < W:
                    w2v = sW2[w2 * W + lane]
                shared_scores[m, w2] = (
                    cute.arch.warp_reduction(hv * w2v, ADD, threads_in_group=32).to(BFloat16).to(Float32)
                    + static_weight[w2].to(Float32)
                )
        cute.arch.barrier()

        # ---- softmax per (row, role); probabilities to global FP32 [M, W]
        for rd in cutlass.range_constexpr(srounds):
            t = rd * warps + warp
            if t < stasks:
                m = t // R
                role = t % R
                lmax = shared_scores[m, role * S]
                if cutlass.const_expr(S > 1):
                    lmax = max_fp32(lmax, shared_scores[m, role * S + 1])
                if cutlass.const_expr(S > 2):
                    lmax = max_fp32(lmax, shared_scores[m, role * S + 2])
                if cutlass.const_expr(S > 3):
                    lmax = max_fp32(lmax, shared_scores[m, role * S + 3])
                if cutlass.const_expr(S > 4):
                    lmax = max_fp32(lmax, shared_scores[m, role * S + 4])
                p0 = cute.math.exp(shared_scores[m, role * S] - lmax)
                p1 = Float32(0.0)
                p2 = Float32(0.0)
                p3 = Float32(0.0)
                p4 = Float32(0.0)
                if cutlass.const_expr(S > 1):
                    p1 = cute.math.exp(shared_scores[m, role * S + 1] - lmax)
                if cutlass.const_expr(S > 2):
                    p2 = cute.math.exp(shared_scores[m, role * S + 2] - lmax)
                if cutlass.const_expr(S > 3):
                    p3 = cute.math.exp(shared_scores[m, role * S + 3] - lmax)
                if cutlass.const_expr(S > 4):
                    p4 = cute.math.exp(shared_scores[m, role * S + 4] - lmax)
                tot = p0
                if cutlass.const_expr(S > 1):
                    tot = tot + p1
                if cutlass.const_expr(S > 2):
                    tot = tot + p2
                if cutlass.const_expr(S > 3):
                    tot = tot + p3
                if cutlass.const_expr(S > 4):
                    tot = tot + p4
                base = (blk * BM + m) * W + role * S
                if cutlass.const_expr(S == 2):
                    output_tensor[base] = Float32(p0 / tot).to(BFloat16).to(Float32)
                else:
                    output_tensor[base] = p0 / tot
                if cutlass.const_expr(S > 1):
                    if cutlass.const_expr(S == 2):
                        output_tensor[base + 1] = Float32(p1 / tot).to(BFloat16).to(Float32)
                    else:
                        output_tensor[base + 1] = p1 / tot
                if cutlass.const_expr(S > 2):
                    output_tensor[base + 2] = p2 / tot
                if cutlass.const_expr(S > 3):
                    output_tensor[base + 3] = p3 / tot
                if cutlass.const_expr(S > 4):
                    output_tensor[base + 4] = p4 / tot

    @cute.jit
    def launch(
        curp: cute.Pointer,
        grp: cute.Pointer,
        w1p: cute.Pointer,
        w2p: cute.Pointer,
        stp: cute.Pointer,
        outp: cute.Pointer,
        M: Int32,
        stream,
    ):
        view = cute.make_layout(((threads, 1), (vec, nvec)), stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, HIDDEN_DIM)
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,)))
        output_tensor = cute.make_tensor(outp, cute.make_layout((M * W,)))
        kernel(current_tensor, mGr, router_w1, router_w2, static_weight, output_tensor, view, tl_shape).launch(
            grid=(M // BM, 1, 1),
            block=(threads, 1, 1),
            smem=smem_bytes,
            stream=stream,
        )

    return launch


def get_router5(S: int, R: int, threads: int = 512, BM: int = 4):
    """Compile and cache the parameterized router5 kernel."""
    key = (S, R, threads, BM)
    compiled = _ROUTER5_COMPILED.get(key)
    if compiled is None:
        from cuda.bindings.driver import CUstream

        launch = make_router5(S, R, threads, BM)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        ptr_f = make_ptr(Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        compiled = cute.compile(launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_f, Int32(1), stream)
        _ROUTER5_COMPILED[key] = compiled
    return compiled
