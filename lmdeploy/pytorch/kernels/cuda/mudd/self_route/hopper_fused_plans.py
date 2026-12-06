# Copyright (c) OpenMMLab. All rights reserved.
"""Mid-size (``M <= 512``) fused Hopper BF16 Self-MUDD CuTe kernels."""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.runtime import make_ptr

from .hopper_dsl import ADD, DEFAULT_EPS, HIDDEN_DIM, PRED_GROUPS, max_fp32

_PRED_SMALL = frozenset({(2, 4), (3, 4), (5, 4)})
_PRED_M512 = frozenset({(5, 4), (5, 1)})
_WIN_M512 = frozenset({(4, 4)})
_FUSED9_COMPILED = {}
_PRED4N_COMPILED = {}
_winner_COMPILED = {}
_lean5_kernels_COMPILED = {}


def _make_fused9(S, R, threads=512, *, prefetch=False):
    """One kernel per row; v1 arithmetic, warp-distributed final reductions.

    cache=True keeps W1 (streamed once per CTA) out of L1 and pins the reused gamma/gain rows with evict-last
    (`wiki/techniques/cache-policy.md`). w1_f32=True reads a prepare()-time FP32 copy of router_w1 (BF16->FP32 is exact,
    so the dot is unchanged) instead of converting 8 BF16 per channel per thread.
    """
    vec = 8 if threads <= 512 else 4
    nvec = HIDDEN_DIM // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + R
    slots = nr + W
    rounds = (W + warps - 1) // warps
    # The smem allocator rounds every buffer up to 16 B; pad the inverse slot array
    # to a 16 B multiple and keep 256 B of headroom so the launch never under-requests.
    inv_slots = ((S + R + 1 + 3) // 4) * 4
    smem_bytes = warps * slots * 4 + (3 * W + W * W) * 4 + inv_slots * 4 + 256

    @cute.kernel
    def kernel(history_0: cute.Tensor, history_1: cute.Tensor, history_2: cute.Tensor, history_3: cute.Tensor,
               current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, source_gain: cute.Tensor, post_gain: cute.Tensor,
               output_0: cute.Tensor, output_1: cute.Tensor, output_2: cute.Tensor, output_3: cute.Tensor,
               view: cute.Layout, tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((warps, slots)), byte_alignment=4)
        sInv = smem.allocate_tensor(Float32, cute.make_layout((inv_slots,)), byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_probs = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
        gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                     num_bits_per_copy=16 * vec)
        _catom_g = catom
        catom_r = catom
        catom_w1 = catom
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        tiled_a = cute.make_tiled_copy(gasync, view, tl_shape)
        _thra = tiled_a.get_slice(tidx)

        if cutlass.const_expr(prefetch):
            # ---- row-independent statics first: one 16 B LDG per thread each, consumed late
            tSgr = thr.partition_S(cute.local_tile(mGr, tl_shape, (0, 0)))
            frgr = cute.make_fragment_like(tSgr)
            cute.copy(catom_r, tSgr, frgr)
            tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
            frg = cute.make_fragment_like(tSg)
            cute.copy(catom_r, tSg, frg)
            gp0 = cute.make_fragment_like(tSg)
            cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (0, 0))), gp0)
            if cutlass.const_expr(R > 1):
                gp1 = cute.make_fragment_like(tSg)
                cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (1, 0))), gp1)
                gp2 = cute.make_fragment_like(tSg)
                cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (2, 0))), gp2)
                gp3 = cute.make_fragment_like(tSg)
                cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (3, 0))), gp3)

        # ---- row sums of squares (per-warp partials), unchanged
        tX_fr0 = thr.partition_S(cute.local_tile(history_0, tl_shape, (row, 0)))
        fr0 = cute.make_fragment_like(tX_fr0)
        cute.copy(catom, tX_fr0, fr0)
        x0 = fr0.load().to(Float32)
        sRed[warp, 0] = cute.arch.warp_reduction(
            (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            ADD, threads_in_group=32)
        if cutlass.const_expr(S > 2):
            tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
            fr1 = cute.make_fragment_like(tX_fr1)
            cute.copy(catom, tX_fr1, fr1)
            x1 = fr1.load().to(Float32)
            sRed[warp, 1] = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=32)
        if cutlass.const_expr(S > 3):
            tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
            fr2 = cute.make_fragment_like(tX_fr2)
            cute.copy(catom, tX_fr2, fr2)
            x2 = fr2.load().to(Float32)
            sRed[warp, 2] = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=32)
        if cutlass.const_expr(S > 4):
            tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
            fr3 = cute.make_fragment_like(tX_fr3)
            cute.copy(catom, tX_fr3, fr3)
            x3 = fr3.load().to(Float32)
            sRed[warp, 3] = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=32)
        tX_frc = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tX_frc)
        cute.copy(catom, tX_frc, frc)
        xc = frc.load().to(Float32)
        sRed[warp, S - 1] = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            ADD, threads_in_group=32)
        cute.arch.barrier()

        # ---- inverses: current redundant (feeds nf without a barrier), history
        #      source i on warp i and published in sInv for the mix.
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S - 1]
        invc = cute.math.rsqrt(cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                               fastmath=True)
        if cutlass.const_expr(S > 1):
            if warp < S - 1:
                vh = Float32(0.0)
                if lane < warps:
                    vh = sRed[lane, warp]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                    fastmath=True)

        # ---- router: BF16(x*inv*gamma) then column-parallel W1 dots (v1 body)
        if cutlass.const_expr(not prefetch):
            tSgr = thr.partition_S(cute.local_tile(mGr, tl_shape, (0, 0)))
            frgr = cute.make_fragment_like(tSgr)
            cute.copy(catom_r, tSgr, frgr)
        nf = (xc * invc * frgr.load().to(Float32)).to(BFloat16).to(Float32)
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom_w1, tSw, frw)
            sRed[warp, nr + w] = cute.arch.warp_reduction(
                (nf * frw.load().to(Float32)).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                                     reduction_profile=0),
                ADD, threads_in_group=32)
        if tidx < W * W:
            sW2[tidx] = router_w2[tidx].to(Float32)
        cute.arch.barrier()

        # ---- channel w finished by warp w (was: all W serially in every warp)
        for rd in cutlass.range_constexpr(rounds):
            w = rd * warps + warp
            if w < W:
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, nr + w]
                h1 = cute.arch.warp_reduction(v, ADD, threads_in_group=32).to(BFloat16).to(
                    Float32)
                sH[w] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
        cute.arch.barrier()

        # ---- W2 GEMV: output channel w2 finished by warp w2
        hv = Float32(0.0)
        if lane < W:
            hv = sH[lane]
        for rd in cutlass.range_constexpr(rounds):
            w2 = rd * warps + warp
            if w2 < W:
                wv = Float32(0.0)
                if lane < W:
                    wv = sW2[w2 * W + lane]
                shared_scores[w2] = cute.arch.warp_reduction(hv * wv, ADD,
                                                      threads_in_group=32).to(BFloat16).to(
                    Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax: role r on warp r (was: all R roles in every warp)
        if warp < R:
            lmax = shared_scores[warp * S]
            if cutlass.const_expr(S > 1):
                lmax = max_fp32(lmax, shared_scores[warp * S + 1])
            if cutlass.const_expr(S > 2):
                lmax = max_fp32(lmax, shared_scores[warp * S + 2])
            if cutlass.const_expr(S > 3):
                lmax = max_fp32(lmax, shared_scores[warp * S + 3])
            if cutlass.const_expr(S > 4):
                lmax = max_fp32(lmax, shared_scores[warp * S + 4])
            p0 = cute.math.exp(shared_scores[warp * S] - lmax)
            p1 = Float32(0.0)
            p2 = Float32(0.0)
            p3 = Float32(0.0)
            p4 = Float32(0.0)
            if cutlass.const_expr(S > 1):
                p1 = cute.math.exp(shared_scores[warp * S + 1] - lmax)
            if cutlass.const_expr(S > 2):
                p2 = cute.math.exp(shared_scores[warp * S + 2] - lmax)
            if cutlass.const_expr(S > 3):
                p3 = cute.math.exp(shared_scores[warp * S + 3] - lmax)
            if cutlass.const_expr(S > 4):
                p4 = cute.math.exp(shared_scores[warp * S + 4] - lmax)
            tot = p0
            if cutlass.const_expr(S > 1):
                tot = tot + p1
            if cutlass.const_expr(S > 2):
                tot = tot + p2
            if cutlass.const_expr(S > 3):
                tot = tot + p3
            if cutlass.const_expr(S > 4):
                tot = tot + p4
            shared_probs[warp * S] = p0 / tot
            if cutlass.const_expr(S > 1):
                shared_probs[warp * S + 1] = p1 / tot
            if cutlass.const_expr(S > 2):
                shared_probs[warp * S + 2] = p2 / tot
            if cutlass.const_expr(S > 3):
                shared_probs[warp * S + 3] = p3 / tot
            if cutlass.const_expr(S > 4):
                shared_probs[warp * S + 4] = p4 / tot
        cute.arch.barrier()
        if cutlass.const_expr(S == 2):
            if warp == 0:
                for kk in cutlass.range_constexpr(W):
                    shared_probs[kk] = shared_probs[kk].to(BFloat16).to(Float32)
            cute.arch.barrier()

        # ---- mix (v1 arithmetic; history inverses from sInv)
        q00 = shared_probs[0]
        q10 = shared_probs[S]
        q20 = shared_probs[2 * S]
        q30 = shared_probs[3 * S]
        m0 = Float32(0.0)
        m1 = Float32(0.0)
        m2 = Float32(0.0)
        m3 = Float32(0.0)
        if cutlass.const_expr(S > 1):
            m0 = x0 * (q00 * sInv[0])
            if cutlass.const_expr(R > 1):
                m1 = x0 * (q10 * sInv[0])
                m2 = x0 * (q20 * sInv[0])
                m3 = x0 * (q30 * sInv[0])
        if cutlass.const_expr(S > 2):
            m0 = m0 + x1 * (shared_probs[1] * sInv[1])
            if cutlass.const_expr(R > 1):
                m1 = m1 + x1 * (shared_probs[S + 1] * sInv[1])
                m2 = m2 + x1 * (shared_probs[2 * S + 1] * sInv[1])
                m3 = m3 + x1 * (shared_probs[3 * S + 1] * sInv[1])
        if cutlass.const_expr(S > 3):
            m0 = m0 + x2 * (shared_probs[2] * sInv[2])
            if cutlass.const_expr(R > 1):
                m1 = m1 + x2 * (shared_probs[S + 2] * sInv[2])
                m2 = m2 + x2 * (shared_probs[2 * S + 2] * sInv[2])
                m3 = m3 + x2 * (shared_probs[3 * S + 2] * sInv[2])
        if cutlass.const_expr(S > 4):
            m0 = m0 + x3 * (shared_probs[3] * sInv[3])
            if cutlass.const_expr(R > 1):
                m1 = m1 + x3 * (shared_probs[S + 3] * sInv[3])
                m2 = m2 + x3 * (shared_probs[2 * S + 3] * sInv[3])
                m3 = m3 + x3 * (shared_probs[3 * S + 3] * sInv[3])
        m0 = m0 + xc * (shared_probs[S - 1] * invc)
        if cutlass.const_expr(R > 1):
            m1 = m1 + xc * (shared_probs[2 * S - 1] * invc)
            m2 = m2 + xc * (shared_probs[3 * S - 1] * invc)
            m3 = m3 + xc * (shared_probs[4 * S - 1] * invc)

        if cutlass.const_expr(not prefetch):
            tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
            frg = cute.make_fragment_like(tSg)
            cute.copy(catom_r, tSg, frg)
        gs = frg.load().to(Float32)
        mm0 = m0 * gs
        sRed[warp, S] = cute.arch.warp_reduction(
            (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            ADD, threads_in_group=32)
        if cutlass.const_expr(R > 1):
            mm1 = m1 * gs
            mm2 = m2 * gs
            mm3 = m3 * gs
            sRed[warp, S + 1] = cute.arch.warp_reduction(
                (mm1 * mm1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), ADD, threads_in_group=32)
            sRed[warp, S + 2] = cute.arch.warp_reduction(
                (mm2 * mm2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), ADD, threads_in_group=32)
            sRed[warp, S + 3] = cute.arch.warp_reduction(
                (mm3 * mm3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), ADD, threads_in_group=32)
        cute.arch.barrier()
        if cutlass.const_expr(R > 2):
            # role r output inverse on warp r, published for the writeback
            if warp < R:
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, S + warp]
                sInv[S + warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                    fastmath=True)
            cute.arch.barrier()
            io0 = sInv[S]
            io1 = sInv[S + 1]
            io2 = sInv[S + 2]
            io3 = sInv[S + 3]
        else:
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S]
            io0 = cute.math.rsqrt(cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                                  fastmath=True)
            io1 = Float32(0.0)
            io2 = Float32(0.0)
            io3 = Float32(0.0)
            if cutlass.const_expr(R > 1):
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, S + 1]
                io1 = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                    fastmath=True)
        if cutlass.const_expr(S == 4):
            mm0 = mm0.to(BFloat16).to(Float32)
            if cutlass.const_expr(R > 1):
                mm1 = mm1.to(BFloat16).to(Float32)
                mm2 = mm2.to(BFloat16).to(Float32)
                mm3 = mm3.to(BFloat16).to(Float32)

        tO0 = thr.partition_D(cute.local_tile(output_0, tl_shape, (row, 0)))
        frO0 = cute.make_fragment_like(tO0)
        if cutlass.const_expr(not prefetch):
            gp0 = cute.make_fragment_like(tSg)
            cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (0, 0))), gp0)
        frO0.store((xc + (mm0 * io0) * gp0.load().to(Float32)).to(BFloat16))
        cute.copy(catom, frO0, tO0)
        if cutlass.const_expr(R > 1):
            tO1 = thr.partition_D(cute.local_tile(output_1, tl_shape, (row, 0)))
            frO1 = cute.make_fragment_like(tO1)
            if cutlass.const_expr(not prefetch):
                gp1 = cute.make_fragment_like(tSg)
                cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (1, 0))), gp1)
            frO1.store((xc + (mm1 * io1) * gp1.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO1, tO1)
            tO2 = thr.partition_D(cute.local_tile(output_2, tl_shape, (row, 0)))
            frO2 = cute.make_fragment_like(tO2)
            if cutlass.const_expr(not prefetch):
                gp2 = cute.make_fragment_like(tSg)
                cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (2, 0))), gp2)
            frO2.store((xc + (mm2 * io2) * gp2.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO2, tO2)
            tO3 = thr.partition_D(cute.local_tile(output_3, tl_shape, (row, 0)))
            frO3 = cute.make_fragment_like(tO3)
            if cutlass.const_expr(not prefetch):
                gp3 = cute.make_fragment_like(tSg)
                cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (3, 0))), gp3)
            frO3.store((xc + (mm3 * io3) * gp3.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO3, tO3)

    @cute.jit
    def launch(h0p: cute.Pointer, h1p: cute.Pointer, h2p: cute.Pointer, h3p: cute.Pointer,
               curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer, w2p: cute.Pointer,
               stp: cute.Pointer, gsp: cute.Pointer, gpp: cute.Pointer,
               o0p: cute.Pointer, o1p: cute.Pointer, o2p: cute.Pointer, o3p: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, HIDDEN_DIM)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        kernel(
            history_0,
            history_1,
            history_2,
            history_3,
            current_tensor,
            mGr,
            router_w1,
            router_w2,
            static_weight,
            source_gain,
            post_gain,
            output_0,
            output_1,
            output_2,
            output_3,
            view,
            tl_shape,
        ).launch(grid=[M, 1, 1], block=[threads, 1, 1], smem=smem_bytes, stream=stream)

    return launch


def get_fused9(S: int, R: int, threads: int = 512, *, prefetch: bool = False):
    key = ('fused9_pf' if prefetch else 'fused9_np', S, R, threads)
    if key not in _FUSED9_COMPILED:
        from cuda.bindings.driver import CUstream

        launch = _make_fused9(S, R, threads, prefetch=prefetch)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _FUSED9_COMPILED[key] = cute.compile(launch, *([ptr_b] * 15), Int32(1), stream)
    return _FUSED9_COMPILED[key]


def _make_fused9_pred(S, R, threads=512, *, prefetch=False):
    """One kernel per row; v1 arithmetic, warp-distributed final reductions.

    cache=True keeps W1 (streamed once per CTA) out of L1 and pins the reused gamma/gain rows with evict-last
    (`wiki/techniques/cache-policy.md`). w1_f32=True reads a prepare()-time FP32 copy of router_w1 (BF16->FP32 is exact,
    so the dot is unchanged) instead of converting 8 BF16 per channel per thread.
    """
    vec = 8 if threads <= 512 else 4
    nvec = HIDDEN_DIM // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + R
    slots = nr + W
    rounds = (W + warps - 1) // warps
    # The smem allocator rounds every buffer up to 16 B; pad the inverse slot array
    # to a 16 B multiple and keep 256 B of headroom so the launch never under-requests.
    inv_slots = ((S + R + 1 + 3) // 4) * 4
    smem_bytes = warps * PRED_GROUPS * slots * 4 + (3 * W + W * W) * 4 + inv_slots * 4 + 256

    @cute.kernel
    def kernel(history_0: cute.Tensor, history_1: cute.Tensor, history_2: cute.Tensor, history_3: cute.Tensor,
               current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, source_gain: cute.Tensor, post_gain: cute.Tensor,
               output_0: cute.Tensor, output_1: cute.Tensor, output_2: cute.Tensor, output_3: cute.Tensor,
               view: cute.Layout, tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * PRED_GROUPS)), byte_alignment=4)
        sInv = smem.allocate_tensor(Float32, cute.make_layout((inv_slots,)), byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_probs = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
        gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                     num_bits_per_copy=16 * vec)
        _catom_g = catom
        catom_r = catom
        catom_w1 = catom
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        tiled_a = cute.make_tiled_copy(gasync, view, tl_shape)
        _thra = tiled_a.get_slice(tidx)

        if cutlass.const_expr(prefetch):
            # ---- row-independent statics first: one 16 B LDG per thread each, consumed late
            tSgr = thr.partition_S(cute.local_tile(mGr, tl_shape, (0, 0)))
            frgr = cute.make_fragment_like(tSgr)
            cute.copy(catom_r, tSgr, frgr)
            tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
            frg = cute.make_fragment_like(tSg)
            cute.copy(catom_r, tSg, frg)
            gp0 = cute.make_fragment_like(tSg)
            cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (0, 0))), gp0)
            if cutlass.const_expr(R > 1):
                gp1 = cute.make_fragment_like(tSg)
                cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (1, 0))), gp1)
                gp2 = cute.make_fragment_like(tSg)
                cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (2, 0))), gp2)
                gp3 = cute.make_fragment_like(tSg)
                cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (3, 0))), gp3)

        # ---- row sums of squares (per-warp partials), unchanged
        tX_fr0 = thr.partition_S(cute.local_tile(history_0, tl_shape, (row, 0)))
        fr0 = cute.make_fragment_like(tX_fr0)
        cute.copy(catom, tX_fr0, fr0)
        x0 = fr0.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            ADD, threads_in_group=4)
        sRed[0, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 2):
            tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
            fr1 = cute.make_fragment_like(tX_fr1)
            cute.copy(catom, tX_fr1, fr1)
            x1 = fr1.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[1, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 3):
            tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
            fr2 = cute.make_fragment_like(tX_fr2)
            cute.copy(catom, tX_fr2, fr2)
            x2 = fr2.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[2, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 4):
            tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
            fr3 = cute.make_fragment_like(tX_fr3)
            cute.copy(catom, tX_fr3, fr3)
            x3 = fr3.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[3, warp * 8 + lane // 4] = pval
        tX_frc = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tX_frc)
        cute.copy(catom, tX_frc, frc)
        xc = frc.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            ADD, threads_in_group=4)
        sRed[S - 1, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- inverses: current redundant (feeds nf without a barrier), history
        #      source i on warp i and published in sInv for the mix.
        v = Float32(0.0)
        for _q0 in range(warps * PRED_GROUPS // 32):
            v = v + sRed[S - 1, lane + _q0 * 32]
        invc = cute.math.rsqrt(cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                               fastmath=True)
        if cutlass.const_expr(S > 1):
            if warp < S - 1:
                vh = Float32(0.0)
                for _q1 in range(warps * PRED_GROUPS // 32):
                    vh = vh + sRed[warp, lane + _q1 * 32]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                    fastmath=True)

        # ---- router: BF16(x*inv*gamma) then column-parallel W1 dots (v1 body)
        if cutlass.const_expr(not prefetch):
            tSgr = thr.partition_S(cute.local_tile(mGr, tl_shape, (0, 0)))
            frgr = cute.make_fragment_like(tSgr)
            cute.copy(catom_r, tSgr, frgr)
        nf = (xc * invc * frgr.load().to(Float32)).to(BFloat16).to(Float32)
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom_w1, tSw, frw)
            pval = cute.arch.warp_reduction(
                (nf * frw.load().to(Float32)).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                                     reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[nr + w, warp * 8 + lane // 4] = pval
        if tidx < W * W:
            sW2[tidx] = router_w2[tidx].to(Float32)
        cute.arch.barrier()

        # ---- channel w finished by warp w (was: all W serially in every warp)
        for rd in cutlass.range_constexpr(rounds):
            w = rd * warps + warp
            if w < W:
                v = Float32(0.0)
                for _q2 in range(warps * PRED_GROUPS // 32):
                    v = v + sRed[nr + w, lane + _q2 * 32]
                h1 = cute.arch.warp_reduction(v, ADD, threads_in_group=32).to(BFloat16).to(
                    Float32)
                sH[w] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
        cute.arch.barrier()

        # ---- W2 GEMV: output channel w2 finished by warp w2
        hv = Float32(0.0)
        if lane < W:
            hv = sH[lane]
        for rd in cutlass.range_constexpr(rounds):
            w2 = rd * warps + warp
            if w2 < W:
                wv = Float32(0.0)
                if lane < W:
                    wv = sW2[w2 * W + lane]
                shared_scores[w2] = cute.arch.warp_reduction(hv * wv, ADD,
                                                      threads_in_group=32).to(BFloat16).to(
                    Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax: role r on warp r (was: all R roles in every warp)
        if warp < R:
            lmax = shared_scores[warp * S]
            if cutlass.const_expr(S > 1):
                lmax = max_fp32(lmax, shared_scores[warp * S + 1])
            if cutlass.const_expr(S > 2):
                lmax = max_fp32(lmax, shared_scores[warp * S + 2])
            if cutlass.const_expr(S > 3):
                lmax = max_fp32(lmax, shared_scores[warp * S + 3])
            if cutlass.const_expr(S > 4):
                lmax = max_fp32(lmax, shared_scores[warp * S + 4])
            p0 = cute.math.exp(shared_scores[warp * S] - lmax)
            p1 = Float32(0.0)
            p2 = Float32(0.0)
            p3 = Float32(0.0)
            p4 = Float32(0.0)
            if cutlass.const_expr(S > 1):
                p1 = cute.math.exp(shared_scores[warp * S + 1] - lmax)
            if cutlass.const_expr(S > 2):
                p2 = cute.math.exp(shared_scores[warp * S + 2] - lmax)
            if cutlass.const_expr(S > 3):
                p3 = cute.math.exp(shared_scores[warp * S + 3] - lmax)
            if cutlass.const_expr(S > 4):
                p4 = cute.math.exp(shared_scores[warp * S + 4] - lmax)
            tot = p0
            if cutlass.const_expr(S > 1):
                tot = tot + p1
            if cutlass.const_expr(S > 2):
                tot = tot + p2
            if cutlass.const_expr(S > 3):
                tot = tot + p3
            if cutlass.const_expr(S > 4):
                tot = tot + p4
            shared_probs[warp * S] = p0 / tot
            if cutlass.const_expr(S > 1):
                shared_probs[warp * S + 1] = p1 / tot
            if cutlass.const_expr(S > 2):
                shared_probs[warp * S + 2] = p2 / tot
            if cutlass.const_expr(S > 3):
                shared_probs[warp * S + 3] = p3 / tot
            if cutlass.const_expr(S > 4):
                shared_probs[warp * S + 4] = p4 / tot
        cute.arch.barrier()
        if cutlass.const_expr(S == 2):
            if warp == 0:
                for kk in cutlass.range_constexpr(W):
                    shared_probs[kk] = shared_probs[kk].to(BFloat16).to(Float32)
            cute.arch.barrier()

        # ---- mix (v1 arithmetic; history inverses from sInv)
        q00 = shared_probs[0]
        q10 = shared_probs[S]
        q20 = shared_probs[2 * S]
        q30 = shared_probs[3 * S]
        m0 = Float32(0.0)
        m1 = Float32(0.0)
        m2 = Float32(0.0)
        m3 = Float32(0.0)
        if cutlass.const_expr(S > 1):
            m0 = x0 * (q00 * sInv[0])
            if cutlass.const_expr(R > 1):
                m1 = x0 * (q10 * sInv[0])
                m2 = x0 * (q20 * sInv[0])
                m3 = x0 * (q30 * sInv[0])
        if cutlass.const_expr(S > 2):
            m0 = m0 + x1 * (shared_probs[1] * sInv[1])
            if cutlass.const_expr(R > 1):
                m1 = m1 + x1 * (shared_probs[S + 1] * sInv[1])
                m2 = m2 + x1 * (shared_probs[2 * S + 1] * sInv[1])
                m3 = m3 + x1 * (shared_probs[3 * S + 1] * sInv[1])
        if cutlass.const_expr(S > 3):
            m0 = m0 + x2 * (shared_probs[2] * sInv[2])
            if cutlass.const_expr(R > 1):
                m1 = m1 + x2 * (shared_probs[S + 2] * sInv[2])
                m2 = m2 + x2 * (shared_probs[2 * S + 2] * sInv[2])
                m3 = m3 + x2 * (shared_probs[3 * S + 2] * sInv[2])
        if cutlass.const_expr(S > 4):
            m0 = m0 + x3 * (shared_probs[3] * sInv[3])
            if cutlass.const_expr(R > 1):
                m1 = m1 + x3 * (shared_probs[S + 3] * sInv[3])
                m2 = m2 + x3 * (shared_probs[2 * S + 3] * sInv[3])
                m3 = m3 + x3 * (shared_probs[3 * S + 3] * sInv[3])
        m0 = m0 + xc * (shared_probs[S - 1] * invc)
        if cutlass.const_expr(R > 1):
            m1 = m1 + xc * (shared_probs[2 * S - 1] * invc)
            m2 = m2 + xc * (shared_probs[3 * S - 1] * invc)
            m3 = m3 + xc * (shared_probs[4 * S - 1] * invc)

        if cutlass.const_expr(not prefetch):
            tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
            frg = cute.make_fragment_like(tSg)
            cute.copy(catom_r, tSg, frg)
        gs = frg.load().to(Float32)
        mm0 = m0 * gs
        pval = cute.arch.warp_reduction(
            (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            ADD, threads_in_group=4)
        sRed[S, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(R > 1):
            mm1 = m1 * gs
            mm2 = m2 * gs
            mm3 = m3 * gs
            pval = cute.arch.warp_reduction(
                (mm1 * mm1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[S + 1, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (mm2 * mm2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[S + 2, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (mm3 * mm3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[S + 3, warp * 8 + lane // 4] = pval
        cute.arch.barrier()
        if cutlass.const_expr(R > 2):
            # role r output inverse on warp r, published for the writeback
            if warp < R:
                v = Float32(0.0)
                for _q3 in range(warps * PRED_GROUPS // 32):
                    v = v + sRed[S + warp, lane + _q3 * 32]
                sInv[S + warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                    fastmath=True)
            cute.arch.barrier()
            io0 = sInv[S]
            io1 = sInv[S + 1]
            io2 = sInv[S + 2]
            io3 = sInv[S + 3]
        else:
            v = Float32(0.0)
            for _q4 in range(warps * PRED_GROUPS // 32):
                v = v + sRed[S, lane + _q4 * 32]
            io0 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                fastmath=True,
            )
            io1 = Float32(0.0)
            io2 = Float32(0.0)
            io3 = Float32(0.0)
            if cutlass.const_expr(R > 1):
                v = Float32(0.0)
                for _q5 in range(warps * PRED_GROUPS // 32):
                    v = v + sRed[S + 1, lane + _q5 * 32]
                io1 = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                    fastmath=True)
        if cutlass.const_expr(S == 4):
            mm0 = mm0.to(BFloat16).to(Float32)
            if cutlass.const_expr(R > 1):
                mm1 = mm1.to(BFloat16).to(Float32)
                mm2 = mm2.to(BFloat16).to(Float32)
                mm3 = mm3.to(BFloat16).to(Float32)

        tO0 = thr.partition_D(cute.local_tile(output_0, tl_shape, (row, 0)))
        frO0 = cute.make_fragment_like(tO0)
        if cutlass.const_expr(not prefetch):
            gp0 = cute.make_fragment_like(tSg)
            cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (0, 0))), gp0)
        frO0.store((xc + (mm0 * io0) * gp0.load().to(Float32)).to(BFloat16))
        cute.copy(catom, frO0, tO0)
        if cutlass.const_expr(R > 1):
            tO1 = thr.partition_D(cute.local_tile(output_1, tl_shape, (row, 0)))
            frO1 = cute.make_fragment_like(tO1)
            if cutlass.const_expr(not prefetch):
                gp1 = cute.make_fragment_like(tSg)
                cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (1, 0))), gp1)
            frO1.store((xc + (mm1 * io1) * gp1.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO1, tO1)
            tO2 = thr.partition_D(cute.local_tile(output_2, tl_shape, (row, 0)))
            frO2 = cute.make_fragment_like(tO2)
            if cutlass.const_expr(not prefetch):
                gp2 = cute.make_fragment_like(tSg)
                cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (2, 0))), gp2)
            frO2.store((xc + (mm2 * io2) * gp2.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO2, tO2)
            tO3 = thr.partition_D(cute.local_tile(output_3, tl_shape, (row, 0)))
            frO3 = cute.make_fragment_like(tO3)
            if cutlass.const_expr(not prefetch):
                gp3 = cute.make_fragment_like(tSg)
                cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (3, 0))), gp3)
            frO3.store((xc + (mm3 * io3) * gp3.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO3, tO3)

    @cute.jit
    def launch(h0p: cute.Pointer, h1p: cute.Pointer, h2p: cute.Pointer, h3p: cute.Pointer,
               curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer, w2p: cute.Pointer,
               stp: cute.Pointer, gsp: cute.Pointer, gpp: cute.Pointer,
               o0p: cute.Pointer, o1p: cute.Pointer, o2p: cute.Pointer, o3p: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, HIDDEN_DIM)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        kernel(
            history_0,
            history_1,
            history_2,
            history_3,
            current_tensor,
            mGr,
            router_w1,
            router_w2,
            static_weight,
            source_gain,
            post_gain,
            output_0,
            output_1,
            output_2,
            output_3,
            view,
            tl_shape,
        ).launch(grid=[M, 1, 1], block=[threads, 1, 1], smem=smem_bytes, stream=stream)

    return launch


def get_fused9_pred(S: int, R: int, threads: int = 512, *, prefetch: bool = False):
    key = ('fused9_pred_pf' if prefetch else 'fused9_pred_np', S, R, threads)
    if key not in _PRED4N_COMPILED:
        from cuda.bindings.driver import CUstream

        launch = _make_fused9_pred(S, R, threads, prefetch=prefetch)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _PRED4N_COMPILED[key] = cute.compile(launch, *([ptr_b] * 15), Int32(1), stream)
    return _PRED4N_COMPILED[key]


def _winner_role_mix(S, r, xfl, shared_probs, sInv, invc, xc):
    m = xfl[0].load().to(Float32) * (shared_probs[r * S] * sInv[0])
    for s in range(1, S - 1):
        m = m + xfl[s].load().to(Float32) * (shared_probs[r * S + s] * sInv[s])
    return m + xc * (shared_probs[(r + 1) * S - 1] * invc)


def _winner_mix_roles(S, R, xfl, shared_probs, sInv, invc, xc, gs, sRed, warp):
    for r in range(R):
        mm = _winner_role_mix(S, r, xfl, shared_probs, sInv, invc, xc) * gs
        sRed[warp, S + r] = cute.arch.warp_reduction(
            (mm * mm).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                             reduction_profile=0), ADD, threads_in_group=32)


_winner_WIN_BARRIER = False


def _winner_write_roles(S, R, xfl, shared_probs, sInv, invc, xc, gs, iol, mot, post_gain, source_gain, tSg, tl_shape,
                 row, thr, catom, catom_r):
    # `gs` from the mix is a view over a fragment whose registers ptxas may reuse
    # once that fragment dies; reload it so the recompute reads a fresh copy.
    _gfr = cute.make_fragment_like(tSg)
    cute.copy(catom_r, thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0))), _gfr)
    gsf = _gfr.load().to(Float32)
    for r in range(R):
        mm = _winner_role_mix(S, r, xfl, shared_probs, sInv, invc, xc) * gsf
        if S == 4:
            mm = mm.to(BFloat16).to(Float32)
        tO = thr.partition_D(cute.local_tile(mot[r], tl_shape, (row, 0)))
        frO = cute.make_fragment_like(tO)
        gp = cute.make_fragment_like(tSg)
        cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (r, 0))), gp)
        frO.store((xc + (mm * iol[r]) * gp.load().to(Float32)).to(BFloat16))
        cute.copy(catom, frO, tO)
        if _winner_WIN_BARRIER and r < R - 1:
            cute.arch.barrier()   # serialise roles: keeps the four stores from


def _winner_make_fused9_win_np(S, R, threads=512):
    """One kernel per row; v1 arithmetic, warp-distributed final reductions.

    cache=True keeps W1 (streamed once per CTA) out of L1 and pins the reused gamma/gain rows with evict-last
    (`wiki/techniques/cache-policy.md`). w1_f32=True reads a prepare()-time FP32 copy of router_w1 (BF16->FP32 is exact,
    so the dot is unchanged) instead of converting 8 BF16 per channel per thread.
    """
    vec = 8 if threads <= 512 else 4
    nvec = HIDDEN_DIM // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + R
    slots = nr + W
    rounds = (W + warps - 1) // warps
    # The smem allocator rounds every buffer up to 16 B; pad the inverse slot array
    # to a 16 B multiple and keep 256 B of headroom so the launch never under-requests.
    inv_slots = ((S + R + 1 + 3) // 4) * 4
    smem_bytes = warps * slots * 4 + (3 * W + W * W) * 4 + inv_slots * 4 + 256

    @cute.kernel
    def kernel(history_0: cute.Tensor, history_1: cute.Tensor, history_2: cute.Tensor, history_3: cute.Tensor,
               current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, source_gain: cute.Tensor, post_gain: cute.Tensor,
               output_0: cute.Tensor, output_1: cute.Tensor, output_2: cute.Tensor, output_3: cute.Tensor,
               view: cute.Layout, tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((warps, slots)), byte_alignment=4)
        sInv = smem.allocate_tensor(Float32, cute.make_layout((inv_slots,)), byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_probs = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
        gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                     num_bits_per_copy=16 * vec)
        _catom_g = catom
        catom_r = catom
        catom_w1 = catom
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        tiled_a = cute.make_tiled_copy(gasync, view, tl_shape)
        _thra = tiled_a.get_slice(tidx)

        # ---- row sums of squares (per-warp partials), unchanged
        tX_fr0 = thr.partition_S(cute.local_tile(history_0, tl_shape, (row, 0)))
        fr0 = cute.make_fragment_like(tX_fr0)
        xfl = [fr0]
        cute.copy(catom, tX_fr0, fr0)
        x0 = fr0.load().to(Float32)
        sRed[warp, 0] = cute.arch.warp_reduction(
            (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            ADD, threads_in_group=32)
        if cutlass.const_expr(S > 2):
            tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
            fr1 = cute.make_fragment_like(tX_fr1)
            xfl.append(fr1)
            cute.copy(catom, tX_fr1, fr1)
            x1 = fr1.load().to(Float32)
            sRed[warp, 1] = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=32)
        if cutlass.const_expr(S > 3):
            tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
            fr2 = cute.make_fragment_like(tX_fr2)
            xfl.append(fr2)
            cute.copy(catom, tX_fr2, fr2)
            x2 = fr2.load().to(Float32)
            sRed[warp, 2] = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=32)
        if cutlass.const_expr(S > 4):
            tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
            fr3 = cute.make_fragment_like(tX_fr3)
            xfl.append(fr3)
            cute.copy(catom, tX_fr3, fr3)
            x3 = fr3.load().to(Float32)
            sRed[warp, 3] = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=32)
        tX_frc = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tX_frc)
        cute.copy(catom, tX_frc, frc)
        xc = frc.load().to(Float32)
        sRed[warp, S - 1] = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            ADD, threads_in_group=32)
        cute.arch.barrier()

        # ---- inverses: current redundant (feeds nf without a barrier), history
        #      source i on warp i and published in sInv for the mix.
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S - 1]
        invc = cute.math.rsqrt(cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                               fastmath=True)
        if cutlass.const_expr(S > 1):
            if warp < S - 1:
                vh = Float32(0.0)
                if lane < warps:
                    vh = sRed[lane, warp]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                    fastmath=True)

        # ---- router: BF16(x*inv*gamma) then column-parallel W1 dots (v1 body)
        tSgr = thr.partition_S(cute.local_tile(mGr, tl_shape, (0, 0)))
        frgr = cute.make_fragment_like(tSgr)
        cute.copy(catom_r, tSgr, frgr)
        nf = (xc * invc * frgr.load().to(Float32)).to(BFloat16).to(Float32)
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom_w1, tSw, frw)
            sRed[warp, nr + w] = cute.arch.warp_reduction(
                (nf * frw.load().to(Float32)).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                                     reduction_profile=0),
                ADD, threads_in_group=32)
        if tidx < W * W:
            sW2[tidx] = router_w2[tidx].to(Float32)
        cute.arch.barrier()

        # ---- channel w finished by warp w (was: all W serially in every warp)
        for rd in cutlass.range_constexpr(rounds):
            w = rd * warps + warp
            if w < W:
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, nr + w]
                h1 = cute.arch.warp_reduction(v, ADD, threads_in_group=32).to(BFloat16).to(
                    Float32)
                sH[w] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
        cute.arch.barrier()

        # ---- W2 GEMV: output channel w2 finished by warp w2
        hv = Float32(0.0)
        if lane < W:
            hv = sH[lane]
        for rd in cutlass.range_constexpr(rounds):
            w2 = rd * warps + warp
            if w2 < W:
                wv = Float32(0.0)
                if lane < W:
                    wv = sW2[w2 * W + lane]
                shared_scores[w2] = cute.arch.warp_reduction(hv * wv, ADD,
                                                      threads_in_group=32).to(BFloat16).to(
                    Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax: role r on warp r (was: all R roles in every warp)
        if warp < R:
            lmax = shared_scores[warp * S]
            if cutlass.const_expr(S > 1):
                lmax = max_fp32(lmax, shared_scores[warp * S + 1])
            if cutlass.const_expr(S > 2):
                lmax = max_fp32(lmax, shared_scores[warp * S + 2])
            if cutlass.const_expr(S > 3):
                lmax = max_fp32(lmax, shared_scores[warp * S + 3])
            if cutlass.const_expr(S > 4):
                lmax = max_fp32(lmax, shared_scores[warp * S + 4])
            p0 = cute.math.exp(shared_scores[warp * S] - lmax)
            p1 = Float32(0.0)
            p2 = Float32(0.0)
            p3 = Float32(0.0)
            p4 = Float32(0.0)
            if cutlass.const_expr(S > 1):
                p1 = cute.math.exp(shared_scores[warp * S + 1] - lmax)
            if cutlass.const_expr(S > 2):
                p2 = cute.math.exp(shared_scores[warp * S + 2] - lmax)
            if cutlass.const_expr(S > 3):
                p3 = cute.math.exp(shared_scores[warp * S + 3] - lmax)
            if cutlass.const_expr(S > 4):
                p4 = cute.math.exp(shared_scores[warp * S + 4] - lmax)
            tot = p0
            if cutlass.const_expr(S > 1):
                tot = tot + p1
            if cutlass.const_expr(S > 2):
                tot = tot + p2
            if cutlass.const_expr(S > 3):
                tot = tot + p3
            if cutlass.const_expr(S > 4):
                tot = tot + p4
            shared_probs[warp * S] = p0 / tot
            if cutlass.const_expr(S > 1):
                shared_probs[warp * S + 1] = p1 / tot
            if cutlass.const_expr(S > 2):
                shared_probs[warp * S + 2] = p2 / tot
            if cutlass.const_expr(S > 3):
                shared_probs[warp * S + 3] = p3 / tot
            if cutlass.const_expr(S > 4):
                shared_probs[warp * S + 4] = p4 / tot
        cute.arch.barrier()
        if cutlass.const_expr(S == 2):
            if warp == 0:
                for kk in cutlass.range_constexpr(W):
                    shared_probs[kk] = shared_probs[kk].to(BFloat16).to(Float32)
            cute.arch.barrier()

        # ---- mix (v1 arithmetic; history inverses from sInv)
        tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom_r, tSg, frg)
        gs = frg.load().to(Float32)
        # ---- mix, one role at a time: m_r, mm_r, RMS partial, discard.
        # (bitwise identical to np: same expression per element, shorter liveness)
        _winner_mix_roles(S, R, xfl, shared_probs, sInv, invc, xc, gs, sRed, warp)
        cute.arch.barrier()
        if cutlass.const_expr(R > 2):
            # role r output inverse on warp r, published for the writeback
            if warp < R:
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, S + warp]
                sInv[S + warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                    fastmath=True)
            cute.arch.barrier()
            io0 = sInv[S]
            io1 = sInv[S + 1]
            io2 = sInv[S + 2]
            io3 = sInv[S + 3]
        else:
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S]
            io0 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                fastmath=True,
            )
            io1 = Float32(0.0)
            io2 = Float32(0.0)
            io3 = Float32(0.0)
            if cutlass.const_expr(R > 1):
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, S + 1]
                io1 = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                    fastmath=True)

        # ---- writeback: recompute m_r * gs (same expression), then store
        _winner_write_roles(
            S,
            R,
            xfl,
            shared_probs,
            sInv,
            invc,
            xc,
            gs,
            (io0, io1, io2, io3),
            (output_0, output_1, output_2, output_3),
            post_gain,
            source_gain,
            tSg,
            tl_shape,
            row,
            thr,
            catom,
            catom_r,
        )

    @cute.jit
    def launch(h0p: cute.Pointer, h1p: cute.Pointer, h2p: cute.Pointer, h3p: cute.Pointer,
               curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer, w2p: cute.Pointer,
               stp: cute.Pointer, gsp: cute.Pointer, gpp: cute.Pointer,
               o0p: cute.Pointer, o1p: cute.Pointer, o2p: cute.Pointer, o3p: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, HIDDEN_DIM)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        kernel(
            history_0,
            history_1,
            history_2,
            history_3,
            current_tensor,
            mGr,
            router_w1,
            router_w2,
            static_weight,
            source_gain,
            post_gain,
            output_0,
            output_1,
            output_2,
            output_3,
            view,
            tl_shape,
        ).launch(grid=[M, 1, 1], block=[threads, 1, 1], smem=smem_bytes, stream=stream)

    return launch


def _winner_get_fused9_win_np(S, R, threads):
    key = ('fused9win_np', S, R, threads)
    if key not in _winner_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _winner_make_fused9_win_np(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _winner_COMPILED[key] = cute.compile(
            launch, *([ptr_b] * 15), Int32(1), stream)
    return _winner_COMPILED[key]


def _lean5_kernels_make_fused9_lean_np(S, R, threads=512):
    """One kernel per row; v1 arithmetic, warp-distributed final reductions.

    cache=True keeps W1 (streamed once per CTA) out of L1 and pins the reused gamma/gain rows with evict-last
    (`wiki/techniques/cache-policy.md`). w1_f32=True reads a prepare()-time FP32 copy of router_w1 (BF16->FP32 is exact,
    so the dot is unchanged) instead of converting 8 BF16 per channel per thread.
    """
    vec = 8 if threads <= 512 else 4
    nvec = HIDDEN_DIM // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + R
    slots = nr + W
    rounds = (W + warps - 1) // warps
    # The smem allocator rounds every buffer up to 16 B; pad the inverse slot array
    # to a 16 B multiple and keep 256 B of headroom so the launch never under-requests.
    inv_slots = ((S + R + 1 + 3) // 4) * 4
    smem_bytes = warps * PRED_GROUPS * slots * 4 + (3 * W + W * W) * 4 + inv_slots * 4 + 256

    @cute.kernel
    def kernel(history_0: cute.Tensor, history_1: cute.Tensor, history_2: cute.Tensor, history_3: cute.Tensor,
               current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, source_gain: cute.Tensor, post_gain: cute.Tensor,
               output_0: cute.Tensor, output_1: cute.Tensor, output_2: cute.Tensor, output_3: cute.Tensor,
               view: cute.Layout, tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * PRED_GROUPS)), byte_alignment=4)
        sInv = smem.allocate_tensor(Float32, cute.make_layout((inv_slots,)), byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_probs = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
        gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                     num_bits_per_copy=16 * vec)
        _catom_g = catom
        catom_r = catom
        catom_w1 = catom
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        tiled_a = cute.make_tiled_copy(gasync, view, tl_shape)
        _thra = tiled_a.get_slice(tidx)

        # ---- row sums of squares (per-warp partials), unchanged
        tX_fr0 = thr.partition_S(cute.local_tile(history_0, tl_shape, (row, 0)))
        fr0 = cute.make_fragment_like(tX_fr0)
        cute.copy(catom, tX_fr0, fr0)
        x0 = fr0.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            ADD, threads_in_group=4)
        sRed[0, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 2):
            tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
            fr1 = cute.make_fragment_like(tX_fr1)
            cute.copy(catom, tX_fr1, fr1)
            x1 = fr1.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[1, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 3):
            tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
            fr2 = cute.make_fragment_like(tX_fr2)
            cute.copy(catom, tX_fr2, fr2)
            x2 = fr2.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[2, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 4):
            tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
            fr3 = cute.make_fragment_like(tX_fr3)
            cute.copy(catom, tX_fr3, fr3)
            x3 = fr3.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[3, warp * 8 + lane // 4] = pval
        tX_frc = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tX_frc)
        cute.copy(catom, tX_frc, frc)
        xc = frc.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            ADD, threads_in_group=4)
        sRed[S - 1, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- inverses: current redundant (feeds nf without a barrier), history
        #      source i on warp i and published in sInv for the mix.
        v = Float32(0.0)
        for _q0 in range(warps * PRED_GROUPS // 32):
            v = v + sRed[S - 1, lane + _q0 * 32]
        invc = cute.math.rsqrt(
            cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM
            + DEFAULT_EPS,
            fastmath=True,
        )
        if cutlass.const_expr(S > 1):
            if warp < S - 1:
                vh = Float32(0.0)
                for _q1 in range(warps * PRED_GROUPS // 32):
                    vh = vh + sRed[warp, lane + _q1 * 32]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, ADD, threads_in_group=32) / HIDDEN_DIM
                    + DEFAULT_EPS,
                    fastmath=True,
                )

        # ---- router: BF16(x*inv*gamma) then column-parallel W1 dots (v1 body)
        tSgr = thr.partition_S(cute.local_tile(mGr, tl_shape, (0, 0)))
        frgr = cute.make_fragment_like(tSgr)
        cute.copy(catom_r, tSgr, frgr)
        nf = (xc * invc * frgr.load().to(Float32)).to(BFloat16).to(Float32)
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom_w1, tSw, frw)
            pval = cute.arch.warp_reduction(
                (nf * frw.load().to(Float32)).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                                     reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[nr + w, warp * 8 + lane // 4] = pval
        if tidx < W * W:
            sW2[tidx] = router_w2[tidx].to(Float32)
        cute.arch.barrier()

        # ---- channel w finished by warp w (was: all W serially in every warp)
        for rd in cutlass.range_constexpr(rounds):
            w = rd * warps + warp
            if w < W:
                v = Float32(0.0)
                for _q2 in range(warps * PRED_GROUPS // 32):
                    v = v + sRed[nr + w, lane + _q2 * 32]
                h1 = cute.arch.warp_reduction(v, ADD, threads_in_group=32).to(BFloat16).to(
                    Float32)
                sH[w] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
        cute.arch.barrier()

        # ---- W2 GEMV: output channel w2 finished by warp w2
        hv = Float32(0.0)
        if lane < W:
            hv = sH[lane]
        for rd in cutlass.range_constexpr(rounds):
            w2 = rd * warps + warp
            if w2 < W:
                wv = Float32(0.0)
                if lane < W:
                    wv = sW2[w2 * W + lane]
                shared_scores[w2] = cute.arch.warp_reduction(hv * wv, ADD,
                                                      threads_in_group=32).to(BFloat16).to(
                    Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax: role r on warp r (was: all R roles in every warp)
        if warp < R:
            lmax = shared_scores[warp * S]
            if cutlass.const_expr(S > 1):
                lmax = max_fp32(lmax, shared_scores[warp * S + 1])
            if cutlass.const_expr(S > 2):
                lmax = max_fp32(lmax, shared_scores[warp * S + 2])
            if cutlass.const_expr(S > 3):
                lmax = max_fp32(lmax, shared_scores[warp * S + 3])
            if cutlass.const_expr(S > 4):
                lmax = max_fp32(lmax, shared_scores[warp * S + 4])
            p0 = cute.math.exp(shared_scores[warp * S] - lmax)
            p1 = Float32(0.0)
            p2 = Float32(0.0)
            p3 = Float32(0.0)
            p4 = Float32(0.0)
            if cutlass.const_expr(S > 1):
                p1 = cute.math.exp(shared_scores[warp * S + 1] - lmax)
            if cutlass.const_expr(S > 2):
                p2 = cute.math.exp(shared_scores[warp * S + 2] - lmax)
            if cutlass.const_expr(S > 3):
                p3 = cute.math.exp(shared_scores[warp * S + 3] - lmax)
            if cutlass.const_expr(S > 4):
                p4 = cute.math.exp(shared_scores[warp * S + 4] - lmax)
            tot = p0
            if cutlass.const_expr(S > 1):
                tot = tot + p1
            if cutlass.const_expr(S > 2):
                tot = tot + p2
            if cutlass.const_expr(S > 3):
                tot = tot + p3
            if cutlass.const_expr(S > 4):
                tot = tot + p4
            shared_probs[warp * S] = p0 / tot
            if cutlass.const_expr(S > 1):
                shared_probs[warp * S + 1] = p1 / tot
            if cutlass.const_expr(S > 2):
                shared_probs[warp * S + 2] = p2 / tot
            if cutlass.const_expr(S > 3):
                shared_probs[warp * S + 3] = p3 / tot
            if cutlass.const_expr(S > 4):
                shared_probs[warp * S + 4] = p4 / tot
        cute.arch.barrier()
        if cutlass.const_expr(S == 2):
            if warp == 0:
                for kk in cutlass.range_constexpr(W):
                    shared_probs[kk] = shared_probs[kk].to(BFloat16).to(Float32)
            cute.arch.barrier()

        # ---- mix, source-sequential: each history source is reloaded (L1-hot) right
        # before its role updates, so no history source fragment is live across the
        # router.  Same per-source FP32 accumulation order as the parent body.
        q10 = shared_probs[S]
        q20 = shared_probs[2 * S]
        q30 = shared_probs[3 * S]
        m0 = Float32(0.0)
        m1 = Float32(0.0)
        m2 = Float32(0.0)
        m3 = Float32(0.0)
        if cutlass.const_expr(S > 1):
            tv0 = thr.partition_S(cute.local_tile(history_0, tl_shape, (row, 0)))
            fv0 = cute.make_fragment_like(tv0)
            cute.copy(catom, tv0, fv0)
            yv0 = fv0.load().to(Float32)
            m0 = yv0 * (shared_probs[0] * sInv[0])
            if cutlass.const_expr(R > 1):
                m1 = yv0 * (q10 * sInv[0])
                m2 = yv0 * (q20 * sInv[0])
                m3 = yv0 * (q30 * sInv[0])
        if cutlass.const_expr(S > 2):
            tv1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
            fv1 = cute.make_fragment_like(tv1)
            cute.copy(catom, tv1, fv1)
            yv1 = fv1.load().to(Float32)
            m0 = m0 + yv1 * (shared_probs[1] * sInv[1])
            if cutlass.const_expr(R > 1):
                m1 = m1 + yv1 * (shared_probs[S + 1] * sInv[1])
                m2 = m2 + yv1 * (shared_probs[2 * S + 1] * sInv[1])
                m3 = m3 + yv1 * (shared_probs[3 * S + 1] * sInv[1])
        if cutlass.const_expr(S > 3):
            tv2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
            fv2 = cute.make_fragment_like(tv2)
            cute.copy(catom, tv2, fv2)
            yv2 = fv2.load().to(Float32)
            m0 = m0 + yv2 * (shared_probs[2] * sInv[2])
            if cutlass.const_expr(R > 1):
                m1 = m1 + yv2 * (shared_probs[S + 2] * sInv[2])
                m2 = m2 + yv2 * (shared_probs[2 * S + 2] * sInv[2])
                m3 = m3 + yv2 * (shared_probs[3 * S + 2] * sInv[2])
        if cutlass.const_expr(S > 4):
            tv3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
            fv3 = cute.make_fragment_like(tv3)
            cute.copy(catom, tv3, fv3)
            yv3 = fv3.load().to(Float32)
            m0 = m0 + yv3 * (shared_probs[3] * sInv[3])
            if cutlass.const_expr(R > 1):
                m1 = m1 + yv3 * (shared_probs[S + 3] * sInv[3])
                m2 = m2 + yv3 * (shared_probs[2 * S + 3] * sInv[3])
                m3 = m3 + yv3 * (shared_probs[3 * S + 3] * sInv[3])
        m0 = m0 + xc * (shared_probs[S - 1] * invc)
        if cutlass.const_expr(R > 1):
            m1 = m1 + xc * (shared_probs[2 * S - 1] * invc)
            m2 = m2 + xc * (shared_probs[3 * S - 1] * invc)
            m3 = m3 + xc * (shared_probs[4 * S - 1] * invc)

        tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom_r, tSg, frg)
        gs = frg.load().to(Float32)
        mm0 = m0 * gs
        pval = cute.arch.warp_reduction(
            (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            ADD, threads_in_group=4)
        sRed[S, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(R > 1):
            mm1 = m1 * gs
            mm2 = m2 * gs
            mm3 = m3 * gs
            pval = cute.arch.warp_reduction(
                (mm1 * mm1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[S + 1, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (mm2 * mm2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[S + 2, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (mm3 * mm3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[S + 3, warp * 8 + lane // 4] = pval
        cute.arch.barrier()
        if cutlass.const_expr(R > 2):
            # role r output inverse on warp r, published for the writeback
            if warp < R:
                v = Float32(0.0)
                for _q3 in range(warps * PRED_GROUPS // 32):
                    v = v + sRed[S + warp, lane + _q3 * 32]
                sInv[S + warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM
                    + DEFAULT_EPS,
                    fastmath=True,
                )
            cute.arch.barrier()
            io0 = sInv[S]
            io1 = sInv[S + 1]
            io2 = sInv[S + 2]
            io3 = sInv[S + 3]
        else:
            v = Float32(0.0)
            for _q4 in range(warps * PRED_GROUPS // 32):
                v = v + sRed[S, lane + _q4 * 32]
            io0 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM
                + DEFAULT_EPS,
                fastmath=True,
            )
            io1 = Float32(0.0)
            io2 = Float32(0.0)
            io3 = Float32(0.0)
            if cutlass.const_expr(R > 1):
                v = Float32(0.0)
                for _q5 in range(warps * PRED_GROUPS // 32):
                    v = v + sRed[S + 1, lane + _q5 * 32]
                io1 = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM
                    + DEFAULT_EPS,
                    fastmath=True,
                )
        if cutlass.const_expr(S == 4):
            mm0 = mm0.to(BFloat16).to(Float32)
            if cutlass.const_expr(R > 1):
                mm1 = mm1.to(BFloat16).to(Float32)
                mm2 = mm2.to(BFloat16).to(Float32)
                mm3 = mm3.to(BFloat16).to(Float32)

        tO0 = thr.partition_D(cute.local_tile(output_0, tl_shape, (row, 0)))
        frO0 = cute.make_fragment_like(tO0)
        gp0 = cute.make_fragment_like(tSg)
        cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (0, 0))), gp0)
        frO0.store((xc + (mm0 * io0) * gp0.load().to(Float32)).to(BFloat16))
        cute.copy(catom, frO0, tO0)
        if cutlass.const_expr(R > 1):
            tO1 = thr.partition_D(cute.local_tile(output_1, tl_shape, (row, 0)))
            frO1 = cute.make_fragment_like(tO1)
            gp1 = cute.make_fragment_like(tSg)
            cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (1, 0))), gp1)
            frO1.store((xc + (mm1 * io1) * gp1.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO1, tO1)
            tO2 = thr.partition_D(cute.local_tile(output_2, tl_shape, (row, 0)))
            frO2 = cute.make_fragment_like(tO2)
            gp2 = cute.make_fragment_like(tSg)
            cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (2, 0))), gp2)
            frO2.store((xc + (mm2 * io2) * gp2.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO2, tO2)
            tO3 = thr.partition_D(cute.local_tile(output_3, tl_shape, (row, 0)))
            frO3 = cute.make_fragment_like(tO3)
            gp3 = cute.make_fragment_like(tSg)
            cute.copy(catom_r, thr.partition_S(cute.local_tile(post_gain, tl_shape, (3, 0))), gp3)
            frO3.store((xc + (mm3 * io3) * gp3.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO3, tO3)

    @cute.jit
    def launch(h0p: cute.Pointer, h1p: cute.Pointer, h2p: cute.Pointer, h3p: cute.Pointer,
               curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer, w2p: cute.Pointer,
               stp: cute.Pointer, gsp: cute.Pointer, gpp: cute.Pointer,
               o0p: cute.Pointer, o1p: cute.Pointer, o2p: cute.Pointer, o3p: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, HIDDEN_DIM)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        kernel(
            history_0,
            history_1,
            history_2,
            history_3,
            current_tensor,
            mGr,
            router_w1,
            router_w2,
            static_weight,
            source_gain,
            post_gain,
            output_0,
            output_1,
            output_2,
            output_3,
            view,
            tl_shape,
        ).launch(grid=[M, 1, 1], block=[threads, 1, 1], smem=smem_bytes, stream=stream)

    return launch


def _lean5_kernels_get_fused9_lean_np(S, R, threads):
    key = ('fused9lean_np', S, R, threads)
    if key not in _lean5_kernels_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _lean5_kernels_make_fused9_lean_np(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _lean5_kernels_COMPILED[key] = cute.compile(
            launch, *([ptr_b] * 15), Int32(1), stream)
    return _lean5_kernels_COMPILED[key]


def select_fused_kernel(M: int, S: int, R: int):
    """Select the measured mid-size fused Self-MUDD kernel for ``M <= 512``."""
    if M <= 128:
        if R == 1:
            return get_fused9(S, R, 512, prefetch=False)
        if (S, R) in _PRED_SMALL:
            return get_fused9_pred(S, R, 512, prefetch=True)
        if (S, R) == (4, 4):
            return get_fused9(S, R, 512, prefetch=True)
        raise AssertionError((S, R))
    if M <= 512:
        if (S, R) in _PRED_M512:
            return get_fused9_pred(S, R, 512, prefetch=False)
        if (S, R) in _WIN_M512:
            return _winner_get_fused9_win_np(S, R, 256)
        if R == 1:
            return get_fused9_pred(S, R, 512, prefetch=True)
        if S == 3:
            return get_fused9(S, R, 256, prefetch=False)
        return _lean5_kernels_get_fused9_lean_np(S, R, 512)
    raise ValueError(f'Fused Self-MUDD kernels require M <= 512, got M={M}.')
